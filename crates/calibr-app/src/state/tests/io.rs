//! Document import/export and start-hub state tests.

use cadr::brep::{
    BrepModel, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, ProfileSegment2d,
    TessellationLod, extrude_profile,
};

use crate::document::{compute_scene_mass_props, export_scene_with_eval_and_meshes};
use crate::error::AppError;
use crate::state::{InspectorPanel, StudioState, WorkspaceMode, start_hub_samples};

#[test]
fn live_export_step_stl_dxf_glb_and_svg_import_roundtrip() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;

    let dir = std::env::temp_dir().join(format!("calibr-app-export-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;

    let formats = [
        ("STEP AP242", "part.step"),
        ("STL", "part.stl"),
        ("DXF", "part.dxf"),
        ("GLB", "part.glb"),
        ("SVG", "part.svg"),
    ];
    for (fmt, fname) in formats {
        state.open_export_modal();
        if let InspectorPanel::ExportModal {
            ref mut active_format,
            ..
        } = state.inspector
        {
            *active_format = fmt.to_string();
        }
        let out_path = dir.join(fname);
        let written = state.export_to_disk(&out_path)?;
        assert!(written > 0, "expected non-empty {fmt} output");
        let bytes = std::fs::read(&out_path)?;
        assert_eq!(bytes.len(), written);
        match fmt {
            "STEP AP242" => {
                let txt = String::from_utf8_lossy(&bytes);
                assert!(txt.contains("ISO-10303-21;"));
            }
            "STL" => {
                assert!(bytes.len() >= 84);
            }
            "GLB" => {
                assert!(bytes.starts_with(b"glTF"));
            }
            "DXF" => {
                let txt = String::from_utf8_lossy(&bytes);
                assert!(txt.contains("SECTION"));
            }
            "SVG" => {
                let txt = String::from_utf8_lossy(&bytes);
                assert!(txt.contains("<svg"));
            }
            _ => {}
        }
    }

    // Round-trip SVG import into live CST extrude features and viewport bodies.
    let svg_path = dir.join("part.svg");
    let before_feats = state.history.doc.features().len();
    state.open_file(&svg_path)?;
    assert!(
        state.history.doc.features().len() > before_feats,
        "expected SVG import to append sketch/extrude features"
    );
    assert!(!state.scene.bodies.is_empty());

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn stl_import_scale_convert_to_brep_and_export_step_and_iges_non_aabb() -> Result<(), AppError> {
    // Build an L-shaped prism solid (8 planar faces, NOT a 6-face AABB box) and export to STL.
    let outer = ProfileLoop2d::from_segments(vec![
        ProfileSegment2d::Line {
            start: [0.0, 0.0],
            end: [40.0, 0.0],
        },
        ProfileSegment2d::Line {
            start: [40.0, 0.0],
            end: [40.0, 15.0],
        },
        ProfileSegment2d::Line {
            start: [40.0, 15.0],
            end: [15.0, 15.0],
        },
        ProfileSegment2d::Line {
            start: [15.0, 15.0],
            end: [15.0, 35.0],
        },
        ProfileSegment2d::Line {
            start: [15.0, 35.0],
            end: [0.0, 35.0],
        },
        ProfileSegment2d::Line {
            start: [0.0, 35.0],
            end: [0.0, 0.0],
        },
    ])?;
    let profile = Profile2d::xy(outer, Vec::new())?;
    let mut brep = BrepModel::new();
    let (solid, _) = extrude_profile(
        &mut brep,
        &profile,
        ExtrudeConfig::new(12.0, false, OriginFeature::new(1, 0)),
    )?;
    let tess = brep.tessellate_solid(solid, TessellationLod::Fine)?;
    let io_mesh = calibr::io::IoMesh::from_tessellated("l_bracket", &tess, None);
    let stl_bytes = calibr::io::export_stl_binary(&io_mesh)?;

    let dir = std::env::temp_dir().join(format!("calibr-app-mesh-w3-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let stl_path = dir.join("l_bracket.stl");
    std::fs::write(&stl_path, &stl_bytes)?;

    // Import STL -> scale_xyz -> convert to analytic B-Rep -> export STEP & IGES.
    let mut state = StudioState::default();
    state.open_file(&stl_path)?;
    assert_eq!(state.mesh_bodies.len(), 1);
    state.mesh_scale([1.5, 1.0, 1.2])?;
    let report = state.mesh_convert_to_brep()?;
    assert!(report.watertight, "expected watertight L-bracket B-Rep");
    assert!(
        report.plane_count >= 8,
        "expected >= 8 planar faces (non-AABB L-bracket), got {}",
        report.plane_count
    );

    let step_path = dir.join("l_bracket_scaled.step");
    let step_bytes = export_scene_with_eval_and_meshes(
        &state.scene,
        state.last_eval.as_deref(),
        &state.mesh_bodies,
        &state.converted_brep_bodies,
        "STEP AP242",
        "mm",
        &step_path,
    )?;
    assert!(step_bytes > 1000);
    let step_txt = std::fs::read_to_string(&step_path)?;
    let adv_faces = step_txt.matches("ADVANCED_FACE(").count();
    assert!(
        adv_faces >= 8,
        "expected STEP to emit >= 8 ADVANCED_FACEs (not 6-face AABB), got {adv_faces}"
    );

    let iges_path = dir.join("l_bracket_scaled.igs");
    let iges_bytes = export_scene_with_eval_and_meshes(
        &state.scene,
        state.last_eval.as_deref(),
        &state.mesh_bodies,
        &state.converted_brep_bodies,
        "IGES 5.3",
        "mm",
        &iges_path,
    )?;
    assert!(iges_bytes > 500);
    let iges_txt = std::fs::read_to_string(&iges_path)?;
    assert!(iges_txt.contains("S      1"));
    assert!(iges_txt.contains("T      1"));

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

fn stage_loft_test_sketches(state: &mut StudioState) -> Result<(), AppError> {
    use calibr::model::{CstPatch, FeatureDecl, PatchOp};
    use calibr::sketch::{Sketch2d, SketchPlane};
    use std::collections::BTreeMap;

    for (idx, z) in [0.0_f64, 20.0_f64].into_iter().enumerate() {
        let mut sk = Sketch2d::new(
            SketchPlane::from_origin_axes([0.0, 0.0, z], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
                .map_err(|e| AppError::Render(e.to_string()))?,
        );
        sk.add_line([0.0, 0.0], [20.0, 0.0], false, false)
            .map_err(|e| AppError::Render(e.to_string()))?;
        sk.add_line([20.0, 0.0], [25.0, 10.0], false, false)
            .map_err(|e| AppError::Render(e.to_string()))?;
        let json = serde_json::to_string(&sk).map_err(|e| AppError::Render(e.to_string()))?;
        let fid = state.next_feature_id();
        let mut params = BTreeMap::new();
        params.insert(
            "sketch_json".to_owned(),
            crate::state::evaluate::quote_cst_string(&json),
        );
        let decl = FeatureDecl::new(fid, "sketch", format!("LoftSec_{idx}")).with_params(params);
        state.apply_cst_patch(
            CstPatch::new(vec![PatchOp::InsertFeature {
                before: state.insert_before_feature(),
                feature: Box::new(decl),
            }]),
            "Stage surface loft section sketch",
        )?;
    }
    Ok(())
}

#[test]
fn surface_workspace_open_shell_badge_and_thicken_to_solid() -> Result<(), AppError> {
    let mut state = StudioState::default();
    state.set_workspace(WorkspaceMode::Surface);
    assert_eq!(state.workspace, WorkspaceMode::Surface);

    stage_loft_test_sketches(&mut state)?;
    let _ = state.surface_loft()?;
    let open_row = state
        .bodies
        .iter()
        .find(|b| b.is_open_surface)
        .cloned()
        .ok_or_else(|| AppError::Render("expected open surface BodyTreeRow badge".to_string()))?;
    assert!(open_row.is_open_surface);
    state.open_surface_knit_inspector(0.01);
    match state.inspector {
        InspectorPanel::SurfaceKnit {
            open_body_count, ..
        } => {
            assert!(open_body_count >= 1);
        }
        ref other => {
            return Err(AppError::Render(format!(
                "expected SurfaceKnit inspector, got {other:?}"
            )));
        }
    }

    // Thicken converts the open surface shell into a closed solid.
    let _ = state.surface_thicken(2.5)?;
    let thickened_row = state
        .bodies
        .iter()
        .find(|b| b.id == open_row.id)
        .ok_or_else(|| AppError::Render("missing thickened body row".to_string()))?;
    assert!(
        !thickened_row.is_open_surface,
        "expected thickened body to be a watertight solid (is_open_surface=false)"
    );
    Ok(())
}

#[test]
fn start_hub_opens_all_five_curated_samples_and_advances_tutorial() -> Result<(), AppError> {
    let samples = start_hub_samples();
    assert_eq!(samples.len(), 5);
    assert!(samples.iter().any(|s| s.title == "Mounting Bracket"));
    assert!(samples.iter().any(|s| s.title == "Sheet-Metal U-Bracket"));
    assert!(samples.iter().any(|s| s.title == "6061-T6 FEA L-Bracket"));
    assert!(samples.iter().any(|s| s.title == "Parametric Coin Sorter"));
    assert!(
        samples
            .iter()
            .any(|s| s.title == "Automotive Side-Mirror Housing")
    );

    let mut state = StudioState::with_start_hub();
    assert!(state.show_start_hub);

    for sample in &samples {
        state.open_start_hub();
        assert!(state.show_start_hub);
        state.open_sample(sample.id)?;
        assert!(
            !state.show_start_hub,
            "expected open_sample({}) to dismiss Start Hub",
            sample.id
        );
        let eval = state.last_eval.as_ref().ok_or_else(|| {
            AppError::Render(format!("missing PartEvaluation for sample {}", sample.id))
        })?;
        assert!(
            !eval.bodies.is_empty(),
            "expected at least one evaluated body for sample {}",
            sample.id
        );
        for body_state in eval.bodies.values() {
            body_state.solid.validate().map_err(|e| {
                AppError::Render(format!("invalid B-Rep in sample {}: {e}", sample.id))
            })?;
        }
        let (vol_cm3, _, _) = compute_scene_mass_props(&state.scene);
        assert!(
            vol_cm3 > 0.0,
            "expected positive volume for sample {}, got {vol_cm3}",
            sample.id
        );
    }

    // Verify tutorial start and step-by-step progression through completion.
    state.open_start_hub();
    assert!(state.start_tutorial("sketch-extrude"));
    assert!(!state.show_start_hub);
    let total_steps = state
        .active_tutorial
        .as_ref()
        .map_or(0, |tut| tut.steps.len());
    assert!(total_steps >= 3);
    assert_eq!(
        state.active_tutorial.as_ref().map(|tut| tut.current_step),
        Some(0)
    );
    for expected_step in 1..total_steps {
        assert!(state.advance_tutorial_step());
        assert_eq!(
            state.active_tutorial.as_ref().map(|tut| tut.current_step),
            Some(expected_step)
        );
    }
    // Advancing past the final step completes and clears active_tutorial.
    assert!(!state.advance_tutorial_step());
    assert!(state.active_tutorial.is_none());
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn open_file_async_imports_stl_in_background_and_guards_reentrancy() -> Result<(), AppError> {
    use calibr::io::{IoMesh, export_stl_binary};

    let mut model = BrepModel::new();
    let solid = model.make_box([0.0, 0.0, 0.0], [12.0, 8.0, 6.0])?;
    let tess = model.tessellate_solid(solid, TessellationLod::Fine)?;
    let io_mesh = IoMesh::from_tessellated("AsyncBox".to_string(), &tess, None);
    let stl_bytes = export_stl_binary(&io_mesh)?;

    let dir =
        std::env::temp_dir().join(format!("calibr-app-b3-async-import-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let stl_path = dir.join("async_box.stl");
    std::fs::write(&stl_path, &stl_bytes)?;

    let mut state = StudioState::default();
    state.open_file_async(stl_path.clone());
    assert!(state.import_in_progress);
    assert!(state.spawn_background_import(stl_path).is_err());

    let mut completed = false;
    let mut poll_err: Option<AppError> = None;
    for _ in 0..300 {
        match state.poll_background_import() {
            Ok(true) => {
                completed = true;
                break;
            }
            Ok(false) => std::thread::sleep(std::time::Duration::from_millis(10)),
            Err(err) => {
                poll_err = Some(err);
                break;
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    if let Some(err) = poll_err {
        return Err(err);
    }

    assert!(completed, "background STL import did not finish in time");
    assert!(!state.import_in_progress);
    assert_eq!(state.mesh_bodies.len(), 1);
    assert_eq!(state.doc_title, "async_box.stl");
    Ok(())
}

#[test]
fn with_start_hub_starts_with_true_blank_document() {
    let state = StudioState::with_start_hub();
    assert!(state.show_start_hub);
    assert_eq!(state.doc_title, "untitled.calibr");
    assert!(state.bodies.is_empty());
    assert!(state.scene.bodies.is_empty());
    assert!(state.features.is_empty());
    assert!(state.params.is_empty());
    assert!(state.history.doc.features().is_empty());
    assert!(state.last_eval.is_none());
}

#[test]
fn theme_preference_and_toggle_keep_ui_scene_and_settings_in_sync() {
    use crate::settings::ThemePreference;
    use calibr::view::ThemeMode;

    let mut state = StudioState::blank();
    assert_eq!(state.copilot.settings.studio.theme, ThemePreference::System);
    assert_eq!(state.theme, ThemeMode::Dark);
    assert_eq!(state.scene.theme, ThemeMode::Dark);

    let resolved_light =
        state.set_theme_preference(ThemePreference::System, Some(ThemeMode::Light));
    assert_eq!(resolved_light, ThemeMode::Light);
    assert_eq!(state.theme, ThemeMode::Light);
    assert_eq!(state.scene.theme, ThemeMode::Light);
    assert_eq!(state.copilot.settings.studio.theme, ThemePreference::System);

    state.toggle_theme();
    assert_eq!(state.theme, ThemeMode::Dark);
    assert_eq!(state.scene.theme, ThemeMode::Dark);
    assert_eq!(state.copilot.settings.studio.theme, ThemePreference::Dark);

    state.set_theme_preference(ThemePreference::Light, Some(ThemeMode::Dark));
    assert_eq!(state.theme, ThemeMode::Light);
    assert_eq!(state.scene.theme, ThemeMode::Light);
    assert_eq!(state.copilot.settings.studio.theme, ThemePreference::Light);
}

#[test]
fn create_new_document_for_mode_produces_blank_document_for_every_mode() -> Result<(), AppError> {
    let mut state = StudioState::with_start_hub();
    state.open_sample("mounting-bracket")?;
    assert!(!state.scene.bodies.is_empty());
    assert!(!state.features.is_empty());

    for mode in WorkspaceMode::ALL {
        state.create_new_document_for_mode(mode);
        assert!(!state.show_start_hub);
        assert_eq!(state.workspace, mode);
        assert!(
            state.doc_title.starts_with("untitled_") && state.doc_title.ends_with(".calibr"),
            "expected untitled_*.calibr title for {mode:?}, got {}",
            state.doc_title
        );
        assert!(state.bodies.is_empty(), "expected 0 body rows for {mode:?}");
        assert!(
            state.scene.bodies.is_empty(),
            "expected 0 scene bodies for {mode:?}"
        );
        assert!(
            state.features.is_empty(),
            "expected 0 feature rows for {mode:?}"
        );
        assert!(
            state.params.is_empty(),
            "expected 0 param rows for {mode:?}"
        );
        assert!(state.history.doc.features().is_empty());
        if mode == WorkspaceMode::Sketch {
            assert!(
                state.active_sketch.is_some(),
                "expected WorkspaceMode::Sketch to initialize active_sketch"
            );
            assert_eq!(
                state.scene.camera.projection,
                calibr::view::ProjectionMode::Orthographic
            );
        } else {
            assert!(
                state.active_sketch.is_none(),
                "expected non-sketch mode {mode:?} to leave active_sketch empty"
            );
        }
    }
    Ok(())
}

#[test]
fn recent_files_and_studio_preferences_sync_and_roundtrip() -> Result<(), String> {
    use std::time::{SystemTime, UNIX_EPOCH};

    use calibr::view::{NavPreset, ThemeMode};

    use crate::settings::{ThemePreference, UserSettings, nav_preset_slug};

    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "calibr-recent-prefs-test-{}-{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).map_err(|err| err.to_string())?;
    let guard = TempDirGuard(dir);
    let settings_path = guard.0.join("settings.json");

    let mut state = StudioState::blank();
    for idx in 0..10 {
        state.record_recent_file(format!("/tmp/part_{idx}.calibr"));
    }
    state.record_recent_file("/tmp/part_3.calibr".to_owned());

    let expected_recent = vec![
        "/tmp/part_3.calibr".to_owned(),
        "/tmp/part_9.calibr".to_owned(),
        "/tmp/part_8.calibr".to_owned(),
        "/tmp/part_7.calibr".to_owned(),
        "/tmp/part_6.calibr".to_owned(),
        "/tmp/part_5.calibr".to_owned(),
        "/tmp/part_4.calibr".to_owned(),
        "/tmp/part_2.calibr".to_owned(),
    ];
    assert_eq!(state.recent_files, expected_recent);
    assert_eq!(state.copilot.settings.studio.recent_files, expected_recent);

    state.set_theme_preference(ThemePreference::Light, Some(ThemeMode::Dark));
    state.set_nav_preset(NavPreset::Trackpad);
    state.set_invert_scroll_zoom(true);
    state.set_ui_zoom_percent(125);

    state.copilot.settings.save_to_path(&settings_path)?;
    let loaded = UserSettings::load_from_path(&settings_path);
    assert_eq!(loaded.studio.recent_files, expected_recent);
    assert_eq!(loaded.studio.theme, ThemePreference::Light);
    assert_eq!(
        loaded.studio.nav_preset,
        nav_preset_slug(NavPreset::Trackpad)
    );
    assert!(loaded.studio.invert_scroll_zoom);
    assert_eq!(loaded.studio.ui_zoom_percent, 125);
    Ok(())
}
