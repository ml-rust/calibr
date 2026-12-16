use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use calibr::model::BodyId;
use calibr::view::OrbitCamera;
use calibr_axp::{StudioAction, Trajectory};

use super::artifacts::{
    format_duration_mm_ss_ms, format_script_timestamp, format_srt_timestamp, render_captions_srt,
    render_voiceover_script, rgba_to_luma,
};
use super::choreography::{
    dropdown_choreography_targets, ease_out_quint, effective_glide_ticks, emit_click_frames,
    emit_glide_frames, interpolate_camera_spherical, norm3, recommended_glide_ms,
    resolve_beat4_settled_pointer, resolve_step_pointer_pos, run_dropdown_select_choreography,
    run_material_library_choreography, run_sim_face_pick_choreography,
    run_sketch_rect_drag_choreography, run_sketch_start_choreography,
    split_glide_travel_and_settle_ticks, split_glide_travel_and_settle_ticks_with_tempo, sub3,
};
use super::compiler::{apply_trajectory_camera, logical_size_from_physical};
use super::schedule::{
    DEFAULT_HEIGHT, DEFAULT_WIDTH, GLIDE_HOVER_SETTLE_TICKS, MIN_TICK_UNIT, StepSchedule,
    build_step_schedules, pace_wpm_ms, scale_ms_by_tempo, split_beat_frame_ticks,
};
use super::*;
use crate::components::CadIcon;
use crate::state::{
    OnboardingTutorial, SimBrowserSelection, SimCollectorTarget, StudioState, WorkspaceMode,
    compute_layout, face_anchor_and_normal,
};
use crate::studio_renderer::PersistentStudioRenderer;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn verify_non_black_png(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = fs::read(path)?;
    let decoder = png::Decoder::new(Cursor::new(&bytes));
    let mut reader = decoder.read_info()?;
    let buf_len = reader.output_buffer_size().ok_or("PNG buffer overflow")?;
    let mut pixels = vec![0u8; buf_len];
    let info = reader.next_frame(&mut pixels)?;
    let has_non_black = pixels[..info.buffer_size()]
        .as_chunks::<4>()
        .0
        .iter()
        .any(|px| px[0] > 0 || px[1] > 0 || px[2] > 0);
    assert!(has_non_black, "frame `{}` is solid black", path.display());
    Ok(())
}

fn parse_srt_timestamp_ms(ts: &str) -> Result<u64, Box<dyn std::error::Error>> {
    let (hms, ms_str) = ts
        .split_once(',')
        .ok_or_else(|| format!("missing ',' in SRT timestamp `{ts}`"))?;
    if ms_str.len() != 3 {
        return Err(format!("SRT milliseconds must be 3 digits in `{ts}`").into());
    }
    let mut parts = hms.split(':');
    let hh_str = parts
        .next()
        .ok_or_else(|| format!("missing hours in SRT timestamp `{ts}`"))?;
    let mm_str = parts
        .next()
        .ok_or_else(|| format!("missing minutes in SRT timestamp `{ts}`"))?;
    let ss_str = parts
        .next()
        .ok_or_else(|| format!("missing seconds in SRT timestamp `{ts}`"))?;
    if parts.next().is_some() || hh_str.len() < 2 || mm_str.len() != 2 || ss_str.len() != 2 {
        return Err(format!("invalid HH:MM:SS format in SRT timestamp `{ts}`").into());
    }
    let hh: u64 = hh_str.parse()?;
    let mm: u64 = mm_str.parse()?;
    let ss: u64 = ss_str.parse()?;
    let ms: u64 = ms_str.parse()?;
    if mm >= 60 || ss >= 60 || ms >= 1_000 {
        return Err(format!("out-of-range time field in SRT timestamp `{ts}`").into());
    }
    Ok((hh * 3_600 + mm * 60 + ss) * 1_000 + ms)
}

#[test]
fn logical_size_from_physical_validates_even_and_roundtrip() -> Result<(), String> {
    assert_eq!(logical_size_from_physical(1280, 720, 1.0)?, (1280, 720));
    assert_eq!(logical_size_from_physical(2560, 1440, 2.0)?, (1280, 720));
    assert!(logical_size_from_physical(1281, 720, 1.0).is_err());
    assert!(logical_size_from_physical(1000, 720, 3.0).is_err());
    assert!(logical_size_from_physical(1280, 720, 0.0).is_err());
    Ok(())
}

#[test]
fn format_srt_timestamp_handles_boundaries_and_hours() {
    assert_eq!(format_srt_timestamp(0), "00:00:00,000");
    assert_eq!(format_srt_timestamp(800), "00:00:00,800");
    assert_eq!(format_srt_timestamp(61_234), "00:01:01,234");
    assert_eq!(format_srt_timestamp(3_661_005), "01:01:01,005");
}

#[test]
fn render_captions_srt_skips_empty_narration_while_advancing_time() {
    use calibr_axp::{TRAJECTORY_SCHEMA_VERSION, TrajectoryStep};

    let traj = Trajectory {
        schema_version: TRAJECTORY_SCHEMA_VERSION,
        id: "srt_skip_test".to_owned(),
        title: "SRT Skip Test".to_owned(),
        description: "Verify empty narration steps advance timestamps.".to_owned(),
        resolution: None,
        ui_scale: None,
        motion_fps: None,
        pace_wpm: None,
        theme: None,
        tempo: None,
        doc_title: None,
        initial_cst: None,
        steps: vec![
            TrajectoryStep {
                chapter: "One".to_owned(),
                title: "First".to_owned(),
                narration: "  First line. ".to_owned(),
                action: StudioAction::ViewFit,
                target_semantic_id: None,
                camera: None,
                duration_ms: 800,
                motion: None,
                transition: None,
                assert: None,
            },
            TrajectoryStep {
                chapter: "One".to_owned(),
                title: "Silent".to_owned(),
                narration: "   ".to_owned(),
                action: StudioAction::ViewFit,
                target_semantic_id: None,
                camera: None,
                duration_ms: 500,
                motion: None,
                transition: None,
                assert: None,
            },
            TrajectoryStep {
                chapter: "One".to_owned(),
                title: "Third".to_owned(),
                narration: "Third line.".to_owned(),
                action: StudioAction::ViewFit,
                target_semantic_id: None,
                camera: None,
                duration_ms: 1_200,
                motion: None,
                transition: None,
                assert: None,
            },
        ],
    };

    let srt = render_captions_srt(&traj, &build_step_schedules(&traj, 1.0));
    assert_eq!(
        srt,
        "1\n00:00:00,000 --> 00:00:00,800\nFirst line.\n\n2\n00:00:01,300 --> 00:00:02,500\nThird line.\n"
    );
}

#[test]
fn step_schedule_applies_pace_wpm_scales_transitions_and_aligns_outputs() {
    use calibr_axp::{StepTransition, TRAJECTORY_SCHEMA_VERSION, TrajectoryStep};

    assert_eq!(pace_wpm_ms("one two three", None), 0);
    assert_eq!(pace_wpm_ms("   ", Some(140)), 0);
    assert_eq!(
        pace_wpm_ms(
            "one two three four five six seven eight nine ten eleven twelve thirteen fourteen",
            Some(140)
        ),
        6_800
    );

    let traj = Trajectory {
        schema_version: TRAJECTORY_SCHEMA_VERSION,
        id: "schedule_align".to_owned(),
        title: "Schedule Align".to_owned(),
        description: "Verify single schedule drives all outputs.".to_owned(),
        resolution: Some([2560, 1440]),
        ui_scale: Some(2.0),
        motion_fps: Some(60),
        pace_wpm: Some(140),
        theme: None,
        tempo: None,
        doc_title: None,
        initial_cst: None,
        steps: vec![
            TrajectoryStep {
                chapter: "01 Intro".to_owned(),
                title: "Long Narration".to_owned(),
                narration: "one two three four five six seven eight nine ten eleven twelve thirteen fourteen".to_owned(),
                action: StudioAction::ViewFit,
                target_semantic_id: None,
                camera: None,
                duration_ms: 2_000,
                motion: Some(true),
                transition: Some(StepTransition {
                    glide_ms: 300,
                    click_ms: 140,
                    camera_ms: 900,
                }),
                assert: None,
            },
            TrajectoryStep {
                chapter: "02 Fit".to_owned(),
                title: "Oversized Transition".to_owned(),
                narration: "fit".to_owned(),
                action: StudioAction::ViewFit,
                target_semantic_id: None,
                camera: None,
                duration_ms: 1_000,
                motion: Some(true),
                transition: Some(StepTransition {
                    glide_ms: 900,
                    click_ms: 500,
                    camera_ms: 900,
                }),
                assert: None,
            },
        ],
    };

    let schedules = build_step_schedules(&traj, 1.0);
    assert_eq!(schedules.len(), 2);
    assert_eq!(schedules[0].start_ticks, 0);
    assert_eq!(schedules[0].duration_ms(), 6_800);
    assert_eq!(schedules[0].frame_ticks, 1_000);
    assert_eq!(
        schedules[0].glide_ticks
            + schedules[0].click_ticks
            + schedules[0].camera_ticks
            + schedules[0].hold_ticks,
        schedules[0].total_ticks
    );
    assert!(schedules[0].hold_ticks >= schedules[0].frame_ticks);

    // Step 2: 1_000 ms floor vs 1 word at 140 wpm (ceil(60_000/140)+800 = 1_229 ms).
    assert_eq!(schedules[1].start_ticks, schedules[0].end_ticks());
    assert_eq!(schedules[1].duration_ms(), 1_229);
    assert_eq!(
        schedules[1].glide_ticks
            + schedules[1].click_ticks
            + schedules[1].camera_ticks
            + schedules[1].hold_ticks,
        schedules[1].total_ticks
    );
    assert!(schedules[1].hold_ticks >= schedules[1].frame_ticks);
    for beat in [
        schedules[0].glide_ticks,
        schedules[0].click_ticks,
        schedules[0].camera_ticks,
        schedules[1].glide_ticks,
        schedules[1].click_ticks,
        schedules[1].camera_ticks,
    ] {
        let frames = split_beat_frame_ticks(beat, schedules[0].frame_ticks);
        assert_eq!(frames.iter().sum::<u64>(), beat);
        assert!(frames.iter().all(|&t| t >= MIN_TICK_UNIT));
    }

    let srt = render_captions_srt(&traj, &schedules);
    assert!(srt.contains("00:00:00,000 --> 00:00:06,800"));
    assert!(srt.contains("00:00:06,800 --> 00:00:08,029"));

    let script = render_voiceover_script(
        &traj,
        &[],
        &schedules,
        [2560, 1440],
        Some("walkthrough.mp4"),
        "captions.srt",
    );
    assert!(script.contains("`00:08.029` (`8029 ms`)"));
    assert!(script.contains("00:00:00.000 - 00:00:06.800"));
    assert!(script.contains("00:00:06.800 - 00:00:08.029"));

    #[cfg(feature = "video-export")]
    {
        let chapters = super::compiler::build_video_chapters(
            &traj,
            &schedules,
            crate::session_recorder::SESSION_TIMEBASE_DEN,
            vidr::media::ChapterSource::Chpl,
        );
        assert_eq!(chapters.len(), 2);
        assert_eq!(chapters[0].start, 0);
        assert_eq!(chapters[0].duration, Some(408_000));
        assert_eq!(chapters[0].timescale, 60_000);
        assert_eq!(chapters[1].start, 408_000);
        assert_eq!(chapters[1].duration, Some(73_740));
    }
}

#[test]
fn spherical_camera_slerp_preserves_radius_on_180_degree_orbit() -> Result<(), String> {
    let a = OrbitCamera {
        eye: [100.0, 0.0, 20.0],
        target: [0.0, 0.0, 20.0],
        up: [0.0, 0.0, 1.0],
        fov_y: 40.0_f64.to_radians(),
        ..OrbitCamera::default()
    };
    let b = OrbitCamera {
        eye: [-100.0, 0.0, 20.0],
        target: [0.0, 0.0, 20.0],
        up: [0.0, 0.0, 1.0],
        fov_y: 50.0_f64.to_radians(),
        ..OrbitCamera::default()
    };

    for t in [0.0, 0.25, 0.5, 0.75, 1.0] {
        let cam = interpolate_camera_spherical(&a, &b, t);
        cam.validate().map_err(|err| format!("t={t}: {err}"))?;
        let dist = norm3(sub3(cam.eye, cam.target));
        assert!(
            (dist - 100.0).abs() <= 1e-9,
            "180-degree orbit at t={t} changed radius to {dist}"
        );
        let expected_fov = a.fov_y + (b.fov_y - a.fov_y) * t;
        assert!((cam.fov_y - expected_fov).abs() <= 1e-12);
    }

    let mid = interpolate_camera_spherical(&a, &b, 0.5);
    assert!(
        mid.eye[1].abs() > 99.0,
        "midpoint of 180-degree orbit must swing laterally, got {:?}",
        mid.eye
    );
    Ok(())
}

#[test]
fn recommended_glide_ms_and_ease_out_quint_behave_smoothly() {
    assert_eq!(recommended_glide_ms(0.0), 0);
    assert_eq!(recommended_glide_ms(1.99), 0);
    assert_eq!(recommended_glide_ms(f32::NAN), 0);
    assert_eq!(recommended_glide_ms(2.0), 250);
    assert_eq!(recommended_glide_ms(100.0), 320);
    assert_eq!(recommended_glide_ms(1000.0), 536);
    assert_eq!(recommended_glide_ms(2000.0), 550);

    let distances = [
        0.0_f32, 1.5, 2.0, 10.0, 50.0, 100.0, 300.0, 600.0, 1000.0, 2000.0,
    ];
    let mut prev = 0u64;
    for d in distances {
        let ms = recommended_glide_ms(d);
        assert!(
            ms >= prev,
            "recommended_glide_ms decreased at d={d}: {ms} < {prev}"
        );
        if d >= 2.0 {
            assert!((250..=550).contains(&ms));
        }
        prev = ms;
    }

    assert_eq!(ease_out_quint(0.0), 0.0);
    assert_eq!(ease_out_quint(1.0), 1.0);
    assert!(ease_out_quint(0.25) > 0.65);
    assert!(ease_out_quint(0.5) > ease_out_quint(0.25));
    assert!(ease_out_quint(0.75) > ease_out_quint(0.5));
    assert!(ease_out_quint(1.0) >= ease_out_quint(0.75));
}

#[test]
fn effective_glide_ticks_folds_hold_slack_and_reserves_hover_settle() {
    let sched = StepSchedule {
        start_ticks: 0,
        total_ticks: 300_000,
        frame_ticks: 1_000,
        glide_ticks: 30_000,
        click_ticks: 45_000,
        camera_ticks: 0,
        hold_ticks: 225_000,
        tempo: 1.0,
    };
    // dist=2000 -> travel=550 ms + 220 ms hover pause = 770 ms (46_200 ticks).
    let eff = effective_glide_ticks(sched, 500, 2000.0);
    assert_eq!(eff, 770 * MIN_TICK_UNIT);
    let (travel, settle) = split_glide_travel_and_settle_ticks(eff, sched.frame_ticks);
    assert_eq!(travel, 550 * MIN_TICK_UNIT);
    assert_eq!(settle, GLIDE_HOVER_SETTLE_TICKS);
    let remaining_hold = sched
        .total_ticks
        .saturating_sub(travel + settle + sched.click_ticks + sched.camera_ticks);
    assert!(remaining_hold >= sched.frame_ticks);
    assert_eq!(
        travel + settle + sched.click_ticks + sched.camera_ticks + remaining_hold,
        sched.total_ticks
    );

    let tight = StepSchedule {
        start_ticks: 0,
        total_ticks: 60_000,
        frame_ticks: 1_000,
        glide_ticks: 15_000,
        click_ticks: 44_000,
        camera_ticks: 0,
        hold_ticks: 1_000,
        tempo: 1.0,
    };
    let eff_tight = effective_glide_ticks(tight, 250, 2000.0);
    assert_eq!(eff_tight, 15_000);
    assert_eq!(
        eff_tight + tight.click_ticks + tight.camera_ticks + tight.frame_ticks,
        tight.total_ticks
    );
}

#[test]
fn mounting_bracket_1440p60_tutorial_validates_and_replays_cleanly()
-> Result<(), Box<dyn std::error::Error>> {
    let traj_path =
        repo_root().join("scenarios/tutorials/mounting_bracket_1440p60.trajectory.json");
    let raw = fs::read_to_string(&traj_path)?;
    let traj = Trajectory::from_json_str(&raw)?;
    validate_no_magic_demo_steps(&traj)?;
    assert_eq!(traj.resolution, Some([2560, 1440]));
    assert_eq!(traj.ui_scale, Some(2.0));
    assert_eq!(traj.motion_fps, Some(60));
    assert_eq!(traj.pace_wpm, Some(130));
    assert_eq!(traj.theme.as_deref(), Some("light"));
    assert_eq!(traj.steps.len(), 28);
    assert!(
        traj.steps
            .iter()
            .all(|step| !matches!(step.action, StudioAction::DocApplyCst { .. })),
        "honest UI tutorial must contain zero doc_apply_cst steps"
    );
    assert!(
        traj.steps
            .iter()
            .filter(|step| matches!(step.action, StudioAction::SketchDrawRect { .. }))
            .all(|step| step.motion == Some(true)),
        "all SketchDrawRect steps must enable motion: true for canvas drag"
    );
    let view_fit_idx = traj
        .steps
        .iter()
        .position(|step| matches!(step.action, StudioAction::ViewFit))
        .ok_or("missing view_fit step")?;
    let view_fit_step = &traj.steps[view_fit_idx];
    assert_eq!(view_fit_step.motion, Some(true));
    assert!(view_fit_step.camera.is_some());
    assert!(
        view_fit_step.transition.is_some_and(|tr| tr.camera_ms > 0),
        "view_fit step must animate camera orbit with camera_ms > 0"
    );

    let drawing_enter_idx = traj
        .steps
        .iter()
        .position(|step| {
            matches!(
                &step.action,
                StudioAction::WorkspaceSet { workspace }
                    if workspace.eq_ignore_ascii_case("drawing")
            )
        })
        .ok_or("missing drawing workspace entry step")?;
    assert!(
        !traj
            .steps
            .iter()
            .any(|step| matches!(step.action, StudioAction::DrawingGenerate { .. })),
        "mounting_bracket_1440p60 must not contain redundant DrawingGenerate after auto-projecting Drawing entry"
    );
    assert_eq!(
        traj.steps[drawing_enter_idx].target_semantic_id.as_deref(),
        Some("rail.drawing")
    );
    assert!(
        traj.steps.iter().all(|step| {
            let tid = step.target_semantic_id.as_deref().unwrap_or("");
            !tid.starts_with("workspace.")
                && tid != "topbar.workspace-switcher"
                && tid != "tool.fea"
        }),
        "mounting_bracket_1440p60 must not contain stale v0.1 target_semantic_id values"
    );
    assert!(
        traj.steps
            .iter()
            .filter(|step| matches!(
                step.action,
                StudioAction::SketchStart { .. }
                    | StudioAction::WorkspaceSet { .. }
                    | StudioAction::SimApplyMaterial { .. }
                    | StudioAction::SimSetFixedSupport { .. }
                    | StudioAction::SimSetLoad { .. }
            ))
            .all(|step| step.motion == Some(true)),
        "SketchStart, WorkspaceSet, SimApplyMaterial, SimSetFixedSupport, and SimSetLoad must enable motion: true"
    );

    let schedules = build_step_schedules(&traj, 1.0);
    for (step, sched) in traj.steps.iter().zip(schedules.iter()) {
        assert_eq!(
            sched.glide_ticks + sched.click_ticks + sched.camera_ticks + sched.hold_ticks,
            sched.total_ticks
        );
        assert!(sched.hold_ticks >= sched.frame_ticks.min(sched.total_ticks));
        let target_id = step
            .target_semantic_id
            .as_deref()
            .ok_or_else(|| format!("tutorial step `{}` missing target_semantic_id", step.title))?;
        assert!(
            !target_id.trim().is_empty(),
            "tutorial step `{}` has blank target_semantic_id",
            step.title
        );
        let tr = step
            .transition
            .ok_or("targeted tutorial step missing transition")?;
        assert_eq!(tr.glide_ms, 450);
        assert_eq!(tr.click_ms, 650);
        let max_glide = effective_glide_ticks(*sched, tr.glide_ms, 2000.0);
        assert_eq!(max_glide, 770 * MIN_TICK_UNIT);
        let (travel, settle) = split_glide_travel_and_settle_ticks(max_glide, sched.frame_ticks);
        assert_eq!(travel, 550 * MIN_TICK_UNIT);
        assert_eq!(settle, GLIDE_HOVER_SETTLE_TICKS);
        let spent = travel + settle + sched.click_ticks + sched.camera_ticks;
        let remaining_hold = sched.total_ticks.saturating_sub(spent);
        assert!(remaining_hold >= sched.frame_ticks);
        assert_eq!(spent + remaining_hold, sched.total_ticks);
    }
    let total_ms = schedules.last().map_or(0, |s| s.end_ms());
    assert!(
        (185_000..=230_000).contains(&total_ms),
        "expected natural human-paced 1440p60 UI tutorial duration in [185s, 230s], got {total_ms} ms"
    );

    let out_dir = std::env::temp_dir().join(format!(
        "calibr_tutorial_1440p60_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&out_dir);
    let opts = CompileTrajectoryOptions {
        out_dir: out_dir.clone(),
        video: TrajectoryVideoMode::None,
        reference_frames_dir: None,
        strict_demo: true,
        tempo: None,
    };
    let report = compile_trajectory_file(&traj_path, &opts)?;
    assert!(
        report.passed,
        "1440p60 tutorial failed assertions: {:?}",
        report.steps
    );
    assert_eq!(report.failed_steps, 0);
    assert_eq!(report.total_steps, 28);
    for step in &report.steps {
        verify_non_black_png(&out_dir.join(&step.frame_path))?;
    }
    let step_pre_drawing_png =
        fs::read(out_dir.join(&report.steps[drawing_enter_idx - 1].frame_path))?;
    let step_drawing_enter_png =
        fs::read(out_dir.join(&report.steps[drawing_enter_idx].frame_path))?;
    assert_ne!(
        step_pre_drawing_png, step_drawing_enter_png,
        "drawing entry frame must differ from previous FEA frame"
    );
    let step_pre_fit_png = fs::read(out_dir.join(&report.steps[view_fit_idx - 1].frame_path))?;
    let step_view_fit_png = fs::read(out_dir.join(&report.steps[view_fit_idx].frame_path))?;
    assert_ne!(
        step_pre_fit_png, step_view_fit_png,
        "view_fit frame must be visually distinct from previous step frame"
    );
    let _ = fs::remove_dir_all(&out_dir);
    Ok(())
}

#[test]
fn compile_trajectory_light_theme_renders_brighter_than_dark_theme()
-> Result<(), Box<dyn std::error::Error>> {
    use calibr_axp::{TRAJECTORY_SCHEMA_VERSION, TrajectoryStep};

    let mean_luma = |png_path: &Path| -> Result<f64, Box<dyn std::error::Error>> {
        let bytes = fs::read(png_path)?;
        let mut reader = png::Decoder::new(Cursor::new(&bytes)).read_info()?;
        let buf_len = reader.output_buffer_size().ok_or("PNG buffer overflow")?;
        let mut pixels = vec![0u8; buf_len];
        let info = reader.next_frame(&mut pixels)?;
        let luma = rgba_to_luma(&pixels[..info.buffer_size()]);
        let sum: f64 = luma.iter().sum();
        Ok(sum / (luma.len().max(1) as f64))
    };

    let make_traj = |theme: &str| Trajectory {
        schema_version: TRAJECTORY_SCHEMA_VERSION,
        id: format!("theme_check_{theme}"),
        title: "Theme Check".to_owned(),
        description: "Compare rendered luminance across light and dark themes.".to_owned(),
        resolution: Some([640, 360]),
        ui_scale: Some(1.0),
        motion_fps: Some(60),
        pace_wpm: None,
        theme: Some(theme.to_owned()),
        tempo: None,
        doc_title: None,
        initial_cst: None,
        steps: vec![TrajectoryStep {
            chapter: "01 Setup".to_owned(),
            title: "Part Workspace".to_owned(),
            narration: "Open Part workspace.".to_owned(),
            action: StudioAction::WorkspaceSet {
                workspace: "part".to_owned(),
            },
            target_semantic_id: None,
            camera: None,
            duration_ms: 800,
            motion: Some(false),
            transition: None,
            assert: None,
        }],
    };

    let out_light = std::env::temp_dir().join(format!("calibr_theme_light_{}", std::process::id()));
    let out_dark = std::env::temp_dir().join(format!("calibr_theme_dark_{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_light);
    let _ = fs::remove_dir_all(&out_dark);

    let light_report = compile_trajectory(
        &make_traj("light"),
        &CompileTrajectoryOptions {
            out_dir: out_light.clone(),
            video: TrajectoryVideoMode::None,
            reference_frames_dir: None,
            strict_demo: false,
            tempo: None,
        },
    )?;
    let dark_report = compile_trajectory(
        &make_traj("dark"),
        &CompileTrajectoryOptions {
            out_dir: out_dark.clone(),
            video: TrajectoryVideoMode::None,
            reference_frames_dir: None,
            strict_demo: false,
            tempo: None,
        },
    )?;

    let light_luma = mean_luma(&out_light.join(&light_report.steps[0].frame_path))?;
    let dark_luma = mean_luma(&out_dark.join(&dark_report.steps[0].frame_path))?;
    assert!(
        light_luma > dark_luma + 60.0 && light_luma > 150.0,
        "expected light theme luminance ({light_luma:.1}) significantly brighter than dark ({dark_luma:.1})"
    );

    let _ = fs::remove_dir_all(&out_light);
    let _ = fs::remove_dir_all(&out_dark);
    Ok(())
}

#[test]
fn public_trajectories_compile_cleanly_for_ci_docs_and_tutorial()
-> Result<(), Box<dyn std::error::Error>> {
    let public_dir = repo_root().join("scenarios/public");
    let mut traj_paths = Vec::new();
    for entry in fs::read_dir(&public_dir)? {
        let path = entry?.path();
        if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".trajectory.json"))
        {
            traj_paths.push(path);
        }
    }
    traj_paths.sort();
    assert!(
        !traj_paths.is_empty(),
        "expected at least one .trajectory.json"
    );

    for traj_path in traj_paths {
        let traj_raw = fs::read_to_string(&traj_path)?;
        let trajectory = Trajectory::from_json_str(&traj_raw)?;

        let out_dir = std::env::temp_dir().join(format!(
            "calibr_traj_test_{}_{}",
            std::process::id(),
            traj_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("traj")
        ));
        let _ = fs::remove_dir_all(&out_dir);

        #[cfg(feature = "video-export")]
        let video_mode = TrajectoryVideoMode::Mp4;
        #[cfg(not(feature = "video-export"))]
        let video_mode = TrajectoryVideoMode::None;

        let opts = CompileTrajectoryOptions {
            out_dir: out_dir.clone(),
            video: video_mode,
            reference_frames_dir: None,
            strict_demo: false,
            tempo: None,
        };
        let report = compile_trajectory_file(&traj_path, &opts)
            .map_err(|err| format!("compile `{}` failed: {err}", traj_path.display()))?;
        assert!(
            report.passed,
            "trajectory `{}` failed assertions: {:?}",
            report.id, report.steps
        );
        assert_eq!(report.failed_steps, 0);
        assert_eq!(report.captions_path, "captions.srt");
        assert_eq!(report.script_path, "script.md");
        assert!(out_dir.join(&report.guide_path).is_file());
        assert!(out_dir.join(&report.captions_path).is_file());
        assert!(out_dir.join(&report.script_path).is_file());
        assert!(out_dir.join("report.json").is_file());

        let guide_text = fs::read_to_string(out_dir.join(&report.guide_path))?;
        assert!(guide_text.contains("## "));
        assert!(guide_text.contains("!["));

        let total_duration_ms: u64 = report.steps.iter().map(|s| s.duration_ms).sum();

        let srt_text = fs::read_to_string(out_dir.join(&report.captions_path))?;
        let cues: Vec<&str> = srt_text
            .trim_end()
            .split("\n\n")
            .filter(|b| !b.is_empty())
            .collect();
        let spoken_steps: Vec<(u64, u64, &str)> = {
            let mut out = Vec::new();
            let mut cursor = 0u64;
            for step in &trajectory.steps {
                let end = cursor.saturating_add(step.duration_ms);
                let trimmed = step.narration.trim();
                if !trimmed.is_empty() {
                    out.push((cursor, end, trimmed));
                }
                cursor = end;
            }
            out
        };
        assert_eq!(cues.len(), spoken_steps.len());

        let mut cue_duration_sum_ms = 0u64;
        for (cue_idx, cue_block) in cues.iter().enumerate() {
            let mut lines = cue_block.lines();
            let num_line = lines.next().ok_or("missing SRT cue number")?;
            assert_eq!(num_line, (cue_idx + 1).to_string());
            let timing_line = lines.next().ok_or("missing SRT timing line")?;
            let (start_str, end_str) = timing_line
                .split_once(" --> ")
                .ok_or("missing ' --> ' in SRT timing line")?;
            let start_ms = parse_srt_timestamp_ms(start_str)?;
            let end_ms = parse_srt_timestamp_ms(end_str)?;
            let (exp_start, exp_end, exp_text) = spoken_steps[cue_idx];
            assert_eq!(start_ms, exp_start);
            assert_eq!(end_ms, exp_end);
            assert!(end_ms > start_ms);
            cue_duration_sum_ms += end_ms.saturating_sub(start_ms);
            let body: Vec<&str> = lines.collect();
            assert_eq!(body.join("\n"), exp_text);
        }
        assert_eq!(cue_duration_sum_ms, total_duration_ms);

        let script_text = fs::read_to_string(out_dir.join(&report.script_path))?;
        assert!(script_text.contains(&format!("# {}", trajectory.title)));
        assert!(script_text.contains(&trajectory.description));
        assert!(script_text.contains(&format_duration_mm_ss_ms(total_duration_ms)));
        let [res_w, res_h] = trajectory
            .resolution
            .unwrap_or([DEFAULT_WIDTH, DEFAULT_HEIGHT]);
        assert!(script_text.contains(&format!("{res_w}x{res_h}")));
        assert!(script_text.contains(&report.captions_path));
        if let Some(video_rel) = &report.video_path {
            assert!(script_text.contains(video_rel));
        }
        let mut step_cursor_ms = 0u64;
        for (idx, step) in trajectory.steps.iter().enumerate() {
            let step_end_ms = step_cursor_ms.saturating_add(step.duration_ms);
            assert!(script_text.contains(&format!("## {}", step.chapter)));
            assert!(script_text.contains(&format!("### Step {}: {}", idx + 1, step.title)));
            assert!(script_text.contains(&format!(
                "{} - {}",
                format_script_timestamp(step_cursor_ms),
                format_script_timestamp(step_end_ms)
            )));
            assert!(script_text.contains(&format!("{} ms", step.duration_ms)));
            for line in step.narration.trim().lines() {
                assert!(script_text.contains(line.trim_end()));
            }
            assert!(script_text.contains(step.action.action_name()));
            if let Some(target_id) = &step.target_semantic_id {
                assert!(script_text.contains("Spotlight"));
                assert!(script_text.contains(target_id));
            }
            if let Some(cam) = &step.camera {
                assert!(script_text.contains("Camera"));
                assert!(script_text.contains(&format!("{:?}", cam.eye)));
                assert!(script_text.contains(&format!("{:?}", cam.target)));
            }
            assert!(script_text.contains("Motion"));
            assert!(script_text.contains(&format!("frames/step-{:02}.png", idx + 1)));
            step_cursor_ms = step_end_ms;
        }

        let tutorial_raw = fs::read_to_string(out_dir.join(&report.tutorial_path))?;
        let tutorial = OnboardingTutorial::from_json(&tutorial_raw)?;
        assert_eq!(tutorial.steps.len(), report.total_steps);

        for step in &report.steps {
            let frame_path = out_dir.join(&step.frame_path);
            assert!(frame_path.is_file());
            verify_non_black_png(&frame_path)?;
        }

        #[cfg(feature = "video-export")]
        {
            let rel_video = report
                .video_path
                .as_deref()
                .ok_or("expected video_path with video-export enabled")?;
            let video_abs = out_dir.join(rel_video);
            assert!(video_abs.is_file());
            let input = vidr::media::Input::open(&video_abs)?;
            let chapters = match &input {
                vidr::media::Input::Mp4 { demuxer, .. } => demuxer.chapters(),
                vidr::media::Input::Mkv { demuxer, .. } => demuxer.chapters(),
                _ => &[],
            };
            assert!(
                chapters.len() >= 2,
                "expected multiple video chapters in `{}`",
                video_abs.display()
            );
        }

        let _ = fs::remove_dir_all(&out_dir);
    }
    Ok(())
}

#[test]
fn project_sketch_uv_to_physical_maps_sketch_plane_to_viewport_pixels() -> Result<(), String> {
    let mut state = StudioState::blank();
    assert!(
        project_sketch_uv_to_physical(&state, &compute_layout(&state, 1280, 720), 2.0, [0.0, 0.0])
            .is_none(),
        "must return None without an active sketch"
    );

    state
        .dispatch_action(&StudioAction::SketchStart {
            plane: Some("xy".to_owned()),
            offset_mm: Some(0.0),
            body_id: None,
            face_index: None,
        })
        .map_err(|err| format!("sketch_start failed: {err}"))?;
    let metrics = compute_layout(&state, 1280, 720);
    let [vx, vy, vw, vh] = metrics.viewport_rect;
    state.set_viewport_size(vw, vh);

    let p0 = project_sketch_uv_to_physical(&state, &metrics, 2.0, [0.0, 0.0])
        .ok_or("failed to project sketch origin")?;
    let p1 = project_sketch_uv_to_physical(&state, &metrics, 2.0, [80.0, 40.0])
        .ok_or("failed to project sketch corner")?;

    let min_x = (vx as f32) * 2.0;
    let max_x = ((vx + vw) as f32) * 2.0;
    let min_y = (vy as f32) * 2.0;
    let max_y = ((vy + vh) as f32) * 2.0;
    assert!(p0[0] >= min_x && p0[0] <= max_x && p0[1] >= min_y && p0[1] <= max_y);
    assert!(p1[0] >= min_x && p1[0] <= max_x && p1[1] >= min_y && p1[1] <= max_y);
    assert!(
        (p1[0] - p0[0]).hypot(p1[1] - p0[1]) > 20.0,
        "projected corners must be well separated in physical viewport pixels: {p0:?} vs {p1:?}"
    );
    Ok(())
}

#[test]
fn sketch_draw_rect_canvas_drag_emits_rubber_band_frames_and_live_dims() -> Result<(), String> {
    let mut state = StudioState::blank();
    state
        .dispatch_action(&StudioAction::SketchStart {
            plane: Some("xy".to_owned()),
            offset_mm: Some(0.0),
            body_id: None,
            face_index: None,
        })
        .map_err(|err| format!("sketch_start failed: {err}"))?;
    let metrics = compute_layout(&state, 1280, 720);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let mut renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;

    let sched = StepSchedule {
        start_ticks: 0,
        total_ticks: 240_000,
        frame_ticks: 1_000,
        glide_ticks: 30_000,
        click_ticks: 45_000,
        camera_ticks: 0,
        hold_ticks: 165_000,
        tempo: 1.0,
    };

    let mut drag_hovers = Vec::new();
    let mut drag_frames = Vec::new();
    let outcome = run_sketch_rect_drag_choreography(
        &mut renderer,
        &mut state,
        1280,
        720,
        1.0,
        sched,
        Some("tool.rect"),
        [0.0, 0.0],
        [80.0, 40.0],
        None,
        |rgba, _fticks, st, _ptr| {
            if st.sketch_draw_anchor.is_some()
                && let Some(hover) = st.sketch_hover_point
            {
                assert_eq!(st.sketch_draw_anchor, Some([0.0, 0.0]));
                drag_hovers.push(hover);
                drag_frames.push(rgba.to_vec());
            }
            Ok(())
        },
    )?;

    assert!(outcome.spent_ticks > 0 && outcome.spent_ticks < sched.total_ticks);
    assert!(outcome.end_pointer.is_some());
    assert_eq!(state.active_tool, Some(CadIcon::Rectangle));
    assert!(
        drag_hovers.len() >= 10,
        "expected >= 10 intermediate rubber-band drag frames, got {}",
        drag_hovers.len()
    );
    assert!(
        drag_hovers
            .first()
            .is_some_and(|p| p[0] > 0.0 && p[1] > 0.0)
    );
    assert!(
        drag_hovers
            .last()
            .is_some_and(|p| (p[0] - 80.0).abs() < 1e-6 && (p[1] - 40.0).abs() < 1e-6)
    );
    assert_ne!(
        drag_frames[0],
        drag_frames[drag_frames.len() - 1],
        "intermediate rubber-band drag frames must render changing preview/live-dims pixels"
    );
    assert!(state.sketch_draw_anchor.is_none());
    assert!(state.sketch_hover_point.is_none());

    state
        .dispatch_action(&StudioAction::SketchDrawRect {
            min: [0.0, 0.0],
            max: [80.0, 40.0],
        })
        .map_err(|err| format!("SketchDrawRect commit failed: {err}"))?;
    let (sketch, _) = state
        .active_sketch
        .as_ref()
        .ok_or("missing active sketch")?;
    assert_eq!(sketch.segments.len(), 4);
    Ok(())
}

#[test]
fn focused_semantic_id_drives_focus_ring_clears_and_roundtrips_tabs() -> Result<(), String> {
    let mut state = StudioState::blank();
    state
        .dispatch_action(&StudioAction::FeatureBuilderOpen {
            kind: "extrude".to_owned(),
        })
        .map_err(|err| format!("open builder failed: {err}"))?;
    state.focused_semantic_id = Some("feature.primary".to_owned());

    let mut focused_renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
    assert!(
        focused_renderer
            .element_rect_physical("feature.primary")
            .is_some()
    );

    let mut unfocus_state = state.clone();
    unfocus_state.focused_semantic_id = None;
    let mut unfocused_renderer = PersistentStudioRenderer::new(&unfocus_state, 1280, 720, 1.0)?;
    assert_ne!(
        focused_renderer.render_frame(&state, false, None)?,
        unfocused_renderer.render_frame(&unfocus_state, false, None)?,
        "focused_semantic_id must visually update UnitExprInput focus ring/caret"
    );

    // Tab switch roundtrips focused_semantic_id cleanly.
    let tab1 = state.new_document_tab();
    assert_eq!(state.focused_semantic_id, None);
    assert!(state.switch_document_tab(0));
    assert_eq!(
        state.focused_semantic_id.as_deref(),
        Some("feature.primary")
    );
    assert!(state.switch_document_tab(tab1));
    assert_eq!(state.focused_semantic_id, None);
    assert!(state.switch_document_tab(0));

    // FeatureBuilderClose and workspace switch clear focused_semantic_id.
    state
        .dispatch_action(&StudioAction::FeatureBuilderClose)
        .map_err(|err| format!("close builder failed: {err}"))?;
    assert_eq!(state.focused_semantic_id, None);

    state.focused_semantic_id = Some("feature.primary".to_owned());
    state.set_workspace(WorkspaceMode::Sim);
    assert_eq!(state.focused_semantic_id, None);
    Ok(())
}

#[test]
fn beat4_settled_pointer_returns_none_after_panel_close() -> Result<(), String> {
    let mut state = StudioState::blank();
    state
        .dispatch_action(&StudioAction::SketchStart {
            plane: Some("xy".to_owned()),
            offset_mm: Some(0.0),
            body_id: None,
            face_index: None,
        })
        .map_err(|err| format!("sketch_start failed: {err}"))?;
    state
        .dispatch_action(&StudioAction::SketchDrawRect {
            min: [0.0, 0.0],
            max: [40.0, 20.0],
        })
        .map_err(|err| format!("sketch_draw_rect failed: {err}"))?;
    state
        .dispatch_action(&StudioAction::SketchFinish { discard: false })
        .map_err(|err| format!("sketch_finish failed: {err}"))?;
    state
        .dispatch_action(&StudioAction::FeatureBuilderOpen {
            kind: "extrude".to_owned(),
        })
        .map_err(|err| format!("open builder failed: {err}"))?;

    let metrics = compute_layout(&state, 1280, 720);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let mut renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
    let (phys_w, phys_h) = renderer.physical_dimensions();
    let pre_apply_pos =
        resolve_step_pointer_pos(&renderer, &state, phys_w, phys_h, 1.0, "feature.apply");
    assert!(
        pre_apply_pos.is_some(),
        "feature.apply must resolve while FeatureBuilder is open"
    );

    state
        .dispatch_action(&StudioAction::FeatureBuilderApply)
        .map_err(|err| format!("feature_builder_apply failed: {err}"))?;

    let settled = resolve_beat4_settled_pointer(
        &mut renderer,
        &state,
        phys_w,
        phys_h,
        1.0,
        Some("feature.apply"),
        None,
    )?;
    assert_eq!(
        settled, None,
        "Beat 4 must return None (no ghost cursor) once FeatureBuilderApply closes the panel"
    );
    Ok(())
}

#[test]
fn trajectory_choreographies_open_popovers_show_datum_triad_and_pick_3d_faces() -> Result<(), String>
{
    let mut state = StudioState::blank();
    let metrics = compute_layout(&state, 1280, 720);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let mut renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;

    let sched = StepSchedule {
        start_ticks: 0,
        total_ticks: 240_000,
        frame_ticks: 1_000,
        glide_ticks: 27_000,
        click_ticks: 39_000,
        camera_ticks: 0,
        hold_ticks: 174_000,
        tempo: 1.0,
    };

    // 1. SketchStart choreography enters pending_sketch_plane_pick datum triad + focuses offset.
    let mut saw_datum_triad = false;
    let mut saw_offset_focus = false;
    let sketch_out = run_sketch_start_choreography(
        &mut renderer,
        &mut state,
        1280,
        720,
        1.0,
        sched,
        "xy",
        Some(10.0),
        None,
        |_rgba, _fticks, st, _ptr| {
            if st.pending_sketch_plane_pick {
                saw_datum_triad = true;
            }
            if st.focused_semantic_id.as_deref() == Some("sketch.pick_plane.offset") {
                saw_offset_focus = true;
            }
            Ok(())
        },
    )?;
    assert!(sketch_out.spent_ticks > 0);
    assert!(
        saw_datum_triad,
        "expected pending_sketch_plane_pick triad hold"
    );
    assert!(
        saw_offset_focus,
        "expected sketch.pick_plane.offset focus hold"
    );

    // Build a solid bracket via mounting-bracket sample for Sim + dropdown tests.
    let mut sim_state = StudioState::blank();
    sim_state
        .open_sample("mounting-bracket")
        .map_err(|e| format!("open sample failed: {e}"))?;
    let sim_metrics = compute_layout(&sim_state, 1280, 720);
    sim_state.set_viewport_size(sim_metrics.viewport_rect[2], sim_metrics.viewport_rect[3]);
    let mut sim_renderer = PersistentStudioRenderer::new(&sim_state, 1280, 720, 1.0)?;

    // 2. WorkspaceSet clicks rail.sim directly without opening any switcher popover.
    assert_eq!(
        dropdown_choreography_targets(&StudioAction::WorkspaceSet {
            workspace: "simulation".to_owned(),
        }),
        None,
        "WorkspaceSet must click rail.sim directly without dropdown choreography"
    );
    let rail_sim_rect = sim_renderer
        .element_rect_physical("rail.sim")
        .ok_or("missing rail.sim in WorkspaceRail")?;
    let rail_sim_pos =
        resolve_step_pointer_pos(&sim_renderer, &sim_state, 1280, 720, 1.0, "rail.sim")
            .ok_or("failed to resolve rail.sim pointer pos")?;
    assert!(
        rail_sim_pos[0] >= rail_sim_rect[0]
            && rail_sim_pos[0] <= rail_sim_rect[0] + rail_sim_rect[2]
            && rail_sim_pos[1] >= rail_sim_rect[1]
            && rail_sim_pos[1] <= rail_sim_rect[1] + rail_sim_rect[3],
        "expected rail.sim pointer {rail_sim_pos:?} inside {rail_sim_rect:?}"
    );
    let ws_glide = emit_glide_frames(
        &mut sim_renderer,
        &sim_state,
        [640.0, 360.0],
        rail_sim_pos,
        sched.glide_ticks,
        0,
        sched.frame_ticks,
        |_rgba, _fticks, _ptr| Ok(()),
    )?;
    let ws_click = emit_click_frames(
        &mut sim_renderer,
        &sim_state,
        rail_sim_pos,
        sched.click_ticks,
        sched.frame_ticks,
        |_rgba, _fticks, _ptr| Ok(()),
    )?;
    assert!(ws_glide > 0 && ws_click > 0);
    assert!(sim_state.open_popover_id.is_none());

    sim_state
        .dispatch_action(&StudioAction::WorkspaceSet {
            workspace: "simulation".to_owned(),
        })
        .map_err(|e| format!("WorkspaceSet failed: {e}"))?;
    sim_state
        .dispatch_action(&StudioAction::SimOpenSetup)
        .map_err(|e| format!("SimOpenSetup failed: {e}"))?;

    // 3. SimApplyMaterial choreography selects Material(0), opens material_library_modal, filters Metals, selects sim.mat.al_6061_t6, and clicks Apply.
    let mut saw_mat_selection = false;
    let mut saw_mat_modal = false;
    let mut saw_metals_filter = false;
    let mut saw_al_preview = false;
    let mat_out = run_material_library_choreography(
        &mut sim_renderer,
        &mut sim_state,
        1280,
        720,
        1.0,
        sched,
        "al_6061_t6",
        None,
        |_rgba, _fticks, st, _ptr| {
            if st.sim_setup.selected_node == SimBrowserSelection::Material(0) {
                saw_mat_selection = true;
            }
            if st.material_library_modal.open {
                saw_mat_modal = true;
                if st.material_library_modal.category == "metals" {
                    saw_metals_filter = true;
                }
                if st.material_library_modal.preview_slug == "al_6061_t6" {
                    saw_al_preview = true;
                }
            }
            Ok(())
        },
    )?;
    assert!(mat_out.spent_ticks > 0);
    assert!(
        saw_mat_selection,
        "expected Material(0) selection before clicking sim.material"
    );
    assert!(saw_mat_modal, "expected material_library_modal open hold");
    assert!(
        saw_metals_filter,
        "expected sim.material.cat.metals category filter hold"
    );
    assert!(
        saw_al_preview,
        "expected sim.mat.al_6061_t6 selection preview hold"
    );
    assert!(!sim_state.material_library_modal.open);
    sim_state.material_library_modal.open = true;
    let _ = sim_renderer.render_frame(&sim_state, false, None)?;
    let apply_rect = sim_renderer
        .element_rect_physical("sim.material.apply")
        .ok_or("missing sim.material.apply")?;
    let end_ptr = mat_out
        .end_pointer
        .ok_or("missing end_pointer from SimApplyMaterial choreography")?;
    assert!(
        end_ptr[0] >= apply_rect[0]
            && end_ptr[0] <= apply_rect[0] + apply_rect[2]
            && end_ptr[1] >= apply_rect[1]
            && end_ptr[1] <= apply_rect[1] + apply_rect[3],
        "expected final click {end_ptr:?} inside sim.material.apply {apply_rect:?}"
    );
    sim_state.material_library_modal.open = false;

    // 4. SimGenerateMesh popover choreography opens sim.browser.mesh.more and locates sim.mesh.
    assert_eq!(
        dropdown_choreography_targets(&StudioAction::SimGenerateMesh),
        Some(("sim.browser.mesh.more", "sim.mesh".to_owned()))
    );
    let mut saw_mesh_popover = false;
    let mesh_out = run_dropdown_select_choreography(
        &mut sim_renderer,
        &mut sim_state,
        1280,
        720,
        1.0,
        sched,
        "sim.browser.mesh.more",
        "sim.mesh",
        mat_out.end_pointer,
        |_rgba, _fticks, st, _ptr| {
            if st.open_popover_id.as_deref() == Some("sim.browser.mesh.more") {
                saw_mesh_popover = true;
            }
            Ok(())
        },
    )?;
    assert!(mesh_out.spent_ticks > 0);
    assert!(
        saw_mesh_popover,
        "expected sim.browser.mesh.more open popover"
    );
    assert!(sim_state.open_popover_id.is_none());
    assert_eq!(
        sim_state.sim_setup.selected_node,
        SimBrowserSelection::GlobalMesh
    );
    sim_state.open_popover_id = Some("sim.browser.mesh.more".to_owned());
    let _ = sim_renderer.render_frame(&sim_state, false, None)?;
    let sim_mesh_rect = sim_renderer
        .element_rect_physical("sim.mesh")
        .ok_or("missing sim.mesh inside sim.browser.mesh.more popover")?;
    let mesh_end_ptr = mesh_out
        .end_pointer
        .ok_or("missing end_pointer from SimGenerateMesh choreography")?;
    assert!(
        mesh_end_ptr[0] >= sim_mesh_rect[0]
            && mesh_end_ptr[0] <= sim_mesh_rect[0] + sim_mesh_rect[2]
            && mesh_end_ptr[1] >= sim_mesh_rect[1]
            && mesh_end_ptr[1] <= sim_mesh_rect[1] + sim_mesh_rect[3],
        "expected final click {mesh_end_ptr:?} inside sim.mesh {sim_mesh_rect:?}"
    );
    sim_state.open_popover_id = None;

    // 5. SimSetFixedSupport face-pick choreography selects Support(0), activates collector, and projects X-min face centroid.
    let mut saw_support_selection = false;
    let mut saw_collector_ring = false;
    let face_out = run_sim_face_pick_choreography(
        &mut sim_renderer,
        &mut sim_state,
        1280,
        720,
        1.0,
        sched,
        "sim.fixed_set",
        SimCollectorTarget::Fixed,
        "X-min",
        mesh_out.end_pointer,
        |_rgba, _fticks, st, _ptr| {
            if st.sim_setup.selected_node == SimBrowserSelection::Support(0) {
                saw_support_selection = true;
            }
            if st.active_sim_collector == Some(SimCollectorTarget::Fixed) {
                saw_collector_ring = true;
            }
            Ok(())
        },
    )?;
    assert!(face_out.spent_ticks > 0);
    assert!(
        saw_support_selection,
        "expected Support(0) selection before clicking sim.fixed_set"
    );
    assert!(saw_collector_ring, "expected active_sim_collector ring");
    assert!(sim_state.active_sim_collector.is_none());
    let (x_min_world, _) =
        face_anchor_and_normal(&sim_state.scene, "X-min").ok_or("missing X-min anchor")?;
    let sim_vp = compute_layout(&sim_state, 1280, 720);
    assert!(project_world_to_physical(&sim_state, &sim_vp, 1.0, x_min_world).is_some());

    // 6. SimSetLoad face-pick choreography selects Load(0), activates collector, and locates sim.load_set.
    let mut saw_load_selection = false;
    let mut saw_load_collector = false;
    let load_out = run_sim_face_pick_choreography(
        &mut sim_renderer,
        &mut sim_state,
        1280,
        720,
        1.0,
        sched,
        "sim.load_set",
        SimCollectorTarget::Load,
        "X-max",
        face_out.end_pointer,
        |_rgba, _fticks, st, _ptr| {
            if st.sim_setup.selected_node == SimBrowserSelection::Load(0) {
                saw_load_selection = true;
            }
            if st.active_sim_collector == Some(SimCollectorTarget::Load) {
                saw_load_collector = true;
            }
            Ok(())
        },
    )?;
    assert!(load_out.spent_ticks > 0);
    assert!(
        saw_load_selection,
        "expected Load(0) selection before clicking sim.load_set"
    );
    assert!(
        saw_load_collector,
        "expected Load active_sim_collector ring"
    );
    assert!(sim_state.active_sim_collector.is_none());
    Ok(())
}

#[test]
fn sim_face_pick_projects_onto_visible_face_in_mounting_bracket_tutorial()
-> Result<(), Box<dyn std::error::Error>> {
    let traj_path =
        repo_root().join("scenarios/tutorials/mounting_bracket_1440p60.trajectory.json");
    let raw = fs::read_to_string(&traj_path)?;
    let traj = Trajectory::from_json_str(&raw)?;
    let mut state = StudioState::blank();
    let logical_w = 1280u32;
    let logical_h = 720u32;
    let scale = 2.0f32;
    for step in traj.steps.iter().take(24) {
        state
            .dispatch_action(&step.action)
            .map_err(|e| format!("step `{}` failed: {e}", step.title))?;
        if let Some(cam) = &step.camera {
            apply_trajectory_camera(&mut state, cam)?;
        }
    }
    let metrics = compute_layout(&state, logical_w, logical_h);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let renderer = PersistentStudioRenderer::new(&state, logical_w, logical_h, scale)?;
    let dom_vp = renderer
        .element_rect_physical("viewport.surface")
        .ok_or("missing viewport.surface DOM rect")?;
    let (xmin_pt, _) =
        face_anchor_and_normal(&state.scene, "X-min").ok_or("missing X-min anchor")?;
    let (xmax_pt, _) =
        face_anchor_and_normal(&state.scene, "X-max").ok_or("missing X-max anchor")?;
    let xmin_px = project_world_to_physical(&state, &metrics, scale, xmin_pt)
        .ok_or("X-min did not project")?;
    let xmax_px = project_world_to_physical(&state, &metrics, scale, xmax_pt)
        .ok_or("X-max did not project")?;
    for (name, px) in [("X-min", xmin_px), ("X-max", xmax_px)] {
        assert!(
            px[0] > dom_vp[0]
                && px[0] < dom_vp[0] + dom_vp[2]
                && px[1] > dom_vp[1]
                && px[1] < dom_vp[1] + dom_vp[3],
            "{name} projected {px:?} outside viewport.surface {dom_vp:?}"
        );
    }
    let vx = f64::from((xmin_px[0] - dom_vp[0]) / scale);
    let vy = f64::from((xmin_px[1] - dom_vp[1]) / scale);
    state.hover_at(vx, vy);
    assert!(
        state.scene.hover.face_id.is_some(),
        "projected X-min pixel {xmin_px:?} must hit actual rendered face via hover_at"
    );

    // Execute step 25 (Fixed support + camera orbit to front-right 3/4 view), then verify X-max hits an actual visible face.
    let fixed_step = &traj.steps[24];
    state
        .dispatch_action(&fixed_step.action)
        .map_err(|e| format!("step `{}` failed: {e}", fixed_step.title))?;
    if let Some(cam) = &fixed_step.camera {
        apply_trajectory_camera(&mut state, cam)?;
    }
    let xmax_px_post = project_world_to_physical(&state, &metrics, scale, xmax_pt)
        .ok_or("X-max did not project after step 25 orbit")?;
    assert!(
        xmax_px_post[0] > dom_vp[0]
            && xmax_px_post[0] < dom_vp[0] + dom_vp[2]
            && xmax_px_post[1] > dom_vp[1]
            && xmax_px_post[1] < dom_vp[1] + dom_vp[3],
        "X-max projected {xmax_px_post:?} outside viewport.surface {dom_vp:?}"
    );
    let x_vx = f64::from((xmax_px_post[0] - dom_vp[0]) / scale);
    let x_vy = f64::from((xmax_px_post[1] - dom_vp[1]) / scale);
    state.hover_at(x_vx, x_vy);
    assert!(
        state.scene.hover.body_id.is_some() && state.scene.hover.face_id.is_some(),
        "projected X-max pixel {xmax_px_post:?} must hit actual visible X-max face via hover_at"
    );
    Ok(())
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn evaluate_step_assertion_checks_min_fos_bounds_and_explode_factor() {
    use std::collections::BTreeMap;

    use calibr_axp::StepAssertion;

    use super::artifacts::evaluate_step_assertion;

    let mut checks = BTreeMap::new();
    let mut failures = Vec::new();
    let pass_spec = StepAssertion {
        min_fos_lt: Some(2.0),
        min_fos_ge: Some(1.2),
        explode_factor: Some(0.5),
        ..StepAssertion::default()
    };
    let _ = evaluate_step_assertion(
        &pass_spec,
        0,
        1,
        10_000.0,
        true,
        "sim",
        Some(1.45),
        0.52,
        &[255, 255, 255, 255],
        1,
        1,
        None,
        &mut checks,
        &mut failures,
    );
    assert_eq!(checks.get("min_fos_lt"), Some(&true));
    assert_eq!(checks.get("min_fos_ge"), Some(&true));
    assert_eq!(checks.get("explode_factor"), Some(&true));
    assert!(failures.is_empty(), "unexpected failures: {failures:?}");

    let mut fail_checks = BTreeMap::new();
    let mut fail_reasons = Vec::new();
    let fail_spec = StepAssertion {
        min_fos_lt: Some(2.0),
        min_fos_ge: Some(2.5),
        explode_factor: Some(1.0),
        ..StepAssertion::default()
    };
    let _ = evaluate_step_assertion(
        &fail_spec,
        0,
        1,
        10_000.0,
        true,
        "sim",
        None,
        0.5,
        &[255, 255, 255, 255],
        1,
        1,
        None,
        &mut fail_checks,
        &mut fail_reasons,
    );
    assert_eq!(fail_checks.get("min_fos_lt"), Some(&false));
    assert_eq!(fail_checks.get("min_fos_ge"), Some(&false));
    assert_eq!(fail_checks.get("explode_factor"), Some(&false));
    assert_eq!(fail_reasons.len(), 3);
}

fn replay_action_via_renderer(
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    action: &StudioAction,
) -> Result<(), String> {
    let metrics = compute_layout(state, 1280, 720);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let _ = renderer.render_frame(state, false, None)?;
    match action {
        StudioAction::UiClick { target_id } => renderer.ui_click_id(target_id, state).map(|_| ()),
        StudioAction::UiType {
            target_id,
            text,
            submit,
        } => renderer
            .ui_type_into_id(target_id, text, submit.unwrap_or(false), state)
            .map(|_| ()),
        StudioAction::UiSelectOption {
            trigger_id,
            option_id,
        } => renderer
            .ui_select_popover_option(trigger_id, option_id, state)
            .map(|_| ()),
        StudioAction::UiKeyPress { key } => renderer.ui_key_press(key, state),
        _ => state
            .dispatch_action(action)
            .map(|_| ())
            .map_err(|e| e.to_string()),
    }
}

#[test]
fn ai_closed_loop_optimize_1440p60_validates_and_replays_cleanly()
-> Result<(), Box<dyn std::error::Error>> {
    let traj_path =
        repo_root().join("scenarios/tutorials/ai_closed_loop_optimize_1440p60.trajectory.json");
    let raw = fs::read_to_string(&traj_path)?;
    let traj = Trajectory::from_json_str(&raw)?;
    validate_no_magic_demo_steps(&traj)?;
    assert_eq!(traj.doc_title.as_deref(), Some("cantilever-beam.calibr"));
    assert_eq!(traj.tempo, Some(1.0));
    assert_eq!(traj.resolution, Some([2560, 1440]));
    assert_eq!(traj.ui_scale, Some(2.0));
    assert_eq!(traj.motion_fps, Some(60));
    assert_eq!(traj.pace_wpm, Some(130));
    assert_eq!(traj.theme.as_deref(), Some("light"));

    let mut chapters: Vec<&str> = Vec::new();
    for (idx, step) in traj.steps.iter().enumerate() {
        if chapters.last().copied() != Some(step.chapter.as_str()) {
            chapters.push(step.chapter.as_str());
        }
        let target_id = step
            .target_semantic_id
            .as_deref()
            .ok_or_else(|| format!("step `{}` missing target_semantic_id", step.title))?;
        assert!(
            !target_id.trim().is_empty(),
            "step `{}` has blank target_semantic_id",
            step.title
        );
        let pace_ms = pace_wpm_ms(&step.narration, traj.pace_wpm);
        let tr_ms = step.transition.map_or(0, |t| {
            t.glide_ms
                .saturating_add(t.click_ms)
                .saturating_add(t.camera_ms)
        });
        assert!(
            step.duration_ms >= pace_ms.saturating_add(tr_ms),
            "step {} (`{}`) duration_ms ({}) < pace_wpm_ms ({pace_ms}) + transition ({tr_ms})",
            idx + 1,
            step.title,
            step.duration_ms
        );
    }
    assert_eq!(chapters.len(), 4, "expected 4 chapters, got {chapters:?}");
    assert!(
        traj.steps.iter().any(|s| matches!(
            &s.action,
            StudioAction::UiClick { target_id } if target_id == "sim.browser.material.0"
        )),
        "Demo 2 must select sim.browser.material.0 before assigning Aluminum 6061-T6"
    );
    assert!(
        traj.steps.iter().any(|s| matches!(
            &s.action,
            StudioAction::UiClick { target_id } if target_id == "sim.mesh.generate"
        )),
        "Demo 2 must click sim.mesh.generate button directly"
    );
    assert!(
        traj.steps.iter().any(|s| matches!(
            &s.action,
            StudioAction::UiSelectOption { trigger_id, option_id }
                if trigger_id == "sim.browser.supports.add"
                    && option_id == "sim.browser.supports.add.fixed"
        )),
        "Demo 2 must open Supports + -> Fixed explicitly"
    );
    assert!(
        traj.steps.iter().any(|s| matches!(
            &s.action,
            StudioAction::UiType { target_id, text, .. }
                if target_id == "sim.fos_limit" && text == "2.5"
        )),
        "Demo 2 must set sim.fos_limit to 2.5 via real UI typing"
    );

    let schedules = build_step_schedules(&traj, 1.0);
    for sched in &schedules {
        assert_eq!(
            sched.glide_ticks + sched.click_ticks + sched.camera_ticks + sched.hold_ticks,
            sched.total_ticks
        );
        assert!(sched.hold_ticks >= sched.frame_ticks.min(sched.total_ticks));
    }

    let base_fea_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(s.action, StudioAction::SimRunFea)
                && s.assert.as_ref().and_then(|a| a.min_fos_lt).is_some()
        })
        .ok_or("missing baseline SimRunFea step with assert.min_fos_lt")?;
    let post_fea_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(s.action, StudioAction::SimRunFea)
                && s.assert.as_ref().and_then(|a| a.min_fos_ge).is_some()
        })
        .ok_or("missing post-optimize SimRunFea step with assert.min_fos_ge")?;
    let drawing_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(
                &s.action,
                StudioAction::WorkspaceSet { workspace } if workspace.eq_ignore_ascii_case("drawing")
            ) || matches!(
                &s.action,
                StudioAction::UiClick { target_id } if target_id == "rail.drawing"
            )
        })
        .ok_or("missing Drawing workspace entry step")?;
    let fixed_idx = traj
        .steps
        .iter()
        .position(|s| matches!(s.action, StudioAction::SimSetFixedSupport { .. }))
        .ok_or("missing SimSetFixedSupport step")?;

    // Check X-min (before fixed-support orbit) and X-max (after fixed-support orbit) hit visible faces.
    let mut pick_state = StudioState::blank();
    let logical_w = 1280u32;
    let logical_h = 720u32;
    let scale = 2.0f32;
    let init_metrics = compute_layout(&pick_state, logical_w, logical_h);
    pick_state.set_viewport_size(init_metrics.viewport_rect[2], init_metrics.viewport_rect[3]);
    let mut pick_renderer =
        PersistentStudioRenderer::new(&pick_state, logical_w, logical_h, scale)?;
    for step in &traj.steps[..6] {
        replay_action_via_renderer(&mut pick_renderer, &mut pick_state, &step.action)
            .map_err(|e| format!("pick pre-step `{}` failed: {e}", step.title))?;
        if let Some(cam) = &step.camera {
            apply_trajectory_camera(&mut pick_state, cam)?;
        }
    }
    let metrics = compute_layout(&pick_state, logical_w, logical_h);
    pick_state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let _ = pick_renderer.render_frame(&pick_state, false, None)?;
    let dom_vp = pick_renderer
        .element_rect_physical("viewport.surface")
        .ok_or("missing viewport.surface DOM rect")?;
    let (xmin_pt, _) =
        face_anchor_and_normal(&pick_state.scene, "X-min").ok_or("missing X-min anchor")?;
    let xmin_px = project_world_to_physical(&pick_state, &metrics, scale, xmin_pt)
        .ok_or("X-min did not project")?;
    pick_state.hover_at(
        f64::from((xmin_px[0] - dom_vp[0]) / scale),
        f64::from((xmin_px[1] - dom_vp[1]) / scale),
    );
    assert!(
        pick_state.scene.hover.face_id.is_some(),
        "cantilever X-min pick must hit visible face under initial presentation camera"
    );
    if let Some(cam) = &traj.steps[fixed_idx].camera {
        apply_trajectory_camera(&mut pick_state, cam)?;
    }
    let (xmax_pt, _) =
        face_anchor_and_normal(&pick_state.scene, "X-max").ok_or("missing X-max anchor")?;
    let xmax_px = project_world_to_physical(&pick_state, &metrics, scale, xmax_pt)
        .ok_or("X-max did not project after fixed-support orbit")?;
    pick_state.hover_at(
        f64::from((xmax_px[0] - dom_vp[0]) / scale),
        f64::from((xmax_px[1] - dom_vp[1]) / scale),
    );
    assert!(
        pick_state.scene.hover.face_id.is_some(),
        "cantilever X-max pick must hit visible face after fixed-support orbit"
    );

    let guard = TempDirGuard(std::env::temp_dir().join(format!(
        "calibr_ai_closed_loop_1440p60_test_{}",
        std::process::id()
    )));
    let _ = fs::remove_dir_all(&guard.0);
    let opts = CompileTrajectoryOptions {
        out_dir: guard.0.clone(),
        video: TrajectoryVideoMode::None,
        reference_frames_dir: None,
        strict_demo: true,
        tempo: None,
    };
    let report = compile_trajectory_file(&traj_path, &opts)?;
    assert!(
        report.passed,
        "ai_closed_loop_optimize_1440p60 failed: {:?}",
        report.steps
    );
    assert_eq!(report.failed_steps, 0);
    assert_eq!(report.total_steps, traj.steps.len());
    for step in &report.steps {
        verify_non_black_png(&guard.0.join(&step.frame_path))?;
    }
    assert_eq!(
        report.steps[base_fea_idx].checks.get("min_fos_lt"),
        Some(&true),
        "baseline FEA must prove min_fos < 2.0"
    );
    assert_eq!(
        report.steps[post_fea_idx].checks.get("min_fos_ge"),
        Some(&true),
        "post-approve FEA must prove min_fos >= 2.5"
    );
    let fea_png = fs::read(guard.0.join(&report.steps[post_fea_idx].frame_path))?;
    let drawing_png = fs::read(guard.0.join(&report.steps[drawing_idx].frame_path))?;
    assert_ne!(
        fea_png, drawing_png,
        "drawing frame must differ from post-approve FEA frame"
    );
    Ok(())
}

#[test]
fn assembly_motion_explode_1440p60_validates_and_replays_cleanly()
-> Result<(), Box<dyn std::error::Error>> {
    let traj_path =
        repo_root().join("scenarios/tutorials/assembly_motion_explode_1440p60.trajectory.json");
    let raw = fs::read_to_string(&traj_path)?;
    let traj = Trajectory::from_json_str(&raw)?;
    validate_no_magic_demo_steps(&traj)?;
    assert_eq!(traj.tempo, Some(1.0));
    assert_eq!(traj.resolution, Some([2560, 1440]));
    assert_eq!(traj.ui_scale, Some(2.0));
    assert_eq!(traj.motion_fps, Some(60));
    assert_eq!(traj.pace_wpm, Some(130));
    assert_eq!(traj.theme.as_deref(), Some("light"));

    let mut chapters: Vec<&str> = Vec::new();
    for step in &traj.steps {
        if chapters.last().copied() != Some(step.chapter.as_str()) {
            chapters.push(step.chapter.as_str());
        }
        let target_id = step
            .target_semantic_id
            .as_deref()
            .ok_or_else(|| format!("step `{}` missing target_semantic_id", step.title))?;
        assert!(
            !target_id.trim().is_empty(),
            "step `{}` has blank target_semantic_id",
            step.title
        );
    }
    assert_eq!(chapters.len(), 3, "expected 3 chapters, got {chapters:?}");

    let schedules = build_step_schedules(&traj, 1.0);
    for sched in &schedules {
        assert_eq!(
            sched.glide_ticks + sched.click_ticks + sched.camera_ticks + sched.hold_ticks,
            sched.total_ticks
        );
        assert!(sched.hold_ticks >= sched.frame_ticks.min(sched.total_ticks));
    }

    let mate_apply_idx = traj
        .steps
        .iter()
        .enumerate()
        .rfind(|(_, s)| {
            matches!(s.action, StudioAction::ToolSetupApply)
                || matches!(
                    &s.action,
                    StudioAction::UiClick { target_id } if target_id == "tool_setup.apply"
                )
        })
        .map(|(i, _)| i)
        .ok_or("missing Mate ToolSetupApply / UiClick(tool_setup.apply) step")?;
    let motion_sim_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(s.action, StudioAction::MotionSimulate { .. })
                || matches!(
                    &s.action,
                    StudioAction::UiClick { target_id } if target_id == "motion.run"
                )
        })
        .ok_or("missing MotionSimulate / UiClick(motion.run) step")?;
    let motion_scrub_idx = traj
        .steps
        .iter()
        .position(|s| matches!(s.action, StudioAction::MotionScrub { .. }))
        .ok_or("missing MotionScrub step")?;
    let motion_reset_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(s.action, StudioAction::MotionReset)
                || matches!(
                    &s.action,
                    StudioAction::UiClick { target_id }
                        if target_id == "lower_panel.timeline.reset" || target_id == "motion.reset"
                )
        })
        .ok_or("missing MotionReset / UiClick(timeline.reset) step")?;
    let explode_open_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(
                &s.action,
                StudioAction::ToolInvoke { label } if label.eq_ignore_ascii_case("Explode")
            ) || matches!(
                &s.action,
                StudioAction::UiClick { target_id } if target_id == "tool.explode"
            )
        })
        .ok_or("missing ToolInvoke(Explode) / UiClick(tool.explode) step")?;
    let explode_auto_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(s.action, StudioAction::ExplodeAuto)
                || matches!(
                    &s.action,
                    StudioAction::UiClick { target_id } if target_id == "explode.auto"
                )
        })
        .ok_or("missing ExplodeAuto / UiClick(explode.auto) step")?;
    let explode_half_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(
                s.action,
                StudioAction::ExplodeSetFactor { factor } if (factor - 0.5).abs() < 1e-6
            )
        })
        .ok_or("missing ExplodeSetFactor(0.5) step")?;
    let explode_full_idx = traj
        .steps
        .iter()
        .rposition(|s| {
            matches!(
                s.action,
                StudioAction::ExplodeSetFactor { factor } if (factor - 1.0).abs() < 1e-6
            )
        })
        .ok_or("missing ExplodeSetFactor(1.0) step")?;

    // Replay through mounted PersistentStudioRenderer to verify real UI controls, solver motion steps,
    // explode_steps, and witness_lines directly.
    let mut sim_state = StudioState::blank();
    let init_metrics = compute_layout(&sim_state, 1280, 720);
    sim_state.set_viewport_size(init_metrics.viewport_rect[2], init_metrics.viewport_rect[3]);
    let mut sim_renderer = PersistentStudioRenderer::new(&sim_state, 1280, 720, 2.0)?;
    let mut motion_baseline_centroids: Vec<(BodyId, [f64; 3])> = Vec::new();
    for (idx, step) in traj.steps.iter().enumerate() {
        replay_action_via_renderer(&mut sim_renderer, &mut sim_state, &step.action)
            .map_err(|e| format!("step `{}` failed: {e}", step.title))?;
        if let Some(cam) = &step.camera {
            apply_trajectory_camera(&mut sim_state, cam)?;
        }
        if idx == mate_apply_idx {
            let bolt5_min_x = sim_state
                .scene
                .bodies
                .get(&BodyId(5))
                .ok_or("missing inserted M10 fastener body 5 after distance mate")?
                .mesh
                .welded_positions
                .iter()
                .map(|p| p[0])
                .fold(f64::INFINITY, f64::min);
            assert!(
                bolt5_min_x > 64.0,
                "distance mate must keep M10 fastener outboard of bracket & Bearing Clamp (min_x={bolt5_min_x})"
            );
        }
        if idx == motion_sim_idx {
            motion_baseline_centroids = (1_u64..=5)
                .map(|id| (BodyId(id), sim_state.scene_body_centroid(BodyId(id))))
                .collect();
            let res = sim_state
                .motion
                .result
                .as_ref()
                .ok_or("missing MotionSimulate result")?;
            assert!(
                res.steps.len() > 1,
                "MotionSimulate must generate > 1 trajectory steps, got {}",
                res.steps.len()
            );
            assert!(
                res.max_constraint_violation < 1e-4,
                "expected tight slider constraint alignment, got {}",
                res.max_constraint_violation
            );

            let body_slot = |bid: u64| -> Result<usize, Box<dyn std::error::Error>> {
                sim_state
                    .motion
                    .simulated_body_ids
                    .iter()
                    .position(|&b| b.0 == bid)
                    .ok_or_else(|| format!("body #{bid} missing from simulated_body_ids").into())
            };

            // Grounded bodies (Machined Bracket + 3 fasteners) must remain completely stationary.
            for grounded_id in [1_u64, 3, 4, 5] {
                assert!(
                    sim_state.motion.fixed_bodies.contains(&BodyId(grounded_id)),
                    "body #{grounded_id} must be grounded before MotionSimulate"
                );
                let slot = body_slot(grounded_id)?;
                let p0 = res.steps[0].poses[slot].trans;
                let r0 = res.steps[0].poses[slot].rot;
                for (step_idx, step_pose) in res.steps.iter().enumerate() {
                    let pk = step_pose.poses[slot].trans;
                    let rk = step_pose.poses[slot].rot;
                    let disp = ((pk[0] - p0[0]).powi(2)
                        + (pk[1] - p0[1]).powi(2)
                        + (pk[2] - p0[2]).powi(2))
                    .sqrt();
                    assert!(
                        disp < 1e-12,
                        "grounded body #{grounded_id} displaced by {disp} m at step {step_idx}"
                    );
                    let rot_err: f64 = (0..3)
                        .flat_map(|r| (0..3).map(move |c| (r, c)))
                        .map(|(r, c)| (rk[r][c] - r0[r][c]).abs())
                        .fold(0.0_f64, f64::max);
                    assert!(
                        rot_err < 1e-12,
                        "grounded body #{grounded_id} rotated by {rot_err} at step {step_idx}"
                    );
                }
            }

            // Bearing Clamp (body 2) must translate cleanly forward along +X with zero rotation/lateral drift.
            assert!(
                !sim_state.motion.fixed_bodies.contains(&BodyId(2)),
                "Bearing Clamp (body 2) must remain free to slide"
            );
            let clamp_slot = body_slot(2)?;
            let clamp_p0 = res.steps[0].poses[clamp_slot].trans;
            let clamp_r0 = res.steps[0].poses[clamp_slot].rot;
            let mut max_clamp_slide_mm = 0.0_f64;
            for (step_idx, step_pose) in res.steps.iter().enumerate() {
                let pk = step_pose.poses[clamp_slot].trans;
                let rk = step_pose.poses[clamp_slot].rot;
                let dx_mm = (pk[0] - clamp_p0[0]) * 1000.0;
                let lat_drift_m = (pk[1] - clamp_p0[1]).hypot(pk[2] - clamp_p0[2]);
                assert!(
                    dx_mm >= -1e-6,
                    "Bearing Clamp moved backward by {dx_mm} mm at step {step_idx}"
                );
                assert!(
                    lat_drift_m < 1e-6,
                    "Bearing Clamp lateral/Z slider drift {lat_drift_m} m at step {step_idx}"
                );
                let rot_delta: f64 = (0..3)
                    .flat_map(|r| (0..3).map(move |c| (r, c)))
                    .map(|(r, c)| (rk[r][c] - clamp_r0[r][c]).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    rot_delta < 1e-6,
                    "Bearing Clamp rotated under locked slider by {rot_delta} at step {step_idx}"
                );
                max_clamp_slide_mm = max_clamp_slide_mm.max(dx_mm);
            }
            assert!(
                max_clamp_slide_mm > 15.0 && max_clamp_slide_mm < 80.0,
                "Bearing Clamp must slide visibly along +X inside the viewport, max_dx={max_clamp_slide_mm:.2} mm"
            );
        }
        if idx == motion_scrub_idx {
            let &(bid2, c0) = &motion_baseline_centroids[1];
            assert_eq!(bid2, BodyId(2));
            let c2 = sim_state.scene_body_centroid(BodyId(2));
            assert!(
                c2[0] - c0[0] > 10.0,
                "MotionScrub must visibly displace Bearing Clamp along +X (dx={:.2} mm)",
                c2[0] - c0[0]
            );
            assert!(
                (c2[1] - c0[1]).hypot(c2[2] - c0[2]) < 1e-3,
                "MotionScrub must keep Bearing Clamp aligned on X bore axis"
            );
            for (bid, base_c) in &motion_baseline_centroids {
                if *bid == BodyId(2) {
                    continue;
                }
                let cur_c = sim_state.scene_body_centroid(*bid);
                let drift = ((cur_c[0] - base_c[0]).powi(2)
                    + (cur_c[1] - base_c[1]).powi(2)
                    + (cur_c[2] - base_c[2]).powi(2))
                .sqrt();
                assert!(
                    drift < 1e-9,
                    "grounded body #{} moved by {drift} mm during MotionScrub",
                    bid.0
                );
            }
        }
        if idx == motion_reset_idx {
            for (bid, base_c) in &motion_baseline_centroids {
                let cur_c = sim_state.scene_body_centroid(*bid);
                let drift = ((cur_c[0] - base_c[0]).powi(2)
                    + (cur_c[1] - base_c[1]).powi(2)
                    + (cur_c[2] - base_c[2]).powi(2))
                .sqrt();
                assert!(
                    drift < 1e-9,
                    "body #{} failed to snap back on MotionReset (drift={drift} mm)",
                    bid.0
                );
            }
        }
        if idx == explode_auto_idx || idx == explode_full_idx {
            assert!(
                !sim_state.explode_steps.is_empty(),
                "explode_steps must be populated after step {}",
                idx + 1
            );
            assert!(
                !sim_state.witness_lines.is_empty(),
                "witness_lines must be populated after step {}",
                idx + 1
            );
            assert!((sim_state.explode_factor - 1.0).abs() < 1e-6);
        }
    }

    let guard = TempDirGuard(std::env::temp_dir().join(format!(
        "calibr_assembly_motion_explode_1440p60_test_{}",
        std::process::id()
    )));
    let _ = fs::remove_dir_all(&guard.0);
    let opts = CompileTrajectoryOptions {
        out_dir: guard.0.clone(),
        video: TrajectoryVideoMode::None,
        reference_frames_dir: None,
        strict_demo: true,
        tempo: None,
    };
    let report = compile_trajectory_file(&traj_path, &opts)?;
    assert!(
        report.passed,
        "assembly_motion_explode_1440p60 failed: {:?}",
        report.steps
    );
    assert_eq!(report.failed_steps, 0);
    assert_eq!(report.total_steps, traj.steps.len());
    for step in &report.steps {
        verify_non_black_png(&guard.0.join(&step.frame_path))?;
    }
    for idx in [
        explode_open_idx,
        explode_auto_idx,
        explode_half_idx,
        explode_full_idx,
    ] {
        assert_eq!(
            report.steps[idx].checks.get("explode_factor"),
            Some(&true),
            "explode_factor check must pass at step {}",
            idx + 1
        );
    }

    let explode_zero_png = fs::read(guard.0.join(&report.steps[explode_open_idx].frame_path))?;
    let explode_auto_png = fs::read(guard.0.join(&report.steps[explode_auto_idx].frame_path))?;
    let explode_half_png = fs::read(guard.0.join(&report.steps[explode_half_idx].frame_path))?;
    let explode_full_png = fs::read(guard.0.join(&report.steps[explode_full_idx].frame_path))?;
    assert_ne!(
        explode_zero_png, explode_auto_png,
        "0% vs 100% auto-exploded PNG frames must differ"
    );
    assert_ne!(
        explode_zero_png, explode_full_png,
        "0% vs 100% slider-exploded PNG frames must differ"
    );
    assert_ne!(
        explode_half_png, explode_full_png,
        "50% vs 100% exploded PNG frames must differ"
    );
    Ok(())
}

#[test]
fn validate_no_magic_demo_steps_rejects_headless_shortcuts_and_accepts_mounting_bracket_tutorial()
-> Result<(), Box<dyn std::error::Error>> {
    use calibr_axp::{TRAJECTORY_SCHEMA_VERSION, TrajectoryStep};

    let traj_path =
        repo_root().join("scenarios/tutorials/mounting_bracket_1440p60.trajectory.json");
    let raw = fs::read_to_string(&traj_path)?;
    let tutorial_traj = Trajectory::from_json_str(&raw)?;
    validate_no_magic_demo_steps(&tutorial_traj)?;

    let make_single =
        |action: StudioAction, target: Option<&str>, initial_cst: Option<&str>| Trajectory {
            schema_version: TRAJECTORY_SCHEMA_VERSION,
            id: "anti_magic_test".to_owned(),
            title: "Anti-Magic Gate".to_owned(),
            description: "Reject headless shortcuts.".to_owned(),
            resolution: Some([1280, 720]),
            ui_scale: Some(1.0),
            motion_fps: Some(60),
            pace_wpm: None,
            theme: Some("light".to_owned()),
            tempo: None,
            doc_title: None,
            initial_cst: initial_cst.map(str::to_owned),
            steps: vec![TrajectoryStep {
                chapter: "01 Test".to_owned(),
                title: "Step One".to_owned(),
                narration: "Execute test step.".to_owned(),
                action,
                target_semantic_id: target.map(str::to_owned),
                camera: None,
                duration_ms: 1000,
                motion: Some(false),
                transition: None,
                assert: None,
            }],
        };

    for (label, traj) in [
        (
            "DocApplyCst",
            make_single(
                StudioAction::DocApplyCst {
                    cst_source: "calibr 1\n".to_owned(),
                },
                Some("rail.part"),
                None,
            ),
        ),
        (
            "AssemblyInsert",
            make_single(StudioAction::AssemblyInsert, Some("tool_setup.apply"), None),
        ),
        (
            "AssemblyAddMate",
            make_single(
                StudioAction::AssemblyAddMate {
                    part_a: Some("1".to_owned()),
                    part_b: Some("2".to_owned()),
                    mate_kind: Some("concentric".to_owned()),
                    offset_mm: None,
                },
                Some("tool_setup.apply"),
                None,
            ),
        ),
        (
            "initial_cst",
            make_single(
                StudioAction::WorkspaceSet {
                    workspace: "part".to_owned(),
                },
                Some("rail.part"),
                Some("calibr 1\n"),
            ),
        ),
        (
            "missing_target_semantic_id",
            make_single(
                StudioAction::WorkspaceSet {
                    workspace: "part".to_owned(),
                },
                None,
                None,
            ),
        ),
        (
            "empty_ui_key_press",
            make_single(
                StudioAction::UiKeyPress {
                    key: "   ".to_owned(),
                },
                None,
                None,
            ),
        ),
        (
            "empty_ui_select_option",
            make_single(
                StudioAction::UiSelectOption {
                    trigger_id: "sim.study_kind".to_owned(),
                    option_id: String::new(),
                },
                Some("sim.study_kind"),
                None,
            ),
        ),
    ] {
        let res = validate_no_magic_demo_steps(&traj);
        assert!(
            res.is_err(),
            "expected validate_no_magic_demo_steps to reject {label}"
        );
    }

    for valid_ui_traj in [
        make_single(
            StudioAction::UiClick {
                target_id: "rail.assembly".to_owned(),
            },
            None,
            None,
        ),
        make_single(
            StudioAction::UiType {
                target_id: "motion.duration".to_owned(),
                text: "3.5".to_owned(),
                submit: Some(true),
            },
            None,
            None,
        ),
        make_single(
            StudioAction::UiSelectOption {
                trigger_id: "sim.study_kind".to_owned(),
                option_id: "sim.study_kind.modal".to_owned(),
            },
            None,
            None,
        ),
        make_single(
            StudioAction::UiKeyPress {
                key: "Escape".to_owned(),
            },
            None,
            None,
        ),
    ] {
        validate_no_magic_demo_steps(&valid_ui_traj)?;
    }
    Ok(())
}

#[test]
fn tempo_scheduling_supports_instant_slow_and_fast_multipliers()
-> Result<(), Box<dyn std::error::Error>> {
    use calibr_axp::{StepTransition, TRAJECTORY_SCHEMA_VERSION, TrajectoryStep};

    assert_eq!(scale_ms_by_tempo(1_000, 0.0), 0);
    assert_eq!(scale_ms_by_tempo(1_000, 0.5), 2_000);
    assert_eq!(scale_ms_by_tempo(1_000, 1.0), 1_000);
    assert_eq!(scale_ms_by_tempo(1_000, 2.0), 500);
    assert_eq!(scale_ms_by_tempo(0, 0.5), 0);

    let traj = Trajectory {
        schema_version: TRAJECTORY_SCHEMA_VERSION,
        id: "tempo_scale_test".to_owned(),
        title: "Tempo Scale Test".to_owned(),
        description: "Check numeric tempo scaling across instant, slow, nominal, and fast runs."
            .to_owned(),
        resolution: Some([1280, 720]),
        ui_scale: Some(1.0),
        motion_fps: Some(60),
        pace_wpm: None,
        theme: Some("light".to_owned()),
        tempo: Some(2.0),
        doc_title: None,
        initial_cst: None,
        steps: vec![TrajectoryStep {
            chapter: "01 Test".to_owned(),
            title: "Tempo Step".to_owned(),
            narration: "Check step schedule.".to_owned(),
            action: StudioAction::UiClick {
                target_id: "rail.part".to_owned(),
            },
            target_semantic_id: Some("rail.part".to_owned()),
            camera: None,
            duration_ms: 2_000,
            motion: Some(true),
            transition: Some(StepTransition {
                glide_ms: 400,
                click_ms: 200,
                camera_ms: 600,
            }),
            assert: None,
        }],
    };

    let instant = build_step_schedules(&traj, 0.0);
    assert_eq!(instant[0].glide_ticks, 0);
    assert_eq!(instant[0].click_ticks, 0);
    assert_eq!(instant[0].camera_ticks, 0);
    assert_eq!(instant[0].total_ticks, instant[0].frame_ticks);
    assert_eq!(instant[0].hold_ticks, instant[0].frame_ticks);
    assert_eq!(effective_glide_ticks(instant[0], 400, 1200.0), 0);
    assert_eq!(
        split_glide_travel_and_settle_ticks_with_tempo(40_000, instant[0].frame_ticks, 0.0),
        (0, 0)
    );

    let nominal = build_step_schedules(&traj, 1.0);
    let slow = build_step_schedules(&traj, 0.5);
    let fast = build_step_schedules(&traj, 2.0);
    assert_eq!(nominal[0].duration_ms(), 2_000);
    assert_eq!(slow[0].duration_ms(), 4_000);
    assert_eq!(fast[0].duration_ms(), 1_000);
    assert_eq!(slow[0].glide_ticks, nominal[0].glide_ticks * 2);
    assert_eq!(slow[0].click_ticks, nominal[0].click_ticks * 2);
    assert_eq!(slow[0].camera_ticks, nominal[0].camera_ticks * 2);
    assert_eq!(fast[0].glide_ticks, nominal[0].glide_ticks / 2);
    assert_eq!(fast[0].click_ticks, nominal[0].click_ticks / 2);
    assert_eq!(fast[0].camera_ticks, nominal[0].camera_ticks / 2);

    let glide_nom = effective_glide_ticks(nominal[0], 400, 1200.0);
    let glide_slow = effective_glide_ticks(slow[0], 400, 1200.0);
    let glide_fast = effective_glide_ticks(fast[0], 400, 1200.0);
    assert_eq!(glide_slow, glide_nom * 2);
    assert_eq!(glide_fast, glide_nom / 2);

    // CompileTrajectoryOptions::tempo overrides trajectory.tempo.
    let guard_override = TempDirGuard(
        std::env::temp_dir().join(format!("calibr_tempo_override_test_{}", std::process::id())),
    );
    let _ = fs::remove_dir_all(&guard_override.0);
    let report = compile_trajectory(
        &traj,
        &CompileTrajectoryOptions {
            out_dir: guard_override.0.clone(),
            video: TrajectoryVideoMode::None,
            reference_frames_dir: None,
            strict_demo: true,
            tempo: Some(0.5),
        },
    )?;
    assert!(report.passed);
    assert_eq!(report.steps[0].duration_ms, 4_000);
    Ok(())
}

#[test]
fn compile_trajectory_applies_doc_title_and_replays_ui_actions_in_strict_demo_mode()
-> Result<(), Box<dyn std::error::Error>> {
    use calibr_axp::{StepAssertion, TRAJECTORY_SCHEMA_VERSION, TrajectoryStep};

    let make_ui_traj = |doc_title: Option<&str>| Trajectory {
        schema_version: TRAJECTORY_SCHEMA_VERSION,
        id: "ui_replay_doc_title".to_owned(),
        title: "UI Replay Doc Title".to_owned(),
        description: "Verify doc_title tab rendering and strict UI action replay.".to_owned(),
        resolution: Some([1280, 720]),
        ui_scale: Some(1.0),
        motion_fps: Some(60),
        pace_wpm: None,
        theme: Some("light".to_owned()),
        tempo: Some(0.0),
        doc_title: doc_title.map(str::to_owned),
        initial_cst: None,
        steps: vec![
            TrajectoryStep {
                chapter: "01 Sim".to_owned(),
                title: "Switch to Simulation".to_owned(),
                narration: "Open Simulation workbench.".to_owned(),
                action: StudioAction::UiClick {
                    target_id: "rail.sim".to_owned(),
                },
                target_semantic_id: None,
                camera: None,
                duration_ms: 1_000,
                motion: Some(true),
                transition: None,
                assert: Some(StepAssertion {
                    workspace: Some("sim".to_owned()),
                    ..Default::default()
                }),
            },
            TrajectoryStep {
                chapter: "01 Sim".to_owned(),
                title: "Open Study Settings".to_owned(),
                narration: "Select Study Settings in the Simulation browser.".to_owned(),
                action: StudioAction::UiClick {
                    target_id: "sim.browser.study-settings".to_owned(),
                },
                target_semantic_id: None,
                camera: None,
                duration_ms: 1_000,
                motion: Some(true),
                transition: None,
                assert: Some(StepAssertion {
                    workspace: Some("sim".to_owned()),
                    ..Default::default()
                }),
            },
            TrajectoryStep {
                chapter: "01 Sim".to_owned(),
                title: "Choose Modal Study".to_owned(),
                narration: "Select Modal study from Study Type dropdown.".to_owned(),
                action: StudioAction::UiSelectOption {
                    trigger_id: "sim.study_kind".to_owned(),
                    option_id: "sim.study_kind.modal".to_owned(),
                },
                target_semantic_id: None,
                camera: None,
                duration_ms: 1_000,
                motion: Some(true),
                transition: None,
                assert: Some(StepAssertion {
                    workspace: Some("sim".to_owned()),
                    ..Default::default()
                }),
            },
            TrajectoryStep {
                chapter: "02 Motion".to_owned(),
                title: "Switch to Motion".to_owned(),
                narration: "Open Motion workbench.".to_owned(),
                action: StudioAction::UiClick {
                    target_id: "rail.motion".to_owned(),
                },
                target_semantic_id: None,
                camera: None,
                duration_ms: 1_000,
                motion: Some(true),
                transition: None,
                assert: Some(StepAssertion {
                    workspace: Some("motion".to_owned()),
                    ..Default::default()
                }),
            },
            TrajectoryStep {
                chapter: "02 Motion".to_owned(),
                title: "Open Motion Setup".to_owned(),
                narration: "Open the Motion Setup inspector.".to_owned(),
                action: StudioAction::UiClick {
                    target_id: "tool.motion-setup".to_owned(),
                },
                target_semantic_id: None,
                camera: None,
                duration_ms: 1_000,
                motion: Some(true),
                transition: None,
                assert: Some(StepAssertion {
                    workspace: Some("motion".to_owned()),
                    ..Default::default()
                }),
            },
            TrajectoryStep {
                chapter: "02 Motion".to_owned(),
                title: "Set Duration".to_owned(),
                narration: "Type 3.5 s into Duration and commit.".to_owned(),
                action: StudioAction::UiType {
                    target_id: "motion.duration".to_owned(),
                    text: "3.5".to_owned(),
                    submit: Some(true),
                },
                target_semantic_id: None,
                camera: None,
                duration_ms: 1_000,
                motion: Some(true),
                transition: None,
                assert: Some(StepAssertion {
                    workspace: Some("motion".to_owned()),
                    ..Default::default()
                }),
            },
            TrajectoryStep {
                chapter: "02 Motion".to_owned(),
                title: "Press Escape".to_owned(),
                narration: "Send Escape key.".to_owned(),
                action: StudioAction::UiKeyPress {
                    key: "Escape".to_owned(),
                },
                target_semantic_id: None,
                camera: None,
                duration_ms: 1_000,
                motion: Some(false),
                transition: None,
                assert: Some(StepAssertion {
                    workspace: Some("motion".to_owned()),
                    ..Default::default()
                }),
            },
        ],
    };

    let guard_custom = TempDirGuard(std::env::temp_dir().join(format!(
        "calibr_ui_replay_custom_title_{}",
        std::process::id()
    )));
    let guard_default = TempDirGuard(std::env::temp_dir().join(format!(
        "calibr_ui_replay_default_title_{}",
        std::process::id()
    )));
    let _ = fs::remove_dir_all(&guard_custom.0);
    let _ = fs::remove_dir_all(&guard_default.0);

    let report_custom = compile_trajectory(
        &make_ui_traj(Some("cantilever-beam.calibr")),
        &CompileTrajectoryOptions {
            out_dir: guard_custom.0.clone(),
            video: TrajectoryVideoMode::None,
            reference_frames_dir: None,
            strict_demo: true,
            tempo: None,
        },
    )?;
    assert!(
        report_custom.passed,
        "strict UI replay failed: {:?}",
        report_custom.steps
    );
    assert_eq!(report_custom.failed_steps, 0);
    assert_eq!(report_custom.total_steps, 7);
    for step in &report_custom.steps {
        verify_non_black_png(&guard_custom.0.join(&step.frame_path))?;
        assert_eq!(step.checks.get("action"), Some(&true));
    }

    let report_default = compile_trajectory(
        &make_ui_traj(None),
        &CompileTrajectoryOptions {
            out_dir: guard_default.0.clone(),
            video: TrajectoryVideoMode::None,
            reference_frames_dir: None,
            strict_demo: true,
            tempo: None,
        },
    )?;
    assert!(report_default.passed);

    let custom_png = fs::read(guard_custom.0.join(&report_custom.steps[0].frame_path))?;
    let default_png = fs::read(guard_default.0.join(&report_default.steps[0].frame_path))?;
    assert_ne!(
        custom_png, default_png,
        "custom trajectory.doc_title must update the rendered active tab label in TopBar"
    );
    Ok(())
}

#[test]
fn ai_closed_loop_optimize_1440p60_zero_tempo_clears_unmounted_cursor_and_shows_user_prompt()
-> Result<(), Box<dyn std::error::Error>> {
    let traj_path =
        repo_root().join("scenarios/tutorials/ai_closed_loop_optimize_1440p60.trajectory.json");
    let traj = Trajectory::from_json_str(&fs::read_to_string(&traj_path)?)?;
    let finish_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(
                &s.action,
                StudioAction::UiClick { target_id } if target_id == "tool.finish-sketch"
            )
        })
        .ok_or("missing tool.finish-sketch step")?;
    let opt_idx = traj
        .steps
        .iter()
        .position(|s| matches!(s.action, StudioAction::AssistantOptimizeDesign { .. }))
        .ok_or("missing AssistantOptimizeDesign step")?;

    let guard = TempDirGuard(std::env::temp_dir().join(format!(
        "calibr_zero_tempo_cursor_prompt_{}",
        std::process::id()
    )));
    let _ = fs::remove_dir_all(&guard.0);
    let report = compile_trajectory_file(
        &traj_path,
        &CompileTrajectoryOptions {
            out_dir: guard.0.clone(),
            video: TrajectoryVideoMode::None,
            reference_frames_dir: None,
            strict_demo: true,
            tempo: Some(0.0),
        },
    )?;
    assert!(
        report.passed,
        "zero-tempo compile failed: {:?}",
        report.steps
    );

    // Build pointer-free state after Step 03 (`tool.finish-sketch`) and compare the `tool.mirror`
    // region against the compiled PNG to ensure no stale cursor overlaps `Mirror`.
    let mut clean_state = StudioState::blank();
    clean_state.apply_resolved_theme(calibr::view::ThemeMode::Light);
    clean_state.doc_title = "cantilever-beam.calibr".to_owned();
    if let Some(tab) = clean_state.open_tabs.first_mut() {
        tab.title = "cantilever-beam.calibr".to_owned();
    }
    let init_m = compute_layout(&clean_state, 1280, 720);
    clean_state.set_viewport_size(init_m.viewport_rect[2], init_m.viewport_rect[3]);
    let mut clean_renderer = PersistentStudioRenderer::new(&clean_state, 1280, 720, 2.0)?;
    for step in &traj.steps[..=finish_idx] {
        replay_action_via_renderer(&mut clean_renderer, &mut clean_state, &step.action)?;
        if let Some(cam) = &step.camera {
            apply_trajectory_camera(&mut clean_state, cam)?;
        }
    }
    let clean_rgba = clean_renderer
        .render_frame(&clean_state, false, None)?
        .to_vec();
    let mirror_rect = clean_renderer
        .element_rect_physical("tool.mirror")
        .ok_or("missing tool.mirror after finishing sketch")?;

    let step3_png = fs::read(guard.0.join(&report.steps[finish_idx].frame_path))?;
    let dec = png::Decoder::new(Cursor::new(&step3_png));
    let mut reader = dec.read_info()?;
    let mut step3_rgba = vec![0u8; reader.output_buffer_size().ok_or("PNG buffer overflow")?];
    let info = reader.next_frame(&mut step3_rgba)?;
    let (w, h) = (info.width as usize, info.height as usize);
    let x0 = (mirror_rect[0].floor().max(0.0) as usize).min(w);
    let y0 = (mirror_rect[1].floor().max(0.0) as usize).min(h);
    let x1 = ((mirror_rect[0] + mirror_rect[2]).ceil().max(0.0) as usize).min(w);
    let y1 = ((mirror_rect[1] + mirror_rect[3]).ceil().max(0.0) as usize).min(h);
    for y in y0..y1 {
        let row_start = (y * w + x0) * 4;
        let row_end = (y * w + x1) * 4;
        assert_eq!(
            &step3_rgba[row_start..row_end],
            &clean_rgba[row_start..row_end],
            "stale synthetic pointer leaked over tool.mirror at row {y}"
        );
    }

    // Build state at `opt_idx` WITHOUT calling `stage_assistant_optimize_prompt` and confirm
    // `step-XX.png` visually renders the user optimization prompt bubble inside the chat thread.
    let mut no_prompt_state = StudioState::blank();
    no_prompt_state.apply_resolved_theme(calibr::view::ThemeMode::Light);
    no_prompt_state.doc_title = "cantilever-beam.calibr".to_owned();
    if let Some(tab) = no_prompt_state.open_tabs.first_mut() {
        tab.title = "cantilever-beam.calibr".to_owned();
    }
    no_prompt_state.set_viewport_size(init_m.viewport_rect[2], init_m.viewport_rect[3]);
    let mut no_prompt_renderer = PersistentStudioRenderer::new(&no_prompt_state, 1280, 720, 2.0)?;
    for step in &traj.steps[..=opt_idx] {
        replay_action_via_renderer(&mut no_prompt_renderer, &mut no_prompt_state, &step.action)?;
        if let Some(cam) = &step.camera {
            apply_trajectory_camera(&mut no_prompt_state, cam)?;
        }
    }
    let no_prompt_rgba = no_prompt_renderer
        .render_frame(&no_prompt_state, false, None)?
        .to_vec();
    let opt_png = fs::read(guard.0.join(&report.steps[opt_idx].frame_path))?;
    let opt_dec = png::Decoder::new(Cursor::new(&opt_png));
    let mut opt_reader = opt_dec.read_info()?;
    let mut opt_rgba = vec![
        0u8;
        opt_reader
            .output_buffer_size()
            .ok_or("PNG buffer overflow")?
    ];
    let opt_info = opt_reader.next_frame(&mut opt_rgba)?;
    assert_eq!(opt_info.width, 2560);
    assert_eq!(opt_info.height, 1440);
    // The upper region of `.copilot-scroll-chat` (around y=170..260, x=1100..1860 physical)
    // must differ from prompt-less output when the user optimization bubble renders.
    let mut chat_diff_pixels = 0usize;
    for y in 160..280 {
        for x in 1100..1860 {
            let off = (y * 2560 + x) * 4;
            if opt_rgba[off..off + 3] != no_prompt_rgba[off..off + 3] {
                chat_diff_pixels += 1;
            }
        }
    }
    assert!(
        chat_diff_pixels > 200,
        "expected user optimization prompt bubble pixels at tempo=0.0, got diff={chat_diff_pixels}"
    );
    Ok(())
}
