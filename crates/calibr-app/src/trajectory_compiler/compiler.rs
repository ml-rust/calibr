use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use calibr::features::PartEvaluation;
use calibr::view::OrbitCamera;
use calibr_axp::{StudioAction, Trajectory, TrajectoryCamera};
use serde::{Deserialize, Serialize};

use super::artifacts::{
    evaluate_step_assertion, render_captions_srt, render_markdown_guide, render_voiceover_script,
};
#[cfg(not(feature = "video-export"))]
use super::choreography::project_sketch_uv_to_physical;
#[cfg(feature = "video-export")]
use super::choreography::{
    camera_changed, ease_in_out_cubic_f64, effective_glide_ticks, emit_click_frames,
    emit_glide_frames, interpolate_camera_spherical, run_assistant_optimize_choreography,
    run_dropdown_select_choreography, run_mate_body_pick_choreography,
    run_material_library_choreography, run_sim_face_pick_choreography_with_budget,
    run_sketch_rect_drag_choreography, run_sketch_start_choreography, run_ui_select_option_replay,
    run_ui_type_replay, split_glide_travel_and_settle_ticks_with_tempo, viewport_center_physical,
};
use super::choreography::{
    check_sim_face_pick_front_facing, dropdown_choreography_targets, mate_body_pick_targets,
    perform_mate_body_viewport_pick, resolve_beat4_settled_pointer, resolve_step_pointer_pos,
    sim_face_is_front_facing, sim_face_pick_targets, stage_assistant_optimize_prompt,
};
use super::schedule::{DEFAULT_HEIGHT, DEFAULT_UI_SCALE, DEFAULT_WIDTH, build_step_schedules};
#[cfg(feature = "video-export")]
use super::schedule::{DEFAULT_MOTION_FPS, StepSchedule, split_beat_frame_ticks};
use crate::components::CadIcon;
use crate::render_studio::encode_rgba8_to_png;
#[cfg(feature = "video-export")]
use crate::state::WorkspaceMode;
use crate::state::{StudioState, compute_layout};
use crate::studio_renderer::{PersistentStudioRenderer, SyntheticPointer};

/// Target video container output mode for [`compile_trajectory`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrajectoryVideoMode {
    /// Encode chaptered AV1 MP4 (`walkthrough.mp4`).
    #[default]
    Mp4,
    /// Encode chaptered AV1 Matroska (`walkthrough.mkv`).
    Mkv,
    /// Skip video encoding while keeping PNG keyframes, `guide.md`, `script.md`, `captions.srt`, `tutorial.json`, and `report.json`.
    None,
}

/// Configuration options passed to [`compile_trajectory`] and [`compile_trajectory_file`].
#[derive(Debug, Clone, PartialEq)]
pub struct CompileTrajectoryOptions {
    /// Destination directory where `report.json`, `guide.md`, `script.md`, `captions.srt`, `tutorial.json`, `frames/`, and optional video are written.
    pub out_dir: PathBuf,
    /// Video container encoding mode.
    pub video: TrajectoryVideoMode,
    /// Optional directory containing reference `step-XX.png` frames for SSIM assertions.
    pub reference_frames_dir: Option<PathBuf>,
    /// Enforces [`validate_no_magic_demo_steps`] and requires every `target_semantic_id` to resolve.
    pub strict_demo: bool,
    /// Playback speed multiplier (`0.0` skips waits, `1.0` nominal, `< 1.0` slower, `> 1.0` faster).
    pub tempo: Option<f64>,
}

impl Default for CompileTrajectoryOptions {
    fn default() -> Self {
        Self {
            out_dir: PathBuf::from("."),
            video: TrajectoryVideoMode::default(),
            reference_frames_dir: None,
            strict_demo: true,
            tempo: None,
        }
    }
}

/// Checks that `trajectory` drives every demo step through interactive UI controls rather than
/// bypassing Studio workflows with headless shortcuts.
///
/// # Errors
///
/// Returns an error string naming the offending step when `initial_cst` is present, a step lacks
/// a non-empty `target_semantic_id`, or a step dispatches a disallowed headless/shortcut action.
pub fn validate_no_magic_demo_steps(trajectory: &Trajectory) -> Result<(), String> {
    if trajectory.initial_cst.is_some() {
        return Err(
            "demo trajectory must not set initial_cst; build geometry through interactive UI steps"
                .to_owned(),
        );
    }
    for (idx, step) in trajectory.steps.iter().enumerate() {
        let step_num = idx + 1;
        match &step.action {
            StudioAction::UiKeyPress { key } => {
                if key.trim().is_empty() {
                    return Err(format!(
                        "step {step_num} (`{}`) ui_key_press requires a non-empty key",
                        step.title
                    ));
                }
            }
            StudioAction::UiClick { target_id } | StudioAction::UiType { target_id, .. } => {
                let has_target = step
                    .target_semantic_id
                    .as_deref()
                    .filter(|id| !id.trim().is_empty())
                    .or_else(|| (!target_id.trim().is_empty()).then_some(target_id.as_str()))
                    .is_some();
                if !has_target {
                    return Err(format!(
                        "step {step_num} (`{}`) is missing a non-empty target_semantic_id or target_id",
                        step.title
                    ));
                }
            }
            StudioAction::UiSelectOption {
                trigger_id,
                option_id,
            } => {
                let has_trigger = step
                    .target_semantic_id
                    .as_deref()
                    .filter(|id| !id.trim().is_empty())
                    .or_else(|| (!trigger_id.trim().is_empty()).then_some(trigger_id.as_str()))
                    .is_some();
                if !has_trigger || option_id.trim().is_empty() {
                    return Err(format!(
                        "step {step_num} (`{}`) ui_select_option requires non-empty trigger_id and option_id",
                        step.title
                    ));
                }
            }
            _ => {
                let has_target = step
                    .target_semantic_id
                    .as_deref()
                    .is_some_and(|id| !id.trim().is_empty());
                if !has_target {
                    return Err(format!(
                        "step {step_num} (`{}`) is missing a non-empty target_semantic_id",
                        step.title
                    ));
                }
            }
        }
        let disallowed = matches!(
            step.action,
            StudioAction::DocApplyCst { .. }
                | StudioAction::FeatureInsert { .. }
                | StudioAction::AssemblyInsert
                | StudioAction::AssemblyAddMate { .. }
                | StudioAction::AssemblyCheckInterference
                | StudioAction::ParamSet { .. }
                | StudioAction::ParamRemove { .. }
                | StudioAction::MaterialAssign { .. }
                | StudioAction::ExportExecute { .. }
                | StudioAction::ViewCamera { .. }
                | StudioAction::SelectBody { .. }
                | StudioAction::SelectFace { .. }
                | StudioAction::SelectEdge { .. }
                | StudioAction::DraftingCommand { .. }
                | StudioAction::PaletteExecute { .. }
        );
        if disallowed {
            let hint = match &step.action {
                StudioAction::AssemblyCheckInterference => {
                    "; use tool_invoke with label \"Interference\""
                }
                StudioAction::AssemblyInsert => {
                    "; open Insert with tool_invoke and use tool_setup_set_param/tool_setup_apply"
                }
                StudioAction::AssemblyAddMate { .. } => {
                    "; open Mate with tool_invoke and use tool_setup_set_param/tool_setup_apply"
                }
                _ => "",
            };
            return Err(format!(
                "step {step_num} (`{}`) uses disallowed headless action `{}` in strict demo mode{hint}",
                step.title,
                step.action.action_name()
            ));
        }
    }
    Ok(())
}

/// Deterministic CI evaluation summary for a single [`Trajectory`] step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepReport {
    /// Zero-based step index.
    pub index: usize,
    /// Chapter label containing this step.
    pub chapter: String,
    /// Step display title.
    pub title: String,
    /// Dispatched `StudioAction` snake-case identifier.
    pub action: String,
    /// `true` when action execution and all assertions passed.
    pub passed: bool,
    /// Individual assertion outcomes keyed deterministically by check name.
    pub checks: BTreeMap<String, bool>,
    /// Human-readable error descriptions for any failed checks or dispatch errors.
    pub failure_reasons: Vec<String>,
    /// Output directory-relative PNG keyframe path (for example `"frames/step-01.png"`).
    pub frame_path: String,
    /// Recorded step duration in milliseconds.
    pub duration_ms: u64,
    /// Evaluated solid body count after the step executed.
    pub body_count: usize,
    /// Total evaluated solid volume in cubic millimeters after the step executed.
    pub volume_mm3: f64,
    /// `true` when at least one evaluated body exists and every body passes manifold/Euler checks.
    pub watertight: bool,
    /// Active Studio workspace label after the step executed.
    pub workspace: String,
    /// Measured grayscale SSIM score when a reference frame comparison was performed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssim: Option<f64>,
}

/// Complete deterministic CI replay report emitted to `report.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryReport {
    /// Compiled trajectory schema version.
    pub schema_version: u32,
    /// Trajectory identifier.
    pub id: String,
    /// Trajectory display title.
    pub title: String,
    /// `true` when every step passed action dispatch and assertions.
    pub passed: bool,
    /// Total number of replayed steps.
    pub total_steps: usize,
    /// Count of failed steps.
    pub failed_steps: usize,
    /// Ordered per-step execution and assertion results.
    pub steps: Vec<StepReport>,
    /// Output directory-relative video filename when `video` was enabled (`"walkthrough.mp4"` or `"walkthrough.mkv"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_path: Option<String>,
    /// Output directory-relative guide filename (`"guide.md"`).
    pub guide_path: String,
    /// Output directory-relative interactive tutorial JSON filename (`"tutorial.json"`).
    pub tutorial_path: String,
    /// Output directory-relative SubRip caption filename (`"captions.srt"`).
    pub captions_path: String,
    /// Output directory-relative voiceover and direction script filename (`"script.md"`).
    pub script_path: String,
}

/// Reads a JSON file from `path`, validates it as a [`Trajectory`], and compiles all artifacts.
///
/// # Errors
///
/// Returns an actionable error string if file I/O, trajectory validation, rendering, or output writing fails.
pub fn compile_trajectory_file(
    path: &Path,
    opts: &CompileTrajectoryOptions,
) -> Result<TrajectoryReport, String> {
    let raw = fs::read_to_string(path)
        .map_err(|err| format!("failed to read trajectory `{}`: {err}", path.display()))?;
    let trajectory = Trajectory::from_json_str(&raw)?;
    compile_trajectory(&trajectory, opts)
}

/// Replays `trajectory` deterministically without any LLM calls and writes CI, video, doc, script, caption, and tutorial outputs.
///
/// # Errors
///
/// Returns an error string if validation fails, `--video` requires `video-export`, rendering fails, or I/O fails.
pub fn compile_trajectory(
    trajectory: &Trajectory,
    opts: &CompileTrajectoryOptions,
) -> Result<TrajectoryReport, String> {
    trajectory.validate()?;
    if opts.strict_demo {
        validate_no_magic_demo_steps(trajectory)?;
    }
    ensure_video_support(opts.video)?;

    let frames_dir = opts.out_dir.join("frames");
    fs::create_dir_all(&frames_dir).map_err(|err| {
        format!(
            "failed to create trajectory output directory `{}`: {err}",
            frames_dir.display()
        )
    })?;

    let tempo = opts.tempo.or(trajectory.tempo).unwrap_or(1.0);
    if !tempo.is_finite() || tempo < 0.0 {
        return Err(format!(
            "trajectory tempo must be finite and >= 0.0, got {tempo}"
        ));
    }

    let [phys_res_w, phys_res_h] = trajectory
        .resolution
        .unwrap_or([DEFAULT_WIDTH, DEFAULT_HEIGHT]);
    let scale = trajectory.ui_scale.unwrap_or(DEFAULT_UI_SCALE);
    let (logical_w, logical_h) = logical_size_from_physical(phys_res_w, phys_res_h, scale)?;
    let schedules = build_step_schedules(trajectory, tempo);

    let mut state = StudioState::blank();
    if let Some(theme) = trajectory.theme.as_deref() {
        let mode = match theme {
            "light" => calibr::view::ThemeMode::Light,
            "dark" => calibr::view::ThemeMode::Dark,
            other => {
                return Err(format!(
                    "unsupported trajectory theme `{other}`; expected \"light\" or \"dark\""
                ));
            }
        };
        state.apply_resolved_theme(mode);
    }
    if let Some(title) = trajectory.doc_title.as_deref() {
        state.doc_title = title.to_owned();
        if let Some(tab) = state.open_tabs.first_mut() {
            tab.title = title.to_owned();
        }
    }
    let init_metrics = compute_layout(&state, logical_w, logical_h);
    state.set_viewport_size(init_metrics.viewport_rect[2], init_metrics.viewport_rect[3]);
    if let Some(initial_cst) = &trajectory.initial_cst {
        state
            .dispatch_action(&StudioAction::DocApplyCst {
                cst_source: initial_cst.clone(),
            })
            .map_err(|err| format!("failed to apply trajectory initial_cst: {err}"))?;
    }

    let mut renderer = PersistentStudioRenderer::new(&state, logical_w, logical_h, scale)?;
    let (phys_w, phys_h) = renderer.physical_dimensions();

    #[cfg(feature = "video-export")]
    let mut video_state = create_video_recorder(
        trajectory,
        &schedules,
        &opts.out_dir,
        opts.video,
        phys_w,
        phys_h,
    )?;

    let mut step_reports = Vec::with_capacity(trajectory.steps.len());
    #[cfg(feature = "video-export")]
    let mut prev_pointer: Option<[f32; 2]> = None;

    for (idx, step) in trajectory.steps.iter().enumerate() {
        let sched = schedules[idx];
        let mut checks = BTreeMap::new();
        let mut failure_reasons = Vec::new();
        state.toast = None;

        let step_metrics = compute_layout(&state, logical_w, logical_h);
        state.set_viewport_size(step_metrics.viewport_rect[2], step_metrics.viewport_rect[3]);

        let effective_target_id: Option<&str> = step
            .target_semantic_id
            .as_deref()
            .filter(|id| !id.trim().is_empty())
            .or_else(|| match &step.action {
                StudioAction::UiClick { target_id } | StudioAction::UiType { target_id, .. } => {
                    (!target_id.trim().is_empty()).then_some(target_id.as_str())
                }
                StudioAction::UiSelectOption { trigger_id, .. } => {
                    (!trigger_id.trim().is_empty()).then_some(trigger_id.as_str())
                }
                _ => None,
            });
        let pre_target_pos = effective_target_id.and_then(|target_id| {
            resolve_step_pointer_pos(&renderer, &state, phys_w, phys_h, scale, target_id)
        });
        if opts.strict_demo
            && !matches!(step.action, StudioAction::UiKeyPress { .. })
            && pre_target_pos.is_none()
        {
            let tid = effective_target_id.unwrap_or("");
            return Err(format!(
                "step {} (`{}`) target_semantic_id `{tid}` did not resolve in DOM or UI tree",
                idx + 1,
                step.title
            ));
        }

        let allow_motion = !sched.is_instant_tempo();
        let is_animated_sketch_rect = allow_motion
            && matches!(step.action, StudioAction::SketchDrawRect { .. })
            && (step.motion == Some(true)
                || step
                    .transition
                    .is_some_and(|tr| tr.glide_ms > 0 || tr.click_ms > 0));
        let has_step_motion = allow_motion
            && (step.motion == Some(true)
                || step
                    .transition
                    .is_some_and(|tr| tr.glide_ms > 0 || tr.click_ms > 0));

        #[cfg(feature = "video-export")]
        let mut spent_ticks = 0u64;
        let mut drag_end_pointer: Option<[f32; 2]> = None;
        #[cfg_attr(not(feature = "video-export"), allow(unused_mut))]
        let mut ui_replay_outcome: Option<Result<(), String>> = None;

        if let Some((_, _, face_set)) = sim_face_pick_targets(&step.action) {
            if let Some(cam) = &step.camera
                && let Ok(target_cam) = orbit_camera_from_trajectory(&state.scene.camera, cam)
            {
                let cur_cam = state.scene.camera;
                let cur_front = sim_face_is_front_facing(&state, face_set, &cur_cam);
                let target_front = sim_face_is_front_facing(&state, face_set, &target_cam);
                if target_front == Some(true) || cur_front == Some(false) {
                    #[cfg(feature = "video-export")]
                    if allow_motion
                        && let Some((ref mut recorder, _)) = video_state
                        && state.workspace != WorkspaceMode::Drawing
                        && camera_changed(&cur_cam, &target_cam)
                    {
                        let cam_frames =
                            split_beat_frame_ticks(sched.camera_ticks, sched.frame_ticks);
                        let orb_ptr = prev_pointer.map(|p| SyntheticPointer {
                            x: p[0],
                            y: p[1],
                            click_progress: None,
                        });
                        let n = cam_frames.len();
                        for (fi, &fticks) in cam_frames.iter().enumerate() {
                            let t = (fi + 1) as f64 / n as f64;
                            let e = ease_in_out_cubic_f64(t);
                            state.scene.camera =
                                interpolate_camera_spherical(&cur_cam, &target_cam, e);
                            state.scene_revision = state.scene_revision.saturating_add(1);
                            let rgba = renderer.render_frame(&state, true, orb_ptr)?;
                            let fticks_i64 = i64::try_from(fticks).map_err(|_| {
                                format!("pre-pick camera ticks {fticks} overflows i64")
                            })?;
                            recorder.write_rgba_frame_ticks(rgba, fticks_i64, false)?;
                            spent_ticks = spent_ticks.saturating_add(fticks);
                        }
                    }
                    apply_trajectory_camera(&mut state, cam)?;
                    let _ = renderer.render_frame(&state, false, None)?;
                }
            }
            if has_step_motion {
                check_sim_face_pick_front_facing(&state, face_set)?;
            }
        }

        if has_step_motion
            && let StudioAction::UiSelectOption {
                trigger_id,
                option_id,
            } = &step.action
        {
            #[cfg(feature = "video-export")]
            if let Some((ref mut recorder, _)) = video_state {
                match run_ui_select_option_replay(
                    &mut renderer,
                    &mut state,
                    logical_w,
                    logical_h,
                    scale,
                    sched,
                    trigger_id,
                    option_id,
                    prev_pointer,
                    |rgba, fticks, _, _| {
                        let fticks_i64 = i64::try_from(fticks)
                            .map_err(|_| format!("ui-select frame ticks {fticks} overflows i64"))?;
                        recorder.write_rgba_frame_ticks(rgba, fticks_i64, false)?;
                        Ok(())
                    },
                ) {
                    Ok(outcome) => {
                        spent_ticks = spent_ticks.saturating_add(outcome.spent_ticks);
                        drag_end_pointer = outcome.end_pointer;
                        if let Some(end_ptr) = drag_end_pointer {
                            prev_pointer = Some(end_ptr);
                        }
                        ui_replay_outcome = Some(Ok(()));
                    }
                    Err(err) => {
                        ui_replay_outcome = Some(Err(err));
                    }
                }
            } else {
                let _ = (trigger_id, option_id);
            }
            #[cfg(not(feature = "video-export"))]
            let _ = (trigger_id, option_id);
        } else if has_step_motion
            && let StudioAction::UiType {
                target_id,
                text,
                submit,
            } = &step.action
        {
            #[cfg(feature = "video-export")]
            if let Some((ref mut recorder, _)) = video_state {
                match run_ui_type_replay(
                    &mut renderer,
                    &mut state,
                    logical_w,
                    logical_h,
                    scale,
                    sched,
                    target_id,
                    text,
                    submit.unwrap_or(false),
                    prev_pointer,
                    |rgba, fticks, _, _| {
                        let fticks_i64 = i64::try_from(fticks)
                            .map_err(|_| format!("ui-type frame ticks {fticks} overflows i64"))?;
                        recorder.write_rgba_frame_ticks(rgba, fticks_i64, false)?;
                        Ok(())
                    },
                ) {
                    Ok(outcome) => {
                        spent_ticks = spent_ticks.saturating_add(outcome.spent_ticks);
                        drag_end_pointer = outcome.end_pointer;
                        if let Some(end_ptr) = drag_end_pointer {
                            prev_pointer = Some(end_ptr);
                        }
                        ui_replay_outcome = Some(Ok(()));
                    }
                    Err(err) => {
                        ui_replay_outcome = Some(Err(err));
                    }
                }
            } else {
                let _ = (target_id, text, submit);
            }
            #[cfg(not(feature = "video-export"))]
            let _ = (target_id, text, submit);
        } else if let StudioAction::SketchDrawRect { min, max } = &step.action
            && is_animated_sketch_rect
        {
            #[cfg(feature = "video-export")]
            if let Some((ref mut recorder, _)) = video_state {
                let drag_outcome = run_sketch_rect_drag_choreography(
                    &mut renderer,
                    &mut state,
                    logical_w,
                    logical_h,
                    scale,
                    sched,
                    step.target_semantic_id.as_deref(),
                    *min,
                    *max,
                    prev_pointer,
                    |rgba, fticks, _, _| {
                        let fticks_i64 = i64::try_from(fticks)
                            .map_err(|_| format!("drag frame ticks {fticks} overflows i64"))?;
                        recorder.write_rgba_frame_ticks(rgba, fticks_i64, false)?;
                        Ok(())
                    },
                )?;
                spent_ticks = spent_ticks.saturating_add(drag_outcome.spent_ticks);
                drag_end_pointer = drag_outcome.end_pointer;
                if let Some(end_ptr) = drag_end_pointer {
                    prev_pointer = Some(end_ptr);
                }
            } else {
                state.enter_sketch_tool(CadIcon::Rectangle);
                let _ = (&min, &max);
            }
            #[cfg(not(feature = "video-export"))]
            {
                state.enter_sketch_tool(CadIcon::Rectangle);
                let drag_metrics = compute_layout(&state, logical_w, logical_h);
                state.set_viewport_size(
                    drag_metrics.viewport_rect[2],
                    drag_metrics.viewport_rect[3],
                );
                drag_end_pointer =
                    project_sketch_uv_to_physical(&state, &drag_metrics, scale, *max);
                let _ = min;
            }
        } else if has_step_motion && let StudioAction::SimApplyMaterial { slug } = &step.action {
            #[cfg(feature = "video-export")]
            if let Some((ref mut recorder, _)) = video_state {
                let outcome = run_material_library_choreography(
                    &mut renderer,
                    &mut state,
                    logical_w,
                    logical_h,
                    scale,
                    sched,
                    slug,
                    prev_pointer,
                    |rgba, fticks, _, _| {
                        let fticks_i64 = i64::try_from(fticks)
                            .map_err(|_| format!("material frame ticks {fticks} overflows i64"))?;
                        recorder.write_rgba_frame_ticks(rgba, fticks_i64, false)?;
                        Ok(())
                    },
                )?;
                spent_ticks = spent_ticks.saturating_add(outcome.spent_ticks);
                drag_end_pointer = outcome.end_pointer;
                if let Some(end_ptr) = drag_end_pointer {
                    prev_pointer = Some(end_ptr);
                }
            } else {
                let _ = slug;
            }
            #[cfg(not(feature = "video-export"))]
            let _ = slug;
        } else if has_step_motion
            && let Some((trigger_id, option_id)) = dropdown_choreography_targets(&step.action)
        {
            #[cfg(feature = "video-export")]
            if let Some((ref mut recorder, _)) = video_state {
                let outcome = run_dropdown_select_choreography(
                    &mut renderer,
                    &mut state,
                    logical_w,
                    logical_h,
                    scale,
                    sched,
                    trigger_id,
                    &option_id,
                    prev_pointer,
                    |rgba, fticks, _, _| {
                        let fticks_i64 = i64::try_from(fticks)
                            .map_err(|_| format!("dropdown frame ticks {fticks} overflows i64"))?;
                        recorder.write_rgba_frame_ticks(rgba, fticks_i64, false)?;
                        Ok(())
                    },
                )?;
                spent_ticks = spent_ticks.saturating_add(outcome.spent_ticks);
                drag_end_pointer = outcome.end_pointer;
                if let Some(end_ptr) = drag_end_pointer {
                    prev_pointer = Some(end_ptr);
                }
            } else {
                let _ = (trigger_id, option_id);
            }
            #[cfg(not(feature = "video-export"))]
            let _ = (trigger_id, option_id);
        } else if has_step_motion
            && let StudioAction::SketchStart {
                plane: Some(plane),
                offset_mm,
                ..
            } = &step.action
        {
            #[cfg(feature = "video-export")]
            if let Some((ref mut recorder, _)) = video_state {
                let outcome = run_sketch_start_choreography(
                    &mut renderer,
                    &mut state,
                    logical_w,
                    logical_h,
                    scale,
                    sched,
                    plane,
                    *offset_mm,
                    prev_pointer,
                    |rgba, fticks, _, _| {
                        let fticks_i64 = i64::try_from(fticks).map_err(|_| {
                            format!("sketch-start frame ticks {fticks} overflows i64")
                        })?;
                        recorder.write_rgba_frame_ticks(rgba, fticks_i64, false)?;
                        Ok(())
                    },
                )?;
                spent_ticks = spent_ticks.saturating_add(outcome.spent_ticks);
                drag_end_pointer = outcome.end_pointer;
                if let Some(end_ptr) = drag_end_pointer {
                    prev_pointer = Some(end_ptr);
                }
            } else {
                let _ = (plane, offset_mm);
            }
            #[cfg(not(feature = "video-export"))]
            let _ = (plane, offset_mm);
        } else if has_step_motion
            && let Some((collector_id, target_kind, face_set)) = sim_face_pick_targets(&step.action)
        {
            #[cfg(feature = "video-export")]
            if let Some((ref mut recorder, _)) = video_state {
                let outcome = run_sim_face_pick_choreography_with_budget(
                    &mut renderer,
                    &mut state,
                    logical_w,
                    logical_h,
                    scale,
                    sched,
                    spent_ticks,
                    collector_id,
                    target_kind,
                    face_set,
                    prev_pointer,
                    |rgba, fticks, _, _| {
                        let fticks_i64 = i64::try_from(fticks)
                            .map_err(|_| format!("face-pick frame ticks {fticks} overflows i64"))?;
                        recorder.write_rgba_frame_ticks(rgba, fticks_i64, false)?;
                        Ok(())
                    },
                )?;
                spent_ticks = spent_ticks.saturating_add(outcome.spent_ticks);
                drag_end_pointer = outcome.end_pointer;
                if let Some(end_ptr) = drag_end_pointer {
                    prev_pointer = Some(end_ptr);
                }
            } else {
                let _ = (collector_id, target_kind, face_set);
            }
            #[cfg(not(feature = "video-export"))]
            let _ = (collector_id, target_kind, face_set);
        } else if let Some((collector_id, target_kind, body_ref)) =
            mate_body_pick_targets(&state, &step.action)
        {
            #[cfg_attr(not(feature = "video-export"), allow(unused_mut))]
            let mut ran_video_choreography = false;
            #[cfg(feature = "video-export")]
            if has_step_motion && let Some((ref mut recorder, _)) = video_state {
                ran_video_choreography = true;
                match run_mate_body_pick_choreography(
                    &mut renderer,
                    &mut state,
                    logical_w,
                    logical_h,
                    scale,
                    sched,
                    collector_id,
                    target_kind,
                    body_ref,
                    prev_pointer,
                    |rgba, fticks, _, _| {
                        let fticks_i64 = i64::try_from(fticks)
                            .map_err(|_| format!("mate-pick frame ticks {fticks} overflows i64"))?;
                        recorder.write_rgba_frame_ticks(rgba, fticks_i64, false)?;
                        Ok(())
                    },
                ) {
                    Ok(outcome) => {
                        spent_ticks = spent_ticks.saturating_add(outcome.spent_ticks);
                        drag_end_pointer = outcome.end_pointer;
                        if let Some(end_ptr) = drag_end_pointer {
                            prev_pointer = Some(end_ptr);
                        }
                        ui_replay_outcome = Some(Ok(()));
                    }
                    Err(err) => {
                        ui_replay_outcome = Some(Err(err));
                    }
                }
            }
            if !ran_video_choreography {
                match perform_mate_body_viewport_pick(
                    &mut renderer,
                    &mut state,
                    logical_w,
                    logical_h,
                    scale,
                    collector_id,
                    target_kind,
                    body_ref,
                ) {
                    Ok(pos) => {
                        drag_end_pointer = Some(pos);
                        #[cfg(feature = "video-export")]
                        {
                            prev_pointer = Some(pos);
                        }
                        ui_replay_outcome = Some(Ok(()));
                    }
                    Err(err) => {
                        ui_replay_outcome = Some(Err(err));
                    }
                }
            }
        } else if let StudioAction::AssistantOptimizeDesign {
            min_fos,
            max_disp_mm,
            max_mass_g,
            target_param,
            ..
        } = &step.action
        {
            #[cfg(feature = "video-export")]
            if has_step_motion && let Some((ref mut recorder, _)) = video_state {
                let outcome = run_assistant_optimize_choreography(
                    &mut renderer,
                    &mut state,
                    logical_w,
                    logical_h,
                    scale,
                    sched,
                    *min_fos,
                    *max_disp_mm,
                    *max_mass_g,
                    target_param.as_deref(),
                    prev_pointer,
                    |rgba, fticks, _, _| {
                        let fticks_i64 = i64::try_from(fticks)
                            .map_err(|_| format!("optimize frame ticks {fticks} overflows i64"))?;
                        recorder.write_rgba_frame_ticks(rgba, fticks_i64, false)?;
                        Ok(())
                    },
                )?;
                spent_ticks = spent_ticks.saturating_add(outcome.spent_ticks);
                drag_end_pointer = outcome.end_pointer;
                if let Some(end_ptr) = drag_end_pointer {
                    prev_pointer = Some(end_ptr);
                }
            } else {
                stage_assistant_optimize_prompt(
                    &mut state,
                    *min_fos,
                    *max_disp_mm,
                    *max_mass_g,
                    target_param.as_deref(),
                );
                let _ = renderer.render_frame(&state, false, None)?;
                drag_end_pointer = resolve_step_pointer_pos(
                    &renderer,
                    &state,
                    phys_w,
                    phys_h,
                    scale,
                    "assistant.send",
                );
            }
            #[cfg(not(feature = "video-export"))]
            {
                let _ = has_step_motion;
                stage_assistant_optimize_prompt(
                    &mut state,
                    *min_fos,
                    *max_disp_mm,
                    *max_mass_g,
                    target_param.as_deref(),
                );
                let _ = renderer.render_frame(&state, false, None)?;
                drag_end_pointer = resolve_step_pointer_pos(
                    &renderer,
                    &state,
                    phys_w,
                    phys_h,
                    scale,
                    "assistant.send",
                );
            }
        } else {
            // Beat 1: Fast-to-slow eased pointer glide with distance-based duration and hover settle.
            #[cfg(feature = "video-export")]
            if allow_motion
                && let Some((ref mut recorder, _)) = video_state
                && let Some(tr) = step.transition
                && tr.glide_ms > 0
                && let Some(end_pos) = pre_target_pos
            {
                let start_pos =
                    prev_pointer.unwrap_or_else(|| viewport_center_physical(&step_metrics, scale));
                let dx = end_pos[0] - start_pos[0];
                let dy = end_pos[1] - start_pos[1];
                let dist_logical = (dx * dx + dy * dy).sqrt() / scale.max(0.5);
                let glide_ticks = effective_glide_ticks(sched, tr.glide_ms, dist_logical);
                let (travel_ticks, settle_ticks) = split_glide_travel_and_settle_ticks_with_tempo(
                    glide_ticks,
                    sched.frame_ticks,
                    sched.tempo,
                );
                let glide_spent = emit_glide_frames(
                    &mut renderer,
                    &state,
                    start_pos,
                    end_pos,
                    travel_ticks,
                    settle_ticks,
                    sched.frame_ticks,
                    |rgba, fticks, _| {
                        let fticks_i64 = i64::try_from(fticks)
                            .map_err(|_| format!("glide frame ticks {fticks} overflows i64"))?;
                        recorder.write_rgba_frame_ticks(rgba, fticks_i64, false)?;
                        Ok(())
                    },
                )?;
                spent_ticks = spent_ticks.saturating_add(glide_spent);
                if glide_spent > 0 {
                    prev_pointer = Some(end_pos);
                }
            }

            // Beat 2: Click-ripple at target center.
            #[cfg(feature = "video-export")]
            if allow_motion
                && let Some((ref mut recorder, _)) = video_state
                && let Some(click_pos) = pre_target_pos
            {
                let click_spent = emit_click_frames(
                    &mut renderer,
                    &state,
                    click_pos,
                    sched.click_ticks,
                    sched.frame_ticks,
                    |rgba, fticks, _| {
                        let fticks_i64 = i64::try_from(fticks)
                            .map_err(|_| format!("click frame ticks {fticks} overflows i64"))?;
                        recorder.write_rgba_frame_ticks(rgba, fticks_i64, false)?;
                        Ok(())
                    },
                )?;
                spent_ticks = spent_ticks.saturating_add(click_spent);
                if click_spent > 0 {
                    prev_pointer = Some(click_pos);
                }
            }
        }

        // Beat 3: Action dispatch + focus tracking + optional post-action camera + spherical orbit.
        if matches!(
            step.action,
            StudioAction::FeatureBuilderSetParam { .. }
                | StudioAction::ParamSet { .. }
                | StudioAction::ToolSetupSetParam { .. }
        ) {
            state.focused_semantic_id = effective_target_id.map(str::to_owned);
        } else {
            state.focused_semantic_id = None;
        }
        let pre_camera = state.scene.camera;
        #[cfg(feature = "video-export")]
        let pre_explode_factor = state.explode_factor;
        let action_result: Result<(), String> = if let Some(replay_res) = ui_replay_outcome {
            replay_res
        } else {
            match &step.action {
                StudioAction::UiClick { target_id } => {
                    match renderer.ui_click_id(target_id, &mut state) {
                        Ok(pos) => {
                            drag_end_pointer = renderer
                                .element_rect_physical(target_id)
                                .is_some()
                                .then_some(pos);
                            Ok(())
                        }
                        Err(err) => Err(err),
                    }
                }
                StudioAction::UiType {
                    target_id,
                    text,
                    submit,
                } => match renderer.ui_type_into_id(
                    target_id,
                    text,
                    submit.unwrap_or(false),
                    &mut state,
                ) {
                    Ok(pos) => {
                        drag_end_pointer = Some(pos);
                        Ok(())
                    }
                    Err(err) => Err(err),
                },
                StudioAction::UiSelectOption {
                    trigger_id,
                    option_id,
                } => match renderer.ui_select_popover_option(trigger_id, option_id, &mut state) {
                    Ok(pos) => {
                        drag_end_pointer = Some(pos);
                        Ok(())
                    }
                    Err(err) => Err(err),
                },
                StudioAction::UiKeyPress { key } => renderer.ui_key_press(key, &mut state),
                _ => state
                    .dispatch_action(&step.action)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
            }
        };
        if let Err(err) = action_result {
            checks.insert("action".to_owned(), false);
            failure_reasons.push(format!(
                "action `{}` failed: {err}",
                step.action.action_name()
            ));
        } else {
            checks.insert("action".to_owned(), true);
        }

        if let Some(cam) = &step.camera
            && let Err(err) = apply_trajectory_camera(&mut state, cam)
        {
            checks.insert("camera".to_owned(), false);
            failure_reasons.push(err);
        }
        let post_camera = state.scene.camera;

        #[cfg(feature = "video-export")]
        if allow_motion && let Some((ref mut recorder, _)) = video_state {
            let cam_changed = state.workspace != WorkspaceMode::Drawing
                && camera_changed(&pre_camera, &post_camera);
            let target_explode_factor = state.explode_factor;
            let is_explode_trigger = matches!(
                step.action,
                StudioAction::ExplodeAuto | StudioAction::ExplodeSetFactor { .. }
            ) || matches!(
                &step.action,
                StudioAction::UiClick { target_id } if target_id == "explode.auto"
            );
            let is_explode_anim = step.motion == Some(true)
                && is_explode_trigger
                && (target_explode_factor - pre_explode_factor).abs() > 1e-4
                && !state.explode_steps.is_empty();
            let ui_click_unmounted = matches!(
                &step.action,
                StudioAction::UiClick { target_id }
                    if drag_end_pointer.is_none() && renderer.element_rect_physical(target_id).is_none()
            );
            let beat3_ptr = if ui_click_unmounted {
                None
            } else {
                drag_end_pointer.or(pre_target_pos)
            }
            .map(|pos| SyntheticPointer {
                x: pos[0],
                y: pos[1],
                click_progress: None,
            });

            if is_explode_anim {
                animate_explode_step(
                    recorder,
                    &mut renderer,
                    &mut state,
                    sched,
                    &pre_camera,
                    &post_camera,
                    pre_explode_factor,
                    target_explode_factor,
                    cam_changed,
                    beat3_ptr,
                    &mut spent_ticks,
                )?;
            } else {
                let cam_frames = split_beat_frame_ticks(sched.camera_ticks, sched.frame_ticks);
                if !cam_frames.is_empty() && cam_changed {
                    let n = cam_frames.len();
                    for (fi, &fticks) in cam_frames.iter().enumerate() {
                        let t = (fi + 1) as f64 / n as f64;
                        let e = ease_in_out_cubic_f64(t);
                        state.scene.camera =
                            interpolate_camera_spherical(&pre_camera, &post_camera, e);
                        state.scene_revision = state.scene_revision.saturating_add(1);
                        let rgba = renderer.render_frame(&state, true, beat3_ptr)?;
                        let fticks_i64 = i64::try_from(fticks)
                            .map_err(|_| format!("camera frame ticks {fticks} overflows i64"))?;
                        recorder.write_rgba_frame_ticks(rgba, fticks_i64, false)?;
                        spent_ticks = spent_ticks.saturating_add(fticks);
                    }
                    state.scene.camera = post_camera;
                    state.scene_revision = state.scene_revision.saturating_add(1);
                }
            }

            let is_motion_play_trigger = matches!(step.action, StudioAction::MotionTogglePlay)
                || matches!(
                    &step.action,
                    StudioAction::UiClick { target_id }
                        if target_id == "lower_panel.timeline.play" || target_id == "motion.play"
                );
            if step.motion == Some(true)
                && is_motion_play_trigger
                && state.motion.playing
                && state
                    .motion
                    .result
                    .as_ref()
                    .is_some_and(|r| r.steps.len() > 1)
            {
                animate_motion_playback(
                    recorder,
                    &mut renderer,
                    &mut state,
                    sched,
                    beat3_ptr,
                    &mut spent_ticks,
                )?;
            }
        }
        #[cfg(not(feature = "video-export"))]
        let _ = (&pre_camera, &post_camera, &step_metrics);

        let body_count = state.bodies.len();
        let volume_mm3 = state
            .last_eval
            .as_deref()
            .map_or(0.0, total_eval_volume_mm3);
        let watertight = state
            .last_eval
            .as_deref()
            .is_some_and(all_bodies_watertight);
        let workspace = state.workspace.label().to_owned();
        let min_fos = state.sim_setup.min_fos;
        let explode_factor = state.explode_factor;

        // Beat 4: Settled crisp still frame + VFR hold for remaining step ticks.
        // Do NOT fall back to `pre_target_pos` if the target widget closed during Beat 3.
        let post_target_pos = resolve_beat4_settled_pointer(
            &mut renderer,
            &state,
            phys_w,
            phys_h,
            scale,
            effective_target_id,
            drag_end_pointer,
        )?;
        let settled_ptr = post_target_pos.map(|p| SyntheticPointer {
            x: p[0],
            y: p[1],
            click_progress: None,
        });
        let rgba = renderer.render_frame(&state, false, settled_ptr)?;
        #[cfg(feature = "video-export")]
        if let Some(pos) = post_target_pos.or(pre_target_pos) {
            prev_pointer = Some(pos);
        }
        #[cfg(not(feature = "video-export"))]
        let _ = pre_target_pos;

        let rel_frame = format!("frames/step-{:02}.png", idx + 1);
        let frame_abs = opts.out_dir.join(&rel_frame);
        let png_bytes = encode_rgba8_to_png(phys_w, phys_h, rgba)?;
        fs::write(&frame_abs, &png_bytes)
            .map_err(|err| format!("failed to write frame `{}`: {err}", frame_abs.display()))?;

        #[cfg(feature = "video-export")]
        if let Some((ref mut recorder, _)) = video_state {
            let mut rem_hold = sched.total_ticks.saturating_sub(spent_ticks);
            const MAX_HOLD_CHUNK_TICKS: u64 = 30_000;
            while rem_hold > 0 {
                let chunk = rem_hold.min(MAX_HOLD_CHUNK_TICKS);
                let hold_i64 = i64::try_from(chunk)
                    .map_err(|_| format!("hold frame ticks {chunk} overflows i64"))?;
                recorder.write_rgba_frame_ticks(rgba, hold_i64, false)?;
                rem_hold -= chunk;
            }
        }

        let mut measured_ssim = None;
        if let Some(assertion) = &step.assert {
            measured_ssim = evaluate_step_assertion(
                assertion,
                idx,
                body_count,
                volume_mm3,
                watertight,
                &workspace,
                min_fos,
                explode_factor,
                rgba,
                phys_w,
                phys_h,
                opts.reference_frames_dir.as_deref(),
                &mut checks,
                &mut failure_reasons,
            );
        }

        let step_passed = failure_reasons.is_empty();
        step_reports.push(StepReport {
            index: idx,
            chapter: step.chapter.clone(),
            title: step.title.clone(),
            action: step.action.action_name().to_owned(),
            passed: step_passed,
            checks,
            failure_reasons,
            frame_path: rel_frame,
            duration_ms: sched.duration_ms(),
            body_count,
            volume_mm3,
            watertight,
            workspace,
            ssim: measured_ssim,
        });
    }

    #[cfg(feature = "video-export")]
    let video_path = if let Some((recorder, rel_video)) = video_state {
        let stats = recorder.finish()?;
        if stats.bytes_written == 0 {
            return Err("video recorder wrote 0 bytes".to_owned());
        }
        Some(rel_video)
    } else {
        None
    };

    #[cfg(not(feature = "video-export"))]
    let video_path: Option<String> = None;

    let guide_rel = "guide.md".to_owned();
    let guide_md = render_markdown_guide(trajectory, &step_reports);
    let guide_abs = opts.out_dir.join(&guide_rel);
    fs::write(&guide_abs, guide_md)
        .map_err(|err| format!("failed to write `{}`: {err}", guide_abs.display()))?;

    let tutorial_rel = "tutorial.json".to_owned();
    let tutorial_json = serde_json::to_string_pretty(&trajectory.to_tutorial_spec())
        .map_err(|err| format!("failed to serialize tutorial.json: {err}"))?;
    let tutorial_abs = opts.out_dir.join(&tutorial_rel);
    fs::write(&tutorial_abs, tutorial_json)
        .map_err(|err| format!("failed to write `{}`: {err}", tutorial_abs.display()))?;

    let captions_rel = "captions.srt".to_owned();
    let captions_srt = render_captions_srt(trajectory, &schedules);
    let captions_abs = opts.out_dir.join(&captions_rel);
    fs::write(&captions_abs, captions_srt)
        .map_err(|err| format!("failed to write `{}`: {err}", captions_abs.display()))?;

    let script_rel = "script.md".to_owned();
    let script_md = render_voiceover_script(
        trajectory,
        &step_reports,
        &schedules,
        [phys_w, phys_h],
        video_path.as_deref(),
        &captions_rel,
    );
    let script_abs = opts.out_dir.join(&script_rel);
    fs::write(&script_abs, script_md)
        .map_err(|err| format!("failed to write `{}`: {err}", script_abs.display()))?;

    let failed_steps = step_reports.iter().filter(|s| !s.passed).count();
    let report = TrajectoryReport {
        schema_version: trajectory.schema_version,
        id: trajectory.id.clone(),
        title: trajectory.title.clone(),
        passed: failed_steps == 0,
        total_steps: step_reports.len(),
        failed_steps,
        steps: step_reports,
        video_path,
        guide_path: guide_rel,
        tutorial_path: tutorial_rel,
        captions_path: captions_rel,
        script_path: script_rel,
    };

    let report_json = serde_json::to_string_pretty(&report)
        .map_err(|err| format!("failed to serialize report.json: {err}"))?;
    let report_abs = opts.out_dir.join("report.json");
    fs::write(&report_abs, report_json)
        .map_err(|err| format!("failed to write `{}`: {err}", report_abs.display()))?;

    Ok(report)
}

fn ensure_video_support(mode: TrajectoryVideoMode) -> Result<(), String> {
    #[cfg(feature = "video-export")]
    {
        let _ = mode;
        Ok(())
    }
    #[cfg(not(feature = "video-export"))]
    {
        if mode != TrajectoryVideoMode::None {
            return Err(
                "video export requires building with `--features video-export`, or pass `--video none`"
                    .to_owned(),
            );
        }
        Ok(())
    }
}

#[cfg(feature = "video-export")]
fn create_video_recorder(
    trajectory: &Trajectory,
    schedules: &[StepSchedule],
    out_dir: &Path,
    mode: TrajectoryVideoMode,
    width: u32,
    height: u32,
) -> Result<Option<(crate::session_recorder::SessionRecorder<fs::File>, String)>, String> {
    use vidr::media::{ChapterSource, OutputKind};

    use crate::session_recorder::{SESSION_TIMEBASE_DEN, SessionRecorder, SessionRecorderConfig};

    let container = match mode {
        TrajectoryVideoMode::Mp4 => OutputKind::Mp4,
        TrajectoryVideoMode::Mkv => OutputKind::Mkv,
        TrajectoryVideoMode::None => return Ok(None),
    };

    let rel_name = format!("walkthrough.{}", container.extension());
    let video_path = out_dir.join(&rel_name);
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&video_path)
        .map_err(|err| format!("failed to create `{}`: {err}", video_path.display()))?;

    let chapters = build_video_chapters(
        trajectory,
        schedules,
        SESSION_TIMEBASE_DEN,
        ChapterSource::Chpl,
    );

    let mut cfg = SessionRecorderConfig::new(width, height, container);
    cfg.motion_fps = trajectory
        .motion_fps
        .unwrap_or(DEFAULT_MOTION_FPS)
        .clamp(1, 120);
    cfg.chapters = chapters;
    let recorder = SessionRecorder::new(file, cfg)?;
    Ok(Some((recorder, rel_name)))
}

#[cfg(feature = "video-export")]
#[allow(clippy::too_many_arguments)]
fn animate_explode_step(
    recorder: &mut crate::session_recorder::SessionRecorder<fs::File>,
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    sched: StepSchedule,
    pre_camera: &OrbitCamera,
    post_camera: &OrbitCamera,
    pre_factor: f64,
    target_factor: f64,
    cam_changed: bool,
    pointer: Option<SyntheticPointer>,
    spent_ticks: &mut u64,
) -> Result<(), String> {
    const EXPLODE_TRANSITION_MS: u64 = 1_200;
    let reserve_still = sched
        .frame_ticks
        .min(sched.total_ticks.saturating_sub(*spent_ticks));
    let avail = sched
        .total_ticks
        .saturating_sub(*spent_ticks)
        .saturating_sub(reserve_still);
    let desired = if sched.camera_ticks > 0 {
        sched.camera_ticks.max(sched.scale_ticks(1_000))
    } else {
        sched.scale_ticks(EXPLODE_TRANSITION_MS)
    };
    let anim_ticks = desired.min(avail);
    let frames = split_beat_frame_ticks(anim_ticks, sched.frame_ticks);
    let post_toast = state.toast.clone();
    let n = frames.len();
    for (fi, &fticks) in frames.iter().enumerate() {
        let t = (fi + 1) as f64 / n as f64;
        let e = ease_in_out_cubic_f64(t);
        if cam_changed {
            state.scene.camera = interpolate_camera_spherical(pre_camera, post_camera, e);
        }
        state.set_explode_factor(pre_factor + (target_factor - pre_factor) * e);
        state.scene_revision = state.scene_revision.saturating_add(1);
        let rgba = renderer.render_frame(state, true, pointer)?;
        let fticks_i64 = i64::try_from(fticks)
            .map_err(|_| format!("explode frame ticks {fticks} overflows i64"))?;
        recorder.write_rgba_frame_ticks(rgba, fticks_i64, false)?;
        *spent_ticks = spent_ticks.saturating_add(fticks);
    }
    state.scene.camera = *post_camera;
    state.set_explode_factor(target_factor);
    state.toast = post_toast;
    state.scene_revision = state.scene_revision.saturating_add(1);
    Ok(())
}

#[cfg(feature = "video-export")]
fn animate_motion_playback(
    recorder: &mut crate::session_recorder::SessionRecorder<fs::File>,
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    sched: StepSchedule,
    pointer: Option<SyntheticPointer>,
    spent_ticks: &mut u64,
) -> Result<(), String> {
    let Some(step_count) = state.motion.result.as_ref().map(|r| r.steps.len()) else {
        return Ok(());
    };
    if step_count <= 1 {
        return Ok(());
    }
    let max_step = step_count - 1;
    let start_step = if state.motion.playback_step >= max_step {
        0
    } else {
        state.motion.playback_step
    };
    if state.motion.playback_step != start_step {
        let _ = state.scrub_motion_step(start_step);
    }
    let reserve_still = sched
        .frame_ticks
        .min(sched.total_ticks.saturating_sub(*spent_ticks));
    let avail = sched
        .hold_ticks
        .min(sched.total_ticks.saturating_sub(*spent_ticks))
        .saturating_sub(reserve_still);
    let frames = split_beat_frame_ticks(avail, sched.frame_ticks);
    let n = frames.len();
    let span = max_step.saturating_sub(start_step);
    for (fi, &fticks) in frames.iter().enumerate() {
        let target_step = (start_step + ((fi + 1).saturating_mul(span)) / n).min(max_step);
        if state.motion.playback_step != target_step {
            let _ = state.scrub_motion_step(target_step);
        }
        let rgba = renderer.render_frame(state, true, pointer)?;
        let fticks_i64 = i64::try_from(fticks)
            .map_err(|_| format!("motion frame ticks {fticks} overflows i64"))?;
        recorder.write_rgba_frame_ticks(rgba, fticks_i64, false)?;
        *spent_ticks = spent_ticks.saturating_add(fticks);
    }
    if state.motion.playback_step != max_step {
        let _ = state.scrub_motion_step(max_step);
    }
    Ok(())
}

#[cfg(feature = "video-export")]
pub(super) fn build_video_chapters(
    trajectory: &Trajectory,
    schedules: &[StepSchedule],
    timescale: u32,
    source: vidr::media::ChapterSource,
) -> Vec<vidr::media::Chapter> {
    let mut ranges: Vec<(String, u64, u64)> = Vec::new();
    for (step, sched) in trajectory.steps.iter().zip(schedules.iter()) {
        if let Some((prev_title, _, prev_end)) = ranges.last_mut()
            && prev_title == &step.chapter
        {
            *prev_end = sched.end_ticks();
        } else {
            ranges.push((step.chapter.clone(), sched.start_ticks, sched.end_ticks()));
        }
    }
    ranges
        .into_iter()
        .map(|(title, start, end)| vidr::media::Chapter {
            start,
            duration: Some(end.saturating_sub(start)),
            timescale,
            title,
            source,
        })
        .collect()
}

fn orbit_camera_from_trajectory(
    base: &OrbitCamera,
    cam: &TrajectoryCamera,
) -> Result<OrbitCamera, String> {
    let mut up = cam.up;
    let up_len = (up[0] * up[0] + up[1] * up[1] + up[2] * up[2]).sqrt();
    if !up_len.is_finite() || up_len <= 1e-9 {
        return Err("trajectory camera up vector must be non-zero".to_owned());
    }
    up[0] /= up_len;
    up[1] /= up_len;
    up[2] /= up_len;

    let mut next = *base;
    next.eye = cam.eye;
    next.target = cam.target;
    next.up = up;
    if let Some(fov_deg) = cam.fov_y {
        next.fov_y = fov_deg.to_radians();
    }
    next.validate()
        .map_err(|err| format!("invalid trajectory camera: {err}"))?;
    Ok(next)
}

pub(super) fn apply_trajectory_camera(
    state: &mut StudioState,
    cam: &TrajectoryCamera,
) -> Result<(), String> {
    let next = orbit_camera_from_trajectory(&state.scene.camera, cam)?;
    state.scene.camera = next;
    state.scene_revision = state.scene_revision.saturating_add(1);
    Ok(())
}

fn total_eval_volume_mm3(eval: &PartEvaluation) -> f64 {
    eval.combined_mass.as_ref().map_or(0.0, |m| m.volume)
}

fn all_bodies_watertight(eval: &PartEvaluation) -> bool {
    !eval.bodies.is_empty()
        && eval.bodies.values().all(|b| {
            b.solid
                .model
                .check_manifold_and_euler(b.solid.solid)
                .is_ok()
        })
}

pub(super) fn logical_size_from_physical(
    phys_w: u32,
    phys_h: u32,
    scale: f32,
) -> Result<(u32, u32), String> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(format!(
            "trajectory ui_scale must be positive and finite, got {scale}"
        ));
    }
    if !phys_w.is_multiple_of(2) || !phys_h.is_multiple_of(2) {
        return Err(format!(
            "trajectory physical resolution [{phys_w}, {phys_h}] must have even width and height"
        ));
    }
    let logical_w = (phys_w as f32 / scale).round() as u32;
    let logical_h = (phys_h as f32 / scale).round() as u32;
    if logical_w == 0 || logical_h == 0 {
        return Err(format!(
            "trajectory resolution [{phys_w}, {phys_h}] at ui_scale {scale} produces zero logical size"
        ));
    }
    let roundtrip_w = (logical_w as f32 * scale).round() as u32;
    let roundtrip_h = (logical_h as f32 * scale).round() as u32;
    if roundtrip_w != phys_w || roundtrip_h != phys_h {
        return Err(format!(
            "trajectory resolution [{phys_w}, {phys_h}] is not an exact multiple of ui_scale {scale} (logical [{logical_w}, {logical_h}] round-trips to [{roundtrip_w}, {roundtrip_h}])"
        ));
    }
    Ok((logical_w, logical_h))
}
