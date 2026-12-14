//! Zero-LLM deterministic trajectory replay compiler emitting CI reports,
//! chaptered VFR video, Markdown guides, voiceover scripts, SRT captions, and `tutorial.json`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use calibr::features::PartEvaluation;
#[cfg(any(test, feature = "video-export"))]
use calibr::view::OrbitCamera;
use calibr_axp::{StepAssertion, StudioAction, Trajectory, TrajectoryCamera};
use serde::{Deserialize, Serialize};

use crate::automation::{compute_ui_tree, ui_semantic_slug};
use crate::components::CadIcon;
use crate::render_studio::encode_rgba8_to_png;
use crate::state::{LayoutMetrics, StudioState, compute_layout};
#[cfg(any(test, feature = "video-export"))]
use crate::state::{SimCollectorTarget, SimSetupState, WorkspaceMode, face_anchor_and_normal};
use crate::studio_renderer::{
    PersistentStudioRenderer, SyntheticPointer, resolve_pointer_from_ui_tree,
};

const DEFAULT_WIDTH: u32 = 1280;
const DEFAULT_HEIGHT: u32 = 720;
const DEFAULT_UI_SCALE: f32 = 1.0;
const DEFAULT_MOTION_FPS: u32 = 60;
const MIN_TICK_UNIT: u64 = 60;
#[cfg(any(test, feature = "video-export"))]
const GLIDE_HOVER_SETTLE_MS: u64 = 220;
#[cfg(any(test, feature = "video-export"))]
const GLIDE_HOVER_SETTLE_TICKS: u64 = GLIDE_HOVER_SETTLE_MS * MIN_TICK_UNIT;
const PACE_SETTLE_PADDING_MS: u64 = 800;
const SSIM_C1: f64 = 6.5025;
const SSIM_C2: f64 = 58.5225;
const SSIM_BLOCK_SIZE: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StepSchedule {
    start_ticks: u64,
    total_ticks: u64,
    #[cfg_attr(not(any(test, feature = "video-export")), allow(dead_code))]
    frame_ticks: u64,
    #[cfg_attr(not(any(test, feature = "video-export")), allow(dead_code))]
    glide_ticks: u64,
    #[cfg_attr(not(any(test, feature = "video-export")), allow(dead_code))]
    click_ticks: u64,
    #[cfg_attr(not(any(test, feature = "video-export")), allow(dead_code))]
    camera_ticks: u64,
    #[cfg_attr(not(test), allow(dead_code))]
    hold_ticks: u64,
}

impl StepSchedule {
    const fn start_ms(self) -> u64 {
        self.start_ticks / MIN_TICK_UNIT
    }

    const fn end_ticks(self) -> u64 {
        self.start_ticks.saturating_add(self.total_ticks)
    }

    const fn end_ms(self) -> u64 {
        self.end_ticks() / MIN_TICK_UNIT
    }

    const fn duration_ms(self) -> u64 {
        self.total_ticks / MIN_TICK_UNIT
    }
}

fn pace_wpm_ms(narration: &str, pace_wpm: Option<u32>) -> u64 {
    let Some(wpm) = pace_wpm else {
        return 0;
    };
    let word_count = narration.split_whitespace().count() as u64;
    if word_count == 0 {
        return 0;
    }
    let safe_wpm = u64::from(wpm.max(1));
    let speech_ms = word_count.saturating_mul(60_000).div_ceil(safe_wpm);
    speech_ms.saturating_add(PACE_SETTLE_PADDING_MS)
}

fn build_step_schedules(trajectory: &Trajectory) -> Vec<StepSchedule> {
    let motion_fps = trajectory
        .motion_fps
        .unwrap_or(DEFAULT_MOTION_FPS)
        .clamp(1, 120);
    let frame_ticks = (60_000 / u64::from(motion_fps)).max(MIN_TICK_UNIT);
    let mut out = Vec::with_capacity(trajectory.steps.len());
    let mut cursor_ticks = 0u64;

    for step in &trajectory.steps {
        let effective_ms = step
            .duration_ms
            .max(pace_wpm_ms(&step.narration, trajectory.pace_wpm));
        let total_ticks = effective_ms.saturating_mul(MIN_TICK_UNIT);
        let min_hold_ticks = frame_ticks.min(total_ticks);
        let max_motion_ticks = total_ticks.saturating_sub(min_hold_ticks);

        let (raw_glide, raw_click, raw_camera) = match step.transition {
            Some(tr) => (
                tr.glide_ms.saturating_mul(MIN_TICK_UNIT),
                tr.click_ms.saturating_mul(MIN_TICK_UNIT),
                tr.camera_ms.saturating_mul(MIN_TICK_UNIT),
            ),
            None => (0, 0, 0),
        };
        let raw_sum = raw_glide
            .saturating_add(raw_click)
            .saturating_add(raw_camera);
        let (glide_ticks, click_ticks, camera_ticks) = if raw_sum == 0 || max_motion_ticks == 0 {
            (0, 0, 0)
        } else if raw_sum <= max_motion_ticks {
            (raw_glide, raw_click, raw_camera)
        } else {
            (
                ((u128::from(raw_glide) * u128::from(max_motion_ticks)) / u128::from(raw_sum))
                    as u64,
                ((u128::from(raw_click) * u128::from(max_motion_ticks)) / u128::from(raw_sum))
                    as u64,
                ((u128::from(raw_camera) * u128::from(max_motion_ticks)) / u128::from(raw_sum))
                    as u64,
            )
        };
        let motion_sum = glide_ticks
            .saturating_add(click_ticks)
            .saturating_add(camera_ticks);
        let hold_ticks = total_ticks.saturating_sub(motion_sum);

        out.push(StepSchedule {
            start_ticks: cursor_ticks,
            total_ticks,
            frame_ticks,
            glide_ticks,
            click_ticks,
            camera_ticks,
            hold_ticks,
        });
        cursor_ticks = cursor_ticks.saturating_add(total_ticks);
    }
    out
}

#[cfg(any(test, feature = "video-export"))]
fn split_beat_frame_ticks(beat_ticks: u64, frame_ticks: u64) -> Vec<u64> {
    if beat_ticks < MIN_TICK_UNIT {
        return Vec::new();
    }
    if beat_ticks < frame_ticks {
        return vec![beat_ticks];
    }
    let count = (beat_ticks / frame_ticks) as usize;
    let mut out = vec![frame_ticks; count];
    let rem = beat_ticks % frame_ticks;
    if rem >= MIN_TICK_UNIT {
        out.push(rem);
    } else if rem > 0
        && let Some(last) = out.last_mut()
    {
        *last = last.saturating_add(rem);
    }
    out
}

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
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileTrajectoryOptions {
    /// Destination directory where `report.json`, `guide.md`, `script.md`, `captions.srt`, `tutorial.json`, `frames/`, and optional video are written.
    pub out_dir: PathBuf,
    /// Video container encoding mode.
    pub video: TrajectoryVideoMode,
    /// Optional directory containing reference `step-XX.png` frames for SSIM assertions.
    pub reference_frames_dir: Option<PathBuf>,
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
    ensure_video_support(opts.video)?;

    let frames_dir = opts.out_dir.join("frames");
    fs::create_dir_all(&frames_dir).map_err(|err| {
        format!(
            "failed to create trajectory output directory `{}`: {err}",
            frames_dir.display()
        )
    })?;

    let [phys_res_w, phys_res_h] = trajectory
        .resolution
        .unwrap_or([DEFAULT_WIDTH, DEFAULT_HEIGHT]);
    let scale = trajectory.ui_scale.unwrap_or(DEFAULT_UI_SCALE);
    let (logical_w, logical_h) = logical_size_from_physical(phys_res_w, phys_res_h, scale)?;
    let schedules = build_step_schedules(trajectory);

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

        let pre_target_pos = step.target_semantic_id.as_deref().and_then(|target_id| {
            resolve_step_pointer_pos(&renderer, &state, phys_w, phys_h, scale, target_id)
        });

        let is_animated_sketch_rect = matches!(step.action, StudioAction::SketchDrawRect { .. })
            && (step.motion == Some(true)
                || step
                    .transition
                    .is_some_and(|tr| tr.glide_ms > 0 || tr.click_ms > 0));
        let has_step_motion = step.motion == Some(true)
            || step
                .transition
                .is_some_and(|tr| tr.glide_ms > 0 || tr.click_ms > 0);

        #[cfg(feature = "video-export")]
        let mut spent_ticks = 0u64;
        let mut drag_end_pointer: Option<[f32; 2]> = None;

        if let StudioAction::SketchDrawRect { min, max } = &step.action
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
                let outcome = run_sim_face_pick_choreography(
                    &mut renderer,
                    &mut state,
                    logical_w,
                    logical_h,
                    scale,
                    sched,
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
        } else {
            // Beat 1: Fast-to-slow eased pointer glide with distance-based duration and 220 ms VFR hover pause.
            #[cfg(feature = "video-export")]
            if let Some((ref mut recorder, _)) = video_state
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
                let (travel_ticks, settle_ticks) =
                    split_glide_travel_and_settle_ticks(glide_ticks, sched.frame_ticks);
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
            if let Some((ref mut recorder, _)) = video_state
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
            StudioAction::FeatureBuilderSetParam { .. } | StudioAction::ParamSet { .. }
        ) {
            state.focused_semantic_id = step.target_semantic_id.clone();
        } else {
            state.focused_semantic_id = None;
        }
        let pre_camera = state.scene.camera;
        if let Err(err) = state.dispatch_action(&step.action) {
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
        if let Some((ref mut recorder, _)) = video_state {
            let cam_frames = split_beat_frame_ticks(sched.camera_ticks, sched.frame_ticks);
            if !cam_frames.is_empty()
                && state.workspace != WorkspaceMode::Drawing
                && camera_changed(&pre_camera, &post_camera)
            {
                let beat3_ptr = drag_end_pointer
                    .or(pre_target_pos)
                    .map(|pos| SyntheticPointer {
                        x: pos[0],
                        y: pos[1],
                        click_progress: None,
                    });
                let n = cam_frames.len();
                for (fi, &fticks) in cam_frames.iter().enumerate() {
                    let t = (fi + 1) as f64 / n as f64;
                    let e = ease_in_out_cubic_f64(t);
                    state.scene.camera = interpolate_camera_spherical(&pre_camera, &post_camera, e);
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

        // Beat 4: Settled crisp still frame + VFR hold for remaining step ticks.
        // Do NOT fall back to `pre_target_pos` if the target widget closed during Beat 3.
        let post_target_pos = resolve_beat4_settled_pointer(
            &mut renderer,
            &state,
            phys_w,
            phys_h,
            scale,
            step.target_semantic_id.as_deref(),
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
fn build_video_chapters(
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

fn apply_trajectory_camera(state: &mut StudioState, cam: &TrajectoryCamera) -> Result<(), String> {
    let prev = state.scene.camera;
    let mut up = cam.up;
    let up_len = (up[0] * up[0] + up[1] * up[1] + up[2] * up[2]).sqrt();
    if !up_len.is_finite() || up_len <= 1e-9 {
        return Err("trajectory camera up vector must be non-zero".to_owned());
    }
    up[0] /= up_len;
    up[1] /= up_len;
    up[2] /= up_len;

    state.scene.camera.eye = cam.eye;
    state.scene.camera.target = cam.target;
    state.scene.camera.up = up;
    if let Some(fov_deg) = cam.fov_y {
        state.scene.camera.fov_y = fov_deg.to_radians();
    }
    if let Err(err) = state.scene.camera.validate() {
        state.scene.camera = prev;
        return Err(format!("invalid trajectory camera: {err}"));
    }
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

fn logical_size_from_physical(phys_w: u32, phys_h: u32, scale: f32) -> Result<(u32, u32), String> {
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

/// Projects 3D world coordinates `[x, y, z]` into physical window pixels `[x, y]`.
#[must_use]
pub fn project_world_to_physical(
    state: &StudioState,
    metrics: &LayoutMetrics,
    scale: f32,
    world: [f64; 3],
) -> Option<[f32; 2]> {
    let [vx, vy, vw, vh] = metrics.viewport_rect;
    let proj = state
        .scene
        .camera
        .project_point(world, vw.max(1), vh.max(1))?;
    if !proj[0].is_finite() || !proj[1].is_finite() {
        return None;
    }
    Some([
        (vx as f32) * scale + proj[0] * scale,
        (vy as f32) * scale + proj[1] * scale,
    ])
}

/// Projects sketch-plane `[u, v]` coordinates into physical window pixels `[x, y]`.
#[must_use]
pub fn project_sketch_uv_to_physical(
    state: &StudioState,
    metrics: &LayoutMetrics,
    scale: f32,
    uv: [f64; 2],
) -> Option<[f32; 2]> {
    let (sketch, _) = state.active_sketch.as_ref()?;
    let world = sketch.plane.lift_point(uv);
    project_world_to_physical(state, metrics, scale, world)
}

fn resolve_beat4_settled_pointer(
    renderer: &mut PersistentStudioRenderer,
    state: &StudioState,
    phys_w: u32,
    phys_h: u32,
    scale: f32,
    target_semantic_id: Option<&str>,
    drag_end_pointer: Option<[f32; 2]>,
) -> Result<Option<[f32; 2]>, String> {
    if let Some(pos) = drag_end_pointer {
        return Ok(Some(pos));
    }
    let Some(target_id) = target_semantic_id else {
        return Ok(None);
    };
    let _ = renderer.render_frame(state, false, None)?;
    Ok(resolve_step_pointer_pos(
        renderer, state, phys_w, phys_h, scale, target_id,
    ))
}

fn dropdown_choreography_targets(action: &StudioAction) -> Option<(&'static str, String)> {
    match action {
        StudioAction::WorkspaceSet { workspace } => {
            let slug = crate::state::parse_workspace_mode(workspace)
                .map(|m| ui_semantic_slug(m.label()))
                .unwrap_or_else(|_| ui_semantic_slug(workspace));
            Some(("topbar.workspace-switcher", format!("workspace.{slug}")))
        }
        _ => None,
    }
}

#[cfg(any(test, feature = "video-export"))]
fn sim_face_pick_targets(
    action: &StudioAction,
) -> Option<(&'static str, SimCollectorTarget, &str)> {
    match action {
        StudioAction::SimSetFixedSupport {
            face_set: Some(fs), ..
        } => Some(("sim.fixed_set", SimCollectorTarget::Fixed, fs.as_str())),
        StudioAction::SimSetLoad {
            face_set: Some(fs), ..
        } => Some(("sim.load_set", SimCollectorTarget::Load, fs.as_str())),
        _ => None,
    }
}

#[cfg(not(any(test, feature = "video-export")))]
fn sim_face_pick_targets(action: &StudioAction) -> Option<(&'static str, u8, &str)> {
    match action {
        StudioAction::SimSetFixedSupport {
            face_set: Some(fs), ..
        } => Some(("sim.fixed_set", 0, fs.as_str())),
        StudioAction::SimSetLoad {
            face_set: Some(fs), ..
        } => Some(("sim.load_set", 1, fs.as_str())),
        _ => None,
    }
}

#[cfg(any(test, feature = "video-export"))]
#[allow(clippy::too_many_arguments)]
fn glide_and_click_pos<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &StudioState,
    metrics: &LayoutMetrics,
    scale: f32,
    sched: StepSchedule,
    cur_ptr: &mut Option<[f32; 2]>,
    remaining: &mut u64,
    spent_ticks: &mut u64,
    end_pos: [f32; 2],
    glide_ms: u64,
    click_ms: u64,
    mut on_frame: F,
) -> Result<(), String>
where
    F: FnMut(&[u8], u64, &StudioState, SyntheticPointer) -> Result<(), String>,
{
    let start = cur_ptr.unwrap_or_else(|| viewport_center_physical(metrics, scale));
    let dist_logical = (end_pos[0] - start[0]).hypot(end_pos[1] - start[1]) / scale.max(0.5);
    let raw_glide = effective_glide_ticks(sched, glide_ms, dist_logical).min(*remaining);
    let (travel, settle) = split_glide_travel_and_settle_ticks(raw_glide, sched.frame_ticks);
    let s = emit_glide_frames(
        renderer,
        state,
        start,
        end_pos,
        travel,
        settle,
        sched.frame_ticks,
        |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
    )?;
    *spent_ticks = spent_ticks.saturating_add(s);
    *remaining = remaining.saturating_sub(s);
    *cur_ptr = Some(end_pos);

    if click_ms > 0 {
        let click_ticks = click_ms.saturating_mul(MIN_TICK_UNIT).min(*remaining);
        let c = emit_click_frames(
            renderer,
            state,
            end_pos,
            click_ticks,
            sched.frame_ticks,
            |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
        )?;
        *spent_ticks = spent_ticks.saturating_add(c);
        *remaining = remaining.saturating_sub(c);
    }
    Ok(())
}

#[cfg(any(test, feature = "video-export"))]
#[allow(clippy::too_many_arguments)]
fn emit_hold_frames<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &StudioState,
    ptr_pos: Option<[f32; 2]>,
    hold_ms: u64,
    frame_ticks: u64,
    remaining: &mut u64,
    spent_ticks: &mut u64,
    mut on_frame: F,
) -> Result<(), String>
where
    F: FnMut(&[u8], u64, &StudioState, SyntheticPointer) -> Result<(), String>,
{
    let hold_budget = hold_ms.saturating_mul(MIN_TICK_UNIT).min(*remaining);
    let frames = split_beat_frame_ticks(hold_budget, frame_ticks);
    let ptr = ptr_pos.map_or(
        SyntheticPointer {
            x: -100.0,
            y: -100.0,
            click_progress: None,
        },
        |p| SyntheticPointer {
            x: p[0],
            y: p[1],
            click_progress: None,
        },
    );
    let send_ptr = ptr_pos.map(|_| ptr);
    for fticks in frames {
        let rgba = renderer.render_frame(state, false, send_ptr)?;
        on_frame(rgba, fticks, state, ptr)?;
        *spent_ticks = spent_ticks.saturating_add(fticks);
        *remaining = remaining.saturating_sub(fticks);
    }
    Ok(())
}

#[cfg(any(test, feature = "video-export"))]
#[allow(clippy::too_many_arguments)]
fn run_dropdown_select_choreography<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    logical_w: u32,
    logical_h: u32,
    scale: f32,
    sched: StepSchedule,
    trigger_id: &str,
    option_id: &str,
    initial_pointer: Option<[f32; 2]>,
    mut on_frame: F,
) -> Result<DragChoreographyOutcome, String>
where
    F: FnMut(&[u8], u64, &StudioState, SyntheticPointer) -> Result<(), String>,
{
    let (phys_w, phys_h) = renderer.physical_dimensions();
    let max_motion_ticks = sched
        .total_ticks
        .saturating_sub(sched.frame_ticks.min(sched.total_ticks));
    let mut remaining = max_motion_ticks;
    let mut spent_ticks = 0u64;
    let metrics = compute_layout(state, logical_w, logical_h);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let mut cur_ptr = initial_pointer;

    if let Some(trigger_pos) =
        resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, trigger_id)
    {
        glide_and_click_pos(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut remaining,
            &mut spent_ticks,
            trigger_pos,
            380,
            240,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    }

    state.open_popover_id = Some(trigger_id.to_owned());
    let _ = renderer.render_frame(state, false, None)?;
    let option_reserve_ticks = 900 * MIN_TICK_UNIT;
    let open_hold_ms = ((remaining.saturating_sub(option_reserve_ticks)) / MIN_TICK_UNIT).min(950);
    if open_hold_ms > 0 {
        emit_hold_frames(
            renderer,
            state,
            cur_ptr,
            open_hold_ms,
            sched.frame_ticks,
            &mut remaining,
            &mut spent_ticks,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    }

    if let Some(opt_pos) =
        resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, option_id)
    {
        glide_and_click_pos(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut remaining,
            &mut spent_ticks,
            opt_pos,
            400,
            300,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    }

    state.open_popover_id = None;
    Ok(DragChoreographyOutcome {
        spent_ticks,
        end_pointer: cur_ptr,
    })
}

#[cfg(any(test, feature = "video-export"))]
fn material_search_query(slug: &str, display_name: &str) -> String {
    display_name
        .split(|c: char| c.is_whitespace() || c == '-')
        .find(|tok| tok.len() >= 3 && tok.chars().any(|c| c.is_ascii_digit()))
        .map_or_else(|| slug.to_owned(), str::to_owned)
}

#[cfg(any(test, feature = "video-export"))]
#[allow(clippy::too_many_arguments)]
fn run_material_library_choreography<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    logical_w: u32,
    logical_h: u32,
    scale: f32,
    sched: StepSchedule,
    slug: &str,
    initial_pointer: Option<[f32; 2]>,
    mut on_frame: F,
) -> Result<DragChoreographyOutcome, String>
where
    F: FnMut(&[u8], u64, &StudioState, SyntheticPointer) -> Result<(), String>,
{
    let (phys_w, phys_h) = renderer.physical_dimensions();
    let max_motion_ticks = sched
        .total_ticks
        .saturating_sub(sched.frame_ticks.min(sched.total_ticks));
    let mut remaining = max_motion_ticks;
    let mut spent_ticks = 0u64;
    let metrics = compute_layout(state, logical_w, logical_h);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let mut cur_ptr = initial_pointer;

    if let Some(trigger_pos) =
        resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, "sim.material")
    {
        glide_and_click_pos(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut remaining,
            &mut spent_ticks,
            trigger_pos,
            420,
            280,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    }

    state.open_popover_id = None;
    state.material_library_modal.open = true;
    state.material_library_modal.category = "all".to_owned();
    state.material_library_modal.search.clear();
    state.material_library_modal.preview_slug = state.sim_setup.material_id.clone();
    let _ = renderer.render_frame(state, false, None)?;
    emit_hold_frames(
        renderer,
        state,
        cur_ptr,
        400,
        sched.frame_ticks,
        &mut remaining,
        &mut spent_ticks,
        |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
    )?;

    let mat_id = format!("sim.mat.{slug}");
    let apply_rect = renderer.element_rect_physical("sim.material.apply");
    let mut mat_pos = resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, &mat_id)
        .filter(|pos| apply_rect.is_none_or(|ar| pos[1] < ar[1]));
    let entry = SimSetupState::material_catalog()
        .into_iter()
        .find(|e| e.slug == slug);
    let apply_reserve_ticks = 750 * MIN_TICK_UNIT;
    let select_reserve_ticks = 950 * MIN_TICK_UNIT;

    if let Some(ref cat_entry) = entry
        && cat_entry.category_group != "all"
        && (mat_pos.is_none()
            || remaining > apply_reserve_ticks + select_reserve_ticks + 750 * MIN_TICK_UNIT)
    {
        let cat_id = format!("sim.material.cat.{}", cat_entry.category_group);
        if let Some(cat_pos) =
            resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, &cat_id)
        {
            glide_and_click_pos(
                renderer,
                state,
                &metrics,
                scale,
                sched,
                &mut cur_ptr,
                &mut remaining,
                &mut spent_ticks,
                cat_pos,
                280,
                160,
                |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
            )?;
        }
        state.material_library_modal.category = cat_entry.category_group.to_owned();
        let _ = renderer.render_frame(state, false, None)?;
        emit_hold_frames(
            renderer,
            state,
            cur_ptr,
            240,
            sched.frame_ticks,
            &mut remaining,
            &mut spent_ticks,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
        mat_pos = resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, &mat_id)
            .filter(|pos| apply_rect.is_none_or(|ar| pos[1] < ar[1]));
    }

    if mat_pos.is_none()
        || remaining > apply_reserve_ticks + select_reserve_ticks + 850 * MIN_TICK_UNIT
    {
        let query = entry
            .as_ref()
            .map_or_else(|| slug.to_owned(), |e| material_search_query(slug, &e.name));
        if let Some(search_pos) = resolve_step_pointer_pos(
            renderer,
            state,
            phys_w,
            phys_h,
            scale,
            "sim.material.search",
        ) {
            glide_and_click_pos(
                renderer,
                state,
                &metrics,
                scale,
                sched,
                &mut cur_ptr,
                &mut remaining,
                &mut spent_ticks,
                search_pos,
                280,
                160,
                |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
            )?;
        }
        state.text_input_focused = true;
        for ch in query.chars() {
            state.material_library_modal.search.push(ch);
            let _ = renderer.render_frame(state, false, None)?;
            emit_hold_frames(
                renderer,
                state,
                cur_ptr,
                65,
                sched.frame_ticks,
                &mut remaining,
                &mut spent_ticks,
                |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
            )?;
        }
        emit_hold_frames(
            renderer,
            state,
            cur_ptr,
            250,
            sched.frame_ticks,
            &mut remaining,
            &mut spent_ticks,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
        mat_pos = resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, &mat_id)
            .filter(|pos| apply_rect.is_none_or(|ar| pos[1] < ar[1]));
    }

    if mat_pos.is_none() {
        state.material_library_modal.search = slug.to_owned();
        let _ = renderer.render_frame(state, false, None)?;
        mat_pos = resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, &mat_id);
    }

    if let Some(pos) = mat_pos {
        glide_and_click_pos(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut remaining,
            &mut spent_ticks,
            pos,
            300,
            180,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    }

    state.text_input_focused = false;
    state.material_library_modal.preview_slug = slug.to_owned();
    let _ = renderer.render_frame(state, false, None)?;
    emit_hold_frames(
        renderer,
        state,
        cur_ptr,
        500,
        sched.frame_ticks,
        &mut remaining,
        &mut spent_ticks,
        |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
    )?;

    if let Some(apply_pos) =
        resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, "sim.material.apply")
    {
        glide_and_click_pos(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut remaining,
            &mut spent_ticks,
            apply_pos,
            320,
            220,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    }

    state.material_library_modal.open = false;
    state.text_input_focused = false;
    Ok(DragChoreographyOutcome {
        spent_ticks,
        end_pointer: cur_ptr,
    })
}

#[cfg(any(test, feature = "video-export"))]
#[allow(clippy::too_many_arguments)]
fn run_sketch_start_choreography<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    logical_w: u32,
    logical_h: u32,
    scale: f32,
    sched: StepSchedule,
    plane: &str,
    offset_mm: Option<f64>,
    initial_pointer: Option<[f32; 2]>,
    mut on_frame: F,
) -> Result<DragChoreographyOutcome, String>
where
    F: FnMut(&[u8], u64, &StudioState, SyntheticPointer) -> Result<(), String>,
{
    let (phys_w, phys_h) = renderer.physical_dimensions();
    let max_motion_ticks = sched
        .total_ticks
        .saturating_sub(sched.frame_ticks.min(sched.total_ticks));
    let mut remaining = max_motion_ticks;
    let mut spent_ticks = 0u64;
    let mut metrics = compute_layout(state, logical_w, logical_h);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let mut cur_ptr = initial_pointer;

    if !state.pending_sketch_plane_pick {
        if let Some(create_pos) =
            resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, "tool.create-sketch")
        {
            glide_and_click_pos(
                renderer,
                state,
                &metrics,
                scale,
                sched,
                &mut cur_ptr,
                &mut remaining,
                &mut spent_ticks,
                create_pos,
                350,
                180,
                |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
            )?;
        }
        state.enter_sketch_session();
        metrics = compute_layout(state, logical_w, logical_h);
        state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
        let _ = renderer.render_frame(state, false, None)?;
        let triad_hold_ms = if offset_mm.is_some_and(|o| o.abs() > 1e-6) {
            450
        } else {
            750
        };
        emit_hold_frames(
            renderer,
            state,
            cur_ptr,
            triad_hold_ms,
            sched.frame_ticks,
            &mut remaining,
            &mut spent_ticks,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    }

    if let Some(offset) = offset_mm
        && offset.abs() > 1e-6
    {
        if let Some(off_pos) = resolve_step_pointer_pos(
            renderer,
            state,
            phys_w,
            phys_h,
            scale,
            "sketch.pick_plane.offset",
        ) {
            glide_and_click_pos(
                renderer,
                state,
                &metrics,
                scale,
                sched,
                &mut cur_ptr,
                &mut remaining,
                &mut spent_ticks,
                off_pos,
                300,
                180,
                |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
            )?;
        }
        state.focused_semantic_id = Some("sketch.pick_plane.offset".to_owned());
        state.sketch_plane_offset_mm = offset;
        state.bump_sketch_revision();
        let _ = renderer.render_frame(state, false, None)?;
        emit_hold_frames(
            renderer,
            state,
            cur_ptr,
            400,
            sched.frame_ticks,
            &mut remaining,
            &mut spent_ticks,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
        state.focused_semantic_id = None;
    }

    let plane_id = format!("sketch.pick_plane.{}", plane.trim().to_ascii_lowercase());
    if let Some(plane_pos) =
        resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, &plane_id)
    {
        glide_and_click_pos(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut remaining,
            &mut spent_ticks,
            plane_pos,
            400,
            0,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
        emit_hold_frames(
            renderer,
            state,
            Some(plane_pos),
            240,
            sched.frame_ticks,
            &mut remaining,
            &mut spent_ticks,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
        let click_ticks = 600_u64.saturating_mul(MIN_TICK_UNIT).min(remaining);
        let c = emit_click_frames(
            renderer,
            state,
            plane_pos,
            click_ticks,
            sched.frame_ticks,
            |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
        )?;
        spent_ticks = spent_ticks.saturating_add(c);
    }

    Ok(DragChoreographyOutcome {
        spent_ticks,
        end_pointer: cur_ptr,
    })
}

#[cfg(any(test, feature = "video-export"))]
#[allow(clippy::too_many_arguments)]
fn run_sim_face_pick_choreography<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    logical_w: u32,
    logical_h: u32,
    scale: f32,
    sched: StepSchedule,
    collector_id: &str,
    target_kind: SimCollectorTarget,
    face_set: &str,
    initial_pointer: Option<[f32; 2]>,
    mut on_frame: F,
) -> Result<DragChoreographyOutcome, String>
where
    F: FnMut(&[u8], u64, &StudioState, SyntheticPointer) -> Result<(), String>,
{
    let (phys_w, phys_h) = renderer.physical_dimensions();
    let max_motion_ticks = sched
        .total_ticks
        .saturating_sub(sched.frame_ticks.min(sched.total_ticks));
    let mut remaining = max_motion_ticks;
    let mut spent_ticks = 0u64;
    let metrics = compute_layout(state, logical_w, logical_h);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let mut cur_ptr = initial_pointer;

    if let Some(collector_pos) =
        resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, collector_id)
    {
        glide_and_click_pos(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut remaining,
            &mut spent_ticks,
            collector_pos,
            380,
            260,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    }

    state.active_sim_collector = Some(target_kind);
    let _ = renderer.render_frame(state, false, None)?;
    emit_hold_frames(
        renderer,
        state,
        cur_ptr,
        550,
        sched.frame_ticks,
        &mut remaining,
        &mut spent_ticks,
        |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
    )?;

    if let Some((world_pt, _)) = face_anchor_and_normal(&state.scene, face_set)
        && let Some(face_pos) = renderer
            .element_rect_physical("viewport.surface")
            .and_then(|[vx, vy, vw, vh]| {
                let lw = (vw / scale.max(0.5)).round().max(1.0) as u32;
                let lh = (vh / scale.max(0.5)).round().max(1.0) as u32;
                let proj = state.scene.camera.project_point(world_pt, lw, lh)?;
                (proj[0].is_finite() && proj[1].is_finite())
                    .then_some([vx + proj[0] * scale, vy + proj[1] * scale])
            })
            .or_else(|| project_world_to_physical(state, &metrics, scale, world_pt))
    {
        glide_and_click_pos(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut remaining,
            &mut spent_ticks,
            face_pos,
            420,
            0,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
        let [vp_x, vp_y] = renderer
            .element_rect_physical("viewport.surface")
            .map_or_else(
                || {
                    [
                        metrics.viewport_rect[0] as f32,
                        metrics.viewport_rect[1] as f32,
                    ]
                },
                |[vx, vy, _, _]| [vx / scale.max(0.5), vy / scale.max(0.5)],
            );
        let vx = (face_pos[0] / scale.max(0.5)) - vp_x;
        let vy = (face_pos[1] / scale.max(0.5)) - vp_y;
        state.hover_at(f64::from(vx), f64::from(vy));
        emit_hold_frames(
            renderer,
            state,
            Some(face_pos),
            550,
            sched.frame_ticks,
            &mut remaining,
            &mut spent_ticks,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
        let click_ticks = 750_u64.saturating_mul(MIN_TICK_UNIT).min(remaining);
        let c = emit_click_frames(
            renderer,
            state,
            face_pos,
            click_ticks,
            sched.frame_ticks,
            |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
        )?;
        spent_ticks = spent_ticks.saturating_add(c);
    }

    state.scene.hover = calibr::view::HoverState::default();
    state.bump_scene_revision();
    state.active_sim_collector = None;
    Ok(DragChoreographyOutcome {
        spent_ticks,
        end_pointer: cur_ptr,
    })
}

#[cfg(any(test, feature = "video-export"))]
struct DragChoreographyOutcome {
    spent_ticks: u64,
    end_pointer: Option<[f32; 2]>,
}

#[cfg(any(test, feature = "video-export"))]
#[allow(clippy::too_many_arguments)]
fn emit_glide_frames<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &StudioState,
    start_pos: [f32; 2],
    end_pos: [f32; 2],
    travel_ticks: u64,
    settle_ticks: u64,
    frame_ticks: u64,
    mut on_frame: F,
) -> Result<u64, String>
where
    F: FnMut(&[u8], u64, SyntheticPointer) -> Result<(), String>,
{
    let mut spent = 0u64;
    let dx = end_pos[0] - start_pos[0];
    let dy = end_pos[1] - start_pos[1];
    let travel_frames = split_beat_frame_ticks(travel_ticks, frame_ticks);
    let n = travel_frames.len();
    for (fi, &fticks) in travel_frames.iter().enumerate() {
        let t = (fi + 1) as f32 / n as f32;
        let e = ease_out_quint(t);
        let ptr = SyntheticPointer {
            x: start_pos[0] + dx * e,
            y: start_pos[1] + dy * e,
            click_progress: None,
        };
        let rgba = renderer.render_frame(state, true, Some(ptr))?;
        on_frame(rgba, fticks, ptr)?;
        spent = spent.saturating_add(fticks);
    }
    if settle_ticks >= MIN_TICK_UNIT {
        let settle_ptr = SyntheticPointer {
            x: end_pos[0],
            y: end_pos[1],
            click_progress: None,
        };
        let rgba = renderer.render_frame(state, true, Some(settle_ptr))?;
        on_frame(rgba, settle_ticks, settle_ptr)?;
        spent = spent.saturating_add(settle_ticks);
    }
    Ok(spent)
}

#[cfg(any(test, feature = "video-export"))]
fn emit_click_frames<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &StudioState,
    click_pos: [f32; 2],
    click_ticks: u64,
    frame_ticks: u64,
    mut on_frame: F,
) -> Result<u64, String>
where
    F: FnMut(&[u8], u64, SyntheticPointer) -> Result<(), String>,
{
    let mut spent = 0u64;
    let click_frames = split_beat_frame_ticks(click_ticks, frame_ticks);
    let n = click_frames.len();
    for (fi, &fticks) in click_frames.iter().enumerate() {
        let t = if n <= 1 {
            0.5
        } else {
            fi as f32 / (n - 1) as f32
        };
        let ptr = SyntheticPointer {
            x: click_pos[0],
            y: click_pos[1],
            click_progress: Some(t),
        };
        let rgba = renderer.render_frame(state, true, Some(ptr))?;
        on_frame(rgba, fticks, ptr)?;
        spent = spent.saturating_add(fticks);
    }
    Ok(spent)
}

#[cfg(any(test, feature = "video-export"))]
#[allow(clippy::too_many_arguments)]
fn run_sketch_rect_drag_choreography<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    logical_w: u32,
    logical_h: u32,
    scale: f32,
    sched: StepSchedule,
    target_semantic_id: Option<&str>,
    min: [f64; 2],
    max: [f64; 2],
    initial_pointer: Option<[f32; 2]>,
    mut on_frame: F,
) -> Result<DragChoreographyOutcome, String>
where
    F: FnMut(&[u8], u64, &StudioState, SyntheticPointer) -> Result<(), String>,
{
    let (phys_w, phys_h) = renderer.physical_dimensions();
    let max_motion_ticks = sched
        .total_ticks
        .saturating_sub(sched.frame_ticks.min(sched.total_ticks));
    let mut remaining = max_motion_ticks;
    let mut spent_ticks = 0u64;
    let mut metrics = compute_layout(state, logical_w, logical_h);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let mut cur_ptr = initial_pointer;

    // 1. Glide to `tool.rect`, click ripple, and activate the Rectangle sketch tool.
    let rect_btn_id = target_semantic_id.unwrap_or("tool.rect");
    if let Some(btn_pos) =
        resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, rect_btn_id)
    {
        let start = cur_ptr.unwrap_or_else(|| viewport_center_physical(&metrics, scale));
        let dist_logical = (btn_pos[0] - start[0]).hypot(btn_pos[1] - start[1]) / scale.max(0.5);
        let raw_glide = effective_glide_ticks(sched, 400, dist_logical).min(remaining);
        let (travel, settle) = split_glide_travel_and_settle_ticks(raw_glide, sched.frame_ticks);
        let s = emit_glide_frames(
            renderer,
            state,
            start,
            btn_pos,
            travel,
            settle,
            sched.frame_ticks,
            |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
        )?;
        spent_ticks = spent_ticks.saturating_add(s);
        remaining = remaining.saturating_sub(s);
        cur_ptr = Some(btn_pos);

        let tool_click_ticks = (260 * MIN_TICK_UNIT).min(remaining);
        let c = emit_click_frames(
            renderer,
            state,
            btn_pos,
            tool_click_ticks,
            sched.frame_ticks,
            |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
        )?;
        spent_ticks = spent_ticks.saturating_add(c);
        remaining = remaining.saturating_sub(c);
    }

    state.enter_sketch_tool(CadIcon::Rectangle);
    metrics = compute_layout(state, logical_w, logical_h);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let _ = renderer.render_frame(state, false, None)?;

    // 2. Glide to p0, pause + click ripple, and set `sketch_draw_anchor`.
    let p0 = project_sketch_uv_to_physical(state, &metrics, scale, min);
    let p1 = project_sketch_uv_to_physical(state, &metrics, scale, max);
    if let Some(p0_pos) = p0 {
        let start = cur_ptr.unwrap_or_else(|| viewport_center_physical(&metrics, scale));
        let dist_logical = (p0_pos[0] - start[0]).hypot(p0_pos[1] - start[1]) / scale.max(0.5);
        let move_budget = (360 * MIN_TICK_UNIT)
            .max(recommended_glide_ms(dist_logical).saturating_mul(MIN_TICK_UNIT))
            .min(remaining);
        let settle_budget = (100 * MIN_TICK_UNIT).min(remaining.saturating_sub(move_budget));
        let s = emit_glide_frames(
            renderer,
            state,
            start,
            p0_pos,
            move_budget,
            settle_budget,
            sched.frame_ticks,
            |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
        )?;
        spent_ticks = spent_ticks.saturating_add(s);
        remaining = remaining.saturating_sub(s);
        cur_ptr = Some(p0_pos);

        let start_click_ticks = (150 * MIN_TICK_UNIT).min(remaining);
        let c = emit_click_frames(
            renderer,
            state,
            p0_pos,
            start_click_ticks,
            sched.frame_ticks,
            |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
        )?;
        spent_ticks = spent_ticks.saturating_add(c);
        remaining = remaining.saturating_sub(c);
    }

    state.sketch_draw_anchor = Some(min);
    state.sketch_hover_point = Some(min);
    state.bump_sketch_revision();

    // 3. Interpolate rubber-band drag across `0.0..=1.0` (~450 ms, `ease_out_quint`).
    let drag_budget = (450 * MIN_TICK_UNIT).min(remaining);
    let drag_frames = split_beat_frame_ticks(drag_budget, sched.frame_ticks);
    let start_drag = p0
        .or(cur_ptr)
        .unwrap_or_else(|| viewport_center_physical(&metrics, scale));
    let end_drag = p1.unwrap_or(start_drag);
    let n_drag = drag_frames.len();
    for (fi, &fticks) in drag_frames.iter().enumerate() {
        let t = (fi + 1) as f64 / n_drag as f64;
        let e = ease_out_quint_f64(t);
        state.sketch_hover_point = Some([
            min[0] + (max[0] - min[0]) * e,
            min[1] + (max[1] - min[1]) * e,
        ]);
        state.bump_sketch_revision();
        let e_f32 = e as f32;
        let ptr = SyntheticPointer {
            x: start_drag[0] + (end_drag[0] - start_drag[0]) * e_f32,
            y: start_drag[1] + (end_drag[1] - start_drag[1]) * e_f32,
            click_progress: None,
        };
        let rgba = renderer.render_frame(state, true, Some(ptr))?;
        on_frame(rgba, fticks, state, ptr)?;
        spent_ticks = spent_ticks.saturating_add(fticks);
        remaining = remaining.saturating_sub(fticks);
    }
    cur_ptr = Some(end_drag);

    // 4. Click ripple at p1 and clear preview anchor/hover before `SketchDrawRect` commit.
    if let Some(p1_pos) = p1 {
        let end_click_ticks = (180 * MIN_TICK_UNIT).min(remaining);
        let c = emit_click_frames(
            renderer,
            state,
            p1_pos,
            end_click_ticks,
            sched.frame_ticks,
            |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
        )?;
        spent_ticks = spent_ticks.saturating_add(c);
        cur_ptr = Some(p1_pos);
    }

    state.sketch_draw_anchor = None;
    state.sketch_hover_point = None;
    state.bump_sketch_revision();

    Ok(DragChoreographyOutcome {
        spent_ticks,
        end_pointer: cur_ptr,
    })
}

fn resolve_step_pointer_pos(
    renderer: &PersistentStudioRenderer,
    state: &StudioState,
    phys_w: u32,
    phys_h: u32,
    scale: f32,
    semantic_id: &str,
) -> Option<[f32; 2]> {
    if let Some([x, y, w, h]) = renderer.element_rect_physical(semantic_id) {
        return Some([x + w * 0.5, y + h * 0.5]);
    }
    let tree = compute_ui_tree(state, (0, 0), (phys_w.max(1), phys_h.max(1)), scale);
    resolve_pointer_from_ui_tree(&tree, semantic_id, None).map(|p| [p.x, p.y])
}

#[cfg(any(test, feature = "video-export"))]
fn viewport_center_physical(metrics: &LayoutMetrics, scale: f32) -> [f32; 2] {
    let [vx, vy, vw, vh] = metrics.viewport_rect;
    [
        ((vx as f32) + (vw as f32) * 0.5) * scale,
        ((vy as f32) + (vh as f32) * 0.5) * scale,
    ]
}

#[cfg(any(test, feature = "video-export"))]
fn recommended_glide_ms(dist_logical: f32) -> u64 {
    if !dist_logical.is_finite() || dist_logical < 2.0 {
        return 0;
    }
    (220.0 + 10.0 * dist_logical.sqrt())
        .clamp(250.0, 550.0)
        .round() as u64
}

#[cfg(any(test, feature = "video-export"))]
fn effective_glide_ticks(sched: StepSchedule, configured_glide_ms: u64, dist_logical: f32) -> u64 {
    if configured_glide_ms == 0 {
        return 0;
    }
    let travel_ms = recommended_glide_ms(dist_logical);
    let target_ms = if travel_ms > 0 {
        configured_glide_ms.max(travel_ms.saturating_add(GLIDE_HOVER_SETTLE_MS))
    } else {
        configured_glide_ms
    };
    let target_ticks = target_ms.saturating_mul(MIN_TICK_UNIT);
    let min_hold_ticks = sched.frame_ticks.min(sched.total_ticks);
    let max_glide_ticks = sched
        .glide_ticks
        .saturating_add(sched.hold_ticks.saturating_sub(min_hold_ticks));
    target_ticks.min(max_glide_ticks)
}

#[cfg(any(test, feature = "video-export"))]
fn split_glide_travel_and_settle_ticks(total_glide_ticks: u64, frame_ticks: u64) -> (u64, u64) {
    if total_glide_ticks < MIN_TICK_UNIT {
        return (0, 0);
    }
    if total_glide_ticks > GLIDE_HOVER_SETTLE_TICKS.saturating_add(frame_ticks) {
        (
            total_glide_ticks - GLIDE_HOVER_SETTLE_TICKS,
            GLIDE_HOVER_SETTLE_TICKS,
        )
    } else {
        (total_glide_ticks, 0)
    }
}

#[cfg(any(test, feature = "video-export"))]
fn ease_out_quint(t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    1.0 - (1.0 - u).powi(5)
}

#[cfg(any(test, feature = "video-export"))]
fn ease_out_quint_f64(t: f64) -> f64 {
    let u = t.clamp(0.0, 1.0);
    1.0 - (1.0 - u).powi(5)
}

#[cfg(feature = "video-export")]
fn ease_in_out_cubic_f64(t: f64) -> f64 {
    let u = t.clamp(0.0, 1.0);
    if u < 0.5 {
        4.0 * u * u * u
    } else {
        1.0 - (-2.0 * u + 2.0).powi(3) * 0.5
    }
}

#[cfg(feature = "video-export")]
fn camera_changed(a: &OrbitCamera, b: &OrbitCamera) -> bool {
    let eye_sq = (a.eye[0] - b.eye[0]).powi(2)
        + (a.eye[1] - b.eye[1]).powi(2)
        + (a.eye[2] - b.eye[2]).powi(2);
    let target_sq = (a.target[0] - b.target[0]).powi(2)
        + (a.target[1] - b.target[1]).powi(2)
        + (a.target[2] - b.target[2]).powi(2);
    eye_sq > 1e-8 || target_sq > 1e-8 || (a.fov_y - b.fov_y).abs() > 1e-4
}

#[cfg(any(test, feature = "video-export"))]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[cfg(any(test, feature = "video-export"))]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[cfg(any(test, feature = "video-export"))]
fn scale3(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[cfg(any(test, feature = "video-export"))]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[cfg(any(test, feature = "video-export"))]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(any(test, feature = "video-export"))]
fn norm3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

#[cfg(any(test, feature = "video-export"))]
fn normalize_or(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let len = norm3(v);
    if len.is_finite() && len > 1e-12 {
        scale3(v, 1.0 / len)
    } else {
        fallback
    }
}

#[cfg(any(test, feature = "video-export"))]
fn slerp_unit3(u: [f64; 3], v: [f64; 3], t: f64, preferred_up: [f64; 3]) -> [f64; 3] {
    let dot = dot3(u, v).clamp(-1.0, 1.0);
    if dot > 0.999_999 {
        return normalize_or(add3(scale3(u, 1.0 - t), scale3(v, t)), u);
    }
    if dot < -0.999_999 {
        let mut ortho = cross3(u, preferred_up);
        if norm3(ortho) <= 1e-6 {
            let alt = if u[2].abs() < 0.9 {
                [0.0, 0.0, 1.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            ortho = cross3(u, alt);
        }
        let ortho_unit = normalize_or(ortho, [0.0, 1.0, 0.0]);
        let angle = std::f64::consts::PI * t;
        return normalize_or(
            add3(scale3(u, angle.cos()), scale3(ortho_unit, angle.sin())),
            u,
        );
    }
    let theta = dot.acos();
    let sin_theta = theta.sin();
    let w0 = ((1.0 - t) * theta).sin() / sin_theta;
    let w1 = (t * theta).sin() / sin_theta;
    normalize_or(add3(scale3(u, w0), scale3(v, w1)), u)
}

/// Smoothly interpolates `target` linearly, `(dir, dist)` via spherical slerp, and `fov_y` linearly.
#[cfg(any(test, feature = "video-export"))]
fn interpolate_camera_spherical(a: &OrbitCamera, b: &OrbitCamera, t: f64) -> OrbitCamera {
    let u = t.clamp(0.0, 1.0);
    let target = [
        a.target[0] + (b.target[0] - a.target[0]) * u,
        a.target[1] + (b.target[1] - a.target[1]) * u,
        a.target[2] + (b.target[2] - a.target[2]) * u,
    ];
    let va = sub3(a.eye, a.target);
    let vb = sub3(b.eye, b.target);
    let dist_a = norm3(va).max(1e-9);
    let dist_b = norm3(vb).max(1e-9);
    let dir_a = normalize_or(va, [1.0, 0.0, 0.0]);
    let dir_b = normalize_or(vb, [1.0, 0.0, 0.0]);
    let up_a = normalize_or(a.up, [0.0, 0.0, 1.0]);
    let up_b = normalize_or(b.up, [0.0, 0.0, 1.0]);

    let dir = slerp_unit3(dir_a, dir_b, u, up_a);
    let dist = dist_a + (dist_b - dist_a) * u;
    let eye = add3(target, scale3(dir, dist));
    let up = slerp_unit3(up_a, up_b, u, [0.0, 0.0, 1.0]);
    let fov_y = a.fov_y + (b.fov_y - a.fov_y) * u;
    let ortho_half_height = a.ortho_half_height + (b.ortho_half_height - a.ortho_half_height) * u;
    let near = a.near + (b.near - a.near) * u;
    let far = a.far + (b.far - a.far) * u;

    let mut out = if u < 0.5 { *a } else { *b };
    out.eye = eye;
    out.target = target;
    out.up = up;
    out.fov_y = fov_y;
    out.ortho_half_height = ortho_half_height;
    out.near = near;
    out.far = far;
    out
}

#[allow(clippy::too_many_arguments)]
fn evaluate_step_assertion(
    assertion: &StepAssertion,
    step_idx: usize,
    body_count: usize,
    volume_mm3: f64,
    watertight: bool,
    workspace: &str,
    rgba: &[u8],
    width: u32,
    height: u32,
    reference_frames_dir: Option<&Path>,
    checks: &mut BTreeMap<String, bool>,
    failure_reasons: &mut Vec<String>,
) -> Option<f64> {
    if let Some(expected_bodies) = assertion.body_count {
        let ok = body_count == expected_bodies;
        checks.insert("body_count".to_owned(), ok);
        if !ok {
            failure_reasons.push(format!(
                "expected body_count={expected_bodies}, got {body_count}"
            ));
        }
    }
    if let Some([min_v, max_v]) = assertion.volume_mm3 {
        let ok = volume_mm3.is_finite() && volume_mm3 >= min_v && volume_mm3 <= max_v;
        checks.insert("volume_mm3".to_owned(), ok);
        if !ok {
            failure_reasons.push(format!(
                "expected volume_mm3 in [{min_v:.3}, {max_v:.3}], got {volume_mm3:.3}"
            ));
        }
    }
    if let Some(expected_wt) = assertion.watertight {
        let ok = watertight == expected_wt;
        checks.insert("watertight".to_owned(), ok);
        if !ok {
            failure_reasons.push(format!(
                "expected watertight={expected_wt}, got {watertight}"
            ));
        }
    }
    if let Some(expected_ws) = &assertion.workspace {
        let ok = workspace.eq_ignore_ascii_case(expected_ws.trim());
        checks.insert("workspace".to_owned(), ok);
        if !ok {
            failure_reasons.push(format!(
                "expected workspace `{expected_ws}`, got `{workspace}`"
            ));
        }
    }

    let mut measured_ssim = None;
    if let Some(min_ssim) = assertion.ssim_min {
        if let Some(ref_dir) = reference_frames_dir {
            let ref_path = ref_dir.join(format!("step-{:02}.png", step_idx + 1));
            match compute_png_rgba_ssim(rgba, width, height, &ref_path) {
                Ok(score) => {
                    measured_ssim = Some(score);
                    let ok = score >= min_ssim;
                    checks.insert("ssim_min".to_owned(), ok);
                    if !ok {
                        failure_reasons.push(format!(
                            "SSIM {score:.4} below minimum {min_ssim:.4} against `{}`",
                            ref_path.display()
                        ));
                    }
                }
                Err(err) => {
                    checks.insert("ssim_min".to_owned(), false);
                    failure_reasons.push(err);
                }
            }
        } else {
            checks.insert("ssim_min".to_owned(), false);
            failure_reasons.push("assert.ssim_min requires --reference-frames <dir>".to_owned());
        }
    }
    measured_ssim
}

fn compute_png_rgba_ssim(
    actual_rgba: &[u8],
    width: u32,
    height: u32,
    ref_png_path: &Path,
) -> Result<f64, String> {
    let ref_bytes = fs::read(ref_png_path).map_err(|err| {
        format!(
            "failed to read reference PNG `{}`: {err}",
            ref_png_path.display()
        )
    })?;
    let mut decoder = png::Decoder::new(Cursor::new(&ref_bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|err| format!("failed to decode reference PNG header: {err}"))?;
    let buf_len = reader
        .output_buffer_size()
        .ok_or_else(|| "reference PNG frame size overflow".to_owned())?;
    let mut ref_buf = vec![0u8; buf_len];
    let info = reader
        .next_frame(&mut ref_buf)
        .map_err(|err| format!("failed to decode reference PNG frame: {err}"))?;
    if info.bit_depth != png::BitDepth::Eight {
        return Err(format!(
            "reference PNG `{}` normalized to unsupported bit depth {:?}",
            ref_png_path.display(),
            info.bit_depth
        ));
    }
    if info.width != width || info.height != height {
        return Err(format!(
            "reference PNG `{}` size {}x{} differs from rendered {width}x{height}",
            ref_png_path.display(),
            info.width,
            info.height
        ));
    }

    let ref_stride = match info.color_type {
        png::ColorType::Rgba => 4usize,
        png::ColorType::Rgb => 3usize,
        png::ColorType::GrayscaleAlpha => 2usize,
        png::ColorType::Grayscale => 1usize,
        other => {
            return Err(format!(
                "reference PNG `{}` has unsupported color type {other:?}",
                ref_png_path.display()
            ));
        }
    };
    let actual_luma = rgba_to_luma(actual_rgba);
    let ref_luma = pixels_to_luma(&ref_buf[..info.buffer_size()], ref_stride);
    if actual_luma.len() != ref_luma.len() {
        return Err("luma buffer length mismatch during SSIM comparison".to_owned());
    }
    Ok(grayscale_ssim(
        &actual_luma,
        &ref_luma,
        width as usize,
        height as usize,
    ))
}

fn rgba_to_luma(rgba: &[u8]) -> Vec<f64> {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .map(|px| 0.299 * f64::from(px[0]) + 0.587 * f64::from(px[1]) + 0.114 * f64::from(px[2]))
        .collect()
}

fn pixels_to_luma(pixels: &[u8], stride: usize) -> Vec<f64> {
    pixels
        .chunks_exact(stride)
        .map(|px| {
            if stride >= 3 {
                0.299 * f64::from(px[0]) + 0.587 * f64::from(px[1]) + 0.114 * f64::from(px[2])
            } else {
                f64::from(px[0])
            }
        })
        .collect()
}

fn grayscale_ssim(a: &[f64], b: &[f64], width: usize, height: usize) -> f64 {
    if width < SSIM_BLOCK_SIZE || height < SSIM_BLOCK_SIZE {
        return block_ssim(a, b, width, 0, 0, width, height);
    }
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    let mut y0 = 0usize;
    while y0 + SSIM_BLOCK_SIZE <= height {
        let mut x0 = 0usize;
        while x0 + SSIM_BLOCK_SIZE <= width {
            sum += block_ssim(a, b, width, x0, y0, SSIM_BLOCK_SIZE, SSIM_BLOCK_SIZE);
            count += 1;
            x0 += SSIM_BLOCK_SIZE;
        }
        y0 += SSIM_BLOCK_SIZE;
    }
    if count == 0 {
        1.0
    } else {
        sum / (count as f64)
    }
}

fn block_ssim(
    a: &[f64],
    b: &[f64],
    stride: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
) -> f64 {
    let n = (bw * bh) as f64;
    let mut sum_a = 0.0;
    let mut sum_b = 0.0;
    for dy in 0..bh {
        let row = (y0 + dy) * stride + x0;
        for dx in 0..bw {
            sum_a += a[row + dx];
            sum_b += b[row + dx];
        }
    }
    let mu_a = sum_a / n;
    let mu_b = sum_b / n;

    let mut var_a = 0.0;
    let mut var_b = 0.0;
    let mut cov_ab = 0.0;
    for dy in 0..bh {
        let row = (y0 + dy) * stride + x0;
        for dx in 0..bw {
            let da = a[row + dx] - mu_a;
            let db = b[row + dx] - mu_b;
            var_a += da * da;
            var_b += db * db;
            cov_ab += da * db;
        }
    }
    let denom_n = (n - 1.0).max(1.0);
    var_a /= denom_n;
    var_b /= denom_n;
    cov_ab /= denom_n;

    let num = (2.0 * mu_a * mu_b + SSIM_C1) * (2.0 * cov_ab + SSIM_C2);
    let den = (mu_a * mu_a + mu_b * mu_b + SSIM_C1) * (var_a + var_b + SSIM_C2);
    if den <= 0.0 { 1.0 } else { num / den }
}

fn step_frame_path(steps: &[StepReport], idx: usize) -> String {
    steps.get(idx).map_or_else(
        || format!("frames/step-{:02}.png", idx + 1),
        |r| r.frame_path.clone(),
    )
}

fn format_hms_ms(total_ms: u64, ms_sep: char) -> String {
    let ms = total_ms % 1_000;
    let total_secs = total_ms / 1_000;
    let secs = total_secs % 60;
    let total_mins = total_secs / 60;
    let mins = total_mins % 60;
    let hours = total_mins / 60;
    format!("{hours:02}:{mins:02}:{secs:02}{ms_sep}{ms:03}")
}

fn format_srt_timestamp(total_ms: u64) -> String {
    format_hms_ms(total_ms, ',')
}

fn format_script_timestamp(total_ms: u64) -> String {
    format_hms_ms(total_ms, '.')
}

fn format_duration_mm_ss_ms(total_ms: u64) -> String {
    let ms = total_ms % 1_000;
    let total_secs = total_ms / 1_000;
    let secs = total_secs % 60;
    let mins = total_secs / 60;
    format!("{mins:02}:{secs:02}.{ms:03}")
}

fn render_captions_srt(trajectory: &Trajectory, schedules: &[StepSchedule]) -> String {
    let mut srt = String::new();
    let mut cue_num = 1usize;

    for (step, sched) in trajectory.steps.iter().zip(schedules.iter()) {
        let start_ms = sched.start_ms();
        let end_ms = sched.end_ms();
        let text = step.narration.trim();
        if !text.is_empty() {
            if !srt.is_empty() {
                srt.push('\n');
            }
            let _ = writeln!(
                srt,
                "{cue_num}\n{} --> {}\n{text}",
                format_srt_timestamp(start_ms),
                format_srt_timestamp(end_ms),
            );
            cue_num += 1;
        }
    }

    srt
}

fn render_voiceover_script(
    trajectory: &Trajectory,
    steps: &[StepReport],
    schedules: &[StepSchedule],
    resolution: [u32; 2],
    video_path: Option<&str>,
    captions_path: &str,
) -> String {
    let total_ms = schedules.last().map_or(0, |s| s.end_ms());
    let video_label = video_path.unwrap_or("none");

    let mut md = String::new();
    let _ = write!(
        md,
        "# {}\n\n{}\n\n- Total duration: `{}` (`{} ms`)\n- Resolution: `{}x{}`\n- Video: `{}`\n- Captions: `{}`\n\n",
        trajectory.title,
        trajectory.description,
        format_duration_mm_ss_ms(total_ms),
        total_ms,
        resolution[0],
        resolution[1],
        video_label,
        captions_path,
    );

    let mut current_chapter: Option<&str> = None;
    for (idx, (step, sched)) in trajectory.steps.iter().zip(schedules.iter()).enumerate() {
        let start_ms = sched.start_ms();
        let end_ms = sched.end_ms();
        let duration_ms = sched.duration_ms();
        if current_chapter != Some(step.chapter.as_str()) {
            current_chapter = Some(step.chapter.as_str());
            let _ = write!(md, "## {}\n\n", step.chapter);
        }

        let _ = write!(
            md,
            "### Step {}: {}\n\nTimecode: `{} - {}` (`{} ms`)\n\n",
            idx + 1,
            step.title,
            format_script_timestamp(start_ms),
            format_script_timestamp(end_ms),
            duration_ms,
        );

        let narration = step.narration.trim();
        if narration.is_empty() {
            md.push_str("> (no spoken narration)\n\n");
        } else {
            for line in narration.lines() {
                let trimmed = line.trim_end();
                if trimmed.is_empty() {
                    md.push_str(">\n");
                } else {
                    let _ = writeln!(md, "> {trimmed}");
                }
            }
            md.push('\n');
        }

        let action_name = steps
            .get(idx)
            .map_or_else(|| step.action.action_name(), |r| r.action.as_str());
        let _ = writeln!(md, "- Action: `{action_name}`");
        if let Some(target_id) = &step.target_semantic_id {
            let _ = writeln!(md, "- Spotlight: `{target_id}`");
        }
        if let Some(cam) = &step.camera {
            let _ = writeln!(
                md,
                "- Camera: eye `{:?}`, target `{:?}`",
                cam.eye, cam.target
            );
        }
        let motion = step.motion.unwrap_or(false);
        let _ = writeln!(md, "- Motion: `{motion}`");
        let frame_rel = step_frame_path(steps, idx);
        let _ = write!(md, "- Keyframe: [{frame_rel}]({frame_rel})\n\n");
    }

    md
}

fn render_markdown_guide(trajectory: &Trajectory, steps: &[StepReport]) -> String {
    let mut md = String::new();
    md.push_str(&format!(
        "# {}\n\n{}\n\n",
        trajectory.title, trajectory.description
    ));
    let mut current_chapter: Option<&str> = None;
    for (idx, step) in trajectory.steps.iter().enumerate() {
        if current_chapter != Some(step.chapter.as_str()) {
            current_chapter = Some(step.chapter.as_str());
            md.push_str(&format!("## {}\n\n", step.chapter));
        }
        let frame_rel = step_frame_path(steps, idx);
        md.push_str(&format!(
            "### Step {}: {}\n\n{}\n\n![{}]({frame_rel})\n\n",
            idx + 1,
            step.title,
            step.narration,
            step.title
        ));
    }
    md
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::OnboardingTutorial;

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

        let srt = render_captions_srt(&traj, &build_step_schedules(&traj));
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

        let schedules = build_step_schedules(&traj);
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
            let chapters = build_video_chapters(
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
            Some("workspace.drawing")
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

        let schedules = build_step_schedules(&traj);
        for (step, sched) in traj.steps.iter().zip(schedules.iter()) {
            assert_eq!(
                sched.glide_ticks + sched.click_ticks + sched.camera_ticks + sched.hold_ticks,
                sched.total_ticks
            );
            assert!(sched.hold_ticks >= sched.frame_ticks.min(sched.total_ticks));
            let target_id = step.target_semantic_id.as_deref().ok_or_else(|| {
                format!("tutorial step `{}` missing target_semantic_id", step.title)
            })?;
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
            let (travel, settle) =
                split_glide_travel_and_settle_ticks(max_glide, sched.frame_ticks);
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

        let out_light =
            std::env::temp_dir().join(format!("calibr_theme_light_{}", std::process::id()));
        let out_dark =
            std::env::temp_dir().join(format!("calibr_theme_dark_{}", std::process::id()));
        let _ = fs::remove_dir_all(&out_light);
        let _ = fs::remove_dir_all(&out_dark);

        let light_report = compile_trajectory(
            &make_traj("light"),
            &CompileTrajectoryOptions {
                out_dir: out_light.clone(),
                video: TrajectoryVideoMode::None,
                reference_frames_dir: None,
            },
        )?;
        let dark_report = compile_trajectory(
            &make_traj("dark"),
            &CompileTrajectoryOptions {
                out_dir: out_dark.clone(),
                video: TrajectoryVideoMode::None,
                reference_frames_dir: None,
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
            project_sketch_uv_to_physical(
                &state,
                &compute_layout(&state, 1280, 720),
                2.0,
                [0.0, 0.0]
            )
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
    fn trajectory_choreographies_open_popovers_show_datum_triad_and_pick_3d_faces()
    -> Result<(), String> {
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

        // 2. WorkspaceSet dropdown choreography opens topbar.workspace-switcher and locates workspace.sim.
        let mut saw_ws_popover = false;
        let ws_out = run_dropdown_select_choreography(
            &mut sim_renderer,
            &mut sim_state,
            1280,
            720,
            1.0,
            sched,
            "topbar.workspace-switcher",
            "workspace.sim",
            None,
            |_rgba, _fticks, st, _ptr| {
                if st.open_popover_id.as_deref() == Some("topbar.workspace-switcher") {
                    saw_ws_popover = true;
                }
                Ok(())
            },
        )?;
        assert!(ws_out.spent_ticks > 0);
        assert!(
            saw_ws_popover,
            "expected topbar.workspace-switcher open popover"
        );
        assert!(sim_state.open_popover_id.is_none());

        sim_state
            .dispatch_action(&StudioAction::WorkspaceSet {
                workspace: "simulation".to_owned(),
            })
            .map_err(|e| format!("WorkspaceSet failed: {e}"))?;
        sim_state
            .dispatch_action(&StudioAction::SimOpenSetup)
            .map_err(|e| format!("SimOpenSetup failed: {e}"))?;

        // 3. SimApplyMaterial choreography opens material_library_modal, filters Metals, selects sim.mat.al_6061_t6, and clicks Apply.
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

        // 4. SimSetFixedSupport face-pick choreography activates collector and projects X-min face centroid.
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
            None,
            |_rgba, _fticks, st, _ptr| {
                if st.active_sim_collector == Some(SimCollectorTarget::Fixed) {
                    saw_collector_ring = true;
                }
                Ok(())
            },
        )?;
        assert!(face_out.spent_ticks > 0);
        assert!(saw_collector_ring, "expected active_sim_collector ring");
        assert!(sim_state.active_sim_collector.is_none());
        let (x_min_world, _) =
            face_anchor_and_normal(&sim_state.scene, "X-min").ok_or("missing X-min anchor")?;
        let sim_vp = compute_layout(&sim_state, 1280, 720);
        assert!(project_world_to_physical(&sim_state, &sim_vp, 1.0, x_min_world).is_some());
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
}
