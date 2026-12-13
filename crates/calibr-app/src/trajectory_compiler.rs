//! Zero-LLM deterministic trajectory replay compiler emitting CI reports,
//! chaptered VFR video, Markdown guides with PNG keyframes, and `tutorial.json`.

use std::collections::BTreeMap;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use calibr::features::PartEvaluation;
use calibr_axp::{StepAssertion, StudioAction, Trajectory, TrajectoryCamera};
use serde::{Deserialize, Serialize};

use crate::automation::compute_ui_tree;
use crate::render_studio::encode_rgba8_to_png;
use crate::state::StudioState;
use crate::studio_renderer::{
    PersistentStudioRenderer, SyntheticPointer, resolve_pointer_from_ui_tree,
};

const DEFAULT_WIDTH: u32 = 1280;
const DEFAULT_HEIGHT: u32 = 720;
const SSIM_C1: f64 = 6.5025;
const SSIM_C2: f64 = 58.5225;
const SSIM_BLOCK_SIZE: usize = 8;

/// Target video container output mode for [`compile_trajectory`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrajectoryVideoMode {
    /// Encode chaptered AV1 MP4 (`walkthrough.mp4`).
    #[default]
    Mp4,
    /// Encode chaptered AV1 Matroska (`walkthrough.mkv`).
    Mkv,
    /// Skip video encoding while keeping PNG keyframes, `guide.md`, `tutorial.json`, and `report.json`.
    None,
}

/// Configuration options passed to [`compile_trajectory`] and [`compile_trajectory_file`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileTrajectoryOptions {
    /// Destination directory where `report.json`, `guide.md`, `tutorial.json`, `frames/`, and optional video are written.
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

/// Replays `trajectory` deterministically without any LLM calls and writes CI, video, doc, and tutorial outputs.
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

    let [width, height] = trajectory
        .resolution
        .unwrap_or([DEFAULT_WIDTH, DEFAULT_HEIGHT]);

    let mut state = StudioState::blank();
    if let Some(initial_cst) = &trajectory.initial_cst {
        state
            .dispatch_action(&StudioAction::DocApplyCst {
                cst_source: initial_cst.clone(),
            })
            .map_err(|err| format!("failed to apply trajectory initial_cst: {err}"))?;
    }

    let mut renderer = PersistentStudioRenderer::new(&state, width, height, 1.0)?;
    let (phys_w, phys_h) = renderer.physical_dimensions();

    #[cfg(feature = "video-export")]
    let mut video_state =
        create_video_recorder(trajectory, &opts.out_dir, opts.video, phys_w, phys_h)?;

    let mut step_reports = Vec::with_capacity(trajectory.steps.len());

    for (idx, step) in trajectory.steps.iter().enumerate() {
        let mut checks = BTreeMap::new();
        let mut failure_reasons = Vec::new();

        if let Some(cam) = &step.camera
            && let Err(err) = apply_trajectory_camera(&mut state, cam)
        {
            checks.insert("camera".to_owned(), false);
            failure_reasons.push(err);
        }

        if let Err(err) = state.dispatch_action(&step.action) {
            checks.insert("action".to_owned(), false);
            failure_reasons.push(format!(
                "action `{}` failed: {err}",
                step.action.action_name()
            ));
        } else {
            checks.insert("action".to_owned(), true);
        }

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

        let pointer =
            resolve_step_pointer(&state, width, height, step.target_semantic_id.as_deref());
        let motion = step.motion.unwrap_or(false);
        let rgba = renderer.render_frame(&state, motion, pointer)?.to_vec();

        let rel_frame = format!("frames/step-{:02}.png", idx + 1);
        let frame_abs = opts.out_dir.join(&rel_frame);
        let png_bytes = encode_rgba8_to_png(phys_w, phys_h, &rgba)?;
        fs::write(&frame_abs, &png_bytes)
            .map_err(|err| format!("failed to write frame `{}`: {err}", frame_abs.display()))?;

        #[cfg(feature = "video-export")]
        if let Some((ref mut recorder, _)) = video_state {
            recorder.write_rgba_frame(&rgba, step.duration_ms, false)?;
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
                &rgba,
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
            duration_ms: step.duration_ms,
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
    out_dir: &Path,
    mode: TrajectoryVideoMode,
    width: u32,
    height: u32,
) -> Result<Option<(crate::session_recorder::SessionRecorder<fs::File>, String)>, String> {
    use vidr::media::{Chapter, ChapterSource, OutputKind};

    use crate::session_recorder::{SessionRecorder, SessionRecorderConfig};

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

    let raw_chapters = trajectory.chapters();
    let total_ms: u64 = trajectory
        .steps
        .iter()
        .fold(0u64, |acc, s| acc.saturating_add(s.duration_ms));
    let mut chapters = Vec::with_capacity(raw_chapters.len());
    for (idx, (title, start_ms)) in raw_chapters.iter().enumerate() {
        let end_ms = raw_chapters
            .get(idx + 1)
            .map_or(total_ms, |(_, next_start)| *next_start);
        chapters.push(Chapter {
            start: *start_ms,
            duration: Some(end_ms.saturating_sub(*start_ms)),
            timescale: 1_000,
            title: title.clone(),
            source: ChapterSource::Chpl,
        });
    }

    let mut cfg = SessionRecorderConfig::new(width, height, container);
    cfg.chapters = chapters;
    let recorder = SessionRecorder::new(file, cfg)?;
    Ok(Some((recorder, rel_name)))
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

fn resolve_step_pointer(
    state: &StudioState,
    width: u32,
    height: u32,
    target_semantic_id: Option<&str>,
) -> Option<SyntheticPointer> {
    let semantic_id = target_semantic_id?;
    let tree = compute_ui_tree(state, (0, 0), (width.max(1), height.max(1)), 1.0);
    resolve_pointer_from_ui_tree(&tree, semantic_id, Some(0.4))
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
        let frame_rel = steps.get(idx).map_or_else(
            || format!("frames/step-{:02}.png", idx + 1),
            |r| r.frame_path.clone(),
        );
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
            assert!(out_dir.join(&report.guide_path).is_file());
            assert!(out_dir.join("report.json").is_file());

            let guide_text = fs::read_to_string(out_dir.join(&report.guide_path))?;
            assert!(guide_text.contains("## "));
            assert!(guide_text.contains("!["));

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
}
