use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::Cursor;
use std::path::Path;

use calibr_axp::{StepAssertion, Trajectory};

use super::compiler::StepReport;
use super::schedule::StepSchedule;

const SSIM_C1: f64 = 6.5025;
const SSIM_C2: f64 = 58.5225;
const SSIM_BLOCK_SIZE: usize = 8;

#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_step_assertion(
    assertion: &StepAssertion,
    step_idx: usize,
    body_count: usize,
    volume_mm3: f64,
    watertight: bool,
    workspace: &str,
    min_fos: Option<f64>,
    explode_factor: f64,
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
    if let Some(bound) = assertion.min_fos_lt {
        let ok = min_fos.is_some_and(|v| v.is_finite() && v < bound);
        checks.insert("min_fos_lt".to_owned(), ok);
        if !ok {
            failure_reasons.push(format!(
                "expected min_fos < {bound:.3}, got {}",
                min_fos.map_or_else(|| "None".to_owned(), |v| format!("{v:.3}"))
            ));
        }
    }
    if let Some(bound) = assertion.min_fos_ge {
        let ok = min_fos.is_some_and(|v| v.is_finite() && v >= bound);
        checks.insert("min_fos_ge".to_owned(), ok);
        if !ok {
            failure_reasons.push(format!(
                "expected min_fos >= {bound:.3}, got {}",
                min_fos.map_or_else(|| "None".to_owned(), |v| format!("{v:.3}"))
            ));
        }
    }
    if let Some(expected_factor) = assertion.explode_factor {
        let ok = (explode_factor - expected_factor).abs() <= 0.05;
        checks.insert("explode_factor".to_owned(), ok);
        if !ok {
            failure_reasons.push(format!(
                "expected explode_factor={expected_factor:.2} (±0.05), got {explode_factor:.3}"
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

pub(super) fn rgba_to_luma(rgba: &[u8]) -> Vec<f64> {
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

pub(super) fn format_srt_timestamp(total_ms: u64) -> String {
    format_hms_ms(total_ms, ',')
}

pub(super) fn format_script_timestamp(total_ms: u64) -> String {
    format_hms_ms(total_ms, '.')
}

pub(super) fn format_duration_mm_ss_ms(total_ms: u64) -> String {
    let ms = total_ms % 1_000;
    let total_secs = total_ms / 1_000;
    let secs = total_secs % 60;
    let mins = total_secs / 60;
    format!("{mins:02}:{secs:02}.{ms:03}")
}

pub(super) fn render_captions_srt(trajectory: &Trajectory, schedules: &[StepSchedule]) -> String {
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

pub(super) fn render_voiceover_script(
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

pub(super) fn render_markdown_guide(trajectory: &Trajectory, steps: &[StepReport]) -> String {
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
