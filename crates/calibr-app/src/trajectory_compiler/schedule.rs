use calibr_axp::Trajectory;

pub(super) const DEFAULT_WIDTH: u32 = 1280;
pub(super) const DEFAULT_HEIGHT: u32 = 720;
pub(super) const DEFAULT_UI_SCALE: f32 = 1.0;
pub(super) const DEFAULT_MOTION_FPS: u32 = 60;
pub(super) const MIN_TICK_UNIT: u64 = 60;
#[cfg(any(test, feature = "video-export"))]
pub(super) const GLIDE_HOVER_SETTLE_MS: u64 = 220;
#[cfg(test)]
pub(super) const GLIDE_HOVER_SETTLE_TICKS: u64 = GLIDE_HOVER_SETTLE_MS * MIN_TICK_UNIT;
const PACE_SETTLE_PADDING_MS: u64 = 800;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct StepSchedule {
    pub(super) start_ticks: u64,
    pub(super) total_ticks: u64,
    #[cfg_attr(not(any(test, feature = "video-export")), allow(dead_code))]
    pub(super) frame_ticks: u64,
    #[cfg_attr(not(any(test, feature = "video-export")), allow(dead_code))]
    pub(super) glide_ticks: u64,
    #[cfg_attr(not(any(test, feature = "video-export")), allow(dead_code))]
    pub(super) click_ticks: u64,
    #[cfg_attr(not(any(test, feature = "video-export")), allow(dead_code))]
    pub(super) camera_ticks: u64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) hold_ticks: u64,
    #[cfg_attr(not(any(test, feature = "video-export")), allow(dead_code))]
    pub(super) tempo: f64,
}

impl StepSchedule {
    pub(super) const fn start_ms(self) -> u64 {
        self.start_ticks / MIN_TICK_UNIT
    }

    pub(super) const fn end_ticks(self) -> u64 {
        self.start_ticks.saturating_add(self.total_ticks)
    }

    pub(super) const fn end_ms(self) -> u64 {
        self.end_ticks() / MIN_TICK_UNIT
    }

    pub(super) const fn duration_ms(self) -> u64 {
        self.total_ticks / MIN_TICK_UNIT
    }

    #[cfg_attr(not(any(test, feature = "video-export")), allow(dead_code))]
    pub(super) const fn is_instant_tempo(self) -> bool {
        !self.tempo.is_finite() || self.tempo <= 0.0
    }

    #[cfg_attr(not(any(test, feature = "video-export")), allow(dead_code))]
    pub(super) fn scale_ms(self, ms: u64) -> u64 {
        scale_ms_by_tempo(ms, self.tempo)
    }

    #[cfg_attr(not(any(test, feature = "video-export")), allow(dead_code))]
    pub(super) fn scale_ticks(self, ms: u64) -> u64 {
        self.scale_ms(ms).saturating_mul(MIN_TICK_UNIT)
    }
}

/// Scales a nominal duration in milliseconds by `tempo`.
///
/// `tempo == 0.0` (or non-positive / non-finite) returns `0` for instant audit mode,
/// `1.0` returns `ms`, `< 1.0` stretches durations, and `> 1.0` compresses durations.
pub(super) fn scale_ms_by_tempo(ms: u64, tempo: f64) -> u64 {
    if ms == 0 || !tempo.is_finite() || tempo <= 0.0 {
        return 0;
    }
    if (tempo - 1.0).abs() <= 1e-12 {
        return ms;
    }
    ((ms as f64) / tempo).round().max(1.0) as u64
}

pub(super) fn pace_wpm_ms(narration: &str, pace_wpm: Option<u32>) -> u64 {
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

pub(super) fn build_step_schedules(trajectory: &Trajectory, tempo: f64) -> Vec<StepSchedule> {
    let motion_fps = trajectory
        .motion_fps
        .unwrap_or(DEFAULT_MOTION_FPS)
        .clamp(1, 120);
    let frame_ticks = (60_000 / u64::from(motion_fps)).max(MIN_TICK_UNIT);
    let effective_tempo = if tempo.is_finite() && tempo > 0.0 {
        tempo
    } else {
        0.0
    };
    let mut out = Vec::with_capacity(trajectory.steps.len());
    let mut cursor_ticks = 0u64;

    for step in &trajectory.steps {
        if effective_tempo == 0.0 {
            out.push(StepSchedule {
                start_ticks: cursor_ticks,
                total_ticks: frame_ticks,
                frame_ticks,
                glide_ticks: 0,
                click_ticks: 0,
                camera_ticks: 0,
                hold_ticks: frame_ticks,
                tempo: 0.0,
            });
            cursor_ticks = cursor_ticks.saturating_add(frame_ticks);
            continue;
        }

        let nominal_ms = step
            .duration_ms
            .max(pace_wpm_ms(&step.narration, trajectory.pace_wpm));
        let effective_ms = scale_ms_by_tempo(nominal_ms, effective_tempo);
        let total_ticks = effective_ms.saturating_mul(MIN_TICK_UNIT);
        let min_hold_ticks = frame_ticks.min(total_ticks);
        let max_motion_ticks = total_ticks.saturating_sub(min_hold_ticks);

        let (raw_glide, raw_click, raw_camera) = match step.transition {
            Some(tr) => (
                scale_ms_by_tempo(tr.glide_ms, effective_tempo).saturating_mul(MIN_TICK_UNIT),
                scale_ms_by_tempo(tr.click_ms, effective_tempo).saturating_mul(MIN_TICK_UNIT),
                scale_ms_by_tempo(tr.camera_ms, effective_tempo).saturating_mul(MIN_TICK_UNIT),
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
            tempo: effective_tempo,
        });
        cursor_ticks = cursor_ticks.saturating_add(total_ticks);
    }
    out
}

#[cfg(any(test, feature = "video-export"))]
pub(super) fn split_beat_frame_ticks(beat_ticks: u64, frame_ticks: u64) -> Vec<u64> {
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
