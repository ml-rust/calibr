//! Event-driven variable-frame-rate (VFR) Studio session video recorder on `vidr` + `rav1r`.

use std::io::{Read, Seek, SeekFrom, Write};

use numr::runtime::cpu::CpuRuntime;
use vidr::color::color_plan;
use vidr::decode::{ChromaLocation, ColorFacts, MATRIX_BT709};
use vidr::encode::rav1r::Rav1rEncoder;
use vidr::encode::{
    EncodeCodec, EncodeConfig, EncodedPacket, Encoder as _, PixelFormat, Preset, Tuning,
};
use vidr::frame::{ColorMatrix, HostFrame, rgba8_to_nv12_into};
use vidr::media::{Chapter, MetadataItem, OutputKind, OutputMux, VideoOutput};
use vidr::time::Rational;

use crate::state::StudioState;
use crate::studio_renderer::{PersistentStudioRenderer, SyntheticPointer};

/// Numerator of the fixed `1/60_000` second session recording timebase.
pub const SESSION_TIMEBASE_NUM: u32 = 1;
/// Denominator of the fixed `1/60_000` second session recording timebase (`60` ticks per ms).
pub const SESSION_TIMEBASE_DEN: u32 = 60_000;
/// Number of session timebase ticks per millisecond.
pub const TICKS_PER_MS: i64 = 60;

/// Configuration for [`SessionRecorder`].
#[derive(Debug, Clone)]
pub struct SessionRecorderConfig {
    /// Video frame width in pixels (must be even and `>= 16`).
    pub width: u32,
    /// Video frame height in pixels (must be even and `>= 16`).
    pub height: u32,
    /// Output container format (`OutputKind::Mp4` or `OutputKind::Mkv`).
    pub container: OutputKind,
    /// Minimum elapsed milliseconds between automatic keyframes.
    pub keyframe_interval_ms: u64,
    /// Nominal motion frame rate hint for encoder rate control.
    pub motion_fps: u32,
    /// Ordered chapter markers with strictly increasing start timestamps.
    pub chapters: Vec<Chapter>,
    /// Container metadata entries written to the output header.
    pub metadata: Vec<MetadataItem>,
}

impl SessionRecorderConfig {
    /// Creates a [`SessionRecorderConfig`] with 2 s keyframes and 30 fps motion hint.
    #[must_use]
    pub const fn new(width: u32, height: u32, container: OutputKind) -> Self {
        Self {
            width,
            height,
            container,
            keyframe_interval_ms: 2_000,
            motion_fps: 30,
            chapters: Vec::new(),
            metadata: Vec::new(),
        }
    }
}

/// Summary statistics returned by [`SessionRecorder::finish`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionRecordStats {
    /// Total encoded frames written to the stream.
    pub frame_count: u64,
    /// Summed variable frame duration in milliseconds.
    pub total_duration_ms: u64,
    /// Total serialized container size in bytes.
    pub bytes_written: u64,
}

/// Event-driven VFR video recorder encoding RGBA8 frames via 1 reusable [`HostFrame`] and `Rav1rEncoder`.
pub struct SessionRecorder<W: Read + Write + Seek> {
    config: SessionRecorderConfig,
    encoder: Rav1rEncoder<CpuRuntime>,
    host_frame: HostFrame,
    color_tags: ColorFacts,
    time_base: Rational,
    writer: Option<W>,
    mux: Option<OutputMux<W>>,
    frame_count: u64,
    total_ticks: u64,
    ticks_since_keyframe: u64,
}

impl<W: Read + Write + Seek> std::fmt::Debug for SessionRecorder<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionRecorder")
            .field("width", &self.config.width)
            .field("height", &self.config.height)
            .field("container", &self.config.container)
            .field("frame_count", &self.frame_count)
            .field("total_ticks", &self.total_ticks)
            .field(
                "total_duration_ms",
                &(self.total_ticks / (TICKS_PER_MS as u64)),
            )
            .finish_non_exhaustive()
    }
}

impl<W: Read + Write + Seek> SessionRecorder<W> {
    /// Opens a VFR session recorder writing `config.container` into `writer`.
    ///
    /// # Errors
    ///
    /// Returns an error string if dimensions are zero/odd, `motion_fps == 0`,
    /// `keyframe_interval_ms == 0`, chapters are not strictly increasing, or AV1 init fails.
    pub fn new(writer: W, config: SessionRecorderConfig) -> Result<Self, String> {
        if config.width == 0
            || config.height == 0
            || !config.width.is_multiple_of(2)
            || !config.height.is_multiple_of(2)
        {
            return Err(format!(
                "session recorder dimensions must be positive and even, got {}x{}",
                config.width, config.height
            ));
        }
        if config.motion_fps == 0 {
            return Err("session recorder motion_fps must be > 0".to_string());
        }
        if config.keyframe_interval_ms == 0 {
            return Err("session recorder keyframe_interval_ms must be > 0".to_string());
        }
        check_chapter_timestamps(&config.chapters)?;

        let time_base = Rational::new(
            i64::from(SESSION_TIMEBASE_NUM),
            u64::from(SESSION_TIMEBASE_DEN),
        )
        .map_err(|err| format!("invalid session time base: {err}"))?;
        let frame_rate = Rational::new(i64::from(config.motion_fps), 1)
            .map_err(|err| format!("invalid motion frame rate {}: {err}", config.motion_fps))?;

        let color_facts = ColorFacts {
            matrix_coefficients: MATRIX_BT709,
            transfer_characteristics: 13,
            colour_primaries: 1,
            full_range: false,
            chroma_location: Some(ChromaLocation::Left),
        };
        let plan =
            color_plan(&color_facts).map_err(|err| format!("video color plan failed: {err}"))?;

        let mut encode_cfg = EncodeConfig::new(
            EncodeCodec::Av1,
            config.width,
            config.height,
            PixelFormat::Nv12,
            frame_rate,
            time_base,
        );
        encode_cfg.preset = Preset::P1;
        encode_cfg.tuning = Tuning::LowLatency;
        encode_cfg.b_frames = 0;
        encode_cfg.color = plan.tags;

        let encoder = Rav1rEncoder::<CpuRuntime>::new(encode_cfg)
            .map_err(|err| format!("AV1 encoder init failed: {err}"))?;

        let mut host_frame = HostFrame::new();
        host_frame
            .prepare_nv12(config.width as usize, config.height as usize)
            .map_err(|err| format!("NV12 host frame init failed: {err}"))?;

        Ok(Self {
            config,
            encoder,
            host_frame,
            color_tags: plan.tags,
            time_base,
            writer: Some(writer),
            mux: None,
            frame_count: 0,
            total_ticks: 0,
            ticks_since_keyframe: 0,
        })
    }

    /// Encodes one straight-alpha RGBA8 frame with explicit `duration_ticks` in `1/60_000` second units.
    ///
    /// # Errors
    ///
    /// Returns an error string if `duration_ticks <= 0`, `OutputKind::Mkv` receives `< 60` ticks,
    /// the RGBA buffer length mismatches, or encoding/muxing fails.
    pub fn write_rgba_frame_ticks(
        &mut self,
        rgba: &[u8],
        duration_ticks: i64,
        force_keyframe: bool,
    ) -> Result<(), String> {
        if duration_ticks <= 0 {
            return Err(format!(
                "frame duration_ticks must be positive, got {duration_ticks}"
            ));
        }
        if self.config.container == OutputKind::Mkv && duration_ticks < TICKS_PER_MS {
            return Err(format!(
                "MKV container requires duration_ticks >= {TICKS_PER_MS} (1 ms), got {duration_ticks}"
            ));
        }

        let width_usize = self.config.width as usize;
        let height_usize = self.config.height as usize;
        let expected_bytes = width_usize
            .checked_mul(height_usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "session recorder frame byte size overflow".to_string())?;
        if rgba.len() != expected_bytes {
            return Err(format!(
                "RGBA frame buffer length {} does not match {}x{} ({expected_bytes} bytes)",
                rgba.len(),
                self.config.width,
                self.config.height
            ));
        }

        let pts = i64::try_from(self.total_ticks).map_err(|_| {
            format!(
                "session duration {} ticks overflows i64 pts",
                self.total_ticks
            )
        })?;
        let dur_u64 = u64::try_from(duration_ticks)
            .map_err(|_| format!("frame duration {duration_ticks} ticks overflows u64"))?;
        let keyframe_interval_ticks = self
            .config
            .keyframe_interval_ms
            .saturating_mul(TICKS_PER_MS as u64);

        let emit_key = force_keyframe
            || self.frame_count == 0
            || self.ticks_since_keyframe >= keyframe_interval_ticks;

        rgba8_to_nv12_into(
            rgba,
            width_usize,
            height_usize,
            ColorMatrix::Bt709,
            &mut self.host_frame,
        )
        .map_err(|err| format!("RGBA to NV12 conversion failed: {err}"))?;

        let packets = self
            .encoder
            .send_host(&self.host_frame, pts, duration_ticks, emit_key)
            .map_err(|err| format!("AV1 encode failed: {err}"))?;
        self.write_packets(&packets)?;

        self.frame_count = self.frame_count.saturating_add(1);
        self.total_ticks = self.total_ticks.saturating_add(dur_u64);
        self.ticks_since_keyframe = if emit_key {
            dur_u64
        } else {
            self.ticks_since_keyframe.saturating_add(dur_u64)
        };
        Ok(())
    }

    /// Encodes one straight-alpha RGBA8 frame with explicit millisecond `duration_ms`.
    ///
    /// # Errors
    ///
    /// Returns an error string on RGBA buffer length mismatch, timestamp overflow, conversion
    /// error, encoding error, or muxer I/O failure.
    pub fn write_rgba_frame(
        &mut self,
        rgba: &[u8],
        duration_ms: u64,
        force_keyframe: bool,
    ) -> Result<(), String> {
        let dur_ms = duration_ms.max(1);
        let duration_ticks = i64::try_from(dur_ms)
            .ok()
            .and_then(|ms| ms.checked_mul(TICKS_PER_MS))
            .ok_or_else(|| format!("frame duration {dur_ms} ms overflows i64 ticks"))?;
        self.write_rgba_frame_ticks(rgba, duration_ticks, force_keyframe)
    }

    /// Renders `state` via `renderer` and writes the resulting frame with `duration_ms`.
    ///
    /// # Errors
    ///
    /// Returns an error string if renderer dimensions differ from config, Studio rendering fails,
    /// or frame encoding/muxing fails.
    pub fn record_step(
        &mut self,
        renderer: &mut PersistentStudioRenderer,
        state: &StudioState,
        duration_ms: u64,
        motion: bool,
        pointer: Option<SyntheticPointer>,
    ) -> Result<(), String> {
        let (rw, rh) = renderer.physical_dimensions();
        if rw != self.config.width || rh != self.config.height {
            return Err(format!(
                "renderer physical size {rw}x{rh} does not match recorder size {}x{}",
                self.config.width, self.config.height
            ));
        }
        let rgba = renderer.render_frame(state, motion, pointer)?;
        self.write_rgba_frame(rgba, duration_ms, false)
    }

    /// Flushes remaining encoder frames, finalizes the container, and returns [`SessionRecordStats`].
    ///
    /// # Errors
    ///
    /// Returns an error string if no frames were recorded, flush fails, or finalization fails.
    pub fn finish(mut self) -> Result<SessionRecordStats, String> {
        if self.frame_count == 0 {
            return Err("cannot finish session recording with zero frames".to_string());
        }
        let tail = self
            .encoder
            .flush_packets()
            .map_err(|err| format!("AV1 encoder flush failed: {err}"))?;
        self.write_packets(&tail)?;

        let finished_mux = self
            .mux
            .take()
            .ok_or_else(|| "AV1 encoder produced no packets for session recording".to_string())?;
        let kind = self.config.container;
        let mut writer = finished_mux
            .finish()
            .map_err(|err| format!("failed to finalize {kind} output: {err}"))?;
        let bytes_written = writer
            .seek(SeekFrom::End(0))
            .map_err(|err| format!("failed to determine {kind} output size: {err}"))?;

        Ok(SessionRecordStats {
            frame_count: self.frame_count,
            total_duration_ms: self.total_ticks / (TICKS_PER_MS as u64),
            bytes_written,
        })
    }

    fn write_packets(&mut self, packets: &[EncodedPacket]) -> Result<(), String> {
        for packet in packets {
            if self.mux.is_none() {
                let record = self
                    .encoder
                    .config_record()
                    .ok_or_else(|| "AV1 encoder produced no config record".to_string())?;
                let mut video_out = VideoOutput::new(
                    EncodeCodec::Av1,
                    record.to_vec(),
                    self.config.width,
                    self.config.height,
                    self.time_base,
                );
                video_out.colour = self.color_tags;
                let writer = self
                    .writer
                    .take()
                    .ok_or_else(|| "session recorder writer already consumed".to_string())?;
                let started = OutputMux::start_video_with_facts(
                    writer,
                    self.config.container,
                    video_out,
                    self.config.metadata.clone(),
                    self.config.chapters.clone(),
                )
                .map_err(|err| format!("failed to start {} muxer: {err}", self.config.container))?;
                self.mux = Some(started);
            }
            if let Some(mux) = self.mux.as_mut() {
                mux.write_video(packet).map_err(|err| {
                    format!("failed to write {} packet: {err}", self.config.container)
                })?;
            }
        }
        Ok(())
    }
}

fn check_chapter_timestamps(chapters: &[Chapter]) -> Result<(), String> {
    let mut prev_ns: Option<u128> = None;
    for chapter in chapters {
        if chapter.timescale == 0 {
            return Err(format!("chapter {:?} has zero timescale", chapter.title));
        }
        let start_ns =
            (u128::from(chapter.start) * 1_000_000_000_u128) / u128::from(chapter.timescale);
        if let Some(prev) = prev_ns
            && start_ns <= prev
        {
            return Err(format!(
                "chapter timestamps must be strictly increasing, {:?} starts at {start_ns} ns after {prev} ns",
                chapter.title
            ));
        }
        prev_ns = Some(start_ns);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs::OpenOptions;
    use std::path::PathBuf;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    use calibr::view::ThemeMode;
    use vidr::media::{ChapterSource, Input};

    use super::*;

    fn scratch_video_path(name: &str, ext: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        std::env::temp_dir().join(format!("calibr_{name}_{nanos}.{ext}"))
    }

    fn test_chapters() -> Vec<Chapter> {
        vec![
            Chapter {
                start: 0,
                duration: Some(2_000),
                timescale: 1_000,
                title: "01 Initial State".to_string(),
                source: ChapterSource::Chpl,
            },
            Chapter {
                start: 2_000,
                duration: Some(1_500),
                timescale: 1_000,
                title: "02 Pointer Hover".to_string(),
                source: ChapterSource::Chpl,
            },
            Chapter {
                start: 3_500,
                duration: Some(3_000),
                timescale: 1_000,
                title: "03 Theme Toggle".to_string(),
                source: ChapterSource::Chpl,
            },
        ]
    }

    fn assert_chapters_match(
        input: &Input,
        kind: OutputKind,
        expected_titles: &[&str],
    ) -> Result<(), String> {
        let read_chapters = match input {
            Input::Mp4 { demuxer, .. } => demuxer.chapters(),
            Input::Mkv { demuxer, .. } => demuxer.chapters(),
            _ => &[],
        };
        match kind {
            OutputKind::Mp4 => {
                let chpl: Vec<&str> = read_chapters
                    .iter()
                    .filter(|c| matches!(c.source, ChapterSource::Chpl))
                    .map(|c| c.title.as_str())
                    .collect();
                assert_eq!(chpl, expected_titles, "MP4 chpl chapters");
                Ok(())
            }
            OutputKind::Mkv => {
                let titles: Vec<&str> = read_chapters.iter().map(|c| c.title.as_str()).collect();
                assert_eq!(titles, expected_titles, "MKV chapters");
                Ok(())
            }
        }
    }

    #[test]
    fn vfr_session_recorder_round_trips_chaptered_mp4_and_mkv() -> Result<(), String> {
        let mut state = StudioState::blank();
        state.doc_title = "vfr_session.calibr".to_string();
        let mut renderer = PersistentStudioRenderer::new(&state, 160, 120, 1.0)?;
        let chapters = test_chapters();

        for kind in [OutputKind::Mp4, OutputKind::Mkv] {
            let path = scratch_video_path("session_vfr", kind.extension());
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&path)
                .map_err(|err| format!("create {}: {err}", path.display()))?;

            let mut cfg = SessionRecorderConfig::new(160, 120, kind);
            cfg.chapters = chapters.clone();
            let mut rec = SessionRecorder::new(file, cfg)?;

            rec.record_step(&mut renderer, &state, 2_000, false, None)?;
            rec.record_step(
                &mut renderer,
                &state,
                1_500,
                false,
                Some(SyntheticPointer {
                    x: 80.0,
                    y: 60.0,
                    click_progress: Some(0.3),
                }),
            )?;
            let mut light_state = state.clone();
            light_state.theme = ThemeMode::Light;
            light_state.scene_revision = light_state.scene_revision.saturating_add(1);
            rec.record_step(&mut renderer, &light_state, 3_000, false, None)?;

            let stats = rec.finish()?;
            assert_eq!(stats.frame_count, 3);
            assert_eq!(stats.total_duration_ms, 6_500);
            assert!(stats.bytes_written > 0);

            let input = Input::open(&path)
                .map_err(|err| format!("open {} failed: {err}", path.display()))?;
            assert_chapters_match(
                &input,
                kind,
                &["01 Initial State", "02 Pointer Hover", "03 Theme Toggle"],
            )?;
            let _ = std::fs::remove_file(&path);
        }
        Ok(())
    }

    #[test]
    fn vfr_session_recorder_1080p_two_minute_completes_under_budget() -> Result<(), String> {
        let mut state = StudioState::blank();
        state.doc_title = "perf_1080p.calibr".to_string();
        let mut renderer = PersistentStudioRenderer::new(&state, 1920, 1080, 1.0)?;

        let chapters = vec![
            Chapter {
                start: 0,
                duration: Some(40_000),
                timescale: 1_000,
                title: "01 Overview".to_string(),
                source: ChapterSource::Chpl,
            },
            Chapter {
                start: 40_000,
                duration: Some(40_000),
                timescale: 1_000,
                title: "02 Camera Orbit".to_string(),
                source: ChapterSource::Chpl,
            },
            Chapter {
                start: 80_000,
                duration: Some(40_000),
                timescale: 1_000,
                title: "03 Final Inspection".to_string(),
                source: ChapterSource::Chpl,
            },
        ];

        let path = scratch_video_path("session_1080p_2min", "mp4");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .map_err(|err| format!("create {}: {err}", path.display()))?;

        let mut cfg = SessionRecorderConfig::new(1920, 1080, OutputKind::Mp4);
        cfg.keyframe_interval_ms = 5_000;
        cfg.chapters = chapters;
        let mut rec = SessionRecorder::new(file, cfg)?;

        let t0 = Instant::now();
        // 8 held static frames totaling 40,000 ms (reusing cached base frame + pointer glides).
        for step in 0..8u32 {
            let ptr = Some(SyntheticPointer {
                x: 240.0 + (step as f32) * 45.0,
                y: 180.0 + (step as f32) * 20.0,
                click_progress: (step % 2 == 1).then_some(0.5),
            });
            rec.record_step(&mut renderer, &state, 5_000, false, ptr)?;
        }

        // Motion burst (8 frames totaling 4,000 ms at motion supersample=1).
        for _ in 0..8u32 {
            state.scene.camera.eye[0] += 8.0;
            state.scene_revision = state.scene_revision.saturating_add(1);
            rec.record_step(&mut renderer, &state, 500, true, None)?;
        }

        // Remaining 8 held stills totaling 76,000 ms -> exact 120,000 ms (2 minutes) total.
        for _ in 0..7u32 {
            rec.record_step(&mut renderer, &state, 10_000, false, None)?;
        }
        rec.record_step(&mut renderer, &state, 6_000, false, None)?;

        let stats = rec.finish()?;
        let elapsed_secs = t0.elapsed().as_secs_f64();

        assert_eq!(stats.frame_count, 24);
        assert_eq!(stats.total_duration_ms, 120_000);
        assert!(stats.bytes_written > 0);
        assert!(
            elapsed_secs < 20.0,
            "1080p 2-min VFR recording took {elapsed_secs:.2}s (>= 20s budget)"
        );

        let input =
            Input::open(&path).map_err(|err| format!("open {} failed: {err}", path.display()))?;
        assert_chapters_match(
            &input,
            OutputKind::Mp4,
            &["01 Overview", "02 Camera Orbit", "03 Final Inspection"],
        )?;
        let _ = std::fs::remove_file(&path);
        Ok(())
    }

    #[test]
    fn session_recorder_1_60000_mp4_mixed_motion_and_held_frames_and_mkv_tick_guard()
    -> Result<(), String> {
        let mut state = StudioState::blank();
        state.doc_title = "tick_timebase.calibr".to_string();
        let mut renderer = PersistentStudioRenderer::new(&state, 160, 120, 1.0)?;
        let rgba = renderer.render_frame(&state, true, None)?.to_vec();

        // 1. MP4 round-trip with mixed 1000-tick (60 fps) motion frames and 180_000-tick (3 s) held frame.
        let mp4_path = scratch_video_path("session_60k_mp4", "mp4");
        let mp4_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&mp4_path)
            .map_err(|err| format!("create {}: {err}", mp4_path.display()))?;
        let mut mp4_cfg = SessionRecorderConfig::new(160, 120, OutputKind::Mp4);
        mp4_cfg.motion_fps = 60;
        let mut mp4_rec = SessionRecorder::new(mp4_file, mp4_cfg)?;

        for _ in 0..12u32 {
            mp4_rec.write_rgba_frame_ticks(&rgba, 1_000, false)?;
        }
        mp4_rec.write_rgba_frame_ticks(&rgba, 180_000, false)?;

        let mp4_stats = mp4_rec.finish()?;
        assert_eq!(mp4_stats.frame_count, 13);
        assert_eq!(mp4_stats.total_duration_ms, 3_200);
        assert!(mp4_stats.bytes_written > 0);

        let input = Input::open(&mp4_path)
            .map_err(|err| format!("open {} failed: {err}", mp4_path.display()))?;
        let track = input
            .video_track()
            .map_err(|err| format!("missing video track in {}: {err}", mp4_path.display()))?;
        assert_eq!(track.timebase.num, 1);
        assert_eq!(track.timebase.den, 60_000);
        let _ = std::fs::remove_file(&mp4_path);

        // 2. MKV enforces >= 60 ticks (1 ms) while accepting >= 60 ticks.
        let mkv_path = scratch_video_path("session_60k_mkv", "mkv");
        let mkv_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&mkv_path)
            .map_err(|err| format!("create {}: {err}", mkv_path.display()))?;
        let mut mkv_rec = SessionRecorder::new(
            mkv_file,
            SessionRecorderConfig::new(160, 120, OutputKind::Mkv),
        )?;
        assert!(mkv_rec.write_rgba_frame_ticks(&rgba, 0, false).is_err());
        assert!(mkv_rec.write_rgba_frame_ticks(&rgba, 59, false).is_err());
        mkv_rec.write_rgba_frame_ticks(&rgba, 60, false)?;
        let mkv_stats = mkv_rec.finish()?;
        assert_eq!(mkv_stats.frame_count, 1);
        assert_eq!(mkv_stats.total_duration_ms, 1);
        let _ = std::fs::remove_file(&mkv_path);
        Ok(())
    }
}
