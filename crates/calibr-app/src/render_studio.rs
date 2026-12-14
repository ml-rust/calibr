//! Render Studio state, `matlr` PBR appearance bridge, progressive BVH path-tracing runner,
//! PNG export, and turntable animation camera/frame generation.

use std::f64::consts::TAU;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use calibr::view::{
    CadScene, DisplayMaterial, OrbitCamera, PathTraceConfig, PathTraceEnv, ProgressivePathTracer,
    SceneBvh, ShadingMode, WgpuPathTracer,
};
use matlr::{MaterialRegistry, PbrAppearance};
use serde::{Deserialize, Serialize};

use crate::error::AppError;
use crate::state::{ComputeRevisionStamp, InspectorPanel, StudioState, WorkspaceMode};

/// Whether the opt-in `video-export` Cargo feature is enabled on this native target.
pub const VIDEO_EXPORT_ENABLED: bool =
    cfg!(all(feature = "video-export", not(target_arch = "wasm32")));

/// Converts a `matlr` [`PbrAppearance`] into a viewport/path-tracer [`DisplayMaterial`]
/// preserving all 8 optical parameters losslessly.
#[must_use]
pub const fn display_material_from_matlr(pbr: &PbrAppearance) -> DisplayMaterial {
    DisplayMaterial {
        base_rgb: pbr.base_color_rgb,
        metallic: pbr.metallic,
        roughness: pbr.roughness,
        opacity: 1.0,
        ior: pbr.ior,
        transmission: pbr.transmission,
        clearcoat: pbr.clearcoat,
        clearcoat_roughness: pbr.clearcoat_roughness,
        anisotropy: pbr.anisotropy,
    }
}

fn clamp_display_material_bsdf(mat: &mut DisplayMaterial) {
    for ch in &mut mat.base_rgb {
        *ch = if ch.is_finite() {
            ch.clamp(0.0, 1.0)
        } else {
            0.5
        };
    }
    mat.metallic = if mat.metallic.is_finite() {
        mat.metallic.clamp(0.0, 1.0)
    } else {
        0.0
    };
    mat.roughness = if mat.roughness.is_finite() {
        mat.roughness.clamp(0.04, 1.0)
    } else {
        0.5
    };
    mat.ior = if mat.ior.is_finite() {
        mat.ior.clamp(1.01, 3.0)
    } else {
        1.5
    };
    mat.transmission = if mat.transmission.is_finite() {
        mat.transmission.clamp(0.0, 1.0)
    } else {
        0.0
    };
    mat.clearcoat = if mat.clearcoat.is_finite() {
        mat.clearcoat.clamp(0.0, 1.0)
    } else {
        0.0
    };
    mat.clearcoat_roughness = if mat.clearcoat_roughness.is_finite() {
        mat.clearcoat_roughness.clamp(0.02, 1.0)
    } else {
        0.1
    };
    mat.anisotropy = if mat.anisotropy.is_finite() {
        mat.anisotropy.clamp(-0.95, 0.95)
    } else {
        0.0
    };
}

/// Returns the optical [`PbrAppearance`] for built-in Render Studio showcase presets
/// (`"clear-glass"`, `"car-paint-red"`) or `matlr` registry slugs.
#[must_use]
pub fn resolve_render_material_appearance(slug: &str) -> Option<(String, PbrAppearance)> {
    let trimmed = slug.trim();
    match trimmed {
        "clear-glass" | "clear_glass" => {
            return Some((
                "Clear Glass".to_string(),
                PbrAppearance {
                    base_color_rgb: [0.96, 0.99, 1.0],
                    metallic: 0.0,
                    roughness: 0.03,
                    ior: 1.52,
                    transmission: 0.95,
                    clearcoat: 0.25,
                    clearcoat_roughness: 0.02,
                    anisotropy: 0.0,
                },
            ));
        }
        "car-paint-red" | "car_paint_red" => {
            return Some((
                "Car Paint Red".to_string(),
                PbrAppearance {
                    base_color_rgb: [0.76, 0.06, 0.08],
                    metallic: 0.35,
                    roughness: 0.26,
                    ior: 1.5,
                    transmission: 0.0,
                    clearcoat: 1.0,
                    clearcoat_roughness: 0.04,
                    anisotropy: 0.0,
                },
            ));
        }
        _ => {}
    }

    let registry = MaterialRegistry::with_builtin_presets();
    if let Some(mat) = registry.solid_by_str(trimmed) {
        return Some((mat.name.clone(), mat.appearance));
    }
    if trimmed.contains('-') {
        let underscored = trimmed.replace('-', "_");
        return registry
            .solid_by_str(&underscored)
            .map(|mat| (mat.name.clone(), mat.appearance));
    }
    None
}

/// Resolution, sample count, and bounce depth presets for progressive path tracing.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum RenderQualityPreset {
    /// Fast interactive preview (`320x240`, 8 spp, 4 bounces).
    #[default]
    Draft,
    /// Balanced studio proof (`640x480`, 32 spp, 6 bounces).
    Studio,
    /// High-resolution production render (`1280x720`, 64 spp, 8 bounces).
    Production,
}

impl RenderQualityPreset {
    /// All quality presets in canonical selector order.
    pub const ALL: [Self; 3] = [Self::Draft, Self::Studio, Self::Production];

    /// Compact selector chip label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Draft => "Draft",
            Self::Studio => "Studio",
            Self::Production => "Production",
        }
    }

    /// Output pixel dimensions `(width, height)`.
    #[must_use]
    pub const fn dimensions(self) -> (u32, u32) {
        match self {
            Self::Draft => (320, 240),
            Self::Studio => (640, 480),
            Self::Production => (1280, 720),
        }
    }

    /// Target Monte Carlo samples per pixel.
    #[must_use]
    pub const fn target_samples(self) -> u32 {
        match self {
            Self::Draft => 8,
            Self::Studio => 32,
            Self::Production => 64,
        }
    }

    /// Maximum ray bounce depth.
    #[must_use]
    pub const fn max_bounces(self) -> u32 {
        match self {
            Self::Draft => 4,
            Self::Studio => 6,
            Self::Production => 8,
        }
    }
}

/// Interactive Render Studio state driving environment, lens, material, and path-tracing controls.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderStudioState {
    /// Active path-trace quality preset (`Draft`, `Studio`, `Production`).
    pub preset: RenderQualityPreset,
    /// Linear exposure multiplier applied before ACES filmic tone mapping (`0.2..=3.0`).
    pub exposure: f32,
    /// Procedural HDRI azimuthal rotation in degrees (`0.0..=360.0`).
    pub hdri_rotation_deg: f32,
    /// Enables the infinite matte studio ground plane at scene `min_z`.
    pub enable_ground_plane: bool,
    /// Currently selected `matlr` or Render Studio optical material preset slug.
    pub active_material_slug: String,
    /// Frame count for 360-degree turntable animation export.
    pub turntable_frames: u32,
    /// `true` while an asynchronous progressive path trace is currently running.
    #[serde(skip)]
    pub running: bool,
    /// Number of samples per pixel completed by the most recent or active render.
    #[serde(skip)]
    pub samples_completed: u32,
    /// Target samples per pixel for the active or configured render pass.
    pub target_samples: u32,
    /// Cooperative cancellation token for the active background path-trace job.
    #[serde(skip)]
    pub cancel_token: Option<Arc<AtomicBool>>,
    /// Runtime-only job identifier of the currently active background path-trace render.
    #[serde(skip)]
    pub active_job_id: u64,
    /// Filesystem path of the most recently exported PNG render, if any.
    pub last_output_path: Option<String>,
    /// Informational status readout displayed in the Render Studio panel.
    pub status: Option<String>,
    /// Diagnostic error string from the most recent failed or cancelled render.
    pub error: Option<String>,
    /// Most recently resolved preview frame `(width, height, rgba8_bytes)`.
    #[serde(skip)]
    pub last_frame_rgba: Option<(u32, u32, Vec<u8>)>,
}

impl PartialEq for RenderStudioState {
    fn eq(&self, other: &Self) -> bool {
        self.preset == other.preset
            && self.exposure == other.exposure
            && self.hdri_rotation_deg == other.hdri_rotation_deg
            && self.enable_ground_plane == other.enable_ground_plane
            && self.active_material_slug == other.active_material_slug
            && self.turntable_frames == other.turntable_frames
            && self.running == other.running
            && self.samples_completed == other.samples_completed
            && self.target_samples == other.target_samples
            && self.last_output_path == other.last_output_path
            && self.status == other.status
            && self.error == other.error
            && self.last_frame_rgba == other.last_frame_rgba
    }
}

impl Default for RenderStudioState {
    fn default() -> Self {
        let preset = RenderQualityPreset::Draft;
        Self {
            preset,
            exposure: 1.0,
            hdri_rotation_deg: 0.0,
            enable_ground_plane: true,
            active_material_slug: "al-6061-t6".to_string(),
            turntable_frames: 36,
            running: false,
            samples_completed: 0,
            target_samples: preset.target_samples(),
            cancel_token: None,
            active_job_id: 0,
            last_output_path: None,
            status: None,
            error: None,
            last_frame_rgba: None,
        }
    }
}

#[inline]
fn sanitize_exposure(exposure: f32) -> f32 {
    if exposure.is_finite() && exposure > 0.0 {
        exposure.clamp(0.1, 10.0)
    } else {
        1.0
    }
}

#[inline]
fn sanitize_hdri_rotation_rad(hdri_rotation_deg: f32) -> f32 {
    if hdri_rotation_deg.is_finite() {
        hdri_rotation_deg.to_radians()
    } else {
        0.0
    }
}

/// Self-contained configuration for Render Studio still frames and turntable video export.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderStudioSettings {
    /// Output frame width in pixels (clamped to even `>= 64` for video export).
    pub width: u32,
    /// Output frame height in pixels (clamped to even `>= 64` for video export).
    pub height: u32,
    /// Target Monte Carlo samples per pixel per frame (`>= 1`).
    pub target_samples: u32,
    /// Maximum ray bounce depth (`>= 1`).
    pub max_bounces: u32,
    /// Linear exposure multiplier applied before ACES filmic tone mapping (`> 0.0`).
    pub exposure: f32,
    /// Maximum per-channel sample radiance clamp (`<= 0.0` disables).
    pub clamp_radiance: f32,
    /// Enables the infinite matte studio ground plane at scene `min_z`.
    pub enable_ground_plane: bool,
    /// Procedural HDRI azimuthal rotation in degrees (`0.0..=360.0`).
    pub hdri_rotation_deg: f32,
    /// Environment lighting source (`SceneHdri` or `UniformWhite`).
    pub environment: PathTraceEnv,
}

impl Default for RenderStudioSettings {
    fn default() -> Self {
        let preset = RenderQualityPreset::Draft;
        let (width, height) = preset.dimensions();
        Self {
            width,
            height,
            target_samples: preset.target_samples(),
            max_bounces: preset.max_bounces(),
            exposure: 1.0,
            clamp_radiance: 10.0,
            enable_ground_plane: true,
            hdri_rotation_deg: 0.0,
            environment: PathTraceEnv::SceneHdri,
        }
    }
}

impl From<&RenderStudioState> for RenderStudioSettings {
    fn from(state: &RenderStudioState) -> Self {
        let (width, height) = state.preset.dimensions();
        Self {
            width,
            height,
            target_samples: state.target_samples.max(1),
            max_bounces: state.preset.max_bounces(),
            exposure: state.exposure,
            clamp_radiance: 10.0,
            enable_ground_plane: state.enable_ground_plane,
            hdri_rotation_deg: state.hdri_rotation_deg,
            environment: PathTraceEnv::SceneHdri,
        }
    }
}

impl RenderStudioSettings {
    /// Converts these settings into a [`PathTraceConfig`] with the given pixel dimensions.
    #[must_use]
    pub fn to_path_trace_config(&self, width: u32, height: u32) -> PathTraceConfig {
        PathTraceConfig {
            width,
            height,
            max_bounces: self.max_bounces.max(1),
            samples_per_pass: 1,
            exposure: sanitize_exposure(self.exposure),
            clamp_radiance: self.clamp_radiance,
            enable_ground_plane: self.enable_ground_plane,
            hdri_rotation_rad: sanitize_hdri_rotation_rad(self.hdri_rotation_deg),
            environment: self.environment,
        }
    }
}

/// Self-contained `Send + 'static` input snapshot for synchronous or background path tracing.
#[derive(Debug, Clone)]
pub struct RenderJobInput {
    /// Cloned 3D CAD scene graph, materials, HDRI environment, and thin-lens camera.
    pub scene: CadScene,
    /// Progressive path-tracer configuration (dimensions, bounces, exposure, ground plane, HDRI rotation).
    pub config: PathTraceConfig,
    /// Total number of Monte Carlo samples per pixel to accumulate.
    pub target_samples: u32,
    /// Optional PNG output path to write after resolving `RGBA8`.
    pub output_path: Option<String>,
    /// Optional cooperative cancellation flag polled between passes and scanlines.
    pub cancel: Option<Arc<AtomicBool>>,
}

/// Completed or cancelled output from [`execute_path_trace_render`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderJobOutput {
    /// Output image width in pixels.
    pub width: u32,
    /// Output image height in pixels.
    pub height: u32,
    /// Number of samples per pixel actually accumulated before completion or cancellation.
    pub samples_completed: u32,
    /// Tightly packed sRGB `RGBA8` image bytes (`width * height * 4`).
    pub rgba8: Vec<u8>,
    /// Output PNG path written to disk, if requested and not cancelled.
    pub output_path: Option<String>,
    /// `true` when execution stopped early due to cooperative cancellation.
    pub cancelled: bool,
}

/// Encodes an `RGBA8` pixel buffer into 8-bit PNG bytes.
///
/// # Errors
///
/// Returns an error string if dimensions are zero, buffer length mismatches, or PNG encoding fails.
pub fn encode_rgba8_to_png(width: u32, height: u32, rgba8: &[u8]) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err(format!("invalid PNG dimensions {width}x{height}"));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "PNG buffer size overflow".to_string())?;
    if rgba8.len() != expected {
        return Err(format!(
            "RGBA8 buffer length mismatch: expected {expected}, got {}",
            rgba8.len()
        ));
    }
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|err| format!("PNG header write failed: {err}"))?;
        writer
            .write_image_data(rgba8)
            .map_err(|err| format!("PNG image write failed: {err}"))?;
    }
    Ok(out)
}

#[cfg(not(target_arch = "wasm32"))]
fn write_png_file(
    path: &std::path::Path,
    width: u32,
    height: u32,
    rgba8: &[u8],
) -> Result<(), String> {
    let png_bytes = encode_rgba8_to_png(width, height, rgba8)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|err| {
            format!(
                "failed to create output directory {}: {err}",
                parent.display()
            )
        })?;
    }
    std::fs::write(path, png_bytes)
        .map_err(|err| format!("failed to write PNG {}: {err}", path.display()))
}

/// Executes a progressive Monte Carlo BVH path trace synchronously, invoking `on_pass`
/// after each completed sample pass when provided.
///
/// Uses GPU [`WgpuPathTracer`] via `dispatch_tile_pass` + `resolve_rgba8` when a `wgpu` device
/// with compute support is available, seamlessly falling back to CPU [`ProgressivePathTracer`].
///
/// # Errors
///
/// Returns an error string if the camera or viewport configuration is invalid, or if PNG export fails.
pub fn execute_path_trace_render_with_progress(
    input: RenderJobInput,
    mut on_pass: Option<&mut dyn FnMut(u32, Vec<u8>)>,
) -> Result<RenderJobOutput, String> {
    let width = input.config.width;
    let height = input.config.height;
    let mut pass_cfg = input.config;
    pass_cfg.samples_per_pass = 1;

    let mut cancelled = false;
    let target = input.target_samples;

    #[cfg(not(target_arch = "wasm32"))]
    let gpu_result = if let Some(handle) = crate::viewport_bridge::shared_render_gpu_device()
        && let Ok(Some(mut gpu_tracer)) = WgpuPathTracer::try_new(
            &handle.device,
            &handle.queue,
            &handle.device.limits(),
            &input.scene,
            width,
            height,
        ) {
        let mut last_frame: Option<Vec<u8>> = None;
        for _ in 0..target {
            if input
                .cancel
                .as_deref()
                .is_some_and(|c| c.load(Ordering::Relaxed))
            {
                cancelled = true;
                break;
            }
            let completed = gpu_tracer.dispatch_tile_pass(
                &handle.device,
                &handle.queue,
                &input.scene,
                &pass_cfg,
            )?;
            if let Some(cb) = on_pass.as_deref_mut() {
                let frame = gpu_tracer.resolve_rgba8(
                    &handle.device,
                    &handle.queue,
                    input.config.exposure,
                )?;
                cb(completed, frame.clone());
                last_frame = Some(frame);
            }
        }
        let rgba = match last_frame {
            Some(frame) => frame,
            None => {
                gpu_tracer.resolve_rgba8(&handle.device, &handle.queue, input.config.exposure)?
            }
        };
        Some((gpu_tracer.samples_accumulated(), rgba))
    } else {
        None
    };

    #[cfg(target_arch = "wasm32")]
    let gpu_result: Option<(u32, Vec<u8>)> = None;

    let (samples_completed, rgba8) = if let Some(res) = gpu_result {
        res
    } else {
        let bvh = SceneBvh::build(&input.scene);
        let mut tracer =
            ProgressivePathTracer::new(width, height).map_err(|err| err.to_string())?;
        let mut last_frame: Option<Vec<u8>> = None;
        for _ in 0..target {
            if input
                .cancel
                .as_deref()
                .is_some_and(|c| c.load(Ordering::Relaxed))
            {
                cancelled = true;
                break;
            }
            let completed = tracer
                .trace_pass(&input.scene, &bvh, &pass_cfg, input.cancel.as_deref())
                .map_err(|err| err.to_string())?;
            if !completed {
                cancelled = true;
                break;
            }
            if let Some(cb) = on_pass.as_deref_mut() {
                let pass_spp = tracer.samples_accumulated();
                let frame = tracer.resolve_rgba8(input.config.exposure);
                cb(pass_spp, frame.clone());
                last_frame = Some(frame);
            }
        }
        let rgba = match last_frame {
            Some(frame) => frame,
            None => tracer.resolve_rgba8(input.config.exposure),
        };
        (tracer.samples_accumulated(), rgba)
    };

    let written_path = if !cancelled {
        if let Some(path) = input.output_path {
            #[cfg(not(target_arch = "wasm32"))]
            {
                write_png_file(std::path::Path::new(&path), width, height, &rgba8)?;
                Some(path)
            }
            #[cfg(target_arch = "wasm32")]
            {
                let _ = path;
                return Err("PNG file export is unavailable on wasm32 targets".to_string());
            }
        } else {
            None
        }
    } else {
        None
    };

    Ok(RenderJobOutput {
        width,
        height,
        samples_completed,
        rgba8,
        output_path: written_path,
        cancelled,
    })
}

/// Executes a progressive Monte Carlo BVH path trace synchronously on the current thread.
///
/// Uses [`WgpuPathTracer`] when a `wgpu` compute device is available and falls back seamlessly
/// to CPU [`ProgressivePathTracer`], honoring `input.cancel`, resolving ACES-tonemapped `RGBA8`,
/// and optionally writing a PNG file.
///
/// # Errors
///
/// Returns an error string if the camera or viewport configuration is invalid, or if PNG export fails.
pub fn execute_path_trace_render(input: RenderJobInput) -> Result<RenderJobOutput, String> {
    execute_path_trace_render_with_progress(input, None)
}

/// Generates `frames` evenly spaced 360-degree yaw orbit cameras around `base.target`
/// at constant Euclidean radius from `base.target`.
#[must_use]
pub fn render_turntable_frame_cameras(base: &OrbitCamera, frames: u32) -> Vec<OrbitCamera> {
    if frames == 0 {
        return Vec::new();
    }
    let offset = [
        base.eye[0] - base.target[0],
        base.eye[1] - base.target[1],
        base.eye[2] - base.target[2],
    ];
    let mut out = Vec::with_capacity(frames as usize);
    let denom = f64::from(frames);
    for idx in 0..frames {
        let angle = TAU * f64::from(idx) / denom;
        let (sin_a, cos_a) = angle.sin_cos();
        let rot_offset = [
            offset[0] * cos_a - offset[1] * sin_a,
            offset[0] * sin_a + offset[1] * cos_a,
            offset[2],
        ];
        let rot_up = [
            base.up[0] * cos_a - base.up[1] * sin_a,
            base.up[0] * sin_a + base.up[1] * cos_a,
            base.up[2],
        ];
        let mut cam = *base;
        cam.eye = [
            base.target[0] + rot_offset[0],
            base.target[1] + rot_offset[1],
            base.target[2] + rot_offset[2],
        ];
        cam.up = rot_up;
        out.push(cam);
    }
    out
}

/// Turntable PNG sequence and opt-in MP4/MKV video export helpers.
pub mod video_export {
    use std::path::Path;
    #[cfg(not(target_arch = "wasm32"))]
    use std::path::PathBuf;
    #[cfg(not(target_arch = "wasm32"))]
    use std::sync::Arc;
    #[cfg(not(target_arch = "wasm32"))]
    use std::sync::atomic::{AtomicBool, Ordering};

    use calibr::view::{CadScene, OrbitCamera};
    #[cfg(not(target_arch = "wasm32"))]
    use calibr::view::{PathTraceConfig, ProgressivePathTracer, SceneBvh};

    use super::RenderStudioSettings;
    #[cfg(not(target_arch = "wasm32"))]
    use super::{render_turntable_frame_cameras, write_png_file};
    use crate::error::AppError;

    /// Summary of an exported turntable PNG frame sequence.
    #[cfg(not(target_arch = "wasm32"))]
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct TurntableExportReport {
        /// Ordered filesystem paths of all rendered `frame_XXXX.png` images.
        pub frame_paths: Vec<PathBuf>,
        /// `true` if export halted early because `cancel` was signalled.
        pub cancelled: bool,
    }

    /// Renders a 360-degree turntable PNG sequence (`frame_0000.png` .. `frame_{N-1}.png`)
    /// into `output_dir`, reusing a single [`SceneBvh`] across all camera angles.
    ///
    /// # Errors
    ///
    /// Returns an error string if `frames == 0`, the camera or viewport is invalid, or disk I/O fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn export_turntable_png_sequence(
        scene: &CadScene,
        config: &PathTraceConfig,
        target_samples: u32,
        frames: u32,
        output_dir: &Path,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<TurntableExportReport, String> {
        if frames == 0 {
            return Err("turntable export requires at least 1 frame".to_string());
        }
        std::fs::create_dir_all(output_dir).map_err(|err| {
            format!(
                "failed to create turntable directory {}: {err}",
                output_dir.display()
            )
        })?;

        let bvh = SceneBvh::build(scene);
        let cameras = render_turntable_frame_cameras(&scene.camera, frames);
        let mut frame_paths = Vec::with_capacity(cameras.len());
        let mut frame_scene = scene.clone();
        let mut tracer = ProgressivePathTracer::new(config.width, config.height)
            .map_err(|err| err.to_string())?;
        let mut pass_cfg = *config;
        pass_cfg.samples_per_pass = 1;

        for (idx, cam) in cameras.into_iter().enumerate() {
            if cancel
                .as_deref()
                .is_some_and(|flag| flag.load(Ordering::Relaxed))
            {
                return Ok(TurntableExportReport {
                    frame_paths,
                    cancelled: true,
                });
            }
            frame_scene.camera = cam;
            tracer.reset();
            for _ in 0..target_samples {
                let ok = tracer
                    .trace_pass(&frame_scene, &bvh, &pass_cfg, cancel.as_deref())
                    .map_err(|err| err.to_string())?;
                if !ok {
                    return Ok(TurntableExportReport {
                        frame_paths,
                        cancelled: true,
                    });
                }
            }
            let rgba8 = tracer.resolve_rgba8(config.exposure);
            let frame_path = output_dir.join(format!("frame_{idx:04}.png"));
            write_png_file(&frame_path, config.width, config.height, &rgba8)?;
            frame_paths.push(frame_path);
        }

        Ok(TurntableExportReport {
            frame_paths,
            cancelled: false,
        })
    }

    /// Renders a 360-degree turntable animation around `base_camera` and writes an AV1 video
    /// container (`.mkv` for Matroska, otherwise MP4) to `output_path`.
    ///
    /// Width and height are normalized to even dimensions (`>= 64`) for 4:2:0 video coding.
    /// Returns the number of frames encoded and muxed into `output_path`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `frames == 0`, `fps == 0`, the camera is invalid, colour
    /// conversion or AV1 encoding/muxing fails, or filesystem I/O fails.
    #[cfg(all(feature = "video-export", not(target_arch = "wasm32")))]
    pub fn export_turntable_video(
        scene: &CadScene,
        base_camera: &OrbitCamera,
        settings: &RenderStudioSettings,
        frames: usize,
        fps: u32,
        output_path: &Path,
    ) -> Result<usize, AppError> {
        use std::ffi::OsStr;
        use std::fs::OpenOptions;

        use calibr::view::{aces_tonemap, theme::linear_to_srgb};
        use numr::runtime::cpu::CpuRuntime;
        use vidr::color::color_plan;
        use vidr::decode::{ChromaLocation, ColorFacts, MATRIX_BT709};
        use vidr::encode::rav1r::Rav1rEncoder;
        use vidr::encode::{
            EncodeCodec, EncodeConfig, EncodedPacket, Encoder as _, PixelFormat, Preset,
        };
        use vidr::frame::{ColorMatrix, HostFrame, rgba8_to_nv12_into};
        use vidr::media::{OutputKind, OutputMux, VideoOutput};
        use vidr::time::Rational;

        if frames == 0 {
            return Err(AppError::Render(
                "turntable video export requires at least 1 frame".to_string(),
            ));
        }
        if fps == 0 {
            return Err(AppError::Render(
                "turntable video export requires fps > 0".to_string(),
            ));
        }
        let frames_u32 = u32::try_from(frames).map_err(|_| {
            AppError::Render(format!("turntable frame count {frames} exceeds u32::MAX"))
        })?;
        base_camera.validate()?;

        let width = (settings.width & !1).max(64);
        let height = (settings.height & !1).max(64);
        let kind = match output_path
            .extension()
            .and_then(OsStr::to_str)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("mkv") => OutputKind::Mkv,
            _ => OutputKind::Mp4,
        };

        let frame_rate = Rational::new(i64::from(fps), 1)
            .map_err(|err| AppError::Render(format!("invalid frame rate {fps}: {err}")))?;
        let time_base = Rational::new(1, u64::from(fps))
            .map_err(|err| AppError::Render(format!("invalid time base for {fps} fps: {err}")))?;

        let color_facts = ColorFacts {
            matrix_coefficients: MATRIX_BT709,
            transfer_characteristics: 13,
            colour_primaries: 1,
            full_range: false,
            chroma_location: Some(ChromaLocation::Left),
        };
        let plan = color_plan(&color_facts)
            .map_err(|err| AppError::Render(format!("video color plan failed: {err}")))?;

        let mut encode_cfg = EncodeConfig::new(
            EncodeCodec::Av1,
            width,
            height,
            PixelFormat::Nv12,
            frame_rate,
            time_base,
        );
        encode_cfg.preset = Preset::P2;
        encode_cfg.color = plan.tags;

        let mut encoder = Rav1rEncoder::<CpuRuntime>::new(encode_cfg)
            .map_err(|err| AppError::Render(format!("AV1 encoder init failed: {err}")))?;

        if let Some(parent) = output_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }

        let bvh = SceneBvh::build(scene);
        let cameras = render_turntable_frame_cameras(base_camera, frames_u32);
        let mut frame_scene = scene.clone();
        let mut tracer = ProgressivePathTracer::new(width, height)?;
        let pass_cfg = settings.to_path_trace_config(width, height);
        let target_samples = settings.target_samples.max(1);
        let exp_mul = pass_cfg.exposure;

        let w_usize = width as usize;
        let h_usize = height as usize;
        let pixel_bytes = w_usize
            .checked_mul(h_usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| AppError::Render("video frame buffer size overflow".to_string()))?;
        let mut rgba_buf = vec![255_u8; pixel_bytes];
        let mut host_frame = HostFrame::new();
        host_frame
            .prepare_nv12(w_usize, h_usize)
            .map_err(|err| AppError::Render(format!("NV12 host frame alloc failed: {err}")))?;

        let mut mux: Option<OutputMux<std::fs::File>> = None;
        let write_packets = |enc: &Rav1rEncoder<CpuRuntime>,
                             packets: &[EncodedPacket],
                             mux_slot: &mut Option<OutputMux<std::fs::File>>|
         -> Result<(), AppError> {
            for packet in packets {
                if mux_slot.is_none() {
                    let record = enc.config_record().ok_or_else(|| {
                        AppError::Render("AV1 encoder produced no config record".to_string())
                    })?;
                    let mut video_out = VideoOutput::new(
                        EncodeCodec::Av1,
                        record.to_vec(),
                        width,
                        height,
                        time_base,
                    );
                    video_out.colour = plan.tags;
                    let file = OpenOptions::new()
                        .read(true)
                        .write(true)
                        .create(true)
                        .truncate(true)
                        .open(output_path)?;
                    let started = OutputMux::start_video(file, kind, video_out).map_err(|err| {
                        AppError::Render(format!("failed to start {kind} muxer: {err}"))
                    })?;
                    *mux_slot = Some(started);
                }
                if let Some(writer) = mux_slot.as_mut() {
                    writer.write_video(packet).map_err(|err| {
                        AppError::Render(format!("failed to write {kind} video packet: {err}"))
                    })?;
                }
            }
            Ok(())
        };

        for (idx, cam) in cameras.into_iter().enumerate() {
            frame_scene.camera = cam;
            tracer.reset();
            for _ in 0..target_samples {
                let _ = tracer.trace_pass(&frame_scene, &bvh, &pass_cfg, None)?;
            }
            let linear = tracer.resolved_linear_rgb();
            for (dst, &rgb) in rgba_buf
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(linear.iter())
            {
                let mapped = linear_to_srgb(aces_tonemap([
                    rgb[0] * exp_mul,
                    rgb[1] * exp_mul,
                    rgb[2] * exp_mul,
                ]));
                dst[0] = (mapped[0] * 255.0).round().clamp(0.0, 255.0) as u8;
                dst[1] = (mapped[1] * 255.0).round().clamp(0.0, 255.0) as u8;
                dst[2] = (mapped[2] * 255.0).round().clamp(0.0, 255.0) as u8;
                dst[3] = 255;
            }
            rgba8_to_nv12_into(
                &rgba_buf,
                w_usize,
                h_usize,
                ColorMatrix::Bt709,
                &mut host_frame,
            )
            .map_err(|err| AppError::Render(format!("RGBA to NV12 conversion failed: {err}")))?;
            let pts = i64::try_from(idx).map_err(|_| {
                AppError::Render(format!("frame index {idx} overflows i64 timestamp"))
            })?;
            let packets = encoder
                .send_host(&host_frame, pts, 1, false)
                .map_err(|err| AppError::Render(format!("AV1 encode failed: {err}")))?;
            write_packets(&encoder, &packets, &mut mux)?;
        }

        let tail = encoder
            .flush_packets()
            .map_err(|err| AppError::Render(format!("AV1 encoder flush failed: {err}")))?;
        write_packets(&encoder, &tail, &mut mux)?;

        let finished_mux = mux.ok_or_else(|| {
            AppError::Render("AV1 encoder produced no packets for turntable video".to_string())
        })?;
        let file = finished_mux
            .finish()
            .map_err(|err| AppError::Render(format!("failed to finalize {kind} file: {err}")))?;
        file.sync_all()?;

        Ok(frames)
    }

    /// Turntable video export stub returned when `video-export` is disabled or on `wasm32`.
    ///
    /// # Errors
    ///
    /// Always returns [`AppError::Render`] instructing callers to enable `video-export`.
    #[cfg(not(all(feature = "video-export", not(target_arch = "wasm32"))))]
    pub fn export_turntable_video(
        _scene: &CadScene,
        _base_camera: &OrbitCamera,
        _settings: &RenderStudioSettings,
        _frames: usize,
        _fps: u32,
        _output_path: &Path,
    ) -> Result<usize, AppError> {
        Err(AppError::Render(
            "video-export feature is not enabled; rebuild with --features video-export".to_string(),
        ))
    }
}

impl StudioState {
    /// Opens the Render Studio workspace, docks [`InspectorPanel::RenderStudio`],
    /// and activates [`ShadingMode::RealisticPbr`].
    pub fn open_render_studio(&mut self) {
        if self.exploded_view || self.inspector == InspectorPanel::ExplodedView {
            self.close_explode_panel();
        }
        self.workspace = WorkspaceMode::Render;
        self.inspector = InspectorPanel::RenderStudio;
        self.scene.shading = ShadingMode::RealisticPbr;
        self.active_tool = None;
        self.bump_scene_revision();
    }

    /// Resolves `slug` via `matlr::MaterialRegistry` or built-in optical presets
    /// (`"clear-glass"`, `"car-paint-red"`), converts via [`display_material_from_matlr`],
    /// and applies the resulting [`DisplayMaterial`] to selected bodies (or all bodies when none are selected).
    ///
    /// # Errors
    ///
    /// Returns an error string if `slug` is unknown or the scene has no bodies.
    pub fn apply_render_material_preset(&mut self, slug: &str) -> Result<(), String> {
        let (display_name, appearance) = resolve_render_material_appearance(slug)
            .ok_or_else(|| format!("unknown material preset '{slug}'"))?;
        if self.scene.bodies.is_empty() {
            return Err("no scene bodies available for material assignment".to_string());
        }

        let mat = display_material_from_matlr(&appearance);
        let swatch = [
            (mat.base_rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            (mat.base_rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            (mat.base_rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        ];

        let mut updated = 0_usize;
        if self.scene.selection.selected_bodies.is_empty() {
            for (&bid, body) in &mut self.scene.bodies {
                body.material = mat;
                updated += 1;
                if let Some(row) = self.bodies.iter_mut().find(|r| r.id == bid.0) {
                    row.color_hex = swatch;
                }
            }
        } else {
            for &bid in &self.scene.selection.selected_bodies {
                if let Some(body) = self.scene.bodies.get_mut(&bid) {
                    body.material = mat;
                    updated += 1;
                }
                if let Some(row) = self.bodies.iter_mut().find(|r| r.id == bid.0) {
                    row.color_hex = swatch;
                }
            }
        }

        self.render_studio.active_material_slug = slug.trim().to_string();
        self.render_studio.error = None;
        self.render_studio.last_frame_rgba = None;
        self.toast = Some((
            false,
            format!("Applied {display_name} to {updated} body(s)"),
        ));
        self.bump_scene_revision();
        Ok(())
    }

    /// Returns the active [`DisplayMaterial`] of the first selected body (or first scene body).
    #[must_use]
    pub fn active_render_material(&self) -> Option<DisplayMaterial> {
        if let Some(first_sel) = self.scene.selection.selected_bodies.iter().next()
            && let Some(body) = self.scene.bodies.get(first_sel)
        {
            return Some(body.material);
        }
        self.scene
            .bodies
            .values()
            .find(|b| b.visible)
            .or_else(|| self.scene.bodies.values().next())
            .map(|b| b.material)
    }

    /// Mutates all 8 BSDF parameters on selected bodies (or all bodies when none are selected),
    /// clamps physical ranges, updates body swatches, clears stale path-trace frames, and bumps
    /// `scene_revision`.
    ///
    /// # Errors
    ///
    /// Returns an error string when no scene bodies exist.
    pub fn update_render_material_bsdf(
        &mut self,
        mut update: impl FnMut(&mut DisplayMaterial),
    ) -> Result<usize, String> {
        if self.scene.bodies.is_empty() {
            return Err("no scene bodies available for material editing".to_string());
        }
        let target_ids: Vec<_> = if self.scene.selection.selected_bodies.is_empty() {
            self.scene.bodies.keys().copied().collect()
        } else {
            self.scene
                .selection
                .selected_bodies
                .iter()
                .copied()
                .filter(|bid| self.scene.bodies.contains_key(bid))
                .collect()
        };
        let mut updated = 0_usize;
        for bid in target_ids {
            if let Some(body) = self.scene.bodies.get_mut(&bid) {
                update(&mut body.material);
                clamp_display_material_bsdf(&mut body.material);
                let swatch = [
                    (body.material.base_rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (body.material.base_rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (body.material.base_rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                ];
                if let Some(row) = self.bodies.iter_mut().find(|r| r.id == bid.0) {
                    row.color_hex = swatch;
                }
                updated += 1;
            }
        }
        self.render_studio.error = None;
        self.render_studio.last_frame_rgba = None;
        self.bump_scene_revision();
        Ok(updated)
    }

    /// Configures the 35mm full-frame focal length, thin-lens aperture `f_stop` (`0.0` = pinhole),
    /// and focus distance in millimeters (`<= 0.0` = auto-focus on target).
    pub fn set_render_camera_lens(&mut self, focal_mm: f64, f_stop: f64, focus_distance_mm: f64) {
        self.scene.camera.set_focal_length_mm(focal_mm);
        self.scene.camera.f_stop = if f_stop.is_finite() && f_stop > 0.0 {
            f_stop
        } else {
            0.0
        };
        self.scene.camera.focus_distance_mm =
            if focus_distance_mm.is_finite() && focus_distance_mm > 0.0 {
                focus_distance_mm
            } else {
                0.0
            };
        self.invalidate_render_preview_if_active();
        self.bump_scene_revision();
    }

    /// Captures a self-contained [`RenderJobInput`] snapshot for synchronous or background path tracing
    /// and arms the cooperative cancellation token on `self.render_studio`.
    ///
    /// # Errors
    ///
    /// Returns an error string if a render is already active or the camera is invalid.
    pub fn prepare_render_job_input_stamped(
        &mut self,
        output_path: Option<String>,
    ) -> Result<(RenderJobInput, ComputeRevisionStamp), String> {
        let cancel_requested = self
            .render_studio
            .cancel_token
            .as_deref()
            .is_some_and(|c| c.load(Ordering::Relaxed));
        if self.render_studio.running && !cancel_requested {
            return Err("a path-trace render is already running".to_string());
        }
        if let Err(err) = self.scene.camera.validate() {
            self.render_studio.cancel_token = None;
            return Err(format!("invalid camera: {err}"));
        }

        let preset = self.render_studio.preset;
        let (width, height) = preset.dimensions();
        let target_samples = preset.target_samples();
        let max_bounces = preset.max_bounces();
        let exposure = sanitize_exposure(self.render_studio.exposure);
        let hdri_rotation_rad = sanitize_hdri_rotation_rad(self.render_studio.hdri_rotation_deg);

        let stamp = self.next_compute_stamp();
        let cancel = Arc::new(AtomicBool::new(false));
        self.render_studio.running = true;
        self.render_studio.active_job_id = stamp.job_id;
        self.render_studio.samples_completed = 0;
        self.render_studio.target_samples = target_samples;
        self.render_studio.cancel_token = Some(Arc::clone(&cancel));
        self.render_studio.error = None;
        self.render_studio.status = Some(format!(
            "Tracing {}x{} ({} spp)...",
            width, height, target_samples
        ));

        let config = PathTraceConfig {
            width,
            height,
            max_bounces,
            samples_per_pass: 1,
            exposure,
            clamp_radiance: 10.0,
            enable_ground_plane: self.render_studio.enable_ground_plane,
            hdri_rotation_rad,
            environment: PathTraceEnv::SceneHdri,
        };

        Ok((
            RenderJobInput {
                scene: self.scene.clone(),
                config,
                target_samples,
                output_path,
                cancel: Some(cancel),
            },
            stamp,
        ))
    }

    /// Captures a self-contained [`RenderJobInput`] snapshot for synchronous or background path tracing
    /// and arms the cooperative cancellation token on `self.render_studio`.
    ///
    /// # Errors
    ///
    /// Returns an error string if a render is already active or the camera is invalid.
    pub fn prepare_render_job_input(
        &mut self,
        output_path: Option<String>,
    ) -> Result<RenderJobInput, String> {
        self.prepare_render_job_input_stamped(output_path)
            .map(|(input, _)| input)
    }

    /// Signals cooperative cancellation to the active background path-trace job, if any.
    pub fn cancel_render_job(&mut self) {
        if let Some(ref token) = self.render_studio.cancel_token {
            token.store(true, Ordering::Relaxed);
        }
        if self.render_studio.running {
            self.render_studio.status = Some("Cancelling path trace...".to_string());
            self.toast = Some((false, "Cancelling path-trace render...".to_string()));
        } else {
            self.render_studio.cancel_token = None;
        }
    }

    /// Clears active job/cancellation state and records a path-trace failure diagnostic.
    pub(crate) fn fail_render_job(&mut self, err: String) {
        self.render_studio.running = false;
        self.render_studio.cancel_token = None;
        self.render_studio.status = None;
        self.render_studio.error = Some(err.clone());
        self.toast = Some((true, err));
    }

    /// Clears active render busy/cancel state and records `err` only if `stamp.job_id` still owns
    /// `render_studio.active_job_id`.
    pub fn fail_render_job_if_active(&mut self, stamp: ComputeRevisionStamp, err: &str) -> bool {
        if self.render_studio.active_job_id != stamp.job_id {
            return false;
        }
        self.fail_render_job(err.to_string());
        true
    }

    /// Commits a completed or cancelled [`RenderJobOutput`] back into `self.render_studio`.
    pub fn apply_render_job_output(&mut self, output: RenderJobOutput) {
        self.render_studio.running = false;
        self.render_studio.cancel_token = None;
        self.render_studio.samples_completed = output.samples_completed;
        self.render_studio.error = None;
        if let Some(ref path) = output.output_path {
            self.render_studio.last_output_path = Some(path.clone());
        }
        self.render_studio.last_frame_rgba = Some((output.width, output.height, output.rgba8));

        let msg = if output.cancelled {
            format!(
                "Render cancelled at {}/{} spp",
                output.samples_completed, self.render_studio.target_samples
            )
        } else if let Some(ref path) = output.output_path {
            format!(
                "Exported {}x{} ({} spp) to {path}",
                output.width, output.height, output.samples_completed
            )
        } else {
            format!(
                "Rendered {}x{} ({}/{} spp)",
                output.width,
                output.height,
                output.samples_completed,
                self.render_studio.target_samples
            )
        };
        self.render_studio.status = Some(msg.clone());
        self.toast = Some((false, msg));
        self.bump_scene_revision();
    }

    /// Commits a completed [`RenderJobOutput`] only if `stamp` still owns `render_studio.active_job_id`
    /// and `(geometry_revision, doc_hash)` have not changed (`scene_revision` changes stay valid).
    ///
    /// # Errors
    ///
    /// Currently infallible; returns `Result<bool, AppError>` for uniform compute-commit handling.
    pub fn try_apply_render_job_output(
        &mut self,
        output: RenderJobOutput,
        stamp: ComputeRevisionStamp,
    ) -> Result<bool, AppError> {
        if self.render_studio.active_job_id != stamp.job_id {
            return Ok(false);
        }
        if !self.is_compute_stamp_current(stamp) {
            let msg = "Discarded stale render result (document changed)".to_string();
            self.render_studio.running = false;
            self.render_studio.cancel_token = None;
            self.render_studio.status = Some(msg.clone());
            self.toast = Some((false, msg));
            return Ok(false);
        }
        self.apply_render_job_output(output);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use cadr::brep::{
        BrepModel, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, ProfileSegment2d,
        TessellationLod, extrude_profile,
    };
    use calibr::model::BodyId;
    use calibr::view::{DisplayMaterial, OrbitCamera, PathTraceConfig, PathTraceEnv};
    use matlr::MaterialRegistry;

    use super::{
        RenderJobInput, RenderStudioSettings, display_material_from_matlr,
        execute_path_trace_render, render_turntable_frame_cameras,
    };
    use crate::error::AppError;
    use crate::state::StudioState;

    fn sample_render_state() -> Result<StudioState, AppError> {
        let mut state = StudioState::default();
        let outer = ProfileLoop2d::from_segments(vec![
            ProfileSegment2d::Line {
                start: [-10.0, -10.0],
                end: [10.0, -10.0],
            },
            ProfileSegment2d::Line {
                start: [10.0, -10.0],
                end: [10.0, 10.0],
            },
            ProfileSegment2d::Line {
                start: [10.0, 10.0],
                end: [-10.0, 10.0],
            },
            ProfileSegment2d::Line {
                start: [-10.0, 10.0],
                end: [-10.0, -10.0],
            },
        ])?;
        let profile = Profile2d::xy(outer, Vec::new())?;
        let mut model = BrepModel::new();
        let (solid, _) = extrude_profile(
            &mut model,
            &profile,
            ExtrudeConfig::new(20.0, false, OriginFeature::new(1, 0)),
        )?;
        state.scene.add_solid(
            BodyId(1),
            "Cube",
            &model,
            solid,
            TessellationLod::Drag,
            DisplayMaterial::aluminum(),
        )?;
        state.fit_all()?;
        Ok(state)
    }

    #[test]
    fn display_material_from_matlr_preserves_all_eight_optical_fields() -> Result<(), String> {
        let reg = MaterialRegistry::with_builtin_presets();
        assert!(!reg.solids().is_empty());

        for mat in reg.solids().values() {
            let pbr = &mat.appearance;
            let dm = display_material_from_matlr(pbr);
            assert_eq!(dm.base_rgb, pbr.base_color_rgb);
            assert_eq!(dm.metallic, pbr.metallic);
            assert_eq!(dm.roughness, pbr.roughness);
            assert_eq!(dm.ior, pbr.ior);
            assert_eq!(dm.transmission, pbr.transmission);
            assert_eq!(dm.clearcoat, pbr.clearcoat);
            assert_eq!(dm.clearcoat_roughness, pbr.clearcoat_roughness);
            assert_eq!(dm.anisotropy, pbr.anisotropy);
            assert_eq!(dm.opacity, 1.0);
        }

        // Explicitly check a preset with non-default anisotropy (al_6061_t6 has anisotropy = 0.35).
        let al = reg
            .solid_by_str("al_6061_t6")
            .ok_or_else(|| "missing al_6061_t6 preset".to_string())?;
        let dm = display_material_from_matlr(&al.appearance);
        assert!((dm.anisotropy - al.appearance.anisotropy).abs() < 1e-6);
        assert!((dm.metallic - al.appearance.metallic).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn apply_render_material_preset_updates_scene_body_materials() -> Result<(), String> {
        let mut state = sample_render_state().map_err(|e| e.to_string())?;

        // Apply matlr slug with hyphens (normalized to underscores).
        state.apply_render_material_preset("al-6061-t6")?;
        let reg = MaterialRegistry::with_builtin_presets();
        let al = reg
            .solid_by_str("al_6061_t6")
            .ok_or_else(|| "missing al_6061_t6".to_string())?;
        let expected_al = display_material_from_matlr(&al.appearance);
        let body_mat = state
            .scene
            .bodies
            .get(&BodyId(1))
            .ok_or_else(|| "missing body 1".to_string())?
            .material;
        assert_eq!(body_mat, expected_al);
        assert_eq!(state.render_studio.active_material_slug, "al-6061-t6");

        // Apply Clear Glass special optical preset.
        state.apply_render_material_preset("clear-glass")?;
        let glass_mat = state
            .scene
            .bodies
            .get(&BodyId(1))
            .ok_or_else(|| "missing body 1".to_string())?
            .material;
        assert!(glass_mat.transmission > 0.9);
        assert!((glass_mat.ior - 1.52).abs() < 1e-6);

        // Apply Car Paint Red special optical preset.
        state.apply_render_material_preset("car-paint-red")?;
        let paint_mat = state
            .scene
            .bodies
            .get(&BodyId(1))
            .ok_or_else(|| "missing body 1".to_string())?
            .material;
        assert!((paint_mat.clearcoat - 1.0).abs() < 1e-6);
        assert!(paint_mat.base_rgb[0] > 0.7);
        Ok(())
    }

    #[test]
    fn execute_path_trace_render_is_deterministic_and_respects_cancel() -> Result<(), String> {
        let state = sample_render_state().map_err(|e| e.to_string())?;
        let cfg = PathTraceConfig {
            width: 16,
            height: 16,
            max_bounces: 3,
            samples_per_pass: 1,
            exposure: 1.0,
            clamp_radiance: 10.0,
            enable_ground_plane: true,
            hdri_rotation_rad: 0.0,
            environment: PathTraceEnv::SceneHdri,
        };

        let out_a = execute_path_trace_render(RenderJobInput {
            scene: state.scene.clone(),
            config: cfg,
            target_samples: 2,
            output_path: None,
            cancel: None,
        })?;
        let out_b = execute_path_trace_render(RenderJobInput {
            scene: state.scene.clone(),
            config: cfg,
            target_samples: 2,
            output_path: None,
            cancel: None,
        })?;

        assert!(!out_a.cancelled);
        assert_eq!(out_a.width, 16);
        assert_eq!(out_a.height, 16);
        assert_eq!(out_a.samples_completed, 2);
        assert_eq!(out_a.rgba8.len(), 16 * 16 * 4);
        assert_eq!(out_a.rgba8, out_b.rgba8);

        // Pre-signalled cancellation token halts immediately with 0 samples.
        let cancelled_flag = Arc::new(AtomicBool::new(true));
        let out_cancelled = execute_path_trace_render(RenderJobInput {
            scene: state.scene,
            config: cfg,
            target_samples: 8,
            output_path: None,
            cancel: Some(cancelled_flag),
        })?;
        assert!(out_cancelled.cancelled);
        assert_eq!(out_cancelled.samples_completed, 0);
        Ok(())
    }

    #[test]
    fn render_turntable_frame_cameras_produces_36_even_360_degree_cameras() {
        let base = OrbitCamera {
            eye: [60.0, -40.0, 30.0],
            target: [10.0, 5.0, -2.0],
            up: [0.0, 0.0, 1.0],
            ..OrbitCamera::default()
        };
        let cameras = render_turntable_frame_cameras(&base, 36);
        assert_eq!(cameras.len(), 36);

        let dist = |cam: &OrbitCamera| -> f64 {
            let dx = cam.eye[0] - cam.target[0];
            let dy = cam.eye[1] - cam.target[1];
            let dz = cam.eye[2] - cam.target[2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        };
        let base_r = dist(&base);
        let expected_step = std::f64::consts::TAU / 36.0;

        for (i, cam) in cameras.iter().enumerate() {
            assert_eq!(cam.target, base.target);
            assert!(
                (dist(cam) - base_r).abs() < 1e-9,
                "frame {i} radius drifted: {} vs {base_r}",
                dist(cam)
            );
            assert!((cam.eye[2] - base.eye[2]).abs() < 1e-9);
            if i > 0 {
                let prev = &cameras[i - 1];
                let a0 = (prev.eye[1] - base.target[1]).atan2(prev.eye[0] - base.target[0]);
                let a1 = (cam.eye[1] - base.target[1]).atan2(cam.eye[0] - base.target[0]);
                let mut delta = a1 - a0;
                if delta < 0.0 {
                    delta += std::f64::consts::TAU;
                }
                assert!(
                    (delta - expected_step).abs() < 1e-9,
                    "frame {i} angular step mismatch: {delta} vs {expected_step}"
                );
            }
        }
        // Frame 0 matches base eye exactly.
        for k in 0..3 {
            assert!((cameras[0].eye[k] - base.eye[k]).abs() < 1e-12);
        }
    }

    #[test]
    fn export_turntable_video_writes_valid_mp4_and_mkv_when_enabled() -> Result<(), AppError> {
        let state = sample_render_state()?;
        let settings = RenderStudioSettings {
            width: 64,
            height: 64,
            target_samples: 1,
            max_bounces: 2,
            ..RenderStudioSettings::from(&state.render_studio)
        };
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0_u128, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "calibr_turntable_video_{}_{stamp}",
            std::process::id()
        ));
        let mp4_path = dir.join("turntable.mp4");
        let mkv_path = dir.join("turntable.mkv");

        #[cfg(all(feature = "video-export", not(target_arch = "wasm32")))]
        {
            let mp4_frames = super::video_export::export_turntable_video(
                &state.scene,
                &state.scene.camera,
                &settings,
                2,
                24,
                &mp4_path,
            )?;
            assert_eq!(mp4_frames, 2);
            assert!(mp4_path.exists());
            let mp4_bytes = std::fs::read(&mp4_path)?;
            assert!(!mp4_bytes.is_empty());
            assert!(mp4_bytes.len() >= 8);
            assert_eq!(&mp4_bytes[4..8], b"ftyp");

            let mkv_frames = super::video_export::export_turntable_video(
                &state.scene,
                &state.scene.camera,
                &settings,
                2,
                24,
                &mkv_path,
            )?;
            assert_eq!(mkv_frames, 2);
            assert!(mkv_path.exists());
            let mkv_bytes = std::fs::read(&mkv_path)?;
            assert!(!mkv_bytes.is_empty());
            assert!(mkv_bytes.len() >= 4);
            assert_eq!(&mkv_bytes[..4], &[0x1A, 0x45, 0xDF, 0xA3]);

            let _ = std::fs::remove_dir_all(&dir);
        }

        #[cfg(not(all(feature = "video-export", not(target_arch = "wasm32"))))]
        {
            let err = match super::video_export::export_turntable_video(
                &state.scene,
                &state.scene.camera,
                &settings,
                2,
                24,
                &mp4_path,
            ) {
                Ok(n) => {
                    return Err(AppError::Render(format!(
                        "expected video-export disabled error, got Ok({n})"
                    )));
                }
                Err(err) => err,
            };
            assert!(
                err.to_string().contains("video-export"),
                "unexpected error message: {err}"
            );
            let _ = mkv_path;
            let _ = dir;
        }

        Ok(())
    }

    #[test]
    fn render_studio_bsdf_mutation_and_frame_invalidation_on_camera_and_edits()
    -> Result<(), AppError> {
        let mut state = sample_render_state()?;
        state.open_render_studio();
        let bid = *state
            .scene
            .bodies
            .keys()
            .next()
            .ok_or_else(|| AppError::Render("missing body".to_string()))?;
        state.scene.selection.selected_bodies.insert(bid);

        let prev_rev = state.scene_revision;
        let updated = state
            .update_render_material_bsdf(|m| {
                m.base_rgb = [0.22, 0.55, 0.88];
                m.metallic = 0.25;
                m.roughness = 0.18;
                m.ior = 1.62;
                m.transmission = 0.45;
                m.clearcoat = 0.90;
                m.clearcoat_roughness = 0.06;
                m.anisotropy = -0.45;
            })
            .map_err(AppError::Render)?;
        assert_eq!(updated, 1);
        assert!(state.scene_revision > prev_rev);
        let mat = state
            .active_render_material()
            .ok_or_else(|| AppError::Render("missing active material".to_string()))?;
        assert_eq!(mat.base_rgb, [0.22, 0.55, 0.88]);
        assert!((mat.metallic - 0.25).abs() < 1e-6);
        assert!((mat.roughness - 0.18).abs() < 1e-6);
        assert!((mat.ior - 1.62).abs() < 1e-6);
        assert!((mat.transmission - 0.45).abs() < 1e-6);
        assert!((mat.clearcoat - 0.90).abs() < 1e-6);
        assert!((mat.clearcoat_roughness - 0.06).abs() < 1e-6);
        assert!((mat.anisotropy + 0.45).abs() < 1e-6);

        let mut pass_samples = Vec::new();
        let input = RenderJobInput {
            scene: state.scene.clone(),
            config: PathTraceConfig {
                width: 16,
                height: 12,
                max_bounces: 2,
                samples_per_pass: 1,
                exposure: 1.0,
                clamp_radiance: 10.0,
                enable_ground_plane: true,
                hdri_rotation_rad: 0.0,
                environment: PathTraceEnv::SceneHdri,
            },
            target_samples: 2,
            output_path: None,
            cancel: None,
        };
        let mut on_pass = |spp: u32, rgba: Vec<u8>| {
            assert_eq!(rgba.len(), 16 * 12 * 4);
            pass_samples.push(spp);
        };
        let out = super::execute_path_trace_render_with_progress(input, Some(&mut on_pass))
            .map_err(AppError::Render)?;
        assert_eq!(pass_samples, vec![1, 2]);
        assert_eq!(out.samples_completed, 2);
        state.apply_render_job_output(out);
        assert!(state.render_studio.last_frame_rgba.is_some());

        // Camera orbit, pan, zoom, and material edits must clear stale last_frame_rgba in Render mode.
        state.orbit_by(12.0, -4.0);
        assert!(state.render_studio.last_frame_rgba.is_none());

        state.render_studio.last_frame_rgba = Some((4, 4, vec![128; 64]));
        state.pan_by(5.0, 5.0);
        assert!(state.render_studio.last_frame_rgba.is_none());

        state.render_studio.last_frame_rgba = Some((4, 4, vec![128; 64]));
        state.zoom_by(-10.0, 0.0, 0.0);
        assert!(state.render_studio.last_frame_rgba.is_none());

        state.render_studio.last_frame_rgba = Some((4, 4, vec![128; 64]));
        state
            .update_render_material_bsdf(|m| m.roughness = 0.4)
            .map_err(AppError::Render)?;
        assert!(state.render_studio.last_frame_rgba.is_none());

        state.render_studio.last_frame_rgba = Some((4, 4, vec![128; 64]));
        state.bump_geometry_revision();
        assert!(state.render_studio.last_frame_rgba.is_none());
        Ok(())
    }
}
