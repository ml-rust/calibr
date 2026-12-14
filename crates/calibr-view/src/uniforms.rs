//! Exact 256-byte GPU frame uniform buffer matching the WGSL CAD shader layout.

use bytemuck::{Pod, Zeroable};

use crate::camera::normalize_or;
use crate::pbr::HdriEnvironment;
use crate::scene::{CadScene, FeaPlotMode, ShadingMode};
use crate::theme::{ThemeMode, ThemePalette};

/// Bitflag indicating light studio theme in `FrameUniforms::render_params[2]`.
pub const FLAG_LIGHT_THEME: u32 = 1 << 0;
/// Bitflag indicating translucent X-ray selection in `FrameUniforms::render_params[2]`.
pub const FLAG_XRAY_SELECTED: u32 = 1 << 1;
/// Bitflag indicating solid section caps enabled in `FrameUniforms::render_params[2]`.
pub const FLAG_SHOW_CAPS: u32 = 1 << 2;
/// Bitflag indicating diagonal section hatching in `FrameUniforms::render_params[2]`.
pub const FLAG_HATCH_CAPS: u32 = 1 << 3;
/// Bitflag indicating fasteners are excluded from section cuts in `FrameUniforms::render_params[2]`.
pub const FLAG_EXCLUDE_FASTENERS: u32 = 1 << 4;
/// Bitflag indicating screen-space ambient occlusion is enabled in `FrameUniforms::render_params[2]`.
pub const FLAG_ENABLE_SSAO: u32 = 1 << 5;
/// Bitflag indicating soft ground-plane contact shadow is enabled in `FrameUniforms::render_params[2]`.
pub const FLAG_ENABLE_GROUND_SHADOW: u32 = 1 << 6;
/// Bit shift for the 2-bit [`HdriEnvironment`] preset ID inside `FrameUniforms::render_params[2]`.
pub const FLAG_HDRI_ENV_SHIFT: u32 = 8;
/// Bitflag indicating [`FeaPlotMode::FactorOfSafety`] colormap is active in `FrameUniforms::render_params[2]`.
pub const FLAG_FEA_FOS_MODE: u32 = 1 << 10;

/// Per-body style bitflag indicating the entire body is selected.
pub const BODY_FLAG_SELECTED: u32 = 1 << 0;
/// Per-body style bitflag indicating the body is hovered.
pub const BODY_FLAG_HOVERED: u32 = 1 << 1;
/// Per-body style bitflag indicating the body is a fastener (excluded from section cuts when flag is set).
pub const BODY_FLAG_FASTENER: u32 = 1 << 2;
/// Per-body style bitflag indicating translucent X-ray rendering for this body.
pub const BODY_FLAG_XRAY: u32 = 1 << 3;
/// Per-body style bitflag indicating per-vertex FEA scalar contour shading is active for this body.
pub const BODY_FLAG_HAS_SCALARS: u32 = 1 << 4;

/// Sentinel value encoding `None` for body/face IDs inside `hover_select_ids`.
pub const NO_ENTITY_ID: u32 = u32::MAX;

/// Per-body GPU material and selection record stored in the shader storage buffer (`48` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuBodyStyle {
    /// Body base albedo and opacity `[r, g, b, opacity]`.
    pub base_color: [f32; 4],
    /// Packed metadata `[body_id, body_flags, diff_tag_and_aniso, pbr_packed_unorm16]`.
    pub meta: [u32; 4],
    /// Extended BSDF parameters `[ior, transmission, clearcoat, clearcoat_roughness]`.
    pub pbr_ext: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuBodyStyle>() == 48);
const _: () = assert!(std::mem::align_of::<GpuBodyStyle>() == 4);

impl GpuBodyStyle {
    /// Packs `(metallic, roughness)` into a `u32` compatible with WGSL `unpack2x16unorm`.
    #[inline]
    #[must_use]
    pub fn pack_pbr_u32(metallic: f32, roughness: f32) -> u32 {
        let m = (metallic.clamp(0.0, 1.0) * 65535.0).round() as u32;
        let r = (roughness.clamp(0.04, 1.0) * 65535.0).round() as u32;
        (m & 0xFFFF) | ((r & 0xFFFF) << 16)
    }

    /// Packs `(diff_tag, anisotropy)` into `meta[2]` with `diff_tag` in bits `0..16` and
    /// signed 16-bit quantized `anisotropy` in bits `16..32`.
    #[inline]
    #[must_use]
    pub fn pack_diff_and_aniso_u32(diff_tag: u32, anisotropy: f32) -> u32 {
        let a = if anisotropy.is_finite() {
            anisotropy.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let q = (a * 32767.0).round() as i32;
        let q_u16 = (q.clamp(-32767, 32767) as i16) as u16;
        (diff_tag & 0xFFFF) | (u32::from(q_u16) << 16)
    }

    /// Packs extended BSDF parameters `[ior, transmission, clearcoat, clearcoat_roughness]`.
    #[inline]
    #[must_use]
    pub fn pack_pbr_ext(
        ior: f32,
        transmission: f32,
        clearcoat: f32,
        clearcoat_roughness: f32,
    ) -> [f32; 4] {
        let safe_ior = if ior.is_finite() && ior > 1.0 {
            ior
        } else {
            1.5
        };
        let safe_trans = if transmission.is_finite() {
            transmission.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let safe_cc = if clearcoat.is_finite() {
            clearcoat.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let safe_ccr = if clearcoat_roughness.is_finite() {
            clearcoat_roughness.clamp(0.02, 1.0)
        } else {
            0.1
        };
        [safe_ior, safe_trans, safe_cc, safe_ccr]
    }
}

/// 64-byte uniform block for the soft ground-plane contact shadow pass.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GroundShadowUniforms {
    /// Scene AABB minimum `[min_x, min_y, min_z]` and `ground_z` plane height (`16` bytes).
    pub bounds_min_ground_z: [f32; 4],
    /// Scene AABB maximum `[max_x, max_y, max_z]` and `enabled` flag (`1.0` or `0.0`) (`16` bytes).
    pub bounds_max_enabled: [f32; 4],
    /// Normalized key light direction `[dx, dy, dz]` and max shadow darkness opacity (`16` bytes).
    pub key_dir_opacity: [f32; 4],
    /// RTE origin in world space `[ox, oy, oz, 0.0]` (`16` bytes).
    pub rte_origin_pad: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GroundShadowUniforms>() == 64);

impl GroundShadowUniforms {
    /// Builds [`GroundShadowUniforms`] from `scene` and `rte_origin`.
    #[must_use]
    pub fn from_scene_state(scene: &CadScene, rte_origin: [f64; 3]) -> Self {
        let key_dir = normalize_or([0.55, -0.45, 0.70], [0.0, 0.0, 1.0]);
        let Some((bmin, bmax)) = scene.bounding_box() else {
            return Self {
                bounds_min_ground_z: [0.0; 4],
                bounds_max_enabled: [0.0; 4],
                key_dir_opacity: [key_dir[0] as f32, key_dir[1] as f32, key_dir[2] as f32, 0.0],
                rte_origin_pad: [
                    rte_origin[0] as f32,
                    rte_origin[1] as f32,
                    rte_origin[2] as f32,
                    0.0,
                ],
            };
        };
        let enabled = if scene.enable_ground_shadow {
            1.0_f32
        } else {
            0.0_f32
        };
        Self {
            bounds_min_ground_z: [bmin[0] as f32, bmin[1] as f32, bmin[2] as f32, 0.0],
            bounds_max_enabled: [bmax[0] as f32, bmax[1] as f32, bmax[2] as f32, enabled],
            key_dir_opacity: [
                key_dir[0] as f32,
                key_dir[1] as f32,
                key_dir[2] as f32,
                0.62,
            ],
            rte_origin_pad: [
                rte_origin[0] as f32,
                rte_origin[1] as f32,
                rte_origin[2] as f32,
                0.0,
            ],
        }
    }
}

/// 32-byte uniform block for the screen-space ambient occlusion (SSAO) depth post-pass.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SsaoUniforms {
    /// `[1.0 / width, 1.0 / height, radius_px, strength]` (`16` bytes).
    pub texel_size_radius_strength: [f32; 4],
    /// `[depth_bias, depth_range, enabled_f32, 0.0]` (`16` bytes).
    pub bias_range_enabled_pad: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SsaoUniforms>() == 32);

impl SsaoUniforms {
    /// Builds [`SsaoUniforms`] for a viewport of `(width, height)` pixels.
    #[must_use]
    pub fn new(width: u32, height: u32, radius_px: f32, strength: f32, enabled: bool) -> Self {
        let inv_w = 1.0 / (width.max(1) as f32);
        let inv_h = 1.0 / (height.max(1) as f32);
        Self {
            texel_size_radius_strength: [
                inv_w,
                inv_h,
                radius_px.max(1.0),
                strength.clamp(0.0, 1.0),
            ],
            bias_range_enabled_pad: [1.5e-4, 0.045, if enabled { 1.0 } else { 0.0 }, 0.0],
        }
    }
}

/// 16-byte uniform block for 2D pixel-space GPU HUD overlays and scalar colorbar quads.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct OverlayUniforms {
    /// `[viewport_width_px, viewport_height_px, 0.0, 0.0]` (`16` bytes).
    pub viewport_size_pad: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<OverlayUniforms>() == 16);

impl OverlayUniforms {
    /// Builds [`OverlayUniforms`] for a viewport of `(width, height)` logical pixels.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            viewport_size_pad: [width.max(1) as f32, height.max(1) as f32, 0.0, 0.0],
        }
    }
}

/// Selected `(body_id, face_id)` pair uploaded to the multi-selection storage buffer (`8` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuSelectedFace {
    /// Owning body raw identifier.
    pub body_id: u32,
    /// Selected B-Rep face raw index.
    pub face_id: u32,
}

const _: () = assert!(std::mem::size_of::<GpuSelectedFace>() == 8);

/// 128-byte uniform block for the workplane-aligned infinite grid and RTE camera offset.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GridUniforms {
    /// Column-major inverse of the RTE view-projection matrix (`64` bytes).
    pub inv_view_proj: [[f32; 4]; 4],
    /// Camera eye offset relative to the RTE origin `[dx, dy, dz, minor_grid_step]` (`16` bytes).
    pub eye_offset_step: [f32; 4],
    /// RTE origin in world space `[ox, oy, oz, fade_radius]` (`16` bytes).
    pub rte_origin_fade: [f32; 4],
    /// Minor grid line sRGB RGBA color (`16` bytes).
    pub grid_minor_color: [f32; 4],
    /// Major grid line sRGB RGBA color (`16` bytes).
    pub grid_major_color: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GridUniforms>() == 128);

impl GridUniforms {
    /// Builds [`GridUniforms`] from `scene`, `rte_origin`, viewport `aspect`, and `theme`.
    #[must_use]
    pub fn from_scene_state(
        scene: &CadScene,
        rte_origin: [f64; 3],
        aspect: f64,
        theme: ThemeMode,
    ) -> Self {
        let palette = ThemePalette::for_mode(theme);
        let view_proj = scene.camera.view_proj_rte_f32(rte_origin, aspect);
        let inv_view_proj = invert_mat4_f32(view_proj).unwrap_or([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]);
        let eye_dx = scene.camera.eye[0] - rte_origin[0];
        let eye_dy = scene.camera.eye[1] - rte_origin[1];
        let eye_dz = scene.camera.eye[2] - rte_origin[2];
        let cam_dist = (scene.camera.eye[0] - scene.camera.target[0])
            .hypot(scene.camera.eye[1] - scene.camera.target[1])
            .hypot(scene.camera.eye[2] - scene.camera.target[2])
            .max(1.0);
        let raw_step = (cam_dist * 0.08).max(0.1);
        let exp = raw_step.log10().floor();
        let minor_step = 10.0_f64.powf(exp).clamp(0.1, 1000.0) as f32;
        let fade_radius = (cam_dist * 4.5).clamp(40.0, 50_000.0) as f32;

        Self {
            inv_view_proj,
            eye_offset_step: [eye_dx as f32, eye_dy as f32, eye_dz as f32, minor_step],
            rte_origin_fade: [
                rte_origin[0] as f32,
                rte_origin[1] as f32,
                rte_origin[2] as f32,
                fade_radius,
            ],
            grid_minor_color: palette.grid_minor,
            grid_major_color: palette.grid_major,
        }
    }
}

/// Inverts a column-major 4x4 matrix in `f64` precision and returns it as `[[f32; 4]; 4]`.
fn invert_mat4_f32(m: [[f32; 4]; 4]) -> Option<[[f32; 4]; 4]> {
    let mut a = [0.0_f64; 16];
    for col in 0..4 {
        for row in 0..4 {
            a[col * 4 + row] = f64::from(m[col][row]);
        }
    }
    let mut inv = [0.0_f64; 16];
    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15]
        + a[9] * a[7] * a[14]
        + a[13] * a[6] * a[11]
        - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15]
        - a[8] * a[7] * a[14]
        - a[12] * a[6] * a[11]
        + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15]
        + a[8] * a[7] * a[13]
        + a[12] * a[5] * a[11]
        - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14]
        - a[8] * a[6] * a[13]
        - a[12] * a[5] * a[10]
        + a[12] * a[6] * a[9];
    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15]
        - a[9] * a[3] * a[14]
        - a[13] * a[2] * a[11]
        + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15]
        + a[8] * a[3] * a[14]
        + a[12] * a[2] * a[11]
        - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15]
        - a[8] * a[3] * a[13]
        - a[12] * a[1] * a[11]
        + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14]
        + a[8] * a[2] * a[13]
        + a[12] * a[1] * a[10]
        - a[12] * a[2] * a[9];
    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15]
        + a[5] * a[3] * a[14]
        + a[13] * a[2] * a[7]
        - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15]
        - a[4] * a[3] * a[14]
        - a[12] * a[2] * a[7]
        + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15]
        + a[4] * a[3] * a[13]
        + a[12] * a[1] * a[7]
        - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14]
        - a[4] * a[2] * a[13]
        - a[12] * a[1] * a[6]
        + a[12] * a[2] * a[5];
    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11]
        - a[5] * a[3] * a[10]
        - a[9] * a[2] * a[7]
        + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11]
        + a[4] * a[3] * a[10]
        + a[8] * a[2] * a[7]
        - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11]
        - a[4] * a[3] * a[9]
        - a[8] * a[1] * a[7]
        + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10]
        + a[4] * a[2] * a[9]
        + a[8] * a[1] * a[6]
        - a[8] * a[2] * a[5];

    let det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    if !det.is_finite() || det.abs() < 1e-18 {
        return None;
    }
    let inv_det = 1.0 / det;
    let mut out = [[0.0_f32; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            out[col][row] = (inv[col * 4 + row] * inv_det) as f32;
        }
    }
    Some(out)
}

/// Exact 256-byte GPU uniform block uploaded once per frame/draw to WGSL shaders.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct FrameUniforms {
    /// Column-major camera-relative (RTE) view-projection matrix (64 bytes).
    pub view_proj: [[f32; 4]; 4],
    /// Up to 6 RTE section clipping planes `[nx, ny, nz, -dot(n, origin_rte)]` (96 bytes).
    pub section_planes: [[f32; 4]; 6],
    /// Key light direction `[dx, dy, dz]` and ambient intensity `w` (16 bytes).
    pub light_dir_ambient: [f32; 4],
    /// Base linear/sRGB surface color `[r, g, b, opacity]` (16 bytes).
    pub base_color: [f32; 4],
    /// Crease/wireframe stroke color `[r, g, b, alpha]` (16 bytes).
    pub wire_color: [f32; 4],
    /// Packed integer render parameters `[shading_mode, section_mask, flags, zebra_freq]` (16 bytes).
    pub render_params: [u32; 4],
    /// Active IDs `[hover_body, hover_face, selected_body, selected_face]` (`NO_ENTITY_ID` if none) (16 bytes).
    pub hover_select_ids: [u32; 4],
    /// Analysis vector `[pull_x, pull_y, pull_z, curvature_scale_or_min_draft_deg]` (16 bytes).
    pub analysis_vec: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<FrameUniforms>() == 256);

impl FrameUniforms {
    /// Packs a [`CadScene`] snapshot into a 256-byte [`FrameUniforms`] block using RTE `origin_shift`.
    pub fn from_scene_state(
        scene: &CadScene,
        origin_shift: [f64; 3],
        aspect: f64,
        base_color_override: Option<[f32; 4]>,
    ) -> Self {
        let palette = ThemePalette::for_mode(scene.theme);
        let view_proj = scene.camera.view_proj_rte_f32(origin_shift, aspect);
        let (section_planes, section_mask) = scene.section.pack_uniforms(origin_shift);

        let key_dir = normalize_or([0.55, -0.45, 0.70], [0.0, 0.0, 1.0]);
        let ambient = match scene.theme {
            ThemeMode::Dark => 0.24_f32,
            ThemeMode::Light => 0.30_f32,
        };
        let light_dir_ambient = [
            key_dir[0] as f32,
            key_dir[1] as f32,
            key_dir[2] as f32,
            ambient,
        ];

        let base_color = base_color_override.unwrap_or_else(|| {
            scene
                .bodies
                .values()
                .find(|b| b.visible)
                .map_or([0.76, 0.78, 0.81, 1.0], |b| {
                    [
                        b.material.base_rgb[0],
                        b.material.base_rgb[1],
                        b.material.base_rgb[2],
                        b.material.opacity,
                    ]
                })
        });

        let wire_color = palette.crease;
        let shading_u32 = match scene.shading {
            ShadingMode::ShadedWithEdges => 0,
            ShadingMode::Wireframe => 1,
            ShadingMode::HiddenLine => 2,
            ShadingMode::Zebra => 3,
            ShadingMode::Curvature => 4,
            ShadingMode::DraftAngle => 5,
            ShadingMode::RealisticPbr => 6,
        };

        let mut flags = 0_u32;
        if scene.theme == ThemeMode::Light {
            flags |= FLAG_LIGHT_THEME;
        }
        if scene.selection.xray_selected {
            flags |= FLAG_XRAY_SELECTED;
        }
        if scene.section.show_caps {
            flags |= FLAG_SHOW_CAPS;
        }
        if scene.section.hatch_caps {
            flags |= FLAG_HATCH_CAPS;
        }
        if scene.section.exclude_fasteners {
            flags |= FLAG_EXCLUDE_FASTENERS;
        }
        if scene.enable_ssao {
            flags |= FLAG_ENABLE_SSAO;
        }
        if scene.enable_ground_shadow {
            flags |= FLAG_ENABLE_GROUND_SHADOW;
        }
        let hdri_u32 = match scene.hdri_env {
            HdriEnvironment::StudioSoftbox => 0_u32,
            HdriEnvironment::Warehouse => 1_u32,
            HdriEnvironment::OvercastOutdoor => 2_u32,
            HdriEnvironment::HighContrastLab => 3_u32,
        };
        flags |= (hdri_u32 & 0x3) << FLAG_HDRI_ENV_SHIFT;
        if scene.fea_post.plot_mode == FeaPlotMode::FactorOfSafety {
            flags |= FLAG_FEA_FOS_MODE;
        }

        let hover_body = scene
            .hover
            .body_id
            .map_or(NO_ENTITY_ID, |b| u32::try_from(b.0).unwrap_or(NO_ENTITY_ID));
        let hover_face = scene.hover.face_id.map_or(NO_ENTITY_ID, |f| f.index());
        let (selected_body, selected_face) =
            if let Some(&(b, f)) = scene.selection.selected_faces.iter().next() {
                let bid = u32::try_from(b.0).unwrap_or(NO_ENTITY_ID);
                let fid = if scene.selection.selected_bodies.contains(&b) {
                    NO_ENTITY_ID
                } else {
                    f.index()
                };
                (bid, fid)
            } else if let Some(&b) = scene.selection.selected_bodies.iter().next() {
                (u32::try_from(b.0).unwrap_or(NO_ENTITY_ID), NO_ENTITY_ID)
            } else {
                (NO_ENTITY_ID, NO_ENTITY_ID)
            };

        let pull = normalize_or(scene.effective_pull_direction(), [0.0, 0.0, 1.0]);
        let analysis_w = if scene.shading == ShadingMode::DraftAngle {
            scene.min_draft_deg
        } else {
            scene.curvature_scale as f32
        };
        let analysis_vec = [pull[0] as f32, pull[1] as f32, pull[2] as f32, analysis_w];

        Self {
            view_proj,
            section_planes,
            light_dir_ambient,
            base_color,
            wire_color,
            render_params: [shading_u32, section_mask, flags, scene.zebra_freq.max(1)],
            hover_select_ids: [hover_body, hover_face, selected_body, selected_face],
            analysis_vec,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::section::SectionPlane;

    #[test]
    fn frame_uniforms_size_alignment_and_bytemuck_bytes() -> Result<(), crate::error::ViewError> {
        assert_eq!(std::mem::size_of::<FrameUniforms>(), 256);
        assert_eq!(std::mem::align_of::<FrameUniforms>(), 4);

        let mut scene = CadScene::new();
        scene
            .section
            .planes
            .push(SectionPlane::new([10.0, 0.0, 0.0], [1.0, 0.0, 0.0])?);

        let origin_shift = scene.camera.eye;
        let uniforms = FrameUniforms::from_scene_state(&scene, origin_shift, 16.0 / 9.0, None);
        let bytes = bytemuck::bytes_of(&uniforms);
        assert_eq!(bytes.len(), 256);
        assert_eq!(uniforms.render_params[1], 1);
        assert_eq!(uniforms.hover_select_ids, [NO_ENTITY_ID; 4]);
        Ok(())
    }

    #[test]
    fn gpu_body_style_size_alignment_and_bsdf_packing() {
        assert_eq!(std::mem::size_of::<GpuBodyStyle>(), 48);
        assert_eq!(std::mem::align_of::<GpuBodyStyle>(), 4);

        let diff_aniso = GpuBodyStyle::pack_diff_and_aniso_u32(2, -0.75);
        assert_eq!(diff_aniso & 0xFFFF, 2);
        let raw_aniso = ((diff_aniso >> 16) & 0xFFFF) as u16 as i16;
        let unpacked_aniso = f32::from(raw_aniso) / 32767.0;
        assert!((unpacked_aniso + 0.75).abs() < 1e-3);

        let ext = GpuBodyStyle::pack_pbr_ext(1.52, 0.95, 0.85, 0.04);
        assert!((ext[0] - 1.52).abs() < 1e-6);
        assert!((ext[1] - 0.95).abs() < 1e-6);
        assert!((ext[2] - 0.85).abs() < 1e-6);
        assert!((ext[3] - 0.04).abs() < 1e-6);

        let style = GpuBodyStyle {
            base_color: [0.2, 0.4, 0.8, 1.0],
            meta: [
                7,
                BODY_FLAG_SELECTED,
                diff_aniso,
                GpuBodyStyle::pack_pbr_u32(0.8, 0.25),
            ],
            pbr_ext: ext,
        };
        assert_eq!(bytemuck::bytes_of(&style).len(), 48);
    }
}
