//! Exact 256-byte GPU frame uniform buffer matching the WGSL CAD shader layout.

use bytemuck::{Pod, Zeroable};

use crate::camera::normalize_or;
use crate::scene::{CadScene, ShadingMode};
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

/// Sentinel value encoding `None` for body/face IDs inside `hover_select_ids`.
pub const NO_ENTITY_ID: u32 = u32::MAX;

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
    /// Analysis vector `[draft_pull_x, draft_pull_y, draft_pull_z, curvature_scale]` (16 bytes).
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

        let pull = normalize_or(scene.draft_pull_dir, [0.0, 0.0, 1.0]);
        let analysis_vec = [
            pull[0] as f32,
            pull[1] as f32,
            pull[2] as f32,
            scene.curvature_scale as f32,
        ];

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
}
