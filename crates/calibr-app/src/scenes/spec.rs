//! Declarative shot specification type and the ordered registry of all showcase and verification scenes.

use calibr::view::ThemeMode;

use super::assistant_hub::{
    shot_a18_dark_assistant_chat, shot_a19_dark_assistant_settings, shot_a20_light_start_hub,
};
use super::drawing::shot_a11_light_drawing;
use super::hardware::shot_a10_dark_assembly;
use super::maker_mold::{
    shot_a14_light_maker, shot_a15_dark_realistic_pbr, shot_a16_dark_mold_draft,
    shot_a17_dark_class_a_zebra,
};
use super::sheet_fea::{shot_a12_dark_sheet_metal, shot_a13_dark_sim_fea};
use super::showcase_a1::{
    shot_a01_dark_bracket, shot_a02_light_housing, shot_a03_light_sketch, shot_a04_dark_cst_diff,
    shot_a05_dark_step_heal,
};
use super::showcase_a2::{
    shot_a06_dark_direct_edit, shot_a07_light_configs, shot_a08_dark_zebra,
    shot_a09_dark_section_measure,
};
use super::verify_export::{
    shot_b16_export_modal, shot_b17_contrast_matrix, shot_b18_check_store_drawer,
};
use super::verify_features::{
    shot_b08_extrude_revolve_inspector, shot_b09_hole_chamfer, shot_b10_multibody_patterns,
    shot_b11_rollback_cascade, shot_b12_released_lock, shot_b13_ptn_delete_error,
    shot_b14_param_cycle_error,
};
use super::verify_open_surface::shot_b15_open_surface_step;
use super::verify_sketch::{
    shot_b05_sketch_ops, shot_b06_sketch_conflicts, shot_b07_sketch_nurbs_holes,
};
use super::verify_ui::{
    shot_b01_startup, shot_b02_zen_mode, shot_b03_palette_tooltip, shot_b04_shading_nav,
};
use crate::error::AppError;
use crate::state::StudioState;

/// Declarative specification for one headless Studio showcase or verification screenshot.
#[derive(Debug, Clone)]
pub struct ShotSpec {
    /// Unique deterministic shot identifier (for example `"A01_dark_bracket"`).
    pub id: &'static str,
    /// Two-part collection classifier (`"A"` showcase or `"B"` verification).
    pub part: &'static str,
    /// Active Studio theme (`Dark` or `Light`).
    pub theme: ThemeMode,
    /// Output filename relative to the screenshot output root.
    pub filename: &'static str,
    /// Concise summary of the geometry and UI features exercised.
    pub description: &'static str,
    /// Complete declarative Studio state to composite.
    pub state: StudioState,
}

/// Builds all 38 Part A showcase and Part B verification [`ShotSpec`] scenes from live CAD data.
pub fn all_shots() -> Result<Vec<ShotSpec>, AppError> {
    Ok(vec![
        shot_a01_dark_bracket()?,
        shot_a02_light_housing()?,
        shot_a03_light_sketch()?,
        shot_a04_dark_cst_diff()?,
        shot_a05_dark_step_heal()?,
        shot_a06_dark_direct_edit()?,
        shot_a07_light_configs()?,
        shot_a08_dark_zebra()?,
        shot_a09_dark_section_measure()?,
        shot_a10_dark_assembly()?,
        shot_a11_light_drawing()?,
        shot_a12_dark_sheet_metal()?,
        shot_a13_dark_sim_fea()?,
        shot_a14_light_maker()?,
        shot_a15_dark_realistic_pbr()?,
        shot_a16_dark_mold_draft()?,
        shot_a17_dark_class_a_zebra()?,
        shot_a18_dark_assistant_chat()?,
        shot_a19_dark_assistant_settings()?,
        shot_a20_light_start_hub()?,
        shot_b01_startup(
            ThemeMode::Dark,
            "B01_startup_dark",
            "verify/B01_startup_dark.png",
        )?,
        shot_b01_startup(
            ThemeMode::Light,
            "B01_startup_light",
            "verify/B01_startup_light.png",
        )?,
        shot_b02_zen_mode()?,
        shot_b03_palette_tooltip(
            ThemeMode::Dark,
            "B03_palette_tooltip_dark",
            "verify/B03_palette_tooltip_dark.png",
        )?,
        shot_b03_palette_tooltip(
            ThemeMode::Light,
            "B03_palette_tooltip_light",
            "verify/B03_palette_tooltip_light.png",
        )?,
        shot_b04_shading_nav()?,
        shot_b05_sketch_ops()?,
        shot_b06_sketch_conflicts()?,
        shot_b07_sketch_nurbs_holes()?,
        shot_b08_extrude_revolve_inspector()?,
        shot_b09_hole_chamfer()?,
        shot_b10_multibody_patterns()?,
        shot_b11_rollback_cascade()?,
        shot_b12_released_lock()?,
        shot_b13_ptn_delete_error()?,
        shot_b14_param_cycle_error()?,
        shot_b15_open_surface_step()?,
        shot_b16_export_modal()?,
        shot_b17_contrast_matrix(
            ThemeMode::Dark,
            "B17_contrast_matrix_dark",
            "verify/B17_contrast_matrix_dark.png",
        )?,
        shot_b17_contrast_matrix(
            ThemeMode::Light,
            "B17_contrast_matrix_light",
            "verify/B17_contrast_matrix_light.png",
        )?,
        shot_b18_check_store_drawer()?,
    ])
}

/// Returns the default parametric CAD workbench state mounted by [`crate::RootApp`].
#[must_use]
pub fn default_launch_state() -> StudioState {
    shot_a01_dark_bracket()
        .map(|shot| shot.state)
        .unwrap_or_default()
}
