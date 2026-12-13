//! Part B verification scenes B01 through B04: startup, zen mode, palette tooltip, and shading/navigation.

use calibr::model::BodyId;
use calibr::view::{CadScene, NavPreset, ShadingMode, ThemeMode};

use super::ShotSpec;
use super::common::bracket_state;
use crate::components::icons::CadIcon;
use crate::error::AppError;
use crate::state::StudioState;

pub(super) fn shot_b01_startup(
    theme: ThemeMode,
    id: &'static str,
    filename: &'static str,
) -> Result<ShotSpec, AppError> {
    let mut scene = CadScene::new();
    scene.theme = theme;
    let state = StudioState {
        doc_title: "Calibr Home".to_string(),
        theme,
        left_dock_open: false,
        startup_modal: true,
        sketch_dof_label: "No Active Model".to_string(),
        scene,
        ..StudioState::default()
    };
    Ok(ShotSpec {
        id,
        part: "B",
        theme,
        filename,
        description: "Empty startup hub and calibr new document template modal",
        state,
    })
}

pub(super) fn shot_b02_zen_mode() -> Result<ShotSpec, AppError> {
    let mut state = bracket_state(ThemeMode::Dark, true)?;
    state.selection_label = "Zen Canvas ≥ 90%".to_string();
    Ok(ShotSpec {
        id: "B02_zen_mode",
        part: "B",
        theme: ThemeMode::Dark,
        filename: "verify/B02_zen_mode.png",
        description: "Tab Zen mode collapsing docks and secondary ribbon so viewport exceeds 90% area",
        state,
    })
}

pub(super) fn shot_b03_palette_tooltip(
    theme: ThemeMode,
    id: &'static str,
    filename: &'static str,
) -> Result<ShotSpec, AppError> {
    let mut state = bracket_state(theme, false)?;
    state.active_tool = Some(CadIcon::Fillet);
    state.command_palette = Some((
        "fil".to_string(),
        vec![
            ("Fillet Edge".to_string(), "F".to_string(), CadIcon::Fillet),
            (
                "Sketch Fillet Corner".to_string(),
                "Shift+F".to_string(),
                CadIcon::Fillet2d,
            ),
            (
                "Filter Feature Tree".to_string(),
                "Ctrl+Shift+F".to_string(),
                CadIcon::Search,
            ),
            (
                "Fill Boundary".to_string(),
                "Alt+F".to_string(),
                CadIcon::Heal,
            ),
            (
                "Chamfer Asymmetric Edge".to_string(),
                "K".to_string(),
                CadIcon::Chamfer,
            ),
        ],
    ));
    state.tooltip = Some((
        CadIcon::Fillet,
        CadIcon::Fillet.label().to_string(),
        CadIcon::Fillet.shortcut().to_string(),
        CadIcon::Fillet.description().to_string(),
    ));

    Ok(ShotSpec {
        id,
        part: "B",
        theme,
        filename,
        description: "Ctrl+K fuzzy Command Palette and 250 ms rich hover tooltip overlay",
        state,
    })
}

pub(super) fn shot_b04_shading_nav() -> Result<ShotSpec, AppError> {
    let mut state = bracket_state(ThemeMode::Dark, false)?;
    state.scene.shading = ShadingMode::HiddenLine;
    state.active_mode_pill_open = false;
    state.open_popover_id = Some("hud.shading".to_owned());
    state.nav_menu_open = true;
    state.viewcube_hovered = true;
    state.nav_preset = NavPreset::ClassicCad;
    state.scene.hover.body_id = Some(BodyId(1));
    state.selection_label = "Hover: Machined Bracket".to_string();
    Ok(ShotSpec {
        id: "B04_shading_nav",
        part: "B",
        theme: ThemeMode::Dark,
        filename: "verify/B04_shading_nav.png",
        description: "HiddenLine shading mode with open mode dropdown, ViewCube hover halo, and NavPreset menu",
        state,
    })
}
