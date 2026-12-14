//! Scene registry and rendering tests.

use std::collections::BTreeSet;

use super::all_shots;
use super::showcase_a1::{shot_a01_dark_bracket, shot_a02_light_housing};
use crate::error::AppError;
use crate::screenshots::render_state_png;
use crate::state::compute_layout;

#[test]
fn all_41_shots_build_with_unique_nonempty_ids() -> Result<(), AppError> {
    let shots = all_shots()?;
    assert_eq!(shots.len(), 41);

    let mut seen = BTreeSet::new();
    for s in &shots {
        assert!(!s.id.is_empty());
        assert!(!s.filename.is_empty());
        assert!(seen.insert(s.id));
    }

    for id in [
        "A01_dark_bracket",
        "A18_dark_assistant_chat",
        "A19_dark_assistant_settings",
    ] {
        let shot = shots
            .iter()
            .find(|s| s.id == id)
            .ok_or_else(|| AppError::Render(format!("missing {id}")))?;
        let m_compact = compute_layout(&shot.state, 1440, 900);
        assert!(m_compact.viewport_area_ratio >= 0.62);
        assert_eq!(m_compact.right_inspector_px, 0);
        assert!(m_compact.top_bar_px <= 112);

        let m_desktop = compute_layout(&shot.state, 2560, 1440);
        assert!(m_desktop.viewport_area_ratio >= 0.72);
        assert_eq!(m_desktop.right_inspector_px, 0);
        assert!(m_desktop.top_bar_px <= 112);
    }

    let b02 = shots
        .iter()
        .find(|s| s.id == "B02_zen_mode")
        .ok_or_else(|| AppError::Render("missing B02_zen_mode".to_string()))?;
    let m_b02 = compute_layout(&b02.state, 1440, 900);
    assert!(m_b02.viewport_area_ratio >= 0.94);
    Ok(())
}

#[test]
fn a01_and_a02_render_valid_pngs() -> Result<(), AppError> {
    let a01 = shot_a01_dark_bracket()?;
    let (png1, _) = render_state_png(&a01.state, 640, 400)?;
    assert!(compute_layout(&a01.state, 1440, 900).viewport_area_ratio >= 0.62);
    assert!(compute_layout(&a01.state, 2560, 1440).viewport_area_ratio >= 0.72);
    assert!(png1.starts_with(b"\x89PNG\r\n\x1a\n"));

    let a02 = shot_a02_light_housing()?;
    let (png2, _) = render_state_png(&a02.state, 640, 400)?;
    assert!(compute_layout(&a02.state, 1440, 900).viewport_area_ratio >= 0.62);
    assert!(compute_layout(&a02.state, 2560, 1440).viewport_area_ratio >= 0.72);
    assert!(png2.starts_with(b"\x89PNG\r\n\x1a\n"));
    Ok(())
}
