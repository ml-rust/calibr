use calibr_axp::StudioAction;

use super::assembly_drawing::parse_drawing_scale_expr;
use super::collectors::strip_matching_unit_suffix;
use crate::error::AppError;
use crate::state::{InspectorPanel, StudioState, WorkspaceMode, compute_layout};
use crate::studio_renderer::PersistentStudioRenderer;

#[test]
fn strip_matching_unit_suffix_removes_trailing_badge_unit_only() {
    assert_eq!(strip_matching_unit_suffix("20.0 mm", "mm"), "20.0");
    assert_eq!(strip_matching_unit_suffix("10mm", "mm"), "10");
    assert_eq!(strip_matching_unit_suffix("360.0 deg", "deg"), "360.0");
    assert_eq!(
        strip_matching_unit_suffix("width * 0.5", "mm"),
        "width * 0.5"
    );
    assert_eq!(strip_matching_unit_suffix("20 in", "mm"), "20 in");
    assert_eq!(strip_matching_unit_suffix("through", "mm"), "through");
}

#[test]
fn parse_drawing_scale_expr_supports_ratios_expressions_and_rejects_invalid() {
    let app = StudioState::blank();
    assert_eq!(parse_drawing_scale_expr(&app, "1:2"), Some(0.5));
    assert_eq!(parse_drawing_scale_expr(&app, "2:1"), Some(2.0));
    assert_eq!(parse_drawing_scale_expr(&app, "1/2"), Some(0.5));
    assert_eq!(parse_drawing_scale_expr(&app, "0.25"), Some(0.25));
    assert_eq!(parse_drawing_scale_expr(&app, "0"), None);
    assert_eq!(parse_drawing_scale_expr(&app, "-1"), None);
    assert_eq!(parse_drawing_scale_expr(&app, "1:0"), None);
    assert_eq!(parse_drawing_scale_expr(&app, "10 mm"), None);
    assert_eq!(parse_drawing_scale_expr(&app, "1:2:3"), None);
}

#[test]
fn contextual_body_and_sketch_inspectors_wire_and_preserve_idle_hidden() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;

    // Idle state stays hidden when nothing is selected.
    assert!(!InspectorPanel::Hidden.is_docked());
    assert!(!state.has_docked_inspector());
    assert_eq!(compute_layout(&state, 1280, 720).right_inspector_px, 0);
    let idle_renderer =
        PersistentStudioRenderer::new(&state, 1280, 720, 1.0).map_err(AppError::Render)?;
    assert!(
        idle_renderer
            .element_rect_physical("inspector.close")
            .is_none()
    );

    // Selecting a body in Part mode docks the flat Body inspector.
    let body_id = state
        .bodies
        .first()
        .map(|b| b.id)
        .ok_or_else(|| AppError::Render("missing evaluated body".to_owned()))?;
    state.select_body(body_id, false)?;
    assert_eq!(state.workspace, WorkspaceMode::Part);
    assert!(!InspectorPanel::Hidden.is_docked());
    assert!(state.has_docked_inspector());
    assert!(compute_layout(&state, 1280, 720).right_inspector_px > 0);
    let body_renderer =
        PersistentStudioRenderer::new(&state, 1280, 720, 1.0).map_err(AppError::Render)?;
    assert!(
        body_renderer
            .element_rect_physical("inspector.close")
            .is_some()
    );
    assert!(
        body_renderer
            .element_rect_physical("body.material")
            .is_some()
    );
    assert!(
        body_renderer
            .element_rect_physical("body.visibility")
            .is_some()
    );

    // Closing the inspector hides it until selection or mode changes.
    let close_res = state.dispatch_human_action(&StudioAction::InspectorClose)?;
    assert_eq!(close_res.data["inspector_open"], serde_json::json!(false));
    assert!(!state.has_docked_inspector());
    assert_eq!(compute_layout(&state, 1280, 720).right_inspector_px, 0);

    // Entering an active sketch session docks the flat Sketch inspector.
    state.enter_sketch_session();
    state.sketch_start(Some("xy"), None)?;
    assert!(state.in_sketch_session());
    assert!(state.has_docked_inspector());
    assert_eq!(state.active_sketch_title(), "Sketch 1");
    let sketch_renderer =
        PersistentStudioRenderer::new(&state, 1280, 720, 1.0).map_err(AppError::Render)?;
    assert!(
        sketch_renderer
            .element_rect_physical("inspector.close")
            .is_some()
    );
    assert!(
        sketch_renderer
            .element_rect_physical("sketch.inspector.plane")
            .is_some()
    );
    assert!(
        sketch_renderer
            .element_rect_physical("sketch.inspector.geometry")
            .is_some()
    );

    // Specialized panels inside Sketch (e.g. ErrorDetail) retain precedence over Sketch inspector.
    state.inspector = InspectorPanel::ErrorDetail {
        title: "Sketch Conflict".to_owned(),
        code: "SKETCH_CONFLICT".to_owned(),
        detail: "Over-constrained".to_owned(),
        hint: "Remove redundant constraint".to_owned(),
    };
    let err_renderer =
        PersistentStudioRenderer::new(&state, 1280, 720, 1.0).map_err(AppError::Render)?;
    assert!(
        err_renderer
            .element_rect_physical("sketch.inspector.plane")
            .is_none()
    );
    Ok(())
}
