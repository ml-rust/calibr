use super::assembly_drawing::parse_drawing_scale_expr;
use super::collectors::strip_matching_unit_suffix;
use crate::state::StudioState;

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
