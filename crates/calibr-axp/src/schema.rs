//! Strict JSON Schemas and runtime parameter validation for `calibr-axp` capabilities.

use std::collections::BTreeMap;

use axp_core::Error as AxpError;
use serde_json::{Value, json};

fn branch(
    action: &str,
    description: &str,
    extra_props: serde_json::Map<String, Value>,
    extra_required: &[&str],
) -> Value {
    let mut props = serde_json::Map::new();
    props.insert(
        "action".to_owned(),
        json!({ "type": "string", "enum": [action] }),
    );
    for (k, v) in extra_props {
        props.insert(k, v);
    }

    let mut required = Vec::with_capacity(1 + extra_required.len());
    required.push(Value::String("action".to_owned()));
    for req in extra_required {
        required.push(Value::String((*req).to_owned()));
    }

    json!({
        "type": "object",
        "description": description,
        "properties": Value::Object(props),
        "required": required,
        "additionalProperties": false
    })
}

fn props(pairs: &[(&str, Value)]) -> serde_json::Map<String, Value> {
    let mut map = serde_json::Map::new();
    for (k, v) in pairs {
        map.insert((*k).to_owned(), v.clone());
    }
    map
}

fn vec2_schema() -> Value {
    json!({
        "type": "array",
        "items": { "type": "number" },
        "minItems": 2,
        "maxItems": 2
    })
}

fn vec3_schema() -> Value {
    json!({
        "type": "array",
        "items": { "type": "number" },
        "minItems": 3,
        "maxItems": 3
    })
}

fn nullable_vec3_schema() -> Value {
    json!({
        "type": ["array", "null"],
        "items": { "type": "number" },
        "minItems": 3,
        "maxItems": 3
    })
}

fn nullable_bool3_schema() -> Value {
    json!({
        "type": ["array", "null"],
        "items": { "type": "boolean" },
        "minItems": 3,
        "maxItems": 3
    })
}

fn sketch_point_ref_schema() -> Value {
    json!({
        "type": ["object", "null"],
        "properties": {
            "segment_id": { "type": ["integer", "null"], "minimum": 0 },
            "point_id": { "type": ["integer", "null"], "minimum": 0 },
            "handle": { "type": ["string", "null"], "enum": ["start", "end", "center"] }
        },
        "additionalProperties": false
    })
}

fn expr_or_num_schema() -> Value {
    json!({ "type": ["string", "number"] })
}

/// Returns the strict 149-variant `oneOf` JSON Schema for `calibr.ui.action`.
#[must_use]
pub(crate) fn studio_action_input_schema() -> Value {
    let branches = vec![
        branch(
            "workspace_set",
            "Switch active workbench tab.",
            props(&[(
                "workspace",
                json!({
                    "type": "string",
                    "enum": ["part", "surface", "sketch", "assembly", "drawing", "sheetmetal", "sim", "cam", "motion", "inspect", "render"]
                }),
            )]),
            &["workspace"],
        ),
        branch(
            "profile_set",
            "Switch active workflow profile.",
            props(&[(
                "profile",
                json!({
                    "type": "string",
                    "enum": ["mcad", "direct", "maker", "drafting2d", "simcam", "viz"]
                }),
            )]),
            &["profile"],
        ),
        branch(
            "profile_cycle",
            "Cycle to next workflow profile.",
            props(&[]),
            &[],
        ),
        branch(
            "config_cycle",
            "Cycle to next active FamilyTable configuration.",
            props(&[]),
            &[],
        ),
        branch(
            "tool_invoke",
            "Invoke Row 2 toolbar button by label.",
            props(&[("label", json!({ "type": "string" }))]),
            &["label"],
        ),
        branch(
            "sketch_enter_tool",
            "Enter interactive 2D sketch draw tool.",
            props(&[(
                "tool",
                json!({
                    "type": "string",
                    "enum": ["line", "rect", "circle", "arc", "spline"]
                }),
            )]),
            &["tool"],
        ),
        branch(
            "sketch_draw_line",
            "Draw 2D line segment in active sketch plane (mm).",
            props(&[("start", vec2_schema()), ("end", vec2_schema())]),
            &["start", "end"],
        ),
        branch(
            "sketch_draw_rect",
            "Draw closed 2D rectangle between corners (mm).",
            props(&[("min", vec2_schema()), ("max", vec2_schema())]),
            &["min", "max"],
        ),
        branch(
            "sketch_draw_circle",
            "Draw 2D circle in active sketch plane (mm).",
            props(&[
                ("center", vec2_schema()),
                ("radius", json!({ "type": "number", "exclusiveMinimum": 0 })),
            ]),
            &["center", "radius"],
        ),
        branch(
            "sketch_draw_arc",
            "Draw 2D circular arc in active sketch plane.",
            props(&[
                ("center", vec2_schema()),
                ("radius", json!({ "type": "number", "exclusiveMinimum": 0 })),
                ("start_angle", json!({ "type": "number" })),
                ("sweep_angle", json!({ "type": "number" })),
            ]),
            &["center", "radius", "start_angle", "sweep_angle"],
        ),
        branch(
            "sketch_cancel",
            "Cancel active sketch draw stroke or exit sketch tool.",
            props(&[]),
            &[],
        ),
        branch(
            "feature_builder_open",
            "Open right-inspector Feature Builder for kind.",
            props(&[(
                "kind",
                json!({
                    "type": "string",
                    "enum": ["extrude", "cut", "revolve", "hole", "fillet", "chamfer", "shell", "draft"]
                }),
            )]),
            &["kind"],
        ),
        branch(
            "feature_builder_set_param",
            "Update one parameter on open Feature Builder.",
            props(&[
                (
                    "key",
                    json!({
                        "type": "string",
                        "enum": ["primary", "secondary", "tertiary", "symmetric", "through_all", "edge_mode"]
                    }),
                ),
                ("value", json!({ "type": "string" })),
            ]),
            &["key", "value"],
        ),
        branch(
            "feature_builder_apply",
            "Commit open Feature Builder to live CST document.",
            props(&[]),
            &[],
        ),
        branch(
            "feature_builder_close",
            "Close open Feature Builder without mutating document.",
            props(&[]),
            &[],
        ),
        branch(
            "doc_new",
            "Create blank document for workspace and dismiss Start Hub.",
            props(&[(
                "workspace",
                json!({
                    "type": "string",
                    "enum": ["part", "surface", "sketch", "assembly", "drawing", "sheetmetal", "sim", "cam", "motion", "inspect", "render"]
                }),
            )]),
            &["workspace"],
        ),
        branch(
            "doc_open_sample",
            "Open curated Start Hub sample by sample_id.",
            props(&[("sample_id", json!({ "type": "string" }))]),
            &["sample_id"],
        ),
        branch(
            "doc_undo",
            "Revert most recent undoable document mutation.",
            props(&[]),
            &[],
        ),
        branch(
            "doc_redo",
            "Reapply most recently undone document mutation.",
            props(&[]),
            &[],
        ),
        branch(
            "doc_reset",
            "Reset active document to clean blank state.",
            props(&[]),
            &[],
        ),
        branch(
            "doc_apply_cst",
            "Replace and evaluate document from canonical .calibr CST source.",
            props(&[("cst_source", json!({ "type": "string" }))]),
            &["cst_source"],
        ),
        branch(
            "param_set",
            "Update or insert named parametric expression.",
            props(&[
                ("name", json!({ "type": "string" })),
                ("value", json!({ "type": "string" })),
            ]),
            &["name", "value"],
        ),
        branch(
            "view_standard",
            "Snap 3D viewport camera to standard view.",
            props(&[(
                "view",
                json!({
                    "type": "string",
                    "enum": ["front", "back", "left", "right", "top", "bottom", "iso"]
                }),
            )]),
            &["view"],
        ),
        branch(
            "view_fit",
            "Fit all visible 3D bodies in viewport frame.",
            props(&[]),
            &[],
        ),
        branch(
            "view_shading",
            "Switch 3D viewport shading mode.",
            props(&[("mode", json!({ "type": "string" }))]),
            &["mode"],
        ),
        branch(
            "view_projection_toggle",
            "Toggle Perspective / Orthographic camera projection.",
            props(&[]),
            &[],
        ),
        branch(
            "view_camera",
            "Position 3D viewport camera at eye looking toward target (mm).",
            props(&[("eye", vec3_schema()), ("target", vec3_schema())]),
            &["eye", "target"],
        ),
        branch(
            "hub_open",
            "Open Start / Home Hub overlay.",
            props(&[]),
            &[],
        ),
        branch(
            "hub_dismiss",
            "Dismiss Start / Home Hub overlay.",
            props(&[]),
            &[],
        ),
        branch(
            "theme_toggle",
            "Toggle Dark / Light UI and viewport theme.",
            props(&[]),
            &[],
        ),
        branch("zen_toggle", "Toggle Zen mode.", props(&[]), &[]),
        branch(
            "copilot_toggle",
            "Toggle floating AI Assistant popup.",
            props(&[]),
            &[],
        ),
        branch(
            "palette_toggle",
            "Toggle Ctrl+K command palette overlay.",
            props(&[]),
            &[],
        ),
        branch(
            "inspector_close",
            "Close open contextual right inspector panel.",
            props(&[]),
            &[],
        ),
        branch(
            "drafting_command",
            "Execute 2D drafting or 3D CLI command string.",
            props(&[("command", json!({ "type": "string" }))]),
            &["command"],
        ),
        branch(
            "sidebar_select_feature",
            "Select feature row in Left Sidebar by feature_id.",
            props(&[("feature_id", json!({ "type": "integer", "minimum": 0 }))]),
            &["feature_id"],
        ),
        branch(
            "sidebar_toggle_body_visibility",
            "Toggle viewport visibility of body row by body_id.",
            props(&[("body_id", json!({ "type": "integer", "minimum": 0 }))]),
            &["body_id"],
        ),
        branch(
            "sidebar_set_rollback",
            "Move feature rollback cursor to feature_id or clear when null.",
            props(&[(
                "feature_id",
                json!({ "type": ["integer", "null"], "minimum": 0 }),
            )]),
            &[],
        ),
        branch(
            "sidebar_rename_feature",
            "Rename a feature in the Left Sidebar feature tree.",
            props(&[
                ("feature_id", json!({ "type": "integer", "minimum": 0 })),
                ("name", json!({ "type": "string" })),
            ]),
            &["feature_id", "name"],
        ),
        branch(
            "sidebar_set_feature_suppressed",
            "Suppress or unsuppress a feature by feature_id.",
            props(&[
                ("feature_id", json!({ "type": "integer", "minimum": 0 })),
                ("suppressed", json!({ "type": "boolean" })),
                ("cascade", json!({ "type": "boolean" })),
            ]),
            &["feature_id", "suppressed"],
        ),
        branch(
            "sidebar_move_feature_before",
            "Move feature_id before before_feature_id or to the end when null.",
            props(&[
                ("feature_id", json!({ "type": "integer", "minimum": 0 })),
                (
                    "before_feature_id",
                    json!({ "type": ["integer", "null"], "minimum": 0 }),
                ),
            ]),
            &["feature_id"],
        ),
        branch(
            "sidebar_suppress_blocked_dependents",
            "Confirm suppressing the blocked feature and its active dependents.",
            props(&[]),
            &[],
        ),
        branch(
            "sidebar_toggle_feature_expanded",
            "Toggle expanded state of feature row by feature_id.",
            props(&[("feature_id", json!({ "type": "integer", "minimum": 0 }))]),
            &["feature_id"],
        ),
        branch(
            "sidebar_toggle_body_expanded",
            "Toggle expanded state of body row by body_id.",
            props(&[("body_id", json!({ "type": "integer", "minimum": 0 }))]),
            &["body_id"],
        ),
        branch(
            "sidebar_isolate_body",
            "Isolate body by body_id or restore visibility when null.",
            props(&[(
                "body_id",
                json!({ "type": ["integer", "null"], "minimum": 0 }),
            )]),
            &[],
        ),
        branch(
            "sidebar_apply_config",
            "Apply named FamilyTable configuration from Left Sidebar.",
            props(&[("name", json!({ "type": "string" }))]),
            &["name"],
        ),
        branch(
            "sidebar_append_maker_shape",
            "Append Maker shape library primitive.",
            props(&[(
                "shape",
                json!({
                    "type": "string",
                    "enum": ["box", "cylinder", "sphere", "cone", "torus", "wedge", "prism", "text3d"]
                }),
            )]),
            &["shape"],
        ),
        branch(
            "sidebar_maker_toggle_hole",
            "Toggle active Maker body between Solid and Hole role.",
            props(&[]),
            &[],
        ),
        branch(
            "sidebar_maker_group",
            "Group current Maker selection via boolean union/difference.",
            props(&[]),
            &[],
        ),
        branch(
            "sidebar_maker_align",
            "Align current Maker selection along active alignment rule.",
            props(&[]),
            &[],
        ),
        branch(
            "sidebar_maker_drop_to_workplane",
            "Drop active Maker body onto Z = 0 workplane.",
            props(&[]),
            &[],
        ),
        branch(
            "status_toggle_osnap",
            "Toggle Object Snap (F3 OSNAP) in Status Bar.",
            props(&[]),
            &[],
        ),
        branch(
            "status_toggle_ortho",
            "Toggle Orthogonal Lock (F8 ORTHO) in Status Bar.",
            props(&[]),
            &[],
        ),
        branch(
            "status_cycle_nav_preset",
            "Cycle 3D viewport navigation preset in Status Bar.",
            props(&[]),
            &[],
        ),
        branch(
            "status_cycle_ui_zoom",
            "Cycle Studio UI zoom preset (90% -> 100% -> 110% -> 125%).",
            props(&[]),
            &[],
        ),
        branch(
            "ui_zoom_set",
            "Set Studio UI zoom percentage.",
            props(&[("percent", json!({ "type": "integer", "minimum": 0 }))]),
            &["percent"],
        ),
        branch(
            "palette_execute",
            "Execute Command Palette item by id or label.",
            props(&[("label", json!({ "type": "string" }))]),
            &["label"],
        ),
        branch(
            "paper_sheet_add",
            "Append and activate new 2D paper-space drawing sheet.",
            props(&[]),
            &[],
        ),
        branch(
            "paper_sheet_select",
            "Select 2D paper-space drawing sheet by zero-based index.",
            props(&[("index", json!({ "type": "integer", "minimum": 0 }))]),
            &["index"],
        ),
        branch(
            "export_execute",
            "Export current scene/document in format to path.",
            props(&[
                ("format", json!({ "type": "string" })),
                ("path", json!({ "type": "string" })),
            ]),
            &["format", "path"],
        ),
        branch(
            "tutorial_start",
            "Start interactive onboarding tutorial by tutorial_id.",
            props(&[("tutorial_id", json!({ "type": "string" }))]),
            &["tutorial_id"],
        ),
        branch(
            "tutorial_advance",
            "Advance active onboarding tutorial to next step.",
            props(&[]),
            &[],
        ),
        branch(
            "tutorial_dismiss",
            "Dismiss active onboarding tutorial HUD.",
            props(&[]),
            &[],
        ),
        branch(
            "tutorial_show_me",
            "Run the active onboarding tutorial step's Show Me demonstration action.",
            props(&[]),
            &[],
        ),
        branch(
            "assistant_set_tab",
            "Switch active Assistant drawer tab.",
            props(&[(
                "tab",
                json!({ "type": "string", "enum": ["chat", "playbooks", "settings"] }),
            )]),
            &["tab"],
        ),
        branch(
            "assistant_run_playbook",
            "Run deterministic Assistant playbook by slug or title.",
            props(&[("playbook", json!({ "type": "string" }))]),
            &["playbook"],
        ),
        branch(
            "assistant_new_thread",
            "Start fresh Assistant conversation thread.",
            props(&[]),
            &[],
        ),
        branch(
            "assistant_approve_pending_patch",
            "Approve and commit staged Assistant dry_run pending patch.",
            props(&[]),
            &[],
        ),
        branch(
            "assistant_discard_pending_patch",
            "Discard staged Assistant dry_run pending patch.",
            props(&[]),
            &[],
        ),
        branch(
            "assistant_repreview_pending_patch",
            "Re-preview staged Assistant dry_run pending patch as 3D ghost diff.",
            props(&[]),
            &[],
        ),
        branch(
            "direct_edit_apply",
            "Commit active Direct Edit operation.",
            props(&[]),
            &[],
        ),
        branch(
            "surface_knit_apply",
            "Knit open surface bodies into watertight solid.",
            props(&[(
                "tolerance_mm",
                json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
            )]),
            &[],
        ),
        branch(
            "surface_thicken_apply",
            "Thicken open surface bodies into solid.",
            props(&[(
                "thickness_mm",
                json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
            )]),
            &[],
        ),
        branch(
            "mold_set_pull_dir",
            "Set mold pull direction vector and recompute draft analysis.",
            props(&[("dir", vec3_schema())]),
            &["dir"],
        ),
        branch(
            "mold_set_min_draft_deg",
            "Set minimum mold draft angle (deg) and recompute draft analysis.",
            props(&[("deg", json!({ "type": "number" }))]),
            &["deg"],
        ),
        branch(
            "explode_auto",
            "Generate exploded assembly view and fit viewport.",
            props(&[]),
            &[],
        ),
        branch(
            "explode_collapse",
            "Collapse exploded assembly view to 0%.",
            props(&[]),
            &[],
        ),
        branch(
            "explode_set_factor",
            "Set exploded assembly view factor in [0.0, 1.0].",
            props(&[(
                "factor",
                json!({ "type": "number", "minimum": 0, "maximum": 1 }),
            )]),
            &["factor"],
        ),
        branch(
            "sim_apply_material",
            "Apply matlr material preset slug to FEA setup.",
            props(&[("slug", json!({ "type": "string" }))]),
            &["slug"],
        ),
        branch(
            "sim_generate_mesh",
            "Generate tetrahedral FEA mesh for active solid body.",
            props(&[]),
            &[],
        ),
        branch(
            "sim_run_fea",
            "Run structural FEA study synchronously on active model.",
            props(&[]),
            &[],
        ),
        branch(
            "design_study_refresh",
            "Refresh parametric design study variables from active document.",
            props(&[]),
            &[],
        ),
        branch(
            "design_study_run",
            "Run parametric design study synchronously.",
            props(&[]),
            &[],
        ),
        branch(
            "design_study_cancel",
            "Cancel in-flight async parametric design study.",
            props(&[]),
            &[],
        ),
        branch(
            "ergo_recompute",
            "Recompute ergonomic analysis and manikin overlay.",
            props(&[]),
            &[],
        ),
        branch(
            "ergo_set_posture",
            "Set ergonomic manikin posture and recompute ergonomics.",
            props(&[(
                "posture",
                json!({ "type": "string", "enum": ["standing", "seated"] }),
            )]),
            &["posture"],
        ),
        branch(
            "print_preflight_recompute",
            "Recompute 3D print pre-flight checks and overlays.",
            props(&[]),
            &[],
        ),
        branch(
            "print_preflight_clear_highlights",
            "Clear 3D print pre-flight highlight overlays.",
            props(&[]),
            &[],
        ),
        branch(
            "render_studio_set_quality",
            "Set Render Studio path-tracing quality preset.",
            props(&[(
                "preset",
                json!({ "type": "string", "enum": ["draft", "studio", "production"] }),
            )]),
            &["preset"],
        ),
        branch(
            "render_studio_run",
            "Run deterministic BVH path-trace render.",
            props(&[("output_path", json!({ "type": ["string", "null"] }))]),
            &[],
        ),
        branch(
            "render_studio_cancel",
            "Cancel in-flight async Render Studio path-trace job.",
            props(&[]),
            &[],
        ),
        branch(
            "view_focus_body",
            "Frame and focus the 3D viewport camera on a specific body.",
            props(&[("body_id", json!({ "type": "integer", "minimum": 1 }))]),
            &["body_id"],
        ),
        branch(
            "feature_insert",
            "Insert a modeling feature (extrude, hole, fillet) into the live CST document.",
            props(&[
                (
                    "kind",
                    json!({ "type": "string", "enum": ["extrude", "hole", "fillet"] }),
                ),
                ("name", json!({ "type": "string" })),
                (
                    "body_id",
                    json!({ "type": ["integer", "null"], "minimum": 1 }),
                ),
                (
                    "params",
                    json!({
                        "type": "object",
                        "additionalProperties": { "type": "string" }
                    }),
                ),
            ]),
            &["kind", "name", "params"],
        ),
        branch(
            "material_assign",
            "Assign a matlr material preset to a body or active document.",
            props(&[
                ("preset", json!({ "type": "string" })),
                (
                    "body_id",
                    json!({ "type": ["integer", "null"], "minimum": 1 }),
                ),
            ]),
            &["preset"],
        ),
        branch(
            "doc_save",
            "Save active canonical .calibr CST document to workspace-confined path.",
            props(&[("path", json!({ "type": "string" }))]),
            &["path"],
        ),
        branch(
            "doc_open",
            "Open or import supported CAD file from workspace-confined path.",
            props(&[("path", json!({ "type": "string" }))]),
            &["path"],
        ),
        branch(
            "select_body",
            "Select solid or surface body by body_id.",
            props(&[
                ("body_id", json!({ "type": "integer", "minimum": 1 })),
                ("append", json!({ "type": "boolean" })),
            ]),
            &["body_id"],
        ),
        branch(
            "select_face",
            "Select topological B-Rep face by body_id and face_index.",
            props(&[
                ("body_id", json!({ "type": "integer", "minimum": 1 })),
                ("face_index", json!({ "type": "integer", "minimum": 0 })),
                ("append", json!({ "type": "boolean" })),
            ]),
            &["body_id", "face_index"],
        ),
        branch(
            "select_edge",
            "Select topological B-Rep edge by body_id and edge_index.",
            props(&[
                ("body_id", json!({ "type": "integer", "minimum": 1 })),
                ("edge_index", json!({ "type": "integer", "minimum": 0 })),
                ("append", json!({ "type": "boolean" })),
            ]),
            &["body_id", "edge_index"],
        ),
        branch(
            "clear_selection",
            "Clear all active body, face, and edge selections.",
            props(&[]),
            &[],
        ),
        branch(
            "sim_set_fixed_support",
            "Assign FEA fixed-support boundary condition by face, face_set, or active selection.",
            props(&[
                ("face_set", json!({ "type": ["string", "null"] })),
                (
                    "body_id",
                    json!({ "type": ["integer", "null"], "minimum": 1 }),
                ),
                (
                    "face_index",
                    json!({ "type": ["integer", "null"], "minimum": 0 }),
                ),
            ]),
            &[],
        ),
        branch(
            "sim_set_load",
            "Assign FEA structural load vector and target face by face, face_set, or active selection.",
            props(&[
                (
                    "force_n",
                    json!({
                        "type": ["array", "null"],
                        "items": { "type": "number" },
                        "minItems": 3,
                        "maxItems": 3
                    }),
                ),
                ("face_set", json!({ "type": ["string", "null"] })),
                (
                    "body_id",
                    json!({ "type": ["integer", "null"], "minimum": 1 }),
                ),
                (
                    "face_index",
                    json!({ "type": ["integer", "null"], "minimum": 0 }),
                ),
            ]),
            &[],
        ),
        branch(
            "sketch_start",
            "Start or reset an interactive 2D sketch on a standard plane or planar B-Rep face.",
            props(&[
                (
                    "plane",
                    json!({ "type": ["string", "null"], "enum": ["xy", "xz", "yz", "selected_face"] }),
                ),
                ("offset_mm", json!({ "type": ["number", "null"] })),
                (
                    "body_id",
                    json!({ "type": ["integer", "null"], "minimum": 1 }),
                ),
                (
                    "face_index",
                    json!({ "type": ["integer", "null"], "minimum": 0 }),
                ),
            ]),
            &[],
        ),
        branch(
            "sketch_add_constraint",
            "Add a parametric geometric or dimensional constraint to the active 2D sketch and solve.",
            props(&[
                (
                    "kind",
                    json!({
                        "type": "string",
                        "enum": ["horizontal", "vertical", "coincident", "tangent", "equal", "distance", "radius"]
                    }),
                ),
                (
                    "segment_a",
                    json!({ "type": ["integer", "null"], "minimum": 0 }),
                ),
                (
                    "segment_b",
                    json!({ "type": ["integer", "null"], "minimum": 0 }),
                ),
                ("point_a", sketch_point_ref_schema()),
                ("point_b", sketch_point_ref_schema()),
                (
                    "value_mm",
                    json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
                ),
            ]),
            &["kind"],
        ),
        branch(
            "sketch_trim",
            "Trim a sketch segment at the sub-span closest to pick [u, v] in mm.",
            props(&[
                ("segment_id", json!({ "type": "integer", "minimum": 0 })),
                ("pick", vec2_schema()),
            ]),
            &["segment_id", "pick"],
        ),
        branch(
            "sketch_offset",
            "Create parallel offset copies of sketch segments by distance_mm.",
            props(&[
                (
                    "segment_ids",
                    json!({
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 },
                        "minItems": 1
                    }),
                ),
                ("distance_mm", json!({ "type": "number" })),
            ]),
            &["segment_ids", "distance_mm"],
        ),
        branch(
            "sketch_fillet",
            "Fillet the corner between two intersecting sketch line segments.",
            props(&[
                ("seg_a", json!({ "type": "integer", "minimum": 0 })),
                ("seg_b", json!({ "type": "integer", "minimum": 0 })),
                (
                    "radius_mm",
                    json!({ "type": "number", "exclusiveMinimum": 0 }),
                ),
            ]),
            &["seg_a", "seg_b", "radius_mm"],
        ),
        branch(
            "sketch_region_boolean",
            "Apply a 2D planar Boolean (union, cut, intersect) to closed sketch profiles.",
            props(&[(
                "op",
                json!({ "type": "string", "enum": ["union", "cut", "intersect"] }),
            )]),
            &["op"],
        ),
        branch(
            "sketch_finish",
            "Finish (solve and stage profiles) or discard the active 2D sketch.",
            props(&[("discard", json!({ "type": "boolean" }))]),
            &[],
        ),
        branch(
            "assembly_insert",
            "Insert a new assembly component body into the active document.",
            props(&[]),
            &[],
        ),
        branch(
            "assembly_add_mate",
            "Create and solve an assembly mate between two parts.",
            props(&[
                ("part_a", json!({ "type": ["string", "null"] })),
                ("part_b", json!({ "type": ["string", "null"] })),
                (
                    "mate_kind",
                    json!({
                        "type": ["string", "null"],
                        "enum": ["coincident", "concentric", "distance", "parallel", "perpendicular"]
                    }),
                ),
                ("offset_mm", json!({ "type": ["number", "null"] })),
            ]),
            &[],
        ),
        branch(
            "assembly_check_interference",
            "Run exact B-Rep clearance and volumetric interference checks across active bodies.",
            props(&[]),
            &[],
        ),
        branch(
            "assembly_step_joint",
            "Drive a kinematic assembly joint to target_value (rad or m).",
            props(&[
                ("joint_id", json!({ "type": "integer", "minimum": 0 })),
                ("target_value", json!({ "type": "number" })),
            ]),
            &["joint_id", "target_value"],
        ),
        branch(
            "drawing_generate",
            "Rebuild the live 2D HLR drawing sheet and optionally export SVG, DXF, or PDF.",
            props(&[
                ("include_section", json!({ "type": "boolean" })),
                ("include_dims", json!({ "type": ["boolean", "null"] })),
                ("show_title_block", json!({ "type": ["boolean", "null"] })),
                (
                    "export_format",
                    json!({ "type": ["string", "null"], "enum": ["svg", "dxf", "pdf"] }),
                ),
                ("export_path", json!({ "type": ["string", "null"] })),
            ]),
            &[],
        ),
        branch(
            "cam_generate",
            "Generate 2.5D roughing and 3-axis finishing CNC toolpaths and Fanuc G-code.",
            props(&[
                (
                    "tool_diameter_mm",
                    json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
                ),
                (
                    "stepdown_mm",
                    json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
                ),
                (
                    "feed_mm_min",
                    json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
                ),
                ("output_path", json!({ "type": ["string", "null"] })),
            ]),
            &[],
        ),
        branch(
            "sim_run_cfd",
            "Run cfdr fluid dynamics analysis (pipe, aero, or thermal) on active model bounds.",
            props(&[
                (
                    "mode",
                    json!({ "type": ["string", "null"], "enum": ["pipe", "aero", "thermal"] }),
                ),
                (
                    "inlet_velocity_m_s",
                    json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
                ),
                (
                    "fluid",
                    json!({
                        "type": ["string", "null"],
                        "enum": [
                            "water",
                            "air",
                            "oil",
                            "hydraulic_oil",
                            "glycol",
                            "coolant",
                            "water_20c",
                            "air_20c",
                            "oil_iso_vg46",
                            "glycol_50_50"
                        ]
                    }),
                ),
            ]),
            &[],
        ),
        branch(
            "sim_run_mbd",
            "Run calibr-mbd rigid-body dynamics simulation on active evaluated bodies.",
            props(&[
                (
                    "duration_s",
                    json!({ "type": ["number", "null"], "exclusiveMinimum": 0, "maximum": 60 }),
                ),
                ("gravity_m_s2", json!({ "type": ["number", "null"] })),
            ]),
            &[],
        ),
        branch(
            "sim_open_setup",
            "Open the FEA simulation setup inspector without executing a solve or mesh.",
            props(&[]),
            &[],
        ),
        branch(
            "sim_set_element_order",
            "Set the FEA tetrahedral element order (tet4 or tet10).",
            props(&[(
                "order",
                json!({ "type": "string", "enum": ["tet4", "tet10"] }),
            )]),
            &["order"],
        ),
        branch(
            "sim_set_study_kind",
            "Set the FEA study formulation (static, modal, buckling, h_adaptive, orthotropic, thermo_mech, thermal, simp, contact, bolt_preload, or elastoplastic).",
            props(&[(
                "kind",
                json!({
                    "type": "string",
                    "enum": [
                        "static",
                        "modal",
                        "buckling",
                        "h_adaptive",
                        "orthotropic",
                        "thermo_mech",
                        "thermal",
                        "simp",
                        "contact",
                        "bolt_preload",
                        "elastoplastic"
                    ]
                }),
            )]),
            &["kind"],
        ),
        branch(
            "sim_set_plot_mode",
            "Set the FEA post-processing scalar plot mode (von_mises, displacement, fos, temperature, density, or plastic_strain).",
            props(&[(
                "mode",
                json!({
                    "type": "string",
                    "enum": [
                        "von_mises",
                        "displacement",
                        "fos",
                        "temperature",
                        "density",
                        "plastic_strain"
                    ]
                }),
            )]),
            &["mode"],
        ),
        branch(
            "sim_add_support",
            "Add a structural support item (fixed, roller, pin, prescribed_displacement, symmetry, or elastic_winkler).",
            props(&[
                (
                    "kind",
                    json!({
                        "type": ["string", "null"],
                        "enum": ["fixed", "roller", "pin", "prescribed_displacement", "symmetry", "elastic_winkler"]
                    }),
                ),
                ("face_set", json!({ "type": ["string", "null"] })),
                (
                    "body_id",
                    json!({ "type": ["integer", "null"], "minimum": 1 }),
                ),
                (
                    "face_index",
                    json!({ "type": ["integer", "null"], "minimum": 0 }),
                ),
                ("name", json!({ "type": ["string", "null"] })),
                (
                    "patch_kind",
                    json!({ "type": ["string", "null"], "enum": ["circular", "rect"] }),
                ),
                ("center_mm", nullable_vec3_schema()),
                (
                    "diameter_mm",
                    json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
                ),
                (
                    "width_mm",
                    json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
                ),
                (
                    "height_mm",
                    json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
                ),
                ("tangent_u", nullable_vec3_schema()),
                ("normal", nullable_vec3_schema()),
                ("radial_fixed", json!({ "type": ["boolean", "null"] })),
                ("axial_fixed", json!({ "type": ["boolean", "null"] })),
                ("tangential_fixed", json!({ "type": ["boolean", "null"] })),
                ("axis_origin_mm", nullable_vec3_schema()),
                ("axis_dir", nullable_vec3_schema()),
                ("fix_xyz", nullable_bool3_schema()),
                ("disp_mm", nullable_vec3_schema()),
                (
                    "k_n_n_mm3",
                    json!({ "type": ["number", "null"], "minimum": 0 }),
                ),
                (
                    "k_t_n_mm3",
                    json!({ "type": ["number", "null"], "minimum": 0 }),
                ),
            ]),
            &[],
        ),
        branch(
            "sim_remove_support",
            "Remove a structural support item by zero-based index or identifier.",
            props(&[
                (
                    "index",
                    json!({ "type": ["integer", "null"], "minimum": 0 }),
                ),
                ("id", json!({ "type": ["integer", "null"], "minimum": 1 })),
            ]),
            &[],
        ),
        branch(
            "sim_select_support",
            "Select the active structural support item by zero-based index.",
            props(&[("index", json!({ "type": "integer", "minimum": 0 }))]),
            &["index"],
        ),
        branch(
            "sim_add_load",
            "Add a structural load item (distributed_force, pressure, point_force, torque, hydrostatic, bearing, remote_force, gravity, or centrifugal).",
            props(&[
                (
                    "kind",
                    json!({
                        "type": ["string", "null"],
                        "enum": [
                            "distributed_force",
                            "pressure",
                            "point_force",
                            "torque",
                            "hydrostatic",
                            "bearing",
                            "remote_force",
                            "gravity",
                            "centrifugal"
                        ]
                    }),
                ),
                ("face_set", json!({ "type": ["string", "null"] })),
                (
                    "body_id",
                    json!({ "type": ["integer", "null"], "minimum": 1 }),
                ),
                (
                    "face_index",
                    json!({ "type": ["integer", "null"], "minimum": 0 }),
                ),
                ("name", json!({ "type": ["string", "null"] })),
                (
                    "patch_kind",
                    json!({ "type": ["string", "null"], "enum": ["circular", "rect"] }),
                ),
                ("center_mm", nullable_vec3_schema()),
                (
                    "diameter_mm",
                    json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
                ),
                (
                    "width_mm",
                    json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
                ),
                (
                    "height_mm",
                    json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
                ),
                ("tangent_u", nullable_vec3_schema()),
                ("point_mm", nullable_vec3_schema()),
                ("force_n", nullable_vec3_schema()),
                ("pressure_mpa", json!({ "type": ["number", "null"] })),
                ("torque_nm", json!({ "type": ["number", "null"] })),
                ("ref_point_mm", nullable_vec3_schema()),
                ("axis_dir", nullable_vec3_schema()),
                ("moment_nm", nullable_vec3_schema()),
                ("gravity_m_s2", nullable_vec3_schema()),
                (
                    "fluid_density_kg_m3",
                    json!({ "type": ["number", "null"], "minimum": 0 }),
                ),
                ("compressive_only", json!({ "type": ["boolean", "null"] })),
                ("bearing_load_dir", nullable_vec3_schema()),
                (
                    "bearing_total_force_n",
                    json!({ "type": ["number", "null"] }),
                ),
                ("omega_rad_s", json!({ "type": ["number", "null"] })),
                ("alpha_rad_s2", json!({ "type": ["number", "null"] })),
                (
                    "coupling",
                    json!({
                        "type": ["string", "null"],
                        "enum": [
                            "consistent_couple",
                            "rigid_rbe2",
                            "distributing_rbe3",
                            "deformable_rbe3"
                        ]
                    }),
                ),
            ]),
            &[],
        ),
        branch(
            "sim_remove_load",
            "Remove a structural load item by zero-based index or identifier.",
            props(&[
                (
                    "index",
                    json!({ "type": ["integer", "null"], "minimum": 0 }),
                ),
                ("id", json!({ "type": ["integer", "null"], "minimum": 1 })),
            ]),
            &[],
        ),
        branch(
            "sim_select_load",
            "Select the active structural load item by zero-based index.",
            props(&[("index", json!({ "type": "integer", "minimum": 0 }))]),
            &["index"],
        ),
        branch(
            "sim_set_mesh_control",
            "Add or replace a local tetrahedral mesh refinement control on a face, patch, or 3D point.",
            props(&[
                ("face_set", json!({ "type": ["string", "null"] })),
                (
                    "body_id",
                    json!({ "type": ["integer", "null"], "minimum": 1 }),
                ),
                (
                    "face_index",
                    json!({ "type": ["integer", "null"], "minimum": 0 }),
                ),
                (
                    "patch_kind",
                    json!({ "type": ["string", "null"], "enum": ["circular", "rect"] }),
                ),
                ("center_mm", nullable_vec3_schema()),
                (
                    "diameter_mm",
                    json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
                ),
                (
                    "width_mm",
                    json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
                ),
                (
                    "height_mm",
                    json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
                ),
                ("tangent_u", nullable_vec3_schema()),
                ("point_mm", nullable_vec3_schema()),
                (
                    "target_edge_mm",
                    json!({ "type": "number", "exclusiveMinimum": 0 }),
                ),
                (
                    "growth_rate",
                    json!({ "type": ["number", "null"], "exclusiveMinimum": 1 }),
                ),
                (
                    "radius_mm",
                    json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
                ),
                ("name", json!({ "type": ["string", "null"] })),
                ("clear", json!({ "type": ["boolean", "null"] })),
            ]),
            &["target_edge_mm"],
        ),
        branch(
            "param_remove",
            "Remove an unreferenced named model parameter.",
            props(&[("name", json!({ "type": "string" }))]),
            &["name"],
        ),
        branch(
            "design_table_open",
            "Open the Design Table modal for FamilyTable configurations.",
            props(&[]),
            &[],
        ),
        branch(
            "design_table_upsert_config",
            "Create or update a FamilyTable configuration and optional parameter overrides.",
            props(&[
                ("name", json!({ "type": "string" })),
                (
                    "param_overrides",
                    json!({
                        "type": "object",
                        "additionalProperties": { "type": "string" }
                    }),
                ),
                ("material", json!({ "type": ["string", "null"] })),
                ("part_number", json!({ "type": ["string", "null"] })),
                ("activate", json!({ "type": "boolean" })),
            ]),
            &["name"],
        ),
        branch(
            "cam_open_setup",
            "Open the CAM Workbench Setup inspector panel.",
            props(&[]),
            &[],
        ),
        branch(
            "cam_simulate_stock",
            "Run dexel stock removal simulation and gouge/collision checks on the active CAM program.",
            props(&[]),
            &[],
        ),
        branch(
            "cam_set_dialect",
            "Set the CNC G-code post-processor dialect and regenerate G-code.",
            props(&[(
                "dialect",
                json!({
                    "type": "string",
                    "enum": ["fanuc", "haas", "siemens", "grbl", "linuxcnc"]
                }),
            )]),
            &["dialect"],
        ),
        branch(
            "cam_toggle_overlay",
            "Toggle 3D toolpath backplot and/or dexel stock preview overlays.",
            props(&[
                ("backplot", json!({ "type": ["boolean", "null"] })),
                ("stock", json!({ "type": ["boolean", "null"] })),
            ]),
            &[],
        ),
        branch(
            "motion_open_setup",
            "Open the Motion / MBD Workbench Setup inspector panel.",
            props(&[]),
            &[],
        ),
        branch(
            "motion_add_joint",
            "Add a rigid-body joint or actuator to the Motion workbench.",
            props(&[
                ("name", json!({ "type": ["string", "null"] })),
                (
                    "kind",
                    json!({
                        "type": "string",
                        "enum": ["revolute", "slider", "spring_damper"]
                    }),
                ),
                (
                    "parent_body",
                    json!({ "type": ["integer", "null"], "minimum": 1 }),
                ),
                ("child_body", json!({ "type": "integer", "minimum": 1 })),
                ("axis", nullable_vec3_schema()),
                ("torque_nm", json!({ "type": ["number", "null"] })),
                ("force_n", json!({ "type": ["number", "null"] })),
                (
                    "stiffness_n_per_m",
                    json!({ "type": ["number", "null"], "minimum": 0 }),
                ),
            ]),
            &["kind", "child_body"],
        ),
        branch(
            "motion_simulate",
            "Run rigid-body multi-body dynamics simulation in the Motion workbench.",
            props(&[
                (
                    "duration_s",
                    json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
                ),
                (
                    "time_step_s",
                    json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
                ),
                ("gravity_m_s2", json!({ "type": ["number", "null"] })),
            ]),
            &[],
        ),
        branch(
            "motion_scrub",
            "Scrub the Motion simulation timeline to step index.",
            props(&[("step", json!({ "type": "integer", "minimum": 0 }))]),
            &["step"],
        ),
        branch(
            "motion_reset",
            "Reset Motion playback and restore baseline body transforms.",
            props(&[]),
            &[],
        ),
        branch(
            "motion_toggle_play",
            "Toggle Motion simulation playback.",
            props(&[]),
            &[],
        ),
        branch(
            "motion_set_body_fixed",
            "Pin or unpin a rigid body to inertial ground in the Motion workbench.",
            props(&[
                ("body_id", json!({ "type": "integer", "minimum": 1 })),
                ("fixed", json!({ "type": "boolean" })),
            ]),
            &["body_id", "fixed"],
        ),
        branch(
            "tool_setup_set_param",
            "Update one parameter on the open ToolSetup inspector panel.",
            props(&[
                ("param", json!({ "type": "string", "minLength": 1 })),
                ("value", json!({ "type": "string" })),
            ]),
            &["param", "value"],
        ),
        branch(
            "tool_setup_apply",
            "Apply and close the open ToolSetup inspector panel.",
            props(&[]),
            &[],
        ),
        branch(
            "assistant_optimize_design",
            "Run closed-loop FP64 CAD-FEA design optimization and stage a non-destructive ghost-diff review card.",
            props(&optimize_design_schema_props()),
            &[],
        ),
        branch(
            "ui_click",
            "Click a visible DOM element by semantic target_id through Blitz/Dioxus pointer events.",
            props(&[("target_id", json!({ "type": "string", "minLength": 1 }))]),
            &["target_id"],
        ),
        branch(
            "ui_type",
            "Focus a visible text input by target_id, clear existing text, type text, and optionally press Enter.",
            props(&[
                ("target_id", json!({ "type": "string", "minLength": 1 })),
                ("text", json!({ "type": "string" })),
                ("submit", json!({ "type": ["boolean", "null"] })),
            ]),
            &["target_id", "text"],
        ),
        branch(
            "ui_select_option",
            "Click a visible PopoverSelect trigger_id, wait for overlay portal settlement, and click option_id.",
            props(&[
                ("trigger_id", json!({ "type": "string", "minLength": 1 })),
                ("option_id", json!({ "type": "string", "minLength": 1 })),
            ]),
            &["trigger_id", "option_id"],
        ),
        branch(
            "ui_key_press",
            "Dispatch a real KeyDown event for a key name or single character.",
            props(&[("key", json!({ "type": "string", "minLength": 1 }))]),
            &["key"],
        ),
    ];

    json!({
        "type": "object",
        "oneOf": branches
    })
}

fn object_schema(properties: &[(&str, Value)], required: &[&str]) -> Value {
    let mut map = serde_json::Map::with_capacity(properties.len());
    for (k, v) in properties {
        map.insert((*k).to_owned(), v.clone());
    }
    let req: Vec<Value> = required
        .iter()
        .map(|s| Value::String((*s).to_owned()))
        .collect();
    json!({
        "type": "object",
        "properties": Value::Object(map),
        "required": req,
        "additionalProperties": false
    })
}

/// Returns the strict JSON Schema for `calibr.feature.extrude`.
#[must_use]
pub(crate) fn feature_extrude_input_schema() -> Value {
    object_schema(
        &[
            ("name", json!({ "type": "string" })),
            ("body_id", json!({ "type": "integer", "minimum": 1 })),
            ("distance", expr_or_num_schema()),
            ("depth", expr_or_num_schema()),
            ("thickness", expr_or_num_schema()),
            ("height", expr_or_num_schema()),
            ("cut", json!({ "type": "boolean" })),
            ("end_condition", json!({ "type": "string" })),
            ("through_all", json!({ "type": "boolean" })),
            ("up_to_face", json!({ "type": "string" })),
            ("face_tol", expr_or_num_schema()),
            ("tolerance", expr_or_num_schema()),
            ("symmetric", json!({ "type": "boolean" })),
            ("draft_deg", expr_or_num_schema()),
            ("draft", expr_or_num_schema()),
            ("draft_angle", expr_or_num_schema()),
            ("thin_wall_mm", expr_or_num_schema()),
            ("thin_wall", expr_or_num_schema()),
            ("wall", expr_or_num_schema()),
            ("neg_depth", expr_or_num_schema()),
            ("depth_neg", expr_or_num_schema()),
            ("back_depth", expr_or_num_schema()),
            ("merge", json!({ "type": "boolean" })),
            ("mode", json!({ "type": "string" })),
            ("role", json!({ "type": "string" })),
            ("sketch", json!({ "type": "string" })),
            ("profile", json!({ "type": "string" })),
            ("region", json!({ "type": "integer", "minimum": 0 })),
            ("region_index", json!({ "type": "integer", "minimum": 0 })),
            ("points", json!({ "type": ["string", "array"] })),
            ("radius", expr_or_num_schema()),
            ("diameter", expr_or_num_schema()),
            ("center", json!({ "type": ["string", "array"] })),
            ("center_uv", json!({ "type": ["string", "array"] })),
            ("width", expr_or_num_schema()),
            ("origin_uv", json!({ "type": ["string", "array"] })),
            ("uv0", json!({ "type": ["string", "array"] })),
            ("hole_circles", json!({ "type": ["string", "array"] })),
            ("holes", json!({ "type": ["string", "array"] })),
            ("hole_polygons", json!({ "type": ["string", "array"] })),
            ("inner_loops", json!({ "type": ["string", "array"] })),
            ("plane", json!({ "type": "string" })),
            ("plane_offset", expr_or_num_schema()),
            ("z", expr_or_num_schema()),
            ("offset", expr_or_num_schema()),
            ("plane_origin", json!({ "type": ["string", "array"] })),
            ("u_axis", json!({ "type": ["string", "array"] })),
            ("v_axis", json!({ "type": ["string", "array"] })),
        ],
        &["name"],
    )
}

/// Returns the strict JSON Schema for `calibr.feature.hole`.
#[must_use]
pub(crate) fn feature_hole_input_schema() -> Value {
    object_schema(
        &[
            ("name", json!({ "type": "string" })),
            ("body_id", json!({ "type": "integer", "minimum": 1 })),
            ("diameter", expr_or_num_schema()),
            ("d", expr_or_num_schema()),
            ("depth", expr_or_num_schema()),
            ("on_face", json!({ "type": "string" })),
            ("entry_point", json!({ "type": ["string", "array"] })),
            ("center", json!({ "type": ["string", "array"] })),
            ("origin", json!({ "type": ["string", "array"] })),
            ("face_offset_uv", json!({ "type": ["string", "array"] })),
            ("uv_offset", json!({ "type": ["string", "array"] })),
            ("direction", json!({ "type": ["string", "array"] })),
            ("dir", json!({ "type": ["string", "array"] })),
            ("kind", json!({ "type": "string" })),
            ("type", json!({ "type": "string" })),
            ("shape", json!({ "type": "string" })),
            ("teardrop", json!({ "type": "boolean" })),
            ("overhang_angle_deg", expr_or_num_schema()),
            ("overhang_angle", expr_or_num_schema()),
            ("up_axis", json!({ "type": ["string", "array"] })),
            ("up", json!({ "type": ["string", "array"] })),
            ("tip_angle", expr_or_num_schema()),
            ("cbore_diameter", expr_or_num_schema()),
            ("cbore_depth", expr_or_num_schema()),
            ("csink_diameter", expr_or_num_schema()),
            ("csink_angle", expr_or_num_schema()),
            ("pitch", expr_or_num_schema()),
            ("pitch_mm", expr_or_num_schema()),
            ("thread_pitch", expr_or_num_schema()),
            ("minor_diameter", expr_or_num_schema()),
            ("minor_diameter_mm", expr_or_num_schema()),
            ("far_side_counterbore", json!({ "type": "boolean" })),
            ("far_side_cbore_diameter", expr_or_num_schema()),
            ("far_side_counterbore_diameter", expr_or_num_schema()),
            ("far_side_diameter", expr_or_num_schema()),
            ("far_side_d", expr_or_num_schema()),
            ("far_side_cbore_depth", expr_or_num_schema()),
            ("far_side_counterbore_depth", expr_or_num_schema()),
            ("far_side_depth", expr_or_num_schema()),
            ("far_side_countersink", json!({ "type": "boolean" })),
            ("far_side_csink_diameter", expr_or_num_schema()),
            ("far_side_countersink_diameter", expr_or_num_schema()),
            ("far_side_csink_angle", expr_or_num_schema()),
            ("far_side_countersink_angle", expr_or_num_schema()),
            ("far_side_angle_deg", expr_or_num_schema()),
            ("far_side_angle", expr_or_num_schema()),
        ],
        &["name"],
    )
}

/// Returns the strict JSON Schema for `calibr.feature.fillet`.
#[must_use]
pub(crate) fn feature_fillet_input_schema() -> Value {
    object_schema(
        &[
            ("name", json!({ "type": "string" })),
            ("body_id", json!({ "type": "integer", "minimum": 1 })),
            ("radius", expr_or_num_schema()),
            ("r", expr_or_num_schema()),
            ("edges", json!({ "type": ["string", "array"] })),
            ("concave_only", json!({ "type": "boolean" })),
            ("edge_tol", expr_or_num_schema()),
            ("tolerance", expr_or_num_schema()),
        ],
        &["name"],
    )
}

fn optimize_design_schema_props() -> [(&'static str, Value); 10] {
    [
        (
            "min_fos",
            json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
        ),
        (
            "max_disp_mm",
            json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
        ),
        (
            "max_mass_g",
            json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
        ),
        ("target_param", json!({ "type": ["string", "null"] })),
        (
            "max_iters",
            json!({ "type": ["integer", "null"], "minimum": 1, "maximum": 24 }),
        ),
        ("material", json!({ "type": ["string", "null"] })),
        ("load_newtons", json!({ "type": ["number", "null"] })),
        ("fixed_set", json!({ "type": ["string", "null"] })),
        ("load_set", json!({ "type": ["string", "null"] })),
        (
            "target_edge_mm",
            json!({ "type": ["number", "null"], "exclusiveMinimum": 0 }),
        ),
    ]
}

/// Returns the strict JSON Schema for `calibr.sim.optimize`.
#[must_use]
pub(crate) fn optimize_design_input_schema() -> Value {
    object_schema(&optimize_design_schema_props(), &[])
}

/// Validates incoming JSON `params` against a capability's declared JSON Schema `input_schema`.
///
/// Supports both flat object schemas and `"oneOf"` discriminated unions (keyed by `"action"`).
pub(crate) fn validate_params_against_schema(
    capability_name: &str,
    params: &Value,
    input_schema: &Value,
) -> Result<(), AxpError> {
    if let Some(one_of) = input_schema.get("oneOf").and_then(Value::as_array) {
        return validate_one_of_action(capability_name, params, one_of);
    }

    if input_schema.get("type").and_then(Value::as_str) != Some("object") {
        return Ok(());
    }
    if params.is_null() {
        let has_required = input_schema
            .get("required")
            .and_then(Value::as_array)
            .is_some_and(|r| !r.is_empty());
        if has_required {
            return Err(AxpError::InvalidParams {
                reason: format!("capability `{capability_name}` expects a JSON object for params"),
            });
        }
        return Ok(());
    }
    let Some(obj) = params.as_object() else {
        return Err(AxpError::InvalidParams {
            reason: format!("capability `{capability_name}` expects a JSON object for params"),
        });
    };

    validate_object_against_schema(capability_name, obj, input_schema)
}

fn validate_one_of_action(
    capability_name: &str,
    params: &Value,
    branches: &[Value],
) -> Result<(), AxpError> {
    let mut by_action: BTreeMap<&str, &Value> = BTreeMap::new();
    for branch in branches {
        if let Some(action_name) = branch
            .get("properties")
            .and_then(|p| p.get("action"))
            .and_then(|a| a.get("enum"))
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(Value::as_str)
        {
            by_action.insert(action_name, branch);
        }
    }

    let Some(obj) = params.as_object() else {
        return Err(AxpError::InvalidParams {
            reason: format!(
                "capability `{capability_name}` expects a JSON object with `action` in [{}]",
                format_valid_actions(&by_action)
            ),
        });
    };

    let Some(action) = obj.get("action").and_then(Value::as_str) else {
        return Err(AxpError::InvalidParams {
            reason: format!(
                "capability `{capability_name}` requires string `action`; valid actions: {}",
                format_valid_actions(&by_action)
            ),
        });
    };

    let Some(branch_schema) = by_action.get(action).copied() else {
        return Err(AxpError::InvalidParams {
            reason: format!(
                "capability `{capability_name}` received unknown action `{action}`; valid actions: {}",
                format_valid_actions(&by_action)
            ),
        });
    };

    validate_object_against_schema(capability_name, obj, branch_schema)
}

fn format_valid_actions(by_action: &BTreeMap<&str, &Value>) -> String {
    let valid_actions: Vec<&str> = by_action.keys().copied().collect();
    valid_actions.join(", ")
}

fn validate_object_against_schema(
    capability_name: &str,
    obj: &serde_json::Map<String, Value>,
    schema: &Value,
) -> Result<(), AxpError> {
    let allow_additional = schema
        .get("additionalProperties")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let props = schema.get("properties").and_then(Value::as_object);
    if !allow_additional {
        let mut unknown: Vec<&str> = obj
            .keys()
            .filter(|k| props.is_none_or(|p| !p.contains_key(*k)))
            .map(String::as_str)
            .collect();
        unknown.sort_unstable();
        if !unknown.is_empty() {
            return Err(AxpError::InvalidParams {
                reason: format!(
                    "capability `{capability_name}` received unknown parameter(s): {}; allowed: [{}]",
                    unknown.join(", "),
                    format_allowed_keys(props)
                ),
            });
        }
    }

    if let Some(required) = schema.get("required").and_then(Value::as_array) {
        for req in required.iter().filter_map(Value::as_str) {
            if !obj.contains_key(req) {
                return Err(AxpError::InvalidParams {
                    reason: format!(
                        "capability `{capability_name}` missing required parameter `{req}`; allowed: [{}]",
                        format_allowed_keys(props)
                    ),
                });
            }
        }
    }
    if let Some(props_map) = props {
        for (key, val) in obj {
            if let Some(prop_schema) = props_map.get(key) {
                validate_property_value(capability_name, key, val, prop_schema)?;
            }
        }
    }

    Ok(())
}

fn format_allowed_keys(props: Option<&serde_json::Map<String, Value>>) -> String {
    let mut allowed_keys: Vec<&str> = props
        .map(|p| p.keys().map(String::as_str).collect())
        .unwrap_or_default();
    allowed_keys.sort_unstable();
    allowed_keys.join(", ")
}

fn validate_property_value(
    capability_name: &str,
    key: &str,
    val: &Value,
    prop_schema: &Value,
) -> Result<(), AxpError> {
    if let Some(type_val) = prop_schema.get("type") {
        let matches_type = match type_val {
            Value::String(t) => value_matches_type(val, t),
            Value::Array(types) => types
                .iter()
                .filter_map(Value::as_str)
                .any(|t| value_matches_type(val, t)),
            _ => true,
        };
        if !matches_type {
            return Err(AxpError::InvalidParams {
                reason: format!(
                    "capability `{capability_name}` parameter `{key}` has invalid type; expected {type_val}"
                ),
            });
        }
    }

    if val.is_null() {
        return Ok(());
    }

    if let Some(enum_vals) = prop_schema.get("enum").and_then(Value::as_array)
        && !enum_vals.contains(val)
    {
        let opts: Vec<String> = enum_vals
            .iter()
            .map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_owned))
            .collect();
        return Err(AxpError::InvalidParams {
            reason: format!(
                "capability `{capability_name}` parameter `{key}` must be one of [{}]",
                opts.join(", ")
            ),
        });
    }

    if let Some(arr) = val.as_array() {
        if let Some(min_items) = prop_schema.get("minItems").and_then(Value::as_u64)
            && (arr.len() as u64) < min_items
        {
            return Err(AxpError::InvalidParams {
                reason: format!(
                    "capability `{capability_name}` parameter `{key}` requires at least {min_items} items"
                ),
            });
        }
        if let Some(max_items) = prop_schema.get("maxItems").and_then(Value::as_u64)
            && (arr.len() as u64) > max_items
        {
            return Err(AxpError::InvalidParams {
                reason: format!(
                    "capability `{capability_name}` parameter `{key}` allows at most {max_items} items"
                ),
            });
        }
        if let Some(item_schema) = prop_schema.get("items") {
            for item in arr {
                validate_property_value(capability_name, key, item, item_schema)?;
            }
        }
    }

    if let Some(num) = val.as_f64() {
        if let Some(min) = prop_schema.get("minimum").and_then(Value::as_f64)
            && num < min
        {
            return Err(AxpError::InvalidParams {
                reason: format!(
                    "capability `{capability_name}` parameter `{key}` must be >= {min}"
                ),
            });
        }
        if let Some(excl_min) = prop_schema.get("exclusiveMinimum").and_then(Value::as_f64)
            && num <= excl_min
        {
            return Err(AxpError::InvalidParams {
                reason: format!(
                    "capability `{capability_name}` parameter `{key}` must be > {excl_min}"
                ),
            });
        }
        if let Some(max) = prop_schema.get("maximum").and_then(Value::as_f64)
            && num > max
        {
            return Err(AxpError::InvalidParams {
                reason: format!(
                    "capability `{capability_name}` parameter `{key}` must be <= {max}"
                ),
            });
        }
    }
    if let Some(obj) = val.as_object() {
        let disallow_additional = prop_schema
            .get("additionalProperties")
            .and_then(Value::as_bool)
            == Some(false);
        let child_props = prop_schema.get("properties").and_then(Value::as_object);
        for (child_key, child_val) in obj {
            if let Some(props_map) = child_props {
                if let Some(child_schema) = props_map.get(child_key) {
                    validate_property_value(
                        capability_name,
                        &format!("{key}.{child_key}"),
                        child_val,
                        child_schema,
                    )?;
                } else if disallow_additional {
                    return Err(AxpError::InvalidParams {
                        reason: format!(
                            "capability `{capability_name}` parameter `{key}` has unknown property `{child_key}`"
                        ),
                    });
                }
            } else if disallow_additional {
                return Err(AxpError::InvalidParams {
                    reason: format!(
                        "capability `{capability_name}` parameter `{key}` has unknown property `{child_key}`"
                    ),
                });
            }
        }
    }

    Ok(())
}

fn value_matches_type(val: &Value, expected: &str) -> bool {
    match expected {
        "null" => val.is_null(),
        "boolean" => val.is_boolean(),
        "string" => val.is_string(),
        "number" => val.is_number(),
        "integer" => {
            val.is_i64()
                || val.is_u64()
                || val
                    .as_f64()
                    .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
        }
        "array" => val.is_array(),
        "object" => val.is_object(),
        _ => true,
    }
}
