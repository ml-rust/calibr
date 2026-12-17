//! In-process AXP provider registering Calibr's deterministic copilot and modeling capabilities.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axp_core::{
    Error as AxpError, InProcessOutput, InProcessProvider, Provider, RuntimeCapability,
};
use axp_proto::{ApprovalDecision, CapabilityAnnotations};
pub use axp_studio::{
    PathConfinement, resolve_workspace_input_path, resolve_workspace_output_path,
};
use bytes::Bytes;
use calibr::model::{CstPatch, PatchOp};
use serde_json::{Value, json};

use crate::controller::StudioAction;
use crate::engine::{CadSessionEngine, CameraCommand};
use crate::error::CalibrAxpError;
use crate::schema::{
    feature_extrude_input_schema, feature_fillet_input_schema, feature_hole_input_schema,
    optimize_design_input_schema, studio_action_input_schema, validate_params_against_schema,
};

/// Canonical list of all capability names exposed by the in-process `"calibr"` provider.
pub const CALIBR_CAPABILITY_NAMES: &[&str] = &[
    "calibr.review.drawing",
    "calibr.review.tooling",
    "calibr.tutor.diagnose",
    "calibr.hygiene.audit",
    "calibr.view.screenshot",
    "calibr.view.camera",
    "calibr.param.set",
    "calibr.doc.undo",
    "calibr.doc.redo",
    "calibr.feature.extrude",
    "calibr.feature.hole",
    "calibr.feature.fillet",
    "calibr.sim.fea",
    "calibr.sim.optimize",
    "calibr.io.export",
    "calibr.doc.reset",
    "calibr.doc.apply_cst",
    "calibr.doc.history",
    "calibr.material.assign",
    "calibr.assembly.mate",
    "calibr.assembly.interference",
    "calibr.sim.cfd",
    "calibr.sim.mbd",
    "calibr.drawing.generate",
    "calibr.cam.generate",
    "calibr.io.import",
    "calibr.fs.list_files",
    "calibr.ui.action",
];

/// Returns `RuntimeCapability::Tool(...)` grants for every Calibr in-process capability.
pub fn all_calibr_capabilities() -> Vec<RuntimeCapability> {
    CALIBR_CAPABILITY_NAMES
        .iter()
        .map(|name| RuntimeCapability::Tool((*name).to_owned()))
        .collect()
}

/// Returns full default session capability grants for Calibr Studio sessions:
/// every Calibr in-process tool capability plus wildcard artifact read and workspace fs grants.
pub fn all_calibr_session_capabilities() -> Vec<RuntimeCapability> {
    let mut caps = all_calibr_capabilities();
    caps.push(RuntimeCapability::ArtifactRead(None));
    caps.push(RuntimeCapability::FsReadWorkspace(PathBuf::new()));
    caps.push(RuntimeCapability::FsWriteWorkspace(PathBuf::new()));
    caps
}

/// Returns full default session capability grants as wire [`axp_proto::Capability`] values.
pub fn all_calibr_session_wire_capabilities() -> Vec<axp_proto::Capability> {
    all_calibr_session_capabilities()
        .into_iter()
        .map(|cap| axp_proto::Capability(cap.to_string()))
        .collect()
}

fn read_only_annotations() -> Option<CapabilityAnnotations> {
    Some(
        CapabilityAnnotations::new()
            .with_read_only(true)
            .with_destructive(false)
            .with_idempotent(true)
            .with_requires_approval(false),
    )
}

fn mutating_annotations(idempotent: bool) -> Option<CapabilityAnnotations> {
    Some(
        CapabilityAnnotations::new()
            .with_read_only(false)
            .with_destructive(false)
            .with_idempotent(idempotent)
            .with_requires_approval(false),
    )
}

fn destructive_approval_annotations() -> Option<CapabilityAnnotations> {
    Some(
        CapabilityAnnotations::new()
            .with_read_only(false)
            .with_destructive(true)
            .with_idempotent(false)
            .with_requires_approval(true),
    )
}

fn empty_object_schema() -> Value {
    json!({
        "type": "object",
        "properties": {},
        "additionalProperties": false
    })
}

fn required_string<'a>(params: &'a Value, field: &str) -> Result<&'a str, AxpError> {
    params
        .get(field)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| AxpError::InvalidParams {
            reason: format!("missing or empty string parameter `{field}`"),
        })
}

fn optional_str<'a>(params: &'a Value, field: &str) -> Option<&'a str> {
    params
        .get(field)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn optional_u64(params: &Value, field: &str) -> Option<u64> {
    params.get(field).and_then(Value::as_u64)
}

fn optional_positive_u32(params: &Value, field: &str, default: u32) -> Result<u32, AxpError> {
    let Some(raw) = params.get(field) else {
        return Ok(default);
    };
    let Some(val) = raw.as_u64() else {
        return Err(AxpError::InvalidParams {
            reason: format!("parameter `{field}` must be a positive integer"),
        });
    };
    if val == 0 {
        return Err(AxpError::InvalidParams {
            reason: format!("parameter `{field}` must be >= 1"),
        });
    }
    u32::try_from(val).map_err(|_| AxpError::InvalidParams {
        reason: format!("parameter `{field}` exceeds u32::MAX ({val})"),
    })
}

fn optional_f64(params: &Value, field: &str) -> Option<f64> {
    params.get(field).and_then(Value::as_f64)
}

fn optional_bool(params: &Value, field: &str) -> Result<Option<bool>, AxpError> {
    match params.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(v)) => Ok(Some(*v)),
        Some(_) => Err(AxpError::InvalidParams {
            reason: format!("parameter `{field}` must be a boolean"),
        }),
    }
}

fn parse_pull_dir(params: &Value) -> Result<[f64; 3], AxpError> {
    let Some(raw) = params.get("pull_dir") else {
        return Ok([0.0, 0.0, 1.0]);
    };
    let arr = raw.as_array().ok_or_else(|| AxpError::InvalidParams {
        reason: "parameter `pull_dir` must be a 3-element numeric array".to_owned(),
    })?;
    if arr.len() != 3 {
        return Err(AxpError::InvalidParams {
            reason: "parameter `pull_dir` must contain exactly 3 numbers".to_owned(),
        });
    }
    let mut out = [0.0_f64; 3];
    for (idx, item) in arr.iter().enumerate() {
        let v = item.as_f64().ok_or_else(|| AxpError::InvalidParams {
            reason: format!("parameter `pull_dir[{idx}]` must be a finite number"),
        })?;
        if !v.is_finite() {
            return Err(AxpError::InvalidParams {
                reason: format!("parameter `pull_dir[{idx}]` must be finite"),
            });
        }
        out[idx] = v;
    }
    Ok(out)
}

fn extract_feature_params(params: &Value, ignored: &[&str]) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    if let Some(obj) = params.as_object() {
        for (k, v) in obj {
            if ignored.contains(&k.as_str()) {
                continue;
            }
            let formatted = match v {
                Value::String(s) => s.clone(),
                Value::Number(n) => n.to_string(),
                Value::Bool(b) => b.to_string(),
                other => other.to_string(),
            };
            map.insert(k.clone(), formatted);
        }
    }
    map
}

macro_rules! register_cap {
    (
        $builder:ident,
        $name:expr,
        $desc:expr,
        $sig:expr,
        $in_schema:expr,
        $out_schema:expr,
        $ann:expr,
        move |$params:pat_param, $ctx:pat_param| $body:block
    ) => {{
        let cap_name: &'static str = $name;
        let schema: Value = $in_schema;
        let schema_for_check = schema.clone();
        $builder = $builder.capability_with_meta(
            cap_name,
            $desc,
            $sig,
            schema,
            $out_schema,
            $ann,
            move |__params, __ctx| {
                let fut: std::pin::Pin<
                    Box<dyn std::future::Future<Output = Result<InProcessOutput, AxpError>> + Send>,
                > = match validate_params_against_schema(cap_name, __params, &schema_for_check) {
                    Err(err) => Box::pin(async move { Err(err) }),
                    Ok(()) => {
                        let $params = __params;
                        let $ctx = __ctx;
                        $body
                    }
                };
                fut
            },
        );
    }};
}

/// Builds the in-process `"calibr"` [`Provider`] wired to `engine` using the session
/// workspace root for both read and write capabilities.
pub fn build_calibr_provider(
    engine: CadSessionEngine,
) -> Result<Arc<dyn Provider>, CalibrAxpError> {
    build_calibr_provider_with_roots(engine, PathConfinement::default())
}

/// Builds the in-process `"calibr"` [`Provider`] wired to `engine` with optional separate
/// `read_root` and `write_root` path confinement overrides.
pub fn build_calibr_provider_with_roots(
    engine: CadSessionEngine,
    confinement: PathConfinement,
) -> Result<Arc<dyn Provider>, CalibrAxpError> {
    build_calibr_provider_with_options(engine, confinement, false)
}

/// Builds the in-process `"calibr"` [`Provider`] wired to `engine` with optional separate
/// `read_root` / `write_root` path confinement and configurable `fs.read` / `fs.write`
/// capability grant enforcement.
pub fn build_calibr_provider_with_options(
    engine: CadSessionEngine,
    confinement: PathConfinement,
    enforce_fs_grants: bool,
) -> Result<Arc<dyn Provider>, CalibrAxpError> {
    let mut builder = InProcessProvider::builder("calibr");

    // 1. calibr.review.drawing (Pro Wedge #1)
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.review.drawing",
            "Check active 2D drawing annotations, hole callouts, and title block against the 3D model",
            "calibr.review.drawing(): DrawingReviewReport",
            empty_object_schema(),
            Some(json!({
                "type": "object",
                "properties": {
                    "passed": { "type": "boolean" },
                    "findings": { "type": "array" },
                    "summary": { "type": "string" }
                },
                "required": ["passed", "findings", "summary"]
            })),
            read_only_annotations(),
            move |_params, _ctx| {
                let eng = eng.clone();
                Box::pin(async move {
                    let report = eng.review_drawing().await;
                    InProcessOutput::json(&report)
                })
            }
        );
    }

    // 1b. calibr.review.tooling
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.review.tooling",
            "Inspect surface continuity, mold draft angles, undercuts, parting lines, and optional STEP AP242 export",
            "calibr.review.tooling(pull_dir?: number[3], min_draft_deg?: number, export_step?: boolean): ToolingReviewReport",
            json!({
                "type": "object",
                "properties": {
                    "pull_dir": {
                        "type": "array",
                        "items": { "type": "number" },
                        "minItems": 3,
                        "maxItems": 3
                    },
                    "min_draft_deg": {
                        "type": "number",
                        "minimum": 0,
                        "exclusiveMaximum": 90
                    },
                    "export_step": { "type": "boolean" }
                },
                "additionalProperties": false
            }),
            Some(json!({
                "type": "object",
                "properties": {
                    "bodies_analyzed": { "type": "integer" },
                    "pull_direction": { "type": "array", "items": { "type": "number" } },
                    "min_draft_deg": { "type": "number" },
                    "open_edge_count": { "type": "integer" },
                    "g0_only_count": { "type": "integer" },
                    "g1_count": { "type": "integer" },
                    "g2_count": { "type": "integer" },
                    "worst_g0_gap_mm": { "type": "number" },
                    "worst_g1_angle_deg": { "type": "number" },
                    "core_area_mm2": { "type": "number" },
                    "cavity_area_mm2": { "type": "number" },
                    "marginal_draft_area_mm2": { "type": "number" },
                    "undercut_area_mm2": { "type": "number" },
                    "undercut_triangle_count": { "type": "integer" },
                    "parting_line_count": { "type": "integer" },
                    "tooling_ready": { "type": "boolean" },
                    "tooling_review_ready": { "type": "boolean" },
                    "findings": { "type": "array", "items": { "type": "string" } },
                    "step_artifact_id": { "type": "string" }
                },
                "required": [
                    "bodies_analyzed",
                    "pull_direction",
                    "min_draft_deg",
                    "open_edge_count",
                    "g0_only_count",
                    "g1_count",
                    "g2_count",
                    "worst_g0_gap_mm",
                    "worst_g1_angle_deg",
                    "core_area_mm2",
                    "cavity_area_mm2",
                    "marginal_draft_area_mm2",
                    "undercut_area_mm2",
                    "undercut_triangle_count",
                    "parting_line_count",
                    "tooling_ready",
                    "tooling_review_ready",
                    "findings"
                ]
            })),
            read_only_annotations(),
            move |params, ctx| {
                let eng = eng.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    let pull_dir = parse_pull_dir(&params_owned)?;
                    let min_draft_deg = optional_f64(&params_owned, "min_draft_deg").unwrap_or(1.0);
                    let export_step = optional_bool(&params_owned, "export_step")?.unwrap_or(false);
                    let (mut report, step_bytes) = eng
                        .review_tooling(pull_dir, min_draft_deg, export_step)
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    if let Some(bytes) = step_bytes {
                        let emitter = ctx.emitter.ok_or_else(|| AxpError::JobSpawn {
                            reason: "STEP export requires an active job emitter".to_owned(),
                        })?;
                        let meta = emitter.emit_artifact("application/step", Bytes::from(bytes))?;
                        report.step_artifact_id = Some(meta.id);
                    }
                    eng.publish_tooling_review(&report);
                    InProcessOutput::json(&report)
                })
            }
        );
    }

    // 2. calibr.tutor.diagnose (Student Wedge #1)
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.tutor.diagnose",
            "Inspect sketch DOF, constraint conflicts, and feature rebuild errors with repair patch",
            "calibr.tutor.diagnose(): TutorDiagnosisReport",
            empty_object_schema(),
            Some(json!({
                "type": "object",
                "properties": {
                    "healthy": { "type": "boolean" },
                    "sketch_issues": { "type": "array" },
                    "rebuild_issues": { "type": "array" },
                    "highlighted_entities": { "type": "array" },
                    "suggested_patch": { "type": ["object", "null"] },
                    "explanation": { "type": "string" }
                },
                "required": ["healthy", "sketch_issues", "rebuild_issues", "highlighted_entities", "explanation"]
            })),
            read_only_annotations(),
            move |_params, _ctx| {
                let eng = eng.clone();
                Box::pin(async move {
                    let report = eng
                        .diagnose_model()
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    InProcessOutput::json(&report)
                })
            }
        );
    }

    // 3. calibr.hygiene.audit
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.hygiene.audit",
            "Audit B-Rep manifold topology, DFM wall or draft warnings, and unnamed features",
            "calibr.hygiene.audit(): CadHygieneReport",
            empty_object_schema(),
            Some(json!({
                "type": "object",
                "properties": {
                    "non_manifold_edges": { "type": "integer" },
                    "open_boundary_edges": { "type": "integer" },
                    "broken_xrefs": { "type": "array" },
                    "dfm_warnings": { "type": "array" },
                    "unnamed_features": { "type": "integer" }
                }
            })),
            read_only_annotations(),
            move |_params, _ctx| {
                let eng = eng.clone();
                Box::pin(async move {
                    let report = eng
                        .audit_hygiene()
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    InProcessOutput::json(&report)
                })
            }
        );
    }

    // 4. calibr.view.screenshot
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.view.screenshot",
            "Capture a viewport or full studio PNG snapshot and store it as a content-addressed AXP artifact",
            "calibr.view.screenshot(width?: integer, height?: integer, mode?: \"viewport\" | \"studio\"): ArtifactMeta",
            json!({
                "type": "object",
                "properties": {
                    "width": { "type": "integer", "minimum": 1, "maximum": u32::MAX },
                    "height": { "type": "integer", "minimum": 1, "maximum": u32::MAX },
                    "mode": {
                        "type": "string",
                        "enum": ["viewport", "studio"],
                        "default": "viewport",
                        "description": "Capture target: 3D viewport only (viewport) or full studio shell (studio)."
                    }
                },
                "additionalProperties": false
            }),
            Some(json!({
                "type": "object",
                "properties": {
                    "artifact_id": { "type": "string" },
                    "media_type": { "type": "string" },
                    "byte_len": { "type": "integer" },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "mode": {
                        "type": "string",
                        "enum": ["viewport", "studio"]
                    }
                }
            })),
            read_only_annotations(),
            move |params, ctx| {
                let eng = eng.clone();
                let width_res = optional_positive_u32(params, "width", 640);
                let height_res = optional_positive_u32(params, "height", 480);
                let mode = optional_str(params, "mode")
                    .unwrap_or("viewport")
                    .to_owned();
                Box::pin(async move {
                    let width = width_res?;
                    let height = height_res?;
                    let png_bytes = eng
                        .capture_screenshot(width, height, &mode)
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    let emitter = ctx.emitter.ok_or_else(|| AxpError::JobSpawn {
                        reason: "screenshot capability requires an active job emitter".to_owned(),
                    })?;
                    let meta = emitter.emit_artifact("image/png", Bytes::from(png_bytes))?;
                    InProcessOutput::json(&json!({
                        "artifact_id": meta.id,
                        "media_type": meta.media_type,
                        "byte_len": meta.byte_len,
                        "width": width,
                        "height": height,
                        "mode": mode,
                    }))
                })
            }
        );
    }

    // 4b. calibr.view.camera
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.view.camera",
            "Adjust the 3D viewport camera via standard view preset, relative orbit, zoom factor, or body focus",
            "calibr.view.camera(preset?: string, orbit_yaw_deg?: number, orbit_pitch_deg?: number, zoom_factor?: number, focus_body_id?: integer, reason?: string): CameraCommandResult",
            json!({
                "type": "object",
                "properties": {
                    "preset": {
                        "type": "string",
                        "enum": ["iso", "front", "back", "left", "right", "top", "bottom", "fit"]
                    },
                    "orbit_yaw_deg": { "type": "number" },
                    "orbit_pitch_deg": { "type": "number" },
                    "zoom_factor": { "type": "number", "exclusiveMinimum": 0 },
                    "focus_body_id": { "type": "integer", "minimum": 1 },
                    "reason": { "type": "string" }
                },
                "additionalProperties": false
            }),
            Some(json!({
                "type": "object",
                "properties": {
                    "applied": { "type": "boolean" },
                    "preset": { "type": ["string", "null"] },
                    "orbit_yaw_deg": { "type": ["number", "null"] },
                    "orbit_pitch_deg": { "type": ["number", "null"] },
                    "zoom_factor": { "type": ["number", "null"] },
                    "focus_body_id": { "type": ["integer", "null"] },
                    "reason": { "type": ["string", "null"] }
                },
                "required": ["applied"]
            })),
            mutating_annotations(true),
            move |params, _ctx| {
                let eng = eng.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    let cmd = CameraCommand {
                        preset: optional_str(&params_owned, "preset").map(str::to_owned),
                        orbit_yaw_deg: optional_f64(&params_owned, "orbit_yaw_deg"),
                        orbit_pitch_deg: optional_f64(&params_owned, "orbit_pitch_deg"),
                        zoom_factor: optional_f64(&params_owned, "zoom_factor"),
                        focus_body_id: optional_u64(&params_owned, "focus_body_id"),
                        reason: optional_str(&params_owned, "reason").map(str::to_owned),
                    };
                    let initial_view = eng.active_view().await;
                    let res = eng
                        .apply_camera_command(cmd.clone())
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    if let Some(ctrl) = eng.live_controller() {
                        let mut base_view = initial_view;
                        if let Some(body_id) = cmd.focus_body_id {
                            let focus_res = ctrl
                                .dispatch(StudioAction::ViewFocusBody { body_id })
                                .await
                                .map_err(|reason| AxpError::JobSpawn { reason })?;
                            if let Some(state) = &focus_res.state {
                                base_view = state.active_view.clone();
                            }
                        }
                        if let Some(preset) = &cmd.preset {
                            let action = if preset.eq_ignore_ascii_case("fit") {
                                StudioAction::ViewFit
                            } else {
                                StudioAction::ViewStandard {
                                    view: preset.clone(),
                                }
                            };
                            let preset_res = ctrl
                                .dispatch(action)
                                .await
                                .map_err(|reason| AxpError::JobSpawn { reason })?;
                            if let Some(state) = &preset_res.state {
                                base_view = state.active_view.clone();
                            } else if !preset.eq_ignore_ascii_case("fit") {
                                snap_view_for_preset(&mut base_view, preset);
                            }
                        }
                        if cmd.orbit_yaw_deg.is_some()
                            || cmd.orbit_pitch_deg.is_some()
                            || cmd.zoom_factor.is_some()
                        {
                            let (eye, target) = compute_orbited_camera(
                                base_view.eye_mm,
                                base_view.target_mm,
                                cmd.orbit_yaw_deg,
                                cmd.orbit_pitch_deg,
                                cmd.zoom_factor,
                            );
                            let cam_res = ctrl
                                .dispatch(StudioAction::ViewCamera { eye, target })
                                .await
                                .map_err(|reason| AxpError::JobSpawn { reason })?;
                            if let Some(state) = &cam_res.state {
                                base_view = state.active_view.clone();
                            } else {
                                base_view.eye_mm = eye;
                                base_view.target_mm = target;
                            }
                        }
                        eng.set_active_view(base_view).await;
                    }
                    InProcessOutput::json(&res)
                })
            }
        );
    }

    // 5. calibr.param.set
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.param.set",
            "Set or update a named parametric expression with dry-run diff and revision check",
            "calibr.param.set(name: string, value: string): CommitOutcome",
            json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "value": { "type": "string" }
                },
                "required": ["name", "value"],
                "additionalProperties": false
            }),
            None,
            mutating_annotations(true),
            move |params, ctx| {
                let eng = eng.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    let name = required_string(&params_owned, "name")?.to_owned();
                    let value = required_string(&params_owned, "value")?.to_owned();
                    if ctx.dry_run {
                        let patch = CstPatch::single(PatchOp::UpsertParam {
                            name: name.clone(),
                            expr: value.clone(),
                        });
                        let preview = eng
                            .preview_patch(patch, None)
                            .await
                            .map_err(CalibrAxpError::into_axp_error)?;
                        return InProcessOutput::json(&preview);
                    }
                    if let Some(ctrl) = eng.live_controller() {
                        let res = ctrl
                            .dispatch(StudioAction::ParamSet {
                                name: name.clone(),
                                value: value.clone(),
                            })
                            .await
                            .map_err(|reason| AxpError::JobSpawn { reason })?;
                        return output_from_live_data(
                            json!({
                                "action": "param_set",
                                "name": name,
                                "value": value,
                                "live_synced": true,
                            }),
                            &res,
                        );
                    }
                    let patch = CstPatch::single(PatchOp::UpsertParam {
                        name: name.clone(),
                        expr: value.clone(),
                    });
                    let outcome = eng
                        .commit_patch(patch, format!("set param {name} = {value}"), None)
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    let out = InProcessOutput::json(&outcome)?
                        .with_revision(outcome.revision_tag)
                        .with_undo_token(outcome.undo_token);
                    Ok(out)
                })
            }
        );
    }

    // 6. calibr.doc.undo
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.doc.undo",
            "Revert the most recent committed parametric edit from the session history stack",
            "calibr.doc.undo(): UndoResult",
            empty_object_schema(),
            None,
            mutating_annotations(false),
            move |_params, ctx| {
                let eng = eng.clone();
                Box::pin(async move {
                    if !ctx.dry_run
                        && let Some(ctrl) = eng.live_controller()
                    {
                        let res = ctrl
                            .dispatch(StudioAction::DocUndo)
                            .await
                            .map_err(|reason| AxpError::JobSpawn { reason })?;
                        return output_from_live_data(
                            json!({
                                "action": "undo",
                                "live_synced": true,
                                "result": res,
                            }),
                            &res,
                        );
                    }
                    let val = eng
                        .undo(ctx.dry_run, None)
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    let mut out = InProcessOutput::json(&val)?;
                    if !ctx.dry_run
                        && let Some(rev) = val.get("revision_tag").and_then(Value::as_str)
                    {
                        out = out.with_revision(rev);
                    }
                    Ok(out)
                })
            }
        );
    }

    // 7. calibr.doc.redo
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.doc.redo",
            "Reapply the last reverted parametric edit from the session redo stack",
            "calibr.doc.redo(): RedoResult",
            empty_object_schema(),
            None,
            mutating_annotations(false),
            move |_params, ctx| {
                let eng = eng.clone();
                Box::pin(async move {
                    if !ctx.dry_run
                        && let Some(ctrl) = eng.live_controller()
                    {
                        let res = ctrl
                            .dispatch(StudioAction::DocRedo)
                            .await
                            .map_err(|reason| AxpError::JobSpawn { reason })?;
                        return output_from_live_data(
                            json!({
                                "action": "redo",
                                "live_synced": true,
                                "result": res,
                            }),
                            &res,
                        );
                    }
                    let val = eng
                        .redo(ctx.dry_run, None)
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    let mut out = InProcessOutput::json(&val)?;
                    if !ctx.dry_run
                        && let Some(rev) = val.get("revision_tag").and_then(Value::as_str)
                    {
                        out = out.with_revision(rev);
                    }
                    Ok(out)
                })
            }
        );
    }

    // 8. calibr.feature.extrude
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.feature.extrude",
            "Insert a linear solid extrusion feature from a profile and distance expression",
            "calibr.feature.extrude(name: string, distance: string, body_id?: integer): CommitOutcome",
            feature_extrude_input_schema(),
            None,
            mutating_annotations(false),
            move |params, ctx| {
                let eng = eng.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    let name = required_string(&params_owned, "name")?.to_owned();
                    let body_id = optional_u64(&params_owned, "body_id");
                    let feat_params = extract_feature_params(&params_owned, &["name", "body_id"]);
                    if ctx.dry_run {
                        let patch = eng
                            .build_insert_feature_patch(
                                "extrude",
                                name.clone(),
                                body_id,
                                feat_params,
                            )
                            .await;
                        let preview = eng
                            .preview_patch(patch, None)
                            .await
                            .map_err(CalibrAxpError::into_axp_error)?;
                        return InProcessOutput::json(&preview);
                    }
                    if let Some(ctrl) = eng.live_controller() {
                        let res = ctrl
                            .dispatch(StudioAction::FeatureInsert {
                                kind: "extrude".to_owned(),
                                name: name.clone(),
                                body_id,
                                params: feat_params,
                            })
                            .await
                            .map_err(|reason| AxpError::JobSpawn { reason })?;
                        return output_from_live_data(
                            json!({
                                "action": "feature_insert",
                                "kind": "extrude",
                                "name": name,
                                "live_synced": true,
                            }),
                            &res,
                        );
                    }
                    let patch = eng
                        .build_insert_feature_patch("extrude", name.clone(), body_id, feat_params)
                        .await;
                    let outcome = eng
                        .commit_patch(patch, format!("insert extrude `{name}`"), None)
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    Ok(InProcessOutput::json(&outcome)?
                        .with_revision(outcome.revision_tag)
                        .with_undo_token(outcome.undo_token))
                })
            }
        );
    }

    // 9. calibr.feature.hole
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.feature.hole",
            "Insert a drilled, counterbored, or countersunk hole feature on a target body",
            "calibr.feature.hole(name: string, diameter: string, body_id?: integer): CommitOutcome",
            feature_hole_input_schema(),
            None,
            mutating_annotations(false),
            move |params, ctx| {
                let eng = eng.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    let name = required_string(&params_owned, "name")?.to_owned();
                    let body_id = optional_u64(&params_owned, "body_id");
                    let feat_params = extract_feature_params(&params_owned, &["name", "body_id"]);
                    if ctx.dry_run {
                        let patch = eng
                            .build_insert_feature_patch("hole", name.clone(), body_id, feat_params)
                            .await;
                        let preview = eng
                            .preview_patch(patch, None)
                            .await
                            .map_err(CalibrAxpError::into_axp_error)?;
                        return InProcessOutput::json(&preview);
                    }
                    if let Some(ctrl) = eng.live_controller() {
                        let res = ctrl
                            .dispatch(StudioAction::FeatureInsert {
                                kind: "hole".to_owned(),
                                name: name.clone(),
                                body_id,
                                params: feat_params,
                            })
                            .await
                            .map_err(|reason| AxpError::JobSpawn { reason })?;
                        return output_from_live_data(
                            json!({
                                "action": "feature_insert",
                                "kind": "hole",
                                "name": name,
                                "live_synced": true,
                            }),
                            &res,
                        );
                    }
                    let patch = eng
                        .build_insert_feature_patch("hole", name.clone(), body_id, feat_params)
                        .await;
                    let outcome = eng
                        .commit_patch(patch, format!("insert hole `{name}`"), None)
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    Ok(InProcessOutput::json(&outcome)?
                        .with_revision(outcome.revision_tag)
                        .with_undo_token(outcome.undo_token))
                })
            }
        );
    }

    // 10. calibr.feature.fillet
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.feature.fillet",
            "Insert a rolling-ball edge fillet feature with a target radius on a solid body",
            "calibr.feature.fillet(name: string, radius: string, body_id?: integer): CommitOutcome",
            feature_fillet_input_schema(),
            None,
            mutating_annotations(false),
            move |params, ctx| {
                let eng = eng.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    let name = required_string(&params_owned, "name")?.to_owned();
                    let body_id = optional_u64(&params_owned, "body_id");
                    let feat_params = extract_feature_params(&params_owned, &["name", "body_id"]);
                    if ctx.dry_run {
                        let patch = eng
                            .build_insert_feature_patch(
                                "fillet",
                                name.clone(),
                                body_id,
                                feat_params,
                            )
                            .await;
                        let preview = eng
                            .preview_patch(patch, None)
                            .await
                            .map_err(CalibrAxpError::into_axp_error)?;
                        return InProcessOutput::json(&preview);
                    }
                    if let Some(ctrl) = eng.live_controller() {
                        let res = ctrl
                            .dispatch(StudioAction::FeatureInsert {
                                kind: "fillet".to_owned(),
                                name: name.clone(),
                                body_id,
                                params: feat_params,
                            })
                            .await
                            .map_err(|reason| AxpError::JobSpawn { reason })?;
                        return output_from_live_data(
                            json!({
                                "action": "feature_insert",
                                "kind": "fillet",
                                "name": name,
                                "live_synced": true,
                            }),
                            &res,
                        );
                    }
                    let patch = eng
                        .build_insert_feature_patch("fillet", name.clone(), body_id, feat_params)
                        .await;
                    let outcome = eng
                        .commit_patch(patch, format!("insert fillet `{name}`"), None)
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    Ok(InProcessOutput::json(&outcome)?
                        .with_revision(outcome.revision_tag)
                        .with_undo_token(outcome.undo_token))
                })
            }
        );
    }

    // 11. calibr.sim.fea
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.sim.fea",
            "Run linear static tetrahedral finite-element analysis with progress reporting",
            "calibr.sim.fea(body_id?: integer, target_edge_mm?: number, load_newtons?: number): FeaSummary",
            json!({
                "type": "object",
                "properties": {
                    "body_id": { "type": "integer", "minimum": 1 },
                    "target_edge_mm": { "type": "number", "exclusiveMinimum": 0 },
                    "load_newtons": { "type": "number" }
                },
                "additionalProperties": false
            }),
            None,
            read_only_annotations(),
            move |params, ctx| {
                let eng = eng.clone();
                let body_id = optional_u64(params, "body_id");
                let target_edge_mm = optional_f64(params, "target_edge_mm").unwrap_or(5.0);
                let load_newtons = optional_f64(params, "load_newtons").unwrap_or(1000.0);
                Box::pin(async move {
                    let summary = eng
                        .run_static_fea(
                            body_id,
                            target_edge_mm,
                            load_newtons,
                            ctx.emitter,
                            ctx.cancel_token,
                        )
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    InProcessOutput::json(&summary)
                })
            }
        );
    }

    // 11b. calibr.sim.optimize
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.sim.optimize",
            "Run closed-loop FP64 CAD-FEA optimization for FOS, displacement, and mass goals as a dry-run review proposal",
            "calibr.sim.optimize(min_fos?: number, max_disp_mm?: number, max_mass_g?: number, target_param?: string, max_iters?: integer, material?: string, load_newtons?: number, fixed_set?: string, load_set?: string, target_edge_mm?: number): OptimizeOutcome",
            optimize_design_input_schema(),
            None,
            read_only_annotations(),
            move |params, ctx| {
                let eng = eng.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    crate::workflows_optimize::execute_sim_optimize_cap(
                        &eng,
                        &params_owned,
                        ctx.emitter,
                        ctx.cancel_token,
                    )
                    .await
                })
            }
        );
    }

    // 12. calibr.io.export
    {
        let eng = engine.clone();
        let write_root_override = confinement.write_root.clone();
        register_cap!(
            builder,
            "calibr.io.export",
            "Export all evaluated solid bodies (or a specific body_id) to STL, OBJ, 3MF, or STEP inside workspace",
            "calibr.io.export(format: string, path: string, body_id?: integer): ExportResult",
            json!({
                "type": "object",
                "properties": {
                    "format": {
                        "type": "string",
                        "enum": ["stl", "obj", "3mf", "step", "STL", "OBJ", "3MF", "STEP"]
                    },
                    "path": { "type": "string" },
                    "body_id": { "type": "integer", "minimum": 1 }
                },
                "required": ["format", "path"],
                "additionalProperties": false
            }),
            None,
            mutating_annotations(false),
            move |params, ctx| {
                let eng = eng.clone();
                let write_root_override = write_root_override.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    let format = required_string(&params_owned, "format")?.to_owned();
                    let raw_path = required_string(&params_owned, "path")?.to_owned();
                    let body_id = optional_u64(&params_owned, "body_id");
                    let write_root = resolve_workspace_root(
                        write_root_override.as_deref(),
                        ctx.workspace.as_ref(),
                    )?;
                    let output_path = resolve_workspace_output_path(&write_root, &raw_path)?;
                    require_fs_grant(enforce_fs_grants, &ctx, &output_path, true)?;
                    let summary = eng
                        .export_file(&format, &output_path, body_id)
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    let mut payload = json!({
                        "format": format,
                        "path": output_path.display().to_string(),
                        "byte_len": summary.byte_len,
                        "units": summary.units,
                        "body_count": summary.body_count,
                        "triangle_count": summary.triangle_count,
                        "bbox_mm": summary.bbox_mm,
                        "lod": summary.lod,
                        "watertight": summary.watertight,
                    });
                    if let Some(ref emitter) = ctx.emitter
                        && let Ok(bytes) = std::fs::read(&output_path)
                    {
                        let media_type = match format.to_ascii_lowercase().as_str() {
                            "stl" => "model/stl",
                            "obj" => "model/obj",
                            "3mf" => "model/3mf",
                            "step" => "application/step",
                            _ => "application/octet-stream",
                        };
                        let meta = emitter.emit_artifact(media_type, Bytes::from(bytes))?;
                        payload["artifact_id"] = json!(meta.id);
                    }
                    InProcessOutput::json(&payload)
                })
            }
        );
    }

    // 13. calibr.doc.reset (destructive — requires explicit approval)
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.doc.reset",
            "Clear all model features and history after explicit caller approval",
            "calibr.doc.reset(): ResetResult",
            empty_object_schema(),
            None,
            destructive_approval_annotations(),
            move |_params, ctx| {
                let eng = eng.clone();
                Box::pin(async move {
                    if ctx.dry_run {
                        let rev = eng.revision().await;
                        return InProcessOutput::json(&json!({
                            "dry_run": true,
                            "action": "reset",
                            "current_revision": rev,
                            "impact": "Clears all model features, sketches, drawing sheets, and undo history.",
                        }));
                    }

                    let emitter = ctx.emitter.ok_or_else(|| AxpError::JobSpawn {
                        reason: "destructive reset requires an active approval emitter".to_owned(),
                    })?;
                    let approval = emitter
                        .request_approval(
                            "Reset active Calibr document",
                            "Clears all features, parameters, drawings, and undo history.",
                            None,
                        )
                        .await?;
                    match approval.decision {
                        ApprovalDecision::Approve => {
                            if let Some(ctrl) = eng.live_controller() {
                                let res = ctrl
                                    .dispatch(StudioAction::DocReset)
                                    .await
                                    .map_err(|reason| AxpError::JobSpawn { reason })?;
                                return output_from_live_data(
                                    json!({
                                        "approved": true,
                                        "reset": true,
                                        "live_synced": true,
                                    }),
                                    &res,
                                );
                            }
                            let (rev, rev_tag) = eng
                                .reset_document()
                                .await
                                .map_err(CalibrAxpError::into_axp_error)?;
                            Ok(InProcessOutput::json(&json!({
                                "approved": true,
                                "reset": true,
                                "revision": rev,
                                "revision_tag": rev_tag,
                            }))?
                            .with_revision(rev_tag))
                        }
                        ApprovalDecision::Reject => InProcessOutput::json(&json!({
                            "approved": false,
                            "reset": false,
                        })),
                    }
                })
            }
        );
    }

    // 14. calibr.doc.apply_cst
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.doc.apply_cst",
            "Parse and evaluate a full .calibr CST document with optional dry-run preview and undoable commit",
            "calibr.doc.apply_cst(cst: string, dry_run?: boolean): ApplyCstResult",
            json!({
                "type": "object",
                "properties": {
                    "cst": { "type": "string" },
                    "dry_run": { "type": "boolean" }
                },
                "required": ["cst"],
                "additionalProperties": false
            }),
            None,
            mutating_annotations(false),
            move |params, ctx| {
                let eng = eng.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    let cst = required_string(&params_owned, "cst")?.to_owned();
                    let param_dry = optional_bool(&params_owned, "dry_run")?.unwrap_or(false);
                    let dry_run = ctx.dry_run || param_dry;
                    if !dry_run && let Some(ctrl) = eng.live_controller() {
                        let res = ctrl
                            .dispatch(StudioAction::DocApplyCst { cst_source: cst })
                            .await
                            .map_err(|reason| AxpError::JobSpawn { reason })?;
                        return output_from_live_data(
                            json!({
                                "action": "doc_apply_cst",
                                "live_synced": true,
                            }),
                            &res,
                        );
                    }
                    let val = eng
                        .apply_cst(&cst, dry_run, None)
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    let mut out = InProcessOutput::json(&val)?;
                    if !dry_run {
                        if let Some(rev) = val.get("revision_tag").and_then(Value::as_str) {
                            out = out.with_revision(rev);
                        }
                        if let Some(tok) = val.get("undo_token").and_then(Value::as_str) {
                            out = out.with_undo_token(tok);
                        }
                    }
                    Ok(out)
                })
            }
        );
    }

    // 15. calibr.doc.history
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.doc.history",
            "Return the feature tree, parameter table, active item metadata, and undo/redo depth",
            "calibr.doc.history(): DocumentHistory",
            empty_object_schema(),
            None,
            read_only_annotations(),
            move |_params, _ctx| {
                let eng = eng.clone();
                Box::pin(async move {
                    let history = eng.document_history().await;
                    InProcessOutput::json(&history)
                })
            }
        );
    }

    // 16. calibr.material.assign
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.material.assign",
            "List or assign a matlr engineering solid preset and recalculate body mass properties",
            "calibr.material.assign(preset: string, body_id?: integer): MaterialAssignResult",
            json!({
                "type": "object",
                "properties": {
                    "preset": { "type": "string" },
                    "body_id": { "type": "integer", "minimum": 1 }
                },
                "required": ["preset"],
                "additionalProperties": false
            }),
            None,
            mutating_annotations(true),
            move |params, _ctx| {
                let eng = eng.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    let preset = required_string(&params_owned, "preset")?.to_owned();
                    let body_id = optional_u64(&params_owned, "body_id");
                    let is_list =
                        preset.trim().eq_ignore_ascii_case("list") || preset.trim() == "?";
                    if !is_list && let Some(ctrl) = eng.live_controller() {
                        let res = ctrl
                            .dispatch(StudioAction::MaterialAssign {
                                preset: preset.clone(),
                                body_id,
                            })
                            .await
                            .map_err(|reason| AxpError::JobSpawn { reason })?;
                        return output_from_live_data(
                            json!({
                                "action": "material_assign",
                                "preset": preset,
                                "body_id": body_id,
                                "live_synced": true,
                            }),
                            &res,
                        );
                    }
                    let res = eng
                        .assign_material(&preset, body_id)
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    let mut out = InProcessOutput::json(&res)?;
                    if let Some(rev) = res.get("revision_tag").and_then(Value::as_str) {
                        out = out.with_revision(rev);
                    }
                    Ok(out)
                })
            }
        );
    }

    // 17. calibr.assembly.mate
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.assembly.mate",
            "Create and solve a 3D assembly mate (coincident, concentric, distance, parallel, perpendicular) and report DOF",
            "calibr.assembly.mate(part_a: string, part_b: string, mate_kind: string, offset_mm?: number): AssemblyMateResult",
            json!({
                "type": "object",
                "properties": {
                    "part_a": { "type": "string" },
                    "part_b": { "type": "string" },
                    "mate_kind": {
                        "type": "string",
                        "enum": ["coincident", "concentric", "distance", "parallel", "perpendicular"]
                    },
                    "offset_mm": { "type": "number" }
                },
                "required": ["part_a", "part_b", "mate_kind"],
                "additionalProperties": false
            }),
            None,
            mutating_annotations(false),
            move |params, _ctx| {
                let eng = eng.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    let part_a = required_string(&params_owned, "part_a")?.to_owned();
                    let part_b = required_string(&params_owned, "part_b")?.to_owned();
                    let mate_kind = required_string(&params_owned, "mate_kind")?.to_owned();
                    let offset_mm = optional_f64(&params_owned, "offset_mm");
                    if let Some(ctrl) = eng.live_controller() {
                        let res = ctrl
                            .dispatch(StudioAction::AssemblyAddMate {
                                part_a: Some(part_a.clone()),
                                part_b: Some(part_b.clone()),
                                mate_kind: Some(mate_kind.clone()),
                                offset_mm,
                            })
                            .await
                            .map_err(|reason| AxpError::JobSpawn { reason })?;
                        return output_from_live_data(
                            json!({
                                "action": "assembly_add_mate",
                                "part_a": part_a,
                                "part_b": part_b,
                                "mate_kind": mate_kind,
                                "offset_mm": offset_mm,
                                "live_synced": true,
                            }),
                            &res,
                        );
                    }
                    let res = eng
                        .assembly_mate(&part_a, &part_b, &mate_kind, offset_mm)
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    let mut out = InProcessOutput::json(&res)?;
                    if let Some(rev) = res.get("revision_tag").and_then(Value::as_str) {
                        out = out.with_revision(rev);
                    }
                    Ok(out)
                })
            }
        );
    }

    // 18. calibr.assembly.interference
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.assembly.interference",
            "Run exact B-Rep clearance and volumetric interference checks across active bodies",
            "calibr.assembly.interference(): InterferenceSummary",
            empty_object_schema(),
            None,
            read_only_annotations(),
            move |_params, _ctx| {
                let eng = eng.clone();
                Box::pin(async move {
                    if let Some(ctrl) = eng.live_controller() {
                        let res = ctrl
                            .dispatch(StudioAction::AssemblyCheckInterference)
                            .await
                            .map_err(|reason| AxpError::JobSpawn { reason })?;
                        return output_from_live_data(
                            json!({
                                "action": "assembly_check_interference",
                                "live_synced": true,
                            }),
                            &res,
                        );
                    }
                    let res = eng
                        .assembly_interference()
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    InProcessOutput::json(&res)
                })
            }
        );
    }

    // 19. calibr.sim.cfd
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.sim.cfd",
            "Run cfdr fluid analysis (pipe 1D network, aero VLM, or thermal LBM) on active model bounds",
            "calibr.sim.cfd(mode?: string, inlet_velocity_m_s?: number, fluid?: string): CfdSummary",
            json!({
                "type": "object",
                "properties": {
                    "mode": { "type": "string", "enum": ["pipe", "aero", "thermal"] },
                    "inlet_velocity_m_s": { "type": "number", "exclusiveMinimum": 0 },
                    "fluid": { "type": "string" }
                },
                "additionalProperties": false
            }),
            None,
            read_only_annotations(),
            move |params, ctx| {
                let eng = eng.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    let mode = optional_str(&params_owned, "mode").map(str::to_owned);
                    let vel = optional_f64(&params_owned, "inlet_velocity_m_s");
                    let fluid = optional_str(&params_owned, "fluid").map(str::to_owned);
                    let res = eng
                        .run_cfd(mode.as_deref(), vel, fluid.as_deref(), ctx.emitter.as_ref())
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    InProcessOutput::json(&res)
                })
            }
        );
    }

    // 20. calibr.sim.mbd
    {
        let eng = engine.clone();
        register_cap!(
            builder,
            "calibr.sim.mbd",
            "Run calibr-mbd rigid-body dynamics simulation on active evaluated bodies",
            "calibr.sim.mbd(duration_s?: number, gravity_m_s2?: number): MbdSummary",
            json!({
                "type": "object",
                "properties": {
                    "duration_s": { "type": "number", "exclusiveMinimum": 0, "maximum": 60 },
                    "gravity_m_s2": { "type": "number" }
                },
                "additionalProperties": false
            }),
            None,
            read_only_annotations(),
            move |params, ctx| {
                let eng = eng.clone();
                let duration_s = optional_f64(params, "duration_s");
                let gravity_m_s2 = optional_f64(params, "gravity_m_s2");
                Box::pin(async move {
                    let res = eng
                        .run_mbd(duration_s, gravity_m_s2, ctx.emitter.as_ref())
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    InProcessOutput::json(&res)
                })
            }
        );
    }

    // 21. calibr.drawing.generate
    {
        let eng = engine.clone();
        let write_root_override = confinement.write_root.clone();
        register_cap!(
            builder,
            "calibr.drawing.generate",
            "Project orthographic and isometric 2D views with title block and optional SVG/DXF/PDF export",
            "calibr.drawing.generate(title?: string, format?: string, path?: string): DrawingGenerateResult",
            json!({
                "type": "object",
                "properties": {
                    "title": { "type": "string" },
                    "format": { "type": "string", "enum": ["svg", "dxf", "pdf"] },
                    "path": { "type": "string" }
                },
                "additionalProperties": false
            }),
            None,
            mutating_annotations(true),
            move |params, ctx| {
                let eng = eng.clone();
                let write_root_override = write_root_override.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    let title = optional_str(&params_owned, "title").map(str::to_owned);
                    let format = optional_str(&params_owned, "format").map(str::to_owned);
                    let output_path = match optional_str(&params_owned, "path") {
                        Some(raw) => {
                            let write_root = resolve_workspace_root(
                                write_root_override.as_deref(),
                                ctx.workspace.as_ref(),
                            )?;
                            let path = resolve_workspace_output_path(&write_root, raw)?;
                            require_fs_grant(enforce_fs_grants, &ctx, &path, true)?;
                            Some(path)
                        }
                        None => None,
                    };
                    if let Some(ctrl) = eng.live_controller() {
                        let export_path = output_path.as_ref().map(|p| p.display().to_string());
                        let res = ctrl
                            .dispatch(StudioAction::DrawingGenerate {
                                include_section: false,
                                include_dims: None,
                                show_title_block: None,
                                export_format: format.clone(),
                                export_path: export_path.clone(),
                            })
                            .await
                            .map_err(|reason| AxpError::JobSpawn { reason })?;
                        return output_from_live_data(
                            json!({
                                "action": "drawing_generate",
                                "title": title,
                                "format": format.unwrap_or_else(|| "svg".to_owned()),
                                "path": export_path,
                                "live_synced": true,
                            }),
                            &res,
                        );
                    }
                    let mut res = eng
                        .generate_drawing(
                            title.as_deref(),
                            format.as_deref(),
                            output_path.as_deref(),
                        )
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    if let Some(ref path) = output_path
                        && let Some(ref emitter) = ctx.emitter
                        && let Ok(bytes) = std::fs::read(path)
                    {
                        let media_type =
                            match format.as_deref().map(str::to_ascii_lowercase).as_deref() {
                                Some("dxf") => "application/dxf",
                                Some("pdf") => "application/pdf",
                                _ => "image/svg+xml",
                            };
                        let meta = emitter.emit_artifact(media_type, Bytes::from(bytes))?;
                        if let Some(obj) = res.as_object_mut() {
                            obj.insert("artifact_id".to_owned(), json!(meta.id));
                        }
                    }
                    let mut out = InProcessOutput::json(&res)?;
                    if let Some(rev) = res.get("revision_tag").and_then(Value::as_str) {
                        out = out.with_revision(rev);
                    }
                    Ok(out)
                })
            }
        );
    }

    // 22. calibr.cam.generate
    {
        let eng = engine.clone();
        let write_root_override = confinement.write_root.clone();
        register_cap!(
            builder,
            "calibr.cam.generate",
            "Generate 2.5D roughing and 3-axis finishing CNC toolpaths and optional Fanuc G-code .nc output",
            "calibr.cam.generate(tool_diameter_mm?: number, stepdown_mm?: number, feed_mm_min?: number, path?: string): CamGenerateResult",
            json!({
                "type": "object",
                "properties": {
                    "tool_diameter_mm": { "type": "number", "exclusiveMinimum": 0 },
                    "stepdown_mm": { "type": "number", "exclusiveMinimum": 0 },
                    "feed_mm_min": { "type": "number", "exclusiveMinimum": 0 },
                    "path": { "type": "string" }
                },
                "additionalProperties": false
            }),
            None,
            mutating_annotations(false),
            move |params, ctx| {
                let eng = eng.clone();
                let write_root_override = write_root_override.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    let tool_d = optional_f64(&params_owned, "tool_diameter_mm");
                    let stepdown = optional_f64(&params_owned, "stepdown_mm");
                    let feed = optional_f64(&params_owned, "feed_mm_min");
                    let output_path = match optional_str(&params_owned, "path") {
                        Some(raw) => {
                            let write_root = resolve_workspace_root(
                                write_root_override.as_deref(),
                                ctx.workspace.as_ref(),
                            )?;
                            let path = resolve_workspace_output_path(&write_root, raw)?;
                            require_fs_grant(enforce_fs_grants, &ctx, &path, true)?;
                            Some(path)
                        }
                        None => None,
                    };
                    let mut res = eng
                        .generate_cam(
                            tool_d,
                            stepdown,
                            feed,
                            output_path.as_deref(),
                            ctx.emitter.as_ref(),
                        )
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    if let Some(ref path) = output_path
                        && let Some(ref emitter) = ctx.emitter
                        && let Ok(bytes) = std::fs::read(path)
                    {
                        let meta = emitter.emit_artifact("text/x-gcode", Bytes::from(bytes))?;
                        if let Some(obj) = res.as_object_mut() {
                            obj.insert("artifact_id".to_owned(), json!(meta.id));
                        }
                    }
                    InProcessOutput::json(&res)
                })
            }
        );
    }

    // 23. calibr.io.import
    {
        let eng = engine.clone();
        let read_root_override = confinement.read_root.clone();
        register_cap!(
            builder,
            "calibr.io.import",
            "Import .calibr, .step/.stp, .fcstd, .3dm, .f3d/.f3z, .stl, .obj, or .3mf files into the document",
            "calibr.io.import(path: string): ImportResult",
            json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
            None,
            mutating_annotations(false),
            move |params, ctx| {
                let eng = eng.clone();
                let read_root_override = read_root_override.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    let raw_path = required_string(&params_owned, "path")?;
                    let read_root = resolve_workspace_root(
                        read_root_override.as_deref(),
                        ctx.workspace.as_ref(),
                    )?;
                    let input_path = resolve_workspace_input_path(&read_root, raw_path)?;
                    require_fs_grant(enforce_fs_grants, &ctx, &input_path, false)?;
                    if let Some(ctrl) = eng.live_controller() {
                        let (ext, cst, imported_bodies, imported_features) =
                            crate::workflows::parse_import_file_to_cst(&input_path)
                                .await
                                .map_err(CalibrAxpError::into_axp_error)?;
                        let res = ctrl
                            .dispatch(StudioAction::DocApplyCst { cst_source: cst })
                            .await
                            .map_err(|reason| AxpError::JobSpawn { reason })?;
                        let mut payload = json!({
                            "format": ext,
                            "path": input_path.display().to_string(),
                            "imported_bodies": imported_bodies,
                            "imported_features": imported_features,
                            "live_synced": true,
                        });
                        if let Some(rev) = res.data.get("revision") {
                            payload["revision"] = rev.clone();
                        }
                        if let Some(rev_tag) = res.data.get("revision_tag") {
                            payload["revision_tag"] = rev_tag.clone();
                        }
                        let mut out = InProcessOutput::json(&payload)?;
                        if let Some(rev) = res.data.get("revision_tag").and_then(Value::as_str) {
                            out = out.with_revision(rev);
                        }
                        if let Some(tok) = res.data.get("undo_token").and_then(Value::as_str) {
                            out = out.with_undo_token(tok);
                        }
                        return Ok(out);
                    }
                    let res = eng
                        .import_file(&input_path)
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    let mut out = InProcessOutput::json(&res)?;
                    if let Some(rev) = res.get("revision_tag").and_then(Value::as_str) {
                        out = out.with_revision(rev);
                    }
                    Ok(out)
                })
            }
        );
    }

    // 24. calibr.fs.list_files
    {
        let eng = engine.clone();
        let read_root_override = confinement.read_root;
        register_cap!(
            builder,
            "calibr.fs.list_files",
            "List CAD and project files inside the session workspace directory in deterministic sorted order",
            "calibr.fs.list_files(subdir?: string): WorkspaceFileList",
            json!({
                "type": "object",
                "properties": {
                    "subdir": { "type": "string" }
                },
                "additionalProperties": false
            }),
            None,
            read_only_annotations(),
            move |params, ctx| {
                let eng = eng.clone();
                let read_root_override = read_root_override.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    let subdir = optional_str(&params_owned, "subdir").map(str::to_owned);
                    let read_root = resolve_workspace_root(
                        read_root_override.as_deref(),
                        ctx.workspace.as_ref(),
                    )?;
                    let canonical_root =
                        std::fs::canonicalize(&read_root).unwrap_or_else(|_| read_root.clone());
                    let grant_target =
                        resolve_workspace_subdir(&canonical_root, subdir.as_deref())?;
                    require_fs_grant(enforce_fs_grants, &ctx, &grant_target, false)?;
                    let res = eng
                        .list_files(&read_root, subdir.as_deref())
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    InProcessOutput::json(&res)
                })
            }
        );
    }

    // 25. calibr.ui.action
    {
        let eng = engine;
        register_cap!(
            builder,
            "calibr.ui.action",
            "Dispatch a live Studio UI or modeling action (workspace, toolbar, sketch, feature builder, view)",
            "calibr.ui.action(action: string, ...): StudioActionResult",
            studio_action_input_schema(),
            Some(json!({
                "type": "object",
                "properties": {
                    "ok": { "type": "boolean" },
                    "summary": { "type": "string" },
                    "toast": { "type": ["string", "null"] },
                    "state": { "type": ["object", "null"] },
                    "data": {}
                },
                "required": ["ok", "summary"]
            })),
            mutating_annotations(false),
            move |params, _ctx| {
                let eng = eng.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    let action: StudioAction =
                        serde_json::from_value(params_owned).map_err(|err| {
                            AxpError::InvalidParams {
                                reason: format!("invalid StudioAction payload: {err}"),
                            }
                        })?;
                    let ctrl = eng.live_controller().ok_or_else(|| AxpError::JobSpawn {
                        reason: "calibr.ui.action requires an attached LiveStudioController (no live GUI attached)".to_owned(),
                    })?;
                    let res = ctrl
                        .dispatch(action)
                        .await
                        .map_err(|reason| AxpError::JobSpawn { reason })?;
                    InProcessOutput::json(&res)
                })
            }
        );
    }

    let provider = builder.build()?;
    Ok(Arc::new(provider))
}

pub(crate) fn output_from_live_data(
    fallback: Value,
    res: &crate::controller::StudioActionResult,
) -> Result<InProcessOutput, AxpError> {
    let payload = if res.data.is_object() {
        res.data.clone()
    } else {
        fallback
    };
    let mut out = InProcessOutput::json(&payload)?;
    if let Some(rev) = res.data.get("revision_tag").and_then(Value::as_str) {
        out = out.with_revision(rev);
    }
    if let Some(tok) = res.data.get("undo_token").and_then(Value::as_str) {
        out = out.with_undo_token(tok);
    }
    Ok(out)
}

fn compute_orbited_camera(
    eye: [f64; 3],
    target: [f64; 3],
    yaw_deg: Option<f64>,
    pitch_deg: Option<f64>,
    zoom_factor: Option<f64>,
) -> ([f64; 3], [f64; 3]) {
    let offset = [eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]];
    let mut radius = (offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2])
        .sqrt()
        .max(1.0);
    let mut theta = offset[1].atan2(offset[0]);
    let mut phi = (offset[2] / radius).clamp(-0.9999, 0.9999).asin();
    if let Some(yaw) = yaw_deg {
        theta += yaw.to_radians();
    }
    if let Some(pitch) = pitch_deg {
        phi = (phi + pitch.to_radians()).clamp(-1.55, 1.55);
    }
    if let Some(zoom) = zoom_factor {
        radius = (radius / zoom.clamp(0.2, 5.0)).max(0.5);
    }
    let cos_phi = phi.cos();
    let new_eye = [
        target[0] + radius * cos_phi * theta.cos(),
        target[1] + radius * cos_phi * theta.sin(),
        target[2] + radius * phi.sin(),
    ];
    (new_eye, target)
}

fn resolve_workspace_root(
    override_root: Option<&Path>,
    workspace: Option<&axp_core::Workspace>,
) -> Result<PathBuf, AxpError> {
    override_root
        .or_else(|| workspace.map(axp_core::Workspace::root))
        .map(Path::to_path_buf)
        .ok_or(AxpError::WorkspaceRequired)
}

fn resolve_workspace_subdir(root: &Path, subdir: Option<&str>) -> Result<PathBuf, AxpError> {
    let Some(raw) = subdir.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(root.to_path_buf());
    };
    let candidate = Path::new(raw);
    if candidate.is_absolute() {
        return Err(AxpError::InvalidParams {
            reason: format!("subdir `{raw}` must be relative to workspace root"),
        });
    }
    let mut resolved = root.to_path_buf();
    for comp in candidate.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::Normal(part) => resolved.push(part),
            std::path::Component::ParentDir
            | std::path::Component::RootDir
            | std::path::Component::Prefix(_) => {
                return Err(AxpError::InvalidParams {
                    reason: format!("subdir `{raw}` attempts path traversal outside workspace"),
                });
            }
        }
    }
    Ok(resolved)
}

fn require_fs_grant(
    enforce: bool,
    ctx: &axp_core::InvocationContext,
    target: &Path,
    write: bool,
) -> Result<(), AxpError> {
    if !enforce {
        return Ok(());
    }
    let abs_cap = if write {
        RuntimeCapability::FsWrite(target.to_path_buf())
    } else {
        RuntimeCapability::FsRead(target.to_path_buf())
    };
    if ctx.effective_capabilities.permits(&abs_cap) {
        return Ok(());
    }
    if let Some(ws) = ctx.workspace.as_ref() {
        let ws_root = std::fs::canonicalize(ws.root()).unwrap_or_else(|_| ws.root().to_path_buf());
        if let Ok(rel) = target.strip_prefix(&ws_root) {
            let rel_cap = if write {
                RuntimeCapability::FsWriteWorkspace(rel.to_path_buf())
            } else {
                RuntimeCapability::FsReadWorkspace(rel.to_path_buf())
            };
            if ctx.effective_capabilities.permits(&rel_cap) {
                return Ok(());
            }
        }
    }
    Err(AxpError::CapabilityDenied {
        required: if write {
            "fs.write($workspace)".to_owned()
        } else {
            "fs.read($workspace)".to_owned()
        },
    })
}

fn snap_view_for_preset(view: &mut crate::engine::ActiveViewSnapshot, preset: &str) {
    let dir = match preset.to_ascii_lowercase().as_str() {
        "front" => [0.0_f64, -1.0, 0.0],
        "back" => [0.0, 1.0, 0.0],
        "left" => [-1.0, 0.0, 0.0],
        "right" => [1.0, 0.0, 0.0],
        "top" => [0.0, 0.0, 1.0],
        "bottom" => [0.0, 0.0, -1.0],
        "iso" | "isometric" => {
            let inv = 1.0_f64 / 3.0_f64.sqrt();
            [inv, -inv, inv]
        }
        _ => return,
    };
    let offset = [
        view.eye_mm[0] - view.target_mm[0],
        view.eye_mm[1] - view.target_mm[1],
        view.eye_mm[2] - view.target_mm[2],
    ];
    let radius = (offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2])
        .sqrt()
        .max(1.0);
    view.eye_mm = [
        view.target_mm[0] + dir[0] * radius,
        view.target_mm[1] + dir[1] * radius,
        view.target_mm[2] + dir[2] * radius,
    ];
}
