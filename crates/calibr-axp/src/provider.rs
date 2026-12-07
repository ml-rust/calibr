//! In-process AXP provider registering Calibr's deterministic copilot and modeling capabilities.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use axp_core::{
    Error as AxpError, InProcessOutput, InProcessProvider, Provider, RuntimeCapability,
};
use axp_proto::{ApprovalDecision, CapabilityAnnotations};
use bytes::Bytes;
use calibr::model::{CstPatch, PatchOp};
use serde_json::{Value, json};

use crate::engine::CadSessionEngine;
use crate::error::CalibrAxpError;

/// Canonical list of all capability names exposed by the in-process `"calibr"` provider.
pub const CALIBR_CAPABILITY_NAMES: &[&str] = &[
    "calibr.review.drawing",
    "calibr.review.tooling",
    "calibr.tutor.diagnose",
    "calibr.hygiene.audit",
    "calibr.view.screenshot",
    "calibr.param.set",
    "calibr.doc.undo",
    "calibr.doc.redo",
    "calibr.feature.extrude",
    "calibr.feature.hole",
    "calibr.feature.fillet",
    "calibr.sim.fea",
    "calibr.io.export",
    "calibr.doc.reset",
];

/// Returns `RuntimeCapability::Tool(...)` grants for every Calibr in-process capability.
pub fn all_calibr_capabilities() -> Vec<RuntimeCapability> {
    CALIBR_CAPABILITY_NAMES
        .iter()
        .map(|name| RuntimeCapability::Tool((*name).to_owned()))
        .collect()
}

fn read_only_annotations() -> Option<CapabilityAnnotations> {
    Some(CapabilityAnnotations {
        read_only: true,
        destructive: false,
        idempotent: true,
        requires_approval: false,
    })
}

fn mutating_annotations(idempotent: bool) -> Option<CapabilityAnnotations> {
    Some(CapabilityAnnotations {
        read_only: false,
        destructive: false,
        idempotent,
        requires_approval: false,
    })
}

fn destructive_approval_annotations() -> Option<CapabilityAnnotations> {
    Some(CapabilityAnnotations {
        read_only: false,
        destructive: true,
        idempotent: false,
        requires_approval: true,
    })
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

fn optional_u64(params: &Value, field: &str) -> Option<u64> {
    params.get(field).and_then(Value::as_u64)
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

fn resolve_workspace_output_path(workspace_root: &Path, raw: &str) -> Result<PathBuf, AxpError> {
    let candidate = Path::new(raw);
    if candidate.is_absolute() {
        if !candidate.starts_with(workspace_root) {
            return Err(AxpError::WorkspaceViolation {
                path: candidate.to_path_buf(),
            });
        }
        return Ok(candidate.to_path_buf());
    }

    let mut resolved = workspace_root.to_path_buf();
    for comp in candidate.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(part) => resolved.push(part),
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(AxpError::WorkspaceViolation {
                    path: workspace_root.join(candidate),
                });
            }
        }
    }
    Ok(resolved)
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

/// Builds the in-process `"calibr"` [`Provider`] wired to `engine`.
pub fn build_calibr_provider(
    engine: CadSessionEngine,
) -> Result<Arc<dyn Provider>, CalibrAxpError> {
    let mut builder = InProcessProvider::builder("calibr");

    // 1. calibr.review.drawing (Pro Wedge #1)
    {
        let eng = engine.clone();
        builder = builder.capability_with_meta(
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
            },
        );
    }

    // 1b. calibr.review.tooling
    {
        let eng = engine.clone();
        builder = builder.capability_with_meta(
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
            },
        );
    }

    // 2. calibr.tutor.diagnose (Student Wedge #1)
    {
        let eng = engine.clone();
        builder = builder.capability_with_meta(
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
            },
        );
    }

    // 3. calibr.hygiene.audit
    {
        let eng = engine.clone();
        builder = builder.capability_with_meta(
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
            },
        );
    }

    // 4. calibr.view.screenshot
    {
        let eng = engine.clone();
        builder = builder.capability_with_meta(
            "calibr.view.screenshot",
            "Capture a viewport PNG snapshot and store it as a content-addressed AXP artifact",
            "calibr.view.screenshot(width?: integer, height?: integer): ArtifactMeta",
            json!({
                "type": "object",
                "properties": {
                    "width": { "type": "integer", "minimum": 1 },
                    "height": { "type": "integer", "minimum": 1 }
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
                    "height": { "type": "integer" }
                }
            })),
            read_only_annotations(),
            move |params, ctx| {
                let eng = eng.clone();
                let width =
                    u32::try_from(optional_u64(params, "width").unwrap_or(640)).unwrap_or(640);
                let height =
                    u32::try_from(optional_u64(params, "height").unwrap_or(480)).unwrap_or(480);
                Box::pin(async move {
                    let png_bytes = eng
                        .capture_screenshot(width, height)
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
                    }))
                })
            },
        );
    }

    // 5. calibr.param.set
    {
        let eng = engine.clone();
        builder = builder.capability_with_meta(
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
                    let patch = CstPatch::single(PatchOp::UpsertParam {
                        name: name.clone(),
                        expr: value.clone(),
                    });
                    if ctx.dry_run {
                        let preview = eng
                            .preview_patch(patch, None)
                            .await
                            .map_err(CalibrAxpError::into_axp_error)?;
                        return InProcessOutput::json(&preview);
                    }
                    let outcome = eng
                        .commit_patch(patch, format!("set param {name} = {value}"), None)
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    let out = InProcessOutput::json(&outcome)?
                        .with_revision(outcome.revision_tag)
                        .with_undo_token(outcome.undo_token);
                    Ok(out)
                })
            },
        );
    }

    // 6. calibr.doc.undo
    {
        let eng = engine.clone();
        builder = builder.capability_with_meta(
            "calibr.doc.undo",
            "Revert the most recent committed parametric edit from the session history stack",
            "calibr.doc.undo(): UndoResult",
            empty_object_schema(),
            None,
            mutating_annotations(false),
            move |_params, ctx| {
                let eng = eng.clone();
                Box::pin(async move {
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
            },
        );
    }

    // 7. calibr.doc.redo
    {
        let eng = engine.clone();
        builder = builder.capability_with_meta(
            "calibr.doc.redo",
            "Reapply the last reverted parametric edit from the session redo stack",
            "calibr.doc.redo(): RedoResult",
            empty_object_schema(),
            None,
            mutating_annotations(false),
            move |_params, ctx| {
                let eng = eng.clone();
                Box::pin(async move {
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
            },
        );
    }

    // 8. calibr.feature.extrude
    {
        let eng = engine.clone();
        builder = builder.capability_with_meta(
            "calibr.feature.extrude",
            "Insert a linear solid extrusion feature from a profile and distance expression",
            "calibr.feature.extrude(name: string, distance: string, body_id?: integer): CommitOutcome",
            json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "distance": { "type": "string" },
                    "body_id": { "type": "integer", "minimum": 1 }
                },
                "required": ["name", "distance"],
                "additionalProperties": true
            }),
            None,
            mutating_annotations(false),
            move |params, ctx| {
                let eng = eng.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    let name = required_string(&params_owned, "name")?.to_owned();
                    let body_id = optional_u64(&params_owned, "body_id");
                    let feat_params = extract_feature_params(&params_owned, &["name", "body_id"]);
                    let patch = eng
                        .build_insert_feature_patch("extrude", name.clone(), body_id, feat_params)
                        .await;
                    if ctx.dry_run {
                        let preview = eng
                            .preview_patch(patch, None)
                            .await
                            .map_err(CalibrAxpError::into_axp_error)?;
                        return InProcessOutput::json(&preview);
                    }
                    let outcome = eng
                        .commit_patch(patch, format!("insert extrude `{name}`"), None)
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    Ok(InProcessOutput::json(&outcome)?
                        .with_revision(outcome.revision_tag)
                        .with_undo_token(outcome.undo_token))
                })
            },
        );
    }

    // 9. calibr.feature.hole
    {
        let eng = engine.clone();
        builder = builder.capability_with_meta(
            "calibr.feature.hole",
            "Insert a drilled, counterbored, or countersunk hole feature on a target body",
            "calibr.feature.hole(name: string, diameter: string, body_id?: integer): CommitOutcome",
            json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "diameter": { "type": "string" },
                    "body_id": { "type": "integer", "minimum": 1 }
                },
                "required": ["name", "diameter"],
                "additionalProperties": true
            }),
            None,
            mutating_annotations(false),
            move |params, ctx| {
                let eng = eng.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    let name = required_string(&params_owned, "name")?.to_owned();
                    let body_id = optional_u64(&params_owned, "body_id");
                    let feat_params = extract_feature_params(&params_owned, &["name", "body_id"]);
                    let patch = eng
                        .build_insert_feature_patch("hole", name.clone(), body_id, feat_params)
                        .await;
                    if ctx.dry_run {
                        let preview = eng
                            .preview_patch(patch, None)
                            .await
                            .map_err(CalibrAxpError::into_axp_error)?;
                        return InProcessOutput::json(&preview);
                    }
                    let outcome = eng
                        .commit_patch(patch, format!("insert hole `{name}`"), None)
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    Ok(InProcessOutput::json(&outcome)?
                        .with_revision(outcome.revision_tag)
                        .with_undo_token(outcome.undo_token))
                })
            },
        );
    }

    // 10. calibr.feature.fillet
    {
        let eng = engine.clone();
        builder = builder.capability_with_meta(
            "calibr.feature.fillet",
            "Insert a rolling-ball edge fillet feature with a target radius on a solid body",
            "calibr.feature.fillet(name: string, radius: string, body_id?: integer): CommitOutcome",
            json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "radius": { "type": "string" },
                    "body_id": { "type": "integer", "minimum": 1 }
                },
                "required": ["name", "radius"],
                "additionalProperties": true
            }),
            None,
            mutating_annotations(false),
            move |params, ctx| {
                let eng = eng.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    let name = required_string(&params_owned, "name")?.to_owned();
                    let body_id = optional_u64(&params_owned, "body_id");
                    let feat_params = extract_feature_params(&params_owned, &["name", "body_id"]);
                    let patch = eng
                        .build_insert_feature_patch("fillet", name.clone(), body_id, feat_params)
                        .await;
                    if ctx.dry_run {
                        let preview = eng
                            .preview_patch(patch, None)
                            .await
                            .map_err(CalibrAxpError::into_axp_error)?;
                        return InProcessOutput::json(&preview);
                    }
                    let outcome = eng
                        .commit_patch(patch, format!("insert fillet `{name}`"), None)
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    Ok(InProcessOutput::json(&outcome)?
                        .with_revision(outcome.revision_tag)
                        .with_undo_token(outcome.undo_token))
                })
            },
        );
    }

    // 11. calibr.sim.fea
    {
        let eng = engine.clone();
        builder = builder.capability_with_meta(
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
            },
        );
    }

    // 12. calibr.io.export
    {
        let eng = engine.clone();
        builder = builder.capability_with_meta(
            "calibr.io.export",
            "Export the active evaluated solid body to STL, OBJ, 3MF, or STEP inside workspace",
            "calibr.io.export(format: string, path: string, body_id?: integer): ExportResult",
            json!({
                "type": "object",
                "properties": {
                    "format": { "type": "string" },
                    "path": { "type": "string" },
                    "body_id": { "type": "integer", "minimum": 1 }
                },
                "required": ["format", "path"],
                "additionalProperties": false
            }),
            None,
            read_only_annotations(),
            move |params, ctx| {
                let eng = eng.clone();
                let params_owned = params.clone();
                Box::pin(async move {
                    let format = required_string(&params_owned, "format")?.to_owned();
                    let raw_path = required_string(&params_owned, "path")?.to_owned();
                    let body_id = optional_u64(&params_owned, "body_id");
                    let output_path =
                        resolve_workspace_output_path(ctx.workspace.root(), &raw_path)?;
                    let byte_len = eng
                        .export_file(&format, &output_path, body_id)
                        .await
                        .map_err(CalibrAxpError::into_axp_error)?;
                    InProcessOutput::json(&json!({
                        "format": format,
                        "path": output_path.display().to_string(),
                        "byte_len": byte_len,
                    }))
                })
            },
        );
    }

    // 13. calibr.doc.reset (destructive — requires explicit approval)
    {
        let eng = engine;
        builder = builder.capability_with_meta(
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
            },
        );
    }

    let provider = builder.build()?;
    Ok(Arc::new(provider))
}
