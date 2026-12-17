//! Independent AXP `1.0.0` (with `0.2.0` fallback) oracle auditor and typed friction ticket emitter.

use std::collections::BTreeMap;
use std::io::Cursor;

use axp_proto::{ErrorDetail, ErrorKind, JobStartResponse, JobStatusProto, SessionAuditEventKind};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use crate::actor::{ActorError, ActorRunTrace, BlindActorSession};
use crate::scenario::{BboxOracleSpec, ScenarioSpec};

const AUDIT_SCREENSHOT_WIDTH: u32 = 640;
const AUDIT_SCREENSHOT_HEIGHT: u32 = 480;
const PNG_MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Failure category assigned to an emitted [`DogfoodTicket`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TicketCategory {
    /// B-Rep, boolean, tessellation, watertightness, or FEA solver defect.
    Kernel,
    /// Canonical `.calibr` CST parsing, auto-union, dependency, or naming defect.
    Cst,
    /// Viewport camera, PNG rendering, drawing generation, or Studio UI defect.
    Ui,
    /// AXP discovery, JSON schema validation, or capability response contract defect.
    AxpSchema,
    /// Unclear, missing, or misleading tool error diagnostic.
    ErrorMsg,
}

/// Typed friction or correctness ticket emitted when an oracle check or actor run fails.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DogfoodTicket {
    /// Root-cause domain of the detected defect.
    pub category: TicketCategory,
    /// Concise one-line description of the failure.
    pub summary: String,
    /// Concrete state, schema, or artifact evidence observed by the auditor.
    pub evidence: String,
}

/// Session-level tool friction metrics extracted from actor trace and AXP `session.audit`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrictionMetrics {
    /// Total jobs started during the actor session.
    pub total_jobs: usize,
    /// Number of jobs exiting non-zero, failing, or killed.
    pub failed_jobs: usize,
    /// Retry / failed call count reported by the actor run.
    pub retry_count: usize,
    /// Number of errors referencing schema or parameter validation defects.
    pub schema_errors: usize,
    /// Deterministic call counts keyed by capability name.
    pub tool_calls_by_capability: BTreeMap<String, usize>,
}

/// Result of a single deterministic oracle check performed by [`IndependentAuditor`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OracleCheckResult {
    /// Stable oracle check identifier (for example `"bodies"`, `"volume_mm3"`).
    pub name: String,
    /// `true` when the oracle requirement passed.
    pub passed: bool,
    /// Measured values or failure reason observed by the auditor.
    pub detail: String,
}

/// Complete verification report produced by [`IndependentAuditor::audit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditReport {
    /// Scenario identifier audited.
    pub scenario_id: String,
    /// `true` when every oracle check passed and zero tickets were emitted.
    pub passed: bool,
    /// Ordered list of evaluated oracle checks.
    pub checks: Vec<OracleCheckResult>,
    /// Observed actor and AXP session friction metrics.
    pub friction: FrictionMetrics,
    /// Typed tickets emitted for any failed checks or friction thresholds.
    pub tickets: Vec<DogfoodTicket>,
    /// Verified artifact byte lengths keyed by artifact label (angle or export format).
    pub artifacts_checked: BTreeMap<String, usize>,
}

/// Errors preventing the auditor itself from completing an AXP audit session.
#[derive(Debug, Error)]
pub enum AuditorError {
    /// AXP transport or handshake error while opening or running the auditor session.
    #[error("auditor AXP error: {0}")]
    Actor(#[from] ActorError),
    /// Server state payload omitted required protocol fields.
    #[error("invalid AXP state payload for `{uri}`: {reason}")]
    InvalidState {
        /// State URI whose JSON did not match expected protocol structure.
        uri: String,
        /// Structural mismatch description.
        reason: String,
    },
}

/// Independent AXP `1.0.0` (with `0.2.0` fallback) auditor opening a fresh verification session against the server.
#[derive(Debug, Clone, Default)]
pub struct IndependentAuditor {
    workspace_subdir: String,
}

impl IndependentAuditor {
    /// Creates an auditor writing temporary verification exports under `workspace_subdir`.
    #[must_use]
    pub fn new(workspace_subdir: impl Into<String>) -> Self {
        Self {
            workspace_subdir: workspace_subdir.into(),
        }
    }

    /// Opens a fresh AXP `1.0.0` (with `0.2.0` fallback) session against `base_url` and checks all scenario oracles.
    ///
    /// # Errors
    ///
    /// Returns [`AuditorError`] if the auditor cannot connect or close its AXP session cleanly.
    pub async fn audit(
        &self,
        base_url: &str,
        bootstrap_token: Option<&str>,
        scenario: &ScenarioSpec,
        actor_trace: Option<&ActorRunTrace>,
    ) -> Result<AuditReport, AuditorError> {
        let session = BlindActorSession::connect(base_url, bootstrap_token).await?;
        let audit_res = self.run_checks(&session, scenario, actor_trace).await;
        let _ = session.session_audit().await;
        let close_res = session.close().await;
        let report = audit_res?;
        close_res?;
        Ok(report)
    }

    async fn run_checks(
        &self,
        session: &BlindActorSession,
        scenario: &ScenarioSpec,
        actor_trace: Option<&ActorRunTrace>,
    ) -> Result<AuditReport, AuditorError> {
        let mut checks = Vec::new();
        let mut tickets = Vec::new();
        let mut artifacts_checked = BTreeMap::new();

        let friction = compute_friction(actor_trace);
        check_retry_budget(scenario, &friction, actor_trace, &mut checks, &mut tickets);

        let summary = session.read_state("state://project/summary").await?;
        let topology = session.read_state("state://model/topology").await?;
        let cst_state = session.read_state("state://document/cst").await?;

        check_cst_non_empty(&cst_state, scenario, &mut checks, &mut tickets);
        check_body_counts(scenario, &topology, &summary, &mut checks, &mut tickets);
        check_volume(scenario, &summary, &mut checks, &mut tickets);
        check_bbox(scenario, &topology, &mut checks, &mut tickets);

        if scenario.checks.require_hygiene_clean {
            check_hygiene(session, &mut checks, &mut tickets).await;
        }

        if !scenario.checks.screenshot_angles.is_empty() {
            check_screenshots(
                session,
                &scenario.checks.screenshot_angles,
                &mut checks,
                &mut tickets,
                &mut artifacts_checked,
            )
            .await;
        }

        if let Some(max_residual) = scenario.checks.max_fea_residual {
            check_fea(session, max_residual, &mut checks, &mut tickets).await;
        }

        if !scenario.checks.export_formats.is_empty() {
            check_exports(
                session,
                &self.workspace_subdir,
                scenario,
                &mut checks,
                &mut tickets,
                &mut artifacts_checked,
            )
            .await;
        } else if scenario.checks.watertight {
            check_default_watertight_export(
                session,
                &self.workspace_subdir,
                scenario,
                &mut checks,
                &mut tickets,
            )
            .await;
        }

        if scenario.checks.require_drawing {
            check_drawing(
                session,
                &self.workspace_subdir,
                scenario,
                &mut checks,
                &mut tickets,
            )
            .await;
        }

        let passed = checks.iter().all(|c| c.passed) && tickets.is_empty();
        Ok(AuditReport {
            scenario_id: scenario.id.clone(),
            passed,
            checks,
            friction,
            tickets,
            artifacts_checked,
        })
    }
}

fn compute_friction(actor_trace: Option<&ActorRunTrace>) -> FrictionMetrics {
    let Some(trace) = actor_trace else {
        return FrictionMetrics::default();
    };

    let mut total_jobs = 0usize;
    let mut failed_jobs = 0usize;
    let mut schema_errors = 0usize;
    let mut tool_calls_by_capability = BTreeMap::new();

    for call in &trace.calls {
        *tool_calls_by_capability
            .entry(call.capability.clone())
            .or_insert(0) += 1;
        if !call.ok {
            if call
                .error_detail
                .as_ref()
                .is_some_and(is_schema_error_detail)
            {
                schema_errors += 1;
            } else {
                let lower = call.summary.to_ascii_lowercase();
                if lower.contains("schema") || lower.contains("invalid params") {
                    schema_errors += 1;
                }
            }
        }
    }

    if trace.session_audit_events.is_empty() {
        total_jobs = trace.calls.len();
        failed_jobs = trace.calls.iter().filter(|c| !c.ok).count();
    } else {
        for ev in &trace.session_audit_events {
            match &ev.kind {
                SessionAuditEventKind::JobStarted { .. } => total_jobs += 1,
                SessionAuditEventKind::JobFinished { status, .. } => match status {
                    JobStatusProto::Exited { code: 0 } => {}
                    JobStatusProto::Exited { .. }
                    | JobStatusProto::Failed { .. }
                    | JobStatusProto::Killed
                    | JobStatusProto::Interrupted => failed_jobs += 1,
                    JobStatusProto::Pending
                    | JobStatusProto::Running
                    | JobStatusProto::AwaitingApproval { .. } => {}
                },
                SessionAuditEventKind::SessionOpened
                | SessionAuditEventKind::SessionClosed
                | SessionAuditEventKind::ApprovalRequested { .. }
                | SessionAuditEventKind::ApprovalResponded { .. } => {}
                _ => {}
            }
        }
    }

    FrictionMetrics {
        total_jobs,
        failed_jobs,
        retry_count: trace.retry_count,
        schema_errors,
        tool_calls_by_capability,
    }
}

fn is_schema_error_detail(detail: &ErrorDetail) -> bool {
    if detail.kind == ErrorKind::InvalidParams {
        return true;
    }
    detail
        .details
        .as_ref()
        .and_then(|v| v.get("reason"))
        .and_then(Value::as_str)
        .is_some_and(|reason| {
            matches!(
                reason,
                "unknown_field" | "duplicate_field" | "unknown_grant" | "schema_validation"
            )
        })
}

fn format_error_detail(detail: &ErrorDetail) -> String {
    let mut parts = vec![
        format!("kind={:?}", detail.kind),
        format!("retryable={}", detail.retryable),
    ];
    if let Some(field_path) = detail.field_path.as_deref() {
        parts.push(format!("field_path={field_path}"));
    }
    if let Some(reason) = detail
        .details
        .as_ref()
        .and_then(|v| v.get("reason"))
        .and_then(Value::as_str)
    {
        parts.push(format!("details.reason={reason}"));
    }
    parts.join(", ")
}

fn check_retry_budget(
    scenario: &ScenarioSpec,
    friction: &FrictionMetrics,
    actor_trace: Option<&ActorRunTrace>,
    checks: &mut Vec<OracleCheckResult>,
    tickets: &mut Vec<DogfoodTicket>,
) {
    let Some(max_retries) = scenario.checks.max_retries else {
        return;
    };
    let passed = friction.retry_count <= max_retries;
    let structured_details: Vec<String> = actor_trace
        .into_iter()
        .flat_map(|t| t.calls.iter())
        .filter(|c| !c.ok)
        .filter_map(|c| {
            c.error_detail
                .as_ref()
                .map(|d| format!("{}[{}]", c.capability, format_error_detail(d)))
        })
        .collect();
    let detail = if structured_details.is_empty() {
        format!(
            "retry_count={} (max_retries={max_retries}, failed_jobs={})",
            friction.retry_count, friction.failed_jobs
        )
    } else {
        format!(
            "retry_count={} (max_retries={max_retries}, failed_jobs={}); error_details=[{}]",
            friction.retry_count,
            friction.failed_jobs,
            structured_details.join("; ")
        )
    };
    if !passed {
        tickets.push(DogfoodTicket {
            category: if friction.schema_errors > 0 {
                TicketCategory::AxpSchema
            } else {
                TicketCategory::ErrorMsg
            },
            summary: format!(
                "actor exceeded retry budget ({} > {max_retries})",
                friction.retry_count
            ),
            evidence: detail.clone(),
        });
    }
    checks.push(OracleCheckResult {
        name: "max_retries".to_owned(),
        passed,
        detail,
    });
}

fn check_cst_non_empty(
    cst_state: &Value,
    scenario: &ScenarioSpec,
    checks: &mut Vec<OracleCheckResult>,
    tickets: &mut Vec<DogfoodTicket>,
) {
    let text = cst_state.as_str().unwrap_or_default().trim();
    let expects_geometry = scenario.checks.min_bodies.is_some_and(|n| n > 0);
    let passed = !expects_geometry || !text.is_empty();
    let detail = format!("cst_bytes={}", text.len());
    if !passed {
        tickets.push(DogfoodTicket {
            category: TicketCategory::Cst,
            summary: "state://document/cst is empty despite positive min_bodies oracle".to_owned(),
            evidence: detail.clone(),
        });
    }
    checks.push(OracleCheckResult {
        name: "document_cst".to_owned(),
        passed,
        detail,
    });
}

fn check_body_counts(
    scenario: &ScenarioSpec,
    topology: &Value,
    summary: &Value,
    checks: &mut Vec<OracleCheckResult>,
    tickets: &mut Vec<DogfoodTicket>,
) {
    let topo_count = topology
        .get("body_count")
        .and_then(Value::as_u64)
        .map(|n| n as usize);
    let sum_count = summary
        .get("body_count")
        .and_then(Value::as_u64)
        .map(|n| n as usize);

    let (Some(topo_n), Some(sum_n)) = (topo_count, sum_count) else {
        let detail = "missing body_count in topology or summary state".to_owned();
        tickets.push(DogfoodTicket {
            category: TicketCategory::AxpSchema,
            summary: detail.clone(),
            evidence: format!("topology={topology}, summary={summary}"),
        });
        checks.push(OracleCheckResult {
            name: "body_count".to_owned(),
            passed: false,
            detail,
        });
        return;
    };

    let min_ok = scenario
        .checks
        .min_bodies
        .is_none_or(|min_b| topo_n >= min_b);
    let max_ok = scenario
        .checks
        .max_bodies
        .is_none_or(|max_b| topo_n <= max_b);
    let consistent = topo_n == sum_n;
    let passed = min_ok && max_ok && consistent;
    let detail = format!(
        "topology_body_count={topo_n}, summary_body_count={sum_n}, min={:?}, max={:?}",
        scenario.checks.min_bodies, scenario.checks.max_bodies
    );
    if !passed {
        tickets.push(DogfoodTicket {
            category: TicketCategory::Kernel,
            summary: "evaluated body count violated oracle bounds or state consistency".to_owned(),
            evidence: detail.clone(),
        });
    }
    checks.push(OracleCheckResult {
        name: "body_count".to_owned(),
        passed,
        detail,
    });
}

fn check_volume(
    scenario: &ScenarioSpec,
    summary: &Value,
    checks: &mut Vec<OracleCheckResult>,
    tickets: &mut Vec<DogfoodTicket>,
) {
    let Some([min_v, max_v]) = scenario.checks.volume_mm3 else {
        return;
    };
    let volume = summary.get("total_volume_mm3").and_then(Value::as_f64);
    let (passed, detail) = match volume {
        Some(v) if v.is_finite() => {
            let ok = v >= min_v && v <= max_v;
            (
                ok,
                format!("total_volume_mm3={v:.3} (expected [{min_v:.3}, {max_v:.3}])"),
            )
        }
        other => (
            false,
            format!("missing or non-finite total_volume_mm3: {other:?}"),
        ),
    };
    if !passed {
        tickets.push(DogfoodTicket {
            category: TicketCategory::Kernel,
            summary: "solid volume outside expected tolerance band".to_owned(),
            evidence: detail.clone(),
        });
    }
    checks.push(OracleCheckResult {
        name: "volume_mm3".to_owned(),
        passed,
        detail,
    });
}

fn check_bbox(
    scenario: &ScenarioSpec,
    topology: &Value,
    checks: &mut Vec<OracleCheckResult>,
    tickets: &mut Vec<DogfoodTicket>,
) {
    let Some(expected) = &scenario.checks.bbox_mm else {
        return;
    };
    match compute_union_bbox(topology) {
        Ok((min_pt, max_pt)) => {
            let passed = bbox_within_tol(min_pt, max_pt, expected);
            let detail = format!(
                "actual=({min_pt:?}..{max_pt:?}), expected=({:?}..{:?}), tol_mm={}",
                expected.min, expected.max, expected.tol_mm
            );
            if !passed {
                tickets.push(DogfoodTicket {
                    category: TicketCategory::Kernel,
                    summary: "bounding box deviated beyond tol_mm".to_owned(),
                    evidence: detail.clone(),
                });
            }
            checks.push(OracleCheckResult {
                name: "bbox_mm".to_owned(),
                passed,
                detail,
            });
        }
        Err(reason) => {
            tickets.push(DogfoodTicket {
                category: TicketCategory::Kernel,
                summary: "could not extract bounding box from state://model/topology".to_owned(),
                evidence: reason.clone(),
            });
            checks.push(OracleCheckResult {
                name: "bbox_mm".to_owned(),
                passed: false,
                detail: reason,
            });
        }
    }
}

fn compute_union_bbox(topology: &Value) -> Result<([f64; 3], [f64; 3]), String> {
    let bodies = topology
        .get("bodies")
        .and_then(Value::as_array)
        .ok_or_else(|| "topology state missing `bodies` array".to_owned())?;
    if bodies.is_empty() {
        return Err("topology `bodies` array is empty".to_owned());
    }
    let mut union_min = [f64::INFINITY; 3];
    let mut union_max = [f64::NEG_INFINITY; 3];
    for body in bodies {
        let bbox = body
            .get("bbox_mm")
            .ok_or_else(|| "body entry missing `bbox_mm`".to_owned())?;
        let min_arr = parse_vec3(bbox.get("min"))?;
        let max_arr = parse_vec3(bbox.get("max"))?;
        for axis in 0..3 {
            union_min[axis] = union_min[axis].min(min_arr[axis]);
            union_max[axis] = union_max[axis].max(max_arr[axis]);
        }
    }
    Ok((union_min, union_max))
}

fn parse_vec3(value: Option<&Value>) -> Result<[f64; 3], String> {
    let arr = value
        .and_then(Value::as_array)
        .ok_or_else(|| "expected 3-element coordinate array".to_owned())?;
    if arr.len() != 3 {
        return Err(format!("expected 3 coordinates, got {}", arr.len()));
    }
    let x = arr[0]
        .as_f64()
        .ok_or_else(|| "non-numeric coordinate[0]".to_owned())?;
    let y = arr[1]
        .as_f64()
        .ok_or_else(|| "non-numeric coordinate[1]".to_owned())?;
    let z = arr[2]
        .as_f64()
        .ok_or_else(|| "non-numeric coordinate[2]".to_owned())?;
    Ok([x, y, z])
}

fn bbox_within_tol(min_pt: [f64; 3], max_pt: [f64; 3], expected: &BboxOracleSpec) -> bool {
    for axis in 0..3 {
        if (min_pt[axis] - expected.min[axis]).abs() > expected.tol_mm {
            return false;
        }
        if (max_pt[axis] - expected.max[axis]).abs() > expected.tol_mm {
            return false;
        }
    }
    true
}

async fn check_hygiene(
    session: &BlindActorSession,
    checks: &mut Vec<OracleCheckResult>,
    tickets: &mut Vec<DogfoodTicket>,
) {
    match invoke_json_tool(session, "calibr.hygiene.audit", json!({})).await {
        Ok(val) => {
            let non_manifold = val
                .get("non_manifold_edges")
                .and_then(Value::as_u64)
                .unwrap_or(1);
            let open_boundary = val
                .get("open_boundary_edges")
                .and_then(Value::as_u64)
                .unwrap_or(1);
            let broken_xrefs = val
                .get("broken_xrefs")
                .and_then(Value::as_array)
                .map_or(1, Vec::len);
            let unnamed = val
                .get("unnamed_features")
                .and_then(Value::as_u64)
                .unwrap_or(1);
            let dfm_count = val
                .get("dfm_warnings")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);

            let passed =
                non_manifold == 0 && open_boundary == 0 && broken_xrefs == 0 && unnamed == 0;
            let detail = format!(
                "non_manifold={non_manifold}, open_boundary={open_boundary}, broken_xrefs={broken_xrefs}, unnamed_features={unnamed}, dfm_warnings={dfm_count}"
            );
            if !passed {
                let category = if unnamed > 0 {
                    TicketCategory::Cst
                } else {
                    TicketCategory::Kernel
                };
                tickets.push(DogfoodTicket {
                    category,
                    summary: "calibr.hygiene.audit reported geometry or naming errors".to_owned(),
                    evidence: detail.clone(),
                });
            }
            checks.push(OracleCheckResult {
                name: "hygiene_audit".to_owned(),
                passed,
                detail,
            });
        }
        Err(err) => {
            tickets.push(DogfoodTicket {
                category: TicketCategory::AxpSchema,
                summary: "calibr.hygiene.audit invocation failed".to_owned(),
                evidence: err.clone(),
            });
            checks.push(OracleCheckResult {
                name: "hygiene_audit".to_owned(),
                passed: false,
                detail: err,
            });
        }
    }
}

async fn check_screenshots(
    session: &BlindActorSession,
    angles: &[String],
    checks: &mut Vec<OracleCheckResult>,
    tickets: &mut Vec<DogfoodTicket>,
    artifacts_checked: &mut BTreeMap<String, usize>,
) {
    for angle in angles {
        let cam_res =
            invoke_json_tool(session, "calibr.view.camera", json!({ "preset": angle })).await;
        if let Err(err) = cam_res {
            tickets.push(DogfoodTicket {
                category: TicketCategory::Ui,
                summary: format!("failed to orient camera to `{angle}`"),
                evidence: err.clone(),
            });
            checks.push(OracleCheckResult {
                name: format!("screenshot:{angle}"),
                passed: false,
                detail: err,
            });
            continue;
        }

        let shot_res = invoke_json_tool(
            session,
            "calibr.view.screenshot",
            json!({
                "width": AUDIT_SCREENSHOT_WIDTH,
                "height": AUDIT_SCREENSHOT_HEIGHT,
                "mode": "viewport",
            }),
        )
        .await;
        let shot_val = match shot_res {
            Ok(val) => val,
            Err(err) => {
                tickets.push(DogfoodTicket {
                    category: TicketCategory::Ui,
                    summary: format!("calibr.view.screenshot failed at `{angle}`"),
                    evidence: err.clone(),
                });
                checks.push(OracleCheckResult {
                    name: format!("screenshot:{angle}"),
                    passed: false,
                    detail: err,
                });
                continue;
            }
        };

        let Some(artifact_id) = shot_val.get("artifact_id").and_then(Value::as_str) else {
            let err = format!("screenshot response missing artifact_id: {shot_val}");
            tickets.push(DogfoodTicket {
                category: TicketCategory::AxpSchema,
                summary: format!("screenshot `{angle}` missing artifact_id"),
                evidence: err.clone(),
            });
            checks.push(OracleCheckResult {
                name: format!("screenshot:{angle}"),
                passed: false,
                detail: err,
            });
            continue;
        };

        match session.get_artifact(artifact_id).await {
            Ok((media_type, bytes)) => {
                artifacts_checked.insert(format!("screenshot:{angle}"), bytes.len());
                match verify_png_has_rendered_pixels(
                    &bytes,
                    AUDIT_SCREENSHOT_WIDTH,
                    AUDIT_SCREENSHOT_HEIGHT,
                ) {
                    Ok(distinct_samples) => {
                        checks.push(OracleCheckResult {
                            name: format!("screenshot:{angle}"),
                            passed: true,
                            detail: format!(
                                "media_type={media_type}, bytes={}, distinct_colors>={distinct_samples}",
                                bytes.len()
                            ),
                        });
                    }
                    Err(reason) => {
                        tickets.push(DogfoodTicket {
                            category: TicketCategory::Ui,
                            summary: format!("invalid or blank PNG captured at `{angle}`"),
                            evidence: reason.clone(),
                        });
                        checks.push(OracleCheckResult {
                            name: format!("screenshot:{angle}"),
                            passed: false,
                            detail: reason,
                        });
                    }
                }
            }
            Err(err) => {
                let msg = err.to_string();
                tickets.push(DogfoodTicket {
                    category: TicketCategory::Ui,
                    summary: format!("artifact fetch failed for screenshot `{angle}`"),
                    evidence: msg.clone(),
                });
                checks.push(OracleCheckResult {
                    name: format!("screenshot:{angle}"),
                    passed: false,
                    detail: msg,
                });
            }
        }
    }
}

fn verify_png_has_rendered_pixels(
    bytes: &[u8],
    expected_width: u32,
    expected_height: u32,
) -> Result<usize, String> {
    if bytes.len() < PNG_MAGIC.len() || bytes[..PNG_MAGIC.len()] != PNG_MAGIC {
        return Err("artifact bytes lack valid PNG signature".to_owned());
    }
    let decoder = png::Decoder::new(Cursor::new(bytes));
    let mut reader = decoder
        .read_info()
        .map_err(|err| format!("PNG header decode error: {err}"))?;
    let buf_len = reader
        .output_buffer_size()
        .ok_or_else(|| "PNG frame size overflow".to_owned())?;
    let mut pixels = vec![0u8; buf_len];
    let info = reader
        .next_frame(&mut pixels)
        .map_err(|err| format!("PNG frame decode error: {err}"))?;
    if info.width != expected_width || info.height != expected_height {
        return Err(format!(
            "unexpected PNG dimensions {}x{}, expected {expected_width}x{expected_height}",
            info.width, info.height
        ));
    }

    let stride = match info.color_type {
        png::ColorType::Rgba => 4usize,
        png::ColorType::Rgb => 3usize,
        png::ColorType::GrayscaleAlpha => 2usize,
        png::ColorType::Grayscale | png::ColorType::Indexed => 1usize,
    };
    let frame = &pixels[..info.buffer_size()];
    let mut first_pixel: Option<&[u8]> = None;
    let mut has_non_black = false;
    let mut distinct = 0usize;

    for chunk in frame.chunks_exact(stride) {
        let color_channels = if stride >= 3 { &chunk[..3] } else { chunk };
        if color_channels.iter().any(|&b| b > 0) {
            has_non_black = true;
        }
        match first_pixel {
            None => {
                first_pixel = Some(color_channels);
                distinct = 1;
            }
            Some(first) if first != color_channels => {
                distinct = 2;
                if has_non_black {
                    break;
                }
            }
            Some(_) => {}
        }
    }

    if !has_non_black {
        return Err("decoded PNG is solid black".to_owned());
    }
    if distinct < 2 {
        return Err(
            "decoded PNG is uniform single-color frame with zero geometry contrast".to_owned(),
        );
    }
    Ok(distinct)
}

async fn check_fea(
    session: &BlindActorSession,
    max_residual: f64,
    checks: &mut Vec<OracleCheckResult>,
    tickets: &mut Vec<DogfoodTicket>,
) {
    match invoke_json_tool(
        session,
        "calibr.sim.fea",
        json!({ "target_edge_mm": 8.0, "load_newtons": 500.0 }),
    )
    .await
    {
        Ok(val) => {
            let residual = val.get("equilibrium_residual").and_then(Value::as_f64);
            let nodes = val.get("node_count").and_then(Value::as_u64).unwrap_or(0);
            let elems = val
                .get("element_count")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let (passed, detail) = match residual {
                Some(r) if r.is_finite() => {
                    let ok = nodes > 0 && elems > 0 && r <= max_residual;
                    (
                        ok,
                        format!(
                            "residual={r:.3e} (max={max_residual:.3e}), nodes={nodes}, elements={elems}"
                        ),
                    )
                }
                other => (
                    false,
                    format!("missing or invalid equilibrium_residual: {other:?}"),
                ),
            };
            if !passed {
                tickets.push(DogfoodTicket {
                    category: TicketCategory::Kernel,
                    summary: "linear static FEA failed mesh or residual oracle".to_owned(),
                    evidence: detail.clone(),
                });
            }
            checks.push(OracleCheckResult {
                name: "fea_residual".to_owned(),
                passed,
                detail,
            });
        }
        Err(err) => {
            tickets.push(DogfoodTicket {
                category: TicketCategory::Kernel,
                summary: "calibr.sim.fea invocation failed".to_owned(),
                evidence: err.clone(),
            });
            checks.push(OracleCheckResult {
                name: "fea_residual".to_owned(),
                passed: false,
                detail: err,
            });
        }
    }
}

async fn check_exports(
    session: &BlindActorSession,
    workspace_subdir: &str,
    scenario: &ScenarioSpec,
    checks: &mut Vec<OracleCheckResult>,
    tickets: &mut Vec<DogfoodTicket>,
    artifacts_checked: &mut BTreeMap<String, usize>,
) {
    for fmt in &scenario.checks.export_formats {
        let lower = fmt.trim().to_ascii_lowercase();
        let rel_path = format!("{workspace_subdir}/{}_audit.{lower}", scenario.id);
        match invoke_json_tool(
            session,
            "calibr.io.export",
            json!({ "format": lower, "path": rel_path }),
        )
        .await
        {
            Ok(val) => {
                let byte_len = val.get("byte_len").and_then(Value::as_u64).unwrap_or(0) as usize;
                let body_count = val.get("body_count").and_then(Value::as_u64).unwrap_or(0);
                let watertight = val
                    .get("watertight")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let wt_ok = !scenario.checks.watertight || watertight;
                let passed = byte_len > 0 && body_count >= 1 && wt_ok;
                let detail = format!(
                    "format={lower}, byte_len={byte_len}, body_count={body_count}, watertight={watertight}"
                );
                artifacts_checked.insert(format!("export:{lower}"), byte_len);
                if !passed {
                    tickets.push(DogfoodTicket {
                        category: TicketCategory::Kernel,
                        summary: format!("export `{lower}` failed size or watertightness check"),
                        evidence: detail.clone(),
                    });
                }
                checks.push(OracleCheckResult {
                    name: format!("export:{lower}"),
                    passed,
                    detail,
                });
            }
            Err(err) => {
                tickets.push(DogfoodTicket {
                    category: TicketCategory::Kernel,
                    summary: format!("calibr.io.export `{lower}` failed"),
                    evidence: err.clone(),
                });
                checks.push(OracleCheckResult {
                    name: format!("export:{lower}"),
                    passed: false,
                    detail: err,
                });
            }
        }
    }
}

async fn check_default_watertight_export(
    session: &BlindActorSession,
    workspace_subdir: &str,
    scenario: &ScenarioSpec,
    checks: &mut Vec<OracleCheckResult>,
    tickets: &mut Vec<DogfoodTicket>,
) {
    let rel_path = format!("{workspace_subdir}/{}_watertight_probe.3mf", scenario.id);
    match invoke_json_tool(
        session,
        "calibr.io.export",
        json!({ "format": "3mf", "path": rel_path }),
    )
    .await
    {
        Ok(val) => {
            let watertight = val
                .get("watertight")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let detail = format!("watertight={watertight}");
            if !watertight {
                tickets.push(DogfoodTicket {
                    category: TicketCategory::Kernel,
                    summary: "solid failed watertightness oracle check".to_owned(),
                    evidence: detail.clone(),
                });
            }
            checks.push(OracleCheckResult {
                name: "watertight".to_owned(),
                passed: watertight,
                detail,
            });
        }
        Err(err) => {
            tickets.push(DogfoodTicket {
                category: TicketCategory::Kernel,
                summary: "watertightness export probe failed".to_owned(),
                evidence: err.clone(),
            });
            checks.push(OracleCheckResult {
                name: "watertight".to_owned(),
                passed: false,
                detail: err,
            });
        }
    }
}

async fn check_drawing(
    session: &BlindActorSession,
    workspace_subdir: &str,
    scenario: &ScenarioSpec,
    checks: &mut Vec<OracleCheckResult>,
    tickets: &mut Vec<DogfoodTicket>,
) {
    let review = session.read_state("state://drawing/review").await;
    let Ok(val) = review else {
        let msg = review.err().map_or_else(String::new, |e| e.to_string());
        tickets.push(DogfoodTicket {
            category: TicketCategory::AxpSchema,
            summary: "failed to read state://drawing/review".to_owned(),
            evidence: msg.clone(),
        });
        checks.push(OracleCheckResult {
            name: "drawing".to_owned(),
            passed: false,
            detail: msg,
        });
        return;
    };

    let review_passed = val.get("passed").and_then(Value::as_bool).unwrap_or(false);
    if review_passed {
        checks.push(OracleCheckResult {
            name: "drawing".to_owned(),
            passed: true,
            detail: "state://drawing/review passed".to_owned(),
        });
        return;
    }

    let findings = val
        .get("findings")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let only_missing_sheet = !findings.is_empty()
        && findings
            .iter()
            .all(|f| f.get("id").and_then(Value::as_str) == Some("drawing:missing_sheet"));

    if only_missing_sheet {
        let rel_path = format!("{workspace_subdir}/{}_audit.svg", scenario.id);
        match invoke_json_tool(
            session,
            "calibr.drawing.generate",
            json!({
                "title": scenario.id,
                "format": "svg",
                "path": rel_path,
            }),
        )
        .await
        {
            Ok(gen_val) => {
                let views = gen_val
                    .get("view_count")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let byte_len = gen_val.get("byte_len").and_then(Value::as_u64).unwrap_or(0);
                let passed = views > 0 || byte_len > 0;
                let detail =
                    format!("calibr.drawing.generate view_count={views}, byte_len={byte_len}");
                if !passed {
                    tickets.push(DogfoodTicket {
                        category: TicketCategory::Ui,
                        summary: "drawing generation produced zero views and zero bytes".to_owned(),
                        evidence: detail.clone(),
                    });
                }
                checks.push(OracleCheckResult {
                    name: "drawing".to_owned(),
                    passed,
                    detail,
                });
                return;
            }
            Err(err) => {
                tickets.push(DogfoodTicket {
                    category: TicketCategory::Ui,
                    summary: "calibr.drawing.generate failed".to_owned(),
                    evidence: err.clone(),
                });
                checks.push(OracleCheckResult {
                    name: "drawing".to_owned(),
                    passed: false,
                    detail: err,
                });
                return;
            }
        }
    }

    let summary = val
        .get("summary")
        .and_then(Value::as_str)
        .unwrap_or("drawing review failed")
        .to_owned();
    tickets.push(DogfoodTicket {
        category: TicketCategory::Ui,
        summary: "state://drawing/review reported errors".to_owned(),
        evidence: format!("{summary}: {val}"),
    });
    checks.push(OracleCheckResult {
        name: "drawing".to_owned(),
        passed: false,
        detail: summary,
    });
}

async fn invoke_json_tool(
    session: &BlindActorSession,
    capability: &str,
    params: Value,
) -> Result<Value, String> {
    let resp: JobStartResponse = session
        .call_tool(capability, params, None)
        .await
        .map_err(|err| format!("{capability} call failed: {err}"))?;
    match resp.status {
        Some(JobStatusProto::Exited { code: 0 }) => resp
            .result
            .ok_or_else(|| format!("{capability} exited cleanly without JSON payload")),
        Some(JobStatusProto::Exited { code }) => {
            Err(format!("{capability} exited with non-zero code {code}"))
        }
        Some(JobStatusProto::Failed { reason, detail }) => match detail {
            Some(d) => Err(format!(
                "{capability} failed: {reason} ({})",
                format_error_detail(&d)
            )),
            None => Err(format!("{capability} failed: {reason}")),
        },
        Some(JobStatusProto::Killed) => Err(format!("{capability} was killed")),
        Some(JobStatusProto::AwaitingApproval {
            approval_id,
            summary,
        }) => Err(format!(
            "{capability} awaiting approval ({approval_id}): {summary}"
        )),
        other => Err(format!(
            "{capability} ended in non-terminal status: {other:?}"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_verifier_accepts_gradient_and_rejects_black() -> Result<(), Box<dyn std::error::Error>> {
        let mut solid_black = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut solid_black, 4, 4);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header()?;
            writer.write_image_data(&[0u8; 4 * 4 * 4])?;
        }
        assert!(verify_png_has_rendered_pixels(&solid_black, 4, 4).is_err());

        let mut two_tone = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut two_tone, 4, 4);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header()?;
            let mut data = vec![20u8; 4 * 4 * 4];
            data[0] = 200;
            data[1] = 120;
            data[2] = 60;
            data[3] = 255;
            writer.write_image_data(&data)?;
        }
        assert!(verify_png_has_rendered_pixels(&two_tone, 4, 4).is_ok());
        Ok(())
    }

    #[test]
    fn friction_and_retry_budget_classify_error_detail_as_axp_schema() {
        use crate::actor::{ActorRunTrace, ToolCallRecord};
        use crate::scenario::{OracleSpec, ScenarioSpec};
        use axp_proto::SessionId;

        let mut detail = ErrorDetail::new(ErrorKind::InvalidParams);
        detail.retryable = false;
        detail.field_path = Some("/params/extra".to_owned());
        detail.details = Some(serde_json::json!({ "reason": "unknown_field" }));

        let trace = ActorRunTrace {
            session_id: SessionId("sess_test".to_owned()),
            scenario_id: "test_schema".to_owned(),
            discovered_capabilities: Vec::new(),
            state_uris: Vec::new(),
            calls: vec![ToolCallRecord {
                capability: "calibr.doc.apply_cst".to_owned(),
                params: serde_json::json!({}),
                ok: false,
                summary: "validation error".to_owned(),
                error_detail: Some(detail),
                artifacts: Vec::new(),
            }],
            retry_count: 1,
            session_audit_events: Vec::new(),
        };

        let friction = compute_friction(Some(&trace));
        assert_eq!(friction.schema_errors, 1);

        let scenario = ScenarioSpec {
            id: "test_schema".to_owned(),
            brief: String::new(),
            initial_cst: None,
            checks: OracleSpec {
                max_retries: Some(0),
                ..OracleSpec::default()
            },
        };
        let mut checks = Vec::new();
        let mut tickets = Vec::new();
        check_retry_budget(
            &scenario,
            &friction,
            Some(&trace),
            &mut checks,
            &mut tickets,
        );
        assert_eq!(tickets.len(), 1);
        assert_eq!(tickets[0].category, TicketCategory::AxpSchema);
        assert!(tickets[0].evidence.contains("field_path=/params/extra"));
        assert!(tickets[0].evidence.contains("details.reason=unknown_field"));
    }
}
