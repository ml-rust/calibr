//! End-to-end integration tests for `calibr-axp`.

use std::sync::Arc;
use std::time::Duration;

use axp_proto::{ApprovalDecision, Capability, EnforcementTier, JobStatusProto};
use axum::body::Body;
use axum::http::{Method, Request, StatusCode, header};
use calibr::ai::ViewportHost;
use calibr::draw::{
    DrawingSheet, HoleTable, HoleTableEntry, PartMetadata, ProjectionStandard, SheetSize,
};
use calibr::model::CstDocument;
use calibr::sketch::{PointHandle, Sketch2d, SketchConstraint, SketchPlane};
use serde_json::{Value, json};
use tower::ServiceExt;

use crate::{
    CALIBR_CAPABILITY_NAMES, CalibrAxpError, CalibrAxpHost, DrawingFindingCategory,
    DrawingReviewReport, STATE_URI_DRAWING_REVIEW, STATE_URI_FEATURES_TIMELINE,
    STATE_URI_PROJECT_SUMMARY, STATE_URI_SELECTION_ACTIVE, STATE_URI_SKETCH_DIAGNOSTICS,
    STATE_URI_SOLVER_STATUS, STATE_URI_TOOLING_REVIEW, STATE_URI_VIEWPORT_CAMERA,
    ToolingReviewReport, TutorDiagnosisReport, build_loopback_router,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const SAMPLE_BOX_DOC: &str = concat!(
    "calibr 1\n",
    "units mm\n",
    "lifecycle in_work\n",
    "param h = 10 mm\n",
    "body 1 \"Block\"\n",
    "feature 1 box \"Base\" body=1 {\n",
    "    width = 20 mm\n",
    "    depth = 10 mm\n",
    "    height = h\n",
    "}\n",
);

const SAMPLE_HOLE_DOC: &str = concat!(
    "calibr 1\n",
    "units mm\n",
    "lifecycle in_work\n",
    "body 1 \"Plate\"\n",
    "feature 1 box \"PlateBase\" body=1 {\n",
    "    width = 40 mm\n",
    "    depth = 40 mm\n",
    "    height = 10 mm\n",
    "}\n",
    "feature 2 hole \"MountingBore\" body=1 deps=1 {\n",
    "    diameter = 8 mm\n",
    "    entry_point = (20 mm, 20 mm, 10 mm)\n",
    "    direction = (0, 0, -1)\n",
    "}\n",
);

const BROKEN_REBUILD_DOC: &str = concat!(
    "calibr 1\n",
    "units mm\n",
    "lifecycle in_work\n",
    "body 1 \"Block\"\n",
    "feature 1 box \"InvalidBase\" body=1 {\n",
    "    width = -10 mm\n",
    "    depth = 10 mm\n",
    "    height = 10 mm\n",
    "}\n",
);

struct StubPngViewportHost {
    png_bytes: Vec<u8>,
}

impl ViewportHost for StubPngViewportHost {
    fn pick_ray(&self, _origin: [f64; 3], _dir: [f64; 3]) -> Option<Value> {
        None
    }

    fn camera_snapshot(&self) -> Value {
        json!({
            "headless": false,
            "eye": [50.0, 50.0, 50.0],
            "target": [0.0, 0.0, 0.0],
            "up": [0.0, 0.0, 1.0]
        })
    }

    fn capture_png(&self, _width: u32, _height: u32) -> Result<Vec<u8>, String> {
        Ok(self.png_bytes.clone())
    }
}

#[tokio::test]
async fn all_registered_capabilities_pass_axp_registry_and_meta_tools_work() -> TestResult {
    let doc = CstDocument::parse(SAMPLE_BOX_DOC)?;
    let host = CalibrAxpHost::new(doc, None)?;
    let dir = tempfile::tempdir()?;

    let (sid, _token) = host
        .open_ai_session(dir.path(), EnforcementTier::DevNone, None)
        .await?;

    // 1. find_tools
    let index = host.find_tools(&sid, Some("calibr"), None, None, None)?;
    assert_eq!(index.entries.len(), CALIBR_CAPABILITY_NAMES.len());
    for expected in CALIBR_CAPABILITY_NAMES {
        assert!(
            index.entries.iter().any(|e| e.name == *expected),
            "missing capability `{expected}`"
        );
    }

    // 2. inspect_tools
    let detail_batch = host.inspect_tools(
        &sid,
        &[
            "calibr.param.set".to_string(),
            "calibr.review.drawing".to_string(),
        ],
    )?;
    assert_eq!(detail_batch.capabilities.len(), 2);
    assert!(detail_batch.capabilities.contains_key("calibr.param.set"));
    assert!(
        detail_batch
            .capabilities
            .get("calibr.review.drawing")
            .and_then(|d| d.annotations)
            .is_some_and(|a| a.read_only)
    );

    // 3. read_state — all 7 published URIs exist
    let all_uris = vec![
        STATE_URI_PROJECT_SUMMARY.to_string(),
        STATE_URI_SELECTION_ACTIVE.to_string(),
        STATE_URI_FEATURES_TIMELINE.to_string(),
        STATE_URI_SKETCH_DIAGNOSTICS.to_string(),
        STATE_URI_DRAWING_REVIEW.to_string(),
        STATE_URI_SOLVER_STATUS.to_string(),
        STATE_URI_VIEWPORT_CAMERA.to_string(),
    ];
    let state_batch = host.read_state(&sid, &all_uris)?;
    assert_eq!(state_batch.entries.len(), 7);
    let summary = state_batch
        .entries
        .get(STATE_URI_PROJECT_SUMMARY)
        .ok_or("missing project summary state")?;
    assert_eq!(summary.value["revision"], json!(0));

    // 4. run_tool(dry_run=true) — previews diff without mutating revision
    let dry = host
        .run_tool(
            &sid,
            "calibr.param.set",
            json!({ "name": "h", "value": "15 mm" }),
            true,
            Some("rev-0".to_string()),
            Some(5_000),
        )
        .await?;
    assert_eq!(dry.status, Some(JobStatusProto::Exited { code: 0 }));
    let dry_res = dry.result.ok_or("missing dry-run result")?;
    let vol_delta = dry_res["volume_delta_mm3"]
        .as_f64()
        .ok_or("missing volume_delta_mm3")?;
    assert!((vol_delta - 1000.0).abs() < 1e-4);
    assert_eq!(host.engine().revision().await, 0);

    // 5. run_tool commit with expected_revision + undo_token
    let commit = host
        .run_tool(
            &sid,
            "calibr.param.set",
            json!({ "name": "h", "value": "15 mm" }),
            false,
            Some("rev-0".to_string()),
            Some(5_000),
        )
        .await?;
    assert_eq!(commit.status, Some(JobStatusProto::Exited { code: 0 }));
    assert_eq!(commit.revision.as_deref(), Some("rev-1"));
    assert!(commit.undo_token.is_some());
    assert_eq!(host.engine().revision().await, 1);

    // State store updated after commit
    let updated_state = host.read_state(&sid, &[STATE_URI_PROJECT_SUMMARY.to_string()])?;
    let updated_summary = updated_state
        .entries
        .get(STATE_URI_PROJECT_SUMMARY)
        .ok_or("missing updated project summary")?;
    assert_eq!(updated_summary.value["revision"], json!(1));

    // 6. Stale expected_revision triggers RevisionConflict
    let conflict = host
        .run_tool(
            &sid,
            "calibr.param.set",
            json!({ "name": "h", "value": "20 mm" }),
            false,
            Some("rev-0".to_string()),
            Some(5_000),
        )
        .await;
    assert!(matches!(
        conflict,
        Err(CalibrAxpError::Axp(
            axp_core::Error::RevisionConflict { .. }
        ))
    ));

    // 7. Subagent delegation + close_session cleanup
    let (child_sid, _tier, _child_tok) = host
        .delegate_subagent_session(
            &sid,
            &[Capability("tool:calibr.hygiene.audit".to_string())],
            Some(60),
            Some(true),
        )
        .await?;
    let child_idx = host.find_tools(&child_sid, Some("calibr"), None, None, None)?;
    assert_eq!(child_idx.entries.len(), 1);
    assert_eq!(child_idx.entries[0].name, "calibr.hygiene.audit");

    let cancelled = host.close_session(&sid)?;
    assert_eq!(cancelled, 0);
    assert!(host.find_tools(&sid, None, None, None, None).is_err());
    assert!(host.find_tools(&child_sid, None, None, None, None).is_err());

    Ok(())
}

#[tokio::test]
async fn drawing_review_detects_hole_mismatch_and_missing_title_block() -> TestResult {
    let doc = CstDocument::parse(SAMPLE_HOLE_DOC)?;
    let host = CalibrAxpHost::new(doc, None)?;
    let dir = tempfile::tempdir()?;

    // Attach a drawing sheet with missing title/material/rev and a mismatched hole diameter (10 mm vs modeled 8 mm).
    let mut sheet = DrawingSheet::new(
        SheetSize::A3,
        ProjectionStandard::AsmeThirdAngle,
        PartMetadata {
            part_number: "CAL-100".to_string(),
            title: String::new(),
            material: String::new(),
            finish: "AS MACHINED".to_string(),
            drawn_by: "ENG".to_string(),
            checked_by: "QA".to_string(),
            scale_label: "1:1".to_string(),
            units_label: "IN".to_string(),
        },
    );
    sheet.hole_tables.push(HoleTable {
        view_id: 1,
        datum_origin_2d: [0.0, 0.0],
        specs: Vec::new(),
        entries: vec![HoleTableEntry {
            tag: "A1".to_string(),
            x_mm: 20.0,
            y_mm: 20.0,
            diameter_mm: 10.0,
            callout: "Ø10.00 THRU".to_string(),
        }],
        table_origin_mm: [220.0, 180.0],
    });
    host.engine().set_drawing_sheet(Some(sheet)).await;

    let (sid, _token) = host
        .open_ai_session(dir.path(), EnforcementTier::DevNone, None)
        .await?;

    let resp = host
        .run_tool(
            &sid,
            "calibr.review.drawing",
            json!({}),
            false,
            None,
            Some(5_000),
        )
        .await?;
    assert_eq!(resp.status, Some(JobStatusProto::Exited { code: 0 }));
    let report: DrawingReviewReport =
        serde_json::from_value(resp.result.ok_or("missing drawing review result")?)?;

    assert!(!report.passed);
    let hole_finding = report
        .findings
        .iter()
        .find(|f| f.category == DrawingFindingCategory::HoleMismatch)
        .ok_or("expected hole mismatch finding")?;
    assert_eq!(
        hole_finding.annotation_id.as_deref(),
        Some("hole_table:0:A1")
    );
    assert_eq!(hole_finding.feature_id, Some(2));

    let title_ids: Vec<&str> = report
        .findings
        .iter()
        .filter(|f| f.category == DrawingFindingCategory::TitleBlock)
        .map(|f| f.id.as_str())
        .collect();
    assert!(title_ids.contains(&"title_block:missing_title"));
    assert!(title_ids.contains(&"title_block:missing_material"));
    assert!(title_ids.contains(&"title_block:units_mismatch"));
    assert!(title_ids.contains(&"title_block:missing_rev"));

    Ok(())
}

#[tokio::test]
async fn sketch_tutor_diagnoses_rebuild_and_constraint_errors() -> TestResult {
    let doc = CstDocument::parse(BROKEN_REBUILD_DOC)?;
    let host = CalibrAxpHost::new(doc, None)?;
    let dir = tempfile::tempdir()?;

    // Add an over-constrained sketch with conflicting distance constraints on the same segment.
    let plane = SketchPlane::xy();
    let mut sketch = Sketch2d::new(plane);
    let anchor = sketch.add_point([0.0, 0.0], true, false)?;
    let seg = sketch.add_line([0.0, 0.0], [10.0, 0.0], false, false)?;
    let p0 = PointHandle::SegmentStart(seg);
    let p1 = PointHandle::SegmentEnd(seg);
    sketch.add_constraint(SketchConstraint::Coincident(PointHandle::Point(anchor), p0))?;
    sketch.add_constraint(SketchConstraint::Horizontal(seg))?;
    sketch.add_constraint(SketchConstraint::Distance(p0, p1, 10.0))?;
    sketch.add_constraint(SketchConstraint::Distance(p0, p1, 15.0))?;
    host.engine().set_sketch("MainSketch", sketch).await;

    let (sid, _token) = host
        .open_ai_session(dir.path(), EnforcementTier::DevNone, None)
        .await?;

    let resp = host
        .run_tool(
            &sid,
            "calibr.tutor.diagnose",
            json!({}),
            false,
            None,
            Some(5_000),
        )
        .await?;
    assert_eq!(resp.status, Some(JobStatusProto::Exited { code: 0 }));
    let report: TutorDiagnosisReport =
        serde_json::from_value(resp.result.ok_or("missing tutor diagnosis result")?)?;

    assert!(!report.healthy);
    assert!(
        !report.sketch_issues.is_empty(),
        "expected sketch conflict issue"
    );
    assert!(
        report.sketch_issues[0].over_constrained > 0
            || !report.sketch_issues[0].conflicts.is_empty()
    );
    assert!(
        !report.rebuild_issues.is_empty(),
        "expected feature rebuild error"
    );
    assert_eq!(report.rebuild_issues[0].feature_id, Some(1));
    assert!(!report.highlighted_entities.is_empty());

    // The suggested repair patch must be dry-run previewable and fix the invalid negative width.
    let repair_patch = report
        .suggested_patch
        .ok_or("expected suggested repair patch")?;
    let outcome = host
        .engine()
        .commit_patch(repair_patch, "apply tutor repair", None)
        .await?;
    assert_eq!(outcome.revision, 1);

    Ok(())
}

#[tokio::test]
async fn screenshot_emits_png_artifact_and_read_artifact_slices_bytes() -> TestResult {
    let doc = CstDocument::parse(SAMPLE_BOX_DOC)?;
    // Valid PNG magic header followed by deterministic payload bytes.
    let fake_png = vec![
        0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D',
        b'R',
    ];
    let viewport: Arc<dyn ViewportHost> = Arc::new(StubPngViewportHost {
        png_bytes: fake_png.clone(),
    });
    let host = CalibrAxpHost::new(doc, Some(viewport))?;
    let dir = tempfile::tempdir()?;

    let (sid, _token) = host
        .open_ai_session(dir.path(), EnforcementTier::DevNone, None)
        .await?;

    let resp = host
        .run_tool(
            &sid,
            "calibr.view.screenshot",
            json!({ "width": 320, "height": 240 }),
            false,
            None,
            Some(5_000),
        )
        .await?;
    assert_eq!(resp.status, Some(JobStatusProto::Exited { code: 0 }));
    assert_eq!(resp.artifacts.len(), 1);
    let art_ref = &resp.artifacts[0];
    assert_eq!(art_ref.media_type, "image/png");
    assert_eq!(art_ref.byte_len, fake_png.len() as u64);

    // Full artifact read
    let full = host.read_artifact(&art_ref.artifact_id, None, None)?;
    assert_eq!(full.bytes, fake_png);

    // Byte-range slice read (PNG 8-byte signature)
    let slice = host.read_artifact(&art_ref.artifact_id, Some(0), Some(8))?;
    assert_eq!(slice.bytes, &fake_png[0..8]);
    assert_eq!(slice.total_byte_len, fake_png.len() as u64);

    Ok(())
}

#[tokio::test]
async fn destructive_reset_requires_approval_and_clears_state() -> TestResult {
    let doc = CstDocument::parse(SAMPLE_BOX_DOC)?;
    let host = CalibrAxpHost::new(doc, None)?;
    let dir = tempfile::tempdir()?;

    let (sid, _token) = host
        .open_ai_session(dir.path(), EnforcementTier::DevNone, None)
        .await?;

    let started = host
        .run_tool(&sid, "calibr.doc.reset", json!({}), false, None, None)
        .await?;

    let mut approval_id = None;
    for _ in 0..100 {
        let status = host.runtime().job_status(&sid, &started.job_id)?;
        if let JobStatusProto::AwaitingApproval {
            approval_id: aid, ..
        } = status.status
        {
            approval_id = Some(aid);
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let aid = approval_id.ok_or("expected reset job to pause awaiting approval")?;

    let approved = host.approve_job(&sid, &started.job_id, aid, ApprovalDecision::Approve, None)?;
    assert!(approved.ok);

    let done = host
        .runtime()
        .wait_job_response(&sid, &started.job_id, 5_000)
        .await?;
    assert_eq!(done.status, Some(JobStatusProto::Exited { code: 0 }));
    assert_eq!(host.engine().revision().await, 1);
    assert!(host.engine().document().await.features().is_empty());

    Ok(())
}

#[tokio::test]
async fn loopback_router_enforces_bootstrap_token_and_dispatches() -> TestResult {
    let doc = CstDocument::parse(SAMPLE_BOX_DOC)?;
    let host = CalibrAxpHost::new(doc, None)?;
    let dir = tempfile::tempdir()?;

    let router = build_loopback_router(host.runtime().clone(), "calibr-secret", dir.path())?;
    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "session.open",
        "params": {
            "workspace": dir.path().to_string_lossy(),
            "sandbox_tier": "dev-none",
            "capabilities": ["tool:calibr.hygiene.audit"]
        }
    })
    .to_string();

    let resp = router
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/")
                .header(header::HOST, "127.0.0.1:7300")
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::AUTHORIZATION, "Bearer calibr-secret")
                .body(Body::from(body))?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await?;
    let json_val: Value = serde_json::from_slice(&bytes)?;
    assert!(
        json_val.get("result").is_some(),
        "expected session.open result, got {json_val}"
    );

    Ok(())
}

#[tokio::test]
async fn tooling_review_capability_reports_continuity_draft_undercut_and_step_artifact()
-> TestResult {
    let doc = CstDocument::parse(SAMPLE_BOX_DOC)?;
    let host = CalibrAxpHost::new(doc, None)?;
    let dir = tempfile::tempdir()?;

    let (sid, _token) = host
        .open_ai_session(dir.path(), EnforcementTier::DevNone, None)
        .await?;

    let resp = host
        .run_tool(
            &sid,
            "calibr.review.tooling",
            json!({
                "pull_dir": [0, 0, 1],
                "min_draft_deg": 2.0,
                "export_step": true
            }),
            false,
            None,
            Some(10_000),
        )
        .await?;
    assert_eq!(resp.status, Some(JobStatusProto::Exited { code: 0 }));

    let report: ToolingReviewReport =
        serde_json::from_value(resp.result.ok_or("missing tooling review result")?)?;
    assert_eq!(report.bodies_analyzed, 1);
    assert_eq!(report.open_edge_count, 0);
    assert_eq!(report.g0_only_count, 12);
    assert!(report.worst_g0_gap_mm < 1e-6);
    assert!((report.worst_g1_angle_deg - 90.0).abs() < 1e-3);
    assert!((report.core_area_mm2 - 200.0).abs() < 1e-3);
    assert!((report.cavity_area_mm2 - 200.0).abs() < 1e-3);
    assert!((report.marginal_draft_area_mm2 - 600.0).abs() < 1e-3);
    assert_eq!(report.undercut_triangle_count, 0);
    assert_eq!(report.undercut_area_mm2, 0.0);
    assert!(report.parting_line_count >= 1);
    assert!(!report.tooling_ready);
    assert!(!report.tooling_review_ready);
    assert!(!report.findings.is_empty());

    assert_eq!(resp.artifacts.len(), 1);
    let art_ref = &resp.artifacts[0];
    assert_eq!(art_ref.media_type, "application/step");
    assert!(art_ref.byte_len > 0);
    assert_eq!(
        report.step_artifact_id.as_deref(),
        Some(art_ref.artifact_id.as_str())
    );

    let step_slice = host.read_artifact(&art_ref.artifact_id, None, None)?;
    assert!(!step_slice.bytes.is_empty());
    let step_text = std::str::from_utf8(&step_slice.bytes)?;
    assert!(step_text.starts_with("ISO-10303-21;"));
    assert!(step_text.contains("AP242"));
    assert!(step_text.contains("END-ISO-10303-21;"));

    let state_batch = host.read_state(&sid, &[STATE_URI_TOOLING_REVIEW.to_string()])?;
    let published = state_batch
        .entries
        .get(STATE_URI_TOOLING_REVIEW)
        .ok_or("missing state://tooling/review snapshot")?;
    let published_report: ToolingReviewReport = serde_json::from_value(published.value.clone())?;
    assert_eq!(published_report, report);

    Ok(())
}
