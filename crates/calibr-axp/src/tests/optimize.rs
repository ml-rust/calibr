//! Headless AXP integration tests for `calibr.sim.optimize`.

use super::support::*;

const CANTILEVER_DOC: &str = concat!(
    "calibr 1\n",
    "units mm\n",
    "lifecycle in_work\n",
    "param length = 100 mm\n",
    "param width = 10 mm\n",
    "param height = 10 mm\n",
    "body 1 \"Cantilever\"\n",
    "feature 1 box \"Beam\" body=1 {\n",
    "    dx = length\n",
    "    dy = width\n",
    "    dz = height\n",
    "}\n",
);

#[tokio::test]
async fn calibr_sim_optimize_headless_converges_without_mutating_revision() -> TestResult {
    let doc = CstDocument::parse(CANTILEVER_DOC)?;
    let initial_hash = doc.content_hash();
    let host = CalibrAxpHost::new(doc, None)?;
    let initial_rev = host.engine().revision().await;

    let dir = tempfile::tempdir()?;
    let (sid, _token) = host
        .open_ai_session(dir.path(), EnforcementTier::DevNone, None)
        .await?;

    let resp = host
        .run_tool(
            &sid,
            "calibr.sim.optimize",
            json!({
                "min_fos": 2.5,
                "target_param": "height",
                "max_iters": 10,
                "load_newtons": -2000.0,
            }),
            false,
            None,
            Some(30_000),
        )
        .await?;
    assert_eq!(resp.status, Some(JobStatusProto::Exited { code: 0 }));

    let out = resp
        .result
        .ok_or("missing calibr.sim.optimize result payload")?;
    assert_eq!(out["converged"], json!(true));
    assert_eq!(out["status"], json!("converged"));
    assert_eq!(out["dry_run"], json!(true));

    let before_fos = out["before"]["min_fos"]
        .as_f64()
        .ok_or("missing before.min_fos")?;
    let after_fos = out["after"]["min_fos"]
        .as_f64()
        .ok_or("missing after.min_fos")?;
    assert!(
        before_fos < 2.0,
        "expected baseline min_fos < 2.0, got {before_fos}"
    );
    assert!(
        after_fos >= 2.5,
        "expected optimized min_fos >= 2.5, got {after_fos}"
    );
    assert!(out["iterations"].as_u64().unwrap_or(0) >= 1);
    assert!(out["patch"].is_object());
    assert!(out["diff"].is_object());

    // Read-only / dry-run invariant: session document and revision stay unchanged.
    assert_eq!(host.engine().revision().await, initial_rev);
    assert_eq!(host.engine().document().await.content_hash(), initial_hash);

    // Intent routing exposes calibr.sim.optimize within 5..=7 tools.
    let direct = select_direct_tools_for_prompt("Optimize height so FOS >= 2.5");
    assert!((5..=7).contains(&direct.len()));
    assert!(direct.contains(&"calibr.sim.optimize"));
    Ok(())
}
