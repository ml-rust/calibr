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

    // Mass/weight/deflection/displacement/stiffness also route to simulation tools.
    for prompt in [
        "Reduce beam mass below 120 g",
        "Check maximum deflection and stiffness",
        "Lower part weight under load",
        "Verify tip displacement under 0.5 mm",
    ] {
        let sel = select_direct_tools_for_prompt(prompt);
        assert!(sel.contains(&"calibr.sim.optimize"), "prompt: {prompt}");
    }

    // Optimization keywords route to AnalyzeReadOnly (which includes calibr.sim.optimize).
    assert_eq!(
        crate::classify_turn_intent(
            "Optimize bracket FOS >= 2.5",
            &CALIBR_ASSISTANT_PROFILE.lexicon
        ),
        crate::TurnIntent::AnalyzeReadOnly
    );
    assert_eq!(
        crate::classify_turn_intent(
            "Reinforce the cantilever beam",
            &CALIBR_ASSISTANT_PROFILE.lexicon
        ),
        crate::TurnIntent::AnalyzeReadOnly
    );
    Ok(())
}

#[tokio::test]
async fn calibr_sim_optimize_honors_sim_study_tet10_and_cancellation_token() -> TestResult {
    let doc = CstDocument::parse(CANTILEVER_DOC)?;
    let host = CalibrAxpHost::new(doc.clone(), None)?;
    host.engine().sync_from_live_state(LiveEngineSync {
        doc: doc.clone(),
        evaluation: None,
        sketches: BTreeMap::new(),
        drawing_sheet: None,
        active_view: ActiveViewSnapshot::default(),
        selection_summary: SelectionSummary::default(),
        undo_depth: 0,
        redo_depth: 0,
        doc_hash: doc.content_hash(),
        eval_revision: 1,
        scene_revision: 1,
        sim_study: Some(json!({
            "element_order": "Tet10Straight",
            "fixed_set": "x_min",
            "load_set": "x_max",
        })),
    });

    // 1. Cancelled token aborts before running headless or live dispatch.
    let token = axp_core::CancellationToken::new();
    token.cancel();
    let cancel_err = crate::workflows_optimize::execute_sim_optimize_cap(
        host.engine(),
        &json!({ "min_fos": 2.5, "load_newtons": -2000.0 }),
        None,
        token,
    )
    .await
    .err()
    .ok_or("expected cancelled token to return JobCancelled")?;
    assert!(matches!(cancel_err, axp_core::Error::JobCancelled));

    // 2. Non-cancelled Tet10Straight run converges accurately on underscore x_min/x_max sets.
    let dir = tempfile::tempdir()?;
    let (sid, _cap) = host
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
                "target_edge_mm": 6.0,
            }),
            false,
            None,
            Some(45_000),
        )
        .await?;
    assert_eq!(resp.status, Some(JobStatusProto::Exited { code: 0 }));
    let out = resp.result.ok_or("missing Tet10 optimize output payload")?;
    assert_eq!(out["converged"], json!(true));
    assert_eq!(out["status"], json!("converged"));
    let after_fos = out["after"]["min_fos"]
        .as_f64()
        .ok_or("missing Tet10 after.min_fos")?;
    assert!(after_fos >= 2.5, "Tet10 after_fos={after_fos}");
    Ok(())
}

#[tokio::test]
async fn calibr_sim_optimize_live_controller_forwards_overrides_and_normalizes_output() -> TestResult
{
    use crate::StudioAction;

    let doc = CstDocument::parse(CANTILEVER_DOC)?;
    let (controller, mut rx) = LiveStudioController::channel();
    let recorded = Arc::new(tokio::sync::Mutex::new(Vec::<StudioAction>::new()));
    let recorded_clone = Arc::clone(&recorded);
    let pump = tokio::spawn(async move {
        while let Some(env) = rx.recv().await {
            recorded_clone.lock().await.push(env.action.clone());
            let _ = env.reply_tx.send(Ok(crate::StudioActionResult {
                ok: true,
                summary: "Converged in live Studio".to_owned(),
                toast: None,
                state: None,
                data: json!({
                    "converged": true,
                    "already_satisfied": false,
                    "iterations": 3,
                    "before": { "min_fos": 1.1, "mass_g": 78.5 },
                    "after": { "min_fos": 2.6, "mass_g": 112.0 },
                }),
            }));
        }
    });

    let host = CalibrAxpHost::with_live_controller(doc, None, controller)?;
    let dir = tempfile::tempdir()?;
    let (sid, _tok) = host
        .open_ai_session(dir.path(), EnforcementTier::DevNone, None)
        .await?;

    let resp = host
        .run_tool(
            &sid,
            "calibr.sim.optimize",
            json!({
                "min_fos": 2.5,
                "target_param": "height",
                "max_iters": 8,
                "material": "al6061",
                "load_newtons": -1500.0,
                "fixed_set": "x_min",
                "load_set": "x_max",
                "target_edge_mm": 5.5,
            }),
            false,
            None,
            Some(5_000),
        )
        .await?;
    assert_eq!(resp.status, Some(JobStatusProto::Exited { code: 0 }));
    let out = resp.result.ok_or("missing live optimize payload")?;
    assert_eq!(out["status"], json!("converged"));
    assert_eq!(out["converged"], json!(true));
    assert_eq!(out["iterations"], json!(3));
    assert_eq!(out["dry_run"], json!(true));
    assert_eq!(out["before"]["min_fos"], json!(1.1));
    assert_eq!(out["after"]["min_fos"], json!(2.6));

    let actions = recorded.lock().await;
    assert_eq!(actions.len(), 1);
    assert!(matches!(
        &actions[0],
        StudioAction::AssistantOptimizeDesign {
            min_fos: Some(f),
            target_param: Some(p),
            max_iters: Some(8),
            material: Some(m),
            load_newtons: Some(l),
            fixed_set: Some(fs),
            load_set: Some(ls),
            target_edge_mm: Some(e),
            ..
        } if (*f - 2.5).abs() < 1e-9
            && p == "height"
            && m == "al6061"
            && (*l - (-1500.0)).abs() < 1e-9
            && fs == "x_min"
            && ls == "x_max"
            && (*e - 5.5).abs() < 1e-9
    ));
    pump.abort();
    Ok(())
}
