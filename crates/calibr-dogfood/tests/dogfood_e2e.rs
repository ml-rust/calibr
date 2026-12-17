//! End-to-end pure-AXP `1.0.0` dogfooding tests for `calibr-dogfood`.

use std::path::PathBuf;
use std::sync::Arc;

use calibr_app::StudioState;
use calibr_axp::{LiveStudioController, build_loopback_router};
use calibr_dogfood::{
    IndependentAuditor, ScriptedBlindActor, ScriptedStep, TicketCategory, load_scenario,
    load_scenarios_dir, run_blind_actor,
};
use serde_json::json;
use tempfile::TempDir;
use tokio::sync::Mutex;
use tokio::task::JoinHandle;

const MOUNTING_BRACKET_CST: &str = r#"calibr 1
units mm
lifecycle in_work

body 1 "MountingBracket"

feature 1 box "base_flange" body=1 {
    origin = [0 mm, 0 mm, 0 mm]
    width = 80 mm
    depth = 40 mm
    height = 10 mm
}

feature 2 box "upright_wall" body=1 deps=1 {
    origin = [0 mm, 0 mm, 10 mm]
    width = 12 mm
    depth = 40 mm
    height = 50 mm
}

feature 3 cut "mounting_slot" body=1 deps=2 {
    plane = xz
    origin_uv = [30 mm, 2 mm]
    width = 20 mm
    height = 6 mm
    distance = 15 mm
}
"#;

struct LiveServerHarness {
    _workspace: TempDir,
    workspace_root: PathBuf,
    base_url: String,
    token: String,
    pump_handle: JoinHandle<()>,
    server_handle: JoinHandle<()>,
}

impl Drop for LiveServerHarness {
    fn drop(&mut self) {
        self.server_handle.abort();
        self.pump_handle.abort();
    }
}

async fn spawn_live_studio_axp_server() -> Result<LiveServerHarness, Box<dyn std::error::Error>> {
    let workspace = tempfile::tempdir()?;
    let workspace_root = workspace.path().to_path_buf();

    let (controller, mut rx) = LiveStudioController::channel();
    let mut state = StudioState::blank();
    state.automation_enabled = true;
    state.history.file_path = Some(workspace_root.join("project.calibr"));
    state.live_controller = Some(controller.clone());
    state.sync_automation();
    let host = state.ensure_axp_host()?;

    let shared_state = Arc::new(Mutex::new(state));
    let pump_state = Arc::clone(&shared_state);
    let pump_handle = tokio::spawn(async move {
        while let Some(env) = rx.recv().await {
            let reply = {
                let mut st = pump_state.lock().await;
                st.dispatch_action(&env.action)
                    .map_err(|err| err.to_string())
            };
            let _ = env.reply_tx.send(reply);
        }
    });

    let token = "dogfood-e2e-axp-bearer-token-0123456789".to_owned();
    let router = build_loopback_router(host.runtime().clone(), &token, &workspace_root)?;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let base_url = format!("http://{addr}");
    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    Ok(LiveServerHarness {
        _workspace: workspace,
        workspace_root,
        base_url,
        token,
        pump_handle,
        server_handle,
    })
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn all_checked_in_scenario_specs_load_and_validate() -> Result<(), Box<dyn std::error::Error>> {
    let root = repo_root();
    let public_specs = load_scenarios_dir(&root.join("scenarios/public"))?;
    assert!(
        public_specs.iter().any(|s| s.id == "mounting_bracket"),
        "missing scenarios/public/mounting_bracket.toml"
    );

    let heldout_specs = load_scenarios_dir(&root.join("scenarios/heldout"))?;
    assert!(
        heldout_specs.iter().any(|s| s.id == "flanged_housing"),
        "missing scenarios/heldout/flanged_housing.toml"
    );
    Ok(())
}

#[tokio::test]
async fn mounting_bracket_blind_axp_e2e_passes_independent_auditor()
-> Result<(), Box<dyn std::error::Error>> {
    let scenario = load_scenario(&repo_root().join("scenarios/public/mounting_bracket.toml"))?;
    let harness = spawn_live_studio_axp_server().await?;

    let mut actor = ScriptedBlindActor::new(vec![
        ScriptedStep {
            capability: "calibr.doc.apply_cst".to_owned(),
            params: json!({
                "cst": MOUNTING_BRACKET_CST,
                "dry_run": false,
            }),
            describe_first: true,
        },
        ScriptedStep {
            capability: "calibr.material.assign".to_owned(),
            params: json!({
                "preset": "al_6061_t6",
                "body_id": 1,
            }),
            describe_first: true,
        },
        ScriptedStep {
            capability: "calibr.sim.fea".to_owned(),
            params: json!({
                "body_id": 1,
                "target_edge_mm": 8.0,
                "load_newtons": 500.0,
            }),
            describe_first: true,
        },
        ScriptedStep {
            capability: "calibr.drawing.generate".to_owned(),
            params: json!({
                "title": "Mounting Bracket",
                "format": "svg",
                "path": "deliverables/mounting_bracket.svg",
            }),
            describe_first: true,
        },
        ScriptedStep {
            capability: "calibr.ui.action".to_owned(),
            params: json!({
                "action": "doc_save",
                "path": "deliverables/mounting_bracket.calibr",
            }),
            describe_first: false,
        },
        ScriptedStep {
            capability: "calibr.io.export".to_owned(),
            params: json!({
                "format": "step",
                "path": "deliverables/mounting_bracket.step",
            }),
            describe_first: true,
        },
        ScriptedStep {
            capability: "calibr.io.export".to_owned(),
            params: json!({
                "format": "3mf",
                "path": "deliverables/mounting_bracket.3mf",
            }),
            describe_first: false,
        },
    ]);

    let trace = run_blind_actor(
        &harness.base_url,
        Some(&harness.token),
        &scenario,
        &mut actor,
    )
    .await?;

    assert!(
        trace
            .discovered_capabilities
            .iter()
            .any(|cap| cap == "calibr.doc.apply_cst")
    );
    assert!(
        trace
            .discovered_capabilities
            .iter()
            .any(|cap| cap == "calibr.view.screenshot")
    );
    assert_eq!(trace.retry_count, 0, "actor calls: {:?}", trace.calls);
    assert!(
        harness
            .workspace_root
            .join("deliverables/mounting_bracket.calibr")
            .is_file()
    );
    assert!(
        harness
            .workspace_root
            .join("deliverables/mounting_bracket.svg")
            .is_file()
    );
    assert!(
        harness
            .workspace_root
            .join("deliverables/mounting_bracket.step")
            .is_file()
    );
    assert!(
        harness
            .workspace_root
            .join("deliverables/mounting_bracket.3mf")
            .is_file()
    );

    let auditor = IndependentAuditor::new(".dogfood-audit");
    let report = auditor
        .audit(
            &harness.base_url,
            Some(&harness.token),
            &scenario,
            Some(&trace),
        )
        .await?;

    assert!(
        report.passed,
        "independent audit failed: checks={:?}, tickets={:?}",
        report.checks, report.tickets
    );
    assert!(
        report.tickets.is_empty(),
        "unexpected tickets: {:?}",
        report.tickets
    );
    assert!(report.friction.retry_count <= 2);

    for angle in &scenario.checks.screenshot_angles {
        let key = format!("screenshot:{angle}");
        let byte_len = report
            .artifacts_checked
            .get(&key)
            .copied()
            .ok_or_else(|| format!("missing checked artifact `{key}`"))?;
        assert!(byte_len > 0, "empty PNG for `{key}`");
        let check = report
            .checks
            .iter()
            .find(|c| c.name == key)
            .ok_or_else(|| format!("missing oracle check `{key}`"))?;
        assert!(
            check.passed,
            "screenshot check `{key}` failed: {}",
            check.detail
        );
    }

    Ok(())
}

#[tokio::test]
async fn broken_actor_run_fails_auditor_and_emits_typed_tickets()
-> Result<(), Box<dyn std::error::Error>> {
    let scenario = load_scenario(&repo_root().join("scenarios/public/mounting_bracket.toml"))?;
    let harness = spawn_live_studio_axp_server().await?;

    let mut actor = ScriptedBlindActor::new(vec![ScriptedStep {
        capability: "calibr.doc.apply_cst".to_owned(),
        params: json!({
            "cst": "this is not valid calibr cst syntax",
            "dry_run": false,
        }),
        describe_first: true,
    }]);

    let trace = run_blind_actor(
        &harness.base_url,
        Some(&harness.token),
        &scenario,
        &mut actor,
    )
    .await?;
    assert_eq!(trace.retry_count, 1);

    let auditor = IndependentAuditor::new(".dogfood-audit");
    let report = auditor
        .audit(
            &harness.base_url,
            Some(&harness.token),
            &scenario,
            Some(&trace),
        )
        .await?;

    assert!(!report.passed);
    assert!(!report.tickets.is_empty());
    assert!(
        report
            .tickets
            .iter()
            .any(|t| matches!(t.category, TicketCategory::Cst | TicketCategory::Kernel))
    );
    for ticket in &report.tickets {
        assert!(!ticket.summary.trim().is_empty());
        assert!(!ticket.evidence.trim().is_empty());
    }

    Ok(())
}
