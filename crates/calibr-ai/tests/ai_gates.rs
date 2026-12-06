//! Phase 6 Unit 2 Exit Gate tests for `calibr-ai`:
//! MCP JSON-RPC dry-run/apply/undo, `.calibr` CST LSP diagnostics/hover/completion,
//! 3D visual Git diff, and IDF 3.0 ECAD round-trip + B-Rep evaluation.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use calibr_ai::{
    ApplyPatchResponse, ComputeMassReport, DiffStatus, IdfUnit, LspServer, McpServer, ModelDiff,
    complete_at, diagnose_document, diff_documents, hover_at, idf_to_cst_document, parse_idf_emn,
    parse_idf_emp, write_idf_emn, write_idf_emp,
};
use calibr_features::{EvaluatorConfig, evaluate_document};
use calibr_model::{BodyId, CstDocument, CstPatch, FeatureId, LifecycleState, PatchOp};
use serde_json::{Value, json};

fn call_mcp(server: &mut McpServer, id: u64, method: &str, params: Value) -> Result<Value, String> {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method,
        "params": params
    });
    let raw_req = serde_json::to_string(&req).map_err(|e| e.to_string())?;
    let raw_resp = server.handle_json_rpc(&raw_req);
    serde_json::from_str(&raw_resp).map_err(|e| e.to_string())
}

fn call_lsp(server: &mut LspServer, payload: Value) -> Result<Option<Value>, String> {
    let raw_req = serde_json::to_string(&payload).map_err(|e| e.to_string())?;
    match server.handle_message(&raw_req) {
        Some(raw_resp) => {
            let parsed = serde_json::from_str(&raw_resp).map_err(|e| e.to_string())?;
            Ok(Some(parsed))
        }
        None => Ok(None),
    }
}

#[test]
fn mcp_dry_run_cst_patch_apply_and_undo() -> Result<(), Box<dyn std::error::Error>> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param width = 40 mm\n",
        "param depth = 20 mm\n",
        "param height = 10 mm\n",
        "body 1 \"Bracket\"\n",
        "feature 1 box \"Base\" body=1 {\n",
        "    width = width\n",
        "    depth = depth\n",
        "    height = height\n",
        "}\n",
    );
    let doc = CstDocument::parse(src)?;
    let original_text = doc.to_text();
    let original_hash = doc.content_hash();
    let mut server = McpServer::with_default_config(doc);

    let init_resp = call_mcp(&mut server, 1, "initialize", json!({}))?;
    assert_eq!(init_resp["result"]["protocolVersion"], "2024-11-05");
    assert!(init_resp["result"]["capabilities"]["tools"].is_object());

    let list_resp = call_mcp(&mut server, 2, "tools/list", json!({}))?;
    let tools = list_resp["result"]["tools"]
        .as_array()
        .ok_or("tools/list missing array")?;
    let tool_names: Vec<&str> = tools
        .iter()
        .filter_map(|t| t.get("name").and_then(Value::as_str))
        .collect();
    for required in [
        "inspect_document",
        "resolve_parameters",
        "compute_mass",
        "dry_run_patch",
        "apply_patch",
        "import_idf_board",
    ] {
        assert!(
            tool_names.contains(&required),
            "missing registered MCP tool `{required}`"
        );
    }

    let inspect_resp = call_mcp(
        &mut server,
        3,
        "tools/call",
        json!({ "name": "inspect_document", "arguments": {} }),
    )?;
    assert_eq!(
        inspect_resp["result"]["structuredContent"]["lifecycle"],
        "InWork"
    );

    let resolve_resp = call_mcp(
        &mut server,
        4,
        "tools/call",
        json!({ "name": "resolve_parameters", "arguments": { "unit": "in" } }),
    )?;
    let resolved_params = resolve_resp["result"]["structuredContent"]["parameters"]
        .as_array()
        .ok_or("resolve_parameters missing array")?;
    let width_in = resolved_params
        .iter()
        .find(|p| p["name"] == "width")
        .and_then(|p| p["value"].as_f64())
        .ok_or("missing resolved width")?;
    assert!((width_in - (40.0 / 25.4)).abs() < 1e-9);

    let grow_patch = CstPatch::single(PatchOp::UpsertParam {
        name: "height".to_string(),
        expr: "15 mm".to_string(),
    });
    let dry_resp = call_mcp(
        &mut server,
        5,
        "tools/call",
        json!({
            "name": "dry_run_patch",
            "arguments": { "patch": grow_patch }
        }),
    )?;
    let dry_diff: ModelDiff =
        serde_json::from_value(dry_resp["result"]["structuredContent"].clone())?;
    assert!((dry_diff.summary.volume_delta_mm3 - 4000.0).abs() < 1e-6);
    assert_eq!(dry_diff.bodies.len(), 1);
    assert_eq!(dry_diff.bodies[0].status, DiffStatus::Modified);
    assert!((dry_diff.bodies[0].volume_delta_mm3 - 4000.0).abs() < 1e-6);
    assert_eq!(server.document().to_text(), original_text);
    assert_eq!(server.document().content_hash(), original_hash);

    let apply_resp = call_mcp(
        &mut server,
        6,
        "tools/call",
        json!({
            "name": "apply_patch",
            "arguments": { "patch": grow_patch }
        }),
    )?;
    let applied: ApplyPatchResponse =
        serde_json::from_value(apply_resp["result"]["structuredContent"].clone())?;
    assert!((applied.diff.summary.volume_delta_mm3 - 4000.0).abs() < 1e-6);
    assert_ne!(server.document().content_hash(), original_hash);

    let mass_resp = call_mcp(
        &mut server,
        7,
        "tools/call",
        json!({ "name": "compute_mass", "arguments": {} }),
    )?;
    let mass_report: ComputeMassReport =
        serde_json::from_value(mass_resp["result"]["structuredContent"].clone())?;
    assert_eq!(mass_report.bodies.len(), 1);
    assert!((mass_report.bodies[0].mass.volume_mm3 - 12000.0).abs() < 1e-6);
    let combined = mass_report
        .combined_mass
        .as_ref()
        .ok_or("missing combined_mass")?;
    assert!((combined.mass_kg - 12000.0 * 7850.0 * 1e-9).abs() < 1e-12);

    let undo_resp = call_mcp(
        &mut server,
        8,
        "tools/call",
        json!({
            "name": "apply_patch",
            "arguments": { "patch": applied.inverse_patch }
        }),
    )?;
    let undone: ApplyPatchResponse =
        serde_json::from_value(undo_resp["result"]["structuredContent"].clone())?;
    assert!((undone.diff.summary.volume_delta_mm3 + 4000.0).abs() < 1e-6);
    assert_eq!(server.document().to_text(), original_text);
    assert_eq!(server.document().content_hash(), original_hash);

    let freeze_patch = CstPatch::single(PatchOp::SetLifecycle(LifecycleState::InReview));
    let _ = call_mcp(
        &mut server,
        9,
        "tools/call",
        json!({
            "name": "apply_patch",
            "arguments": { "patch": freeze_patch }
        }),
    )?;
    let blocked_resp = call_mcp(
        &mut server,
        10,
        "tools/call",
        json!({
            "name": "apply_patch",
            "arguments": { "patch": grow_patch }
        }),
    )?;
    assert!(blocked_resp.get("error").is_some());
    assert_eq!(
        server.document().header().lifecycle,
        LifecycleState::InReview
    );

    Ok(())
}

#[test]
fn lsp_live_sync_hover_diagnostics_and_completion() -> Result<(), Box<dyn std::error::Error>> {
    let mut lsp = LspServer::new();
    let uri = "file:///bracket.calibr";
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param base_w = 50 mm\n",
        "param flange_w = base_w / 2\n",
        "param bend_angle = 45 deg\n",
        "body 1 \"Plate\"\n",
        "feature 1 box \"Base\" body=1 {\n",
        "    width = base_w\n",
        "    depth = flange_w\n",
        "    height = 5 mm\n",
        "}\n",
    );

    let init = call_lsp(
        &mut lsp,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {}
        }),
    )?
    .ok_or("initialize returned no response")?;
    assert_eq!(init["result"]["capabilities"]["hoverProvider"], true);

    let open_notif = call_lsp(
        &mut lsp,
        json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": { "uri": uri, "text": src }
            }
        }),
    )?
    .ok_or("didOpen returned no diagnostics")?;
    assert_eq!(open_notif["method"], "textDocument/publishDiagnostics");
    let open_diags = open_notif["params"]["diagnostics"]
        .as_array()
        .ok_or("missing open diagnostics array")?;
    assert!(open_diags.is_empty());

    let hover_resp = call_lsp(
        &mut lsp,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "textDocument/hover",
            "params": {
                "textDocument": { "uri": uri },
                "position": { "line": 4, "character": 8 }
            }
        }),
    )?
    .ok_or("hover returned no response")?;
    let hover_text = hover_resp["result"]["contents"]["value"]
        .as_str()
        .ok_or("missing hover markdown")?;
    assert!(hover_text.contains("25 mm"), "hover was: {hover_text}");

    let angle_hover = hover_at(src, 5, 8).ok_or("missing bend_angle hover")?;
    assert!(angle_hover.contains("45 deg"), "hover was: {angle_hover}");

    let symbols_resp = call_lsp(
        &mut lsp,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "textDocument/documentSymbol",
            "params": { "textDocument": { "uri": uri } }
        }),
    )?
    .ok_or("documentSymbol returned no response")?;
    let symbols = symbols_resp["result"]
        .as_array()
        .ok_or("documentSymbol missing array")?;
    assert_eq!(symbols.len(), 5);

    let all_items = complete_at(src, 8, 12);
    let all_labels: Vec<&str> = all_items.iter().map(|c| c.label.as_str()).collect();
    for expected in [
        "param",
        "body",
        "feature",
        "config",
        "units",
        "lifecycle",
        "box",
        "cylinder",
        "extrude",
        "cut",
        "revolve",
        "hole",
        "fillet",
        "chamfer",
        "linear_pattern",
        "circular_pattern",
        "mirror",
        "offset_face",
        "move_face",
        "delete_face",
        "base_w",
        "flange_w",
        "bend_angle",
    ] {
        assert!(
            all_labels.contains(&expected),
            "completion missing `{expected}`"
        );
    }

    let comp_resp = call_lsp(
        &mut lsp,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "textDocument/completion",
            "params": {
                "textDocument": { "uri": uri },
                "position": { "line": 8, "character": 15 }
            }
        }),
    )?
    .ok_or("completion returned no response")?;
    let comp_items = comp_resp["result"]["items"]
        .as_array()
        .ok_or("completion missing items")?;
    assert!(comp_items.iter().any(|item| item["label"] == "base_w"));

    let bad_src = src.replace(
        "param flange_w = base_w / 2",
        "param flange_w = 10 mm + 5 deg",
    );
    let change_notif = call_lsp(
        &mut lsp,
        json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didChange",
            "params": {
                "textDocument": { "uri": uri },
                "contentChanges": [{ "text": bad_src }]
            }
        }),
    )?
    .ok_or("didChange returned no diagnostics")?;
    let change_diags = change_notif["params"]["diagnostics"]
        .as_array()
        .ok_or("missing change diagnostics array")?;
    assert!(change_diags.iter().any(|d| {
        d["code"] == "DimensionMismatch"
            && d["line_1based"] == 5
            && d["range"]["start"]["line"] == 4
    }));

    let cst_err = diagnose_document("calibr 1\nunits mm\nlifecycle in_work\nbad_directive foo\n");
    assert_eq!(cst_err.len(), 1);
    assert_eq!(cst_err[0].code, "CstParse");
    assert_eq!(cst_err[0].line_1based, 4);

    let unknown_param = diagnose_document(
        "calibr 1\nunits mm\nlifecycle in_work\nbody 1 \"B\"\nfeature 1 box \"X\" body=1 {\n    width = missing_w\n    depth = 10 mm\n    height = 5 mm\n}\n",
    );
    assert!(unknown_param.iter().any(|d| d.code == "UnknownParameter"));

    let feat_err = diagnose_document(
        "calibr 1\nunits mm\nlifecycle in_work\nbody 1 \"B\"\nfeature 1 unknown_op \"Bad\" body=1\n",
    );
    assert!(feat_err.iter().any(|d| d.code == "UnsupportedFeature"));

    let shutdown = call_lsp(
        &mut lsp,
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "shutdown",
            "params": null
        }),
    )?;
    assert!(shutdown.is_some());
    let close = call_lsp(
        &mut lsp,
        json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didClose",
            "params": { "textDocument": { "uri": uri } }
        }),
    )?;
    assert!(close.is_none());
    assert!(lsp.documents().is_empty());

    Ok(())
}

#[test]
fn visual_git_diff_bracket_revisions() -> Result<(), Box<dyn std::error::Error>> {
    let v1_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Bracket\"\n",
        "feature 1 box \"Base\" body=1 {\n",
        "    origin = [0 mm, 0 mm, 0 mm]\n",
        "    width = 60 mm\n",
        "    depth = 30 mm\n",
        "    height = 8 mm\n",
        "}\n",
        "feature 2 box \"Lug\" body=1 deps=1 {\n",
        "    origin = [10 mm, 5 mm, 8 mm]\n",
        "    width = 20 mm\n",
        "    depth = 20 mm\n",
        "    height = 10 mm\n",
        "    merge = true\n",
        "}\n",
    );
    let v2_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Bracket\"\n",
        "feature 1 box \"Base\" body=1 {\n",
        "    origin = [0 mm, 0 mm, 0 mm]\n",
        "    width = 60 mm\n",
        "    depth = 30 mm\n",
        "    height = 12 mm\n",
        "}\n",
        "feature 3 box \"Rib\" body=1 deps=1 {\n",
        "    origin = [25 mm, 5 mm, 12 mm]\n",
        "    width = 10 mm\n",
        "    depth = 20 mm\n",
        "    height = 15 mm\n",
        "    merge = true\n",
        "}\n",
    );

    let v1 = CstDocument::parse(v1_src)?;
    let v2 = CstDocument::parse(v2_src)?;
    let cfg = EvaluatorConfig::default();

    let diff = diff_documents(&v1, &v2, None, &cfg)?;
    assert_ne!(diff.old_hash, diff.new_hash);
    assert_eq!(diff.summary.added_features, 1);
    assert_eq!(diff.summary.removed_features, 1);
    assert_eq!(diff.summary.modified_features, 1);

    let status_of = |fid: FeatureId| -> Option<DiffStatus> {
        diff.features.iter().find(|f| f.id == fid).map(|f| f.status)
    };
    assert_eq!(status_of(FeatureId(1)), Some(DiffStatus::Modified));
    assert_eq!(status_of(FeatureId(2)), Some(DiffStatus::Removed));
    assert_eq!(status_of(FeatureId(3)), Some(DiffStatus::Added));

    // v1 = 60*30*8 + 20*20*10 = 14400 + 4000 = 18400 mm^3
    // v2 = 60*30*12 + 10*20*15 = 21600 + 3000 = 24600 mm^3
    // delta = +6200 mm^3
    let expected_delta_vol = 6200.0;
    let expected_delta_mass = expected_delta_vol * 7850.0 * 1e-9;
    assert!((diff.summary.volume_delta_mm3 - expected_delta_vol).abs() < 1e-4);
    assert!((diff.summary.mass_delta_kg - expected_delta_mass).abs() < 1e-9);
    assert_eq!(diff.bodies.len(), 1);
    assert_eq!(diff.bodies[0].status, DiffStatus::Modified);
    assert!((diff.bodies[0].volume_delta_mm3 - expected_delta_vol).abs() < 1e-4);

    Ok(())
}

#[test]
fn idf_round_trip_and_3d_brep_evaluation() -> Result<(), Box<dyn std::error::Error>> {
    let emn_src = concat!(
        ".HEADER\n",
        "BOARD_FILE 3.0 \"ECAD\" 2026/01/01.00:00:00 1\n",
        "\"CTRL_PCB\" MM\n",
        ".END_HEADER\n",
        ".BOARD_OUTLINE ECAD\n",
        "1.6\n",
        "0 0 0 0\n",
        "0 80 0 0\n",
        "0 80 60 0\n",
        "0 0 60 0\n",
        "0 0 0 0\n",
        ".END_BOARD_OUTLINE\n",
        ".PLACE_KEEPOUT ECAD\n",
        "TOP 2.5\n",
        "0 2 2 0\n",
        "0 10 2 0\n",
        "0 10 10 0\n",
        "0 2 10 0\n",
        "0 2 2 0\n",
        ".END_PLACE_KEEPOUT\n",
        ".DRILLED_HOLES\n",
        "3.2 6 6 NPTH BOARD MTG ECAD\n",
        "3.2 74 6 NPTH BOARD MTG ECAD\n",
        "3.2 74 54 NPTH BOARD MTG ECAD\n",
        "3.2 6 54 NPTH BOARD MTG ECAD\n",
        ".END_DRILLED_HOLES\n",
        ".PLACEMENT\n",
        "QFP_14x14 MCU_MAIN U1\n",
        "30 30 0 0 TOP PLACED\n",
        "SOIC_10x8 PWR_REG U2\n",
        "55 25 0 90 TOP PLACED\n",
        ".END_PLACEMENT\n",
    );

    let emp_src = concat!(
        ".HEADER\n",
        "LIBRARY_FILE 3.0 \"ECAD\" 2026/01/01.00:00:00 1\n",
        ".END_HEADER\n",
        ".ELECTRICAL\n",
        "QFP_14x14 MCU_MAIN MM 2.0\n",
        "0 -7 -7 0\n",
        "0 7 -7 0\n",
        "0 7 7 0\n",
        "0 -7 7 0\n",
        "0 -7 -7 0\n",
        ".END_ELECTRICAL\n",
        ".ELECTRICAL\n",
        "SOIC_10x8 PWR_REG MM 1.5\n",
        "0 -5 -4 0\n",
        "0 5 -4 0\n",
        "0 5 4 0\n",
        "0 -5 4 0\n",
        "0 -5 -4 0\n",
        ".END_ELECTRICAL\n",
    );

    let board = parse_idf_emn(emn_src)?;
    let lib = parse_idf_emp(emp_src)?;
    assert_eq!(board.unit, IdfUnit::Millimetre);
    assert_eq!(board.holes.len(), 4);
    assert_eq!(board.keepouts.len(), 1);
    assert_eq!(board.placements.len(), 2);
    assert_eq!(lib.len(), 2);

    let round_emn = write_idf_emn(&board);
    let round_emp = write_idf_emp(&lib);
    let reparsed_board = parse_idf_emn(&round_emn)?;
    let reparsed_lib = parse_idf_emp(&round_emp)?;
    assert_eq!(board, reparsed_board);
    assert_eq!(lib, reparsed_lib);

    let doc = idf_to_cst_document(&reparsed_board, &reparsed_lib)?;
    let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())?;
    assert_eq!(eval.bodies.len(), 3);

    for body in eval.bodies.values() {
        body.solid.validate()?;
    }

    let pcb = eval.bodies.get(&BodyId(1)).ok_or("missing PCB body")?;
    let u1 = eval.bodies.get(&BodyId(2)).ok_or("missing U1 body")?;
    let u2 = eval.bodies.get(&BodyId(3)).ok_or("missing U2 body")?;

    let expected_pcb_vol = 80.0 * 60.0 * 1.6 - 4.0 * PI * 1.6_f64.powi(2) * 1.6;
    let expected_u1_vol = 14.0 * 14.0 * 2.0;
    let expected_u2_vol = 10.0 * 8.0 * 1.5;

    assert!((pcb.mass.volume - expected_pcb_vol).abs() < 1e-4);
    assert!((u1.mass.volume - expected_u1_vol).abs() < 1e-6);
    assert!((u2.mass.volume - expected_u2_vol).abs() < 1e-6);

    // U2 is rotated 90 deg at (55, 25), mapping 10x8 to X:[51..59], Y:[20..30], Z:[1.6..3.1].
    let (u2_min, u2_max) = u2.mass.bounding_box;
    assert!((u2_min[0] - 51.0).abs() < 1e-6);
    assert!((u2_max[0] - 59.0).abs() < 1e-6);
    assert!((u2_min[1] - 20.0).abs() < 1e-6);
    assert!((u2_max[1] - 30.0).abs() < 1e-6);
    assert!((u2_min[2] - 1.6).abs() < 1e-6);
    assert!((u2_max[2] - 3.1).abs() < 1e-6);

    let combined = eval
        .combined_mass
        .as_ref()
        .ok_or("missing combined PCB mass")?;
    let expected_total_vol = expected_pcb_vol + expected_u1_vol + expected_u2_vol;
    assert!((combined.volume - expected_total_vol).abs() < 1e-4);

    // Also exercise MCP `import_idf_board` + `compute_mass`.
    let mut server = McpServer::with_default_config(CstDocument::new(calibr_model::Unit::Mm));
    let import_resp = call_mcp(
        &mut server,
        1,
        "tools/call",
        json!({
            "name": "import_idf_board",
            "arguments": { "emn": emn_src, "emp": emp_src }
        }),
    )?;
    assert_eq!(import_resp["result"]["structuredContent"]["body_count"], 3);

    let mass_resp = call_mcp(
        &mut server,
        2,
        "tools/call",
        json!({ "name": "compute_mass", "arguments": {} }),
    )?;
    let report: ComputeMassReport =
        serde_json::from_value(mass_resp["result"]["structuredContent"].clone())?;
    let mcp_total = report
        .combined_mass
        .as_ref()
        .ok_or("missing MCP combined mass")?
        .volume_mm3;
    assert!((mcp_total - expected_total_vol).abs() < 1e-4);

    Ok(())
}
