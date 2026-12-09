//! Integration tests for `EdgeSelection::ByFeatureOrigin` and `EdgeSelector::ByFeatureOrigin`.

use std::collections::BTreeMap;

use calibr_features::{EvaluatorConfig, FeatureError, evaluate_document};
use calibr_model::{BodyId, CstDocument};

fn impeller_cst(count: usize, with_fillet: bool) -> String {
    let mut src = format!(
        "calibr 1\n\
         units mm\n\
         lifecycle in_work\n\
         body 1 \"Hub\"\n\
         body 2 \"Blade\"\n\
         feature 1 extrude \"HubDisc\" body=1 {{\n\
             plane = xy\n\
             radius = 20 mm\n\
             distance = 6 mm\n\
         }}\n\
         feature 2 extrude \"BladeSeed\" body=2 {{\n\
             plane = xy@4 mm\n\
             center = [12 mm, 0 mm]\n\
             radius = 2 mm\n\
             distance = 10 mm\n\
         }}\n\
         feature 3 circular_pattern \"BladeRing\" body=1 deps=1,2 {{\n\
             source = 2\n\
             target = 1\n\
             mode = merge\n\
             consume_source = true\n\
             axis_origin = [0 mm, 0 mm, 0 mm]\n\
             axis = z\n\
             count = {count}\n\
         }}\n"
    );
    if with_fillet {
        src.push_str(
            "feature 4 fillet \"BladeRootFillet\" body=1 deps=3 {\n\
                 edges = \"origin:3:concave\"\n\
                 radius = 0.5 mm\n\
             }\n",
        );
    }
    src
}

fn boss_cst(suffix: &str) -> String {
    format!(
        "calibr 1\n\
         units mm\n\
         lifecycle in_work\n\
         body 1 \"Part\"\n\
         feature 1 box \"BasePlate\" body=1 {{\n\
             width = 40 mm\n\
             depth = 40 mm\n\
             height = 8 mm\n\
         }}\n\
         feature 2 extrude \"Boss\" body=1 deps=1 {{\n\
             plane = xy@6 mm\n\
             center = [20 mm, 20 mm]\n\
             radius = 6 mm\n\
             distance = 10 mm\n\
             mode = merge\n\
         }}\n\
         {suffix}"
    )
}

fn slot_cst(suffix: &str) -> String {
    format!(
        "calibr 1\n\
         units mm\n\
         lifecycle in_work\n\
         body 1 \"Part\"\n\
         feature 1 box \"BasePlate\" body=1 {{\n\
             width = 40 mm\n\
             depth = 40 mm\n\
             height = 8 mm\n\
         }}\n\
         feature 2 extrude \"SlotCut\" body=1 deps=1 {{\n\
             plane = xy@4 mm\n\
             origin_uv = [16 mm, -2 mm]\n\
             width = 8 mm\n\
             height = 44 mm\n\
             distance = 6 mm\n\
             cut = true\n\
         }}\n\
         {suffix}"
    )
}

#[test]
fn circular_pattern_blade_root_fillet_survives_count_change_from_6_to_7()
-> Result<(), Box<dyn std::error::Error>> {
    let sketches = BTreeMap::new();
    let cfg = EvaluatorConfig::default();

    for count in [6_usize, 7_usize] {
        let base_doc = CstDocument::parse(&impeller_cst(count, false))?;
        let base_eval = evaluate_document(&base_doc, None, &sketches, &cfg)?;
        let base_body = base_eval.bodies.get(&BodyId(1)).ok_or("missing base hub")?;
        let base_topo = base_body
            .solid
            .model
            .check_manifold_and_euler(base_body.solid.solid)?;
        assert_eq!(base_topo.euler_characteristic, 2);
        assert_eq!(base_topo.genus, 0);

        let fil_doc = CstDocument::parse(&impeller_cst(count, true))?;
        let fil_eval = evaluate_document(&fil_doc, None, &sketches, &cfg)?;
        let fil_body = fil_eval
            .bodies
            .get(&BodyId(1))
            .ok_or("missing filleted hub")?;
        fil_body.solid.validate()?;
        let fil_topo = fil_body
            .solid
            .model
            .check_manifold_and_euler(fil_body.solid.solid)?;
        assert_eq!(fil_topo.euler_characteristic, 2);
        assert_eq!(fil_topo.genus, 0);
        assert!(
            fil_body.mass.volume > base_body.mass.volume,
            "count={count}: expected filleted volume ({}) > unfilleted volume ({})",
            fil_body.mass.volume,
            base_body.mass.volume
        );
    }
    Ok(())
}

#[test]
fn single_boss_extrude_merge_into_chamfer_and_variable_fillet_by_feature_origin()
-> Result<(), Box<dyn std::error::Error>> {
    let sketches = BTreeMap::new();
    let cfg = EvaluatorConfig::default();

    // 1. Cylindrical boss Extrude(MergeInto) + VariableFilletSpec (`origin:2:concave` & `origin:2:all`).
    let boss_base_doc = CstDocument::parse(&boss_cst(""))?;
    let boss_base_eval = evaluate_document(&boss_base_doc, None, &sketches, &cfg)?;
    let boss_base_body = boss_base_eval
        .bodies
        .get(&BodyId(1))
        .ok_or("missing boss base body")?;

    let var_boss_doc = CstDocument::parse(&boss_cst(
        "feature 3 variable_fillet \"BossRootVarFillet\" body=1 deps=2 {\n\
             edges = \"origin:2:concave\"\n\
             law = \"constant\"\n\
             radius = 0.8 mm\n\
         }\n",
    ))?;
    let var_boss_eval = evaluate_document(&var_boss_doc, None, &sketches, &cfg)?;
    let var_boss_body = var_boss_eval
        .bodies
        .get(&BodyId(1))
        .ok_or("missing variable-filleted boss body")?;
    var_boss_body.solid.validate()?;
    let var_boss_topo = var_boss_body
        .solid
        .model
        .check_manifold_and_euler(var_boss_body.solid.solid)?;
    assert_eq!(var_boss_topo.euler_characteristic, 2);
    assert_eq!(var_boss_topo.genus, 0);
    assert!(
        var_boss_body.mass.volume > boss_base_body.mass.volume,
        "expected variable-filleted concave boss volume ({}) > unblended volume ({})",
        var_boss_body.mass.volume,
        boss_base_body.mass.volume
    );

    let var_all_doc = CstDocument::parse(&boss_cst(
        "feature 3 variable_fillet \"BossAllVarFillet\" body=1 deps=2 {\n\
             edges = \"origin:2:all\"\n\
             law = \"constant\"\n\
             radius = 0.8 mm\n\
         }\n",
    ))?;
    let var_all_eval = evaluate_document(&var_all_doc, None, &sketches, &cfg)?;
    let var_all_body = var_all_eval
        .bodies
        .get(&BodyId(1))
        .ok_or("missing variable-fillet-all boss body")?;
    var_all_body.solid.validate()?;
    assert!(
        var_all_body.mass.volume < var_boss_body.mass.volume,
        "expected `origin:2:all` fillet ({}) to round convex top edge too (< {})",
        var_all_body.mass.volume,
        var_boss_body.mass.volume
    );

    // 2. Planar Extrude(MergeInto, cut=true) + ChamferOp + linear VariableFilletSpec (`origin:2:concave`).
    let slot_base_doc = CstDocument::parse(&slot_cst(""))?;
    let slot_base_eval = evaluate_document(&slot_base_doc, None, &sketches, &cfg)?;
    let slot_base_body = slot_base_eval
        .bodies
        .get(&BodyId(1))
        .ok_or("missing slot base body")?;

    let chamfer_doc = CstDocument::parse(&slot_cst(
        "feature 3 chamfer \"SlotRootChamfer\" body=1 deps=2 {\n\
             edges = \"origin:2:concave\"\n\
             d1 = 0.8 mm\n\
             d2 = 0.8 mm\n\
         }\n",
    ))?;
    let chamfer_eval = evaluate_document(&chamfer_doc, None, &sketches, &cfg)?;
    let chamfer_body = chamfer_eval
        .bodies
        .get(&BodyId(1))
        .ok_or("missing chamfered slot body")?;
    chamfer_body.solid.validate()?;
    let chamfer_topo = chamfer_body
        .solid
        .model
        .check_manifold_and_euler(chamfer_body.solid.solid)?;
    assert_eq!(chamfer_topo.euler_characteristic, 2);
    assert_eq!(chamfer_topo.genus, 0);
    assert!(
        chamfer_body.mass.volume > slot_base_body.mass.volume,
        "expected concave slot chamfer volume ({}) > unblended volume ({})",
        chamfer_body.mass.volume,
        slot_base_body.mass.volume
    );

    let var_slot_doc = CstDocument::parse(&slot_cst(
        "feature 3 variable_fillet \"SlotRootVarFillet\" body=1 deps=2 {\n\
             edges = \"origin:2:concave\"\n\
             law = \"linear\"\n\
             start_radius = 0.4 mm\n\
             end_radius = 1.0 mm\n\
         }\n",
    ))?;
    let var_slot_eval = evaluate_document(&var_slot_doc, None, &sketches, &cfg)?;
    let var_slot_body = var_slot_eval
        .bodies
        .get(&BodyId(1))
        .ok_or("missing linear variable-filleted slot body")?;
    var_slot_body.solid.validate()?;
    let var_slot_topo = var_slot_body
        .solid
        .model
        .check_manifold_and_euler(var_slot_body.solid.solid)?;
    assert_eq!(var_slot_topo.euler_characteristic, 2);
    assert_eq!(var_slot_topo.genus, 0);
    assert!(
        var_slot_body.mass.volume > slot_base_body.mass.volume,
        "expected linear variable-filleted slot volume ({}) > unblended volume ({})",
        var_slot_body.mass.volume,
        slot_base_body.mass.volume
    );

    Ok(())
}

#[test]
fn by_feature_origin_empty_match_returns_invalid_parameter()
-> Result<(), Box<dyn std::error::Error>> {
    let sketches = BTreeMap::new();
    let cfg = EvaluatorConfig::default();

    let missing_origin_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Block\"\n",
        "feature 1 box \"Base\" body=1 {\n",
        "    width = 20 mm\n",
        "    depth = 20 mm\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 2 fillet \"MissingOrigin\" body=1 deps=1 {\n",
        "    edges = \"origin:999:concave\"\n",
        "    radius = 1 mm\n",
        "}\n",
    );
    let missing_doc = CstDocument::parse(missing_origin_src)?;
    let err = evaluate_document(&missing_doc, None, &sketches, &cfg)
        .err()
        .ok_or("expected missing origin feature error")?;
    assert!(
        matches!(err, FeatureError::InvalidParameter(_)),
        "expected InvalidParameter, got {err:?}"
    );

    let no_concave_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Block\"\n",
        "feature 1 box \"Base\" body=1 {\n",
        "    width = 20 mm\n",
        "    depth = 20 mm\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 2 fillet \"NoConcaveOnBox\" body=1 deps=1 {\n",
        "    edges = \"origin:1:concave\"\n",
        "    radius = 1 mm\n",
        "}\n",
    );
    let no_concave_doc = CstDocument::parse(no_concave_src)?;
    let err = evaluate_document(&no_concave_doc, None, &sketches, &cfg)
        .err()
        .ok_or("expected empty concave match error")?;
    assert!(
        matches!(err, FeatureError::InvalidParameter(_)),
        "expected InvalidParameter, got {err:?}"
    );

    let var_missing_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Block\"\n",
        "feature 1 box \"Base\" body=1 {\n",
        "    width = 20 mm\n",
        "    depth = 20 mm\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 2 variable_fillet \"VarMissingOrigin\" body=1 deps=1 {\n",
        "    edges = \"origin:999:all\"\n",
        "    law = \"constant\"\n",
        "    radius = 1 mm\n",
        "}\n",
    );
    let var_missing_doc = CstDocument::parse(var_missing_src)?;
    let err = evaluate_document(&var_missing_doc, None, &sketches, &cfg)
        .err()
        .ok_or("expected variable_fillet missing origin error")?;
    assert!(
        matches!(err, FeatureError::InvalidParameter(_)),
        "expected InvalidParameter, got {err:?}"
    );

    Ok(())
}
