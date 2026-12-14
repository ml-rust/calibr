use super::*;

#[test]
fn cst_lossless_round_trip_preserves_comments_blank_lines_and_indent()
-> Result<(), Box<dyn std::error::Error>> {
    let src = concat!(
        "# Top-level header comment\n",
        "calibr 1\n",
        "units mm   # default UI unit\n",
        "\n",
        "  # Indented comment between header lines\n",
        "lifecycle in_work\n",
        "active_config 2\n",
        "rollback 3\n",
        "\n",
        "param width = 50 mm # plate width\n",
        "  param thickness = 0.25 in\n",
        "\n",
        "body 1 \"Base Plate\"\n",
        "body 2 \"Boss \\\"Top\\\"\"\n",
        "\n",
        "feature 1 sketch \"Base Sketch\" body=1 {\n",
        "    # inner sketch comment\n",
        "    plane = xy\n",
        "}\n",
        "\n",
        "feature 2 extrude \"Pad\" body=1 deps=1 { depth = thickness }\n",
        "feature 3 fillet \"Edge Blend\" suppressed body=1 deps=2\n",
        "\n",
        "config 2 \"Heavy\" {\n",
        "    # override width\n",
        "    param width = 80 mm\n",
        "    suppress 3 = false\n",
        "    material = \"AISI 4140\"\n",
        "    part_number = \"PLT-002\"\n",
        "    bom_excluded = true\n",
        "    fea_defeature_min_radius_mm = 1.5\n",
        "}\n",
    );

    let doc = CstDocument::parse(src)?;
    assert_eq!(doc.to_text(), src);
    assert_eq!(doc.header().version, 1);
    assert_eq!(doc.header().units, Unit::Mm);
    assert_eq!(doc.header().lifecycle, LifecycleState::InWork);
    assert_eq!(doc.header().active_config, Some(ConfigId(2)));
    assert_eq!(doc.header().rollback, Some(FeatureId(3)));
    assert_eq!(doc.params().len(), 2);
    assert_eq!(doc.bodies().len(), 2);
    assert_eq!(doc.bodies()[1].name, "Boss \"Top\"");
    assert_eq!(doc.features().len(), 3);
    assert_eq!(doc.configs().len(), 1);
    assert_eq!(doc.configs()[0].material.as_deref(), Some("AISI 4140"));
    assert!(doc.configs()[0].bom_excluded);
    assert_eq!(doc.configs()[0].fea_defeature_min_radius_mm, Some(1.5));

    let crlf = "calibr 1\r\nunits in\r\nlifecycle in_work\r\nparam x = 1 in";
    let crlf_doc = CstDocument::parse(crlf)?;
    assert_eq!(crlf_doc.to_text(), crlf);
    Ok(())
}

#[test]
fn canonical_hash_ignores_trivia_and_tracks_semantics() -> Result<(), Box<dyn std::error::Error>> {
    let a = CstDocument::parse(
        "# comment A\ncalibr 1\nunits mm\nlifecycle in_work\nparam w = 10 mm\n",
    )?;
    let b = CstDocument::parse(
        "calibr 1\n\nunits mm\nlifecycle in_work\n  param w = 10 mm # trailing\n",
    )?;
    let c = CstDocument::parse("calibr 1\nunits mm\nlifecycle in_work\nparam w = 12 mm\n")?;
    assert_eq!(a.content_hash(), b.content_hash());
    assert_ne!(a.content_hash(), c.content_hash());
    Ok(())
}

#[test]
fn cst_assembly_directives_round_trip_and_canonical_format()
-> Result<(), Box<dyn std::error::Error>> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "\n",
        "component 1 \"BaseFrame\" grounded {\n",
        "    # main structural frame\n",
        "    part_number = \"FRM-100\"\n",
        "    source = \"parts/frame.calibr\"\n",
        "}\n",
        "component 2 \"ArmSub\" parent=1 { source = \"parts/arm.calibr\"; translation = [10, 0, 0] }\n",
        "component 3 \"Fastener\" parent=2\n",
        "\n",
        "mate 1 concentric \"PivotPin\" {\n",
        "    a = 1:face:1:0:side:0\n",
        "    b = 2:face:1:0:side:0\n",
        "}\n",
        "mate 2 distance \"ClearanceStop\" suppressed { offset = 5 mm }\n",
        "\n",
        "model_state 1 \"ServiceOpen\" {\n",
        "    suppress_mate = 2\n",
        "    exploded = true\n",
        "}\n",
    );

    let doc = CstDocument::parse(src)?;
    assert_eq!(doc.to_text(), src);
    assert_eq!(doc.components().len(), 3);
    assert!(doc.components()[0].grounded);
    assert_eq!(doc.components()[0].parent, None);
    assert_eq!(
        doc.components()[0]
            .properties
            .get("part_number")
            .map(String::as_str),
        Some("\"FRM-100\"")
    );
    assert_eq!(doc.components()[1].parent, Some(1));
    assert_eq!(doc.components()[2].parent, Some(2));
    assert!(doc.components()[2].properties.is_empty());

    assert_eq!(doc.mates().len(), 2);
    assert_eq!(doc.mates()[0].kind, "concentric");
    assert!(!doc.mates()[0].suppressed);
    assert_eq!(doc.mates()[1].kind, "distance");
    assert!(doc.mates()[1].suppressed);

    assert_eq!(doc.model_states().len(), 1);
    assert_eq!(doc.model_states()[0].name, "ServiceOpen");
    assert_eq!(
        doc.model_states()[0]
            .overrides
            .get("exploded")
            .map(String::as_str),
        Some("true")
    );

    let canonical = doc.to_canonical_text();
    let reparsed = CstDocument::parse(&canonical)?;
    assert_eq!(reparsed.content_hash(), doc.content_hash());
    assert_eq!(reparsed.components().len(), 3);
    assert_eq!(reparsed.mates().len(), 2);
    assert_eq!(reparsed.model_states().len(), 1);

    // Programmatic builders also serialize losslessly.
    let built_comp = ComponentDecl::new(10, "Gear")
        .with_grounded(false)
        .with_parent(Some(1))
        .with_property("teeth", "24");
    let built_mate = MateDecl::new(10, "gear", "DriveRatio")
        .with_suppressed(false)
        .with_param("ratio", "2.0");
    let built_ms = ModelStateDecl::new(10, "Compact").with_override("exploded", "false");
    let rebuilt_src = format!(
        "calibr 1\nunits mm\nlifecycle in_work\n{}{}{}",
        built_comp.raw, built_mate.raw, built_ms.raw
    );
    let rebuilt_doc = CstDocument::parse(&rebuilt_src)?;
    assert_eq!(rebuilt_doc.to_text(), rebuilt_src);
    Ok(())
}

#[test]
fn cst_external_link_round_trip_and_canonical_format() -> Result<(), Box<dyn std::error::Error>> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "\n",
        "external_link 1 step \"VendorHousing\" \"vendor/housing_rev_a.step\" blake3=deadbeef01234567 {\n",
        "    # preserve associative link options\n",
        "    heal_tol = 0.02 mm\n",
        "    unit_override = mm\n",
        "}\n",
        "external_link 2 ap242 \"ActuatorBody\" \"vendor/actuator.stp\" { rebind_mode = signature }\n",
        "external_link 3 iges \"LegacyBracket\" \"vendor/bracket.igs\"\n",
    );

    let doc = CstDocument::parse(src)?;
    assert_eq!(doc.to_text(), src);
    let links = doc.external_links();
    assert_eq!(links.len(), 3);
    assert_eq!(links[0].id, 1);
    assert_eq!(links[0].format, "step");
    assert_eq!(links[0].name, "VendorHousing");
    assert_eq!(links[0].path, "vendor/housing_rev_a.step");
    assert_eq!(links[0].content_blake3.as_deref(), Some("deadbeef01234567"));
    assert_eq!(
        links[0].params.get("heal_tol").map(String::as_str),
        Some("0.02 mm")
    );
    assert_eq!(links[1].id, 2);
    assert_eq!(links[1].format, "ap242");
    assert_eq!(links[1].content_blake3, None);
    assert_eq!(
        links[1].params.get("rebind_mode").map(String::as_str),
        Some("signature")
    );
    assert_eq!(links[2].id, 3);
    assert!(links[2].params.is_empty());

    let canonical = doc.to_canonical_text();
    let reparsed = CstDocument::parse(&canonical)?;
    assert_eq!(reparsed.content_hash(), doc.content_hash());
    assert_eq!(reparsed.external_links().len(), 3);
    assert_eq!(
        reparsed.external_links()[0].content_blake3.as_deref(),
        Some("deadbeef01234567")
    );

    let built = ExternalLinkDecl::new(10, "step", "Gearbox", "external/gearbox.step")
        .with_content_blake3(Some("0123456789abcdef".to_string()))
        .with_param("heal_tol", "0.01 mm");
    let built_src = format!("calibr 1\nunits mm\nlifecycle in_work\n{}", built.raw);
    let built_doc = CstDocument::parse(&built_src)?;
    assert_eq!(built_doc.to_text(), built_src);
    assert_eq!(built_doc.external_links().len(), 1);
    assert_eq!(built_doc.external_links()[0].id, 10);

    let dup_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "external_link 1 step \"A\" \"a.step\"\n",
        "external_link 1 step \"B\" \"b.step\"\n",
    );
    assert!(CstDocument::parse(dup_src).is_err());
    Ok(())
}

#[test]
fn parses_comma_and_semicolon_kv_blocks_preserving_vectors_and_quotes()
-> Result<(), Box<dyn std::error::Error>> {
    let src = concat!(
        "calibr 1\n",
        "units in\n",
        "lifecycle in_work\n",
        "param w = 4\n",
        "body 1 \"Bracket\"\n",
        "feature 1 box \"Base\" body=1 { width = 80, height = 20, origin = (0, 0, 0), depth = w }\n",
        "feature 2 extrude \"Profile\" body=1 deps=1 {\n",
        "    plane = \"xz\"; points = \"[(0,0),(10,0),(10,5)]\", distance = 12;\n",
        "    symmetric = false\n",
        "}\n",
    );
    let doc = CstDocument::parse(src)?;
    let table = doc.parameter_table()?;
    assert_eq!(table.default_unit(), Unit::In);
    assert_eq!(doc.features().len(), 2);

    let f1 = &doc.features()[0].params;
    assert_eq!(f1.get("width").map(String::as_str), Some("80"));
    assert_eq!(f1.get("height").map(String::as_str), Some("20"));
    assert_eq!(f1.get("origin").map(String::as_str), Some("(0, 0, 0)"));
    assert_eq!(f1.get("depth").map(String::as_str), Some("w"));

    let f2 = &doc.features()[1].params;
    assert_eq!(f2.get("plane").map(String::as_str), Some("\"xz\""));
    assert_eq!(
        f2.get("points").map(String::as_str),
        Some("\"[(0,0),(10,0),(10,5)]\"")
    );
    assert_eq!(f2.get("distance").map(String::as_str), Some("12"));
    assert_eq!(f2.get("symmetric").map(String::as_str), Some("false"));

    let list_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Part\"\n",
        "feature 1 fillet \"Blend\" body=1 { edges = edge:1:0:cap_start:0, edge:1:0:cap_start:3, radius = 2 }\n",
    );
    let list_doc = CstDocument::parse(list_src)?;
    let f_blend = &list_doc.features()[0].params;
    assert_eq!(
        f_blend.get("edges").map(String::as_str),
        Some("edge:1:0:cap_start:0, edge:1:0:cap_start:3")
    );
    assert_eq!(f_blend.get("radius").map(String::as_str), Some("2"));

    let bad_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Part\"\n",
        "feature 1 box \"Bad\" body=1 { width = 80; stray_token }\n",
    );
    let err = CstDocument::parse(bad_src)
        .err()
        .ok_or("expected parse error for missing `=`")?;
    let msg = err.to_string();
    assert!(msg.contains("5") && msg.contains("stray_token") && msg.contains("key = value"));
    Ok(())
}
