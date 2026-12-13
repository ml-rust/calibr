use calibr_model::{CstDocument, FamilyTable};

use super::*;

#[test]
fn parse_feature_op_handles_cst_primitives_and_anchors() -> Result<(), Box<dyn std::error::Error>> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param w = 40 mm\n",
        "param h = w / 2\n",
        "param d = 10 mm\n",
        "body 1 \"Block\"\n",
        "feature 1 box \"Base\" body=1 {\n",
        "    width = w\n",
        "    depth = h\n",
        "    height = d\n",
        "}\n",
        "feature 2 hole \"Mount\" body=1 deps=1 {\n",
        "    on_face = face:1:0:cap_end:0\n",
        "    diameter = 6 mm\n",
        "}\n",
        "feature 3 fillet \"EdgeBlend\" body=1 deps=2 {\n",
        "    radius = 1.5 mm\n",
        "    edges = all\n",
        "}\n",
        "feature 4 offset_face \"GrowTop\" body=1 deps=3 {\n",
        "    target = face:1:0:cap_end:0\n",
        "    distance = 2 mm\n",
        "}\n",
    );
    let doc = CstDocument::parse(src)?;
    let state = FamilyTable::from_document(&doc)?.resolve(&doc, None)?;

    let feats = doc.features();
    assert_eq!(feats.len(), 4);

    let op1 = parse_feature_op(feats[0], &state.parameters)?;
    assert!(matches!(
        op1,
        FeatureOp::Extrude(ExtrudeOp {
            distance_mm,
            profile: ProfileSource::Rect {
                width_mm,
                height_mm,
                ..
            },
            ..
        }) if (distance_mm - 10.0).abs() < 1e-9
            && (width_mm - 40.0).abs() < 1e-9
            && (height_mm - 20.0).abs() < 1e-9
    ));

    let op2 = parse_feature_op(feats[1], &state.parameters)?;
    assert!(matches!(
        op2,
        FeatureOp::Hole(HoleOp {
            on_face: Some(_),
            kind: HoleKindSpec::Simple { diameter_mm, depth_mm: None, .. },
            ..
        }) if (diameter_mm - 6.0).abs() < 1e-9
    ));

    let op3 = parse_feature_op(feats[2], &state.parameters)?;
    assert!(matches!(
        op3,
        FeatureOp::Fillet(FilletOp {
            edges: EdgeSelection::AllEdges,
            radius_mm,
            ..
        }) if (radius_mm - 1.5).abs() < 1e-9
    ));

    let op4 = parse_feature_op(feats[3], &state.parameters)?;
    assert!(matches!(
        op4,
        FeatureOp::DirectEdit {
            op: DirectEditOp::OffsetFace { distance_mm, .. },
            ..
        } if (distance_mm - 2.0).abs() < 1e-9
    ));
    Ok(())
}

#[test]
fn parse_feature_op_handles_curved_brep_features() -> Result<(), Box<dyn std::error::Error>> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param wall = 1.5 mm\n",
        "param off = 0.5 mm\n",
        "body 1 \"Part\"\n",
        "body 2 \"Tube\"\n",
        "body 3 \"Frustum\"\n",
        "feature 1 box \"Base\" body=1 {\n",
        "    width = 20 mm\n",
        "    depth = 12 mm\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 2 shell \"ThinWall\" body=1 deps=1 {\n",
        "    thickness = wall\n",
        "    open_faces = [face:1:0:cap_end:0]\n",
        "}\n",
        "feature 3 offset_solid \"Grow\" body=1 deps=2 {\n",
        "    distance = off\n",
        "}\n",
        "feature 4 variable_fillet \"VarBlend\" body=1 deps=3 {\n",
        "    edges = \"near:[5 mm, 0 mm, 0 mm]\"\n",
        "    law = \"linear\"\n",
        "    start_radius = 0.5 mm\n",
        "    end_radius = 1.5 mm\n",
        "}\n",
        "feature 5 nurbs_sweep \"Tube\" body=2 {\n",
        "    profile_radius = 1.5 mm\n",
        "    spine_points = \"[[0 mm, 0 mm, 0 mm], [0 mm, 0 mm, 10 mm]]\"\n",
        "    closed_spine = false\n",
        "}\n",
        "feature 6 nurbs_loft \"Frustum\" body=3 {\n",
        "    sections = \"circle([0 mm, 0 mm, 0 mm], 4 mm) | circle([0 mm, 0 mm, 8 mm], 2 mm)\"\n",
        "    start_condition = \"free\"\n",
        "    end_condition = \"free\"\n",
        "}\n",
    );
    let doc = CstDocument::parse(src)?;
    let state = FamilyTable::from_document(&doc)?.resolve(&doc, None)?;
    let feats = doc.features();
    assert_eq!(feats.len(), 6);

    let op2 = parse_feature_op(feats[1], &state.parameters)?;
    assert!(matches!(
        op2,
        FeatureOp::Shell(ShellSpec {
            body: BodyId(1),
            thickness,
            ref open_faces,
        }) if (thickness - 1.5).abs() < 1e-9 && open_faces.len() == 1
    ));

    let op3 = parse_feature_op(feats[2], &state.parameters)?;
    assert!(matches!(
        op3,
        FeatureOp::OffsetSolid(OffsetSolidSpec {
            body: BodyId(1),
            distance,
        }) if (distance - 0.5).abs() < 1e-9
    ));

    let op4 = parse_feature_op(feats[3], &state.parameters)?;
    assert!(matches!(
        op4,
        FeatureOp::VariableFillet(VariableFilletSpec {
            body: BodyId(1),
            ref edge_laws,
            ..
        }) if matches!(
            edge_laws.as_slice(),
            [(
                EdgeSelector::NearPoint { .. },
                FilletRadiusLaw::Linear { start, end }
            )] if (*start - 0.5).abs() < 1e-9 && (*end - 1.5).abs() < 1e-9
        )
    ));

    let op5 = parse_feature_op(feats[4], &state.parameters)?;
    assert!(matches!(
        op5,
        FeatureOp::NurbsSweep(NurbsSweepFeatureSpec {
            profile: NurbsSectionSpec::Circle { radius_mm, .. },
            ref spine_points,
            closed_spine: false,
            ..
        }) if (radius_mm - 1.5).abs() < 1e-9 && spine_points.len() == 2
    ));

    let op6 = parse_feature_op(feats[5], &state.parameters)?;
    assert!(matches!(
        op6,
        FeatureOp::NurbsLoft(NurbsLoftFeatureSpec {
            ref sections,
            start_condition: NurbsLoftEndCondition::Free,
            end_condition: NurbsLoftEndCondition::Free,
            ..
        }) if sections.len() == 2
    ));
    Ok(())
}

#[test]
fn parse_thread_clearances_teardrop_far_side_and_path_sketches()
-> Result<(), Box<dyn std::error::Error>> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Plate\"\n",
        "body 2 \"Bolt\"\n",
        "body 3 \"Rail\"\n",
        "feature 1 box \"Base\" body=1 {\n",
        "    width = 30 mm\n",
        "    depth = 30 mm\n",
        "    height = 20 mm\n",
        "}\n",
        "feature 2 hole \"TeardropHorizontal\" body=1 deps=1 {\n",
        "    entry_point = \"[0 mm, 15 mm, 15 mm]\"\n",
        "    direction = \"[1, 0, 0]\"\n",
        "    kind = \"teardrop\"\n",
        "    diameter = 10 mm\n",
        "    overhang_angle = 45 deg\n",
        "    up_axis = \"[0, 0, 1]\"\n",
        "}\n",
        "feature 3 hole \"FarSeat\" body=1 deps=1 {\n",
        "    entry_point = \"[15 mm, 15 mm, 20 mm]\"\n",
        "    direction = \"[0, 0, -1]\"\n",
        "    diameter = 8 mm\n",
        "    far_side_counterbore = \"[14 mm, 4 mm]\"\n",
        "}\n",
        "feature 4 helix_thread \"FdmNutThread\" body=2 {\n",
        "    pitch = 1.25 mm\n",
        "    turns = 2\n",
        "    major_radius = 4 mm\n",
        "    minor_radius = 3.3234 mm\n",
        "    clearance = \"fdm_standard\"\n",
        "    cut = true\n",
        "    target = 1\n",
        "}\n",
        "feature 5 helix_thread \"CustomThread\" body=2 {\n",
        "    pitch = 1.25 mm\n",
        "    turns = 2\n",
        "    major_radius = 4 mm\n",
        "    minor_radius = 3.3234 mm\n",
        "    radial_clearance_mm = 0.25\n",
        "    axial_clearance_mm = 0.12 mm\n",
        "}\n",
        "feature 6 nurbs_sweep \"ChainPipe\" body=3 {\n",
        "    profile_sketch = \"SqProf\"\n",
        "    path_sketches = \"[LegA, ArcB]\"\n",
        "    spine_samples = 12\n",
        "}\n",
    );
    let doc = CstDocument::parse(src)?;
    let state = FamilyTable::from_document(&doc)?.resolve(&doc, None)?;
    let feats = doc.features();
    assert_eq!(feats.len(), 6);

    let op_tear = parse_feature_op(feats[1], &state.parameters)?;
    assert!(matches!(
        op_tear,
        FeatureOp::Hole(HoleOp {
            kind: HoleKindSpec::Teardrop {
                diameter_mm,
                depth_mm: None,
                overhang_angle_deg,
                up_axis,
            },
            far_side_seat: None,
            ..
        }) if (diameter_mm - 10.0).abs() < 1e-9
            && (overhang_angle_deg - 45.0).abs() < 1e-9
            && up_axis == [0.0, 0.0, 1.0]
    ));

    let op_seat = parse_feature_op(feats[2], &state.parameters)?;
    assert!(matches!(
        op_seat,
        FeatureOp::Hole(HoleOp {
            kind: HoleKindSpec::Simple { diameter_mm, depth_mm: None, .. },
            far_side_seat: Some(FarSideSeatSpec::Counterbore { diameter_mm: cb_d, depth_mm: cb_dep }),
            ..
        }) if (diameter_mm - 8.0).abs() < 1e-9
            && (cb_d - 14.0).abs() < 1e-9
            && (cb_dep - 4.0).abs() < 1e-9
    ));

    let op_fdm = parse_feature_op(feats[3], &state.parameters)?;
    assert!(matches!(
        op_fdm,
        FeatureOp::HelixThread(HelixThreadSpec {
            clearance: ThreadClearancePreset::FdmStandard,
            cut: true,
            ..
        })
    ));
    assert_eq!(ThreadClearancePreset::None.clearances_mm(), (0.0, 0.0));
    assert_eq!(
        ThreadClearancePreset::FdmStandard.clearances_mm(),
        (0.20, 0.15)
    );
    assert_eq!(
        ThreadClearancePreset::FdmTight.clearances_mm(),
        (0.12, 0.10)
    );
    assert_eq!(
        ThreadClearancePreset::SlaResin.clearances_mm(),
        (0.08, 0.06)
    );
    assert_eq!(
        ThreadClearancePreset::Custom {
            radial_mm: -0.5,
            axial_mm: 0.1
        }
        .clearances_mm(),
        (0.0, 0.1)
    );

    let op_custom = parse_feature_op(feats[4], &state.parameters)?;
    assert!(matches!(
        op_custom,
        FeatureOp::HelixThread(HelixThreadSpec {
            clearance: ThreadClearancePreset::Custom { radial_mm, axial_mm },
            ..
        }) if (radial_mm - 0.25).abs() < 1e-9 && (axial_mm - 0.12).abs() < 1e-9
    ));

    let op_sweep = parse_feature_op(feats[5], &state.parameters)?;
    assert!(matches!(
        op_sweep,
        FeatureOp::NurbsSweep(NurbsSweepFeatureSpec {
            profile_sketch: Some(ref prof_name),
            ref path_sketches,
            ref spine_points,
            ..
        }) if prof_name == "SqProf"
            && path_sketches == &vec!["LegA".to_string(), "ArcB".to_string()]
            && spine_points.is_empty()
    ));

    // Blind hole with far_side_seat must be rejected.
    let bad_blind = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Plate\"\n",
        "feature 1 hole \"BadSeat\" body=1 {\n",
        "    on_face = face:1:0:cap_end:0\n",
        "    diameter = 8 mm\n",
        "    depth = 10 mm\n",
        "    far_side_countersink = \"[14 mm, 90 deg]\"\n",
        "}\n",
    );
    let bad_doc = CstDocument::parse(bad_blind)?;
    let bad_state = FamilyTable::from_document(&bad_doc)?.resolve(&bad_doc, None)?;
    assert!(parse_feature_op(bad_doc.features()[0], &bad_state.parameters).is_err());
    Ok(())
}

#[test]
fn parse_by_feature_origin_edge_selectors_and_rejects_malformed()
-> Result<(), Box<dyn std::error::Error>> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Part\"\n",
        "feature 1 box \"Base\" body=1 {\n",
        "    width = 20 mm\n",
        "    depth = 20 mm\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 2 fillet \"FilletConcave\" body=1 deps=1 {\n",
        "    edges = \"origin:1:concave\"\n",
        "    radius = 1 mm\n",
        "}\n",
        "feature 3 fillet \"FilletParamTrue\" body=1 deps=1 {\n",
        "    edges = \"origin:1\"\n",
        "    concave_only = true\n",
        "    radius = 1 mm\n",
        "}\n",
        "feature 4 chamfer \"ChamferAll\" body=1 deps=1 {\n",
        "    edges = \"origin:1:all\"\n",
        "    distance = 0.5 mm\n",
        "}\n",
        "feature 5 chamfer \"ChamferDefault\" body=1 deps=1 {\n",
        "    edges = \"origin:1\"\n",
        "    distance = 0.5 mm\n",
        "}\n",
        "feature 6 variable_fillet \"VarFilletOrigin\" body=1 deps=1 {\n",
        "    edges = \"origin:1:concave\"\n",
        "    law = \"linear\"\n",
        "    start_radius = 0.5 mm\n",
        "    end_radius = 1.5 mm\n",
        "}\n",
        "feature 7 variable_fillet \"VarFilletLaws\" body=1 deps=1 {\n",
        "    edge_laws = \"[origin:1:concave = constant(1 mm); origin:2:all = linear(0.5 mm, 1.0 mm)]\"\n",
        "}\n",
    );
    let doc = CstDocument::parse(src)?;
    let state = FamilyTable::from_document(&doc)?.resolve(&doc, None)?;
    let feats = doc.features();
    assert_eq!(feats.len(), 7);

    assert!(matches!(
        parse_feature_op(feats[1], &state.parameters)?,
        FeatureOp::Fillet(FilletOp {
            edges: EdgeSelection::ByFeatureOrigin {
                feature_id: FeatureId(1),
                concave_only: true,
            },
            ..
        })
    ));
    assert!(matches!(
        parse_feature_op(feats[2], &state.parameters)?,
        FeatureOp::Fillet(FilletOp {
            edges: EdgeSelection::ByFeatureOrigin {
                feature_id: FeatureId(1),
                concave_only: true,
            },
            ..
        })
    ));
    assert!(matches!(
        parse_feature_op(feats[3], &state.parameters)?,
        FeatureOp::Chamfer(ChamferOp {
            edges: EdgeSelection::ByFeatureOrigin {
                feature_id: FeatureId(1),
                concave_only: false,
            },
            ..
        })
    ));
    assert!(matches!(
        parse_feature_op(feats[4], &state.parameters)?,
        FeatureOp::Chamfer(ChamferOp {
            edges: EdgeSelection::ByFeatureOrigin {
                feature_id: FeatureId(1),
                concave_only: false,
            },
            ..
        })
    ));
    assert!(matches!(
        parse_feature_op(feats[5], &state.parameters)?,
        FeatureOp::VariableFillet(VariableFilletSpec {
            ref edge_laws,
            ..
        }) if matches!(
            edge_laws.as_slice(),
            [(
                EdgeSelector::ByFeatureOrigin {
                    feature_id: FeatureId(1),
                    concave_only: true,
                },
                FilletRadiusLaw::Linear { .. }
            )]
        )
    ));
    assert!(matches!(
        parse_feature_op(feats[6], &state.parameters)?,
        FeatureOp::VariableFillet(VariableFilletSpec {
            ref edge_laws,
            ..
        }) if matches!(
            edge_laws.as_slice(),
            [
                (
                    EdgeSelector::ByFeatureOrigin {
                        feature_id: FeatureId(1),
                        concave_only: true,
                    },
                    FilletRadiusLaw::Constant(_)
                ),
                (
                    EdgeSelector::ByFeatureOrigin {
                        feature_id: FeatureId(2),
                        concave_only: false,
                    },
                    FilletRadiusLaw::Linear { .. }
                )
            ]
        )
    ));

    let bad_cases = [
        "feature 1 fillet \"BadId\" body=1 {\n    edges = \"origin:abc\"\n    radius = 1 mm\n}\n",
        "feature 1 fillet \"EmptyId\" body=1 {\n    edges = \"origin:\"\n    radius = 1 mm\n}\n",
        "feature 1 fillet \"BadMod\" body=1 {\n    edges = \"origin:1:convex\"\n    radius = 1 mm\n}\n",
        "feature 1 fillet \"ExtraColon\" body=1 {\n    edges = \"origin:1:concave:0\"\n    radius = 1 mm\n}\n",
        "feature 1 fillet \"ConflictFalse\" body=1 {\n    edges = \"origin:1:concave\"\n    concave_only = false\n    radius = 1 mm\n}\n",
        "feature 1 chamfer \"ConflictTrue\" body=1 {\n    edges = \"origin:1:all\"\n    concave_only = true\n    distance = 1 mm\n}\n",
        "feature 1 variable_fillet \"VarBadMod\" body=1 {\n    edges = \"origin:1:bogus\"\n    law = \"constant\"\n    radius = 1 mm\n}\n",
        "feature 1 variable_fillet \"VarLawBadId\" body=1 {\n    edge_laws = \"[origin:nope:concave = constant(1 mm)]\"\n}\n",
    ];
    for case in bad_cases {
        let bad_src = format!("calibr 1\nunits mm\nlifecycle in_work\nbody 1 \"Part\"\n{case}");
        let bad_doc = CstDocument::parse(&bad_src)?;
        let bad_state = FamilyTable::from_document(&bad_doc)?.resolve(&bad_doc, None)?;
        assert!(
            parse_feature_op(bad_doc.features()[0], &bad_state.parameters).is_err(),
            "expected malformed origin selector to fail: {case}"
        );
    }
    Ok(())
}

#[test]
fn bare_numbers_inherit_document_units_in_params_and_tuples()
-> Result<(), Box<dyn std::error::Error>> {
    let cases = [("mm", 1.0_f64), ("cm", 10.0_f64), ("in", 25.4_f64)];
    for (unit_label, scale_mm) in cases {
        let src = format!(
            "calibr 1\n\
             units {unit_label}\n\
             lifecycle in_work\n\
             param base_w = 4\n\
             param doubled = base_w * 2\n\
             body 1 \"Plate\"\n\
             feature 1 box \"Plate\" body=1 {{ width = doubled, depth = 3, height = 2, origin = (1, 2, 0) }}\n"
        );
        let doc = CstDocument::parse(&src)?;
        let resolved = FamilyTable::from_document(&doc)?.resolve(&doc, None)?;
        let op = parse_feature_op(doc.features()[0], &resolved.parameters)?;
        match op {
            FeatureOp::Extrude(ex) => {
                assert!((ex.distance_mm - 2.0 * scale_mm).abs() < 1e-9);
                assert_eq!(ex.target, FeatureTargetBody::Auto(BodyId(1)));
                match ex.profile {
                    ProfileSource::Rect {
                        plane: SketchPlaneSpec::Custom { origin_mm, .. },
                        width_mm,
                        height_mm,
                        ..
                    } => {
                        assert!((width_mm - 8.0 * scale_mm).abs() < 1e-9);
                        assert!((height_mm - 3.0 * scale_mm).abs() < 1e-9);
                        assert!((origin_mm[0] - scale_mm).abs() < 1e-9);
                        assert!((origin_mm[1] - 2.0 * scale_mm).abs() < 1e-9);
                        assert_eq!(origin_mm[2], 0.0);
                    }
                    other => return Err(format!("expected Rect profile, got {other:?}").into()),
                }
            }
            other => return Err(format!("expected Extrude, got {other:?}").into()),
        }
    }

    let missing_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Plate\"\n",
        "feature 7 box \"MountPlate\" body=1 { width = 20, height = 5 }\n",
    );
    let doc = CstDocument::parse(missing_src)?;
    let resolved = FamilyTable::from_document(&doc)?.resolve(&doc, None)?;
    let err = parse_feature_op(doc.features()[0], &resolved.parameters)
        .err()
        .ok_or("expected missing depth error")?;
    let msg = err.to_string();
    assert!(msg.contains("7") && msg.contains("MountPlate") && msg.contains("depth"));
    Ok(())
}
