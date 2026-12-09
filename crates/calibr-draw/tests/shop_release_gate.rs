//! End-to-end shop release gate tests for associative machined brackets and bent sheet-metal enclosures.

use std::collections::BTreeMap;
use std::f64::consts::FRAC_PI_2;

use cadr::brep::{EntityKind, LocalRole, OriginFeature, PersistentRef};
use cadr::hlr::{HlrConfig, SectionPlane};
use calibr_draw::{
    AssociativeDimension, BomBalloon, CosmeticThread, DatumRef, DimensionKind, DrawError,
    DrawingAnchor, DrawingLayer, DrawingSheet, EcoTriangle, FeatureControlFrame, FitClass,
    GdtAnnotation, GdtCharacteristic, HlrFilter, HoleTable, OrthoDirection, PartMetadata,
    ProjectionStandard, RevisionCloud, RevisionRow, SheetSize, ThreadSide, ToleranceModifier,
    ViewCurve2d, ViewSpec, export_sheet_dxf, export_sheet_pdfa2b, export_sheet_svg,
    project_detail_view, project_view, recommended_ortho_origin_mm, resolve_anchor,
};
use calibr_features::{
    BendAllowanceModel, BendDirection, EvaluatorConfig, FlangeEdge, FlangeSpec, ReliefKind,
    SheetMetalPart, evaluate_document, unfold_sheet_metal,
};
use calibr_model::{BodyId, CstDocument, CstPatch, EntityAnchor, PatchOp};

const HOLE_WALL_ROLE: LocalRole = LocalRole::Semantic {
    namespace: 1,
    code: 1,
};

fn face_anchor_pref(feature_id: u64, role: LocalRole) -> EntityAnchor {
    EntityAnchor::from_persistent_ref(PersistentRef::root(
        OriginFeature::new(feature_id, 0),
        EntityKind::Face,
        role,
    ))
}

#[test]
fn machined_bracket_associative_drawing_survives_fillet_edit_and_exports_cleanly()
-> Result<(), Box<dyn std::error::Error>> {
    let cst_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param w = 80 mm\n",
        "param d = 50 mm\n",
        "param h = 12 mm\n",
        "param hole_d = 20 mm\n",
        "param fillet_r = 3 mm\n",
        "body 1 \"MachinedBracket\"\n",
        "feature 1 box \"BasePlate\" body=1 {\n",
        "    width = w\n",
        "    depth = d\n",
        "    height = h\n",
        "}\n",
        "feature 2 hole \"BoreH7\" body=1 deps=1 {\n",
        "    on_face = face:1:0:cap_end:0\n",
        "    entry_point = [40 mm, 25 mm, 12 mm]\n",
        "    diameter = hole_d\n",
        "}\n",
        "feature 3 fillet \"CornerBlend\" body=1 deps=2 {\n",
        "    edges = near:[80 mm, 50 mm, 6 mm]\n",
        "    radius = fillet_r\n",
        "}\n",
    );

    let mut doc = CstDocument::parse(cst_src)?;
    let sketches = BTreeMap::new();
    let eval_cfg = EvaluatorConfig::default();
    let eval_r3 = evaluate_document(&doc, None, &sketches, &eval_cfg)?;
    let body_r3 = eval_r3
        .bodies
        .get(&BodyId(1))
        .ok_or("missing bracket body 1 at R3")?;
    let model_r3 = &body_r3.solid.model;
    let solid_r3 = body_r3.solid.solid;
    let hist_r3 = &body_r3.history;

    let filter = HlrFilter::default();
    let hlr_cfg = HlrConfig::default();
    let standard = ProjectionStandard::AsmeThirdAngle;

    let v_front = project_view(
        1,
        "FRONT",
        model_r3,
        &[solid_r3],
        ViewSpec::Orthographic {
            dir: OrthoDirection::Front,
            standard,
        },
        &filter,
        [75.0, 120.0],
        1.0,
        &hlr_cfg,
    )?;
    let v_top_unplaced = project_view(
        2,
        "TOP",
        model_r3,
        &[solid_r3],
        ViewSpec::Orthographic {
            dir: OrthoDirection::Top,
            standard,
        },
        &filter,
        [0.0, 0.0],
        1.0,
        &hlr_cfg,
    )?;
    let top_origin = recommended_ortho_origin_mm(
        &v_front,
        v_top_unplaced.bounds_2d,
        OrthoDirection::Top,
        standard,
        45.0,
    );
    let mut v_top = v_top_unplaced;
    v_top.origin_sheet_mm = top_origin;

    let v_iso = project_view(
        3,
        "ISOMETRIC",
        model_r3,
        &[solid_r3],
        ViewSpec::Isometric,
        &filter,
        [210.0, 230.0],
        1.0,
        &hlr_cfg,
    )?;

    let sec_plane = SectionPlane::vertical([0.0, 25.0, 6.0], [0.0, 1.0, 0.0])?;
    let v_section = project_view(
        4,
        "SECTION A-A",
        model_r3,
        &[solid_r3],
        ViewSpec::FullSection { plane: sec_plane },
        &filter,
        [210.0, 120.0],
        1.0,
        &hlr_cfg,
    )?;
    assert!(
        v_section
            .curves
            .iter()
            .any(|c| c.layer == DrawingLayer::Hatch),
        "expected section hatch lines in SECTION A-A"
    );

    let detail_r3_center = v_top.projection.project_point([76.0, 46.0, 12.0])?.0;
    let v_detail = project_detail_view(
        5,
        "DETAIL B",
        model_r3,
        &[solid_r3],
        &v_top,
        &filter,
        detail_r3_center,
        10.0,
        [350.0, 230.0],
        2.0,
        &hlr_cfg,
    )?;
    assert!(
        v_detail
            .curves
            .iter()
            .any(|c| matches!(c.curve, ViewCurve2d::Arc { .. })),
        "expected cropped fillet arc inside Detail view"
    );

    let left_anchor = DrawingAnchor::new(2, face_anchor_pref(1, LocalRole::Side { index: 3 }));
    let right_anchor = DrawingAnchor::new(2, face_anchor_pref(1, LocalRole::Side { index: 1 }));
    let front_side_anchor =
        DrawingAnchor::new(2, face_anchor_pref(1, LocalRole::Side { index: 0 }));
    let back_side_anchor = DrawingAnchor::new(2, face_anchor_pref(1, LocalRole::Side { index: 2 }));
    let bot_cap_anchor =
        DrawingAnchor::new(1, face_anchor_pref(1, LocalRole::CapStart { index: 0 }));
    let top_cap_anchor = DrawingAnchor::new(1, face_anchor_pref(1, LocalRole::CapEnd { index: 0 }));
    let hole_anchor = DrawingAnchor::new(2, face_anchor_pref(2, HOLE_WALL_ROLE));
    let fillet_anchor = DrawingAnchor::new(2, face_anchor_pref(3, LocalRole::Blend { index: 0 }));

    // Confirm missing/deleted anchor fails explicitly with DrawError::DanglingAnchor.
    let missing_anchor =
        DrawingAnchor::new(2, face_anchor_pref(999, LocalRole::CapEnd { index: 0 }));
    let dangling_res = resolve_anchor(&missing_anchor, model_r3, hist_r3, &v_top);
    assert!(matches!(dangling_res, Err(DrawError::DanglingAnchor(_))));

    let h7 = FitClass::parse("H7")?;
    let g6 = FitClass::parse("g6")?;

    let mut sheet = DrawingSheet::new(
        SheetSize::A2,
        standard,
        PartMetadata {
            part_number: "BRK-1042-B".to_string(),
            title: "MACHINED MOUNTING BRACKET".to_string(),
            material: "AL 6061-T6".to_string(),
            finish: "CLEAR ANODIZE".to_string(),
            drawn_by: "CALIBR".to_string(),
            checked_by: "ENG".to_string(),
            scale_label: "1:1".to_string(),
            units_label: "MM".to_string(),
        },
    );
    sheet.add_view(v_front);
    sheet.add_view(v_top.clone());
    sheet.add_view(v_iso);
    sheet.add_view(v_section);
    sheet.add_view(v_detail);

    sheet.dimensions.extend([
        AssociativeDimension {
            id: 1,
            kind: DimensionKind::LinearHorizontal,
            primary: left_anchor,
            secondary: Some(right_anchor),
            offset_mm: 32.0,
            iso286_fit: None,
            resolved_value: None,
            callout_text: String::new(),
        },
        AssociativeDimension {
            id: 2,
            kind: DimensionKind::LinearVertical,
            primary: front_side_anchor,
            secondary: Some(back_side_anchor),
            offset_mm: 55.0,
            iso286_fit: None,
            resolved_value: None,
            callout_text: String::new(),
        },
        AssociativeDimension {
            id: 3,
            kind: DimensionKind::LinearVertical,
            primary: bot_cap_anchor,
            secondary: Some(top_cap_anchor),
            offset_mm: -45.0,
            iso286_fit: None,
            resolved_value: None,
            callout_text: String::new(),
        },
        AssociativeDimension {
            id: 4,
            kind: DimensionKind::Diameter,
            primary: hole_anchor.clone(),
            secondary: None,
            offset_mm: 16.0,
            iso286_fit: Some((h7, g6)),
            resolved_value: None,
            callout_text: String::new(),
        },
        AssociativeDimension {
            id: 5,
            kind: DimensionKind::Radius,
            primary: fillet_anchor,
            secondary: None,
            offset_mm: 12.0,
            iso286_fit: None,
            resolved_value: None,
            callout_text: String::new(),
        },
    ]);

    let plate_origin_proj = v_top.projection.project_point([0.0, 0.0, 0.0])?.0;
    let datum_origin = v_top.projected_to_sheet(plate_origin_proj);
    sheet.hole_tables.push(HoleTable {
        view_id: 2,
        datum_origin_2d: datum_origin,
        specs: vec![(
            "A1".to_string(),
            hole_anchor.clone(),
            "Ø20 H7 THRU".to_string(),
        )],
        entries: Vec::new(),
        table_origin_mm: [360.0, 170.0],
    });

    sheet.cosmetic_threads.push(CosmeticThread {
        anchor: hole_anchor,
        callout: "M20x2.5-6H".to_string(),
        nominal_diameter_mm: 20.0,
        pitch_mm: 2.5,
        side: ThreadSide::Internal,
    });

    sheet.gdt_frames.push(GdtAnnotation {
        view_id: 2,
        box_origin_mm: [140.0, 260.0],
        topo_anchor: None,
        frame: FeatureControlFrame {
            characteristic: GdtCharacteristic::Position,
            diameter_zone: true,
            tolerance_mm: 0.05,
            modifier: Some(ToleranceModifier::Mmc),
            datums: vec![
                DatumRef::new("A"),
                DatumRef::new("B").with_modifier(ToleranceModifier::Mmc),
                DatumRef::new("C"),
            ],
            target: face_anchor_pref(2, HOLE_WALL_ROLE),
        },
    });

    sheet.bom_balloons.push(BomBalloon {
        item_no: 1,
        part_number: "BRK-1042-B".to_string(),
        qty: 1,
        anchor: DrawingAnchor::new(2, face_anchor_pref(1, LocalRole::CapEnd { index: 0 })),
        elbow_mm: [35.0, 250.0],
    });

    sheet.revisions.extend([
        RevisionRow {
            rev: "A".to_string(),
            description: "INITIAL SHOP RELEASE".to_string(),
            author: "ENG".to_string(),
            date: "2026-01-10".to_string(),
        },
        RevisionRow {
            rev: "B".to_string(),
            description: "ECO CORNER FILLET R3 TO R5".to_string(),
            author: "ENG".to_string(),
            date: "2026-02-01".to_string(),
        },
    ]);
    let corner_sheet_r3 = v_top.projected_to_sheet(detail_r3_center);
    sheet.revision_clouds.push(RevisionCloud {
        center_mm: corner_sheet_r3,
        radius_mm: 9.0,
        rev: "B".to_string(),
    });
    sheet.eco_triangles.push(EcoTriangle {
        pos_mm: [corner_sheet_r3[0] + 12.0, corner_sheet_r3[1] + 8.0],
        rev: "B".to_string(),
    });

    sheet.update_all_annotations(model_r3, hist_r3)?;
    assert!((sheet.dimensions[0].resolved_value.unwrap_or(0.0) - 80.0).abs() < 1e-6);
    assert!((sheet.dimensions[1].resolved_value.unwrap_or(0.0) - 50.0).abs() < 1e-6);
    assert!((sheet.dimensions[2].resolved_value.unwrap_or(0.0) - 12.0).abs() < 1e-6);
    assert!((sheet.dimensions[3].resolved_value.unwrap_or(0.0) - 20.0).abs() < 1e-6);
    assert_eq!(
        sheet.dimensions[3].callout_text,
        "Ø20 H7/g6 (+0.021/0 | -0.007/-0.020)"
    );
    assert!((sheet.dimensions[4].resolved_value.unwrap_or(0.0) - 3.0).abs() < 1e-6);
    assert_eq!(sheet.dimensions[4].callout_text, "R3");

    // Edit upstream fillet parameter R3 -> R5 and re-evaluate full drawing associativity.
    let patch = CstPatch::single(PatchOp::UpsertParam {
        name: "fillet_r".to_string(),
        expr: "5 mm".to_string(),
    });
    let _inv = doc.apply_patch(&patch)?;
    let eval_r5 = evaluate_document(&doc, None, &sketches, &eval_cfg)?;
    let body_r5 = eval_r5
        .bodies
        .get(&BodyId(1))
        .ok_or("missing bracket body 1 at R5")?;
    let model_r5 = &body_r5.solid.model;
    let solid_r5 = body_r5.solid.solid;
    let hist_r5 = &body_r5.history;

    sheet.upsert_view(project_view(
        1,
        "FRONT",
        model_r5,
        &[solid_r5],
        ViewSpec::Orthographic {
            dir: OrthoDirection::Front,
            standard,
        },
        &filter,
        [75.0, 120.0],
        1.0,
        &hlr_cfg,
    )?);
    let updated_top = project_view(
        2,
        "TOP",
        model_r5,
        &[solid_r5],
        ViewSpec::Orthographic {
            dir: OrthoDirection::Top,
            standard,
        },
        &filter,
        top_origin,
        1.0,
        &hlr_cfg,
    )?;
    sheet.upsert_view(updated_top.clone());
    sheet.upsert_view(project_view(
        3,
        "ISOMETRIC",
        model_r5,
        &[solid_r5],
        ViewSpec::Isometric,
        &filter,
        [210.0, 230.0],
        1.0,
        &hlr_cfg,
    )?);
    sheet.upsert_view(project_view(
        4,
        "SECTION A-A",
        model_r5,
        &[solid_r5],
        ViewSpec::FullSection { plane: sec_plane },
        &filter,
        [210.0, 120.0],
        1.0,
        &hlr_cfg,
    )?);
    let detail_r5_center = updated_top.projection.project_point([75.0, 45.0, 12.0])?.0;
    sheet.upsert_view(project_detail_view(
        5,
        "DETAIL B",
        model_r5,
        &[solid_r5],
        &updated_top,
        &filter,
        detail_r5_center,
        10.0,
        [350.0, 230.0],
        2.0,
        &hlr_cfg,
    )?);

    sheet.update_all_annotations(model_r5, hist_r5)?;
    assert!((sheet.dimensions[0].resolved_value.unwrap_or(0.0) - 80.0).abs() < 1e-6);
    assert!((sheet.dimensions[1].resolved_value.unwrap_or(0.0) - 50.0).abs() < 1e-6);
    assert!((sheet.dimensions[2].resolved_value.unwrap_or(0.0) - 12.0).abs() < 1e-6);
    assert!((sheet.dimensions[3].resolved_value.unwrap_or(0.0) - 20.0).abs() < 1e-6);
    assert!((sheet.dimensions[4].resolved_value.unwrap_or(0.0) - 5.0).abs() < 1e-6);
    assert_eq!(sheet.dimensions[4].callout_text, "R5");
    assert_eq!(sheet.hole_tables[0].entries.len(), 1);
    assert!((sheet.hole_tables[0].entries[0].x_mm - 40.0).abs() < 1e-6);
    assert!((sheet.hole_tables[0].entries[0].y_mm - 25.0).abs() < 1e-6);
    assert!((sheet.hole_tables[0].entries[0].diameter_mm - 20.0).abs() < 1e-6);

    // Export multi-layer SVG and verify true circles/arcs + layers + shop callouts.
    let svg = export_sheet_svg(&sheet)?;
    assert!(svg.contains("<g id=\"VISIBLE\""));
    assert!(svg.contains("<g id=\"HIDDEN\""));
    assert!(svg.contains("<g id=\"HATCH\""));
    assert!(svg.contains("<g id=\"DIM\""));
    assert!(svg.contains("<g id=\"GDT\""));
    assert!(svg.contains("<circle"));
    assert!(svg.contains(">A</text>"));
    assert!(svg.contains("SECTION A-A"));
    assert!(svg.contains("⌖"));
    assert!(svg.contains("Ø20 H7/g6 (+0.021/0 | -0.007/-0.020)"));
    assert!(svg.contains("M20x2.5-6H"));
    assert!(svg.contains("BRK-1042-B"));

    // Export AC1015 DXF and check exact CIRCLE and ARC entity radii without polylines.
    let dxf = export_sheet_dxf(&sheet)?;
    assert!(dxf.contains("AC1015"));
    assert!(!dxf.contains("LWPOLYLINE"));
    assert!(
        has_dxf_entity_radius(&dxf, "CIRCLE", "VISIBLE", 10.0, 1e-6),
        "missing exact R10.0 (Ø20) bore CIRCLE in DXF"
    );
    assert!(
        has_dxf_entity_radius(&dxf, "ARC", "VISIBLE", 5.0, 1e-6),
        "missing exact R5.0 fillet ARC in DXF"
    );
    assert!(
        has_dxf_entity_radius(&dxf, "ARC", "VISIBLE", 10.0, 1e-6),
        "missing exact 2x magnified R10.0 detail fillet ARC in DXF"
    );

    // Export deterministic PDF/A-2b and verify binary determinism & compliance headers.
    let pdf_a = export_sheet_pdfa2b(&sheet)?;
    let pdf_b = export_sheet_pdfa2b(&sheet)?;
    assert_eq!(pdf_a, pdf_b);
    assert!(pdf_a.starts_with(b"%PDF-1.7\n"));
    assert!(pdf_a.ends_with(b"%%EOF\n"));
    let pdf_str = String::from_utf8_lossy(&pdf_a);
    assert!(pdf_str.contains("/S /GTS_PDFA2"));
    assert!(pdf_str.contains("pdfaid:part>2</pdfaid:part"));
    assert!(pdf_str.contains("pdfaid:conformance>B</pdfaid:conformance"));
    assert!(pdf_str.contains("/Font"));
    assert!(pdf_str.contains("/ToUnicode"));
    Ok(())
}

#[test]
fn bent_sheet_metal_enclosure_flat_pattern_exports_bend_up_and_exact_holes()
-> Result<(), Box<dyn std::error::Error>> {
    let base_w = 120.0_f64;
    let base_d = 80.0_f64;
    let thickness = 2.0_f64;
    let radius = 2.0_f64;
    let flange_len = 30.0_f64;
    let k_factor = 0.42_f64;

    let part = SheetMetalPart {
        name: "EnclosureBase".to_string(),
        thickness_mm: thickness,
        base_width_mm: base_w,
        base_depth_mm: base_d,
        base_holes: vec![([20.0, 20.0], 4.0), ([100.0, 60.0], 4.0)],
        allowance: BendAllowanceModel::KFactor { k: k_factor },
        flanges: vec![
            FlangeSpec::on_edge(
                1,
                FlangeEdge::Left,
                base_w,
                base_d,
                flange_len,
                FRAC_PI_2,
                radius,
                BendDirection::Up,
                ReliefKind::Tear,
            ),
            FlangeSpec::on_edge(
                2,
                FlangeEdge::Right,
                base_w,
                base_d,
                flange_len,
                FRAC_PI_2,
                radius,
                BendDirection::Up,
                ReliefKind::Tear,
            ),
        ],
    };

    let flat = unfold_sheet_metal(&part)?;
    let ossb = (radius + thickness) * (0.5 * FRAC_PI_2).tan();
    let ba = FRAC_PI_2 * (radius + k_factor * thickness);
    let bd = 2.0 * ossb - ba;
    let expected_w = base_w + 2.0 * flange_len - 2.0 * bd;
    assert!((flat.bounding_rect_mm[0] - expected_w).abs() < 1e-6);
    assert!((flat.bounding_rect_mm[1] - base_d).abs() < 1e-6);

    let bend_lines: Vec<([f64; 2], [f64; 2], bool, String)> = flat
        .bend_lines
        .iter()
        .map(|bl| {
            let dir_str = match bl.direction {
                BendDirection::Up => "UP",
                BendDirection::Down => "DOWN",
            };
            (
                bl.start,
                bl.end,
                bl.direction == BendDirection::Up,
                format!("{dir_str} R{:.1} {:.0}°", bl.inner_radius_mm, bl.angle_deg),
            )
        })
        .collect();

    let dummy_model = cadr::brep::BrepModel::new();
    let view = project_view(
        1,
        "FLAT PATTERN",
        &dummy_model,
        &[],
        ViewSpec::FlatPattern {
            profile: flat.profile,
            bend_lines,
        },
        &HlrFilter::default(),
        [80.0, 100.0],
        1.0,
        &HlrConfig::default(),
    )?;

    let view_w = view.bounds_2d.1[0] - view.bounds_2d.0[0];
    let view_h = view.bounds_2d.1[1] - view.bounds_2d.0[1];
    assert!((view_w - expected_w).abs() < 1e-6);
    assert!((view_h - base_d).abs() < 1e-6);
    assert_eq!(
        view.curves
            .iter()
            .filter(|c| c.layer == DrawingLayer::BendUp)
            .count(),
        2
    );

    let mut sheet = DrawingSheet::new(
        SheetSize::A3,
        ProjectionStandard::IsoFirstAngle,
        PartMetadata {
            part_number: "ENC-2001-A".to_string(),
            title: "SHEET METAL ENCLOSURE FLAT BLANK".to_string(),
            material: "5052-H32 AL 2.0MM".to_string(),
            finish: "RAW LASER CUT".to_string(),
            ..PartMetadata::default()
        },
    );
    sheet.add_view(view);

    let svg = export_sheet_svg(&sheet)?;
    assert!(svg.contains("<g id=\"BEND_UP\""));
    assert!(svg.contains("<circle"));

    let dxf = export_sheet_dxf(&sheet)?;
    assert!(dxf.contains("BEND_UP"));
    assert!(!dxf.contains("LWPOLYLINE"));
    assert!(has_dxf_entity_radius(&dxf, "CIRCLE", "VISIBLE", 4.0, 1e-6));

    let pdf_a = export_sheet_pdfa2b(&sheet)?;
    let pdf_b = export_sheet_pdfa2b(&sheet)?;
    assert_eq!(pdf_a, pdf_b);
    assert!(String::from_utf8_lossy(&pdf_a).contains("pdfaid:part>2</pdfaid:part"));
    Ok(())
}

fn has_dxf_entity_radius(
    dxf: &str,
    entity_type: &str,
    layer: &str,
    expected_r: f64,
    tol: f64,
) -> bool {
    let mut lines = dxf.lines();
    let mut in_entities = false;
    let mut cur_kind = String::new();
    let mut cur_layer = String::new();
    let mut cur_r: Option<f64> = None;

    while let Some(code_raw) = lines.next() {
        let Some(val_raw) = lines.next() else {
            break;
        };
        let code = code_raw.trim();
        let val = val_raw.trim();
        if code == "0" {
            if in_entities
                && cur_kind == entity_type
                && cur_layer == layer
                && cur_r.is_some_and(|r| (r - expected_r).abs() <= tol)
            {
                return true;
            }
            cur_kind = val.to_string();
            cur_layer.clear();
            cur_r = None;
            if val == "ENDSEC" {
                in_entities = false;
            }
        } else if code == "2" && cur_kind == "SECTION" && val == "ENTITIES" {
            in_entities = true;
        } else if in_entities {
            if code == "8" {
                cur_layer = val.to_string();
            } else if code == "40" {
                cur_r = val.parse::<f64>().ok();
            }
        }
    }
    in_entities
        && cur_kind == entity_type
        && cur_layer == layer
        && cur_r.is_some_and(|r| (r - expected_r).abs() <= tol)
}
