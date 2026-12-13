//! Analytical integration tests for deep MCAD part features and Sheet Metal v2.

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI};

use cadr::brep::{ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, ProfileSegment2d};
use calibr_features::{
    BendAllowanceModel, BendDirection, BodyRole, ChainedFlangeSpec, ChainedSheetMetalPart,
    ContourFlangeSpec, EvaluatorConfig, ExtrudeEndCondition, ExtrudeOp, FaceSelector, FeatureOp,
    FeatureTargetBody, FlangeEdge, FlangeSpec, HoleKindSpec, HoleOp, NurbsLoftEndCondition,
    NurbsLoftFeatureSpec, NurbsSectionSpec, NurbsSweepFeatureSpec, ProfileSource, ReliefKind,
    SheetCutout2d, SheetMetalPart, SketchPlaneSpec, UnbendCutRebendSpec,
    apply_cutouts_to_unbent_sheet, build_chained_sheet_metal_solid, build_contour_flange_solid,
    build_sheet_metal_solid, compute_bend, eval_unbend_cut_rebend, evaluate_document_with_ops,
    kernel_extrude, kernel_sphere, propagate_tangent_chain, rebend_sheet_metal,
    recognize_sheet_metal_thickness, unbend_sheet_metal, unfold_chained_sheet_metal,
    unfold_contour_flange,
};
use calibr_model::{BodyId, CstDocument, FeatureId};
use calibr_sketch::{Sketch2d, SketchPlane};

fn eval_ops_with_sketches(
    ops: &[(u64, &str, FeatureOp)],
    sketches: &BTreeMap<String, Sketch2d>,
) -> Result<calibr_features::PartEvaluation, Box<dyn std::error::Error>> {
    let mut src = String::from("calibr 1\nunits mm\nlifecycle in_work\nbody 1 \"Part\"\n");
    let mut op_map = BTreeMap::new();
    for (id, name, op) in ops {
        let fid = FeatureId(*id);
        if *id > 1 {
            src.push_str(&format!(
                "feature {id} extrude \"{name}\" body=1 deps={} {{}}\n",
                id - 1
            ));
        } else {
            src.push_str(&format!("feature {id} extrude \"{name}\" body=1 {{}}\n"));
        }
        op_map.insert(fid, op.clone());
    }
    let doc = CstDocument::parse(&src)?;
    Ok(evaluate_document_with_ops(
        &doc,
        None,
        sketches,
        &op_map,
        &EvaluatorConfig::default(),
    )?)
}

#[test]
fn extrude_draft_5_deg_matches_exact_frustum_volume() -> Result<(), Box<dyn std::error::Error>> {
    let w = 20.0_f64;
    let d = 16.0_f64;
    let h = 10.0_f64;
    let draft_deg = 5.0_f64;
    let delta = h * draft_deg.to_radians().tan();
    // Exact prismatoid integral for uniformly drafted rectangle: int_0^h (w - 2*t*z)(d - 2*t*z) dz.
    let expected_vol = h * (w * d - (w + d) * delta + (4.0 / 3.0) * delta * delta);

    let ex = ExtrudeOp {
        profile: ProfileSource::Rect {
            plane: SketchPlaneSpec::Xy { z_mm: 0.0 },
            origin_uv_mm: [0.0, 0.0],
            width_mm: w,
            height_mm: d,
        },
        distance_mm: h,
        symmetric: false,
        cut: false,
        target: FeatureTargetBody::NewBody(BodyId(1)),
        role: BodyRole::Solid,
        draft_deg: Some(draft_deg),
        thin_wall_mm: None,
        neg_depth: None,
        end_condition: ExtrudeEndCondition::Blind,
        direction2: None,
    };

    let eval = eval_ops_with_sketches(
        &[(1, "drafted_box", FeatureOp::Extrude(ex))],
        &BTreeMap::new(),
    )?;
    let body = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    body.solid.validate()?;
    let rel_err = (body.mass.volume - expected_vol).abs() / expected_vol;
    assert!(
        rel_err < 1e-6,
        "draft frustum volume mismatch: got {}, expected {}, rel_err={rel_err}",
        body.mass.volume,
        expected_vol
    );

    // Also check circular drafted frustum.
    let r1 = 10.0_f64;
    let r2 = r1 - delta;
    let expected_cone_vol = (PI * h / 3.0) * (r1 * r1 + r1 * r2 + r2 * r2);
    let ex_cyl = ExtrudeOp {
        profile: ProfileSource::Circle {
            plane: SketchPlaneSpec::Xy { z_mm: 0.0 },
            center_uv_mm: [0.0, 0.0],
            radius_mm: r1,
        },
        distance_mm: h,
        symmetric: false,
        cut: false,
        target: FeatureTargetBody::NewBody(BodyId(1)),
        role: BodyRole::Solid,
        draft_deg: Some(draft_deg),
        thin_wall_mm: None,
        neg_depth: None,
        end_condition: ExtrudeEndCondition::Blind,
        direction2: None,
    };
    let eval_c = eval_ops_with_sketches(
        &[(1, "drafted_cyl", FeatureOp::Extrude(ex_cyl))],
        &BTreeMap::new(),
    )?;
    let body_c = eval_c.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    body_c.solid.validate()?;
    let rel_err_c = (body_c.mass.volume - expected_cone_vol).abs() / expected_cone_vol;
    assert!(
        rel_err_c < 1e-6,
        "circular draft frustum volume mismatch: got {}, expected {}, rel_err={rel_err_c}",
        body_c.mass.volume,
        expected_cone_vol
    );
    Ok(())
}

#[test]
fn extrude_thin_wall_2mm_matches_exact_hollow_wall_volume() -> Result<(), Box<dyn std::error::Error>>
{
    let w = 30.0_f64;
    let d = 20.0_f64;
    let h = 15.0_f64;
    let t = 2.0_f64;
    let expected_vol = (w * d - (w - 2.0 * t) * (d - 2.0 * t)) * h;

    let ex = ExtrudeOp {
        profile: ProfileSource::Rect {
            plane: SketchPlaneSpec::Xy { z_mm: 0.0 },
            origin_uv_mm: [0.0, 0.0],
            width_mm: w,
            height_mm: d,
        },
        distance_mm: h,
        symmetric: false,
        cut: false,
        target: FeatureTargetBody::NewBody(BodyId(1)),
        role: BodyRole::Solid,
        draft_deg: None,
        thin_wall_mm: Some(t),
        neg_depth: None,
        end_condition: ExtrudeEndCondition::Blind,
        direction2: None,
    };

    let eval = eval_ops_with_sketches(
        &[(1, "thin_rect", FeatureOp::Extrude(ex))],
        &BTreeMap::new(),
    )?;
    let body = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    body.solid.validate()?;
    let rel_err = (body.mass.volume - expected_vol).abs() / expected_vol;
    assert!(
        rel_err < 1e-6,
        "thin-wall rect volume mismatch: got {}, expected {}, rel_err={rel_err}",
        body.mass.volume,
        expected_vol
    );

    // Open sketch thin-wall extrude: single straight line of length 40 mm, wall 2 mm, height 10 mm.
    let mut sk = Sketch2d::xy();
    sk.add_line([0.0, 0.0], [40.0, 0.0], true, false)?;
    let mut sketches = BTreeMap::new();
    sketches.insert("open_wall".to_string(), sk);
    let ex_open = ExtrudeOp {
        profile: ProfileSource::Sketch {
            name: "open_wall".to_string(),
            region_index: 0,
        },
        distance_mm: 10.0,
        symmetric: false,
        cut: false,
        target: FeatureTargetBody::NewBody(BodyId(1)),
        role: BodyRole::Solid,
        draft_deg: None,
        thin_wall_mm: Some(2.0),
        neg_depth: None,
        end_condition: ExtrudeEndCondition::Blind,
        direction2: None,
    };
    let eval_open =
        eval_ops_with_sketches(&[(1, "open_thin", FeatureOp::Extrude(ex_open))], &sketches)?;
    let body_open = eval_open.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    body_open.solid.validate()?;
    let expected_open = 40.0 * 2.0 * 10.0;
    assert!(
        (body_open.mass.volume - expected_open).abs() < 1e-6,
        "open sketch thin-wall volume mismatch: got {}, expected {}",
        body_open.mass.volume,
        expected_open
    );
    Ok(())
}

#[test]
fn extrude_asymmetric_two_sided_and_up_to_face_exact() -> Result<(), Box<dyn std::error::Error>> {
    let w = 25.0_f64;
    let d = 12.0_f64;
    let d_pos = 14.0_f64;
    let d_neg = 6.0_f64;
    let expected_vol = w * d * (d_pos + d_neg);

    let ex_asym = ExtrudeOp {
        profile: ProfileSource::Rect {
            plane: SketchPlaneSpec::Xy { z_mm: 0.0 },
            origin_uv_mm: [0.0, 0.0],
            width_mm: w,
            height_mm: d,
        },
        distance_mm: d_pos,
        symmetric: false,
        cut: false,
        target: FeatureTargetBody::NewBody(BodyId(1)),
        role: BodyRole::Solid,
        draft_deg: None,
        thin_wall_mm: None,
        neg_depth: Some(d_neg),
        end_condition: ExtrudeEndCondition::Blind,
        direction2: None,
    };
    let eval = eval_ops_with_sketches(
        &[(1, "asym_extrude", FeatureOp::Extrude(ex_asym))],
        &BTreeMap::new(),
    )?;
    let body = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    body.solid.validate()?;
    let rel_err = (body.mass.volume - expected_vol).abs() / expected_vol;
    assert!(
        rel_err < 1e-9,
        "asymmetric extrude volume mismatch: got {}, expected {}, rel_err={rel_err}",
        body.mass.volume,
        expected_vol
    );
    assert!((body.mass.bounding_box.0[2] - (-d_neg)).abs() < 1e-9);
    assert!((body.mass.bounding_box.1[2] - d_pos).abs() < 1e-9);

    // UpToFace: base block [0, 40] x [0, 40] x [0, 20], then extrude a boss from z=0 up to z=20 top face
    // shifted in X (or cut a 10x10 pocket from z=0 up to z=20 top face).
    let base = ExtrudeOp {
        profile: ProfileSource::Rect {
            plane: SketchPlaneSpec::Xy { z_mm: 0.0 },
            origin_uv_mm: [0.0, 0.0],
            width_mm: 40.0,
            height_mm: 40.0,
        },
        distance_mm: 20.0,
        symmetric: false,
        cut: false,
        target: FeatureTargetBody::NewBody(BodyId(1)),
        role: BodyRole::Solid,
        draft_deg: None,
        thin_wall_mm: None,
        neg_depth: None,
        end_condition: ExtrudeEndCondition::Blind,
        direction2: None,
    };
    let cut_up_to = ExtrudeOp {
        profile: ProfileSource::Rect {
            plane: SketchPlaneSpec::Xy { z_mm: 5.0 },
            origin_uv_mm: [15.0, 15.0],
            width_mm: 10.0,
            height_mm: 10.0,
        },
        distance_mm: 1.0, // ignored because UpToFace resolves z = 20.0 (depth = 15.0 mm)
        symmetric: false,
        cut: true,
        target: FeatureTargetBody::MergeInto(BodyId(1)),
        role: BodyRole::Solid,
        draft_deg: None,
        thin_wall_mm: None,
        neg_depth: None,
        end_condition: ExtrudeEndCondition::UpToFace(FaceSelector::NearPoint {
            point_mm: [20.0, 20.0, 20.0],
            tolerance_mm: 1e-3,
        }),
        direction2: None,
    };
    let eval_up = eval_ops_with_sketches(
        &[
            (1, "base", FeatureOp::Extrude(base)),
            (2, "pocket_up_to", FeatureOp::Extrude(cut_up_to)),
        ],
        &BTreeMap::new(),
    )?;
    let b_up = eval_up.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    b_up.solid.validate()?;
    let expected_up_vol = 40.0 * 40.0 * 20.0 - 10.0 * 10.0 * 15.0;
    let rel_up = (b_up.mass.volume - expected_up_vol).abs() / expected_up_vol;
    assert!(
        rel_up < 1e-6,
        "UpToFace cut volume mismatch: got {}, expected {}, rel_err={rel_up}",
        b_up.mass.volume,
        expected_up_vol
    );
    Ok(())
}

#[test]
fn tapped_hole_exact_minor_diameter_volume_and_thread_metadata()
-> Result<(), Box<dyn std::error::Error>> {
    // M10 x 1.5 tapped through-hole in a 30 x 30 x 12 mm plate (minor drill dia = 8.5 mm).
    let base = ExtrudeOp {
        profile: ProfileSource::Rect {
            plane: SketchPlaneSpec::Xy { z_mm: 0.0 },
            origin_uv_mm: [0.0, 0.0],
            width_mm: 30.0,
            height_mm: 30.0,
        },
        distance_mm: 12.0,
        symmetric: false,
        cut: false,
        target: FeatureTargetBody::NewBody(BodyId(1)),
        role: BodyRole::Solid,
        draft_deg: None,
        thin_wall_mm: None,
        neg_depth: None,
        end_condition: ExtrudeEndCondition::Blind,
        direction2: None,
    };
    let tapped = HoleOp {
        target_body: BodyId(1),
        on_face: None,
        entry_point_mm: Some([15.0, 15.0, 12.0]),
        face_offset_uv_mm: None,
        direction: Some([0.0, 0.0, -1.0]),
        kind: HoleKindSpec::Tapped {
            pitch_mm: 1.5,
            minor_diameter_mm: 8.5,
            depth_mm: None,
        },
        far_side_seat: None,
        standard: None,
        extra_entry_points_mm: Vec::new(),
    };

    let eval = eval_ops_with_sketches(
        &[
            (1, "plate", FeatureOp::Extrude(base)),
            (2, "m10_tap", FeatureOp::Hole(tapped)),
        ],
        &BTreeMap::new(),
    )?;
    let body = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    body.solid.validate()?;

    let r_minor = 8.5 * 0.5;
    let expected_vol = 30.0 * 30.0 * 12.0 - PI * r_minor * r_minor * 12.0;
    let rel_err = (body.mass.volume - expected_vol).abs() / expected_vol;
    assert!(
        rel_err < 1e-6,
        "tapped hole volume mismatch: got {}, expected {}, rel_err={rel_err}",
        body.mass.volume,
        expected_vol
    );
    assert_eq!(body.tapped_holes.len(), 1);
    assert!((body.tapped_holes[0].pitch_mm - 1.5).abs() < 1e-12);
    assert!((body.tapped_holes[0].minor_diameter_mm - 8.5).abs() < 1e-12);
    assert_eq!(body.tapped_holes[0].feature_id, FeatureId(2));
    Ok(())
}

#[test]
fn nurbs_sweep_and_loft_support_sketch2d_references() -> Result<(), Box<dyn std::error::Error>> {
    let mut sketches = BTreeMap::new();

    // Circular profile sketch for sweep (r = 3 mm along straight spine L = 20 mm).
    let mut sk_prof = Sketch2d::xy();
    sk_prof.add_circle([0.0, 0.0], 3.0, true, false)?;
    sketches.insert("sweep_profile".to_string(), sk_prof);

    let sweep = NurbsSweepFeatureSpec {
        profile: NurbsSectionSpec::Circle {
            center_mm: [0.0, 0.0, 0.0],
            u_axis: [1.0, 0.0, 0.0],
            v_axis: [0.0, 1.0, 0.0],
            radius_mm: 1.0, // overridden by profile_sketch
        },
        profile_sketch: Some("sweep_profile".to_string()),
        path_sketches: Vec::new(),
        spine_points: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 20.0]],
        closed_spine: false,
        spine_samples: 12,
        cut: false,
        target: FeatureTargetBody::NewBody(BodyId(1)),
    };
    let eval_sw =
        eval_ops_with_sketches(&[(1, "sk_sweep", FeatureOp::NurbsSweep(sweep))], &sketches)?;
    let b_sw = eval_sw.bodies.get(&BodyId(1)).ok_or("missing swept body")?;
    b_sw.solid.validate()?;
    let expected_sw_vol = PI * 3.0 * 3.0 * 20.0;
    let rel_sw = (b_sw.mass.volume - expected_sw_vol).abs() / expected_sw_vol;
    assert!(
        rel_sw < 1e-3,
        "sketch sweep volume mismatch: got {}, expected {}, rel={rel_sw}",
        b_sw.mass.volume,
        expected_sw_vol
    );

    // Two circular sketches at z = 0 (r = 10) and z = 15 (r = 5) for loft frustum.
    let mut sk_bot = Sketch2d::new(SketchPlane::from_origin_axes(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    )?);
    sk_bot.add_circle([0.0, 0.0], 10.0, true, false)?;
    let mut sk_top = Sketch2d::new(SketchPlane::from_origin_axes(
        [0.0, 0.0, 15.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    )?);
    sk_top.add_circle([0.0, 0.0], 5.0, true, false)?;
    sketches.insert("loft_bot".to_string(), sk_bot);
    sketches.insert("loft_top".to_string(), sk_top);

    let loft = NurbsLoftFeatureSpec {
        sections: Vec::new(),
        section_sketches: vec!["loft_bot".to_string(), "loft_top".to_string()],
        start_condition: NurbsLoftEndCondition::Free,
        end_condition: NurbsLoftEndCondition::Free,
        guides: Vec::new(),
        cut: false,
        target: FeatureTargetBody::NewBody(BodyId(1)),
    };
    let eval_lf = eval_ops_with_sketches(&[(1, "sk_loft", FeatureOp::NurbsLoft(loft))], &sketches)?;
    let b_lf = eval_lf
        .bodies
        .get(&BodyId(1))
        .ok_or("missing lofted body")?;
    b_lf.solid.validate()?;
    let expected_lf_vol = (PI * 15.0 / 3.0) * (10.0 * 10.0 + 10.0 * 5.0 + 5.0 * 5.0);
    let rel_lf = (b_lf.mass.volume - expected_lf_vol).abs() / expected_lf_vol;
    assert!(
        rel_lf < 1e-3,
        "sketch loft volume mismatch: got {}, expected {}, rel={rel_lf}",
        b_lf.mass.volume,
        expected_lf_vol
    );
    Ok(())
}

#[test]
fn propagate_tangent_chain_walks_smooth_loop_from_one_seed()
-> Result<(), Box<dyn std::error::Error>> {
    // 1. Stadium / obround (2 straight edges + 2 tangent semicircles = 4 tangent-continuous edges).
    let r = 5.0_f64;
    let stadium_loop = ProfileLoop2d::from_segments(vec![
        ProfileSegment2d::Line {
            start: [0.0, -r],
            end: [20.0, -r],
        },
        ProfileSegment2d::Arc {
            center: [20.0, 0.0],
            radius: r,
            start_angle: -FRAC_PI_2,
            sweep: PI,
        },
        ProfileSegment2d::Line {
            start: [20.0, r],
            end: [0.0, r],
        },
        ProfileSegment2d::Arc {
            center: [0.0, 0.0],
            radius: r,
            start_angle: FRAC_PI_2,
            sweep: PI,
        },
    ])?;
    let stadium_prof = Profile2d::xy(stadium_loop, Vec::new())?;
    let (stadium_solid, _) = kernel_extrude(
        &stadium_prof,
        ExtrudeConfig::new(10.0, false, OriginFeature::new(1, 0)),
    )?;
    // Find one top edge (z = 10, midpoint at [10, -5, 10]).
    let seed_edges = stadium_solid.matching_edges_near(&[([10.0, -r, 10.0], 1e-3)])?;
    assert_eq!(seed_edges.len(), 1);
    let chain = propagate_tangent_chain(&stadium_solid, &seed_edges, 1.0);
    assert_eq!(
        chain.len(),
        4,
        "expected all 4 tangent-continuous top loop edges on stadium, got {}",
        chain.len()
    );

    // 2. Filleted rectangle (4 straight edges + 4 quarter-circle corner arcs = 8 edges on top loop).
    let rf = 3.0_f64;
    let w = 20.0_f64;
    let h = 14.0_f64;
    let filleted_rect = ProfileLoop2d::from_segments(vec![
        ProfileSegment2d::Line {
            start: [rf, 0.0],
            end: [w - rf, 0.0],
        },
        ProfileSegment2d::Arc {
            center: [w - rf, rf],
            radius: rf,
            start_angle: -FRAC_PI_2,
            sweep: FRAC_PI_2,
        },
        ProfileSegment2d::Line {
            start: [w, rf],
            end: [w, h - rf],
        },
        ProfileSegment2d::Arc {
            center: [w - rf, h - rf],
            radius: rf,
            start_angle: 0.0,
            sweep: FRAC_PI_2,
        },
        ProfileSegment2d::Line {
            start: [w - rf, h],
            end: [rf, h],
        },
        ProfileSegment2d::Arc {
            center: [rf, h - rf],
            radius: rf,
            start_angle: FRAC_PI_2,
            sweep: FRAC_PI_2,
        },
        ProfileSegment2d::Line {
            start: [0.0, h - rf],
            end: [0.0, rf],
        },
        ProfileSegment2d::Arc {
            center: [rf, rf],
            radius: rf,
            start_angle: PI,
            sweep: FRAC_PI_2,
        },
    ])?;
    let frect_prof = Profile2d::xy(filleted_rect, Vec::new())?;
    let (frect_solid, _) = kernel_extrude(
        &frect_prof,
        ExtrudeConfig::new(8.0, false, OriginFeature::new(2, 0)),
    )?;
    let frect_seed = frect_solid.matching_edges_near(&[([0.5 * w, 0.0, 8.0], 1e-3)])?;
    assert_eq!(frect_seed.len(), 1);
    let frect_chain = propagate_tangent_chain(&frect_solid, &frect_seed, 1.0);
    assert_eq!(
        frect_chain.len(),
        8,
        "expected all 8 tangent-continuous top loop edges (4 lines + 4 arcs) on filleted rectangle, got {}",
        frect_chain.len()
    );
    Ok(())
}

#[test]
fn sheet_metal_v2_thickness_recognition_chained_z_bracket_contour_and_unbend_cut_rebend()
-> Result<(), Box<dyn std::error::Error>> {
    let t = 2.0_f64;
    let r = 2.0_f64;
    let k_factor = 0.40_f64;
    let allowance = BendAllowanceModel::KFactor { k: k_factor };

    // 1. Recognize 2.0 mm thickness on a folded U-bracket from SheetMetalPart.
    let u_part = SheetMetalPart {
        name: "folded_bracket".to_string(),
        thickness_mm: t,
        base_width_mm: 60.0,
        base_depth_mm: 40.0,
        base_holes: Vec::new(),
        allowance: allowance.clone(),
        flanges: vec![
            FlangeSpec::on_edge(
                1,
                FlangeEdge::Left,
                60.0,
                40.0,
                25.0,
                FRAC_PI_2,
                r,
                BendDirection::Up,
                ReliefKind::Tear,
            ),
            FlangeSpec::on_edge(
                2,
                FlangeEdge::Right,
                60.0,
                40.0,
                25.0,
                FRAC_PI_2,
                r,
                BendDirection::Up,
                ReliefKind::Tear,
            ),
        ],
    };
    let (u_solid, _) = build_sheet_metal_solid(&u_part, OriginFeature::new(10, 0))?;
    let detected_t = recognize_sheet_metal_thickness(&u_solid)
        .ok_or("expected thickness detection on folded bracket")?;
    assert!(
        (detected_t - t).abs() < 1e-4,
        "detected thickness {detected_t} mm != expected {t} mm"
    );

    // Sphere has no parallel planar walls -> None.
    let (sphere_solid, _) = kernel_sphere(
        &calibr_features::SphereSpec {
            body: BodyId(1),
            center: [0.0, 0.0, 0.0],
            radius: 10.0,
            role: BodyRole::Solid,
        },
        OriginFeature::new(11, 0),
    )?;
    assert!(recognize_sheet_metal_thickness(&sphere_solid).is_none());

    // 2. Chained Z-bracket (Up 90 deg, then Down 90 deg) -> manifold solid + exact developed length.
    let l0 = 40.0_f64;
    let l1 = 30.0_f64;
    let l2 = 25.0_f64;
    let width = 50.0_f64;
    let z_part = ChainedSheetMetalPart {
        name: "z_bracket".to_string(),
        thickness_mm: t,
        base_length_mm: l0,
        width_mm: width,
        attach_edge: FlangeEdge::Right,
        allowance: allowance.clone(),
        chained_flanges: vec![
            ChainedFlangeSpec {
                id: 1,
                parent_flange_id: 0,
                length_mm: l1,
                angle_rad: FRAC_PI_2,
                inner_radius_mm: r,
                direction: BendDirection::Up,
                relief: ReliefKind::Tear,
            },
            ChainedFlangeSpec {
                id: 2,
                parent_flange_id: 1,
                length_mm: l2,
                angle_rad: FRAC_PI_2,
                inner_radius_mm: r,
                direction: BendDirection::Down,
                relief: ReliefKind::Tear,
            },
        ],
    };
    let (z_solid, _) = build_chained_sheet_metal_solid(&z_part, OriginFeature::new(12, 0))?;
    z_solid.validate()?;
    let z_t = recognize_sheet_metal_thickness(&z_solid)
        .ok_or("expected thickness detection on Z-bracket")?;
    assert!((z_t - t).abs() < 1e-4);

    let z_flat = unfold_chained_sheet_metal(&z_part)?;
    let bend_calc = compute_bend(&allowance, t, r, FRAC_PI_2)?;
    let expected_z_dev = l0 + l1 + l2 - 2.0 * bend_calc.bend_deduction_mm;
    assert!(
        (z_flat.bounding_rect_mm[0] - expected_z_dev).abs() < 1e-9,
        "Z-bracket developed length mismatch: got {}, expected {}",
        z_flat.bounding_rect_mm[0],
        expected_z_dev
    );
    assert_eq!(z_flat.bend_lines.len(), 2);

    // 3. ContourFlangeSpec: C-channel polyline (3 segments, 2 automatic 90 deg bends).
    let contour = ContourFlangeSpec {
        name: "c_channel".to_string(),
        profile_points_mm: vec![[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [15.0, 30.0]],
        thickness_mm: t,
        inner_radius_mm: r,
        extrude_width_mm: width,
        allowance: allowance.clone(),
    };
    let (c_solid, _) = build_contour_flange_solid(&contour, OriginFeature::new(13, 0))?;
    c_solid.validate()?;
    let c_flat = unfold_contour_flange(&contour)?;
    let expected_c_dev = 40.0 + 30.0 + 25.0 - 2.0 * bend_calc.bend_deduction_mm;
    assert!(
        (c_flat.bounding_rect_mm[0] - expected_c_dev).abs() < 1e-9,
        "ContourFlange developed length mismatch: got {}, expected {}",
        c_flat.bounding_rect_mm[0],
        expected_c_dev
    );

    // 4. Unbend -> Cut across bend zone -> Rebend matching exact analytical bend allowance (< 0.01 mm).
    let unbent = unbend_sheet_metal(&z_part, OriginFeature::new(14, 0))?;
    assert!((unbent.developed_length_mm - expected_z_dev).abs() < 1e-9);
    let bz0 = unbent.bend_zones[0];
    let expected_ba = FRAC_PI_2 * (r + k_factor * t);
    assert!(
        ((bz0.s_end_mm - bz0.s_start_mm) - expected_ba).abs() < 1e-9,
        "bend zone width {} != analytical BA {}",
        bz0.s_end_mm - bz0.s_start_mm,
        expected_ba
    );

    // Rectangular slot spanning right across bend zone 0 (starts 4 mm before bend, ends 4 mm after bend).
    let slot_s_min = bz0.s_start_mm - 4.0;
    let slot_s_len = (bz0.s_end_mm - bz0.s_start_mm) + 8.0;
    let slot = SheetCutout2d::Rect {
        s_min_mm: slot_s_min,
        s_len_mm: slot_s_len,
        w_min_mm: 15.0,
        w_len_mm: 20.0,
    };

    let cut_state = apply_cutouts_to_unbent_sheet(&unbent, &[slot], OriginFeature::new(15, 0))?;
    cut_state.flat_solid.validate()?;
    let rebent = rebend_sheet_metal(&cut_state, OriginFeature::new(16, 0))?;
    rebent.solid.validate()?;

    // Verify developed length error is strictly < 0.01 mm and rebent volume is strictly less than uncut Z-bracket.
    let dev_err = (rebent.developed_length_mm - expected_z_dev).abs();
    assert!(
        dev_err < 0.01,
        "developed length error {dev_err} >= 0.01 mm"
    );
    let uncut_vol = z_solid.mass_properties(1.0)?.volume;
    let cut_vol = rebent.solid.mass_properties(1.0)?.volume;
    assert!(
        cut_vol < uncut_vol - 100.0,
        "cutout across bend zone must remove material: uncut={uncut_vol}, cut={cut_vol}"
    );
    assert_eq!(rebent.flat_pattern.profile.holes.len(), 1);

    // Also test end-to-end eval_unbend_cut_rebend convenience entrypoint.
    let spec = UnbendCutRebendSpec {
        part: z_part,
        cutouts: vec![slot],
    };
    let e2e = eval_unbend_cut_rebend(&spec, OriginFeature::new(17, 0))?;
    e2e.solid.validate()?;
    assert!((e2e.developed_length_mm - expected_z_dev).abs() < 0.01);
    Ok(())
}
