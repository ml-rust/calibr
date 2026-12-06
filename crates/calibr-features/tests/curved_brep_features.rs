//! Analytical accuracy, manifold/Euler checks, and PTN survival tests for curved B-Rep features.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use calibr_features::{EvaluatorConfig, evaluate_document};
use calibr_model::{BodyId, CstDocument, FeatureId};

#[test]
fn parametric_box_shell_open_top_exact_volume_euler_and_ptn_survival()
-> Result<(), Box<dyn std::error::Error>> {
    let l = 20.0_f64;
    let w = 12.0_f64;
    let h = 10.0_f64;
    let t = 1.5_f64;

    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param L = 20 mm\n",
        "param W = 12 mm\n",
        "param H = 10 mm\n",
        "param t = 1.5 mm\n",
        "body 1 \"Enclosure\"\n",
        "feature 1 box \"OuterBox\" body=1 {\n",
        "    width = L\n",
        "    depth = W\n",
        "    height = H\n",
        "}\n",
        "feature 2 shell \"HollowTop\" body=1 deps=1 {\n",
        "    thickness = t\n",
        "    open_faces = [face:1:0:cap_end:0]\n",
        "}\n",
    );

    let doc = CstDocument::parse(src)?;
    let sketches = BTreeMap::new();
    let cfg = EvaluatorConfig::default();
    let eval = evaluate_document(&doc, None, &sketches, &cfg)?;
    let body = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;

    let rep = body
        .solid
        .model
        .check_manifold_and_euler(body.solid.solid)?;
    assert_eq!(rep.euler_characteristic, 2);
    assert_eq!(rep.genus, 0);

    let expected_vol = l * w * h - (l - 2.0 * t) * (w - 2.0 * t) * (h - t);
    let abs_err = (body.mass.volume - expected_vol).abs();
    assert!(
        abs_err < 1e-9,
        "shell volume abs_err={abs_err:.3e} (got {}, expected {expected_vol})",
        body.mass.volume
    );

    // Downstream PTN stability: drill a through-hole on the surviving bottom face `face:1:0:cap_start:0`.
    let src_with_hole = format!(
        "{src}feature 3 hole \"DrainHole\" body=1 deps=2 {{\n    on_face = face:1:0:cap_start:0\n    diameter = 4 mm\n}}\n"
    );
    let doc_hole = CstDocument::parse(&src_with_hole)?;
    let eval_hole = evaluate_document(&doc_hole, None, &sketches, &cfg)?;
    let body_hole = eval_hole
        .bodies
        .get(&BodyId(1))
        .ok_or("missing shelled body with hole")?;
    let rep_hole = body_hole
        .solid
        .model
        .check_manifold_and_euler(body_hole.solid.solid)?;
    assert_eq!(rep_hole.euler_characteristic, 0);
    assert_eq!(rep_hole.genus, 1);

    let expected_drilled_vol = expected_vol - PI * 2.0 * 2.0 * t;
    let hole_err = (body_hole.mass.volume - expected_drilled_vol).abs();
    assert!(
        hole_err < 1e-5,
        "shelled+drilled volume err={hole_err:.3e} (got {}, expected {expected_drilled_vol})",
        body_hole.mass.volume
    );
    Ok(())
}

#[test]
fn parametric_box_variable_fillet_linear_exact_volume_euler_and_ptn()
-> Result<(), Box<dyn std::error::Error>> {
    let l = 10.0_f64;
    let w = 6.0_f64;
    let h = 6.0_f64;
    let r0 = 0.5_f64;
    let r1 = 1.5_f64;

    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param L = 10 mm\n",
        "param W = 6 mm\n",
        "param H = 6 mm\n",
        "param r0 = 0.5 mm\n",
        "param r1 = 1.5 mm\n",
        "body 1 \"Block\"\n",
        "feature 1 box \"Base\" body=1 {\n",
        "    width = L\n",
        "    depth = W\n",
        "    height = H\n",
        "}\n",
        "feature 2 variable_fillet \"TaperEdge\" body=1 deps=1 {\n",
        "    edges = \"near:[5 mm, 0 mm, 0 mm]\"\n",
        "    law = \"linear\"\n",
        "    start_radius = r0\n",
        "    end_radius = r1\n",
        "}\n",
    );

    let doc = CstDocument::parse(src)?;
    let sketches = BTreeMap::new();
    let cfg = EvaluatorConfig::default();
    let eval = evaluate_document(&doc, None, &sketches, &cfg)?;
    let body = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;

    let rep = body
        .solid
        .model
        .check_manifold_and_euler(body.solid.solid)?;
    assert_eq!(rep.euler_characteristic, 2);
    assert_eq!(rep.genus, 0);

    let expected_vol = l * w * h - (1.0 - PI / 4.0) * l * (r0 * r0 + r0 * r1 + r1 * r1) / 3.0;
    let rel_err = (body.mass.volume - expected_vol).abs() / expected_vol;
    assert!(
        rel_err < 1e-5,
        "variable fillet volume rel_err={rel_err:.3e} (got {}, expected {expected_vol})",
        body.mass.volume
    );

    // Downstream PTN stability: drill a blind hole on the surviving top face `face:1:0:cap_end:0`.
    let src_with_hole = format!(
        "{src}feature 3 hole \"TopPin\" body=1 deps=2 {{\n    on_face = face:1:0:cap_end:0\n    diameter = 2 mm\n    depth = 2 mm\n}}\n"
    );
    let doc_hole = CstDocument::parse(&src_with_hole)?;
    let eval_hole = evaluate_document(&doc_hole, None, &sketches, &cfg)?;
    let body_hole = eval_hole
        .bodies
        .get(&BodyId(1))
        .ok_or("missing variable-fillet body with hole")?;
    let rep_hole = body_hole
        .solid
        .model
        .check_manifold_and_euler(body_hole.solid.solid)?;
    assert_eq!(rep_hole.euler_characteristic, 2);
    let expected_drilled_vol = expected_vol - PI * 1.0 * 1.0 * 2.0;
    let drilled_rel_err =
        (body_hole.mass.volume - expected_drilled_vol).abs() / expected_drilled_vol;
    assert!(
        drilled_rel_err < 1e-5,
        "variable fillet + hole rel_err={drilled_rel_err:.3e}"
    );
    Ok(())
}

#[test]
fn parametric_offset_solid_positive_and_negative_exact_volume_and_ptn()
-> Result<(), Box<dyn std::error::Error>> {
    let l = 10.0_f64;
    let w = 8.0_f64;
    let h = 6.0_f64;
    let d_pos = 1.0_f64;
    let d_neg = -0.5_f64;

    let src_pos = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param d = 1 mm\n",
        "body 1 \"Box\"\n",
        "feature 1 box \"Base\" body=1 {\n",
        "    width = 10 mm\n",
        "    depth = 8 mm\n",
        "    height = 6 mm\n",
        "}\n",
        "feature 2 offset_solid \"Expand\" body=1 deps=1 {\n",
        "    distance = d\n",
        "}\n",
    );

    let sketches = BTreeMap::new();
    let cfg = EvaluatorConfig::default();

    let doc_pos = CstDocument::parse(src_pos)?;
    let eval_pos = evaluate_document(&doc_pos, None, &sketches, &cfg)?;
    let body_pos = eval_pos.bodies.get(&BodyId(1)).ok_or("missing +d body")?;
    let rep_pos = body_pos
        .solid
        .model
        .check_manifold_and_euler(body_pos.solid.solid)?;
    assert_eq!(rep_pos.euler_characteristic, 2);
    let expected_pos = (l + 2.0 * d_pos) * (w + 2.0 * d_pos) * (h + 2.0 * d_pos);
    let err_pos = (body_pos.mass.volume - expected_pos).abs();
    assert!(
        err_pos < 1e-9,
        "offset +d volume err={err_pos:.3e} (got {}, expected {expected_pos})",
        body_pos.mass.volume
    );

    let src_neg = src_pos.replace("param d = 1 mm\n", "param d = -0.5 mm\n");
    let doc_neg = CstDocument::parse(&src_neg)?;
    let eval_neg = evaluate_document(&doc_neg, None, &sketches, &cfg)?;
    let body_neg = eval_neg.bodies.get(&BodyId(1)).ok_or("missing -d body")?;
    let rep_neg = body_neg
        .solid
        .model
        .check_manifold_and_euler(body_neg.solid.solid)?;
    assert_eq!(rep_neg.euler_characteristic, 2);
    let expected_neg = (l + 2.0 * d_neg) * (w + 2.0 * d_neg) * (h + 2.0 * d_neg);
    let err_neg = (body_neg.mass.volume - expected_neg).abs();
    assert!(
        err_neg < 1e-9,
        "offset -d volume err={err_neg:.3e} (got {}, expected {expected_neg})",
        body_neg.mass.volume
    );

    // Downstream PTN stability: drill a through-hole on `face:1:0:cap_end:0` after +d offset.
    let src_hole = format!(
        "{src_pos}feature 3 hole \"CenterBore\" body=1 deps=2 {{\n    on_face = face:1:0:cap_end:0\n    diameter = 2 mm\n}}\n"
    );
    let doc_hole = CstDocument::parse(&src_hole)?;
    let eval_hole = evaluate_document(&doc_hole, None, &sketches, &cfg)?;
    let body_hole = eval_hole
        .bodies
        .get(&BodyId(1))
        .ok_or("missing offset+hole body")?;
    let expected_hole = expected_pos - PI * 1.0 * 1.0 * (h + 2.0 * d_pos);
    assert!((body_hole.mass.volume - expected_hole).abs() < 1e-5);
    Ok(())
}

#[test]
fn parametric_nurbs_loft_frustum_exact_volume_euler_and_ptn()
-> Result<(), Box<dyn std::error::Error>> {
    let r0 = 4.0_f64;
    let r1 = 2.0_f64;
    let h = 8.0_f64;

    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param r0 = 4 mm\n",
        "param r1 = 2 mm\n",
        "param H = 8 mm\n",
        "body 1 \"Nozzle\"\n",
        "feature 1 nurbs_loft \"Frustum\" body=1 {\n",
        "    sections = \"circle([0 mm, 0 mm, 0 mm], r0) | circle([0 mm, 0 mm, H], r1)\"\n",
        "    start_condition = \"free\"\n",
        "    end_condition = \"free\"\n",
        "}\n",
    );

    let doc = CstDocument::parse(src)?;
    let sketches = BTreeMap::new();
    let cfg = EvaluatorConfig::default();
    let eval = evaluate_document(&doc, None, &sketches, &cfg)?;
    let body = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;

    let rep = body
        .solid
        .model
        .check_manifold_and_euler(body.solid.solid)?;
    assert_eq!(rep.euler_characteristic, 2);
    assert_eq!(rep.genus, 0);

    let expected_vol = (PI * h / 3.0) * (r0 * r0 + r0 * r1 + r1 * r1);
    let rel_err = (body.mass.volume - expected_vol).abs() / expected_vol;
    assert!(
        rel_err < 1e-6,
        "NURBS loft frustum volume rel_err={rel_err:.3e} (got {}, expected {expected_vol})",
        body.mass.volume
    );

    // Check semantic PTN history is emitted and every face resolves back via its anchor.
    let last_hist = body.history.last().ok_or("missing loft history")?;
    for fid in body.solid.face_ids() {
        assert!(last_hist.face_result_ref(fid).is_some());
        let anchor = body.solid.anchor_for_face(&body.history, fid)?;
        let resolved = body
            .solid
            .resolve_face_anchor(&body.history, &anchor, FeatureId(2))?;
        assert_eq!(resolved, fid);
    }
    Ok(())
}

#[test]
fn parametric_nurbs_sweep_straight_tube_exact_volume_euler_and_ptn()
-> Result<(), Box<dyn std::error::Error>> {
    let r = 1.5_f64;
    let h = 10.0_f64;

    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param r = 1.5 mm\n",
        "param H = 10 mm\n",
        "body 1 \"Rod\"\n",
        "feature 1 nurbs_sweep \"SweptRod\" body=1 {\n",
        "    profile_radius = r\n",
        "    spine_points = \"[[0 mm, 0 mm, 0 mm], [0 mm, 0 mm, H]]\"\n",
        "    closed_spine = false\n",
        "}\n",
    );

    let doc = CstDocument::parse(src)?;
    let sketches = BTreeMap::new();
    let cfg = EvaluatorConfig::default();
    let eval = evaluate_document(&doc, None, &sketches, &cfg)?;
    let body = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;

    let rep = body
        .solid
        .model
        .check_manifold_and_euler(body.solid.solid)?;
    assert_eq!(rep.euler_characteristic, 2);
    assert_eq!(rep.genus, 0);

    let expected_vol = PI * r * r * h;
    let rel_err = (body.mass.volume - expected_vol).abs() / expected_vol;
    assert!(
        rel_err < 1e-6,
        "NURBS sweep rod volume rel_err={rel_err:.3e} (got {}, expected {expected_vol})",
        body.mass.volume
    );

    let last_hist = body.history.last().ok_or("missing sweep history")?;
    for fid in body.solid.face_ids() {
        assert!(last_hist.face_result_ref(fid).is_some());
        let anchor = body.solid.anchor_for_face(&body.history, fid)?;
        let resolved = body
            .solid
            .resolve_face_anchor(&body.history, &anchor, FeatureId(2))?;
        assert_eq!(resolved, fid);
    }
    Ok(())
}
