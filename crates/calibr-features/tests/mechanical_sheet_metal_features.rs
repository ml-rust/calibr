//! Analytical integration tests for daily mechanical features, datums, CST sheet metal,
//! NURBS loft guide rails, and expanded cylindrical/blend direct edits.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use cadr::brep::ProfileSegment2d;
use calibr_features::{EvaluatorConfig, evaluate_document};
use calibr_model::{BodyId, CstDocument};

fn eval_cst(src: &str) -> Result<calibr_features::PartEvaluation, Box<dyn std::error::Error>> {
    let doc = CstDocument::parse(src)?;
    let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())?;
    Ok(eval)
}

#[test]
fn draft_box_5_deg_matches_exact_truncated_pyramid_volume_and_euler()
-> Result<(), Box<dyn std::error::Error>> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"DraftedBlock\"\n",
        "feature 1 box \"Base\" body=1 {\n",
        "    width = 40 mm\n",
        "    depth = 40 mm\n",
        "    height = 20 mm\n",
        "}\n",
        "feature 2 draft \"MoldDraft\" body=1 deps=1 {\n",
        "    pull_direction = +z\n",
        "    neutral_origin = [0 mm, 0 mm, 0 mm]\n",
        "    angle = 5 deg\n",
        "}\n",
    );

    let eval = eval_cst(src)?;
    let body = eval
        .bodies
        .get(&BodyId(1))
        .ok_or("missing BodyId(1) after draft")?;
    let report = body
        .solid
        .model
        .check_manifold_and_euler(body.solid.solid)?;
    assert_eq!(report.euler_characteristic, 2);

    let w = 40.0_f64;
    let h = 20.0_f64;
    let delta = h * 5.0_f64.to_radians().tan();
    let w_top = w - 2.0 * delta;
    let a0 = w * w;
    let a1 = w_top * w_top;
    let expected_vol = (h / 3.0) * (a0 + a1 + (a0 * a1).sqrt());

    assert!(
        (report.volume - expected_vol).abs() < 1e-6,
        "draft volume {} != expected truncated pyramid volume {}",
        report.volume,
        expected_vol
    );
    Ok(())
}

#[test]
fn rib_on_l_bracket_matches_exact_prism_volume_and_euler() -> Result<(), Box<dyn std::error::Error>>
{
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"LBracket\"\n",
        "feature 1 box \"BasePlate\" body=1 {\n",
        "    origin = [0 mm, 0 mm, 0 mm]\n",
        "    width = 40 mm\n",
        "    depth = 30 mm\n",
        "    height = 6 mm\n",
        "}\n",
        "feature 2 box \"VerticalWall\" body=1 deps=1 {\n",
        "    origin = [0 mm, 0 mm, 6 mm]\n",
        "    width = 6 mm\n",
        "    depth = 30 mm\n",
        "    height = 30 mm\n",
        "    merge = true\n",
        "}\n",
        "feature 3 rib \"CenterGusset\" body=1 deps=2 {\n",
        "    plane = xz@15mm\n",
        "    points = [[6 mm, 26 mm], [26 mm, 6 mm]]\n",
        "    thickness = 4 mm\n",
        "    side = mid_plane\n",
        "}\n",
    );

    let eval = eval_cst(src)?;
    let body = eval
        .bodies
        .get(&BodyId(1))
        .ok_or("missing BodyId(1) after rib")?;
    let report = body
        .solid
        .model
        .check_manifold_and_euler(body.solid.solid)?;
    assert_eq!(report.euler_characteristic, 2);

    let base_vol = 40.0 * 30.0 * 6.0;
    let wall_vol = 6.0 * 30.0 * 30.0;
    let rib_vol = 0.5 * 20.0 * 20.0 * 4.0;
    let expected_vol = base_vol + wall_vol + rib_vol;

    assert!(
        (report.volume - expected_vol).abs() < 1e-6,
        "ribbed L-bracket volume {} != expected {}",
        report.volume,
        expected_vol
    );
    Ok(())
}

#[test]
fn helix_thread_sweep_produces_manifold_solid_with_positive_volume()
-> Result<(), Box<dyn std::error::Error>> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Thread\"\n",
        "feature 1 helix_thread \"M12Thread\" body=1 {\n",
        "    axis_origin = [0 mm, 0 mm, 0 mm]\n",
        "    axis_dir = +z\n",
        "    pitch = 2.0 mm\n",
        "    turns = 2.0\n",
        "    major_radius = 6.0 mm\n",
        "    minor_radius = 5.0 mm\n",
        "    right_handed = true\n",
        "}\n",
    );

    let eval = eval_cst(src)?;
    let body = eval
        .bodies
        .get(&BodyId(1))
        .ok_or("missing BodyId(1) after helix_thread")?;
    let report = body
        .solid
        .model
        .check_manifold_and_euler(body.solid.solid)?;
    assert_eq!(report.euler_characteristic, 2);
    assert!(report.volume.is_finite() && report.volume > 0.0);
    Ok(())
}

#[test]
fn datum_plane_axis_and_point_resolve_accurately_and_deterministically()
-> Result<(), Box<dyn std::error::Error>> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Shaft\"\n",
        "feature 1 cylinder \"Core\" body=1 {\n",
        "    radius = 8 mm\n",
        "    height = 30 mm\n",
        "    center = [10 mm, 5 mm]\n",
        "}\n",
        "feature 2 datum_plane \"OffsetTop\" deps=1 {\n",
        "    plane = xy\n",
        "    offset = 30 mm\n",
        "}\n",
        "feature 3 datum_axis \"TwoPtAxis\" {\n",
        "    p1 = [0 mm, 0 mm, 0 mm]\n",
        "    p2 = [0 mm, 30 mm, 40 mm]\n",
        "}\n",
        "feature 4 datum_axis \"CylAxis\" body=1 deps=1 {\n",
        "    face = face:1:0:side:0\n",
        "}\n",
        "feature 5 datum_point \"RefPt\" deps=2 {\n",
        "    datum_plane = OffsetTop\n",
        "    uv = [10 mm, 5 mm]\n",
        "}\n",
        "feature 6 extrude_rect \"TopCap\" body=1 deps=1,2 {\n",
        "    plane = datum:OffsetTop\n",
        "    center = [10 mm, 5 mm]\n",
        "    width = 10 mm\n",
        "    height = 10 mm\n",
        "    distance = 5 mm\n",
        "    merge = true\n",
        "}\n",
    );

    let eval_a = eval_cst(src)?;
    let eval_b = eval_cst(src)?;
    assert_eq!(eval_a.digest, eval_b.digest);

    let dp = eval_a
        .datum_planes
        .get("OffsetTop")
        .ok_or("missing OffsetTop datum plane")?;
    assert!((dp.origin_mm[2] - 30.0).abs() < 1e-12);
    assert!((dp.normal[2] - 1.0).abs() < 1e-12);

    let ax_two = eval_a
        .datum_axes
        .get("TwoPtAxis")
        .ok_or("missing TwoPtAxis datum axis")?;
    assert!((ax_two.direction[1] - 0.6).abs() < 1e-12);
    assert!((ax_two.direction[2] - 0.8).abs() < 1e-12);

    let ax_cyl = eval_a
        .datum_axes
        .get("CylAxis")
        .ok_or("missing CylAxis datum axis")?;
    assert!((ax_cyl.origin_mm[0] - 10.0).abs() < 1e-9);
    assert!((ax_cyl.origin_mm[1] - 5.0).abs() < 1e-9);
    assert!((ax_cyl.direction[2].abs() - 1.0).abs() < 1e-9);

    let pt = eval_a
        .datum_points
        .get("RefPt")
        .ok_or("missing RefPt datum point")?;
    assert!((pt.point_mm[0] - 10.0).abs() < 1e-12);
    assert!((pt.point_mm[1] - 5.0).abs() < 1e-12);
    assert!((pt.point_mm[2] - 30.0).abs() < 1e-12);

    let body = eval_a.bodies.get(&BodyId(1)).ok_or("missing BodyId(1)")?;
    let expected_vol = PI * 8.0 * 8.0 * 30.0 + 10.0 * 10.0 * 5.0;
    assert!((body.mass.volume - expected_vol).abs() < 1e-5);
    Ok(())
}

#[test]
fn cst_sheet_metal_base_flange_hem_jog_builds_manifold_solid_and_flat_pattern()
-> Result<(), Box<dyn std::error::Error>> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"BracketSM\"\n",
        "feature 1 sheet_base_flange \"BaseTab\" body=1 {\n",
        "    width = 100 mm\n",
        "    depth = 60 mm\n",
        "    thickness = 2 mm\n",
        "    k_factor = 0.4\n",
        "    holes = [[50 mm, 30 mm, 4 mm]]\n",
        "}\n",
        "feature 2 sheet_edge_flange \"LeftWall\" body=1 deps=1 {\n",
        "    edge = left\n",
        "    length = 25 mm\n",
        "    angle = 90 deg\n",
        "    radius = 2 mm\n",
        "    direction = up\n",
        "    relief = obround\n",
        "}\n",
        "feature 3 sheet_hem \"FrontHem\" body=1 deps=2 {\n",
        "    edge = front\n",
        "    length = 10 mm\n",
        "    radius = 1 mm\n",
        "    direction = up\n",
        "    kind = teardrop\n",
        "    gap = 1.5 mm\n",
        "}\n",
        "feature 4 sheet_jog \"RightJog\" body=1 deps=3 {\n",
        "    edge = right\n",
        "    offset = 12 mm\n",
        "    run = 15 mm\n",
        "    angle = 90 deg\n",
        "    radius = 2 mm\n",
        "    direction = up\n",
        "}\n",
    );

    let eval = eval_cst(src)?;
    let body = eval
        .bodies
        .get(&BodyId(1))
        .ok_or("missing sheet metal BodyId(1)")?;
    let report = body
        .solid
        .model
        .check_manifold_and_euler(body.solid.solid)?;
    assert_eq!(report.euler_characteristic, 0);
    assert!(report.volume > 100.0 * 60.0 * 2.0);

    let flat = eval
        .flat_patterns
        .get(&BodyId(1))
        .ok_or("missing FlatPattern for sheet metal BodyId(1)")?;
    assert!(body.flat_pattern.is_some());
    assert!(flat.bounding_rect_mm[0] > 100.0);
    assert!(flat.bounding_rect_mm[1] > 60.0);
    assert!(flat.total_cut_length_mm > 0.0);
    // 1 edge flange bend + 1 hem bend (180 deg) + 2 jog bends = 4 bend lines.
    assert_eq!(flat.bend_lines.len(), 4);
    assert!(
        flat.bend_lines
            .iter()
            .any(|b| (b.angle_deg - 180.0).abs() < 1e-9)
    );
    // Base hole preserved as exact true Circle segment.
    assert_eq!(flat.profile.holes.len(), 1);
    assert!(matches!(
        flat.profile.holes[0].segments[0],
        ProfileSegment2d::Circle { radius, .. } if (radius - 4.0).abs() < 1e-9
    ));
    Ok(())
}

#[test]
fn direct_edit_cylindrical_bore_offset_and_fillet_delete_match_exact_volumes()
-> Result<(), Box<dyn std::error::Error>> {
    // 1. Cylindrical bore OffsetFace: R = 4 mm -> R + 1.5 = 5.5 mm on H = 10 mm block.
    let src_bore = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"PlateWithBore\"\n",
        "feature 1 box \"Plate\" body=1 {\n",
        "    width = 30 mm\n",
        "    depth = 30 mm\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 2 hole \"CenterBore\" body=1 deps=1 {\n",
        "    on_face = face:1:0:cap_end:0\n",
        "    diameter = 8 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 3 offset_face \"EnlargeBore\" body=1 deps=2 {\n",
        "    target = face:2:0:hole_wall\n",
        "    distance = 1.5 mm\n",
        "}\n",
    );

    let eval_bore = eval_cst(src_bore)?;
    let bore_body = eval_bore
        .bodies
        .get(&BodyId(1))
        .ok_or("missing BodyId(1) for bore offset")?;
    let bore_rep = bore_body
        .solid
        .model
        .check_manifold_and_euler(bore_body.solid.solid)?;
    assert_eq!(bore_rep.euler_characteristic, 0);

    let r0 = 4.0_f64;
    let delta = 1.5_f64;
    let r1 = r0 + delta;
    let h = 10.0_f64;
    let v_before = 30.0 * 30.0 * h - PI * r0 * r0 * h;
    let expected_delta_v = PI * (r1 * r1 - r0 * r0) * h;
    let actual_delta_v = v_before - bore_rep.volume;
    assert!(
        (actual_delta_v - expected_delta_v).abs() < 1e-6,
        "cylindrical bore volume delta {actual_delta_v} != expected {expected_delta_v}"
    );

    // 2. Fillet DeleteFace: fillet one box edge with R = 3 mm, then delete the fillet face
    //    to heal back to the exact sharp 20 x 20 x 10 box volume (4000 mm^3).
    let src_fillet = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"BoxFilletHeal\"\n",
        "feature 1 box \"Box\" body=1 {\n",
        "    width = 20 mm\n",
        "    depth = 20 mm\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 2 fillet \"EdgeBlend\" body=1 deps=1 {\n",
        "    radius = 3 mm\n",
        "    edges = near:[20 mm, 20 mm, 5 mm]\n",
        "}\n",
        "feature 3 delete_face \"RemoveFillet\" body=1 deps=2 {\n",
        "    target = face:2:0:blend:0\n",
        "}\n",
    );

    let eval_heal = eval_cst(src_fillet)?;
    let heal_body = eval_heal
        .bodies
        .get(&BodyId(1))
        .ok_or("missing BodyId(1) for fillet delete")?;
    let heal_rep = heal_body
        .solid
        .model
        .check_manifold_and_euler(heal_body.solid.solid)?;
    assert_eq!(heal_rep.euler_characteristic, 2);
    assert!(
        (heal_rep.volume - 4000.0).abs() < 1e-6,
        "healed box volume {} != expected 4000.0",
        heal_rep.volume
    );
    Ok(())
}

#[test]
fn nurbs_loft_with_guide_rails_builds_manifold_solid() -> Result<(), Box<dyn std::error::Error>> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"GuidedLoft\"\n",
        "feature 1 nurbs_loft \"BulgedCone\" body=1 {\n",
        "    sections = circle([0 mm, 0 mm, 0 mm], 10 mm) | circle([0 mm, 0 mm, 20 mm], 6 mm)\n",
        "    guides = [[10 mm, 0 mm, 0 mm], [11 mm, 0 mm, 10 mm], [6 mm, 0 mm, 20 mm]] | [[-10 mm, 0 mm, 0 mm], [-11 mm, 0 mm, 10 mm], [-6 mm, 0 mm, 20 mm]]\n",
        "}\n",
    );

    let eval = eval_cst(src)?;
    let body = eval
        .bodies
        .get(&BodyId(1))
        .ok_or("missing BodyId(1) after guided loft")?;
    let report = body
        .solid
        .model
        .check_manifold_and_euler(body.solid.solid)?;
    assert_eq!(report.euler_characteristic, 2);
    assert!(report.volume.is_finite() && report.volume > 0.0);
    Ok(())
}

#[test]
fn sheet_contour_flange_and_chained_flange_v2_unfold_across_bend_models()
-> Result<(), Box<dyn std::error::Error>> {
    // 1. Contour flange under DIN 6935 vs explicit K-factor must produce distinct developed lengths.
    let contour_din_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"UChannelDIN\"\n",
        "feature 1 sheet_contour_flange \"ContourDIN\" body=1 {\n",
        "    profile_points = [[0 mm, 0 mm], [30 mm, 0 mm], [30 mm, 20 mm], [50 mm, 20 mm]]\n",
        "    thickness = 2 mm\n",
        "    radius = 2 mm\n",
        "    width = 40 mm\n",
        "    allowance = din6935\n",
        "}\n",
    );
    let eval_din = eval_cst(contour_din_src)?;
    let din_body = eval_din
        .bodies
        .get(&BodyId(1))
        .ok_or("missing BodyId(1) for contour flange DIN6935")?;
    let din_rep = din_body
        .solid
        .model
        .check_manifold_and_euler(din_body.solid.solid)?;
    assert_eq!(din_rep.euler_characteristic, 2);
    assert!(din_rep.volume > 0.0);
    let flat_din = eval_din
        .flat_patterns
        .get(&BodyId(1))
        .ok_or("missing flat pattern for DIN6935 contour flange")?;
    assert_eq!(flat_din.bend_lines.len(), 2);

    let contour_k_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"UChannelK\"\n",
        "feature 1 sheet_contour_flange \"ContourK\" body=1 {\n",
        "    profile_points = [[0 mm, 0 mm], [30 mm, 0 mm], [30 mm, 20 mm], [50 mm, 20 mm]]\n",
        "    thickness = 2 mm\n",
        "    radius = 2 mm\n",
        "    width = 40 mm\n",
        "    allowance = k_factor\n",
        "    k_factor = 0.40\n",
        "}\n",
    );
    let eval_k = eval_cst(contour_k_src)?;
    let flat_k = eval_k
        .flat_patterns
        .get(&BodyId(1))
        .ok_or("missing flat pattern for KFactor contour flange")?;
    assert_eq!(flat_k.bend_lines.len(), 2);
    assert!(
        (flat_din.bounding_rect_mm[0] - flat_k.bounding_rect_mm[0]).abs() > 1e-4
            || (flat_din.total_cut_length_mm - flat_k.total_cut_length_mm).abs() > 1e-4,
        "expected DIN 6935 and KFactor=0.40 flat patterns to differ"
    );

    // 2. Chained multi-generation flanges under BendTable allowance unfold recursively.
    let chained_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"ChainedBracket\"\n",
        "feature 1 sheet_base_flange \"BaseTab\" body=1 {\n",
        "    width = 80 mm\n",
        "    depth = 50 mm\n",
        "    thickness = 2 mm\n",
        "    allowance = bend_table\n",
        "}\n",
        "feature 2 sheet_chained_flange \"PrimaryWall\" body=1 deps=1 {\n",
        "    flange_id = 1\n",
        "    parent_flange_id = 0\n",
        "    length = 25 mm\n",
        "    angle = 90 deg\n",
        "    radius = 2 mm\n",
        "    direction = up\n",
        "    relief = tear\n",
        "}\n",
        "feature 3 sheet_chained_flange \"ReturnLip\" body=1 deps=2 {\n",
        "    flange_id = 2\n",
        "    parent_flange_id = 1\n",
        "    length = 12 mm\n",
        "    angle = 90 deg\n",
        "    radius = 2 mm\n",
        "    direction = up\n",
        "    relief = round\n",
        "}\n",
    );
    let eval_chained = eval_cst(chained_src)?;
    let chained_body = eval_chained
        .bodies
        .get(&BodyId(1))
        .ok_or("missing BodyId(1) for chained flange")?;
    let chained_rep = chained_body
        .solid
        .model
        .check_manifold_and_euler(chained_body.solid.solid)?;
    assert!(chained_rep.volume > 0.0);
    let flat_chained = eval_chained
        .flat_patterns
        .get(&BodyId(1))
        .ok_or("missing flat pattern for chained flange")?;
    assert_eq!(flat_chained.bend_lines.len(), 2);
    assert!(flat_chained.bounding_rect_mm[0] > 80.0);
    Ok(())
}

#[test]
fn surface_loft_sweep_and_boundary_accept_edge_selectors_and_continuity()
-> Result<(), Box<dyn std::error::Error>> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"GuideSolid\"\n",
        "feature 1 extrude \"Block\" body=1 {\n",
        "    points = [[0 mm, 0 mm], [20 mm, 0 mm], [20 mm, 20 mm], [0 mm, 20 mm]]\n",
        "    distance = 10 mm\n",
        "}\n",
        "body 2 \"LoftedSheet\"\n",
        "feature 2 loft_surface \"EdgeLoft\" body=2 deps=1 {\n",
        "    section_edges = 1:near:[10 mm, 0 mm, 0 mm] | 1:near:[10 mm, 0 mm, 10 mm]\n",
        "    continuity = g2\n",
        "}\n",
        "body 3 \"SweptSheet\"\n",
        "feature 3 sweep_surface \"EdgeSweep\" body=3 deps=1 {\n",
        "    profile_edge = 1:near:[10 mm, 0 mm, 0 mm]\n",
        "    rail_edge = 1:near:[0 mm, 0 mm, 5 mm]\n",
        "    continuity = g1\n",
        "}\n",
        "body 4 \"BoundarySheet\"\n",
        "feature 4 boundary_surface \"EdgeFill\" body=4 deps=1 {\n",
        "    boundary_edges = 1:near:[10 mm, 0 mm, 0 mm] | 1:near:[20 mm, 0 mm, 5 mm] | 1:near:[10 mm, 0 mm, 10 mm] | 1:near:[0 mm, 0 mm, 5 mm]\n",
        "    continuity = g0\n",
        "}\n",
    );

    let eval = eval_cst(src)?;
    for bid in [BodyId(2), BodyId(3), BodyId(4)] {
        let body = eval.bodies.get(&bid).ok_or("missing surface body")?;
        body.solid.validate_open_shell()?;
        assert!(!body.solid.face_ids().is_empty());
    }
    Ok(())
}
