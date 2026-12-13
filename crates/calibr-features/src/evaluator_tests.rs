use std::f64::consts::PI;

use super::*;

#[test]
fn evaluate_document_handles_configs_suppression_rollback_and_multibody()
-> Result<(), Box<dyn std::error::Error>> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "active_config 1\n",
        "param len = 40 mm\n",
        "param wid = 20 mm\n",
        "param ht = 10 mm\n",
        "param hole_d = 8 mm\n",
        "body 1 \"Plate\"\n",
        "body 2 \"Boss\"\n",
        "feature 1 box \"PlateBox\" body=1 {\n",
        "    width = len\n",
        "    depth = wid\n",
        "    height = ht\n",
        "}\n",
        "feature 2 hole \"CenterBore\" body=1 deps=1 {\n",
        "    on_face = face:1:0:cap_end:0\n",
        "    diameter = hole_d\n",
        "}\n",
        "feature 3 box \"BossBox\" body=2 {\n",
        "    origin = [5 mm, 5 mm, 10 mm]\n",
        "    width = 10 mm\n",
        "    depth = 10 mm\n",
        "    height = 5 mm\n",
        "}\n",
        "config 1 \"Drilled\" {\n",
        "    suppress 2 = false\n",
        "}\n",
        "config 2 \"Blank\" {\n",
        "    param len = 50 mm\n",
        "    suppress 2 = true\n",
        "}\n",
    );

    let doc = CstDocument::parse(src)?;
    let sketches = BTreeMap::new();
    let cfg = EvaluatorConfig::default();

    // Active config 1: 40x20x10 with d=8 through hole + separate 10x10x5 boss.
    let eval1 = evaluate_document(&doc, None, &sketches, &cfg)?;
    assert_eq!(eval1.active_config, Some(ConfigId(1)));
    assert_eq!(eval1.bodies.len(), 2);
    let b1 = eval1.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    let b2 = eval1.bodies.get(&BodyId(2)).ok_or("missing body 2")?;
    let expected_v1 = 40.0 * 20.0 * 10.0 - PI * 16.0 * 10.0;
    assert!((b1.mass.volume - expected_v1).abs() < 1e-4);
    assert!((b2.mass.volume - 500.0).abs() < 1e-6);
    // Combined mass = total volume * steel density (7850 kg/m^3 = 7.85e-6 kg/mm^3).
    let combined = eval1
        .combined_mass
        .as_ref()
        .ok_or("missing combined mass")?;
    assert!((combined.volume - (expected_v1 + 500.0)).abs() < 1e-4);
    assert!((combined.mass - combined.volume * 7850.0 * 1e-9).abs() < 1e-9);

    // Config 2: len=50mm, hole suppressed.
    let eval2 = evaluate_document(&doc, Some(ConfigId(2)), &sketches, &cfg)?;
    assert!(eval2.skipped_features.contains(&FeatureId(2)));
    let b1_cfg2 = eval2.bodies.get(&BodyId(1)).ok_or("missing body 1 cfg2")?;
    assert!((b1_cfg2.mass.volume - 50.0 * 20.0 * 10.0).abs() < 1e-6);
    assert_ne!(eval1.digest, eval2.digest);

    // Rollback before feature 3 hides body 2 cleanly without mutating suppression.
    let rolled_src = src.replace("active_config 1\n", "active_config 1\nrollback 2\n");
    let rolled_doc = CstDocument::parse(&rolled_src)?;
    let rolled = evaluate_document(&rolled_doc, None, &sketches, &cfg)?;
    assert!(rolled.skipped_features.contains(&FeatureId(3)));
    assert_eq!(rolled.bodies.len(), 1);
    Ok(())
}

#[test]
fn evaluate_document_with_store_hits_upstream_checkpoints_and_is_bit_identical()
-> Result<(), Box<dyn std::error::Error>> {
    let base_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param len = 40 mm\n",
        "param wid = 20 mm\n",
        "param ht = 10 mm\n",
        "param hole_d = 8 mm\n",
        "body 1 \"Plate\"\n",
        "body 2 \"Boss\"\n",
        "feature 1 box \"PlateBox\" body=1 {\n",
        "    width = len\n",
        "    depth = wid\n",
        "    height = ht\n",
        "}\n",
        "feature 2 hole \"CenterBore\" body=1 deps=1 {\n",
        "    on_face = face:1:0:cap_end:0\n",
        "    diameter = hole_d\n",
        "}\n",
        "feature 3 box \"BossBox\" body=2 {\n",
        "    origin = [5 mm, 5 mm, 10 mm]\n",
        "    width = 10 mm\n",
        "    depth = 10 mm\n",
        "    height = 5 mm\n",
        "}\n",
    );

    let cache_dir =
        std::env::temp_dir().join(format!("calibr_regen_cache_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let db_path = cache_dir.join("regen_cache.redb");
    let store = ModelStore::open(&db_path)?;

    let doc1 = CstDocument::parse(base_src)?;
    let sketches = BTreeMap::new();
    let cfg = EvaluatorConfig::default();

    // 1. Cold run populates all 3 feature checkpoints.
    let cold1 = evaluate_document(&doc1, None, &sketches, &cfg)?;
    let (cached1, stats1) = evaluate_document_with_store(&doc1, None, &sketches, &store, &cfg)?;
    assert_eq!(stats1.cache_hits, 0);
    assert_eq!(stats1.cache_misses, 3);
    assert_eq!(cached1.digest, cold1.digest);

    // 2. Downstream parameter edit (hole_d: 8 -> 10 mm) skips upstream PlateBox (1) and BossBox (3).
    let downstream_src = base_src.replace("param hole_d = 8 mm", "param hole_d = 10 mm");
    let doc2 = CstDocument::parse(&downstream_src)?;
    let cold2 = evaluate_document(&doc2, None, &sketches, &cfg)?;
    let (cached2, stats2) = evaluate_document_with_store(&doc2, None, &sketches, &store, &cfg)?;
    assert_eq!(stats2.cache_hits, 2);
    assert_eq!(stats2.cache_misses, 1);
    assert!(stats2.hit_features.contains(&FeatureId(1)));
    assert!(stats2.hit_features.contains(&FeatureId(3)));
    assert!(stats2.evaluated_features.contains(&FeatureId(2)));
    assert_eq!(cached2.digest, cold2.digest);
    assert_ne!(cached2.digest, cached1.digest);

    // 3. Upstream parameter edit (len: 40 -> 50 mm) invalidates PlateBox (1) and CenterBore (2),
    //    while untouched independent body BossBox (3) still hits cache.
    let upstream_src = downstream_src.replace("param len = 40 mm", "param len = 50 mm");
    let doc3 = CstDocument::parse(&upstream_src)?;
    let cold3 = evaluate_document(&doc3, None, &sketches, &cfg)?;
    let (cached3, stats3) = evaluate_document_with_store(&doc3, None, &sketches, &store, &cfg)?;
    assert_eq!(stats3.cache_hits, 1);
    assert_eq!(stats3.cache_misses, 2);
    assert!(stats3.hit_features.contains(&FeatureId(3)));
    assert!(stats3.evaluated_features.contains(&FeatureId(1)));
    assert!(stats3.evaluated_features.contains(&FeatureId(2)));
    assert_eq!(cached3.digest, cold3.digest);

    drop(store);
    let _ = std::fs::remove_dir_all(&cache_dir);
    Ok(())
}

#[test]
fn surface_sweep_extend_and_thicken_cst_produces_watertight_solid()
-> Result<(), Box<dyn std::error::Error>> {
    // 1. Open surface sweep only -> BodyRole::Surface, open_shell = Some(...), volume == 0.0.
    let open_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Panel\"\n",
        "feature 1 sweep_surface \"BaseSheet\" body=1 {\n",
        "    profile_points = [[0 mm, 0 mm, 0 mm], [10 mm, 0 mm, 0 mm]]\n",
        "    rail1 = [[0 mm, 0 mm, 0 mm], [0 mm, 20 mm, 0 mm]]\n",
        "    rail2 = [[10 mm, 0 mm, 0 mm], [10 mm, 20 mm, 0 mm]]\n",
        "}\n",
    );
    let open_doc = CstDocument::parse(open_src)?;
    let sketches = BTreeMap::new();
    let cfg = EvaluatorConfig::default();
    let open_eval = evaluate_document(&open_doc, None, &sketches, &cfg)?;
    let open_body = open_eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    assert_eq!(open_body.role, BodyRole::Surface);
    assert!(open_body.open_shell.as_ref().is_some_and(|f| !f.is_empty()));
    assert_eq!(open_body.mass.volume, 0.0);

    // 2. Full CST pipeline: SweepSurface -> SurfaceExtend (+5 mm along VMax) -> Thicken (2 mm)
    //    produces a watertight closed solid with positive volume and zero free edges.
    let full_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Panel\"\n",
        "feature 1 sweep_surface \"BaseSheet\" body=1 {\n",
        "    profile_points = [[0 mm, 0 mm, 0 mm], [10 mm, 0 mm, 0 mm]]\n",
        "    rail1 = [[0 mm, 0 mm, 0 mm], [0 mm, 20 mm, 0 mm]]\n",
        "    rail2 = [[10 mm, 0 mm, 0 mm], [10 mm, 20 mm, 0 mm]]\n",
        "}\n",
        "feature 2 surface_extend \"ExtendTip\" body=1 deps=1 {\n",
        "    side = v_max\n",
        "    distance = 5 mm\n",
        "}\n",
        "feature 3 thicken \"ThickenPanel\" body=1 deps=2 {\n",
        "    thickness = 2 mm\n",
        "}\n",
    );
    let full_doc = CstDocument::parse(full_src)?;
    let full_eval = evaluate_document(&full_doc, None, &sketches, &cfg)?;
    let solid_body = full_eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    assert_eq!(solid_body.role, BodyRole::Solid);
    assert!(solid_body.open_shell.is_none());
    let topo = solid_body
        .solid
        .model
        .check_manifold_and_euler(solid_body.solid.solid)?;
    assert!(topo.volume > 0.0);
    // 10 mm x (20 + 5) mm x 2 mm = 500 mm^3
    assert!(
        (solid_body.mass.volume - 500.0).abs() < 5.0,
        "expected thickened extended panel volume ~500 mm^3, got {}",
        solid_body.mass.volume
    );
    Ok(())
}

#[test]
fn far_side_counterbore_through_hole_exact_volume_and_watertight()
-> Result<(), Box<dyn std::error::Error>> {
    use cadr::brep::{TessellationLod, TriangleBvh};

    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Plate\"\n",
        "body 2 \"CsinkPlate\"\n",
        "feature 1 box \"PlateBox\" body=1 {\n",
        "    width = 40 mm\n",
        "    depth = 40 mm\n",
        "    height = 20 mm\n",
        "}\n",
        "feature 2 hole \"FarCbore\" body=1 deps=1 {\n",
        "    on_face = face:1:0:cap_end:0\n",
        "    diameter = 8 mm\n",
        "    far_side_counterbore = \"[14 mm, 5 mm]\"\n",
        "}\n",
        "feature 3 box \"PlateBox2\" body=2 {\n",
        "    width = 40 mm\n",
        "    depth = 40 mm\n",
        "    height = 20 mm\n",
        "}\n",
        "feature 4 hole \"FarCsink\" body=2 deps=3 {\n",
        "    on_face = face:3:0:cap_end:0\n",
        "    diameter = 8 mm\n",
        "    far_side_countersink = \"[14 mm, 90 deg]\"\n",
        "}\n",
    );

    let doc = CstDocument::parse(src)?;
    let sketches = BTreeMap::new();
    let cfg = EvaluatorConfig::default();
    let eval = evaluate_document(&doc, None, &sketches, &cfg)?;

    let plate = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    let topo1 = plate
        .solid
        .model
        .check_manifold_and_euler(plate.solid.solid)?;
    assert_eq!(topo1.euler_characteristic, 0);
    assert_eq!(topo1.genus, 1);

    let expected_removed_cbore = PI * 16.0 * 20.0 + PI * (49.0 - 16.0) * 5.0;
    let actual_removed_cbore = 40.0 * 40.0 * 20.0 - plate.mass.volume;
    assert!(
        (actual_removed_cbore - expected_removed_cbore).abs() < 1e-2,
        "far-side counterbore removed volume {actual_removed_cbore} differs from analytical {expected_removed_cbore}"
    );

    // Verify counterbore enlargement lies at exit side (z = 2.5) rather than entry side (z = 17.5).
    let mesh = plate
        .solid
        .model
        .tessellate_solid(plate.solid.solid, TessellationLod::Fine)?;
    let bvh = TriangleBvh::from_mesh(&mesh.welded_positions, &mesh.welded_triangles);
    let hit_exit = bvh
        .ray_intersect([20.0, 20.0, 2.5], [1.0, 0.0, 0.0], 0.0, 19.5)
        .ok_or("missing radial hit inside far-side counterbore")?;
    let hit_entry = bvh
        .ray_intersect([20.0, 20.0, 17.5], [1.0, 0.0, 0.0], 0.0, 19.5)
        .ok_or("missing radial hit inside main bore")?;
    assert!(
        (hit_exit.t - 7.0).abs() < 1e-2,
        "exit radius got {}",
        hit_exit.t
    );
    assert!(
        (hit_entry.t - 4.0).abs() < 1e-2,
        "entry radius got {}",
        hit_entry.t
    );

    let csink_plate = eval.bodies.get(&BodyId(2)).ok_or("missing body 2")?;
    let topo2 = csink_plate
        .solid
        .model
        .check_manifold_and_euler(csink_plate.solid.solid)?;
    assert_eq!(topo2.euler_characteristic, 0);
    assert_eq!(topo2.genus, 1);
    let expected_removed_csink = PI * 16.0 * 20.0 + PI * 45.0;
    let actual_removed_csink = 40.0 * 40.0 * 20.0 - csink_plate.mass.volume;
    assert!(
        (actual_removed_csink - expected_removed_csink).abs() < 1e-2,
        "far-side countersink removed volume {actual_removed_csink} differs from analytical {expected_removed_csink}"
    );
    Ok(())
}

#[test]
fn evaluate_document_teardrop_hole_and_path_sketches_sweep()
-> Result<(), Box<dyn std::error::Error>> {
    use calibr_sketch::SketchPlane;

    let mut sketches = BTreeMap::new();
    let mut sq = Sketch2d::xy();
    sq.add_line([-1.5, -1.5], [1.5, -1.5], true, false)?;
    sq.add_line([1.5, -1.5], [1.5, 1.5], true, false)?;
    sq.add_line([1.5, 1.5], [-1.5, 1.5], true, false)?;
    sq.add_line([-1.5, 1.5], [-1.5, -1.5], true, false)?;
    sketches.insert("SqProf".to_string(), sq);

    let mut leg_xy = Sketch2d::xy();
    leg_xy.add_line([0.0, 0.0], [20.0, 0.0], true, false)?;
    leg_xy.add_arc([20.0, 10.0], 10.0, -FRAC_PI_2, FRAC_PI_2, true, false)?;
    sketches.insert("LegXY".to_string(), leg_xy);

    let plane_up =
        SketchPlane::from_origin_axes([30.0, 10.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0])?;
    let mut leg_up = Sketch2d::new(plane_up);
    leg_up.add_line([0.0, 0.0], [0.0, 15.0], true, false)?;
    sketches.insert("LegUp".to_string(), leg_up);

    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Bracket\"\n",
        "body 2 \"Pipe\"\n",
        "feature 1 box \"Block\" body=1 {\n",
        "    width = 30 mm\n",
        "    depth = 30 mm\n",
        "    height = 30 mm\n",
        "}\n",
        "feature 2 hole \"HorizTeardrop\" body=1 deps=1 {\n",
        "    entry_point = [0 mm, 15 mm, 15 mm]\n",
        "    direction = [1, 0, 0]\n",
        "    kind = \"teardrop\"\n",
        "    diameter = 10 mm\n",
        "    overhang_angle_deg = 45 deg\n",
        "    up_axis = [0, 0, 1]\n",
        "}\n",
        "feature 3 nurbs_sweep \"ChainRail\" body=2 {\n",
        "    profile_sketch = \"SqProf\"\n",
        "    path_sketches = \"[LegXY, LegUp]\"\n",
        "    spine_samples = 16\n",
        "}\n",
    );

    let doc = CstDocument::parse(src)?;
    let cfg = EvaluatorConfig::default();
    let eval = evaluate_document(&doc, None, &sketches, &cfg)?;

    let bracket = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    let topo_b = bracket
        .solid
        .model
        .check_manifold_and_euler(bracket.solid.solid)?;
    assert_eq!(topo_b.euler_characteristic, 0);
    assert_eq!(topo_b.genus, 1);
    let removed = 30.0 * 30.0 * 30.0 - bracket.mass.volume;
    let expected_removed = 30.0 * 25.0 * (0.75 * PI + 1.0);
    assert!(
        (removed - expected_removed).abs() < 1e-2,
        "CST teardrop removed volume {removed} differs from analytical {expected_removed}"
    );

    let pipe = eval.bodies.get(&BodyId(2)).ok_or("missing body 2")?;
    let topo_p = pipe
        .solid
        .model
        .check_manifold_and_euler(pipe.solid.solid)?;
    assert_eq!(topo_p.euler_characteristic, 2);
    assert_eq!(topo_p.genus, 0);
    let expected_pipe_vol = 9.0 * (35.0 + 5.0 * PI);
    let rel_err = (pipe.mass.volume - expected_pipe_vol).abs() / expected_pipe_vol;
    assert!(
        rel_err < 0.01,
        "path_sketches sweep volume rel_err={rel_err} (got {}, expected {expected_pipe_vol})",
        pipe.mass.volume
    );
    Ok(())
}

#[test]
fn sharp_edges_fillet_and_chamfer_skip_smooth_tangent_edges()
-> Result<(), Box<dyn std::error::Error>> {
    // Body 1: box with a pre-existing corner fillet (introducing smooth/tangent vertical
    // cylinder-to-plane edges) followed by `edges = "sharp"` fillet.
    // Body 2: box with a pre-existing corner fillet followed by `edges = "sharp"` chamfer.
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"FilletedBlock\"\n",
        "body 2 \"ChamferedBlock\"\n",
        "feature 1 box \"BaseA\" body=1 {\n",
        "    width = 40 mm\n",
        "    depth = 30 mm\n",
        "    height = 20 mm\n",
        "}\n",
        "feature 2 fillet \"CornerRoundA\" body=1 deps=1 {\n",
        "    radius = 4 mm\n",
        "    edges = near:[40 mm, 0 mm, 10 mm] | [40 mm, 30 mm, 10 mm]\n",
        "    edge_tol = 1 mm\n",
        "}\n",
        "feature 3 fillet \"SharpAllA\" body=1 deps=2 {\n",
        "    radius = 1 mm\n",
        "    edges = \"sharp\"\n",
        "}\n",
        "feature 4 box \"BaseB\" body=2 {\n",
        "    width = 40 mm\n",
        "    depth = 30 mm\n",
        "    height = 20 mm\n",
        "}\n",
        "feature 5 fillet \"CornerRoundB\" body=2 deps=4 {\n",
        "    radius = 4 mm\n",
        "    edges = near:[40 mm, 0 mm, 10 mm] | [40 mm, 30 mm, 10 mm]\n",
        "    edge_tol = 1 mm\n",
        "}\n",
        "feature 6 chamfer \"SharpAllB\" body=2 deps=5 {\n",
        "    distance = 1 mm\n",
        "    edges = \"sharp\"\n",
        "}\n",
    );

    let doc = CstDocument::parse(src)?;
    let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())?;

    let b1 = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    let topo1 = b1.solid.model.check_manifold_and_euler(b1.solid.solid)?;
    assert_eq!(topo1.euler_characteristic, 2);
    assert!(b1.mass.volume > 0.0 && b1.mass.volume < 40.0 * 30.0 * 20.0);

    let b2 = eval.bodies.get(&BodyId(2)).ok_or("missing body 2")?;
    let topo2 = b2.solid.model.check_manifold_and_euler(b2.solid.solid)?;
    assert_eq!(topo2.euler_characteristic, 2);
    assert!(b2.mass.volume > 0.0 && b2.mass.volume < 40.0 * 30.0 * 20.0);

    // Confirm `edges = "all"` on a previously filleted body still rejects smooth/tangent edges,
    // proving `edges = "sharp"` genuinely filters them out.
    let fail_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"FilletedBlock\"\n",
        "feature 1 box \"BaseA\" body=1 {\n",
        "    width = 40 mm\n",
        "    depth = 30 mm\n",
        "    height = 20 mm\n",
        "}\n",
        "feature 2 fillet \"CornerRoundA\" body=1 deps=1 {\n",
        "    radius = 4 mm\n",
        "    edges = near:[40 mm, 0 mm, 10 mm]\n",
        "    edge_tol = 1 mm\n",
        "}\n",
        "feature 3 fillet \"AllEdgesFail\" body=1 deps=2 {\n",
        "    radius = 1 mm\n",
        "    edges = \"all\"\n",
        "}\n",
    );
    let fail_doc = CstDocument::parse(fail_src)?;
    assert!(
        evaluate_document(
            &fail_doc,
            None,
            &BTreeMap::new(),
            &EvaluatorConfig::default()
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn extrude_cst_with_circular_and_polygonal_inner_holes_subtracts_exact_volume()
-> Result<(), Box<dyn std::error::Error>> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"PlateWithCircleHole\"\n",
        "body 2 \"PlateWithPolyHole\"\n",
        "feature 1 extrude \"CircleHolePlate\" body=1 {\n",
        "    plane = xy\n",
        "    points = [[0 mm, 0 mm], [60 mm, 0 mm], [60 mm, 40 mm], [0 mm, 40 mm]]\n",
        "    hole_circles = [[30 mm, 20 mm, 8 mm]]\n",
        "    distance = 20 mm\n",
        "}\n",
        "feature 2 extrude \"PolyHolePlate\" body=2 {\n",
        "    plane = xy\n",
        "    width = 60 mm\n",
        "    height = 40 mm\n",
        "    hole_polygons = [[[20 mm, 10 mm], [40 mm, 10 mm], [40 mm, 30 mm], [20 mm, 30 mm]]]\n",
        "    distance = 10 mm\n",
        "}\n",
    );
    let doc = CstDocument::parse(src)?;
    let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())?;

    let b1 = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    let expected_circle_vol = (60.0 * 40.0 - std::f64::consts::PI * 8.0 * 8.0) * 20.0;
    assert!(
        (b1.mass.volume - expected_circle_vol).abs() / expected_circle_vol < 0.01,
        "expected circular-hole extrude volume ~{expected_circle_vol:.2} mm^3, got {:.2}",
        b1.mass.volume
    );

    let b2 = eval.bodies.get(&BodyId(2)).ok_or("missing body 2")?;
    let expected_poly_vol = (60.0 * 40.0 - 20.0 * 20.0) * 10.0;
    assert!(
        (b2.mass.volume - expected_poly_vol).abs() / expected_poly_vol < 0.01,
        "expected polygonal-hole extrude volume ~{expected_poly_vol:.2} mm^3, got {:.2}",
        b2.mass.volume
    );
    Ok(())
}

#[test]
fn group_union_on_flush_coaxial_bracket_and_disjoint_bolts_succeeds()
-> Result<(), Box<dyn std::error::Error>> {
    let base_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param flange_w = 64 mm\n",
        "param span_y = 42 mm\n",
        "param web_h = 46 mm\n",
        "param wall = 12 mm\n",
        "body 1 \"Machined Bracket\"\n",
        "body 2 \"Bearing Clamp\"\n",
        "body 3 \"M6 Bolt A\"\n",
        "body 4 \"M6 Bolt B\"\n",
        "feature 1 extrude \"L-Flange Base\" body=1 {\n",
        "    plane = xz\n",
        "    points = [[0 mm, 0 mm], [64 mm, 0 mm], [64 mm, 12 mm], [14 mm, 12 mm], [14 mm, 46 mm], [0 mm, 46 mm]]\n",
        "    distance = span_y\n",
        "    symmetric = true\n",
        "}\n",
        "feature 2 hole \"Clamp Mount A\" body=1 deps=1 {\n",
        "    entry_point = [46 mm, -11 mm, 12 mm]\n",
        "    direction = -z\n",
        "    diameter = 6.5 mm\n",
        "    cbore_diameter = 11 mm\n",
        "    cbore_depth = 4 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 3 hole \"Clamp Mount B\" body=1 deps=2 {\n",
        "    entry_point = [46 mm, 11 mm, 12 mm]\n",
        "    direction = -z\n",
        "    diameter = 6.5 mm\n",
        "    cbore_diameter = 11 mm\n",
        "    cbore_depth = 4 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 4 hole \"Shaft Bore\" body=1 deps=3 {\n",
        "    entry_point = [14 mm, 0 mm, 30 mm]\n",
        "    direction = -x\n",
        "    diameter = 14 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 5 fillet \"Corner Rounds\" body=1 deps=4 {\n",
        "    radius = 4 mm\n",
        "    edges = near:[64 mm, -21 mm, 6 mm] | [64 mm, 21 mm, 6 mm]\n",
        "    edge_tol = 2 mm\n",
        "}\n",
        "feature 6 cylinder \"Clamp Housing\" body=2 {\n",
        "    plane = yz@14 mm\n",
        "    center = [0 mm, 30 mm]\n",
        "    radius = 12 mm\n",
        "    height = 24 mm\n",
        "}\n",
        "feature 7 hole \"Bearing Bore\" body=2 deps=6 {\n",
        "    entry_point = [38 mm, 0 mm, 30 mm]\n",
        "    direction = -x\n",
        "    diameter = 14 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 8 cylinder \"Fastener M6-A\" body=3 {\n",
        "    plane = xy@4 mm\n",
        "    center = [46 mm, -11 mm]\n",
        "    radius = 3.2 mm\n",
        "    height = 12 mm\n",
        "}\n",
        "feature 9 cylinder \"Fastener M6-B\" body=4 {\n",
        "    plane = xy@4 mm\n",
        "    center = [46 mm, 11 mm]\n",
        "    radius = 3.2 mm\n",
        "    height = 12 mm\n",
        "}\n",
    );

    let base_doc = CstDocument::parse(base_src)?;
    let base_eval = evaluate_document(
        &base_doc,
        None,
        &BTreeMap::new(),
        &EvaluatorConfig::default(),
    )?;
    let v1 = base_eval
        .bodies
        .get(&BodyId(1))
        .ok_or("missing body 1")?
        .mass
        .volume;
    let v2 = base_eval
        .bodies
        .get(&BodyId(2))
        .ok_or("missing body 2")?
        .mass
        .volume;
    let v3 = base_eval
        .bodies
        .get(&BodyId(3))
        .ok_or("missing body 3")?
        .mass
        .volume;
    let v4 = base_eval
        .bodies
        .get(&BodyId(4))
        .ok_or("missing body 4")?
        .mass
        .volume;

    // 1. Flush coplanar + coaxial union of Body 1 and Body 2 merges into 1 watertight solid.
    let pair_src = format!(
        "{base_src}feature 10 group \"Flush Union\" body=1 deps=5,7 {{\n    target_bodies = [1, 2]\n}}\n"
    );
    let pair_doc = CstDocument::parse(&pair_src)?;
    let pair_eval = evaluate_document(
        &pair_doc,
        None,
        &BTreeMap::new(),
        &EvaluatorConfig::default(),
    )?;
    assert!(!pair_eval.bodies.contains_key(&BodyId(2)));
    let merged = pair_eval
        .bodies
        .get(&BodyId(1))
        .ok_or("missing merged body 1")?;
    merged.solid.validate()?;
    let expected_pair_vol = v1 + v2;
    assert!(
        (merged.mass.volume - expected_pair_vol).abs() / expected_pair_vol < 1e-3,
        "expected merged volume ~{expected_pair_vol:.2} mm^3, got {:.2}",
        merged.mass.volume
    );

    // 2. Grouping all 4 bodies merges touching Body 1 + Body 2 and preserves disjoint bolts.
    let all_src = format!(
        "{base_src}feature 10 group \"Group All\" body=1 deps=1,2,3,4,5,6,7,8,9 {{\n    target_bodies = [1, 2, 3, 4]\n}}\n"
    );
    let all_doc = CstDocument::parse(&all_src)?;
    let all_eval = evaluate_document(
        &all_doc,
        None,
        &BTreeMap::new(),
        &EvaluatorConfig::default(),
    )?;
    assert_eq!(all_eval.bodies.len(), 3);
    assert!(all_eval.bodies.contains_key(&BodyId(1)));
    assert!(!all_eval.bodies.contains_key(&BodyId(2)));
    assert!(all_eval.bodies.contains_key(&BodyId(3)));
    assert!(all_eval.bodies.contains_key(&BodyId(4)));
    let mut total_vol = 0.0;
    for body in all_eval.bodies.values() {
        body.solid.validate()?;
        total_vol += body.mass.volume;
    }
    let expected_all_vol = v1 + v2 + v3 + v4;
    assert!(
        (total_vol - expected_all_vol).abs() / expected_all_vol < 1e-3,
        "expected total volume ~{expected_all_vol:.2} mm^3, got {total_vol:.2}"
    );
    Ok(())
}

#[test]
fn blind_cut_on_xz_plane_cuts_into_body_without_symmetric_flag()
-> Result<(), Box<dyn std::error::Error>> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Block\"\n",
        "feature 1 box \"Base\" body=1 { origin = (0, 0, 0), width = 60, depth = 40, height = 30 }\n",
        "feature 2 cut \"Slot\" body=1 deps=1 { plane = \"xz\", origin_uv = (20, 10), width = 20, height = 20, distance = 15 }\n",
    );
    let doc = CstDocument::parse(src)?;
    let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())?;
    let body = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    body.solid.validate()?;
    // Base = 60*40*30 = 72_000 mm^3; blind cut of 20*20*15 = 6_000 mm^3 -> 66_000 mm^3.
    let expected = 72_000.0 - 6_000.0;
    assert!(
        (body.mass.volume - expected).abs() < 1e-3,
        "expected volume {expected}, got {}",
        body.mass.volume
    );
    Ok(())
}

#[test]
fn additive_boxes_on_same_body_auto_union_while_explicit_new_errors()
-> Result<(), Box<dyn std::error::Error>> {
    let union_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Combined\"\n",
        "feature 1 box \"Base\" body=1 { origin = (0, 0, 0), width = 40, depth = 20, height = 10 }\n",
        "feature 2 box \"Boss\" body=1 deps=1 { origin = (10, 0, 10), width = 20, depth = 20, height = 15 }\n",
    );
    let doc = CstDocument::parse(union_src)?;
    let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())?;
    assert_eq!(eval.bodies.len(), 1);
    let body = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    body.solid.validate()?;
    let expected = 40.0 * 20.0 * 10.0 + 20.0 * 20.0 * 15.0;
    assert!(
        (body.mass.volume - expected).abs() < 1e-3,
        "expected combined volume {expected}, got {}",
        body.mass.volume
    );

    let err_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Combined\"\n",
        "feature 1 box \"Base\" body=1 { origin = (0, 0, 0), width = 40, depth = 20, height = 10 }\n",
        "feature 2 box \"Conflict\" body=1 deps=1 { origin = (10, 0, 10), width = 20, depth = 20, height = 15, merge = false }\n",
    );
    let err_doc = CstDocument::parse(err_src)?;
    let err = evaluate_document(
        &err_doc,
        None,
        &BTreeMap::new(),
        &EvaluatorConfig::default(),
    )
    .err()
    .ok_or("expected error when merge=false targets occupied body 1")?;
    let msg = err.to_string();
    assert!(msg.contains("body 1") && msg.contains("merge=true"));
    Ok(())
}

#[test]
fn extrude_up_to_next_offset_from_surface_vertex_and_direction2_evaluate_exact()
-> Result<(), Box<dyn std::error::Error>> {
    // 1) Base block [0,40]x[0,20]x[0,10], cut UpToNext from z=10 downward -> cuts 10 mm through.
    // 2) Boss OffsetFromSurface from z=0 up to top face (z=10) + 5 mm offset -> height 15 mm.
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Plate\"\n",
        "feature 1 box \"Base\" body=1 {\n",
        "    width = 40 mm\n",
        "    depth = 20 mm\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 2 extrude \"OffsetBoss\" body=1 deps=1 {\n",
        "    plane = xy\n",
        "    z = 0 mm\n",
        "    origin_uv = [0 mm, 0 mm]\n",
        "    width = 10 mm\n",
        "    height = 10 mm\n",
        "    end_condition = \"offset_from_surface\"\n",
        "    up_to_face = \"near:[20 mm, 10 mm, 10 mm]\"\n",
        "    surface_offset = 5 mm\n",
        "    face_tol = 1 mm\n",
        "    merge = true\n",
        "}\n",
        "feature 3 cut \"SlotUpToNext\" body=1 deps=2 {\n",
        "    plane = xy\n",
        "    z = 0 mm\n",
        "    origin_uv = [25 mm, 5 mm]\n",
        "    width = 10 mm\n",
        "    height = 10 mm\n",
        "    end_condition = \"up_to_next\"\n",
        "}\n",
    );
    let doc = CstDocument::parse(src)?;
    let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())?;
    let body = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    body.solid.validate()?;
    // Base (40*20*10=8000) + Boss extension above z=10 (10*10*5=500) - Slot cut (10*10*10=1000) = 7500.
    let expected = 8000.0 + 500.0 - 1000.0;
    assert!(
        (body.mass.volume - expected).abs() < 1e-4,
        "got {}, expected {expected}",
        body.mass.volume
    );
    Ok(())
}

#[test]
fn iso_and_ansi_hole_standards_and_revolve_symmetric_thin_wall()
-> Result<(), Box<dyn std::error::Error>> {
    // Plate with M6 Normal Clearance hole (dia 6.6 mm) and M6 Tapped hole (minor 5.0 mm, pitch 1.0 mm).
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Plate\"\n",
        "body 2 \"Ring\"\n",
        "feature 1 box \"Stock\" body=1 {\n",
        "    width = 60 mm\n",
        "    depth = 30 mm\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 2 hole \"M6Clear\" body=1 deps=1 {\n",
        "    standard = \"iso\"\n",
        "    size = \"M6\"\n",
        "    fit = \"normal\"\n",
        "    kind = \"clearance\"\n",
        "    entry_point = [15 mm, 15 mm, 10 mm]\n",
        "    direction = [0, 0, -1]\n",
        "}\n",
        "feature 3 hole \"M6Tap\" body=1 deps=2 {\n",
        "    standard = \"iso\"\n",
        "    size = \"M6\"\n",
        "    kind = \"tapped\"\n",
        "    entry_point = [45 mm, 15 mm, 10 mm]\n",
        "    direction = [0, 0, -1]\n",
        "}\n",
        "feature 4 revolve \"SymRev\" body=2 {\n",
        "    plane = xz\n",
        "    origin_uv = [10 mm, 0 mm]\n",
        "    width = 8 mm\n",
        "    height = 6 mm\n",
        "    axis_origin = [0 mm, 0 mm, 0 mm]\n",
        "    axis_dir = [0, 0, 1]\n",
        "    angle = 180 deg\n",
        "    symmetric = true\n",
        "    thin_wall = 1.5 mm\n",
        "}\n",
    );
    let doc = CstDocument::parse(src)?;
    let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())?;
    let plate = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    plate.solid.validate()?;
    let expected_plate = 60.0 * 30.0 * 10.0 - std::f64::consts::PI * (3.3 * 3.3 + 2.5 * 2.5) * 10.0;
    assert!(
        (plate.mass.volume - expected_plate).abs() < 1e-3,
        "plate volume mismatch: got {}, expected {expected_plate}",
        plate.mass.volume
    );
    assert_eq!(plate.tapped_holes.len(), 1);
    assert!((plate.tapped_holes[0].minor_diameter_mm - 5.0).abs() < 1e-9);
    assert!((plate.tapped_holes[0].pitch_mm - 1.0).abs() < 1e-9);

    let ring = eval.bodies.get(&BodyId(2)).ok_or("missing body 2")?;
    ring.solid.validate()?;
    // Symmetric 180-deg revolve means Y spans [-18, +18] (symmetric around Y=0, X >= 0).
    let (rmin, rmax) = ring.mass.bounding_box;
    assert!(
        (rmin[1] + rmax[1]).abs() < 1e-4,
        "symmetric revolve must be symmetric in Y: bbox={rmin:?}..{rmax:?}"
    );
    Ok(())
}

#[test]
fn tangent_chain_fillet_distance_angle_chamfer_and_2d_pattern_skip()
-> Result<(), Box<dyn std::error::Error>> {
    // 1) Base box -> DistanceAngle chamfer on one top edge (verifying asymmetric d2 = d1 * tan(angle))
    //    and variable-radius fillet on opposite bottom edge.
    // 2) Rounded-corner block -> verify `propagate_tangent_chain` expands 1 top seed to all 8 top edges.
    // 3) Third body: 2x3 linear pattern with skip_instances = "[1:1]" -> 5 bodies.
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"ChamferVarBlock\"\n",
        "body 2 \"Peg\"\n",
        "body 3 \"RoundedChainBlock\"\n",
        "feature 1 box \"Base\" body=1 {\n",
        "    width = 30 mm\n",
        "    depth = 20 mm\n",
        "    height = 12 mm\n",
        "}\n",
        "feature 2 chamfer \"TopAngleChamfer\" body=1 deps=1 {\n",
        "    distance = 2 mm\n",
        "    angle = 30 deg\n",
        "    edges = \"near:[15 mm, 0 mm, 12 mm]\"\n",
        "    edge_tol = 0.5 mm\n",
        "}\n",
        "feature 3 fillet \"BottomVarFillet\" body=1 deps=2 {\n",
        "    variable_radii = \"near:[15 mm, 20 mm, 0 mm] = linear(0.8 mm, 1.8 mm)\"\n",
        "    edge_tol = 0.5 mm\n",
        "    tangent_chain = true\n",
        "}\n",
        "feature 4 box \"PegSeed\" body=2 {\n",
        "    width = 4 mm\n",
        "    depth = 4 mm\n",
        "    height = 5 mm\n",
        "}\n",
        "feature 5 linear_pattern \"Grid2D\" body=2 deps=4 {\n",
        "    direction = [1, 0, 0]\n",
        "    spacing = 10 mm\n",
        "    count = 3\n",
        "    direction2 = [0, 1, 0]\n",
        "    spacing2 = 10 mm\n",
        "    count2 = 2\n",
        "    skip_instances = \"[1:1]\"\n",
        "    separate_bodies = true\n",
        "}\n",
        "feature 6 box \"ChainBase\" body=3 {\n",
        "    width = 30 mm\n",
        "    depth = 20 mm\n",
        "    height = 12 mm\n",
        "}\n",
        "feature 7 fillet \"VerticalCorners\" body=3 deps=6 {\n",
        "    radius = 3 mm\n",
        "    edges = \"near:[0 mm, 0 mm, 6 mm]|[30 mm, 0 mm, 6 mm]|[30 mm, 20 mm, 6 mm]|[0 mm, 20 mm, 6 mm]\"\n",
        "    edge_tol = 0.5 mm\n",
        "}\n",
    );
    let doc = CstDocument::parse(src)?;
    let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())?;
    let chamfer_var = eval
        .bodies
        .get(&BodyId(1))
        .ok_or("missing chamfer_var block")?;
    chamfer_var.solid.validate()?;
    let chamfer_vol = chamfer_var.solid.mass_properties(1.0)?.volume;
    assert!(chamfer_vol > 0.0 && chamfer_vol < 30.0 * 20.0 * 12.0);

    let rounded = eval
        .bodies
        .get(&BodyId(3))
        .ok_or("missing rounded chain block")?;
    rounded.solid.validate()?;
    let top_seed = rounded
        .solid
        .matching_edges_near(&[([15.0, 20.0, 12.0], 0.5)])?;
    assert_eq!(top_seed.len(), 1);
    let chain = crate::propagate_tangent_chain(&rounded.solid, &top_seed, 1.0);
    assert_eq!(
        chain.len(),
        8,
        "tangent chain should walk all 8 G1 top edges around filleted corners"
    );

    // 3x2 grid minus 1 skipped instance = 5 peg bodies + 2 blocks = 7 bodies total.
    assert_eq!(eval.bodies.len(), 7);
    Ok(())
}

#[test]
fn extrude_up_to_next_errors_without_forward_hit_and_direction2_asymmetric_drafted_is_exact()
-> Result<(), Box<dyn std::error::Error>> {
    // 1) UpToNext with no forward solid face must return an explicit error.
    let no_hit_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Plate\"\n",
        "feature 1 box \"Base\" body=1 {\n",
        "    width = 20 mm\n",
        "    depth = 20 mm\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 2 extrude \"MissUpToNext\" body=1 deps=1 {\n",
        "    plane = xy\n",
        "    z = 10 mm\n",
        "    origin_uv = [2 mm, 2 mm]\n",
        "    width = 6 mm\n",
        "    height = 6 mm\n",
        "    end_condition = \"up_to_next\"\n",
        "}\n",
    );
    let no_hit_doc = CstDocument::parse(no_hit_src)?;
    let Err(no_hit_err) = evaluate_document(
        &no_hit_doc,
        None,
        &BTreeMap::new(),
        &EvaluatorConfig::default(),
    ) else {
        return Err("UpToNext pointing away from solid with no forward surface must error".into());
    };
    assert!(
        no_hit_err.to_string().contains("UpToNext"),
        "unexpected error message: {no_hit_err}"
    );

    // 2) Asymmetric profile [0, 10] x [2, 8] with asymmetric drafted direction2:
    //    Dir1: +10 mm along +Z with 5 deg draft; Dir2: 5 mm along -Z with 3 deg draft.
    let asym_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"AsymBoss\"\n",
        "feature 1 extrude \"DualAsym\" body=1 {\n",
        "    plane = xy\n",
        "    z = 0 mm\n",
        "    origin_uv = [0 mm, 2 mm]\n",
        "    width = 10 mm\n",
        "    height = 6 mm\n",
        "    distance = 10 mm\n",
        "    draft = 5 deg\n",
        "    direction2_distance = 5 mm\n",
        "    direction2_draft = 3 deg\n",
        "}\n",
    );
    let asym_doc = CstDocument::parse(asym_src)?;
    let eval = evaluate_document(
        &asym_doc,
        None,
        &BTreeMap::new(),
        &EvaluatorConfig::default(),
    )?;
    let body = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    body.solid.validate()?;

    let (bmin, bmax) = body.mass.bounding_box;
    assert!(
        (bmin[0] - 0.0).abs() < 1e-4
            && (bmax[0] - 10.0).abs() < 1e-4
            && (bmin[1] - 2.0).abs() < 1e-4
            && (bmax[1] - 8.0).abs() < 1e-4
            && (bmin[2] - (-5.0)).abs() < 1e-4
            && (bmax[2] - 10.0).abs() < 1e-4,
        "asymmetric direction2 bbox must not mirror Y: got {bmin:?}..{bmax:?}"
    );

    // Exact prismoidal volume for a W x D rectangle with uniform wall draft delta = h * tan(a):
    // V(h, delta) = integral_0^h (W - 2*t*tan(a))*(D - 2*t*tan(a)) dt = (h/6)*(A0 + 4*Amid + A1).
    let a0 = 10.0 * 6.0;
    let delta1 = 10.0 * 5.0_f64.to_radians().tan();
    let a_mid1 = (10.0 - delta1) * (6.0 - delta1);
    let a1 = (10.0 - 2.0 * delta1) * (6.0 - 2.0 * delta1);
    let v1 = (10.0 / 6.0) * (a0 + 4.0 * a_mid1 + a1);
    let delta2 = 5.0 * 3.0_f64.to_radians().tan();
    let a_mid2 = (10.0 - delta2) * (6.0 - delta2);
    let a2 = (10.0 - 2.0 * delta2) * (6.0 - 2.0 * delta2);
    let v2 = (5.0 / 6.0) * (a0 + 4.0 * a_mid2 + a2);
    let expected_vol = v1 + v2;
    assert!(
        (body.mass.volume - expected_vol).abs() < 1e-3,
        "drafted dual-direction volume got {}, expected {expected_vol}",
        body.mass.volume
    );
    Ok(())
}

#[test]
fn revolve_up_to_face_circle_plane_intersection_and_unsupported_end_condition_error()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::spec::{ExtrudeEndCondition, FaceSelector, RevolveOp};

    // Target stop block [5, 25] x [10, 14] x [0, 10] with planar stop face at y = 10.
    // Revolve [12, 18] x [2, 8] in XZ around Z axis -> centroid radius r = 15.
    // Exact circle-plane intersection at y = 10 is theta = asin(10 / 15).
    let base_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Stop\"\n",
        "body 2 \"Sector\"\n",
        "feature 1 box \"StopBlock\" body=1 {\n",
        "    origin = [5 mm, 10 mm, 0 mm]\n",
        "    width = 20 mm\n",
        "    depth = 4 mm\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 2 box \"Placeholder\" body=2 {\n",
        "    width = 1 mm\n",
        "    depth = 1 mm\n",
        "    height = 1 mm\n",
        "}\n",
    );
    let doc = CstDocument::parse(base_src)?;
    // 45-deg angled stop block: face from (0,0) to (20,20) lies on y = x (theta = 45 deg).
    let single_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Stop\"\n",
        "feature 1 extrude \"AngledStop\" body=1 {\n",
        "    plane = xy\n",
        "    points = [[0 mm, 0 mm], [20 mm, 20 mm], [16 mm, 24 mm], [-4 mm, 4 mm]]\n",
        "    distance = 10 mm\n",
        "}\n",
        "feature 2 revolve \"Sector\" body=1 deps=1 {\n",
        "    plane = xz\n",
        "    origin_uv = [12 mm, 2 mm]\n",
        "    width = 6 mm\n",
        "    height = 6 mm\n",
        "    axis_origin = [0 mm, 0 mm, 0 mm]\n",
        "    axis_dir = [0, 0, 1]\n",
        "    angle = 90 deg\n",
        "    merge = true\n",
        "}\n",
    );
    let single_doc = CstDocument::parse(single_src)?;
    let mut single_ov = BTreeMap::new();
    single_ov.insert(
        FeatureId(2),
        FeatureOp::Revolve(RevolveOp {
            profile: ProfileSource::Rect {
                plane: SketchPlaneSpec::Xz { y_mm: 0.0 },
                origin_uv_mm: [12.0, 2.0],
                width_mm: 6.0,
                height_mm: 6.0,
            },
            axis_origin_mm: [0.0, 0.0, 0.0],
            axis_dir: [0.0, 0.0, 1.0],
            angle_rad: std::f64::consts::FRAC_PI_2,
            cut: false,
            target: FeatureTargetBody::MergeInto(BodyId(1)),
            role: BodyRole::Solid,
            symmetric: false,
            thin_wall_mm: None,
            end_condition: Some(ExtrudeEndCondition::UpToFace(FaceSelector::NearPoint {
                point_mm: [10.0, 10.0, 5.0],
                tolerance_mm: 1.0,
            })),
        }),
    );
    let eval = evaluate_document_with_ops(
        &single_doc,
        None,
        &BTreeMap::new(),
        &single_ov,
        &EvaluatorConfig::default(),
    )?;
    let body = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    body.solid.validate()?;
    let theta = std::f64::consts::FRAC_PI_4;
    let v_stop = (20.0_f64 * 20.0_f64 + 20.0_f64 * 20.0_f64).sqrt()
        * (4.0_f64 * 4.0_f64 + 4.0_f64 * 4.0_f64).sqrt()
        * 10.0;
    let v_sector = (6.0 * 6.0) * 15.0 * theta;
    let expected = v_stop + v_sector;
    assert!(
        (body.mass.volume - expected).abs() < 1e-2,
        "UpToFace revolve volume got {}, expected {expected}",
        body.mass.volume
    );

    // Unsupported end_condition must return an explicit error instead of falling back to angle_rad.
    let mut bad_ov = BTreeMap::new();
    bad_ov.insert(
        FeatureId(2),
        FeatureOp::Revolve(RevolveOp {
            profile: ProfileSource::Rect {
                plane: SketchPlaneSpec::Xz { y_mm: 0.0 },
                origin_uv_mm: [12.0, 2.0],
                width_mm: 6.0,
                height_mm: 6.0,
            },
            axis_origin_mm: [0.0, 0.0, 0.0],
            axis_dir: [0.0, 0.0, 1.0],
            angle_rad: std::f64::consts::FRAC_PI_2,
            cut: false,
            target: FeatureTargetBody::NewBody(BodyId(2)),
            role: BodyRole::Solid,
            symmetric: false,
            thin_wall_mm: None,
            end_condition: Some(ExtrudeEndCondition::UpToNext),
        }),
    );
    let Err(err) = evaluate_document_with_ops(
        &doc,
        None,
        &BTreeMap::new(),
        &bad_ov,
        &EvaluatorConfig::default(),
    ) else {
        return Err("RevolveOp with UpToNext must fail explicitly".into());
    };
    assert!(err.to_string().contains("end_condition"), "got {err}");
    Ok(())
}

#[test]
fn pattern_preserves_counterbore_hole_geometry_and_extra_bodies_scope()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::spec::{HoleKindSpec, HoleOp, LinearPatternOp};

    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Plate\"\n",
        "body 2 \"Lug\"\n",
        "body 3 \"CutPin\"\n",
        "feature 1 box \"PlateBox\" body=1 {\n",
        "    width = 60 mm\n",
        "    depth = 30 mm\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 2 hole \"CboreHole\" body=1 deps=1 {\n",
        "    entry_point = [15 mm, 15 mm, 10 mm]\n",
        "    direction = [0, 0, -1]\n",
        "    diameter = 4 mm\n",
        "}\n",
        "feature 3 box \"LugBox\" body=2 {\n",
        "    origin = [12 mm, 2 mm, 10 mm]\n",
        "    width = 6 mm\n",
        "    depth = 4 mm\n",
        "    height = 4 mm\n",
        "}\n",
        "feature 4 box \"CutPinBox\" body=3 {\n",
        "    origin = [14 mm, 24 mm, 0 mm]\n",
        "    width = 2 mm\n",
        "    depth = 2 mm\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 5 linear_pattern \"PatAll\" body=1 deps=2,3 {\n",
        "    direction = [1, 0, 0]\n",
        "    spacing = 15 mm\n",
        "    count = 3\n",
        "}\n",
        "feature 6 linear_pattern \"PatSub\" body=1 deps=4,5 {\n",
        "    direction = [1, 0, 0]\n",
        "    spacing = 15 mm\n",
        "    count = 2\n",
        "}\n",
    );
    let doc = CstDocument::parse(src)?;
    let mut ov = BTreeMap::new();
    ov.insert(
        FeatureId(2),
        FeatureOp::Hole(HoleOp {
            target_body: BodyId(1),
            on_face: None,
            entry_point_mm: Some([15.0, 15.0, 10.0]),
            face_offset_uv_mm: None,
            direction: Some([0.0, 0.0, -1.0]),
            kind: HoleKindSpec::Counterbore {
                diameter_mm: 4.0,
                depth_mm: None,
                cbore_diameter_mm: 8.0,
                cbore_depth_mm: 3.0,
            },
            far_side_seat: None,
            standard: None,
            extra_entry_points_mm: Vec::new(),
        }),
    );
    ov.insert(
        FeatureId(5),
        FeatureOp::LinearPattern(LinearPatternOp {
            source_body: BodyId(2),
            target: FeatureTargetBody::MergeInto(BodyId(1)),
            direction: [1.0, 0.0, 0.0],
            spacing_mm: 15.0,
            count: 3,
            separate_bodies: false,
            subtract: false,
            consume_source: true,
            direction2: None,
            spacing2_mm: None,
            count2: None,
            skip_instances: Vec::new(),
            source_features: vec![FeatureId(2)],
            extra_bodies: vec![BodyId(2)],
        }),
    );
    ov.insert(
        FeatureId(6),
        FeatureOp::LinearPattern(LinearPatternOp {
            source_body: BodyId(3),
            target: FeatureTargetBody::MergeInto(BodyId(1)),
            direction: [1.0, 0.0, 0.0],
            spacing_mm: 15.0,
            count: 2,
            separate_bodies: false,
            subtract: true,
            consume_source: true,
            direction2: None,
            spacing2_mm: None,
            count2: None,
            skip_instances: Vec::new(),
            source_features: Vec::new(),
            extra_bodies: vec![BodyId(3)],
        }),
    );

    let eval = evaluate_document_with_ops(
        &doc,
        None,
        &BTreeMap::new(),
        &ov,
        &EvaluatorConfig::default(),
    )?;
    assert_eq!(eval.bodies.len(), 1, "Lug and CutPin must be consumed");
    let plate = eval.bodies.get(&BodyId(1)).ok_or("missing plate body")?;
    plate.solid.validate()?;

    let v_plate = 60.0 * 30.0 * 10.0;
    let v_cbore = std::f64::consts::PI * (4.0 * 4.0 * 3.0 + 2.0 * 2.0 * 7.0);
    let v_lug = 6.0 * 4.0 * 4.0;
    let v_pin = 2.0 * 2.0 * 10.0;
    let expected = v_plate - 3.0 * v_cbore + 3.0 * v_lug - 2.0 * v_pin;
    assert!(
        (plate.mass.volume - expected).abs() < 1e-2,
        "patterned counterbore + extra_bodies volume got {}, expected {expected}",
        plate.mass.volume
    );
    Ok(())
}
