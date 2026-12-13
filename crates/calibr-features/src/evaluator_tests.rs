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
