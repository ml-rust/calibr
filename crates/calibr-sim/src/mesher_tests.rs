//! Unit tests for mesher recovery predicates and divergence detection.

use std::collections::BTreeSet;

use super::{is_face_locked, is_obtuse_tri_edges, should_abort_face_recovery_divergence};

#[test]
fn face_recovery_divergence_guard_allows_small_clusters_and_aborts_blowup() {
    assert!(!should_abort_face_recovery_divergence(3, 8));
    assert!(!should_abort_face_recovery_divergence(8, 8));
    assert!(!should_abort_face_recovery_divergence(16, 8));
    assert!(!should_abort_face_recovery_divergence(8, 32));
    assert!(!should_abort_face_recovery_divergence(16, 32));

    assert!(!should_abort_face_recovery_divergence(3, 33));
    assert!(!should_abort_face_recovery_divergence(7, 33));
    assert!(!should_abort_face_recovery_divergence(7, 100));

    assert!(should_abort_face_recovery_divergence(8, 33));
    assert!(should_abort_face_recovery_divergence(8, 100));
    assert!(should_abort_face_recovery_divergence(12, 64));
}

#[test]
fn obtuse_tri_edges_and_exempt_edge_lock_predicates() {
    // Obtuse sliver triangle (edge lengths ~0.7218, 0.3816, 0.3545): a^2 > b^2 + c^2
    let obtuse = [
        (0, 1, 0.7218_f64.powi(2)),
        (1, 2, 0.3816_f64.powi(2)),
        (0, 2, 0.3545_f64.powi(2)),
    ];
    assert!(is_obtuse_tri_edges(obtuse));

    // Right triangle (3-4-5): a^2 == b^2 + c^2
    let right = [(0, 1, 25.0), (1, 2, 16.0), (0, 2, 9.0)];
    assert!(!is_obtuse_tri_edges(right));

    // Acute equilateral triangle: a^2 < b^2 + c^2
    let acute = [(0, 1, 1.0), (1, 2, 1.0), (0, 2, 1.0)];
    assert!(!is_obtuse_tri_edges(acute));

    let mut locked = BTreeSet::new();
    locked.insert([1, 2, 3]);
    locked.insert([1, 2, 4]);
    locked.insert([1, 3, 5]);
    locked.insert([2, 4, 6]);

    // Without exemption, all faces in `locked` are locked; unlisted faces are not.
    assert!(is_face_locked([1, 2, 3], Some(&locked), None));
    assert!(!is_face_locked([7, 8, 9], Some(&locked), None));
    assert!(!is_face_locked([1, 2, 3], None, Some((1, 2))));

    // Exempting edge (1, 2) unlocks only faces containing both 1 and 2.
    assert!(!is_face_locked([1, 2, 3], Some(&locked), Some((1, 2))));
    assert!(!is_face_locked([1, 2, 4], Some(&locked), Some((1, 2))));
    assert!(is_face_locked([1, 3, 5], Some(&locked), Some((1, 2))));
    assert!(is_face_locked([2, 4, 6], Some(&locked), Some((1, 2))));
}

#[test]
fn mesh_sizing_field_lipschitz_and_rect_patch_imprint_provenance()
-> Result<(), Box<dyn std::error::Error>> {
    use cadr::brep::BrepModel;

    use super::{
        ElementOrder, LocalizedRegionSpec, MeshControlSpec, MeshSizingField,
        generate_tet_mesh_from_solid, generate_tet_mesh_with_controls,
    };

    let mut model = BrepModel::new();
    let solid = model.make_box([0.0, 0.0, 0.0], [80.0, 40.0, 10.0])?;
    let base_mesh = generate_tet_mesh_from_solid(&model, solid, 20.0, ElementOrder::Tet4)?;

    // Every B-Rep face, edge, and vertex must have valid provenance.
    assert_eq!(base_mesh.boundary_face_tris.len(), 6);
    assert_eq!(base_mesh.boundary_edge_nodes.len(), 12);
    assert_eq!(base_mesh.boundary_edge_segs.len(), 12);
    assert_eq!(base_mesh.vertex_nodes.len(), 8);
    for (&fid, tris) in &base_mesh.boundary_face_tris {
        assert!(!tris.is_empty());
        assert_eq!(base_mesh.boundary_triangles_for_face(fid), *tris);
    }

    let top_face = base_mesh
        .boundary_face_tris
        .iter()
        .find_map(|(&fid, tris)| {
            tris.iter()
                .flatten()
                .all(|&ni| (base_mesh.nodes[ni][2] - 10.0).abs() < 1e-4)
                .then_some(fid)
        })
        .ok_or("missing top face")?;

    let rect = LocalizedRegionSpec::RectPatch {
        face: top_face,
        center_mm: [40.0, 20.0, 10.0],
        width_mm: 12.0,
        height_mm: 8.0,
        tangent_u: [1.0, 0.0, 0.0],
    };
    let ctrl = MeshControlSpec::sphere([40.0, 20.0, 10.0], 6.0, 1.0);
    let sizing = MeshSizingField::from_regions_and_controls(
        &model,
        20.0,
        std::slice::from_ref(&rect),
        std::slice::from_ref(&ctrl),
    )?;
    // Verify Lipschitz bound |h(x) - h(y)| <= 0.35 * ||x - y|| + eps.
    let p_a: [f64; 3] = [40.0, 20.0, 10.0];
    let p_b: [f64; 3] = [55.0, 25.0, 10.0];
    let dist = ((p_b[0] - p_a[0]).powi(2) + (p_b[1] - p_a[1]).powi(2)).sqrt();
    assert!((sizing.h(p_b) - sizing.h(p_a)).abs() <= 0.35 * dist + 1e-9);

    let (imprinted_mesh, imprint) = generate_tet_mesh_with_controls(
        &model,
        solid,
        20.0,
        ElementOrder::Tet10Straight,
        &[rect],
        &[ctrl],
    )?;
    assert!(imprinted_mesh.quality_report().is_valid);
    assert_eq!(imprint.region_used_brep_imprint.get(&0), Some(&true));
    assert!(!imprint.region_tris[&0].is_empty());
    assert!(imprint.region_nodes[&0].len() >= 30);
    Ok(())
}

#[test]
fn curved_cylinder_rect_patch_fallback_stays_watertight() -> Result<(), Box<dyn std::error::Error>>
{
    use crate::mesher::{
        ElementOrder, LocalizedRegionSpec, generate_tet_mesh_from_solid,
        generate_tet_mesh_with_controls,
    };
    use cadr::brep::{BrepModel, Surface};

    let mut model = BrepModel::new();
    let solid = model.make_cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 20.0, 40.0)?;
    let base = generate_tet_mesh_from_solid(&model, solid, 10.0, ElementOrder::Tet10Curved)?;
    let cyl_face = model
        .faces
        .iter()
        .find_map(|(fid, f)| matches!(f.surface, Surface::Cylinder { .. }).then_some(fid))
        .ok_or("missing cylinder face")?;
    let _ = base;
    let rect = LocalizedRegionSpec::RectPatch {
        face: cyl_face,
        center_mm: [20.0, 0.0, 20.0],
        width_mm: 8.0,
        height_mm: 8.0,
        tangent_u: [0.0, 0.0, 1.0],
    };
    let (mesh, imprint) = generate_tet_mesh_with_controls(
        &model,
        solid,
        10.0,
        ElementOrder::Tet10Curved,
        &[rect],
        &[],
    )?;
    assert!(mesh.quality_report().is_valid);
    assert_eq!(imprint.region_used_brep_imprint.get(&0), Some(&false));
    assert!(!imprint.region_tris[&0].is_empty());
    assert!(!imprint.region_nodes[&0].is_empty());
    Ok(())
}

#[test]
fn quality_report_rejects_mm_to_m_zero_volume_flat_cap() {
    use std::collections::BTreeMap;

    use super::{ElementOrder, TetMesh};

    let mut z_lo = 1000.0_f64;
    while z_lo * 1e-3 != z_lo.next_up() * 1e-3 {
        z_lo = z_lo.next_up();
    }
    let z_hi = z_lo.next_up();
    assert!(z_hi > z_lo);
    assert_eq!(z_hi * 1e-3, z_lo * 1e-3);

    let mesh = TetMesh {
        nodes: vec![
            [0.0, 0.0, z_hi],
            [10.0, 0.0, z_hi],
            [0.0, 10.0, z_hi],
            [2.0, 2.0, z_lo],
        ],
        elements: vec![vec![0, 2, 1, 3]],
        order: ElementOrder::Tet4,
        boundary_face_nodes: BTreeMap::new(),
        boundary_face_tris: BTreeMap::new(),
        boundary_edge_nodes: BTreeMap::new(),
        boundary_edge_segs: BTreeMap::new(),
        vertex_nodes: BTreeMap::new(),
        named_sets: BTreeMap::new(),
    };

    let report = mesh.quality_report();
    assert!(!report.is_valid);
    assert_eq!(report.inverted_elements, 1);
    assert!(report.min_volume_mm3 <= 0.0);
}

#[test]
fn coarse_thin_l_bracket_and_sheet_sweep_zero_flat_caps() -> Result<(), Box<dyn std::error::Error>>
{
    use cadr::brep::{
        BrepModel, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, ProfileSegment2d,
        extrude_profile,
    };

    use super::{ElementOrder, generate_tet_mesh_from_solid};

    // L-bracket matching thin 12 mm flange & 14 mm web across coarse edge sizes 14..25 mm.
    let pts_2d = [
        [0.0, 0.0],
        [64.0, 0.0],
        [64.0, 12.0],
        [14.0, 12.0],
        [14.0, 46.0],
        [0.0, 46.0],
    ];
    let segs: Vec<ProfileSegment2d> = (0..pts_2d.len())
        .map(|i| ProfileSegment2d::Line {
            start: pts_2d[i],
            end: pts_2d[(i + 1) % pts_2d.len()],
        })
        .collect();
    let outer = ProfileLoop2d::from_segments(segs)?;
    let profile = Profile2d::new(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        outer,
        vec![],
    )?;
    let mut model = BrepModel::new();
    let (solid, _) = extrude_profile(
        &mut model,
        &profile,
        ExtrudeConfig::new(42.0, true, OriginFeature::new(1, 0)),
    )?;

    for edge_mm in [10.0, 14.0, 16.0, 20.0, 25.0] {
        let mesh = generate_tet_mesh_from_solid(&model, solid, edge_mm, ElementOrder::Tet4)?;
        let rep = mesh.quality_report();
        assert!(
            rep.is_valid,
            "L-bracket mesh invalid at edge={edge_mm}mm: {rep:?}"
        );
        assert_eq!(rep.inverted_elements, 0);
        assert!(rep.min_volume_mm3 > 0.0);
        assert!(rep.min_gauss_det_j > 0.0);
        assert!(
            rep.min_scaled_jacobian > 1e-4,
            "flat cap or sliver at edge={edge_mm}mm: min_sj={}",
            rep.min_scaled_jacobian
        );
    }
    Ok(())
}

#[test]
fn klincsek_5_to_6_edge_removal_eliminates_sliver() -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::BTreeMap;

    use cadr::brep::{BrepModel, FaceId};

    use super::{Delaunay3d, make_positive_tet, tet_det4};

    let mut model = BrepModel::new();
    let _box_s = model.make_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;
    let fids: Vec<FaceId> = model.faces.iter().map(|(fid, _)| fid).collect();
    let (f0, f1) = (fids[0], fids[1]);

    // Pentagonal bipyramid with interior edge (a, b) close to (v0, v1), making [a, b, v0, v1] a sliver.
    let pts = vec![
        [1.72, 0.75, 2.0],  // 0: a
        [1.72, 0.75, -2.0], // 1: b
        [2.0, 0.0, 0.0],    // 2: v0
        [1.5, 1.5, 0.0],    // 3: v1
        [-1.5, 2.0, 0.0],   // 4: v2
        [-2.0, -1.5, 0.0],  // 5: v3
        [1.5, -1.5, 0.0],   // 6: v4
    ];
    let surf_tris = vec![
        ([0, 3, 2], f0),
        ([0, 4, 3], f0),
        ([0, 5, 4], f0),
        ([0, 6, 5], f0),
        ([0, 2, 6], f0),
        ([1, 2, 3], f1),
        ([1, 3, 4], f1),
        ([1, 4, 5], f1),
        ([1, 5, 6], f1),
        ([1, 6, 2], f1),
    ];
    let mut del = Delaunay3d::new(pts.clone(), &surf_tris, BTreeMap::new())?;
    for v in 0..pts.len() {
        del.insert_point(v)?;
    }

    // Force exact 5-tet ring around (0, 1) if Bowyer-Watson chose another triangulation.
    let int_tets: Vec<usize> = (0..del.tets.len())
        .filter(|&ti| del.is_valid_mesh_tet(ti) && del.classify_interior_tets()[ti])
        .collect();
    let ring = [2usize, 3, 4, 5, 6];
    let mut five_ring = Vec::new();
    for i in 0..5 {
        let cand = make_positive_tet(&del.pts, [0, 1, ring[i], ring[(i + 1) % 5]])?
            .ok_or("degenerate 5-ring tet")?;
        assert!(
            tet_det4(
                del.pts[cand[0]],
                del.pts[cand[1]],
                del.pts[cand[2]],
                del.pts[cand[3]]
            ) > 0.0
        );
        five_ring.push(cand);
    }
    let _ = del.replace_cavity(&int_tets, &five_ring)?;

    let before_min_sj = (0..del.tets.len())
        .filter(|&ti| del.is_valid_mesh_tet(ti))
        .map(|ti| del.tet_sj(ti))
        .fold(f64::INFINITY, f64::min);
    assert!(
        before_min_sj < 0.05,
        "expected sliver < 0.05, got {before_min_sj}"
    );

    del.optimize_mesh_quality(&model, false)?;

    let after_min_sj = (0..del.tets.len())
        .filter(|&ti| del.is_valid_mesh_tet(ti))
        .filter(|&ti| del.classify_interior_tets()[ti])
        .map(|ti| del.tet_sj(ti))
        .fold(f64::INFINITY, f64::min);
    assert!(
        after_min_sj > 0.15,
        "Klincsek 5-to-6 + smoothing should elevate min_sj > 0.15 (before={before_min_sj}, after={after_min_sj})"
    );
    Ok(())
}

#[test]
fn smart_vertex_smoothing_improves_sliver_star() -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::BTreeMap;

    use cadr::brep::{BrepModel, FaceId};

    use super::Delaunay3d;

    let mut model = BrepModel::new();
    let _box_s = model.make_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;
    let fids: Vec<FaceId> = model.faces.iter().map(|(fid, _)| fid).collect();
    let (f0, f1) = (fids[0], fids[1]);

    // Octahedron with interior center vertex pushed nearly flat against the bottom cap.
    let pts = vec![
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -0.99], // center nearly coplanar with bottom faces
    ];
    let surf_tris = vec![
        ([0, 1, 4], f0),
        ([1, 2, 4], f0),
        ([2, 3, 4], f0),
        ([3, 0, 4], f0),
        ([1, 0, 5], f1),
        ([2, 1, 5], f1),
        ([3, 2, 5], f1),
        ([0, 3, 5], f1),
    ];
    let mut del = Delaunay3d::new(pts.clone(), &surf_tris, BTreeMap::new())?;
    for v in 0..pts.len() {
        del.insert_point(v)?;
    }
    let before_min_sj = {
        let interior = del.classify_interior_tets();
        (0..del.tets.len())
            .filter(|&ti| interior[ti] && del.is_valid_mesh_tet(ti))
            .map(|ti| del.tet_sj(ti))
            .fold(f64::INFINITY, f64::min)
    };
    assert!(before_min_sj < 0.05);

    del.optimize_mesh_quality(&model, false)?;

    let after_min_sj = {
        let interior = del.classify_interior_tets();
        (0..del.tets.len())
            .filter(|&ti| interior[ti] && del.is_valid_mesh_tet(ti))
            .map(|ti| del.tet_sj(ti))
            .fold(f64::INFINITY, f64::min)
    };
    assert!(
        after_min_sj > 0.25,
        "smoothing must move interior center away from bottom cap (before={before_min_sj}, after={after_min_sj})"
    );
    Ok(())
}

#[test]
fn boundary_cap_interior_lift_eliminates_locked_seam_flat_cap()
-> Result<(), Box<dyn std::error::Error>> {
    use std::collections::BTreeMap;

    use cadr::brep::{BrepModel, EdgeId, FaceId};

    use super::{Delaunay3d, quality::tet_vol_m3};

    let mut model = BrepModel::new();
    let _box_s = model.make_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;
    let fids: Vec<FaceId> = model.faces.iter().map(|(fid, _)| fid).collect();
    let eids: Vec<EdgeId> = model.edges.iter().map(|(eid, _)| eid).collect();

    // Box [0,10]^3 whose top face is split into two FaceIds along a locked EdgeId seam with a
    // 1e-13 mm z-perturbation at (5, 10, 10), creating a flat cap across 4 boundary vertices
    // that neither peeling nor vertex smoothing can touch.
    let z_pert = 10.0 - 1e-13;
    let pts = vec![
        [0.0, 0.0, 0.0],     // 0
        [10.0, 0.0, 0.0],    // 1
        [10.0, 10.0, 0.0],   // 2
        [0.0, 10.0, 0.0],    // 3
        [0.0, 0.0, 10.0],    // 4
        [10.0, 0.0, 10.0],   // 5
        [10.0, 10.0, 10.0],  // 6
        [0.0, 10.0, 10.0],   // 7
        [5.0, 0.0, 10.0],    // 8: top-front mid
        [5.0, 10.0, z_pert], // 9: top-back mid (perturbed)
    ];
    let surf_tris = vec![
        // Bottom z=0
        ([0, 2, 1], fids[0]),
        ([0, 3, 2], fids[0]),
        // Sides
        ([0, 1, 8], fids[1]),
        ([0, 8, 4], fids[1]),
        ([1, 5, 8], fids[1]),
        ([1, 2, 6], fids[2]),
        ([1, 6, 5], fids[2]),
        ([2, 3, 9], fids[3]),
        ([2, 9, 6], fids[3]),
        ([3, 7, 9], fids[3]),
        ([3, 0, 4], fids[4]),
        ([3, 4, 7], fids[4]),
        // Top split into fids[5] and fids[0] along locked seam (8, 9)
        ([4, 8, 9], fids[5]),
        ([4, 9, 7], fids[5]),
        ([8, 5, 6], fids[0]),
        ([8, 6, 9], fids[0]),
    ];
    let mut edge_chains = BTreeMap::new();
    edge_chains.insert(eids[0], vec![8, 9]);

    let mut del = Delaunay3d::new(pts.clone(), &surf_tris, edge_chains)?;
    for v in 0..pts.len() {
        del.insert_point(v)?;
    }
    del.recover_boundary_edges(16, false)?;
    del.recover_boundary_faces(16, false)?;

    del.optimize_mesh_quality(&model, false)?;

    let interior = del.classify_interior_tets();
    let mut min_sj = f64::INFINITY;
    let mut min_vol = f64::INFINITY;
    for (ti, &inside) in interior.iter().enumerate() {
        if inside && del.is_valid_mesh_tet(ti) {
            min_sj = min_sj.min(del.tet_sj(ti));
            min_vol = min_vol.min(tet_vol_m3(&del.pts, del.tets[ti].v));
        }
    }
    assert!(min_sj > 1e-4, "flat cap survived: min_sj={min_sj}");
    assert!(min_vol > 1e-18, "zero-vol cap survived: min_vol={min_vol}");
    Ok(())
}
