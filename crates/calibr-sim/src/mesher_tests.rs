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
