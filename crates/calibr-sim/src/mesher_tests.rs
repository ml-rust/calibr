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
