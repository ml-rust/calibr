//! Exact hand/tool sphere-to-mesh clearance queries against [`calibr_view::SceneBvh`].

use calibr_model::BodyId;
use calibr_view::SceneBvh;
use serde::{Deserialize, Serialize};

/// Exact clearance result for a spherical hand or tool envelope against scene geometry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClearanceResult {
    /// Minimum Euclidean distance from the sphere center to the closest scene surface in mm.
    pub min_surface_distance_mm: f64,
    /// Signed clearance (`min_surface_distance_mm - radius_mm`) in mm; negative indicates penetration.
    pub clearance_mm: f64,
    /// `true` when `clearance_mm < 0.0` (sphere penetrates scene geometry).
    pub collision: bool,
    /// Closest surface point on the scene mesh in world mm, if the scene is non-empty.
    pub closest_point_mm: Option<[f64; 3]>,
    /// Owning scene body of `closest_point_mm`, if the scene is non-empty.
    pub closest_body: Option<BodyId>,
}

/// Evaluates exact clearance between a sphere `(center_mm, radius_mm)` and all visible triangles in `bvh`.
#[must_use]
pub fn evaluate_sphere_clearance(
    center_mm: [f64; 3],
    radius_mm: f64,
    bvh: &SceneBvh,
) -> ClearanceResult {
    let radius = if radius_mm.is_finite() && radius_mm > 0.0 {
        radius_mm
    } else {
        0.0
    };

    if let Some((body_id, pt, dist)) = bvh.closest_point(center_mm) {
        let clearance = dist - radius;
        ClearanceResult {
            min_surface_distance_mm: dist,
            clearance_mm: clearance,
            collision: clearance < 0.0,
            closest_point_mm: Some(pt),
            closest_body: Some(body_id),
        }
    } else {
        ClearanceResult {
            min_surface_distance_mm: f64::INFINITY,
            clearance_mm: f64::INFINITY,
            collision: false,
            closest_point_mm: None,
            closest_body: None,
        }
    }
}
