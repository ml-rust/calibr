//! SAE J826 / J941 seated H-point eyellipse computation and BVH sightline occlusion analysis.

use calibr_model::BodyId;
use calibr_view::SceneBvh;
use serde::{Deserialize, Serialize};

use crate::anthropometry::Anthropometry;

/// SAE J826 seated occupant packaging parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SaeJ826Package {
    /// World-space Seating Reference Point (SgRP / H-Point) in mm.
    pub h_point_mm: [f64; 3],
    /// Backrest torso recline angle aft of vertical in degrees (typically `15°..=30°`).
    pub torso_recline_deg: f64,
    /// Total fore-aft seat track travel in mm (typically `100..=240` mm).
    pub seat_track_travel_mm: f64,
}

/// 95th-percentile binocular eyellipse and nominal binocular eyepoints in world mm.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Eyellipse {
    /// Eyellipse centroid in world mm.
    pub center_mm: [f64; 3],
    /// Semi-axes `[fore_aft, lateral, vertical]` in mm.
    pub semi_axes_mm: [f64; 3],
    /// Left-eye nominal position in world mm.
    pub left_eye_mm: [f64; 3],
    /// Right-eye nominal position in world mm.
    pub right_eye_mm: [f64; 3],
}

/// Result of a sightline visibility and viewing-cone check against a [`SceneBvh`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SightlineResult {
    /// `true` when no scene triangle occludes the ray from `eyepoint_mm` to `target_mm`.
    pub visible: bool,
    /// Euclidean distance from `eyepoint_mm` to `target_mm` in mm.
    pub distance_mm: f64,
    /// Horizontal gaze angle from `forward_dir` in degrees (positive toward viewer's right).
    pub horizontal_angle_deg: f64,
    /// Vertical gaze angle from horizontal plane in degrees (positive upward).
    pub vertical_angle_deg: f64,
    /// `true` when gaze lies within the ISO 9241 / MIL-STD-1472 optimal cone (`|H| <= 15°`, `-30° <= V <= 15°`).
    pub in_optimal_cone: bool,
    /// `true` when gaze lies within the comfortable head-still viewing cone (`|H| <= 35°`, `-40° <= V <= 25°`).
    pub in_comfortable_cone: bool,
    /// First occluding scene body along the sightline, if occluded.
    pub occluder_body: Option<BodyId>,
    /// Ray distance to the first occluder in mm, if occluded.
    pub hit_distance_mm: Option<f64>,
}

/// Computes the SAE J826 / J941 95th-percentile eyellipse from `pkg` and `anthro`.
///
/// Assumes the occupant faces `+X` with `+Z` up and `+Y` left.
#[must_use]
pub fn compute_sae_j826_eyellipse(pkg: &SaeJ826Package, anthro: &Anthropometry) -> Eyellipse {
    let recline_rad = if pkg.torso_recline_deg.is_finite() {
        pkg.torso_recline_deg.clamp(0.0, 60.0).to_radians()
    } else {
        0.0
    };
    let travel = if pkg.seat_track_travel_mm.is_finite() && pkg.seat_track_travel_mm > 0.0 {
        pkg.seat_track_travel_mm
    } else {
        0.0
    };

    // Eye height above H-Point (~97 mm above compressed seat pan).
    let eye_above_h = (anthro.eye_height_sitting_mm - 97.0).max(400.0);
    let forward_offset = 60.0;

    let hx = sanitize(pkg.h_point_mm[0]);
    let hy = sanitize(pkg.h_point_mm[1]);
    let hz = sanitize(pkg.h_point_mm[2]);

    let cx = hx - eye_above_h * recline_rad.sin() + forward_offset * recline_rad.cos();
    let cy = hy;
    let cz = hz + eye_above_h * recline_rad.cos();

    let semi_x = (0.5 * travel + 88.0).max(88.0);
    let semi_y = 65.0;
    let semi_z = 50.0;
    let half_ipd = 31.5;

    Eyellipse {
        center_mm: [cx, cy, cz],
        semi_axes_mm: [semi_x, semi_y, semi_z],
        left_eye_mm: [cx, cy + half_ipd, cz],
        right_eye_mm: [cx, cy - half_ipd, cz],
    }
}

/// Evaluates sightline occlusion and viewing-cone ergonomics from `eyepoint_mm` to `target_mm`.
#[must_use]
pub fn evaluate_sightline(
    eyepoint_mm: [f64; 3],
    forward_dir: [f64; 3],
    target_mm: [f64; 3],
    bvh: &SceneBvh,
) -> SightlineResult {
    let delta = [
        target_mm[0] - eyepoint_mm[0],
        target_mm[1] - eyepoint_mm[1],
        target_mm[2] - eyepoint_mm[2],
    ];
    let dist = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
    if !dist.is_finite() || dist <= 1e-9 {
        return SightlineResult {
            visible: true,
            distance_mm: 0.0,
            horizontal_angle_deg: 0.0,
            vertical_angle_deg: 0.0,
            in_optimal_cone: true,
            in_comfortable_cone: true,
            occluder_body: None,
            hit_distance_mm: None,
        };
    }

    let dir = [delta[0] / dist, delta[1] / dist, delta[2] / dist];
    let fwd = normalize_or(forward_dir, [1.0, 0.0, 0.0]);
    let world_up = [0.0, 0.0, 1.0];
    let right = normalize_or(cross3(fwd, world_up), [0.0, -1.0, 0.0]);
    let up = cross3(right, fwd);

    let dx = dot3(dir, fwd);
    let dy = dot3(dir, right);
    let dz = dot3(dir, up);

    let horizontal_angle_deg = dy.atan2(dx).to_degrees();
    let vertical_angle_deg = dz.atan2(dx.hypot(dy)).to_degrees();

    let in_optimal_cone =
        horizontal_angle_deg.abs() <= 15.0 && (-30.0..=15.0).contains(&vertical_angle_deg);
    let in_comfortable_cone =
        horizontal_angle_deg.abs() <= 35.0 && (-40.0..=25.0).contains(&vertical_angle_deg);

    let t_max = (dist - 1e-4).max(0.0);
    if t_max > 1e-4
        && let Some(hit) = bvh.closest_hit(eyepoint_mm, dir, 1e-4, t_max)
    {
        return SightlineResult {
            visible: false,
            distance_mm: dist,
            horizontal_angle_deg,
            vertical_angle_deg,
            in_optimal_cone,
            in_comfortable_cone,
            occluder_body: Some(hit.body_id),
            hit_distance_mm: Some(hit.t),
        };
    }

    SightlineResult {
        visible: true,
        distance_mm: dist,
        horizontal_angle_deg,
        vertical_angle_deg,
        in_optimal_cone,
        in_comfortable_cone,
        occluder_body: None,
        hit_distance_mm: None,
    }
}

#[inline]
fn sanitize(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize_or(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let n = dot3(v, v).sqrt();
    if n.is_finite() && n > 1e-12 {
        [v[0] / n, v[1] / n, v[2] / n]
    } else {
        fallback
    }
}
