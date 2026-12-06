//! Press-brake punch/V-die profiles and 2D sequence collision simulation.

use std::collections::BTreeSet;

use cadr::predicates::{Orientation, orient2d, segments_intersect_2d};
use serde::{Deserialize, Serialize};

use crate::error::FeatureError;
use crate::sheet_metal::flange::{
    FlangeEdge, ResolvedFlange, SheetMetalPart, resolve_part_flanges,
};

const GEOM_TOL: f64 = 1e-10;

/// 2D cross-section profile of an upper press-brake punch with tip at `(0.0, 0.0)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PunchProfile {
    /// Human-readable punch profile name.
    pub name: String,
    /// Punch tip nose radius in millimeters (`>= 0`).
    pub tip_radius_mm: f64,
    /// Closed 2D polygon vertices `[x_mm, z_mm]` in cross-section coordinates (`+Z` upward).
    pub polygon_2d: Vec<[f64; 2]>,
}

impl PunchProfile {
    /// Returns a standard convex straight press-brake punch with tip at `(0.0, 0.0)`.
    pub fn straight_punch(tip_r: f64) -> Self {
        let tip_w = tip_r.clamp(0.4, 3.0);
        Self {
            name: "Straight Press-Brake Punch".to_string(),
            tip_radius_mm: tip_r,
            polygon_2d: vec![
                [-tip_w, 0.0],
                [tip_w, 0.0],
                [12.0, 18.0],
                [12.0, 120.0],
                [-12.0, 120.0],
                [-12.0, 18.0],
            ],
        }
    }

    /// Returns a recessed gooseneck press-brake punch providing box-return clearance on `-X`.
    pub fn gooseneck_punch(tip_r: f64) -> Self {
        let tip_w = tip_r.clamp(0.4, 3.0);
        Self {
            name: "Gooseneck Press-Brake Punch".to_string(),
            tip_radius_mm: tip_r,
            polygon_2d: vec![
                [-tip_w, 0.0],
                [tip_w, 0.0],
                [12.0, 22.0],
                [28.0, 46.0],
                [28.0, 104.0],
                [14.0, 120.0],
                [-14.0, 120.0],
                [-14.0, 98.0],
                [12.0, 90.0],
                [12.0, 32.0],
                [2.0, 14.0],
            ],
        }
    }
}

/// Lower V-die press-brake tooling profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VDieProfile {
    /// Human-readable die name.
    pub name: String,
    /// V-groove opening width across die shoulders in millimeters (`> 0`).
    pub v_width_mm: f64,
    /// Included V-groove angle in degrees (`0 < v_angle_deg < 180`).
    pub v_angle_deg: f64,
    /// Die shoulder entry radius in millimeters (`>= 0`).
    pub shoulder_radius_mm: f64,
    /// Overall vertical die block height in millimeters (`> 0`).
    pub die_height_mm: f64,
}

impl VDieProfile {
    /// Returns a standard 85-degree air-bending V-die with opening `v_width_mm`.
    pub fn v_die(v_width_mm: f64) -> Self {
        Self {
            name: format!("V{v_width_mm:.0} Air-Bend Die"),
            v_width_mm,
            v_angle_deg: 85.0,
            shoulder_radius_mm: (0.15 * v_width_mm).clamp(0.5, 4.0),
            die_height_mm: (3.0 * v_width_mm).max(40.0),
        }
    }

    /// Returns the shop minimum flange length (`0.7 * v_width_mm`) required to span the V-die shoulders.
    #[inline]
    pub fn min_flange_mm(&self) -> f64 {
        0.7 * self.v_width_mm
    }
}

/// Collision and tooling-rule evaluation for a single step in a press-brake bend sequence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BendStepCollision {
    /// Zero-based index of this bend in `sequence`.
    pub bend_order: usize,
    /// Identifier of the flange bent in this step.
    pub flange_id: u32,
    /// `true` when the workpiece intersects the punch or V-die shoulders.
    pub collides: bool,
    /// Minimum distance in millimeters between checked workpiece legs and punch/die (`0.0` on collision).
    pub min_clearance_mm: f64,
    /// `true` when `flange.length_mm >= die.min_flange_mm()`.
    pub min_flange_ok: bool,
    /// Diagnostic description of collision or clearance status.
    pub note: String,
}

/// Aggregate collision report across an ordered press-brake bend sequence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BendCollisionReport {
    /// `true` only when every bend step has `!collides && min_flange_ok`.
    pub all_clear: bool,
    /// Per-step collision checks in `sequence` order.
    pub steps: Vec<BendStepCollision>,
}

/// Simulates bending `part` in `sequence` order inside the 2D `(punch, die)` press-brake
/// cross-section, checking exact 2D polygon intersection (SAT + segment-segment distance)
/// and V-die minimum flange length.
pub fn preview_press_brake_sequence(
    part: &SheetMetalPart,
    punch: &PunchProfile,
    die: &VDieProfile,
    sequence: &[u32],
) -> Result<BendCollisionReport, FeatureError> {
    validate_tooling(punch, die)?;
    let resolved = resolve_part_flanges(part)?;

    let mut seen_seq = BTreeSet::new();
    for &fid in sequence {
        if !seen_seq.insert(fid) {
            return Err(FeatureError::InvalidParameter(format!(
                "bend sequence contains duplicate flange id {fid}"
            )));
        }
        if !resolved.iter().any(|f| f.spec.id == fid) {
            return Err(FeatureError::InvalidParameter(format!(
                "bend sequence references unknown flange id {fid}"
            )));
        }
    }

    if sequence.is_empty() {
        return Ok(BendCollisionReport {
            all_clear: true,
            steps: Vec::new(),
        });
    }

    let mut bent_ids: BTreeSet<u32> = BTreeSet::new();
    let mut steps = Vec::with_capacity(sequence.len());

    for (bend_order, &flange_id) in sequence.iter().enumerate() {
        let cur = resolved
            .iter()
            .find(|f| f.spec.id == flange_id)
            .ok_or_else(|| FeatureError::InvalidParameter(format!("missing flange {flange_id}")))?;

        let (die_left, die_right) = build_die_halves(die, part.thickness_mm, cur.spec.angle_rad);
        let strips = build_step_workpiece_strips(part, &resolved, cur, &bent_ids, die);

        let mut hit_punch = false;
        let mut hit_die = false;
        let mut min_clearance = f64::INFINITY;

        for strip in &strips {
            let (p_hit, p_dist) = check_poly_collision_and_dist(strip, &punch.polygon_2d)?;
            hit_punch |= p_hit;
            min_clearance = min_clearance.min(p_dist);

            for die_half in [&die_left, &die_right] {
                let (d_hit, d_dist) = check_poly_collision_and_dist(strip, die_half)?;
                hit_die |= d_hit;
                min_clearance = min_clearance.min(d_dist);
            }
        }

        if !min_clearance.is_finite() {
            min_clearance = 0.0;
        }
        let collides = hit_punch || hit_die;
        if collides {
            min_clearance = 0.0;
        }
        let min_flange_ok = cur.spec.length_mm >= die.min_flange_mm() - 1e-9;

        let note = match (hit_punch, hit_die, min_flange_ok) {
            (true, true, false) => "collides with punch and V-die; flange below minimum length",
            (true, true, true) => "collides with punch and V-die",
            (true, false, false) => "collides with punch; flange below minimum length",
            (true, false, true) => "collides with punch body",
            (false, true, false) => "collides with V-die; flange below minimum length",
            (false, true, true) => "collides with V-die shoulder",
            (false, false, false) => "flange length below V-die minimum (0.7 * V)",
            (false, false, true) => "clear",
        }
        .to_string();

        steps.push(BendStepCollision {
            bend_order,
            flange_id,
            collides,
            min_clearance_mm: min_clearance,
            min_flange_ok,
            note,
        });
        bent_ids.insert(flange_id);
    }

    let all_clear = steps.iter().all(|s| !s.collides && s.min_flange_ok);
    Ok(BendCollisionReport { all_clear, steps })
}

fn validate_tooling(punch: &PunchProfile, die: &VDieProfile) -> Result<(), FeatureError> {
    if !punch.tip_radius_mm.is_finite() || punch.tip_radius_mm < 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "punch tip_radius_mm must be finite and non-negative, got {}",
            punch.tip_radius_mm
        )));
    }
    if punch.polygon_2d.len() < 3 {
        return Err(FeatureError::InvalidParameter(
            "punch polygon_2d requires at least 3 vertices".to_string(),
        ));
    }
    for (idx, p) in punch.polygon_2d.iter().enumerate() {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(FeatureError::InvalidParameter(format!(
                "punch polygon vertex {idx} has non-finite coordinates"
            )));
        }
    }
    if !die.v_width_mm.is_finite() || die.v_width_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "V-die v_width_mm must be finite and positive, got {}",
            die.v_width_mm
        )));
    }
    if !die.v_angle_deg.is_finite() || die.v_angle_deg <= 0.0 || die.v_angle_deg >= 180.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "V-die v_angle_deg must be finite in (0, 180), got {}",
            die.v_angle_deg
        )));
    }
    if !die.shoulder_radius_mm.is_finite() || die.shoulder_radius_mm < 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "V-die shoulder_radius_mm must be finite and non-negative, got {}",
            die.shoulder_radius_mm
        )));
    }
    if !die.die_height_mm.is_finite() || die.die_height_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "V-die die_height_mm must be finite and positive, got {}",
            die.die_height_mm
        )));
    }
    Ok(())
}

fn build_die_halves(
    die: &VDieProfile,
    thickness_mm: f64,
    angle_rad: f64,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let phi = 0.5 * angle_rad;
    let half_v = 0.5 * die.v_width_mm;
    let z_top = (half_v * phi.tan() - thickness_mm / phi.cos().max(0.1)).max(0.0);
    let v_depth = half_v / (0.5 * die.v_angle_deg.to_radians()).tan().max(0.05);
    let z_groove = z_top - v_depth;
    let z_bot = z_top - die.die_height_mm.max(v_depth + 5.0);
    let half_w = (die.v_width_mm + 12.0).max(20.0);

    let left = vec![
        [-half_w, z_bot],
        [0.0, z_bot],
        [0.0, z_groove],
        [-half_v, z_top],
        [-half_w, z_top],
    ];
    let right = vec![
        [0.0, z_bot],
        [half_w, z_bot],
        [half_w, z_top],
        [half_v, z_top],
        [0.0, z_groove],
    ];
    (left, right)
}

fn build_step_workpiece_strips(
    part: &SheetMetalPart,
    resolved: &[ResolvedFlange],
    cur: &ResolvedFlange,
    bent_ids: &BTreeSet<u32>,
    die: &VDieProfile,
) -> Vec<Vec<[f64; 2]>> {
    let t = part.thickness_mm;
    let phi = 0.5 * cur.spec.angle_rad;
    let (sin_p, cos_p) = phi.sin_cos();
    let die_clear_s = (0.5 * die.v_width_mm) / cos_p.max(0.1) + 0.5;

    let mut strips = Vec::new();

    // Active flange leg beyond die shoulder contact zone (`+X` side).
    let d_cur = [cos_p, sin_p];
    let n_cur = [sin_p, -cos_p];
    if cur.spec.length_mm > die_clear_s + 0.25 {
        strips.push(make_thick_strip(
            [die_clear_s * d_cur[0], die_clear_s * d_cur[1]],
            d_cur,
            n_cur,
            cur.spec.length_mm - die_clear_s,
            t,
        ));
    }

    // Opposite base span (`-X` side) and any already-bent opposite flanges.
    let w_span = match cur.edge {
        FlangeEdge::Left | FlangeEdge::Right => part.base_width_mm,
        FlangeEdge::Front | FlangeEdge::Back => part.base_depth_mm,
    };
    let d_base = [-cos_p, sin_p];
    let n_base = [-sin_p, -cos_p];

    let opp_edge = cur.edge.opposite();
    let opp_flanges: Vec<&ResolvedFlange> =
        resolved.iter().filter(|f| f.edge == opp_edge).collect();

    let base_len =
        if opp_flanges.is_empty() || opp_flanges.iter().all(|f| bent_ids.contains(&f.spec.id)) {
            w_span
        } else {
            let extra = opp_flanges
                .iter()
                .filter(|f| !bent_ids.contains(&f.spec.id))
                .map(|f| f.spec.length_mm - f.bend.bend_deduction_mm)
                .fold(0.0_f64, f64::max)
                .max(0.0);
            w_span + extra
        };

    if base_len > die_clear_s + 0.25 {
        strips.push(make_thick_strip(
            [die_clear_s * d_base[0], die_clear_s * d_base[1]],
            d_base,
            n_base,
            base_len - die_clear_s,
            t,
        ));
    }

    let p_far = [w_span * d_base[0], w_span * d_base[1]];
    for opp in opp_flanges {
        if !bent_ids.contains(&opp.spec.id) {
            continue;
        }
        let same_dir = opp.spec.direction == cur.spec.direction;
        let alpha = if same_dir {
            phi + opp.spec.angle_rad
        } else {
            phi - opp.spec.angle_rad
        };
        let (sa, ca) = alpha.sin_cos();
        let d_opp = [-ca, sa];
        let n_opp = [-sa, -ca];
        let origin = if same_dir {
            p_far
        } else {
            // Downward opposite bend hinges around the outer sheet face of the base.
            let p_outer = [p_far[0] + t * n_base[0], p_far[1] + t * n_base[1]];
            [p_outer[0] - t * n_opp[0], p_outer[1] - t * n_opp[1]]
        };
        strips.push(make_thick_strip(
            origin,
            d_opp,
            n_opp,
            opp.spec.length_mm,
            t,
        ));
    }

    strips
}

fn make_thick_strip(
    origin: [f64; 2],
    dir: [f64; 2],
    thick_normal: [f64; 2],
    len: f64,
    thickness: f64,
) -> Vec<[f64; 2]> {
    let p0 = origin;
    let p1 = [origin[0] + len * dir[0], origin[1] + len * dir[1]];
    let p2 = [
        p1[0] + thickness * thick_normal[0],
        p1[1] + thickness * thick_normal[1],
    ];
    let p3 = [
        p0[0] + thickness * thick_normal[0],
        p0[1] + thickness * thick_normal[1],
    ];
    vec![p0, p1, p2, p3]
}

fn check_poly_collision_and_dist(
    poly_a: &[[f64; 2]],
    poly_b: &[[f64; 2]],
) -> Result<(bool, f64), FeatureError> {
    let intersects = if is_convex_polygon(poly_a) && is_convex_polygon(poly_b) {
        sat_convex_polygons(poly_a, poly_b)
    } else {
        general_polygons_intersect(poly_a, poly_b)?
    };
    if intersects {
        return Ok((true, 0.0));
    }

    let mut min_d = f64::INFINITY;
    let na = poly_a.len();
    let nb = poly_b.len();
    for i in 0..na {
        let a0 = poly_a[i];
        let a1 = poly_a[(i + 1) % na];
        for j in 0..nb {
            let b0 = poly_b[j];
            let b1 = poly_b[(j + 1) % nb];
            min_d = min_d.min(segment_segment_dist_2d(a0, a1, b0, b1));
        }
    }
    Ok((false, min_d))
}

fn is_convex_polygon(poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut sign = 0.0_f64;
    for i in 0..n {
        let p0 = poly[i];
        let p1 = poly[(i + 1) % n];
        let p2 = poly[(i + 2) % n];
        let cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0]);
        if cross.abs() > GEOM_TOL {
            if sign == 0.0 {
                sign = cross;
            } else if cross * sign < 0.0 {
                return false;
            }
        }
    }
    true
}

fn sat_convex_polygons(poly_a: &[[f64; 2]], poly_b: &[[f64; 2]]) -> bool {
    for poly in [poly_a, poly_b] {
        let n = poly.len();
        for i in 0..n {
            let p0 = poly[i];
            let p1 = poly[(i + 1) % n];
            let edge = [p1[0] - p0[0], p1[1] - p0[1]];
            let len = edge[0].hypot(edge[1]);
            if len <= GEOM_TOL {
                continue;
            }
            let axis = [-edge[1] / len, edge[0] / len];
            let (min_a, max_a) = project_poly(poly_a, axis);
            let (min_b, max_b) = project_poly(poly_b, axis);
            if max_a < min_b - GEOM_TOL || max_b < min_a - GEOM_TOL {
                return false;
            }
        }
    }
    true
}

fn project_poly(poly: &[[f64; 2]], axis: [f64; 2]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for p in poly {
        let d = p[0] * axis[0] + p[1] * axis[1];
        lo = lo.min(d);
        hi = hi.max(d);
    }
    (lo, hi)
}

fn general_polygons_intersect(
    poly_a: &[[f64; 2]],
    poly_b: &[[f64; 2]],
) -> Result<bool, FeatureError> {
    let na = poly_a.len();
    let nb = poly_b.len();
    for i in 0..na {
        let a0 = poly_a[i];
        let a1 = poly_a[(i + 1) % na];
        for j in 0..nb {
            let b0 = poly_b[j];
            let b1 = poly_b[(j + 1) % nb];
            let hit = segments_intersect_2d(a0, a1, b0, b1)
                .map_err(|e| FeatureError::InvalidParameter(e.to_string()))?;
            if hit {
                return Ok(true);
            }
        }
    }

    for &pt in poly_a {
        if point_in_polygon_2d(pt, poly_b)? {
            return Ok(true);
        }
    }
    for &pt in poly_b {
        if point_in_polygon_2d(pt, poly_a)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn point_in_polygon_2d(pt: [f64; 2], poly: &[[f64; 2]]) -> Result<bool, FeatureError> {
    let n = poly.len();
    let mut wn = 0_isize;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if point_to_segment_dist_2d(pt, a, b) <= GEOM_TOL {
            return Ok(true);
        }
        let ori = orient2d(a, b, pt).map_err(|e| FeatureError::InvalidParameter(e.to_string()))?;
        if a[1] <= pt[1] {
            if b[1] > pt[1] && ori == Orientation::Positive {
                wn += 1;
            }
        } else if b[1] <= pt[1] && ori == Orientation::Negative {
            wn -= 1;
        }
    }
    Ok(wn != 0)
}

#[inline]
fn point_to_segment_dist_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    if len2 <= 0.0 {
        return (p[0] - a[0]).hypot(p[1] - a[1]);
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0);
    (p[0] - (a[0] + t * dx)).hypot(p[1] - (a[1] + t * dy))
}

#[inline]
fn segment_segment_dist_2d(a0: [f64; 2], a1: [f64; 2], b0: [f64; 2], b1: [f64; 2]) -> f64 {
    point_to_segment_dist_2d(a0, b0, b1)
        .min(point_to_segment_dist_2d(a1, b0, b1))
        .min(point_to_segment_dist_2d(b0, a0, a1))
        .min(point_to_segment_dist_2d(b1, a0, a1))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_2;

    use super::*;
    use crate::sheet_metal::bend_table::BendAllowanceModel;
    use crate::sheet_metal::flange::{BendDirection, FlangeEdge, FlangeSpec};
    use crate::sheet_metal::relief::ReliefKind;

    fn make_u_part(width_mm: f64, flange_len_mm: f64) -> SheetMetalPart {
        let depth = 50.0;
        let t = 2.0;
        let r = 2.0;
        SheetMetalPart {
            name: "PressBrakePart".to_string(),
            thickness_mm: t,
            base_width_mm: width_mm,
            base_depth_mm: depth,
            base_holes: Vec::new(),
            allowance: BendAllowanceModel::KFactor { k: 0.4 },
            flanges: vec![
                FlangeSpec::on_edge(
                    1,
                    FlangeEdge::Left,
                    width_mm,
                    depth,
                    flange_len_mm,
                    FRAC_PI_2,
                    r,
                    BendDirection::Up,
                    ReliefKind::Tear,
                ),
                FlangeSpec::on_edge(
                    2,
                    FlangeEdge::Right,
                    width_mm,
                    depth,
                    flange_len_mm,
                    FRAC_PI_2,
                    r,
                    BendDirection::Up,
                    ReliefKind::Tear,
                ),
            ],
        }
    }

    #[test]
    fn press_brake_sequence_checks_shallow_deep_gooseneck_and_min_flange()
    -> Result<(), FeatureError> {
        let straight = PunchProfile::straight_punch(1.5);
        let gooseneck = PunchProfile::gooseneck_punch(1.5);
        let die16 = VDieProfile::v_die(16.0);
        assert!((die16.min_flange_mm() - 11.2).abs() < 1e-12);

        // Shallow flange (15 mm on 60 mm base) clears straight punch cleanly.
        let shallow = make_u_part(60.0, 15.0);
        let rep_shallow = preview_press_brake_sequence(&shallow, &straight, &die16, &[1, 2])?;
        assert!(rep_shallow.all_clear);
        assert_eq!(rep_shallow.steps.len(), 2);
        assert!(
            rep_shallow
                .steps
                .iter()
                .all(|s| !s.collides && s.min_flange_ok)
        );

        // Deep return-flange box (35 mm leg on 35 mm base) collides with straight punch at step 2,
        // and clears gooseneck punch cleanly.
        let deep = make_u_part(35.0, 35.0);
        let rep_straight = preview_press_brake_sequence(&deep, &straight, &die16, &[1, 2])?;
        assert!(!rep_straight.all_clear);
        assert!(!rep_straight.steps[0].collides);
        assert!(rep_straight.steps[1].collides);

        let rep_goose = preview_press_brake_sequence(&deep, &gooseneck, &die16, &[1, 2])?;
        assert!(rep_goose.all_clear);
        assert!(
            rep_goose
                .steps
                .iter()
                .all(|s| !s.collides && s.min_flange_ok)
        );

        // Too-short flange (8 mm < 0.7 * 16 = 11.2 mm) flags min_flange_ok == false.
        let short = make_u_part(60.0, 8.0);
        let rep_short = preview_press_brake_sequence(&short, &straight, &die16, &[1, 2])?;
        assert!(!rep_short.all_clear);
        assert!(rep_short.steps.iter().all(|s| !s.min_flange_ok));
        Ok(())
    }
}
