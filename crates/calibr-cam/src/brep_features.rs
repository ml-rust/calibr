//! Exact B-Rep machining feature extraction (outer contour loops, pockets, and cylindrical holes)
//! for 2.5D and 3-axis CNC CAM toolpath generation.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;

use cadr::brep::{BrepModel, Curve, FaceId, LoopId, SolidId, Surface};
use serde::{Deserialize, Serialize};

use crate::error::CamError;

/// Cylindrical hole feature extracted directly from B-Rep geometry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BrepHoleFeature {
    /// Hole center `[x, y]` in millimeters.
    pub center_xy: [f64; 2],
    /// Hole diameter in millimeters.
    pub diameter_mm: f64,
    /// Top Z elevation of the hole entry in millimeters.
    pub top_z_mm: f64,
    /// Positive axial hole depth in millimeters.
    pub depth_mm: f64,
}

/// Closed 2D pocket feature extracted from an inner loop or recessed planar floor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrepPocketFeature {
    /// Closed CCW 2D pocket boundary `[x, y]` in millimeters.
    pub boundary_xy: Vec<[f64; 2]>,
    /// Top stock/entry Z height in millimeters.
    pub top_z_mm: f64,
    /// Pocket floor Z height in millimeters.
    pub bottom_z_mm: f64,
}

/// Complete set of 2.5D/3-axis machining features extracted from a B-Rep solid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrepMachiningFeatures {
    /// Closed CCW outer part boundary `[x, y]` in millimeters.
    pub outer_profile_xy: Vec<[f64; 2]>,
    /// Detected closed non-circular pockets or recessed floor regions.
    pub pockets: Vec<BrepPocketFeature>,
    /// Detected vertical internal cylindrical holes.
    pub holes: Vec<BrepHoleFeature>,
    /// Maximum Z elevation of the solid in millimeters.
    pub z_top_mm: f64,
    /// Minimum Z elevation of the solid in millimeters.
    pub z_bottom_mm: f64,
}

/// Extracts real outer boundary loops, inner/recessed pockets, and vertical cylindrical holes
/// directly from `solid_id` inside `model` without falling back to an AABB rectangle when
/// B-Rep faces or edges exist.
pub fn extract_brep_machining_features(
    model: &BrepModel,
    solid_id: SolidId,
) -> Result<BrepMachiningFeatures, CamError> {
    let solid = model.solids.get(solid_id).ok_or_else(|| {
        CamError::InvalidGeometry(format!("solid {solid_id:?} not found in B-Rep model"))
    })?;

    let mut face_ids: Vec<FaceId> = Vec::new();
    if let Some(shell) = model.shells.get(solid.outer_shell) {
        face_ids.extend_from_slice(&shell.faces);
    }
    for &void_sid in &solid.inner_shells {
        if let Some(shell) = model.shells.get(void_sid) {
            face_ids.extend_from_slice(&shell.faces);
        }
    }
    if face_ids.is_empty() {
        return Err(CamError::InvalidGeometry(
            "B-Rep solid contains no faces for CAM feature extraction".to_owned(),
        ));
    }

    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    let mut all_upward_xy: Vec<[f64; 2]> = Vec::new();
    let mut all_xy: Vec<[f64; 2]> = Vec::new();
    let mut horizontal_faces: Vec<(FaceId, f64, f64, Vec<[f64; 2]>)> = Vec::new();
    let mut hole_accum: BTreeMap<[i64; 3], (f64, f64, f64, f64, f64)> = BTreeMap::new();

    for &fid in &face_ids {
        let Some(face) = model.faces.get(fid) else {
            continue;
        };
        let outer_pts_3d = sample_loop_3d(model, face.outer_loop)?;
        for &p in &outer_pts_3d {
            z_min = z_min.min(p[2]);
            z_max = z_max.max(p[2]);
            all_xy.push([p[0], p[1]]);
        }
        for &in_lid in &face.inner_loops {
            let inner_3d = sample_loop_3d(model, in_lid)?;
            for &p in &inner_3d {
                z_min = z_min.min(p[2]);
                z_max = z_max.max(p[2]);
            }
        }

        match &face.surface {
            Surface::Plane { origin, .. } => {
                let n = face.face_normal_at(0.0, 0.0);
                if n[2] > 0.1 {
                    for &p in &outer_pts_3d {
                        all_upward_xy.push([p[0], p[1]]);
                    }
                }
                if n[2].abs() > 0.85 {
                    let poly = clean_polygon_xy(&outer_pts_3d);
                    if poly.len() >= 3 {
                        let area = signed_area_xy(&poly).abs();
                        if area > 1.0e-6 {
                            horizontal_faces.push((fid, origin[2], n[2], poly));
                        }
                    }
                }
            }
            Surface::Cylinder {
                origin,
                axis,
                radius,
                ..
            } => {
                if axis[2].abs() > 0.9 && !face.sense && *radius > 0.05 {
                    let mut cyl_z_min = f64::INFINITY;
                    let mut cyl_z_max = f64::NEG_INFINITY;
                    for &p in &outer_pts_3d {
                        cyl_z_min = cyl_z_min.min(p[2]);
                        cyl_z_max = cyl_z_max.max(p[2]);
                    }
                    for &in_lid in &face.inner_loops {
                        for &p in &sample_loop_3d(model, in_lid)? {
                            cyl_z_min = cyl_z_min.min(p[2]);
                            cyl_z_max = cyl_z_max.max(p[2]);
                        }
                    }
                    if cyl_z_min.is_finite() && cyl_z_max.is_finite() {
                        let key = [
                            (origin[0] * 1.0e3).round() as i64,
                            (origin[1] * 1.0e3).round() as i64,
                            (*radius * 2.0e3).round() as i64,
                        ];
                        hole_accum
                            .entry(key)
                            .and_modify(|e| {
                                e.3 = e.3.min(cyl_z_min);
                                e.4 = e.4.max(cyl_z_max);
                            })
                            .or_insert((origin[0], origin[1], 2.0 * *radius, cyl_z_min, cyl_z_max));
                    }
                }
                let n = face.face_normal_at(0.0, 0.0);
                if n[2] > 0.05 {
                    for &p in &outer_pts_3d {
                        all_upward_xy.push([p[0], p[1]]);
                    }
                }
            }
            _ => {
                let n = face.face_normal_at(0.0, 0.0);
                if n[2] > 0.05 {
                    for &p in &outer_pts_3d {
                        all_upward_xy.push([p[0], p[1]]);
                    }
                }
            }
        }
    }

    if !z_min.is_finite() || !z_max.is_finite() {
        return Err(CamError::InvalidGeometry(
            "B-Rep solid loops produced no valid 3D vertices".to_owned(),
        ));
    }
    let z_top_mm = z_max;
    let z_bottom_mm = z_min.min(z_top_mm - 0.5);

    // Choose the horizontal planar outer loop with the largest enclosed XY area (breaking ties by
    // highest Z) so stepped parts capture their full footprint and cylinders keep their circular
    // B-Rep boundary instead of an AABB rectangle.
    let mut best_outer: Option<(f64, f64, FaceId, Vec<[f64; 2]>)> = None;
    for &(fid, z_face, _, ref poly) in &horizontal_faces {
        let area = signed_area_xy(poly).abs();
        let replace = match &best_outer {
            None => true,
            Some((best_area, best_z, _, _)) => {
                area > *best_area + 1.0e-4
                    || ((area - *best_area).abs() <= 1.0e-4 && z_face > *best_z)
            }
        };
        if replace {
            best_outer = Some((area, z_face, fid, poly.clone()));
        }
    }

    let (primary_face_id, outer_profile_xy) = match best_outer {
        Some((_, _, fid, mut poly)) => {
            if signed_area_xy(&poly) < 0.0 {
                poly.reverse();
            }
            (Some(fid), poly)
        }
        None => {
            let pts = if all_upward_xy.len() >= 3 {
                &all_upward_xy
            } else {
                &all_xy
            };
            let hull = convex_hull_ccw(pts)?;
            (None, hull)
        }
    };

    let holes: Vec<BrepHoleFeature> = hole_accum
        .into_values()
        .map(|(cx, cy, diam, hz_min, hz_max)| BrepHoleFeature {
            center_xy: [cx, cy],
            diameter_mm: diam,
            top_z_mm: hz_max,
            depth_mm: (hz_max - hz_min).max(0.5),
        })
        .collect();

    let hole_keys: BTreeSet<[i64; 2]> = holes
        .iter()
        .map(|h| {
            [
                (h.center_xy[0] * 100.0).round() as i64,
                (h.center_xy[1] * 100.0).round() as i64,
            ]
        })
        .collect();

    // Extract non-circular inner loops on upward planar faces and recessed pocket floors.
    let mut pockets: Vec<BrepPocketFeature> = Vec::new();
    for &(fid, z_face, nz, ref poly) in &horizontal_faces {
        if let Some(face) = model.faces.get(fid)
            && nz > 0.85
        {
            for &in_lid in &face.inner_loops {
                let inner_3d = sample_loop_3d(model, in_lid)?;
                let mut inner_xy = clean_polygon_xy(&inner_3d);
                if inner_xy.len() >= 3 && signed_area_xy(&inner_xy).abs() > 1.0e-4 {
                    if signed_area_xy(&inner_xy) < 0.0 {
                        inner_xy.reverse();
                    }
                    let is_known_hole = is_loop_circular_hole(model, in_lid, &hole_keys);
                    if !is_known_hole {
                        pockets.push(BrepPocketFeature {
                            boundary_xy: inner_xy,
                            top_z_mm: z_face,
                            bottom_z_mm: z_bottom_mm,
                        });
                    }
                }
            }
        }

        if Some(fid) != primary_face_id
            && nz > 0.85
            && z_face < z_top_mm - 0.1
            && z_face > z_bottom_mm + 0.1
            && signed_area_xy(poly).abs() < signed_area_xy(&outer_profile_xy).abs() - 1.0e-3
        {
            let mut pocket_poly = poly.clone();
            if signed_area_xy(&pocket_poly) < 0.0 {
                pocket_poly.reverse();
            }
            pockets.push(BrepPocketFeature {
                boundary_xy: pocket_poly,
                top_z_mm: z_top_mm,
                bottom_z_mm: z_face,
            });
        }
    }

    Ok(BrepMachiningFeatures {
        outer_profile_xy,
        pockets,
        holes,
        z_top_mm,
        z_bottom_mm,
    })
}

fn is_loop_circular_hole(
    model: &BrepModel,
    loop_id: LoopId,
    hole_keys: &BTreeSet<[i64; 2]>,
) -> bool {
    let Ok(coedges) = model.loop_coedges(loop_id) else {
        return false;
    };
    if coedges.is_empty() {
        return false;
    }
    let mut all_circle = true;
    let mut center_key: Option<[i64; 2]> = None;
    for ce_id in coedges {
        let Some(ce) = model.coedges.get(ce_id) else {
            return false;
        };
        let Some(edge) = model.edges.get(ce.edge) else {
            return false;
        };
        if let Curve::Circle { center, .. } = edge.curve {
            let k = [
                (center[0] * 100.0).round() as i64,
                (center[1] * 100.0).round() as i64,
            ];
            if let Some(prev) = center_key {
                if prev != k {
                    all_circle = false;
                }
            } else {
                center_key = Some(k);
            }
        } else {
            all_circle = false;
        }
    }
    all_circle && center_key.is_some_and(|k| hole_keys.contains(&k))
}

fn sample_loop_3d(model: &BrepModel, loop_id: LoopId) -> Result<Vec<[f64; 3]>, CamError> {
    let coedges = model.loop_coedges(loop_id)?;
    let mut pts: Vec<[f64; 3]> = Vec::new();
    for ce_id in coedges {
        let Some(ce) = model.coedges.get(ce_id) else {
            continue;
        };
        let Some(edge) = model.edges.get(ce.edge) else {
            continue;
        };
        let (t0, t1) = edge.t_range;
        let span = (t1 - t0).abs();
        let steps = match edge.curve {
            Curve::Line { .. } => 1_usize,
            Curve::Circle { .. } | Curve::Ellipse { .. } => {
                ((span / TAU) * 48.0).ceil().clamp(8.0, 64.0) as usize
            }
            Curve::Nurbs(_) => 16_usize,
        };
        for s in 0..steps {
            let frac = (s as f64) / (steps as f64);
            let t = if ce.sense {
                t0 + frac * (t1 - t0)
            } else {
                t1 - frac * (t1 - t0)
            };
            if let Ok(p) = edge.curve.try_eval(t)
                && p.iter().all(|v| v.is_finite())
            {
                pts.push(p);
            }
        }
    }
    Ok(pts)
}

fn clean_polygon_xy(pts: &[[f64; 3]]) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
    for &p in pts {
        let xy = [p[0], p[1]];
        if let Some(&last) = out.last()
            && (xy[0] - last[0]).hypot(xy[1] - last[1]) <= 1.0e-5
        {
            continue;
        }
        out.push(xy);
    }
    while out.len() >= 2 {
        let first = out[0];
        let last = out[out.len() - 1];
        if (first[0] - last[0]).hypot(first[1] - last[1]) <= 1.0e-5 {
            out.pop();
        } else {
            break;
        }
    }
    out
}

fn signed_area_xy(pts: &[[f64; 2]]) -> f64 {
    let n = pts.len();
    let mut sum = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

fn convex_hull_ccw(pts: &[[f64; 2]]) -> Result<Vec<[f64; 2]>, CamError> {
    let mut unique: Vec<[f64; 2]> = Vec::new();
    let mut seen: BTreeSet<[i64; 2]> = BTreeSet::new();
    for &p in pts {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        let k = [(p[0] * 1.0e5).round() as i64, (p[1] * 1.0e5).round() as i64];
        if seen.insert(k) {
            unique.push(p);
        }
    }
    unique.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    if unique.len() < 3 {
        return Err(CamError::InvalidGeometry(
            "insufficient distinct 2D points to extract B-Rep outer contour".to_owned(),
        ));
    }

    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| -> f64 {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };

    let mut lower: Vec<[f64; 2]> = Vec::new();
    for &p in &unique {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 1.0e-9
        {
            lower.pop();
        }
        lower.push(p);
    }

    let mut upper: Vec<[f64; 2]> = Vec::new();
    for &p in unique.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 1.0e-9
        {
            upper.pop();
        }
        upper.push(p);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    if lower.len() < 3 || signed_area_xy(&lower).abs() <= 1.0e-6 {
        return Err(CamError::InvalidGeometry(
            "extracted B-Rep outer contour has zero area".to_owned(),
        ));
    }
    Ok(lower)
}
