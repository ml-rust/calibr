//! Associative projection of 3D B-Rep edges onto sketch planes and PTN updates.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use cadr::brep::{BrepModel, Curve, EdgeId, EdgeQuery, EvolutionHistory, PersistentRef};
use cadr::nurbs::NurbsCurve2d;
use calibr_model::{PersistentRefDto, PtnResolution, PtnResolver};
use serde::{Deserialize, Serialize};

use crate::error::SketchError;
use crate::geometry::{DEGEN_LEN_TOL, Sketch2d, SketchPlane, SketchSegmentKind, dist2};
use crate::ids::SketchSegmentId;

/// Associative link between an upstream B-Rep edge and a projected 2D sketch segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ProjectedEdgeRef {
    /// Persistent topological reference of the upstream 3D B-Rep edge.
    pub source: PersistentRefDto,
    /// Target 2D sketch segment driven by this projection.
    pub target_segment: SketchSegmentId,
    /// `true` when the upstream edge was deleted or could no longer be resolved/projected.
    pub is_broken: bool,
}

/// Projects a 3D B-Rep edge onto `sketch.plane`, inserts a `fixed = true` segment, and records
/// its associative [`ProjectedEdgeRef`].
pub fn project_brep_edge(
    sketch: &mut Sketch2d,
    model: &BrepModel,
    edge: EdgeId,
    source_ref: PersistentRefDto,
) -> Result<SketchSegmentId, SketchError> {
    let kind = project_edge_to_kind(&sketch.plane, model, edge)?;
    let seg_id = sketch.add_segment(kind, true, false)?;
    sketch.projected_edges.insert(
        seg_id,
        ProjectedEdgeRef {
            source: source_ref,
            target_segment: seg_id,
            is_broken: false,
        },
    );
    Ok(seg_id)
}

/// Resolves every [`ProjectedEdgeRef`] in `sketch` against `(model, history)` via
/// [`PtnResolver::resolve_edge_in_model`], updating resolved segment geometry or marking
/// `is_broken = true` without deleting or snapping to unrelated edges.
///
/// Returns the sorted list of [`SketchSegmentId`]s whose projected geometry was updated.
pub fn update_projected_edges(
    sketch: &mut Sketch2d,
    model: &BrepModel,
    history: &[EvolutionHistory],
) -> Result<Vec<SketchSegmentId>, SketchError> {
    let resolver = PtnResolver::new();
    let target_ids: Vec<SketchSegmentId> = sketch.projected_edges.keys().copied().collect();
    let mut updated = Vec::new();

    for seg_id in target_ids {
        let Some(proj) = sketch.projected_edges.get(&seg_id).copied() else {
            continue;
        };
        let pref: PersistentRef = proj.source.into();
        let query = EdgeQuery::from_ref(pref);
        let resolution = resolver.resolve_edge_in_model(model, history, &query)?;

        match resolution {
            PtnResolution::Resolved { id: edge_id, .. } => {
                match project_edge_to_kind(&sketch.plane, model, edge_id) {
                    Ok(kind) => {
                        if let Some(seg) = sketch.segments.get_mut(&seg_id) {
                            seg.kind = kind;
                            seg.fixed = true;
                        }
                        if let Some(entry) = sketch.projected_edges.get_mut(&seg_id) {
                            entry.is_broken = false;
                        }
                        sketch.mark_dirty();
                        updated.push(seg_id);
                    }
                    Err(_) => {
                        if let Some(entry) = sketch.projected_edges.get_mut(&seg_id) {
                            entry.is_broken = true;
                        }
                    }
                }
            }
            PtnResolution::Deleted { .. }
            | PtnResolution::MissingHistory
            | PtnResolution::IncompatibleGeometry => {
                if let Some(entry) = sketch.projected_edges.get_mut(&seg_id) {
                    entry.is_broken = true;
                }
            }
        }
    }

    Ok(updated)
}

fn project_edge_to_kind(
    plane: &SketchPlane,
    model: &BrepModel,
    edge: EdgeId,
) -> Result<SketchSegmentKind, SketchError> {
    let edge_data = model
        .edges
        .get(edge)
        .ok_or_else(|| SketchError::ProjectionFailed(format!("missing B-Rep edge {edge:?}")))?;
    let (t0, t1) = edge_data.t_range;
    if !t0.is_finite() || !t1.is_finite() || t0 >= t1 {
        return Err(SketchError::ProjectionFailed(format!(
            "edge {edge:?} has invalid parameter range ({t0}, {t1})"
        )));
    }

    match &edge_data.curve {
        Curve::Line { .. } => {
            let p0 = plane.project_point(edge_data.curve.try_eval(t0)?);
            let p1 = plane.project_point(edge_data.curve.try_eval(t1)?);
            if dist2(p0, p1) <= DEGEN_LEN_TOL {
                return Err(SketchError::ProjectionFailed(
                    "line edge projects perpendicular to sketch plane".to_string(),
                ));
            }
            Ok(SketchSegmentKind::Line { start: p0, end: p1 })
        }
        Curve::Circle {
            center,
            axis,
            ref_dir,
            radius,
        } => {
            let v_dir = [
                axis[1] * ref_dir[2] - axis[2] * ref_dir[1],
                axis[2] * ref_dir[0] - axis[0] * ref_dir[2],
                axis[0] * ref_dir[1] - axis[1] * ref_dir[0],
            ];
            let u3 = [
                ref_dir[0] * radius,
                ref_dir[1] * radius,
                ref_dir[2] * radius,
            ];
            let v3 = [v_dir[0] * radius, v_dir[1] * radius, v_dir[2] * radius];
            project_conic_to_kind(plane, *center, u3, v3, t0, t1)
        }
        Curve::Ellipse {
            center,
            axis,
            major_dir,
            major_radius,
            minor_radius,
        } => {
            let minor_dir = [
                axis[1] * major_dir[2] - axis[2] * major_dir[1],
                axis[2] * major_dir[0] - axis[0] * major_dir[2],
                axis[0] * major_dir[1] - axis[1] * major_dir[0],
            ];
            let u3 = [
                major_dir[0] * major_radius,
                major_dir[1] * major_radius,
                major_dir[2] * major_radius,
            ];
            let v3 = [
                minor_dir[0] * minor_radius,
                minor_dir[1] * minor_radius,
                minor_dir[2] * minor_radius,
            ];
            project_conic_to_kind(plane, *center, u3, v3, t0, t1)
        }
        Curve::Nurbs(_) => project_sampled_curve(plane, &edge_data.curve, t0, t1),
    }
}

#[inline]
fn project_vec2(plane: &SketchPlane, v: [f64; 3]) -> [f64; 2] {
    [
        v[0] * plane.u_axis[0] + v[1] * plane.u_axis[1] + v[2] * plane.u_axis[2],
        v[0] * plane.v_axis[0] + v[1] * plane.v_axis[1] + v[2] * plane.v_axis[2],
    ]
}

#[allow(clippy::too_many_arguments)]
fn project_degenerate_conic_line(
    c2: [f64; 2],
    u_proj: [f64; 2],
    v_proj: [f64; 2],
    u_hat: [f64; 2],
    t0: f64,
    t1: f64,
    is_full: bool,
    a: f64,
) -> Result<SketchSegmentKind, SketchError> {
    if is_full {
        return Ok(SketchSegmentKind::Line {
            start: [c2[0] - a * u_hat[0], c2[1] - a * u_hat[1]],
            end: [c2[0] + a * u_hat[0], c2[1] + a * u_hat[1]],
        });
    }

    let alpha = u_proj[0] * u_hat[0] + u_proj[1] * u_hat[1];
    let beta = v_proj[0] * u_hat[0] + v_proj[1] * u_hat[1];
    let eval_s = |t: f64| -> f64 {
        let (sn, cs) = t.sin_cos();
        alpha * cs + beta * sn
    };

    let mut min_s = eval_s(t0).min(eval_s(t1));
    let mut max_s = eval_s(t0).max(eval_s(t1));
    if alpha.hypot(beta) > DEGEN_LEN_TOL {
        let phi = beta.atan2(alpha);
        let first = t0 + (phi - t0).rem_euclid(PI);
        let mut t = first;
        for _ in 0..4 {
            if t < t1 {
                let s = eval_s(t);
                min_s = min_s.min(s);
                max_s = max_s.max(s);
                t += PI;
            } else {
                break;
            }
        }
    }

    if max_s - min_s <= DEGEN_LEN_TOL {
        return Err(SketchError::ProjectionFailed(
            "edge-on conic span projects to a degenerate point".to_string(),
        ));
    }

    Ok(SketchSegmentKind::Line {
        start: [c2[0] + min_s * u_hat[0], c2[1] + min_s * u_hat[1]],
        end: [c2[0] + max_s * u_hat[0], c2[1] + max_s * u_hat[1]],
    })
}

fn project_partial_ellipse_nurbs(
    c2: [f64; 2],
    u_proj: [f64; 2],
    v_proj: [f64; 2],
    t0: f64,
    t1: f64,
) -> Result<SketchSegmentKind, SketchError> {
    let span = t1 - t0;
    if span > 16.0 * TAU {
        return Err(SketchError::ProjectionFailed(format!(
            "projected partial ellipse span ({span:.3e}) exceeds supported range"
        )));
    }
    let n_segs = ((span / FRAC_PI_2).ceil() as usize).max(1);
    let dt = span / (n_segs as f64);
    let w_mid = (0.5 * dt).cos();
    if !w_mid.is_finite() || w_mid <= 1e-6 {
        return Err(SketchError::ProjectionFailed(format!(
            "projected partial ellipse segment weight ({w_mid:.3e}) is non-positive"
        )));
    }

    let eval_pt = |ang: f64| -> [f64; 2] {
        let (sn, cs) = ang.sin_cos();
        [
            c2[0] + cs * u_proj[0] + sn * v_proj[0],
            c2[1] + cs * u_proj[1] + sn * v_proj[1],
        ]
    };

    let mut ctrl_pts = Vec::with_capacity(2 * n_segs + 1);
    let p_init = eval_pt(t0);
    ctrl_pts.push([p_init[0], p_init[1], 1.0]);
    for seg in 0..n_segs {
        let a0 = t0 + (seg as f64) * dt;
        let a1 = a0 + dt;
        let amid = 0.5 * (a0 + a1);
        let (sm, cm) = amid.sin_cos();
        ctrl_pts.push([
            w_mid * c2[0] + cm * u_proj[0] + sm * v_proj[0],
            w_mid * c2[1] + cm * u_proj[1] + sm * v_proj[1],
            w_mid,
        ]);
        let p_end = eval_pt(a1);
        ctrl_pts.push([p_end[0], p_end[1], 1.0]);
    }

    let mut knots = Vec::with_capacity(2 * n_segs + 4);
    knots.extend_from_slice(&[0.0, 0.0, 0.0]);
    for k in 1..n_segs {
        let u = (k as f64) / (n_segs as f64);
        knots.push(u);
        knots.push(u);
    }
    knots.extend_from_slice(&[1.0, 1.0, 1.0]);

    let nc = NurbsCurve2d::new(2, knots, ctrl_pts)
        .map_err(|e| SketchError::ProjectionFailed(e.to_string()))?;
    Ok(SketchSegmentKind::Nurbs(nc))
}

fn project_conic_to_kind(
    plane: &SketchPlane,
    center: [f64; 3],
    u3: [f64; 3],
    v3: [f64; 3],
    t0: f64,
    t1: f64,
) -> Result<SketchSegmentKind, SketchError> {
    let c2 = plane.project_point(center);
    let u_proj = project_vec2(plane, u3);
    let v_proj = project_vec2(plane, v3);

    // Compute exact 2D ellipse axes via eigendecomposition of Gram matrix G = M * M^T.
    let g00 = u_proj[0] * u_proj[0] + v_proj[0] * v_proj[0];
    let g11 = u_proj[1] * u_proj[1] + v_proj[1] * v_proj[1];
    let g01 = u_proj[0] * u_proj[1] + v_proj[0] * v_proj[1];

    let trace = g00 + g11;
    let diff = g00 - g11;
    let disc = diff.hypot(2.0 * g01);
    let lambda1 = 0.5 * (trace + disc);
    let a = lambda1.sqrt();
    if !a.is_finite() || a <= DEGEN_LEN_TOL {
        return Err(SketchError::ProjectionFailed(
            "conic edge projects to a degenerate point".to_string(),
        ));
    }

    let det_m = u_proj[0] * v_proj[1] - u_proj[1] * v_proj[0];
    let b = (det_m.abs() / a).min(a);

    let u_hat = if disc <= DEGEN_LEN_TOL * DEGEN_LEN_TOL {
        [1.0, 0.0]
    } else {
        let (vx, vy) = if diff >= 0.0 {
            (0.5 * (diff + disc), g01)
        } else {
            (g01, 0.5 * (-diff + disc))
        };
        let norm = vx.hypot(vy);
        if norm <= DEGEN_LEN_TOL {
            [1.0, 0.0]
        } else {
            let raw = [vx / norm, vy / norm];
            if raw[0] * u_proj[0] + raw[1] * u_proj[1] < -1e-12 {
                [-raw[0], -raw[1]]
            } else {
                raw
            }
        }
    };

    let span = t1 - t0;
    let is_full = (span - TAU).abs() <= 1e-7;

    if b <= DEGEN_LEN_TOL {
        return project_degenerate_conic_line(c2, u_proj, v_proj, u_hat, t0, t1, is_full, a);
    }

    if (a - b).abs() <= 1e-6 {
        let radius = 0.5 * (a + b);
        if is_full {
            return Ok(SketchSegmentKind::Circle { center: c2, radius });
        }
        let (s0, c0) = t0.sin_cos();
        let p0 = [
            c2[0] + c0 * u_proj[0] + s0 * v_proj[0],
            c2[1] + c0 * u_proj[1] + s0 * v_proj[1],
        ];
        let start_angle = (p0[1] - c2[1]).atan2(p0[0] - c2[0]);
        let sweep = (if det_m >= 0.0 { span } else { -span }).clamp(-TAU, TAU);
        if sweep.abs() <= DEGEN_LEN_TOL {
            return Err(SketchError::ProjectionFailed(
                "projected circular arc has zero angular sweep".to_string(),
            ));
        }
        return Ok(SketchSegmentKind::Arc {
            center: c2,
            radius,
            start_angle,
            sweep,
        });
    }

    if is_full {
        return Ok(SketchSegmentKind::Ellipse {
            center: c2,
            major_end: [c2[0] + a * u_hat[0], c2[1] + a * u_hat[1]],
            minor_radius: b,
        });
    }

    project_partial_ellipse_nurbs(c2, u_proj, v_proj, t0, t1)
}

fn project_sampled_curve(
    plane: &SketchPlane,
    curve: &Curve,
    t0: f64,
    t1: f64,
) -> Result<SketchSegmentKind, SketchError> {
    const SAMPLES: usize = 25;
    let mut pts = Vec::with_capacity(SAMPLES);
    for i in 0..SAMPLES {
        let u = (i as f64) / ((SAMPLES - 1) as f64);
        let t = t0 + u * (t1 - t0);
        let t_clamped = match curve {
            Curve::Nurbs(nc) => {
                let (d0, d1) = nc.domain();
                t.clamp(d0, d1)
            }
            _ => t,
        };
        pts.push(plane.project_point(curve.try_eval(t_clamped)?));
    }

    let first = pts[0];
    let mut far_pt = first;
    let mut max_d = 0.0_f64;
    for &p in &pts {
        let d = dist2(first, p);
        if d > max_d {
            max_d = d;
            far_pt = p;
        }
    }
    if max_d <= DEGEN_LEN_TOL {
        return Err(SketchError::ProjectionFailed(
            "curve edge projects to a degenerate point".to_string(),
        ));
    }

    let dir = [
        (far_pt[0] - first[0]) / max_d,
        (far_pt[1] - first[1]) / max_d,
    ];
    let mut max_perp = 0.0_f64;
    let mut min_proj = 0.0_f64;
    let mut max_proj = 0.0_f64;
    for &p in &pts {
        let rx = p[0] - first[0];
        let ry = p[1] - first[1];
        let proj = rx * dir[0] + ry * dir[1];
        let perp = (rx * dir[1] - ry * dir[0]).abs();
        min_proj = min_proj.min(proj);
        max_proj = max_proj.max(proj);
        max_perp = max_perp.max(perp);
    }
    if max_perp <= 1e-9 * (max_proj - min_proj).max(1.0) {
        return Ok(SketchSegmentKind::Line {
            start: [first[0] + min_proj * dir[0], first[1] + min_proj * dir[1]],
            end: [first[0] + max_proj * dir[0], first[1] + max_proj * dir[1]],
        });
    }

    let nc = NurbsCurve2d::interpolate(&pts, 3)
        .map_err(|e| SketchError::ProjectionFailed(e.to_string()))?;
    Ok(SketchSegmentKind::Nurbs(nc))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4, TAU};

    use cadr::brep::{
        BrepModel, Curve, Edge, EdgeEvolution, EdgeQuery, EntityKind, EvolutionHistory,
        EvolutionKind, ExtrudeConfig, LocalRole, OriginFeature, PersistentRef, Profile2d,
        ProfileLoop2d, TopoTag, Vertex, extrude_profile,
    };
    use calibr_model::{PtnResolution, PtnResolver};

    use super::{project_brep_edge, update_projected_edges};
    use crate::geometry::{Sketch2d, SketchPlane, SketchSegmentKind, dist2};

    #[test]
    fn associative_projected_edge_updates_and_marks_broken_on_delete()
    -> Result<(), Box<dyn std::error::Error>> {
        let origin = OriginFeature::new(11, 0);
        let pref = PersistentRef::root(origin, EntityKind::Edge, LocalRole::CapEnd { index: 0 });
        let resolver = PtnResolver::new();

        let mut model1 = BrepModel::new();
        let loop1 = ProfileLoop2d::polygon(&[[0.0, 0.0], [10.0, 0.0], [10.0, 6.0], [0.0, 6.0]])?;
        let prof1 = Profile2d::xy(loop1, Vec::new())?;
        let (_solid1, hist1) =
            extrude_profile(&mut model1, &prof1, ExtrudeConfig::new(4.0, false, origin))?;

        let PtnResolution::Resolved { id: edge1, .. } = resolver.resolve_edge_in_model(
            &model1,
            std::slice::from_ref(&hist1),
            &EdgeQuery::from_ref(pref),
        )?
        else {
            return Err("failed to resolve initial edge".into());
        };

        let plane =
            SketchPlane::from_origin_axes([0.0, 0.0, 4.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])?;
        let mut sk = Sketch2d::new(plane);
        let seg_id = project_brep_edge(&mut sk, &model1, edge1, pref.into())?;
        assert!(sk.get_segment(seg_id)?.fixed);
        assert!(!sk.projected_edges[&seg_id].is_broken);
        let SketchSegmentKind::Line { start, end } = sk.get_segment(seg_id)?.kind else {
            return Err("expected projected line".into());
        };
        assert!(dist2(start, [0.0, 0.0]) < 1e-10);
        assert!(dist2(end, [10.0, 0.0]) < 1e-10);

        // Upstream width parameter grows from 10.0 to 14.0 -> associative projection updates.
        let mut model2 = BrepModel::new();
        let loop2 = ProfileLoop2d::polygon(&[[0.0, 0.0], [14.0, 0.0], [14.0, 6.0], [0.0, 6.0]])?;
        let prof2 = Profile2d::xy(loop2, Vec::new())?;
        let (_solid2, hist2) =
            extrude_profile(&mut model2, &prof2, ExtrudeConfig::new(4.0, false, origin))?;
        let PtnResolution::Resolved { id: edge2, .. } = resolver.resolve_edge_in_model(
            &model2,
            std::slice::from_ref(&hist2),
            &EdgeQuery::from_ref(pref),
        )?
        else {
            return Err("failed to resolve rebuilt edge".into());
        };

        let updated = update_projected_edges(&mut sk, &model2, std::slice::from_ref(&hist2))?;
        assert_eq!(updated, vec![seg_id]);
        assert!(!sk.projected_edges[&seg_id].is_broken);
        let SketchSegmentKind::Line { start: s2, end: e2 } = sk.get_segment(seg_id)?.kind else {
            return Err("expected updated line".into());
        };
        assert!(dist2(s2, [0.0, 0.0]) < 1e-10);
        assert!(dist2(e2, [14.0, 0.0]) < 1e-10);

        // Downstream operation deletes the referenced edge -> marked broken, never deleted/snapped.
        let mut del_hist = EvolutionHistory::new();
        del_hist.push_edge(EdgeEvolution {
            source: TopoTag::from_edge(0, edge2),
            kind: EvolutionKind::Deleted,
            results: Vec::new(),
            signature: None,
        });
        let updated_del = update_projected_edges(&mut sk, &model2, &[hist2, del_hist])?;
        assert!(updated_del.is_empty());
        assert!(sk.projected_edges[&seg_id].is_broken);
        assert!(sk.segments.contains_key(&seg_id));
        let SketchSegmentKind::Line { start: s3, end: e3 } = sk.get_segment(seg_id)?.kind else {
            return Err("expected preserved broken line".into());
        };
        assert!(dist2(s3, [0.0, 0.0]) < 1e-10);
        assert!(dist2(e3, [14.0, 0.0]) < 1e-10);
        Ok(())
    }

    #[test]
    fn oblique_circle_and_ellipse_project_to_analytic_ellipse()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut model = BrepModel::new();
        let insert_closed_curve_edge = |model: &mut BrepModel, curve: Curve| {
            let p0 = curve.eval(0.0);
            let v0 = model.vertices.insert(Vertex {
                point: p0,
                exact: None,
            });
            model.edges.insert(Edge {
                start: v0,
                end: v0,
                curve,
                t_range: (0.0, TAU),
                radial_head: None,
            })
        };

        // 1. 45-degree tilted 3D circle of radius 6.0 centered at [2, -3, 5] -> XY ellipse (a=6, b=6*cos(45)).
        let r = 6.0_f64;
        let tilt_circle = Curve::circle(
            [2.0, -3.0, 5.0],
            [0.0, -FRAC_1_SQRT_2, FRAC_1_SQRT_2],
            Some([1.0, 0.0, 0.0]),
            r,
        )?;
        let e_circle = insert_closed_curve_edge(&mut model, tilt_circle);

        // 2. 3D ellipse rotated in 3D with major radius 8.0 and minor radius 4.0 (45-deg tilted around local major axis).
        let rot = 0.5_f64;
        let major_dir = [rot.cos(), rot.sin(), 0.0];
        let minor_dir_in_xy = [-rot.sin(), rot.cos(), 0.0];
        // Normal tilted 45 deg around major_dir -> minor vector tilts 45 deg out of XY.
        let ell_axis = [
            FRAC_1_SQRT_2 * minor_dir_in_xy[0],
            FRAC_1_SQRT_2 * minor_dir_in_xy[1],
            FRAC_1_SQRT_2,
        ];
        let tilt_ellipse = Curve::ellipse([-1.0, 4.0, 2.0], ell_axis, major_dir, 8.0, 4.0)?;
        let e_ellipse = insert_closed_curve_edge(&mut model, tilt_ellipse);

        // 3. Edge-on 3D circle (axis along +X) -> projects to analytical Line on XY plane.
        let edge_on = Curve::circle([0.0, 1.0, 3.0], [1.0, 0.0, 0.0], Some([0.0, 1.0, 0.0]), 5.0)?;
        let e_edge_on = insert_closed_curve_edge(&mut model, edge_on);

        let mut sk = Sketch2d::xy();
        let origin = OriginFeature::new(22, 0);
        let seg_c = project_brep_edge(
            &mut sk,
            &model,
            e_circle,
            PersistentRef::root(origin, EntityKind::Edge, LocalRole::CapEnd { index: 0 }).into(),
        )?;
        let seg_e = project_brep_edge(
            &mut sk,
            &model,
            e_ellipse,
            PersistentRef::root(origin, EntityKind::Edge, LocalRole::CapEnd { index: 1 }).into(),
        )?;
        let seg_l = project_brep_edge(
            &mut sk,
            &model,
            e_edge_on,
            PersistentRef::root(origin, EntityKind::Edge, LocalRole::CapEnd { index: 2 }).into(),
        )?;

        let SketchSegmentKind::Ellipse {
            center: cc,
            major_end: cm,
            minor_radius: cb,
        } = sk.get_segment(seg_c)?.kind
        else {
            return Err(
                "expected tilted 3D circle to project to SketchSegmentKind::Ellipse".into(),
            );
        };
        assert!(dist2(cc, [2.0, -3.0]) < 1e-12);
        let ca = dist2(cc, cm);
        assert!((ca - r).abs() < 1e-12);
        assert!((cb - r * FRAC_PI_4.cos()).abs() < 1e-12);
        assert!(((cm[0] - cc[0]) / ca).abs() > 1.0 - 1e-12);

        let SketchSegmentKind::Ellipse {
            center: ec,
            major_end: em,
            minor_radius: eb,
        } = sk.get_segment(seg_e)?.kind
        else {
            return Err("expected 3D ellipse to project to SketchSegmentKind::Ellipse".into());
        };
        assert!(dist2(ec, [-1.0, 4.0]) < 1e-12);
        let ea = dist2(ec, em);
        assert!((ea - 8.0).abs() < 1e-12);
        assert!((eb - 4.0 * FRAC_PI_4.cos()).abs() < 1e-12);
        let ell_u = [(em[0] - ec[0]) / ea, (em[1] - ec[1]) / ea];
        let align_dot = (ell_u[0] * major_dir[0] + ell_u[1] * major_dir[1]).abs();
        assert!((align_dot - 1.0).abs() < 1e-12);

        let SketchSegmentKind::Line { start: ls, end: le } = sk.get_segment(seg_l)?.kind else {
            return Err("expected edge-on 3D circle to project to Line".into());
        };
        assert!((dist2(ls, le) - 10.0).abs() < 1e-12);
        assert!(dist2([0.5 * (ls[0] + le[0]), 0.5 * (ls[1] + le[1])], [0.0, 1.0]) < 1e-12);
        Ok(())
    }
}
