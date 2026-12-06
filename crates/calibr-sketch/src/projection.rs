//! Associative projection of 3D B-Rep edges onto sketch planes and PTN updates.

use std::f64::consts::TAU;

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
            radius,
            ..
        } => {
            let normal = plane.normal();
            let axis_dot = axis[0] * normal[0] + axis[1] * normal[1] + axis[2] * normal[2];
            if axis_dot.abs() >= 1.0 - 1e-6 {
                let c2 = plane.project_point(*center);
                let span = t1 - t0;
                if (span - TAU).abs() <= 1e-9 {
                    return Ok(SketchSegmentKind::Circle {
                        center: c2,
                        radius: *radius,
                    });
                }
                let p0 = plane.project_point(edge_data.curve.try_eval(t0)?);
                let start_angle = (p0[1] - c2[1]).atan2(p0[0] - c2[0]);
                let sweep = if axis_dot >= 0.0 { span } else { -span };
                return Ok(SketchSegmentKind::Arc {
                    center: c2,
                    radius: *radius,
                    start_angle,
                    sweep,
                });
            }
            project_sampled_curve(plane, &edge_data.curve, t0, t1)
        }
        Curve::Ellipse { .. } | Curve::Nurbs(_) => {
            project_sampled_curve(plane, &edge_data.curve, t0, t1)
        }
    }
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
    use cadr::brep::{
        BrepModel, EdgeEvolution, EdgeQuery, EntityKind, EvolutionHistory, EvolutionKind,
        ExtrudeConfig, LocalRole, OriginFeature, PersistentRef, Profile2d, ProfileLoop2d, TopoTag,
        extrude_profile,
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
}
