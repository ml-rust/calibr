//! Strict Persistent Topological Naming (PTN) drawing anchor resolution.

use cadr::brep::{
    BrepModel, Curve, EdgeQuery, EvolutionHistory, FaceQuery, FaceSignature, Surface, VertexQuery,
};
use calibr_model::{EntityAnchor, EntityKindDto, PtnResolution, PtnResolver};
use serde::{Deserialize, Serialize};

use crate::error::DrawError;
use crate::util::canon_f64;
use crate::view::ProjectedView;

/// Persistent topological anchor tying an annotation inside view `view_id` to a 3D B-Rep entity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrawingAnchor {
    /// Identifier of the owning [`ProjectedView`].
    pub view_id: u32,
    /// Persistent topological target inside the evaluated B-Rep solid.
    pub target: EntityAnchor,
}

impl DrawingAnchor {
    /// Constructs a [`DrawingAnchor`] targeting `target` within `view_id`.
    #[inline]
    pub const fn new(view_id: u32, target: EntityAnchor) -> Self {
        Self { view_id, target }
    }
}

/// Strictly resolved 2D sheet geometry and 3D model geometry for a [`DrawingAnchor`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ResolvedAnchor2d {
    /// Projected 2D point `[x_mm, y_mm]` in sheet coordinates.
    pub point_2d: [f64; 2],
    /// Extracted 3D reference point `[x_mm, y_mm, z_mm]` in model coordinates.
    pub point_3d: [f64; 3],
    /// Exact cylinder/cone/sphere/circle radius in millimeters when applicable.
    pub radius_mm: Option<f64>,
    /// Projected 2D unit axis/tangent/normal direction vector when non-degenerate in `view`.
    pub direction_2d: Option<[f64; 2]>,
}

/// Resolves `anchor` against live `model` and `history` inside `view` without silent fallbacks.
///
/// Fails explicitly with [`DrawError::DanglingAnchor`] whenever history is missing, the entity
/// was deleted, or surviving topology fails geometric compatibility checks.
pub fn resolve_anchor(
    anchor: &DrawingAnchor,
    model: &BrepModel,
    history: &[EvolutionHistory],
    view: &ProjectedView,
) -> Result<ResolvedAnchor2d, DrawError> {
    if anchor.view_id != view.id {
        return Err(DrawError::DanglingAnchor(format!(
            "anchor targets view {} but was resolved against view {}",
            anchor.view_id, view.id
        )));
    }

    let resolver = PtnResolver::new();
    let (point_3d, radius_mm, dir_3d) = match anchor.target.kind {
        EntityKindDto::Face => {
            let query = FaceQuery::try_from(&anchor.target)?;
            let status = resolver.resolve_face_in_model(model, history, &query)?;
            let face_id = unwrap_resolution(status, "face")?;
            let face = model.faces.get(face_id).ok_or_else(|| {
                DrawError::DanglingAnchor(format!("resolved face {face_id:?} missing from model"))
            })?;
            match &face.surface {
                Surface::Cylinder {
                    origin,
                    axis,
                    radius,
                    ..
                } => {
                    let sig = FaceSignature::from_model(model, face_id)?;
                    let rel = sub3(sig.centroid, *origin);
                    let v = dot3(rel, *axis);
                    let p3 = [
                        origin[0] + v * axis[0],
                        origin[1] + v * axis[1],
                        origin[2] + v * axis[2],
                    ];
                    (p3, Some(*radius), Some(*axis))
                }
                Surface::Cone {
                    apex,
                    axis,
                    half_angle,
                    ..
                } => {
                    let sig = FaceSignature::from_model(model, face_id)?;
                    let rel = sub3(sig.centroid, *apex);
                    let v = dot3(rel, *axis);
                    let p3 = [
                        apex[0] + v * axis[0],
                        apex[1] + v * axis[1],
                        apex[2] + v * axis[2],
                    ];
                    (p3, Some((v * half_angle.tan()).abs()), Some(*axis))
                }
                Surface::Sphere { center, radius, .. } => (*center, Some(*radius), None),
                Surface::Torus {
                    center,
                    axis,
                    major_radius,
                    ..
                } => (*center, Some(*major_radius), Some(*axis)),
                Surface::Plane { .. } | Surface::Nurbs(_) => {
                    let sig = FaceSignature::from_model(model, face_id)?;
                    (sig.centroid, None, Some(sig.normal))
                }
            }
        }
        EntityKindDto::Edge => {
            let query = EdgeQuery::try_from(&anchor.target)?;
            let status = resolver.resolve_edge_in_model(model, history, &query)?;
            let edge_id = unwrap_resolution(status, "edge")?;
            let edge = model.edges.get(edge_id).ok_or_else(|| {
                DrawError::DanglingAnchor(format!("resolved edge {edge_id:?} missing from model"))
            })?;
            match &edge.curve {
                Curve::Circle {
                    center,
                    axis,
                    radius,
                    ..
                } => (*center, Some(*radius), Some(*axis)),
                Curve::Ellipse {
                    center,
                    axis,
                    major_radius,
                    ..
                } => (*center, Some(*major_radius), Some(*axis)),
                Curve::Line { .. } | Curve::Nurbs(_) => {
                    let t_mid = 0.5 * (edge.t_range.0 + edge.t_range.1);
                    let p3 = edge.curve.try_eval(t_mid)?;
                    let dir = edge.curve.tangent(t_mid).ok();
                    (p3, None, dir)
                }
            }
        }
        EntityKindDto::Vertex => {
            let query = VertexQuery::try_from(&anchor.target)?;
            let status = resolver.resolve_vertex_in_model(model, history, &query)?;
            let vertex_id = unwrap_resolution(status, "vertex")?;
            let vertex = model.vertices.get(vertex_id).ok_or_else(|| {
                DrawError::DanglingAnchor(format!(
                    "resolved vertex {vertex_id:?} missing from model"
                ))
            })?;
            (vertex.point, None, None)
        }
    };

    let (p2_proj, _) = view.projection.project_point(point_3d)?;
    let point_2d = view.projected_to_sheet(p2_proj);

    let direction_2d = if let Some(d3) = dir_3d {
        let p_tip = [
            point_3d[0] + d3[0],
            point_3d[1] + d3[1],
            point_3d[2] + d3[2],
        ];
        if let Ok((q2_proj, _)) = view.projection.project_point(p_tip) {
            let dx = q2_proj[0] - p2_proj[0];
            let dy = q2_proj[1] - p2_proj[1];
            let len = dx.hypot(dy);
            if len > 1e-6 {
                Some([canon_f64(dx / len), canon_f64(dy / len)])
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    Ok(ResolvedAnchor2d {
        point_2d,
        point_3d: [
            canon_f64(point_3d[0]),
            canon_f64(point_3d[1]),
            canon_f64(point_3d[2]),
        ],
        radius_mm: radius_mm.map(canon_f64),
        direction_2d,
    })
}

fn unwrap_resolution<Id>(status: PtnResolution<Id>, label: &str) -> Result<Id, DrawError> {
    match status {
        PtnResolution::Resolved { id, .. } => Ok(id),
        PtnResolution::Deleted { at_step } => Err(DrawError::DanglingAnchor(format!(
            "{label} anchor deleted at modeling history step {at_step}"
        ))),
        PtnResolution::MissingHistory => Err(DrawError::DanglingAnchor(format!(
            "missing evolution history for {label} anchor"
        ))),
        PtnResolution::IncompatibleGeometry => Err(DrawError::DanglingAnchor(format!(
            "surviving {label} candidates failed geometric compatibility checks"
        ))),
    }
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
