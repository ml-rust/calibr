//! Watertight shrinkwrap and bounding-envelope substitute LOD generation for assemblies.

use std::collections::BTreeSet;

use cadr::brep::{
    BrepModel, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, SolidId, TessellationLod,
    extrude_profile, tessellate_solid,
};
use serde::{Deserialize, Serialize};

use crate::error::AssemblyError;
use crate::math::{add3, dot3, scale3};

/// Envelope construction strategy used by [`simplify_solid_shrinkwrap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SimplifyStrategy {
    /// Axis-aligned watertight bounding-envelope box (`6` faces, `12` triangles).
    BoundingBox,
    /// Principal-axis oriented watertight bounding box (`6` faces, `12` triangles).
    OrientedBox,
    /// Watertight 2D convex-hull extruded prism removing internal voids, holes, and concave cavities.
    ConvexPrismEnvelope,
}

/// Configuration parameters for [`simplify_solid_shrinkwrap`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SimplifyConfig {
    /// Substitute envelope generation strategy.
    pub strategy: SimplifyStrategy,
    /// Optional outward envelope margin in millimetres (`>= 0.0`).
    pub envelope_padding_mm: f64,
    /// Minimum cavity diameter threshold in millimetres (`>= 0.0`); cavities below this threshold are sealed.
    pub remove_cavities_below_mm: f64,
}

impl Default for SimplifyConfig {
    fn default() -> Self {
        Self {
            strategy: SimplifyStrategy::BoundingBox,
            envelope_padding_mm: 0.0,
            remove_cavities_below_mm: 10.0,
        }
    }
}

/// Quantitative simplification report comparing the original solid and its shrinkwrap substitute.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SimplifyReport {
    /// Total B-Rep face count on the original solid.
    pub original_faces: usize,
    /// Total B-Rep face count on the simplified substitute solid.
    pub simplified_faces: usize,
    /// Tessellated triangle count on the original solid.
    pub original_triangles: usize,
    /// Tessellated triangle count on the simplified substitute solid.
    pub simplified_triangles: usize,
    /// Number of internal void shells eliminated from the original solid.
    pub removed_void_shells: usize,
    /// Face count reduction ratio `1.0 - (simplified_faces / original_faces)`.
    pub face_reduction_ratio: f64,
    /// Triangle count reduction ratio `1.0 - (simplified_triangles / original_triangles)`.
    pub triangle_reduction_ratio: f64,
    /// Volume of the original solid in `mm^3`.
    pub original_volume_mm3: f64,
    /// Volume of the simplified substitute solid in `mm^3`.
    pub simplified_volume_mm3: f64,
}

/// Generates a watertight simplified substitute LOD solid from `(model, solid)` using `cfg`,
/// removing internal voids and small cavities and reporting face and triangle reduction metrics.
pub fn simplify_solid_shrinkwrap(
    model: &BrepModel,
    solid: SolidId,
    cfg: &SimplifyConfig,
) -> Result<(BrepModel, SolidId, SimplifyReport), AssemblyError> {
    if !cfg.envelope_padding_mm.is_finite() || cfg.envelope_padding_mm < 0.0 {
        return Err(AssemblyError::InvalidParameter(format!(
            "envelope_padding_mm must be finite and non-negative, got {}",
            cfg.envelope_padding_mm
        )));
    }
    if !cfg.remove_cavities_below_mm.is_finite() || cfg.remove_cavities_below_mm < 0.0 {
        return Err(AssemblyError::InvalidParameter(format!(
            "remove_cavities_below_mm must be finite and non-negative, got {}",
            cfg.remove_cavities_below_mm
        )));
    }

    let solid_rec = model.solids.get(solid).ok_or_else(|| {
        AssemblyError::InvalidParameter(format!("solid {solid:?} does not exist in BrepModel"))
    })?;
    let original_faces = count_solid_faces(model, solid);
    let removed_void_shells = solid_rec.inner_shells.len();
    let orig_mp = model.mass_properties(solid, 1.0)?;
    let orig_tess = tessellate_solid(model, solid, TessellationLod::Fine)?;
    let original_triangles = orig_tess.welded_triangles.len();

    let (simp_model, simp_solid) = match cfg.strategy {
        SimplifyStrategy::BoundingBox => {
            build_aabb_solid(orig_mp.bounding_box, cfg.envelope_padding_mm)?
        }
        SimplifyStrategy::OrientedBox => build_obb_solid(
            &orig_tess.welded_positions,
            orig_mp.principal_axes,
            orig_mp.bounding_box,
            cfg.envelope_padding_mm,
        )?,
        SimplifyStrategy::ConvexPrismEnvelope => build_convex_prism_solid(
            &orig_tess.welded_positions,
            orig_mp.bounding_box,
            cfg.envelope_padding_mm,
        )?,
    };

    let _ = simp_model.check_manifold_and_euler(simp_solid)?;
    let simp_mp = simp_model.mass_properties(simp_solid, 1.0)?;
    let simplified_faces = count_solid_faces(&simp_model, simp_solid);
    let simp_tess = tessellate_solid(&simp_model, simp_solid, TessellationLod::Fine)?;
    let simplified_triangles = simp_tess.welded_triangles.len();

    let face_reduction_ratio = if original_faces == 0 {
        0.0
    } else {
        1.0 - (simplified_faces as f64) / (original_faces as f64)
    };
    let triangle_reduction_ratio = if original_triangles == 0 {
        0.0
    } else {
        1.0 - (simplified_triangles as f64) / (original_triangles as f64)
    };

    Ok((
        simp_model,
        simp_solid,
        SimplifyReport {
            original_faces,
            simplified_faces,
            original_triangles,
            simplified_triangles,
            removed_void_shells,
            face_reduction_ratio,
            triangle_reduction_ratio,
            original_volume_mm3: orig_mp.volume,
            simplified_volume_mm3: simp_mp.volume,
        },
    ))
}

fn count_solid_faces(model: &BrepModel, solid_id: SolidId) -> usize {
    let Some(solid) = model.solids.get(solid_id) else {
        return 0;
    };
    let mut faces = BTreeSet::new();
    if let Some(sh) = model.shells.get(solid.outer_shell) {
        faces.extend(sh.faces.iter().copied());
    }
    for &sh_id in &solid.inner_shells {
        if let Some(sh) = model.shells.get(sh_id) {
            faces.extend(sh.faces.iter().copied());
        }
    }
    faces.len()
}

fn build_aabb_solid(
    bbox: ([f64; 3], [f64; 3]),
    pad: f64,
) -> Result<(BrepModel, SolidId), AssemblyError> {
    let bmin = [bbox.0[0] - pad, bbox.0[1] - pad, bbox.0[2] - pad];
    let bmax = [bbox.1[0] + pad, bbox.1[1] + pad, bbox.1[2] + pad];
    let mut model = BrepModel::new();
    let solid = model.make_box(bmin, bmax)?;
    Ok((model, solid))
}

fn build_obb_solid(
    points: &[[f64; 3]],
    axes: [[f64; 3]; 3],
    fallback_bbox: ([f64; 3], [f64; 3]),
    pad: f64,
) -> Result<(BrepModel, SolidId), AssemblyError> {
    if points.is_empty() {
        return build_aabb_solid(fallback_bbox, pad);
    }
    let e0 = axes[0];
    let e1 = axes[1];
    let e2 = axes[2];

    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for &p in points {
        let coords = [dot3(p, e0), dot3(p, e1), dot3(p, e2)];
        for k in 0..3 {
            mn[k] = mn[k].min(coords[k]);
            mx[k] = mx[k].max(coords[k]);
        }
    }
    for k in 0..3 {
        mn[k] -= pad;
        mx[k] += pad;
        if !mn[k].is_finite() || !mx[k].is_finite() || (mx[k] - mn[k]) <= 1e-9 {
            return build_aabb_solid(fallback_bbox, pad);
        }
    }

    let origin = add3(
        add3(scale3(e0, mn[0]), scale3(e1, mn[1])),
        scale3(e2, mn[2]),
    );
    let dx = mx[0] - mn[0];
    let dy = mx[1] - mn[1];
    let dz = mx[2] - mn[2];

    let loop2 = ProfileLoop2d::polygon(&[[0.0, 0.0], [dx, 0.0], [dx, dy], [0.0, dy]])?;
    let prof = Profile2d::new(origin, e0, e1, loop2, Vec::new())?;
    let mut model = BrepModel::new();
    let (solid, _) = extrude_profile(
        &mut model,
        &prof,
        ExtrudeConfig::new(dz, false, OriginFeature::new(1, 0)),
    )?;
    Ok((model, solid))
}

fn build_convex_prism_solid(
    points: &[[f64; 3]],
    fallback_bbox: ([f64; 3], [f64; 3]),
    pad: f64,
) -> Result<(BrepModel, SolidId), AssemblyError> {
    if points.len() < 3 {
        return build_aabb_solid(fallback_bbox, pad);
    }
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    let mut pts_2d: Vec<[f64; 2]> = Vec::with_capacity(points.len());
    for &p in points {
        z_min = z_min.min(p[2]);
        z_max = z_max.max(p[2]);
        pts_2d.push([p[0], p[1]]);
    }
    let dz = (z_max - z_min) + 2.0 * pad;
    if !dz.is_finite() || dz <= 1e-9 {
        return build_aabb_solid(fallback_bbox, pad);
    }

    let mut hull = convex_hull_2d(pts_2d);
    if hull.len() < 3 {
        return build_aabb_solid(fallback_bbox, pad);
    }
    if pad > 0.0 {
        hull = offset_convex_polygon_outward(&hull, pad);
    }
    let loop2 = ProfileLoop2d::polygon(&hull)?;
    let prof = Profile2d::new(
        [0.0, 0.0, z_min - pad],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        loop2,
        Vec::new(),
    )?;
    let mut model = BrepModel::new();
    let (solid, _) = extrude_profile(
        &mut model,
        &prof,
        ExtrudeConfig::new(dz, false, OriginFeature::new(1, 0)),
    )?;
    Ok((model, solid))
}

fn cross2(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// Andrew's monotone chain 2D convex hull returning strictly CCW vertices with collinear points removed.
fn convex_hull_2d(mut pts: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    pts.dedup_by(|a, b| (a[0] - b[0]).abs() <= 1e-9 && (a[1] - b[1]).abs() <= 1e-9);
    if pts.len() < 3 {
        return pts;
    }

    let mut lower: Vec<[f64; 2]> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross2(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 1e-9
        {
            lower.pop();
        }
        lower.push(p);
    }

    let mut upper: Vec<[f64; 2]> = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross2(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 1e-9
        {
            upper.pop();
        }
        upper.push(p);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn offset_convex_polygon_outward(poly: &[[f64; 2]], pad: f64) -> Vec<[f64; 2]> {
    let n = poly.len();
    if n < 3 {
        return poly.to_vec();
    }
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    for &[x, y] in poly {
        cx += x;
        cy += y;
    }
    cx /= n as f64;
    cy /= n as f64;

    poly.iter()
        .map(|&[x, y]| {
            let dx = x - cx;
            let dy = y - cy;
            let len = dx.hypot(dy).max(1e-12);
            [x + pad * (dx / len), y + pad * (dy / len)]
        })
        .collect()
}
