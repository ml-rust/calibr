//! Deterministic constraint-icon placement, spatial clustering, and zoom-level LOD culling.

use std::cmp::Reverse;
use std::f64::consts::FRAC_PI_4;

use serde::{Deserialize, Serialize};

use crate::constraints::SketchConstraint;
use crate::geometry::{Sketch2d, SketchSegmentKind, dist2};
use crate::ids::{SketchConstraintId, SketchEntityRef};

/// Level-of-detail visibility tier for a rendered constraint glyph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum IconLodTier {
    /// Full glyph and badge rendered with per-cluster fan offsets.
    Full,
    /// Compact mode showing at most one primary glyph per spatial cluster.
    Compact,
    /// Culled from display due to zoom level, cluster density, or `max_visible` limit.
    Hidden,
}

/// Screen-space/sketch-space placement and LOD classification for a single constraint icon.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConstraintIcon {
    /// Associated sketch constraint identifier.
    pub constraint_id: SketchConstraintId,
    /// Base anchor point `[u, v]` in sketch coordinates.
    pub anchor_uv: [f64; 2],
    /// De-overlapping layout offset `[du, dv]` in sketch coordinates within the cluster.
    pub offset_uv: [f64; 2],
    /// Relative visual priority (`0..=255`, higher is preserved first under culling).
    pub priority: u8,
    /// Assigned visibility tier after zoom and density culling.
    pub lod: IconLodTier,
    /// Deterministic spatial cluster identifier grouping nearby icons.
    pub cluster_id: u32,
}

/// Viewport and zoom parameters driving [`compute_constraint_icons`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IconCullConfig {
    /// Minimum visible sketch-space bounds `[u_min, v_min]`.
    pub viewport_min_uv: [f64; 2],
    /// Maximum visible sketch-space bounds `[u_max, v_max]`.
    pub viewport_max_uv: [f64; 2],
    /// Current zoom scale in screen pixels per sketch coordinate unit.
    pub pixels_per_unit: f64,
    /// Maximum number of non-hidden icons permitted simultaneously in the viewport.
    pub max_visible: usize,
}

impl Default for IconCullConfig {
    fn default() -> Self {
        Self {
            viewport_min_uv: [-100.0, -100.0],
            viewport_max_uv: [100.0, 100.0],
            pixels_per_unit: 40.0,
            max_visible: 64,
        }
    }
}

/// Computes deterministic constraint icons inside the configured viewport, grouping nearby
/// anchors into spatial clusters and applying zoom-level LOD and `max_visible` culling.
pub fn compute_constraint_icons(sketch: &Sketch2d, cfg: &IconCullConfig) -> Vec<ConstraintIcon> {
    let min_u = cfg.viewport_min_uv[0].min(cfg.viewport_max_uv[0]);
    let max_u = cfg.viewport_min_uv[0].max(cfg.viewport_max_uv[0]);
    let min_v = cfg.viewport_min_uv[1].min(cfg.viewport_max_uv[1]);
    let max_v = cfg.viewport_min_uv[1].max(cfg.viewport_max_uv[1]);

    if !min_u.is_finite() || !max_u.is_finite() || !min_v.is_finite() || !max_v.is_finite() {
        return Vec::new();
    }

    let ppu = if cfg.pixels_per_unit.is_finite() && cfg.pixels_per_unit > 0.0 {
        cfg.pixels_per_unit
    } else {
        0.0
    };

    let base_lod = if ppu < 4.0 {
        IconLodTier::Hidden
    } else if ppu < 20.0 {
        IconLodTier::Compact
    } else {
        IconLodTier::Full
    };

    let mut candidates = Vec::new();
    for (&cid, entry) in &sketch.constraints {
        if !entry.enabled {
            continue;
        }
        let Some(anchor_uv) = constraint_anchor(sketch, &entry.constraint) else {
            continue;
        };
        if !anchor_uv[0].is_finite() || !anchor_uv[1].is_finite() {
            continue;
        }
        if anchor_uv[0] < min_u
            || anchor_uv[0] > max_u
            || anchor_uv[1] < min_v
            || anchor_uv[1] > max_v
        {
            continue;
        }
        let priority = constraint_priority(&entry.constraint);
        candidates.push((cid, anchor_uv, priority));
    }

    candidates.sort_by_key(|&(cid, _, prio)| (Reverse(prio), cid));

    let cluster_radius = if ppu > 1e-6 { 18.0 / ppu } else { 1.0 };
    let step_uv = if ppu > 1e-6 { 16.0 / ppu } else { 0.0 };

    struct Cluster {
        center: [f64; 2],
        count: usize,
    }
    let mut clusters: Vec<Cluster> = Vec::new();
    let mut icons = Vec::with_capacity(candidates.len());
    let mut visible_count = 0usize;

    for (cid, anchor_uv, priority) in candidates {
        let mut matched_cluster = None;
        for (idx, cluster) in clusters.iter().enumerate() {
            if dist2(anchor_uv, cluster.center) <= cluster_radius {
                matched_cluster = Some(idx);
                break;
            }
        }
        let cluster_idx = match matched_cluster {
            Some(idx) => idx,
            None => {
                clusters.push(Cluster {
                    center: anchor_uv,
                    count: 0,
                });
                clusters.len() - 1
            }
        };

        let slot = clusters[cluster_idx].count;
        clusters[cluster_idx].count += 1;

        let offset_uv = if slot == 0 {
            [0.0, 0.0]
        } else {
            [((slot % 3) as f64) * step_uv, ((slot / 3) as f64) * step_uv]
        };

        let cluster_cap = match base_lod {
            IconLodTier::Full => 4usize,
            IconLodTier::Compact => 1usize,
            IconLodTier::Hidden => 0usize,
        };

        let lod = if slot < cluster_cap && visible_count < cfg.max_visible {
            visible_count += 1;
            base_lod
        } else {
            IconLodTier::Hidden
        };

        icons.push(ConstraintIcon {
            constraint_id: cid,
            anchor_uv,
            offset_uv,
            priority,
            lod,
            cluster_id: cluster_idx as u32,
        });
    }

    icons.sort_by_key(|icon| icon.constraint_id);
    icons
}

#[inline]
const fn constraint_priority(c: &SketchConstraint) -> u8 {
    match c {
        SketchConstraint::Fixed(_) => 100,
        SketchConstraint::Distance(_, _, _)
        | SketchConstraint::HorizontalDistance(_, _, _)
        | SketchConstraint::VerticalDistance(_, _, _)
        | SketchConstraint::Radius(_, _)
        | SketchConstraint::Diameter(_, _)
        | SketchConstraint::Angle(_, _, _) => 90,
        SketchConstraint::Coincident(_, _) => 80,
        SketchConstraint::Tangent(_, _) | SketchConstraint::Concentric(_, _) => 75,
        SketchConstraint::Perpendicular(_, _) | SketchConstraint::Parallel(_, _) => 70,
        SketchConstraint::Horizontal(_) | SketchConstraint::Vertical(_) => 65,
        SketchConstraint::EqualLength(_, _)
        | SketchConstraint::EqualRadius(_, _)
        | SketchConstraint::Midpoint(_, _)
        | SketchConstraint::Symmetric(_, _, _) => 60,
        SketchConstraint::PointOnLine(_, _) | SketchConstraint::PointOnCircle(_, _) => 55,
    }
}

fn constraint_anchor(sketch: &Sketch2d, c: &SketchConstraint) -> Option<[f64; 2]> {
    let seg_mid = |sid| sketch.get_segment(sid).ok()?.kind.midpoint().ok();
    match *c {
        SketchConstraint::Fixed(SketchEntityRef::Point(pid)) => {
            sketch.get_point(pid).ok().map(|p| p.xy)
        }
        SketchConstraint::Fixed(SketchEntityRef::Segment(sid)) => seg_mid(sid),
        SketchConstraint::Coincident(a, b)
        | SketchConstraint::Distance(a, b, _)
        | SketchConstraint::HorizontalDistance(a, b, _)
        | SketchConstraint::VerticalDistance(a, b, _) => {
            let pa = sketch.resolve_point_handle(a).ok()?;
            let pb = sketch.resolve_point_handle(b).ok()?;
            Some([0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])])
        }
        SketchConstraint::Horizontal(sid) | SketchConstraint::Vertical(sid) => seg_mid(sid),
        SketchConstraint::Parallel(a, b)
        | SketchConstraint::Perpendicular(a, b)
        | SketchConstraint::Angle(a, b, _)
        | SketchConstraint::Tangent(a, b)
        | SketchConstraint::EqualLength(a, b)
        | SketchConstraint::EqualRadius(a, b) => {
            let ma = seg_mid(a)?;
            let mb = seg_mid(b)?;
            Some([0.5 * (ma[0] + mb[0]), 0.5 * (ma[1] + mb[1])])
        }
        SketchConstraint::Concentric(a, b) => {
            let ca = sketch.get_segment(a).ok()?.kind.center_point();
            let cb = sketch.get_segment(b).ok()?.kind.center_point();
            ca.or(cb)
        }
        SketchConstraint::PointOnLine(h, _)
        | SketchConstraint::PointOnCircle(h, _)
        | SketchConstraint::Midpoint(h, _) => sketch.resolve_point_handle(h).ok(),
        SketchConstraint::Symmetric(a, b, _) => {
            let pa = sketch.resolve_point_handle(a).ok()?;
            let pb = sketch.resolve_point_handle(b).ok()?;
            Some([0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])])
        }
        SketchConstraint::Radius(sid, _) | SketchConstraint::Diameter(sid, _) => {
            let seg = sketch.get_segment(sid).ok()?;
            match &seg.kind {
                SketchSegmentKind::Circle { center, radius } => {
                    let (s, c) = FRAC_PI_4.sin_cos();
                    Some([center[0] + radius * c, center[1] + radius * s])
                }
                _ => seg.kind.midpoint().ok(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{IconCullConfig, IconLodTier, compute_constraint_icons};
    use crate::constraints::SketchConstraint;
    use crate::error::SketchError;
    use crate::geometry::Sketch2d;
    use crate::ids::{PointHandle, SketchEntityRef};

    #[test]
    fn constraint_icons_cluster_cull_and_order_deterministically() -> Result<(), SketchError> {
        let mut sk = Sketch2d::xy();
        let p0 = sk.add_point([0.0, 0.0], true, false)?;
        let l0 = sk.add_line([0.0, 0.0], [10.0, 0.0], false, false)?;
        let l1 = sk.add_line([10.0, 0.0], [10.0, 6.0], false, false)?;
        let l_far = sk.add_line([500.0, 500.0], [510.0, 500.0], false, false)?;

        // Co-located constraints around [5, 0] / [0, 0].
        sk.add_constraint(SketchConstraint::Fixed(SketchEntityRef::Point(p0)))?;
        sk.add_constraint(SketchConstraint::Horizontal(l0))?;
        sk.add_constraint(SketchConstraint::Distance(
            PointHandle::SegmentStart(l0),
            PointHandle::SegmentEnd(l0),
            10.0,
        ))?;
        sk.add_constraint(SketchConstraint::Vertical(l1))?;
        sk.add_constraint(SketchConstraint::Horizontal(l_far))?;

        let cfg_full = IconCullConfig {
            viewport_min_uv: [-20.0, -20.0],
            viewport_max_uv: [20.0, 20.0],
            pixels_per_unit: 40.0,
            max_visible: 3,
        };
        let icons_a = compute_constraint_icons(&sk, &cfg_full);
        let icons_b = compute_constraint_icons(&sk, &cfg_full);
        assert_eq!(icons_a, icons_b);
        // Out-of-viewport l_far is culled.
        assert_eq!(icons_a.len(), 4);
        let visible_full = icons_a
            .iter()
            .filter(|i| i.lod != IconLodTier::Hidden)
            .count();
        assert_eq!(visible_full, 3);
        assert!(icons_a.iter().any(|i| i.lod == IconLodTier::Full));

        // Overlapping icons at [5, 0] share cluster_id and receive distinct offsets.
        let horiz = icons_a
            .iter()
            .find(|i| (i.anchor_uv[0] - 5.0).abs() < 1e-9 && i.priority == 65)
            .ok_or_else(|| SketchError::UnknownEntity("missing horizontal icon".to_string()))?;
        let dist_icon = icons_a
            .iter()
            .find(|i| (i.anchor_uv[0] - 5.0).abs() < 1e-9 && i.priority == 90)
            .ok_or_else(|| SketchError::UnknownEntity("missing distance icon".to_string()))?;
        assert_eq!(horiz.cluster_id, dist_icon.cluster_id);
        assert_ne!(horiz.offset_uv, dist_icon.offset_uv);

        // Compact zoom shows 1 icon per cluster; hidden zoom hides all.
        let cfg_compact = IconCullConfig {
            pixels_per_unit: 10.0,
            max_visible: 64,
            ..cfg_full
        };
        let compact = compute_constraint_icons(&sk, &cfg_compact);
        assert!(compact.iter().any(|i| i.lod == IconLodTier::Compact));
        assert!(compact.iter().any(|i| i.lod == IconLodTier::Hidden));

        let cfg_hidden = IconCullConfig {
            pixels_per_unit: 1.0,
            max_visible: 64,
            ..cfg_full
        };
        let hidden = compute_constraint_icons(&sk, &cfg_hidden);
        assert!(hidden.iter().all(|i| i.lod == IconLodTier::Hidden));
        Ok(())
    }
}
