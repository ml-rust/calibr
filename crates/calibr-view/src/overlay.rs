//! Retained 2D viewport overlay draw list for active sketches, profiles, constraints, and callouts.

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_4, PI};

use cadr::brep::{ProfileLoop2d, ProfileSegment2d};
use calibr_sketch::{
    ConflictKind, EntityDofStatus, IconCullConfig, IconLodTier, Sketch2d, SketchConstraint,
    SketchConstraintId, SketchEntityRef, SketchError, analyze_sketch, compute_constraint_icons,
    extract_profiles,
};
use serde::{Deserialize, Serialize};

use crate::camera::{OrbitCamera, add3, dot3, is_finite3, normalize_or, scale3, sub3};
pub use crate::gizmo::gizmo_handles_to_overlay_lines;
use crate::measure::{MeasurePrecision, MeasureResult, format_distance};
use crate::scene::OverlayLine3d;
use crate::theme::{ThemeMode, ThemePalette};

/// Geometric or diagnostic glyph kind for [`OverlayPrimitive::Badge`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BadgeKind {
    /// Fixed anchor constraint.
    Fixed,
    /// Point coincidence constraint.
    Coincident,
    /// Linear distance dimension constraint.
    Distance,
    /// Horizontal distance dimension constraint.
    HorizontalDistance,
    /// Vertical distance dimension constraint.
    VerticalDistance,
    /// Horizontal alignment constraint.
    Horizontal,
    /// Vertical alignment constraint.
    Vertical,
    /// Parallel lines constraint.
    Parallel,
    /// Perpendicular lines constraint.
    Perpendicular,
    /// Angular dimension constraint.
    Angle,
    /// Point-on-line or point-on-circle constraint.
    PointOnEntity,
    /// Tangency constraint.
    Tangent,
    /// Equal length or equal radius constraint.
    Equal,
    /// Concentric arcs or circles constraint.
    Concentric,
    /// Midpoint constraint.
    Midpoint,
    /// Mirror symmetry constraint.
    Symmetric,
    /// Radius dimension constraint.
    Radius,
    /// Diameter dimension constraint.
    Diameter,
    /// Broken associative projected B-Rep reference warning.
    BrokenProjection,
}

/// Screen-space retained 2D overlay primitive rendered on top of the 3D scene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum OverlayPrimitive {
    /// Screen-space line segment `[px]`.
    Line {
        /// Start pixel `[x, y]`.
        start: [f32; 2],
        /// End pixel `[x, y]`.
        end: [f32; 2],
        /// Normalized sRGB RGBA color.
        color: [f32; 4],
        /// Stroke width in logical pixels.
        width: f32,
        /// Dashed pattern flag (used for construction geometry and extension lines).
        dashed: bool,
    },
    /// Screen-space polyline `[px]`.
    Polyline {
        /// Ordered pixel vertices.
        points: Vec<[f32; 2]>,
        /// Connects last vertex back to first when `true`.
        closed: bool,
        /// Normalized sRGB RGBA color.
        color: [f32; 4],
        /// Stroke width in logical pixels.
        width: f32,
        /// Dashed pattern flag.
        dashed: bool,
    },
    /// Screen-space circle outline or filled disc `[px]`.
    Circle {
        /// Center pixel `[x, y]`.
        center: [f32; 2],
        /// Radius in logical pixels.
        radius: f32,
        /// Normalized sRGB RGBA color.
        color: [f32; 4],
        /// Stroke width when `filled == false`.
        width: f32,
        /// Draws a solid disc when `true`, or an outline ring when `false`.
        filled: bool,
    },
    /// Filled planar 2D polygon with optional interior holes (e.g., closed sketch profiles).
    PolygonFill {
        /// Outer boundary ring in logical pixels.
        outer: Vec<[f32; 2]>,
        /// Zero or more interior hole rings in logical pixels.
        holes: Vec<Vec<[f32; 2]>>,
        /// Normalized sRGB RGBA fill color.
        color: [f32; 4],
    },
    /// Measurement or dimension callout with witness endpoints and formatted text label.
    DimensionCallout {
        /// First witness anchor in logical pixels.
        anchor_a: [f32; 2],
        /// Second witness anchor in logical pixels.
        anchor_b: [f32; 2],
        /// Label placement point in logical pixels.
        text_pos: [f32; 2],
        /// Formatted measurement label string.
        label: String,
        /// Normalized sRGB RGBA ink color.
        color: [f32; 4],
    },
    /// Screen-space RGB coordinate axis triad widget.
    TriadGizmo {
        /// Origin pixel `[x, y]`.
        origin: [f32; 2],
        /// `+X` tip pixel `[x, y]`.
        x_tip: [f32; 2],
        /// `+Y` tip pixel `[x, y]`.
        y_tip: [f32; 2],
        /// `+Z` tip pixel `[x, y]`.
        z_tip: [f32; 2],
    },
    /// Compact constraint or diagnostic badge centered at `pos`.
    Badge {
        /// Screen-space badge center `[x, y]`.
        pos: [f32; 2],
        /// Symbolic badge type.
        kind: BadgeKind,
        /// Normalized sRGB RGBA badge tint.
        color: [f32; 4],
        /// Compact LOD rendering toggle.
        compact: bool,
    },
}

/// Retained 2D overlay draw list layered cleanly over the 3D CAD viewport.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct OverlayScene {
    /// Ordered screen-space draw primitives.
    pub primitives: Vec<OverlayPrimitive>,
}

impl OverlayScene {
    /// Creates an empty [`OverlayScene`].
    #[inline]
    pub const fn new() -> Self {
        Self {
            primitives: Vec::new(),
        }
    }

    /// Removes all primitives from the overlay list.
    #[inline]
    pub fn clear(&mut self) {
        self.primitives.clear();
    }

    /// Appends a single [`OverlayPrimitive`] to the overlay draw list.
    #[inline]
    pub fn push(&mut self, prim: OverlayPrimitive) {
        self.primitives.push(prim);
    }

    /// Builds an [`OverlayScene`] for an active [`Sketch2d`] using constraint DOF diagnostics,
    /// extracted closed profile fills, broken projection markers, and LOD-culled constraint icons.
    pub fn from_sketch(
        sketch: &Sketch2d,
        camera: &OrbitCamera,
        width: u32,
        height: u32,
        theme: ThemeMode,
        diag_tol: f64,
        icon_cfg: &IconCullConfig,
    ) -> Result<Self, SketchError> {
        let mut scene = Self::new();
        if width == 0 || height == 0 {
            return Ok(scene);
        }

        let palette = ThemePalette::for_mode(theme);
        let diag = analyze_sketch(sketch, diag_tol)?;

        let mut constraint_conflict: BTreeMap<SketchConstraintId, ConflictKind> = BTreeMap::new();
        for c_diag in &diag.conflicts {
            constraint_conflict
                .entry(c_diag.id)
                .and_modify(|prev| {
                    if c_diag.kind == ConflictKind::Inconsistent {
                        *prev = ConflictKind::Inconsistent;
                    }
                })
                .or_insert(c_diag.kind);
        }

        let mut entity_conflict: BTreeMap<SketchEntityRef, ConflictKind> = BTreeMap::new();
        for (&cid, kind) in &constraint_conflict {
            let Some(entry) = sketch.constraints.get(&cid) else {
                continue;
            };
            for er in sketch
                .points
                .keys()
                .copied()
                .map(SketchEntityRef::Point)
                .chain(
                    sketch
                        .segments
                        .keys()
                        .copied()
                        .map(SketchEntityRef::Segment),
                )
            {
                if entry.constraint.references_entity(er) {
                    entity_conflict
                        .entry(er)
                        .and_modify(|prev| {
                            if *kind == ConflictKind::Inconsistent {
                                *prev = ConflictKind::Inconsistent;
                            }
                        })
                        .or_insert(*kind);
                }
            }
        }

        // 1. Closed profile cyan tint fills (skip gracefully when sketch is still open).
        match extract_profiles(sketch) {
            Ok(profiles) => {
                for region in profiles {
                    if let Some(outer) =
                        project_profile_loop(&region.profile.outer, sketch, camera, width, height)
                    {
                        let mut holes = Vec::new();
                        for h in &region.profile.holes {
                            if let Some(hole_pts) =
                                project_profile_loop(h, sketch, camera, width, height)
                            {
                                holes.push(hole_pts);
                            }
                        }
                        scene.push(OverlayPrimitive::PolygonFill {
                            outer,
                            holes,
                            color: palette.sketch_profile_fill,
                        });
                    }
                }
            }
            Err(SketchError::NoClosedProfile) => {}
            Err(err) => return Err(err),
        }

        // 2. Sketch curve and line segments colored by DOF status / broken projection.
        for (&sid, seg) in &sketch.segments {
            let is_broken = sketch
                .projected_edges
                .get(&sid)
                .is_some_and(|proj| proj.is_broken);
            let color = if is_broken {
                palette.sketch_broken
            } else if seg.is_construction {
                palette.sketch_construction
            } else {
                entity_color(
                    SketchEntityRef::Segment(sid),
                    &diag.entity_status,
                    &entity_conflict,
                    &palette,
                )
            };

            let stroke_w = if seg.is_construction { 1.25 } else { 2.0 };
            let (uv_pts, closed) = seg.kind.sample_polyline(32)?;
            let mut px_pts = Vec::with_capacity(uv_pts.len());
            let mut all_visible = !uv_pts.is_empty();
            for uv in uv_pts {
                let p3 = sketch.plane.lift_point(uv);
                if let Some(px) = camera.project_point(p3, width, height) {
                    px_pts.push([px[0], px[1]]);
                } else {
                    all_visible = false;
                    break;
                }
            }
            if all_visible {
                if is_broken {
                    let badge_pos = if px_pts.len() == 2 {
                        [
                            0.5 * (px_pts[0][0] + px_pts[1][0]),
                            0.5 * (px_pts[0][1] + px_pts[1][1]),
                        ]
                    } else if closed {
                        px_pts[0]
                    } else {
                        px_pts[px_pts.len() / 2]
                    };
                    scene.push(OverlayPrimitive::Badge {
                        pos: badge_pos,
                        kind: BadgeKind::BrokenProjection,
                        color: palette.sketch_broken,
                        compact: false,
                    });
                }
                if px_pts.len() == 2 && !closed {
                    scene.push(OverlayPrimitive::Line {
                        start: px_pts[0],
                        end: px_pts[1],
                        color,
                        width: stroke_w,
                        dashed: seg.is_construction,
                    });
                } else {
                    scene.push(OverlayPrimitive::Polyline {
                        points: px_pts,
                        closed,
                        color,
                        width: stroke_w,
                        dashed: seg.is_construction,
                    });
                }
            }
        }

        // 3. Standalone sketch points.
        for (&pid, pt) in &sketch.points {
            let color = entity_color(
                SketchEntityRef::Point(pid),
                &diag.entity_status,
                &entity_conflict,
                &palette,
            );
            let p3 = sketch.plane.lift_point(pt.xy);
            if let Some(px) = camera.project_point(p3, width, height) {
                scene.push(OverlayPrimitive::Circle {
                    center: [px[0], px[1]],
                    radius: if pt.is_construction { 2.0 } else { 2.75 },
                    color,
                    width: 1.0,
                    filled: true,
                });
            }
        }

        // 4. LOD-culled constraint badges (geometric) and dimensional callouts.
        for icon in compute_constraint_icons(sketch, icon_cfg) {
            if icon.lod == IconLodTier::Hidden {
                continue;
            }
            let Some(entry) = sketch.constraints.get(&icon.constraint_id) else {
                continue;
            };
            if is_dimensional_constraint(&entry.constraint) {
                continue;
            }
            let uv = [
                icon.anchor_uv[0] + icon.offset_uv[0],
                icon.anchor_uv[1] + icon.offset_uv[1],
            ];
            let p3 = sketch.plane.lift_point(uv);
            let Some(px) = camera.project_point(p3, width, height) else {
                continue;
            };
            let color = match constraint_conflict.get(&icon.constraint_id) {
                Some(ConflictKind::Inconsistent) => palette.sketch_inconsistent,
                Some(ConflictKind::Redundant) => palette.sketch_redundant,
                None => palette.sketch_under,
            };
            scene.push(OverlayPrimitive::Badge {
                pos: [px[0], px[1]],
                kind: constraint_badge_kind(&entry.constraint),
                color,
                compact: icon.lod == IconLodTier::Compact,
            });
        }

        for (&cid, entry) in &sketch.constraints {
            if !entry.enabled {
                continue;
            }
            let Some((uv_a, uv_b, uv_text, label)) = sketch_dimension_callout_geometry(
                sketch,
                &entry.constraint,
                entry.driven,
                entry.expr.as_deref(),
            ) else {
                continue;
            };
            if let (Some(pa), Some(pb), Some(pt)) = (
                camera.project_point(sketch.plane.lift_point(uv_a), width, height),
                camera.project_point(sketch.plane.lift_point(uv_b), width, height),
                camera.project_point(sketch.plane.lift_point(uv_text), width, height),
            ) {
                let color = match constraint_conflict.get(&cid) {
                    Some(ConflictKind::Inconsistent) => palette.sketch_inconsistent,
                    Some(ConflictKind::Redundant) => palette.sketch_redundant,
                    None if entry.driven => palette.text_muted,
                    None => palette.text_fg,
                };
                scene.push(OverlayPrimitive::DimensionCallout {
                    anchor_a: [pa[0], pa[1]],
                    anchor_b: [pb[0], pb[1]],
                    text_pos: [pt[0], pt[1]],
                    label,
                    color,
                });
            }
        }

        Ok(scene)
    }

    /// Appends a formatted measurement probe line, endpoint dots, and dimension callout
    /// for `result` in `precision`.
    pub fn push_measure_callout(
        &mut self,
        result: &MeasureResult,
        precision: MeasurePrecision,
        camera: &OrbitCamera,
        width: u32,
        height: u32,
        theme: ThemeMode,
    ) {
        let palette = ThemePalette::for_mode(theme);
        let Some(pa) = camera.project_point(result.primary_point, width, height) else {
            return;
        };
        let Some(pb) = camera.project_point(result.secondary_point, width, height) else {
            return;
        };
        let a2 = [pa[0], pa[1]];
        let b2 = [pb[0], pb[1]];
        let mid = [0.5 * (a2[0] + b2[0]), 0.5 * (a2[1] + b2[1]) - 14.0];
        let label = format_distance(result.min_distance_mm, precision);

        self.push(OverlayPrimitive::Line {
            start: a2,
            end: b2,
            color: palette.hover,
            width: 1.75,
            dashed: false,
        });
        self.push(OverlayPrimitive::Circle {
            center: a2,
            radius: 3.5,
            color: palette.select,
            width: 1.0,
            filled: true,
        });
        self.push(OverlayPrimitive::Circle {
            center: b2,
            radius: 3.5,
            color: palette.select,
            width: 1.0,
            filled: true,
        });
        self.push(OverlayPrimitive::DimensionCallout {
            anchor_a: a2,
            anchor_b: b2,
            text_pos: mid,
            label,
            color: palette.text_fg,
        });
    }

    /// Appends an orientation triad gizmo at `origin_px` with axis length `axis_len_px`.
    pub fn push_triad(&mut self, camera: &OrbitCamera, origin_px: [f32; 2], axis_len_px: f32) {
        let (s, u, _) = camera.basis();
        let proj_axis = |axis: [f64; 3]| -> [f32; 2] {
            let sx = (axis[0] * s[0] + axis[1] * s[1] + axis[2] * s[2]) as f32;
            let sy = (axis[0] * u[0] + axis[1] * u[1] + axis[2] * u[2]) as f32;
            [
                origin_px[0] + sx * axis_len_px,
                origin_px[1] - sy * axis_len_px,
            ]
        };
        self.push(OverlayPrimitive::TriadGizmo {
            origin: origin_px,
            x_tip: proj_axis([1.0, 0.0, 0.0]),
            y_tip: proj_axis([0.0, 1.0, 0.0]),
            z_tip: proj_axis([0.0, 0.0, 1.0]),
        });
    }
}

fn entity_color(
    entity: SketchEntityRef,
    status_map: &BTreeMap<SketchEntityRef, EntityDofStatus>,
    conflicts: &BTreeMap<SketchEntityRef, ConflictKind>,
    palette: &ThemePalette,
) -> [f32; 4] {
    match status_map.get(&entity) {
        Some(EntityDofStatus::FullyConstrained) => palette.sketch_full,
        Some(EntityDofStatus::UnderConstrained) | None => palette.sketch_under,
        Some(EntityDofStatus::OverConstrained) => match conflicts.get(&entity) {
            Some(ConflictKind::Inconsistent) => palette.sketch_inconsistent,
            Some(ConflictKind::Redundant) | None => palette.sketch_redundant,
        },
    }
}

fn project_profile_loop(
    lp: &ProfileLoop2d,
    sketch: &Sketch2d,
    camera: &OrbitCamera,
    width: u32,
    height: u32,
) -> Option<Vec<[f32; 2]>> {
    let mut pts = Vec::new();
    for seg in &lp.segments {
        let (t0, t1) = seg.domain();
        let steps = match seg {
            ProfileSegment2d::Line { .. } => 1,
            ProfileSegment2d::Arc { sweep, .. } => {
                ((sweep.abs() / (PI / 16.0)).ceil() as usize).clamp(8, 64)
            }
            ProfileSegment2d::Circle { .. } => 64,
            ProfileSegment2d::Nurbs(_) => 32,
        };
        for k in 0..steps {
            let t = t0 + (t1 - t0) * ((k as f64) / (steps as f64));
            let uv = seg.eval(t).ok()?;
            let p3 = sketch.plane.lift_point(uv);
            let px = camera.project_point(p3, width, height)?;
            pts.push([px[0], px[1]]);
        }
    }
    if pts.len() >= 3 { Some(pts) } else { None }
}

const fn is_dimensional_constraint(c: &SketchConstraint) -> bool {
    matches!(
        c,
        SketchConstraint::Distance(_, _, _)
            | SketchConstraint::HorizontalDistance(_, _, _)
            | SketchConstraint::VerticalDistance(_, _, _)
            | SketchConstraint::Radius(_, _)
            | SketchConstraint::Diameter(_, _)
            | SketchConstraint::Angle(_, _, _)
    )
}

/// Endpoints `(anchor_a_uv, anchor_b_uv, text_uv, formatted_label)` for a dimension callout.
pub type DimensionCalloutGeometry = ([f64; 2], [f64; 2], [f64; 2], String);

/// Computes `(anchor_a_uv, anchor_b_uv, text_uv, formatted_label)` in 2D sketch coordinates
/// for a dimensional constraint, or `None` for non-dimensional geometric constraints.
pub fn sketch_dimension_callout_geometry(
    sketch: &Sketch2d,
    constraint: &SketchConstraint,
    driven: bool,
    expr: Option<&str>,
) -> Option<DimensionCalloutGeometry> {
    let wrap_label = |base: String| -> String {
        let with_expr = match expr.map(str::trim).filter(|s| !s.is_empty()) {
            Some(ex) if !driven => format!("{base} ({ex})"),
            _ => base,
        };
        if driven {
            format!("({with_expr})")
        } else {
            with_expr
        }
    };
    match *constraint {
        SketchConstraint::Distance(a, b, val) => {
            let pa = sketch.resolve_point_handle(a).ok()?;
            let pb = sketch.resolve_point_handle(b).ok()?;
            let dx = pb[0] - pa[0];
            let dy = pb[1] - pa[1];
            let len = dx.hypot(dy);
            let off = if len > 1e-6 {
                [-dy / len * 4.0, dx / len * 4.0]
            } else {
                [0.0, 4.0]
            };
            let text_uv = [
                0.5 * (pa[0] + pb[0]) + off[0],
                0.5 * (pa[1] + pb[1]) + off[1],
            ];
            Some((pa, pb, text_uv, wrap_label(format!("{val:.2} mm"))))
        }
        SketchConstraint::HorizontalDistance(a, b, val) => {
            let pa = sketch.resolve_point_handle(a).ok()?;
            let pb = sketch.resolve_point_handle(b).ok()?;
            let y_bar = pa[1].max(pb[1]) + 4.0;
            let wa = [pa[0], y_bar];
            let wb = [pb[0], y_bar];
            let text_uv = [0.5 * (pa[0] + pb[0]), y_bar + 2.0];
            Some((wa, wb, text_uv, wrap_label(format!("H {val:.2} mm"))))
        }
        SketchConstraint::VerticalDistance(a, b, val) => {
            let pa = sketch.resolve_point_handle(a).ok()?;
            let pb = sketch.resolve_point_handle(b).ok()?;
            let x_bar = pa[0].max(pb[0]) + 4.0;
            let wa = [x_bar, pa[1]];
            let wb = [x_bar, pb[1]];
            let text_uv = [x_bar + 2.5, 0.5 * (pa[1] + pb[1])];
            Some((wa, wb, text_uv, wrap_label(format!("V {val:.2} mm"))))
        }
        SketchConstraint::Radius(sid, val) => {
            let seg = sketch.get_segment(sid).ok()?;
            let center = seg.kind.center_point()?;
            let (s, c) = FRAC_PI_4.sin_cos();
            let rim = [center[0] + val * c, center[1] + val * s];
            let text_uv = [
                center[0] + (val * 0.65 + 2.0) * c,
                center[1] + (val * 0.65 + 2.0) * s,
            ];
            Some((center, rim, text_uv, wrap_label(format!("R{val:.2} mm"))))
        }
        SketchConstraint::Diameter(sid, val) => {
            let seg = sketch.get_segment(sid).ok()?;
            let center = seg.kind.center_point()?;
            let r = 0.5 * val;
            let (s, c) = FRAC_PI_4.sin_cos();
            let pa = [center[0] - r * c, center[1] - r * s];
            let pb = [center[0] + r * c, center[1] + r * s];
            let text_uv = [center[0] + (r + 3.0) * c, center[1] + (r + 3.0) * s];
            Some((pa, pb, text_uv, wrap_label(format!("Ø{val:.2} mm"))))
        }
        SketchConstraint::Angle(sa, sb, rad) => {
            let ma = sketch.get_segment(sa).ok()?.kind.midpoint().ok()?;
            let mb = sketch.get_segment(sb).ok()?.kind.midpoint().ok()?;
            let mid = [0.5 * (ma[0] + mb[0]), 0.5 * (ma[1] + mb[1])];
            Some((ma, mb, mid, wrap_label(format!("{:.1}°", rad.to_degrees()))))
        }
        _ => None,
    }
}

const fn constraint_badge_kind(c: &SketchConstraint) -> BadgeKind {
    match c {
        SketchConstraint::Fixed(_) => BadgeKind::Fixed,
        SketchConstraint::Coincident(_, _) => BadgeKind::Coincident,
        SketchConstraint::Distance(_, _, _) => BadgeKind::Distance,
        SketchConstraint::HorizontalDistance(_, _, _) => BadgeKind::HorizontalDistance,
        SketchConstraint::VerticalDistance(_, _, _) => BadgeKind::VerticalDistance,
        SketchConstraint::Horizontal(_) => BadgeKind::Horizontal,
        SketchConstraint::Vertical(_) => BadgeKind::Vertical,
        SketchConstraint::Parallel(_, _) => BadgeKind::Parallel,
        SketchConstraint::Perpendicular(_, _) => BadgeKind::Perpendicular,
        SketchConstraint::Angle(_, _, _) => BadgeKind::Angle,
        SketchConstraint::PointOnLine(_, _) | SketchConstraint::PointOnCircle(_, _) => {
            BadgeKind::PointOnEntity
        }
        SketchConstraint::Tangent(_, _) => BadgeKind::Tangent,
        SketchConstraint::EqualLength(_, _) | SketchConstraint::EqualRadius(_, _) => {
            BadgeKind::Equal
        }
        SketchConstraint::Concentric(_, _) => BadgeKind::Concentric,
        SketchConstraint::Midpoint(_, _) => BadgeKind::Midpoint,
        SketchConstraint::Symmetric(_, _, _) => BadgeKind::Symmetric,
        SketchConstraint::Radius(_, _) => BadgeKind::Radius,
        SketchConstraint::Diameter(_, _) => BadgeKind::Diameter,
    }
}

/// Builds 3D curvature comb tooth segments and continuous outer envelope lines for a sampled
/// curve or surface isoparametric section.
///
/// Each tooth extends from `points[i]` along `normalize(normals[i])` by `curvatures[i] * scale`.
#[must_use]
pub fn build_curvature_comb_lines(
    points: &[[f64; 3]],
    normals: &[[f64; 3]],
    curvatures: &[f64],
    scale: f64,
) -> Vec<OverlayLine3d> {
    let n = points.len().min(normals.len()).min(curvatures.len());
    if n == 0 || !scale.is_finite() {
        return Vec::new();
    }

    let pos_tooth_color = [0.15_f32, 0.85, 0.95, 0.92];
    let neg_tooth_color = [0.98_f32, 0.48, 0.20, 0.92];
    let envelope_color = [0.98_f32, 0.88, 0.22, 0.95];

    let mut lines = Vec::with_capacity(n.saturating_mul(2));
    let mut tips = Vec::with_capacity(n);

    for i in 0..n {
        let p = points[i];
        let n_raw = normals[i];
        let k = curvatures[i];
        if !is_finite3(p) || !is_finite3(n_raw) || !k.is_finite() {
            continue;
        }
        let n_unit = normalize_or(n_raw, [0.0, 0.0, 1.0]);
        let tip = add3(p, scale3(n_unit, k * scale));
        let tooth_color = if k >= 0.0 {
            pos_tooth_color
        } else {
            neg_tooth_color
        };
        lines.push(OverlayLine3d {
            start: p,
            end: tip,
            color: tooth_color,
        });
        tips.push(tip);
    }

    for pair in tips.windows(2) {
        lines.push(OverlayLine3d {
            start: pair[0],
            end: pair[1],
            color: envelope_color,
        });
    }

    lines
}

/// Toolpath motion classification for 3D CAM overlay line coloring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ToolpathMoveKind {
    /// Rapid non-cutting positioning move (`G0`).
    Rapid,
    /// Cutting feed move (`G1`/`G2`/`G3`).
    Feed,
    /// Vertical or ramped plunge entry move.
    Plunge,
}

/// Single 3D toolpath segment in world-space millimeters for viewport overlay rendering.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ToolpathSegment3d {
    /// Segment start position `[x, y, z]` in mm.
    pub start: [f64; 3],
    /// Segment end position `[x, y, z]` in mm.
    pub end: [f64; 3],
    /// Motion classification determining segment overlay color.
    pub kind: ToolpathMoveKind,
}

/// Builds 3D colored overlay lines for CAM toolpath segments, skipping non-finite endpoints
/// and degenerate segments with squared length `<= 1e-18`.
#[must_use]
pub fn build_toolpath_overlay_lines(segments: &[ToolpathSegment3d]) -> Vec<OverlayLine3d> {
    let rapid_color = [0.98_f32, 0.72, 0.16, 0.92];
    let feed_color = [0.15_f32, 0.85, 0.95, 0.95];
    let plunge_color = [0.96_f32, 0.24, 0.22, 0.95];

    let mut lines = Vec::with_capacity(segments.len());
    for seg in segments {
        if !is_finite3(seg.start) || !is_finite3(seg.end) {
            continue;
        }
        let delta = sub3(seg.end, seg.start);
        let len_sq = dot3(delta, delta);
        if len_sq <= 1e-18 {
            continue;
        }
        let color = match seg.kind {
            ToolpathMoveKind::Rapid => rapid_color,
            ToolpathMoveKind::Feed => feed_color,
            ToolpathMoveKind::Plunge => plunge_color,
        };
        lines.push(OverlayLine3d {
            start: seg.start,
            end: seg.end,
            color,
        });
    }
    lines
}

#[cfg(test)]
mod tests {
    use calibr_sketch::{PointHandle, Sketch2d, SketchConstraint, SketchError, SketchSegmentKind};

    use super::*;
    use crate::camera::StandardView;
    use crate::measure::{MeasureTarget, measure_targets};

    #[test]
    fn overlay_from_closed_sketch_and_measure_callout() -> Result<(), SketchError> {
        let mut sk = Sketch2d::xy();
        let l0 = sk.add_line([0.0, 0.0], [20.0, 0.0], true, false)?;
        let l1 = sk.add_line([20.0, 0.0], [20.0, 12.0], false, false)?;
        let l2 = sk.add_line([20.0, 12.0], [0.0, 12.0], false, false)?;
        let l3 = sk.add_line([0.0, 12.0], [0.0, 0.0], false, false)?;
        sk.add_constraint(SketchConstraint::Coincident(
            PointHandle::SegmentEnd(l0),
            PointHandle::SegmentStart(l1),
        ))?;
        sk.add_constraint(SketchConstraint::Horizontal(l2))?;
        sk.add_constraint(SketchConstraint::Vertical(l1))?;
        sk.add_constraint(SketchConstraint::Vertical(l3))?;

        let mut cam = OrbitCamera::default();
        cam.snap_view(
            StandardView::Top,
            Some(([-5.0, -5.0, 0.0], [25.0, 17.0, 1.0])),
        );

        let mut overlay = OverlayScene::from_sketch(
            &sk,
            &cam,
            800,
            600,
            ThemeMode::Dark,
            1e-9,
            &IconCullConfig::default(),
        )?;
        assert!(
            overlay
                .primitives
                .iter()
                .any(|p| matches!(p, OverlayPrimitive::PolygonFill { .. }))
        );
        assert!(
            overlay
                .primitives
                .iter()
                .any(|p| matches!(p, OverlayPrimitive::Badge { .. }))
        );

        let m_res = measure_targets(
            &MeasureTarget::Point([0.0, 0.0, 0.0]),
            &MeasureTarget::Point([20.0, 0.0, 0.0]),
        );
        overlay.push_measure_callout(
            &m_res,
            MeasurePrecision::Millimetre(3),
            &cam,
            800,
            600,
            ThemeMode::Dark,
        );
        assert!(overlay.primitives.iter().any(|p| matches!(
            p,
            OverlayPrimitive::DimensionCallout { label, .. } if label == "20.000 mm"
        )));
        Ok(())
    }

    #[test]
    fn overlay_from_sketch_extracts_inner_hole_cutout_loops() -> Result<(), SketchError> {
        let mut sk = Sketch2d::xy();
        let _l0 = sk.add_line([-32.0, -18.0], [32.0, -18.0], false, false)?;
        let _l1 = sk.add_line([32.0, -18.0], [32.0, 18.0], false, false)?;
        let _l2 = sk.add_line([32.0, 18.0], [-32.0, 18.0], false, false)?;
        let _l3 = sk.add_line([-32.0, 18.0], [-32.0, -18.0], false, false)?;
        let _hole = sk.add_circle([0.0, 0.0], 8.5, false, false)?;

        let mut cam = OrbitCamera::default();
        cam.snap_view(
            StandardView::Top,
            Some(([-36.0, -22.0, -1.0], [36.0, 22.0, 1.0])),
        );

        let overlay = OverlayScene::from_sketch(
            &sk,
            &cam,
            320,
            240,
            ThemeMode::Light,
            1e-9,
            &IconCullConfig::default(),
        )?;

        let hole_count = overlay
            .primitives
            .iter()
            .find_map(|p| match p {
                OverlayPrimitive::PolygonFill { outer, holes, .. } if outer.len() >= 4 => {
                    Some(holes.len())
                }
                _ => None,
            })
            .ok_or(SketchError::NoClosedProfile)?;
        assert_eq!(hole_count, 1);
        Ok(())
    }

    #[test]
    fn overlay_renders_ellipse_slot_and_polygon_segments() -> Result<(), SketchError> {
        let mut sk = Sketch2d::xy();
        let _ell = sk.add_segment(
            SketchSegmentKind::Ellipse {
                center: [-20.0, 0.0],
                major_end: [-10.0, 0.0],
                minor_radius: 5.0,
            },
            false,
            false,
        )?;
        let _slot = sk.add_segment(
            SketchSegmentKind::Slot {
                center_a: [5.0, -5.0],
                center_b: [20.0, -5.0],
                radius: 4.0,
            },
            false,
            false,
        )?;
        let _poly = sk.add_segment(
            SketchSegmentKind::Polygon {
                center: [12.0, 14.0],
                radius: 6.0,
                sides: 6,
                rotation: 0.0,
            },
            false,
            true,
        )?;

        let mut cam = OrbitCamera::default();
        cam.snap_view(
            StandardView::Top,
            Some(([-35.0, -25.0, -1.0], [35.0, 25.0, 1.0])),
        );

        let overlay = OverlayScene::from_sketch(
            &sk,
            &cam,
            800,
            600,
            ThemeMode::Dark,
            1e-9,
            &IconCullConfig::default(),
        )?;

        let closed_polylines: Vec<(usize, bool)> = overlay
            .primitives
            .iter()
            .filter_map(|p| match p {
                OverlayPrimitive::Polyline {
                    points,
                    closed: true,
                    dashed,
                    ..
                } => Some((points.len(), *dashed)),
                _ => None,
            })
            .collect();
        assert_eq!(closed_polylines.len(), 3);
        assert!(closed_polylines.contains(&(6, true)));
        assert_eq!(
            closed_polylines
                .iter()
                .filter(|&&(len, dashed)| len >= 32 && !dashed)
                .count(),
            2
        );
        Ok(())
    }

    #[test]
    fn toolpath_overlay_colors_rapid_feed_and_plunge_distinctly() {
        let segments = [
            ToolpathSegment3d {
                start: [0.0, 0.0, 25.0],
                end: [10.0, 0.0, 25.0],
                kind: ToolpathMoveKind::Rapid,
            },
            ToolpathSegment3d {
                start: [10.0, 0.0, 25.0],
                end: [10.0, 0.0, 0.0],
                kind: ToolpathMoveKind::Plunge,
            },
            ToolpathSegment3d {
                start: [10.0, 0.0, 0.0],
                end: [30.0, 0.0, 0.0],
                kind: ToolpathMoveKind::Feed,
            },
        ];

        let lines = build_toolpath_overlay_lines(&segments);
        assert_eq!(lines.len(), 3);

        let rapid = lines[0];
        let plunge = lines[1];
        let feed = lines[2];

        assert_eq!(rapid.start, segments[0].start);
        assert_eq!(rapid.end, segments[0].end);
        assert_eq!(plunge.start, segments[1].start);
        assert_eq!(plunge.end, segments[1].end);
        assert_eq!(feed.start, segments[2].start);
        assert_eq!(feed.end, segments[2].end);

        assert_ne!(rapid.color, feed.color);
        assert_ne!(rapid.color, plunge.color);
        assert_ne!(feed.color, plunge.color);

        // Rapid = amber (R > G > B), Plunge = red (R > G, B), Feed = cyan (B >= G > R).
        assert!(rapid.color[0] > rapid.color[1] && rapid.color[1] > rapid.color[2]);
        assert!(plunge.color[0] > plunge.color[1] && plunge.color[0] > plunge.color[2]);
        assert!(feed.color[2] >= feed.color[1] && feed.color[1] > feed.color[0]);
    }

    #[test]
    fn toolpath_overlay_skips_non_finite_and_zero_length_segments() {
        let valid = ToolpathSegment3d {
            start: [1.0, 2.0, 3.0],
            end: [4.0, 5.0, 6.0],
            kind: ToolpathMoveKind::Feed,
        };
        let segments = [
            ToolpathSegment3d {
                start: [f64::NAN, 0.0, 0.0],
                end: [1.0, 0.0, 0.0],
                kind: ToolpathMoveKind::Rapid,
            },
            ToolpathSegment3d {
                start: [0.0, 0.0, 0.0],
                end: [0.0, f64::INFINITY, 0.0],
                kind: ToolpathMoveKind::Feed,
            },
            ToolpathSegment3d {
                start: [0.0, 0.0, f64::NEG_INFINITY],
                end: [0.0, 0.0, 1.0],
                kind: ToolpathMoveKind::Plunge,
            },
            ToolpathSegment3d {
                start: [2.0, 2.0, 2.0],
                end: [2.0, 2.0, 2.0],
                kind: ToolpathMoveKind::Rapid,
            },
            ToolpathSegment3d {
                start: [0.0, 0.0, 0.0],
                end: [1e-10, 0.0, 0.0],
                kind: ToolpathMoveKind::Plunge,
            },
            valid,
        ];

        let lines = build_toolpath_overlay_lines(&segments);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].start, valid.start);
        assert_eq!(lines[0].end, valid.end);
    }
}
