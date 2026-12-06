//! Analytic 2D view projection, true-arc circle/arc recovery, section hatching,
//! detail/broken clipping, fastener-excluded HLR filtering, and flat-pattern conversion.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_PI_4, PI, TAU};

use cadr::brep::{BrepModel, Curve, EdgeId, Profile2d, ProfileLoop2d, ProfileSegment2d, SolidId};
use cadr::hlr::{
    CutLoop, EdgeOrigin, HlrConfig, HlrError, ProjectedDrawing, ProjectedSegment, SectionPlane,
    SectionVolume, SegmentVisibility, ViewKind, ViewProjection, compute_hlr,
};
use cadr::nurbs::NurbsCurve2d;
use serde::{Deserialize, Serialize};

use crate::error::DrawError;
use crate::util::{canon_f64, canon_pt2};

const PARALLEL_TOL: f64 = 1e-6;
const DEGEN_TOL: f64 = 1e-9;
const CIRCLE_MERGE_TOL: f64 = 1e-6;

/// Drafting projection standard governing orthographic view placement and title-block symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ProjectionStandard {
    /// ISO first-angle projection (views sit opposite the observer relative to Front).
    IsoFirstAngle,
    /// ASME third-angle projection (views sit on the observer side relative to Front).
    AsmeThirdAngle,
}

/// Standard principal orthographic viewing directions in right-handed Z-up CAD coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum OrthoDirection {
    /// Front elevation looking along `+Y` (`+X` horizontal, `+Z` vertical).
    Front,
    /// Top plan looking along `-Z` (`+X` horizontal, `+Y` vertical).
    Top,
    /// Bottom plan looking along `+Z` (`+X` horizontal, `-Y` vertical).
    Bottom,
    /// Left elevation looking along `+X` (`-Y` horizontal, `+Z` vertical).
    Left,
    /// Right elevation looking along `-X` (`+Y` horizontal, `+Z` vertical).
    Right,
    /// Rear elevation looking along `-Y` (`-X` horizontal, `+Z` vertical).
    Rear,
}

/// Analytic 2D vector curve primitive emitted inside a [`ProjectedView`].
#[derive(Debug, Clone, PartialEq)]
pub enum ViewCurve2d {
    /// Straight 2D line segment from `a` to `b`.
    Line {
        /// Start point `[x, y]`.
        a: [f64; 2],
        /// End point `[x, y]`.
        b: [f64; 2],
    },
    /// Full closed 2D circle (`0..TAU`).
    Circle {
        /// Circle center `[x, y]`.
        center: [f64; 2],
        /// Positive radius.
        radius: f64,
    },
    /// Counter-clockwise or clockwise circular arc.
    Arc {
        /// Arc center `[x, y]`.
        center: [f64; 2],
        /// Positive radius.
        radius: f64,
        /// Start angle in radians measured from `+X` toward `+Y`.
        start_angle: f64,
        /// Signed angular sweep in radians (`0 < |sweep| <= TAU`).
        sweep: f64,
    },
    /// Clamped 2D rational B-spline (NURBS) curve.
    Nurbs(NurbsCurve2d),
}

/// Semantic drafting layer classification shared by SVG, DXF, and PDF/A-2b exporters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DrawingLayer {
    /// Solid visible object contours and cut perimeters.
    Visible,
    /// Occluded dashed hidden lines.
    Hidden,
    /// Centerlines, symmetry axes, and bolt-circle construction lines.
    Center,
    /// Dimensions, extension lines, leaders, and cosmetic threads.
    Dim,
    /// Drawing border frame, title block geometry, and detail/break boundaries.
    Border,
    /// Sheet-metal upward press-brake bend centerlines.
    BendUp,
    /// Sheet-metal downward press-brake bend centerlines.
    BendDown,
    /// Section cut cross-hatch lines.
    Hatch,
    /// Geometric dimensioning and tolerancing frames.
    Gdt,
    /// Annotation text and table entries.
    Text,
}

impl DrawingLayer {
    /// Canonical uppercase layer name used in SVG `<g id="...">` and DXF `LAYER` tables.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Visible => "VISIBLE",
            Self::Hidden => "HIDDEN",
            Self::Center => "CENTER",
            Self::Dim => "DIM",
            Self::Border => "BORDER",
            Self::BendUp => "BEND_UP",
            Self::BendDown => "BEND_DOWN",
            Self::Hatch => "HATCH",
            Self::Gdt => "GDT",
            Self::Text => "TEXT",
        }
    }
}

/// Layer-tagged 2D vector curve inside a [`ProjectedView`].
#[derive(Debug, Clone, PartialEq)]
pub struct DrawingCurve {
    /// Target drafting layer.
    pub layer: DrawingLayer,
    /// Analytic 2D vector geometry in view-local paper coordinates.
    pub curve: ViewCurve2d,
    /// Originating B-Rep edge handle when available.
    pub source_edge: Option<EdgeId>,
}

/// Solid inclusion and sectioning filter for multi-body assembly views.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HlrFilter {
    /// Solid handles completely excluded from projection (such as standard library fasteners).
    pub excluded_solids: BTreeSet<SolidId>,
    /// Solid handles rendered uncut without section hatching inside sectioned views.
    pub unsectioned_solids: BTreeSet<SolidId>,
}

/// Specification describing how a 2D drawing view is projected or generated.
#[derive(Debug, Clone, PartialEq)]
pub enum ViewSpec {
    /// Standard orthographic principal projection.
    Orthographic {
        /// Principal viewing direction.
        dir: OrthoDirection,
        /// ISO first-angle or ASME third-angle drafting standard.
        standard: ProjectionStandard,
    },
    /// Standard CAD axonometric isometric view.
    Isometric,
    /// Full planar section view with section hatching.
    FullSection {
        /// Cutting section plane.
        plane: SectionPlane,
    },
    /// Quarter/half cut-away section defined by two orthogonal cutting planes.
    HalfSection {
        /// Cutting and dividing half-section planes.
        cut_planes: [SectionPlane; 2],
        /// Primary viewing direction.
        view_dir: [f64; 3],
    },
    /// Stepped offset section across multiple section volumes.
    OffsetSection {
        /// Stepped section slabs sharing a common viewing plane orientation.
        slabs: Vec<SectionVolume>,
    },
    /// Circular magnified detail view cropped around `center_2d` in view coordinates.
    Detail {
        /// Center `[u, v]` in base projection model coordinates.
        center_2d: [f64; 2],
        /// Circular crop radius in base projection model coordinates.
        radius_2d: f64,
        /// Detail magnification scale factor (`> 0`).
        scale: f64,
        /// Detail identifier label (for example `"A"`).
        label: String,
    },
    /// Shortened broken view collapsing the interval `[gap_start, gap_end]` with zigzag break lines.
    Broken {
        /// When `true`, collapses along the X axis; otherwise along the Y axis.
        axis_x: bool,
        /// Lower model coordinate of the removed span.
        gap_start: f64,
        /// Upper model coordinate of the removed span.
        gap_end: f64,
    },
    /// Auxiliary orthographic view looking perpendicular to an inclined plane normal.
    Auxiliary {
        /// Outward normal vector of the auxiliary plane being viewed.
        plane_normal: [f64; 3],
        /// Upward hint vector orthogonal to `plane_normal`.
        up_hint: [f64; 3],
    },
    /// Unfolded sheet-metal flat pattern with profile boundaries and bend centerlines.
    FlatPattern {
        /// True-arc 2D cutting profile (outer loop plus holes).
        profile: Profile2d,
        /// Bend lines `(start_xy, end_xy, is_up, label)`.
        bend_lines: Vec<([f64; 2], [f64; 2], bool, String)>,
    },
}

/// Complete projected 2D drawing view positioned on a [`DrawingSheet`](crate::DrawingSheet).
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedView {
    /// Unique view identifier on the sheet.
    pub id: u32,
    /// Human-readable view label (for example `"FRONT"`, `"SECTION A-A"`, `"DETAIL A"`).
    pub name: String,
    /// Origin offset `[x_mm, y_mm]` placing `(0, 0)` of [`Self::curves`] on the drawing sheet.
    pub origin_sheet_mm: [f64; 2],
    /// View magnification scale applied to [`Self::curves`] (`paper_mm / model_mm`).
    pub scale: f64,
    /// Camera projection mapping 3D model coordinates into unscaled 2D view coordinates.
    pub projection: ViewProjection,
    /// Deterministically sorted vector curves in scaled view-local paper coordinates.
    pub curves: Vec<DrawingCurve>,
    /// Axis-aligned bounding box `(min_xy, max_xy)` enclosing [`Self::curves`] in view-local paper mm.
    pub bounds_2d: ([f64; 2], [f64; 2]),
}

impl ProjectedView {
    /// Maps a view-local scaled point `local_xy` into sheet millimeter coordinates.
    #[inline]
    pub const fn local_to_sheet(&self, local_xy: [f64; 2]) -> [f64; 2] {
        [
            self.origin_sheet_mm[0] + local_xy[0],
            self.origin_sheet_mm[1] + local_xy[1],
        ]
    }

    /// Maps an unscaled 2D projection coordinate into sheet millimeter coordinates.
    #[inline]
    pub fn projected_to_sheet(&self, proj_xy: [f64; 2]) -> [f64; 2] {
        [
            canon_f64(self.origin_sheet_mm[0] + proj_xy[0] * self.scale),
            canon_f64(self.origin_sheet_mm[1] + proj_xy[1] * self.scale),
        ]
    }

    /// Maps a sheet millimeter coordinate back into view-local scaled paper coordinates.
    #[inline]
    pub fn sheet_to_local(&self, sheet_xy: [f64; 2]) -> [f64; 2] {
        [
            canon_f64(sheet_xy[0] - self.origin_sheet_mm[0]),
            canon_f64(sheet_xy[1] - self.origin_sheet_mm[1]),
        ]
    }
}

/// Computes recommended sheet `origin_sheet_mm` placement for an orthographic `child` view
/// aligned cleanly relative to `front` according to `standard`.
pub fn recommended_ortho_origin_mm(
    front: &ProjectedView,
    child_bounds_local: ([f64; 2], [f64; 2]),
    dir: OrthoDirection,
    standard: ProjectionStandard,
    gap_mm: f64,
) -> [f64; 2] {
    let f_min = [
        front.origin_sheet_mm[0] + front.bounds_2d.0[0],
        front.origin_sheet_mm[1] + front.bounds_2d.0[1],
    ];
    let f_max = [
        front.origin_sheet_mm[0] + front.bounds_2d.1[0],
        front.origin_sheet_mm[1] + front.bounds_2d.1[1],
    ];
    let f_cx = 0.5 * (f_min[0] + f_max[0]);
    let f_cy = 0.5 * (f_min[1] + f_max[1]);
    let c_cx = 0.5 * (child_bounds_local.0[0] + child_bounds_local.1[0]);
    let c_cy = 0.5 * (child_bounds_local.0[1] + child_bounds_local.1[1]);

    // Map observer side vs opposite side placement.
    enum Place {
        Same,
        Above,
        Below,
        RightOf,
        LeftOf,
        FarRight,
    }

    let place = match (dir, standard) {
        (OrthoDirection::Front, _) => Place::Same,
        (OrthoDirection::Top, ProjectionStandard::AsmeThirdAngle)
        | (OrthoDirection::Bottom, ProjectionStandard::IsoFirstAngle) => Place::Above,
        (OrthoDirection::Bottom, ProjectionStandard::AsmeThirdAngle)
        | (OrthoDirection::Top, ProjectionStandard::IsoFirstAngle) => Place::Below,
        (OrthoDirection::Right, ProjectionStandard::AsmeThirdAngle)
        | (OrthoDirection::Left, ProjectionStandard::IsoFirstAngle) => Place::RightOf,
        (OrthoDirection::Left, ProjectionStandard::AsmeThirdAngle)
        | (OrthoDirection::Right, ProjectionStandard::IsoFirstAngle) => Place::LeftOf,
        (OrthoDirection::Rear, _) => Place::FarRight,
    };

    match place {
        Place::Same => front.origin_sheet_mm,
        Place::Above => [
            canon_f64(f_cx - c_cx),
            canon_f64(f_max[1] + gap_mm - child_bounds_local.0[1]),
        ],
        Place::Below => [
            canon_f64(f_cx - c_cx),
            canon_f64(f_min[1] - gap_mm - child_bounds_local.1[1]),
        ],
        Place::RightOf => [
            canon_f64(f_max[0] + gap_mm - child_bounds_local.0[0]),
            canon_f64(f_cy - c_cy),
        ],
        Place::LeftOf => [
            canon_f64(f_min[0] - gap_mm - child_bounds_local.1[0]),
            canon_f64(f_cy - c_cy),
        ],
        Place::FarRight => [
            canon_f64(f_max[0] + 2.0 * gap_mm + (f_max[0] - f_min[0]) - child_bounds_local.0[0]),
            canon_f64(f_cy - c_cy),
        ],
    }
}

/// Projects `solids` inside `model` according to `spec` and `filter`, returning a deterministic
/// true-arc [`ProjectedView`].
#[allow(clippy::too_many_arguments)]
pub fn project_view(
    id: u32,
    name: impl Into<String>,
    model: &BrepModel,
    solids: &[SolidId],
    spec: ViewSpec,
    filter: &HlrFilter,
    origin_sheet_mm: [f64; 2],
    scale: f64,
    cfg: &HlrConfig,
) -> Result<ProjectedView, DrawError> {
    validate_view_inputs(origin_sheet_mm, scale)?;
    let view_name = name.into();

    if let ViewSpec::FlatPattern {
        profile,
        bend_lines,
    } = spec
    {
        return build_flat_pattern_view(
            id,
            view_name,
            &profile,
            &bend_lines,
            origin_sheet_mm,
            scale,
        );
    }

    let active_solids: Vec<SolidId> = solids
        .iter()
        .copied()
        .filter(|sid| !filter.excluded_solids.contains(sid))
        .collect();
    if active_solids.is_empty() {
        return Err(DrawError::Hlr(HlrError::InvalidGeometry(
            "project_view requires at least one non-excluded solid".to_string(),
        )));
    }
    let (target, dist) = compute_model_camera_frame(model, &active_solids)?;

    match spec {
        ViewSpec::Orthographic { dir, .. } => {
            let proj = build_ortho_projection(dir, target, dist)?;
            let mut curves = run_hlr_with_true_arcs(model, &active_solids, &proj, None, cfg)?;
            scale_and_sort_curves(&mut curves, scale);
            let bounds_2d = compute_curves_bounds(&curves);
            Ok(ProjectedView {
                id,
                name: view_name,
                origin_sheet_mm,
                scale,
                projection: proj,
                curves,
                bounds_2d,
            })
        }
        ViewSpec::Isometric => {
            let proj = ViewProjection::isometric(target, dist)?;
            let mut curves = run_hlr_with_true_arcs(model, &active_solids, &proj, None, cfg)?;
            scale_and_sort_curves(&mut curves, scale);
            let bounds_2d = compute_curves_bounds(&curves);
            Ok(ProjectedView {
                id,
                name: view_name,
                origin_sheet_mm,
                scale,
                projection: proj,
                curves,
                bounds_2d,
            })
        }
        ViewSpec::FullSection { plane } => {
            let proj = ViewProjection::section(&plane, dist)?;
            let sec = SectionVolume::half_space(plane);
            let mut curves =
                run_sectioned_hlr(model, &active_solids, filter, &proj, &sec, cfg, true)?;
            scale_and_sort_curves(&mut curves, scale);
            let bounds_2d = compute_curves_bounds(&curves);
            Ok(ProjectedView {
                id,
                name: view_name,
                origin_sheet_mm,
                scale,
                projection: proj,
                curves,
                bounds_2d,
            })
        }
        ViewSpec::HalfSection {
            cut_planes,
            view_dir,
        } => build_half_section_view(
            id,
            view_name,
            model,
            &active_solids,
            filter,
            cut_planes,
            view_dir,
            target,
            dist,
            origin_sheet_mm,
            scale,
            cfg,
        ),
        ViewSpec::OffsetSection { slabs } => build_offset_section_view(
            id,
            view_name,
            model,
            &active_solids,
            filter,
            &slabs,
            dist,
            origin_sheet_mm,
            scale,
            cfg,
        ),
        ViewSpec::Detail {
            center_2d,
            radius_2d,
            scale: detail_scale,
            label,
        } => {
            let base_proj = build_ortho_projection(OrthoDirection::Front, target, dist)?;
            let eff_scale = effective_detail_scale(scale, detail_scale)?;
            build_detail_from_projection(
                id,
                if view_name.is_empty() {
                    format!("DETAIL {label}")
                } else {
                    view_name
                },
                model,
                &active_solids,
                &base_proj,
                center_2d,
                radius_2d,
                origin_sheet_mm,
                eff_scale,
                cfg,
            )
        }
        ViewSpec::Broken {
            axis_x,
            gap_start,
            gap_end,
        } => {
            let proj = build_ortho_projection(OrthoDirection::Front, target, dist)?;
            let raw = run_hlr_with_true_arcs(model, &active_solids, &proj, None, cfg)?;
            let mut curves = apply_broken_collapse(&raw, axis_x, gap_start, gap_end)?;
            scale_and_sort_curves(&mut curves, scale);
            let bounds_2d = compute_curves_bounds(&curves);
            Ok(ProjectedView {
                id,
                name: view_name,
                origin_sheet_mm,
                scale,
                projection: proj,
                curves,
                bounds_2d,
            })
        }
        ViewSpec::Auxiliary {
            plane_normal,
            up_hint,
        } => {
            let unit_n = normalize3_hlr(plane_normal, "auxiliary plane_normal")?;
            let eye = [
                target[0] + dist * unit_n[0],
                target[1] + dist * unit_n[1],
                target[2] + dist * unit_n[2],
            ];
            let proj = ViewProjection::orthographic(eye, target, up_hint)?;
            let mut curves = run_hlr_with_true_arcs(model, &active_solids, &proj, None, cfg)?;
            scale_and_sort_curves(&mut curves, scale);
            let bounds_2d = compute_curves_bounds(&curves);
            Ok(ProjectedView {
                id,
                name: view_name,
                origin_sheet_mm,
                scale,
                projection: proj,
                curves,
                bounds_2d,
            })
        }
        ViewSpec::FlatPattern { .. } => {
            // FlatPattern handled prior to solid HLR setup.
            Err(DrawError::Export(
                "unexpected FlatPattern branch".to_string(),
            ))
        }
    }
}

/// Crops a magnified circular detail view centered at unscaled `center_2d` (in `parent`'s
/// projection plane) while shifting the returned `ViewProjection` frame so `center_2d` maps to
/// `[0.0, 0.0]` locally.
#[allow(clippy::too_many_arguments)]
pub fn project_detail_view(
    id: u32,
    name: impl Into<String>,
    model: &BrepModel,
    solids: &[SolidId],
    parent: &ProjectedView,
    filter: &HlrFilter,
    center_2d: [f64; 2],
    radius_2d: f64,
    origin_sheet_mm: [f64; 2],
    detail_scale: f64,
    cfg: &HlrConfig,
) -> Result<ProjectedView, DrawError> {
    validate_view_inputs(origin_sheet_mm, detail_scale)?;
    let active_solids: Vec<SolidId> = solids
        .iter()
        .copied()
        .filter(|sid| !filter.excluded_solids.contains(sid))
        .collect();
    if active_solids.is_empty() {
        return Err(DrawError::Hlr(HlrError::InvalidGeometry(
            "project_detail_view requires at least one non-excluded solid".to_string(),
        )));
    }
    build_detail_from_projection(
        id,
        name.into(),
        model,
        &active_solids,
        &parent.projection,
        center_2d,
        radius_2d,
        origin_sheet_mm,
        detail_scale,
        cfg,
    )
}

fn validate_view_inputs(origin_sheet_mm: [f64; 2], scale: f64) -> Result<(), DrawError> {
    if !origin_sheet_mm[0].is_finite() || !origin_sheet_mm[1].is_finite() {
        return Err(DrawError::Hlr(HlrError::InvalidGeometry(
            "view origin_sheet_mm must be finite".to_string(),
        )));
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(DrawError::Hlr(HlrError::InvalidGeometry(format!(
            "view scale must be finite and positive, got {scale}"
        ))));
    }
    Ok(())
}

fn effective_detail_scale(scale_arg: f64, detail_scale: f64) -> Result<f64, DrawError> {
    if !detail_scale.is_finite() || detail_scale <= 0.0 {
        return Err(DrawError::Hlr(HlrError::InvalidGeometry(format!(
            "detail scale must be finite and positive, got {detail_scale}"
        ))));
    }
    if (scale_arg - 1.0).abs() <= 1e-12 {
        Ok(detail_scale)
    } else {
        Ok(scale_arg)
    }
}

fn compute_model_camera_frame(
    model: &BrepModel,
    solids: &[SolidId],
) -> Result<([f64; 3], f64), DrawError> {
    let mut min_p = [f64::INFINITY; 3];
    let mut max_p = [f64::NEG_INFINITY; 3];
    let mut expand = |p: [f64; 3]| {
        if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
            min_p[0] = min_p[0].min(p[0]);
            min_p[1] = min_p[1].min(p[1]);
            min_p[2] = min_p[2].min(p[2]);
            max_p[0] = max_p[0].max(p[0]);
            max_p[1] = max_p[1].max(p[1]);
            max_p[2] = max_p[2].max(p[2]);
        }
    };

    for &sid in solids {
        let solid = model.solids.get(sid).ok_or_else(|| {
            DrawError::Brep(cadr::brep::BrepError::InvalidEntityId(format!(
                "missing solid {sid:?}"
            )))
        })?;
        for sh_id in std::iter::once(solid.outer_shell).chain(solid.inner_shells.iter().copied()) {
            let Some(sh) = model.shells.get(sh_id) else {
                continue;
            };
            for &fid in &sh.faces {
                let Some(face) = model.faces.get(fid) else {
                    continue;
                };
                for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied())
                {
                    for ce_id in model.loop_coedges(lid)? {
                        let Some(ce) = model.coedges.get(ce_id) else {
                            continue;
                        };
                        let Some(edge) = model.edges.get(ce.edge) else {
                            continue;
                        };
                        if let Some(vs) = model.vertices.get(edge.start) {
                            expand(vs.point);
                        }
                        if let Some(ve) = model.vertices.get(edge.end) {
                            expand(ve.point);
                        }
                        if let Curve::Circle {
                            center,
                            axis,
                            ref_dir,
                            radius,
                        } = &edge.curve
                        {
                            let v_dir = cross3(*axis, *ref_dir);
                            for s in [-1.0, 1.0] {
                                expand([
                                    center[0] + s * radius * ref_dir[0],
                                    center[1] + s * radius * ref_dir[1],
                                    center[2] + s * radius * ref_dir[2],
                                ]);
                                expand([
                                    center[0] + s * radius * v_dir[0],
                                    center[1] + s * radius * v_dir[1],
                                    center[2] + s * radius * v_dir[2],
                                ]);
                            }
                        }
                    }
                }
            }
        }
    }

    if min_p[0] > max_p[0] {
        return Ok(([0.0, 0.0, 0.0], 200.0));
    }
    let target = [
        0.5 * (min_p[0] + max_p[0]),
        0.5 * (min_p[1] + max_p[1]),
        0.5 * (min_p[2] + max_p[2]),
    ];
    let dx = max_p[0] - min_p[0];
    let dy = max_p[1] - min_p[1];
    let dz = max_p[2] - min_p[2];
    let diag = (dx * dx + dy * dy + dz * dz).sqrt();
    let dist = diag.max(10.0) * 4.0 + 100.0;
    Ok((target, dist))
}

fn build_ortho_projection(
    dir: OrthoDirection,
    target: [f64; 3],
    dist: f64,
) -> Result<ViewProjection, DrawError> {
    let proj = match dir {
        OrthoDirection::Top => ViewProjection::plan(target, dist)?,
        OrthoDirection::Bottom => {
            let eye = [target[0], target[1], target[2] - dist];
            ViewProjection::orthographic(eye, target, [0.0, -1.0, 0.0])?
        }
        OrthoDirection::Front => ViewProjection::elevation(target, [0.0, 1.0, 0.0], dist)?,
        OrthoDirection::Rear => ViewProjection::elevation(target, [0.0, -1.0, 0.0], dist)?,
        OrthoDirection::Right => ViewProjection::elevation(target, [-1.0, 0.0, 0.0], dist)?,
        OrthoDirection::Left => ViewProjection::elevation(target, [1.0, 0.0, 0.0], dist)?,
    };
    Ok(proj)
}

fn build_projection_from_dir(
    view_dir: [f64; 3],
    target: [f64; 3],
    dist: f64,
) -> Result<ViewProjection, DrawError> {
    let unit = normalize3_hlr(view_dir, "view_dir")?;
    if unit[2].abs() > 1.0 - 1e-6 {
        let eye = [
            target[0] - dist * unit[0],
            target[1] - dist * unit[1],
            target[2] - dist * unit[2],
        ];
        let up = if unit[2] < 0.0 {
            [0.0, 1.0, 0.0]
        } else {
            [0.0, -1.0, 0.0]
        };
        Ok(ViewProjection::orthographic(eye, target, up)?)
    } else {
        Ok(ViewProjection::elevation(target, unit, dist)?)
    }
}

fn run_hlr_with_true_arcs(
    model: &BrepModel,
    solids: &[SolidId],
    proj: &ViewProjection,
    section: Option<&SectionVolume>,
    cfg: &HlrConfig,
) -> Result<Vec<DrawingCurve>, DrawError> {
    if solids.is_empty() {
        return Ok(Vec::new());
    }
    let drawing = compute_hlr(model, solids, proj, section, cfg)?;
    convert_hlr_drawing(model, proj, &drawing)
}

fn run_sectioned_hlr(
    model: &BrepModel,
    active_solids: &[SolidId],
    filter: &HlrFilter,
    proj: &ViewProjection,
    sec: &SectionVolume,
    cfg: &HlrConfig,
    add_hatch: bool,
) -> Result<Vec<DrawingCurve>, DrawError> {
    let mut sectioned = Vec::new();
    let mut unsectioned = Vec::new();
    for &sid in active_solids {
        if filter.unsectioned_solids.contains(&sid) {
            unsectioned.push(sid);
        } else {
            sectioned.push(sid);
        }
    }

    let mut curves = Vec::new();
    if !sectioned.is_empty() {
        let drawing = compute_hlr(model, &sectioned, proj, Some(sec), cfg)?;
        curves.extend(convert_hlr_drawing(model, proj, &drawing)?);
        if add_hatch {
            curves.extend(hatch_cut_loops(proj, &drawing.cut_loops)?);
        }
    }
    if !unsectioned.is_empty() {
        let uncut = compute_hlr(model, &unsectioned, proj, None, cfg)?;
        curves.extend(convert_hlr_drawing(model, proj, &uncut)?);
    }
    Ok(curves)
}

#[derive(Clone, Copy)]
struct CircleProjection {
    center: [f64; 2],
    radius: f64,
}

struct CoalescedCircleGroup<'a> {
    rep_edge: EdgeId,
    circle: CircleProjection,
    segs: Vec<&'a ProjectedSegment>,
}

fn convert_hlr_drawing(
    model: &BrepModel,
    proj: &ViewProjection,
    drawing: &ProjectedDrawing,
) -> Result<Vec<DrawingCurve>, DrawError> {
    let mut out = Vec::new();
    let mut circle_cache: BTreeMap<EdgeId, Option<CircleProjection>> = BTreeMap::new();
    let mut arc_groups_by_edge: BTreeMap<EdgeId, Vec<&ProjectedSegment>> = BTreeMap::new();

    for seg in &drawing.segments {
        if let EdgeOrigin::BrepEdge(eid) = seg.origin {
            let circle_info = *circle_cache
                .entry(eid)
                .or_insert_with(|| is_edge_circle_coplanar_with_view(model, eid, proj));
            if circle_info.is_some() {
                arc_groups_by_edge.entry(eid).or_default().push(seg);
                continue;
            }
        }
        out.push(DrawingCurve {
            layer: layer_for_visibility(seg.visibility),
            curve: ViewCurve2d::Line {
                a: canon_pt2(seg.a),
                b: canon_pt2(seg.b),
            },
            source_edge: match seg.origin {
                EdgeOrigin::BrepEdge(eid) => Some(eid),
                EdgeOrigin::Silhouette(_) | EdgeOrigin::SectionCut(_) => None,
            },
        });
    }

    // Coalesce split concentric coplanar circular edges (for example cylinder-seam splits from
    // Boolean/fillet trimming) before interval merging so full bores recover as a single Circle.
    let mut coalesced: Vec<CoalescedCircleGroup<'_>> = Vec::new();
    for (eid, segs) in arc_groups_by_edge {
        let Some(Some(circle)) = circle_cache.get(&eid).copied() else {
            continue;
        };
        if let Some(group) = coalesced.iter_mut().find(|g| {
            (g.circle.center[0] - circle.center[0]).hypot(g.circle.center[1] - circle.center[1])
                <= CIRCLE_MERGE_TOL
                && (g.circle.radius - circle.radius).abs() <= CIRCLE_MERGE_TOL
        }) {
            group.segs.extend(segs);
        } else {
            coalesced.push(CoalescedCircleGroup {
                rep_edge: eid,
                circle,
                segs,
            });
        }
    }

    for group in coalesced {
        recover_circle_or_arcs(
            group.rep_edge,
            group.circle.center,
            group.circle.radius,
            &group.segs,
            &mut out,
        );
    }

    Ok(out)
}

#[inline]
const fn layer_for_visibility(vis: SegmentVisibility) -> DrawingLayer {
    match vis {
        SegmentVisibility::Cut | SegmentVisibility::Visible => DrawingLayer::Visible,
        SegmentVisibility::Hidden => DrawingLayer::Hidden,
    }
}

fn is_edge_circle_coplanar_with_view(
    model: &BrepModel,
    eid: EdgeId,
    proj: &ViewProjection,
) -> Option<CircleProjection> {
    if proj.kind() == ViewKind::Perspective {
        return None;
    }
    let edge = model.edges.get(eid)?;
    let Curve::Circle {
        center,
        axis,
        radius,
        ..
    } = &edge.curve
    else {
        return None;
    };
    if !radius.is_finite() || *radius <= DEGEN_TOL {
        return None;
    }
    let fwd = proj.view_direction_at(*center);
    let cross = cross3(*axis, fwd);
    let cross_len = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
    if cross_len > PARALLEL_TOL {
        return None;
    }
    let (c2, _) = proj.project_point(*center).ok()?;
    Some(CircleProjection {
        center: canon_pt2(c2),
        radius: *radius,
    })
}

fn recover_circle_or_arcs(
    eid: EdgeId,
    center: [f64; 2],
    radius: f64,
    segs: &[&ProjectedSegment],
    out: &mut Vec<DrawingCurve>,
) {
    let mut by_layer: BTreeMap<DrawingLayer, Vec<(f64, f64)>> = BTreeMap::new();
    for seg in segs {
        let ang_a = (seg.a[1] - center[1]).atan2(seg.a[0] - center[0]);
        let ang_b = (seg.b[1] - center[1]).atan2(seg.b[0] - center[0]);
        let da = wrap_signed_pi(ang_b - ang_a);
        if da.abs() <= 1e-9 {
            continue;
        }
        let (raw_s, raw_e) = if da > 0.0 {
            (ang_a, ang_a + da)
        } else {
            (ang_a + da, ang_a)
        };
        let list = by_layer
            .entry(layer_for_visibility(seg.visibility))
            .or_default();
        push_wrapped_ccw_interval(raw_s, raw_e, list);
    }

    for (layer, intervals) in by_layer {
        let merged = merge_ccw_circle_intervals(intervals);
        for (start, sweep) in merged {
            if sweep >= TAU - 1e-3 {
                out.push(DrawingCurve {
                    layer,
                    curve: ViewCurve2d::Circle { center, radius },
                    source_edge: Some(eid),
                });
            } else if sweep > 1e-6 {
                out.push(DrawingCurve {
                    layer,
                    curve: ViewCurve2d::Arc {
                        center,
                        radius,
                        start_angle: canon_f64(wrap_0_tau(start)),
                        sweep: canon_f64(sweep),
                    },
                    source_edge: Some(eid),
                });
            }
        }
    }
}

fn push_wrapped_ccw_interval(start: f64, end: f64, out: &mut Vec<(f64, f64)>) {
    let span = end - start;
    if span <= 1e-12 {
        return;
    }
    let s = wrap_0_tau(start);
    let e = s + span;
    if e <= TAU {
        out.push((s, e));
    } else {
        out.push((s, TAU));
        out.push((0.0, e - TAU));
    }
}

fn merge_ccw_circle_intervals(mut intervals: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    if intervals.is_empty() {
        return Vec::new();
    }
    intervals.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (s, e) in intervals {
        if let Some(last) = merged.last_mut()
            && s <= last.1 + 1e-4
        {
            last.1 = last.1.max(e);
            continue;
        }
        merged.push((s, e));
    }

    if merged.len() >= 2
        && merged[0].0 <= 1e-4
        && let Some(&last) = merged.last()
        && last.1 >= TAU - 1e-4
    {
        let tail_start = last.0;
        let combined_end = TAU + merged[0].1;
        merged[0] = (tail_start, combined_end);
        merged.pop();
    }

    merged
        .into_iter()
        .map(|(s, e)| (s, (e - s).min(TAU)))
        .collect()
}

fn hatch_cut_loops(
    proj: &ViewProjection,
    cut_loops: &[CutLoop],
) -> Result<Vec<DrawingCurve>, DrawError> {
    if cut_loops.is_empty() {
        return Ok(Vec::new());
    }
    let mut by_solid: BTreeMap<SolidId, Vec<Vec<[f64; 2]>>> = BTreeMap::new();
    for lp in cut_loops {
        let mut ring = Vec::with_capacity(lp.world_points.len());
        for &wp in &lp.world_points {
            let (p2, _) = proj.project_point(wp)?;
            ring.push(canon_pt2(p2));
        }
        if ring.len() >= 3 {
            by_solid.entry(lp.solid).or_default().push(ring);
        }
    }

    let mut hatch_curves = Vec::new();
    for (solid_idx, rings) in by_solid.into_values().enumerate() {
        let angle = if solid_idx.is_multiple_of(2) {
            FRAC_PI_4
        } else {
            3.0 * FRAC_PI_4
        };
        hatch_polygon_rings(&rings, angle, &mut hatch_curves);
    }
    Ok(hatch_curves)
}

fn hatch_polygon_rings(rings: &[Vec<[f64; 2]>], angle: f64, out: &mut Vec<DrawingCurve>) {
    let mut min_p = [f64::INFINITY; 2];
    let mut max_p = [f64::NEG_INFINITY; 2];
    for ring in rings {
        for &p in ring {
            min_p[0] = min_p[0].min(p[0]);
            min_p[1] = min_p[1].min(p[1]);
            max_p[0] = max_p[0].max(p[0]);
            max_p[1] = max_p[1].max(p[1]);
        }
    }
    if min_p[0] >= max_p[0] || min_p[1] >= max_p[1] {
        return;
    }

    let extent = (max_p[0] - min_p[0]).hypot(max_p[1] - min_p[1]);
    let pitch = (extent / 18.0).clamp(1.25, 4.0);
    let (sa, ca) = angle.sin_cos();
    let dir = [ca, sa];
    let perp = [-sa, ca];

    let mut c_min = f64::INFINITY;
    let mut c_max = f64::NEG_INFINITY;
    for ring in rings {
        for &p in ring {
            let c = p[0] * perp[0] + p[1] * perp[1];
            c_min = c_min.min(c);
            c_max = c_max.max(c);
        }
    }

    let first_k = (c_min / pitch).floor() as i64;
    let last_k = (c_max / pitch).ceil() as i64;
    for k in (first_k + 1)..last_k {
        let c = (k as f64) * pitch;
        let mut xs = Vec::new();
        for ring in rings {
            let n = ring.len();
            for i in 0..n {
                let p0 = ring[i];
                let p1 = ring[(i + 1) % n];
                let d0 = p0[0] * perp[0] + p0[1] * perp[1] - c;
                let d1 = p1[0] * perp[0] + p1[1] * perp[1] - c;
                let crosses = (d0 <= 0.0 && d1 > 0.0) || (d1 <= 0.0 && d0 > 0.0);
                if crosses {
                    let t = d0 / (d0 - d1);
                    let px = p0[0] + t * (p1[0] - p0[0]);
                    let py = p0[1] + t * (p1[1] - p0[1]);
                    xs.push(px * dir[0] + py * dir[1]);
                }
            }
        }
        xs.sort_by(f64::total_cmp);
        for pair in xs.as_chunks::<2>().0 {
            if pair[1] - pair[0] > 1e-6 {
                let a = [
                    canon_f64(dir[0] * pair[0] + perp[0] * c),
                    canon_f64(dir[1] * pair[0] + perp[1] * c),
                ];
                let b = [
                    canon_f64(dir[0] * pair[1] + perp[0] * c),
                    canon_f64(dir[1] * pair[1] + perp[1] * c),
                ];
                out.push(DrawingCurve {
                    layer: DrawingLayer::Hatch,
                    curve: ViewCurve2d::Line { a, b },
                    source_edge: None,
                });
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_half_section_view(
    id: u32,
    name: String,
    model: &BrepModel,
    active_solids: &[SolidId],
    filter: &HlrFilter,
    cut_planes: [SectionPlane; 2],
    view_dir: [f64; 3],
    target: [f64; 3],
    dist: f64,
    origin_sheet_mm: [f64; 2],
    scale: f64,
    cfg: &HlrConfig,
) -> Result<ProjectedView, DrawError> {
    let proj = build_projection_from_dir(view_dir, target, dist)?;
    let fwd = proj.view_direction_at(target);
    let d0 = dot3(cut_planes[0].normal, fwd).abs();
    let d1 = dot3(cut_planes[1].normal, fwd).abs();
    let (cut_plane, div_plane) = if d0 >= d1 {
        (cut_planes[0], cut_planes[1])
    } else {
        (cut_planes[1], cut_planes[0])
    };

    let (o2, _) = proj.project_point(div_plane.origin)?;
    let div_end = [
        div_plane.origin[0] + div_plane.normal[0],
        div_plane.origin[1] + div_plane.normal[1],
        div_plane.origin[2] + div_plane.normal[2],
    ];
    let (e2, _) = proj.project_point(div_end)?;
    let n2_raw = [e2[0] - o2[0], e2[1] - o2[1]];
    let n2_len = n2_raw[0].hypot(n2_raw[1]);
    if n2_len <= 1e-6 {
        let sec = SectionVolume::half_space(cut_plane);
        let mut curves = run_sectioned_hlr(model, active_solids, filter, &proj, &sec, cfg, true)?;
        scale_and_sort_curves(&mut curves, scale);
        let bounds_2d = compute_curves_bounds(&curves);
        return Ok(ProjectedView {
            id,
            name,
            origin_sheet_mm,
            scale,
            projection: proj,
            curves,
            bounds_2d,
        });
    }
    let n2 = [n2_raw[0] / n2_len, n2_raw[1] / n2_len];
    let t2 = [-n2[1], n2[0]];

    let uncut_curves = run_hlr_with_true_arcs(model, active_solids, &proj, None, cfg)?;
    let sec_vol = SectionVolume::half_space(cut_plane);
    let sec_curves = run_sectioned_hlr(model, active_solids, filter, &proj, &sec_vol, cfg, true)?;

    let mut out = Vec::new();
    for dc in uncut_curves {
        clip_curve_to_half_plane(&dc, o2, n2, true, &mut out);
    }
    for dc in sec_curves {
        clip_curve_to_half_plane(&dc, o2, n2, false, &mut out);
    }

    let raw_bounds = compute_curves_bounds(&out);
    if raw_bounds.0[0] <= raw_bounds.1[0] {
        let mut t_min = f64::INFINITY;
        let mut t_max = f64::NEG_INFINITY;
        for px in [raw_bounds.0[0], raw_bounds.1[0]] {
            for py in [raw_bounds.0[1], raw_bounds.1[1]] {
                let tv = (px - o2[0]) * t2[0] + (py - o2[1]) * t2[1];
                t_min = t_min.min(tv);
                t_max = t_max.max(tv);
            }
        }
        if t_max > t_min {
            out.push(DrawingCurve {
                layer: DrawingLayer::Center,
                curve: ViewCurve2d::Line {
                    a: [o2[0] + (t_min - 2.0) * t2[0], o2[1] + (t_min - 2.0) * t2[1]],
                    b: [o2[0] + (t_max + 2.0) * t2[0], o2[1] + (t_max + 2.0) * t2[1]],
                },
                source_edge: None,
            });
        }
    }

    scale_and_sort_curves(&mut out, scale);
    let bounds_2d = compute_curves_bounds(&out);
    Ok(ProjectedView {
        id,
        name,
        origin_sheet_mm,
        scale,
        projection: proj,
        curves: out,
        bounds_2d,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_offset_section_view(
    id: u32,
    name: String,
    model: &BrepModel,
    active_solids: &[SolidId],
    filter: &HlrFilter,
    slabs: &[SectionVolume],
    dist: f64,
    origin_sheet_mm: [f64; 2],
    scale: f64,
    cfg: &HlrConfig,
) -> Result<ProjectedView, DrawError> {
    let Some(first_slab) = slabs.first() else {
        return Err(DrawError::Hlr(HlrError::InvalidSectionPlane(
            "offset section view requires at least one SectionVolume slab".to_string(),
        )));
    };
    let proj = ViewProjection::section(&first_slab.plane, dist)?;
    let mut combined = Vec::new();
    for slab in slabs {
        let mut curves = run_sectioned_hlr(model, active_solids, filter, &proj, slab, cfg, true)?;
        combined.append(&mut curves);
    }
    scale_and_sort_curves(&mut combined, scale);
    combined.dedup_by(|a, b| a.layer == b.layer && curves_approx_equal(&a.curve, &b.curve));
    let bounds_2d = compute_curves_bounds(&combined);
    Ok(ProjectedView {
        id,
        name,
        origin_sheet_mm,
        scale,
        projection: proj,
        curves: combined,
        bounds_2d,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_detail_from_projection(
    id: u32,
    name: String,
    model: &BrepModel,
    active_solids: &[SolidId],
    base_proj: &ViewProjection,
    center_2d: [f64; 2],
    radius_2d: f64,
    origin_sheet_mm: [f64; 2],
    detail_scale: f64,
    cfg: &HlrConfig,
) -> Result<ProjectedView, DrawError> {
    if !center_2d[0].is_finite()
        || !center_2d[1].is_finite()
        || !radius_2d.is_finite()
        || radius_2d <= 0.0
    {
        return Err(DrawError::Hlr(HlrError::InvalidGeometry(
            "detail view requires finite center_2d and positive radius_2d".to_string(),
        )));
    }

    let raw = run_hlr_with_true_arcs(model, active_solids, base_proj, None, cfg)?;
    let mut cropped = Vec::new();
    for dc in raw {
        clip_curve_to_circle(&dc, center_2d, radius_2d, &mut cropped);
    }
    for dc in &mut cropped {
        translate_curve_in_place(&mut dc.curve, [-center_2d[0], -center_2d[1]]);
    }
    cropped.push(DrawingCurve {
        layer: DrawingLayer::Border,
        curve: ViewCurve2d::Circle {
            center: [0.0, 0.0],
            radius: radius_2d,
        },
        source_edge: None,
    });

    scale_and_sort_curves(&mut cropped, detail_scale);
    let bounds_2d = compute_curves_bounds(&cropped);
    let shifted_proj = shift_projection_origin_2d(base_proj, center_2d)?;

    Ok(ProjectedView {
        id,
        name,
        origin_sheet_mm,
        scale: detail_scale,
        projection: shifted_proj,
        curves: cropped,
        bounds_2d,
    })
}

fn shift_projection_origin_2d(
    base: &ViewProjection,
    offset_2d: [f64; 2],
) -> Result<ViewProjection, DrawError> {
    if base.kind() == ViewKind::Perspective {
        return Err(DrawError::Hlr(HlrError::InvalidCamera(
            "detail view cropping is only supported on orthographic projections".to_string(),
        )));
    }
    let fwd = base.view_direction_at([0.0, 0.0, 0.0]);
    let (right_3, up_3) = extract_ortho_basis(base)?;
    let eye = find_eye_from_projection(base, right_3, up_3)?;
    let shift3 = [
        offset_2d[0] * right_3[0] + offset_2d[1] * up_3[0],
        offset_2d[0] * right_3[1] + offset_2d[1] * up_3[1],
        offset_2d[0] * right_3[2] + offset_2d[1] * up_3[2],
    ];
    let new_eye = [eye[0] + shift3[0], eye[1] + shift3[1], eye[2] + shift3[2]];
    let new_target = [
        new_eye[0] + 100.0 * fwd[0],
        new_eye[1] + 100.0 * fwd[1],
        new_eye[2] + 100.0 * fwd[2],
    ];
    Ok(ViewProjection::orthographic(new_eye, new_target, up_3)?)
}

fn extract_ortho_basis(proj: &ViewProjection) -> Result<([f64; 3], [f64; 3]), DrawError> {
    let (o2, _) = proj.project_point([0.0, 0.0, 0.0])?;
    let mut right = [0.0_f64; 3];
    let mut up = [0.0_f64; 3];
    let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for i in 0..3 {
        let (p2, _) = proj.project_point(axes[i])?;
        right[i] = p2[0] - o2[0];
        up[i] = p2[1] - o2[1];
    }
    Ok((
        normalize3_hlr(right, "extracted right basis")?,
        normalize3_hlr(up, "extracted up basis")?,
    ))
}

fn find_eye_from_projection(
    proj: &ViewProjection,
    right: [f64; 3],
    up: [f64; 3],
) -> Result<[f64; 3], DrawError> {
    let (o2, depth0) = proj.project_point([0.0, 0.0, 0.0])?;
    let fwd = proj.view_direction_at([0.0, 0.0, 0.0]);
    // Because p = [0,0,0]: rx = -dot(eye, right), ry = -dot(eye, up), depth0 = -dot(eye, fwd)
    Ok([
        -(o2[0] * right[0] + o2[1] * up[0] + depth0 * fwd[0]),
        -(o2[0] * right[1] + o2[1] * up[1] + depth0 * fwd[1]),
        -(o2[0] * right[2] + o2[1] * up[2] + depth0 * fwd[2]),
    ])
}

fn build_flat_pattern_view(
    id: u32,
    name: String,
    profile: &Profile2d,
    bend_lines: &[([f64; 2], [f64; 2], bool, String)],
    origin_sheet_mm: [f64; 2],
    scale: f64,
) -> Result<ProjectedView, DrawError> {
    let norm = profile.validate_and_normalize()?;
    let proj = ViewProjection::plan([0.0, 0.0, 0.0], 100.0)?;
    let mut curves = Vec::new();

    append_profile_loop_curves(&norm.outer, &mut curves);
    for hole in &norm.holes {
        append_profile_loop_curves(hole, &mut curves);
    }
    for (start, end, is_up, _) in bend_lines {
        let start = *start;
        let end = *end;
        let is_up = *is_up;
        if !start[0].is_finite()
            || !start[1].is_finite()
            || !end[0].is_finite()
            || !end[1].is_finite()
        {
            return Err(DrawError::Hlr(HlrError::InvalidGeometry(
                "flat-pattern bend line contains non-finite coordinates".to_string(),
            )));
        }
        curves.push(DrawingCurve {
            layer: if is_up {
                DrawingLayer::BendUp
            } else {
                DrawingLayer::BendDown
            },
            curve: ViewCurve2d::Line {
                a: canon_pt2(start),
                b: canon_pt2(end),
            },
            source_edge: None,
        });
    }

    scale_and_sort_curves(&mut curves, scale);
    let bounds_2d = compute_curves_bounds(&curves);
    Ok(ProjectedView {
        id,
        name,
        origin_sheet_mm,
        scale,
        projection: proj,
        curves,
        bounds_2d,
    })
}

fn append_profile_loop_curves(lp: &ProfileLoop2d, out: &mut Vec<DrawingCurve>) {
    for seg in &lp.segments {
        let curve = match seg {
            ProfileSegment2d::Line { start, end } => ViewCurve2d::Line {
                a: canon_pt2(*start),
                b: canon_pt2(*end),
            },
            ProfileSegment2d::Circle { center, radius, .. } => ViewCurve2d::Circle {
                center: canon_pt2(*center),
                radius: *radius,
            },
            ProfileSegment2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => ViewCurve2d::Arc {
                center: canon_pt2(*center),
                radius: *radius,
                start_angle: canon_f64(*start_angle),
                sweep: canon_f64(*sweep),
            },
            ProfileSegment2d::Nurbs(nc) => ViewCurve2d::Nurbs(nc.clone()),
        };
        out.push(DrawingCurve {
            layer: DrawingLayer::Visible,
            curve,
            source_edge: None,
        });
    }
}

fn apply_broken_collapse(
    curves: &[DrawingCurve],
    axis_x: bool,
    gap_start: f64,
    gap_end: f64,
) -> Result<Vec<DrawingCurve>, DrawError> {
    if !gap_start.is_finite() || !gap_end.is_finite() || gap_end <= gap_start + DEGEN_TOL {
        return Err(DrawError::Hlr(HlrError::InvalidGeometry(format!(
            "broken view requires finite gap_start < gap_end, got [{gap_start}, {gap_end}]"
        ))));
    }
    let gap_span = gap_end - gap_start;
    let retained_gap = (0.15 * gap_span).clamp(0.5, 4.0).min(0.5 * gap_span);
    let shift = gap_span - retained_gap;
    let axis = if axis_x { 0usize } else { 1usize };
    let perp = 1 - axis;

    let mut out = Vec::new();
    let mut perp_min = f64::INFINITY;
    let mut perp_max = f64::NEG_INFINITY;

    let shift_pt = |p: [f64; 2]| -> [f64; 2] {
        let mut q = p;
        if q[axis] >= gap_end - 1e-9 {
            q[axis] -= shift;
        }
        q
    };

    for dc in curves {
        match &dc.curve {
            ViewCurve2d::Line { a, b } => {
                let (c0, c1) = (a[axis], b[axis]);
                if c0 <= gap_start + 1e-9 && c1 <= gap_start + 1e-9 {
                    perp_min = perp_min.min(a[perp]).min(b[perp]);
                    perp_max = perp_max.max(a[perp]).max(b[perp]);
                    out.push(dc.clone());
                } else if c0 >= gap_end - 1e-9 && c1 >= gap_end - 1e-9 {
                    perp_min = perp_min.min(a[perp]).min(b[perp]);
                    perp_max = perp_max.max(a[perp]).max(b[perp]);
                    out.push(DrawingCurve {
                        layer: dc.layer,
                        curve: ViewCurve2d::Line {
                            a: shift_pt(*a),
                            b: shift_pt(*b),
                        },
                        source_edge: dc.source_edge,
                    });
                } else {
                    let dc_ax = c1 - c0;
                    if dc_ax.abs() > 1e-12 {
                        let t_lo = (gap_start - c0) / dc_ax;
                        let t_hi = (gap_end - c0) / dc_ax;
                        let lerp_pt = |t: f64| [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
                        let (ta0, ta1) = if dc_ax > 0.0 {
                            (0.0, t_lo.min(1.0))
                        } else {
                            (t_lo.max(0.0), 1.0)
                        };
                        if ta1 > ta0 + 1e-9 {
                            let pa = lerp_pt(ta0);
                            let pb = lerp_pt(ta1);
                            perp_min = perp_min.min(pa[perp]).min(pb[perp]);
                            perp_max = perp_max.max(pa[perp]).max(pb[perp]);
                            out.push(DrawingCurve {
                                layer: dc.layer,
                                curve: ViewCurve2d::Line { a: pa, b: pb },
                                source_edge: dc.source_edge,
                            });
                        }
                        let (tb0, tb1) = if dc_ax > 0.0 {
                            (t_hi.max(0.0), 1.0)
                        } else {
                            (0.0, t_hi.min(1.0))
                        };
                        if tb1 > tb0 + 1e-9 {
                            let pa = lerp_pt(tb0);
                            let pb = lerp_pt(tb1);
                            perp_min = perp_min.min(pa[perp]).min(pb[perp]);
                            perp_max = perp_max.max(pa[perp]).max(pb[perp]);
                            out.push(DrawingCurve {
                                layer: dc.layer,
                                curve: ViewCurve2d::Line {
                                    a: shift_pt(pa),
                                    b: shift_pt(pb),
                                },
                                source_edge: dc.source_edge,
                            });
                        }
                    }
                }
            }
            ViewCurve2d::Circle { center, radius } => {
                let lo = center[axis] - radius;
                let hi = center[axis] + radius;
                if hi <= gap_start + 1e-9 {
                    perp_min = perp_min.min(center[perp] - radius);
                    perp_max = perp_max.max(center[perp] + radius);
                    out.push(dc.clone());
                } else if lo >= gap_end - 1e-9 {
                    perp_min = perp_min.min(center[perp] - radius);
                    perp_max = perp_max.max(center[perp] + radius);
                    out.push(DrawingCurve {
                        layer: dc.layer,
                        curve: ViewCurve2d::Circle {
                            center: shift_pt(*center),
                            radius: *radius,
                        },
                        source_edge: dc.source_edge,
                    });
                }
            }
            ViewCurve2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                let lo = center[axis] - radius;
                let hi = center[axis] + radius;
                if hi <= gap_start + 1e-9 {
                    perp_min = perp_min.min(center[perp] - radius);
                    perp_max = perp_max.max(center[perp] + radius);
                    out.push(dc.clone());
                } else if lo >= gap_end - 1e-9 {
                    perp_min = perp_min.min(center[perp] - radius);
                    perp_max = perp_max.max(center[perp] + radius);
                    out.push(DrawingCurve {
                        layer: dc.layer,
                        curve: ViewCurve2d::Arc {
                            center: shift_pt(*center),
                            radius: *radius,
                            start_angle: *start_angle,
                            sweep: *sweep,
                        },
                        source_edge: dc.source_edge,
                    });
                }
            }
            ViewCurve2d::Nurbs(nc) => {
                let (bmin, bmax) = nc.bounding_box();
                if bmax[axis] <= gap_start + 1e-9 {
                    perp_min = perp_min.min(bmin[perp]);
                    perp_max = perp_max.max(bmax[perp]);
                    out.push(dc.clone());
                } else if bmin[axis] >= gap_end - 1e-9 {
                    perp_min = perp_min.min(bmin[perp]);
                    perp_max = perp_max.max(bmax[perp]);
                    let shifted = nc
                        .control_points()
                        .iter()
                        .map(|&[wu, wv, w]| {
                            let mut pt = [wu / w, wv / w];
                            pt[axis] -= shift;
                            [pt[0] * w, pt[1] * w, w]
                        })
                        .collect();
                    if let Ok(new_nc) = NurbsCurve2d::new(nc.degree(), nc.knots().to_vec(), shifted)
                    {
                        out.push(DrawingCurve {
                            layer: dc.layer,
                            curve: ViewCurve2d::Nurbs(new_nc),
                            source_edge: dc.source_edge,
                        });
                    }
                }
            }
        }
    }

    if perp_min < perp_max {
        let p0 = perp_min - 1.5;
        let p1 = perp_max + 1.5;
        let pm = 0.5 * (p0 + p1);
        let zig = (0.35 * retained_gap).min(1.5);
        for break_x in [gap_start, gap_start + retained_gap] {
            let mk_pt = |ax_val: f64, pr_val: f64| -> [f64; 2] {
                if axis_x {
                    [ax_val, pr_val]
                } else {
                    [pr_val, ax_val]
                }
            };
            let pts = [
                mk_pt(break_x, p0),
                mk_pt(break_x, pm - zig),
                mk_pt(break_x + zig, pm - 0.5 * zig),
                mk_pt(break_x - zig, pm + 0.5 * zig),
                mk_pt(break_x, pm + zig),
                mk_pt(break_x, p1),
            ];
            for w in pts.windows(2) {
                out.push(DrawingCurve {
                    layer: DrawingLayer::Visible,
                    curve: ViewCurve2d::Line { a: w[0], b: w[1] },
                    source_edge: None,
                });
            }
        }
    }

    Ok(out)
}

fn clip_curve_to_half_plane(
    dc: &DrawingCurve,
    o: [f64; 2],
    n: [f64; 2],
    keep_positive: bool,
    out: &mut Vec<DrawingCurve>,
) {
    let signed = |p: [f64; 2]| -> f64 {
        let s = (p[0] - o[0]) * n[0] + (p[1] - o[1]) * n[1];
        if keep_positive { s } else { -s }
    };

    match &dc.curve {
        ViewCurve2d::Line { a, b } => {
            let da = signed(*a);
            let db = signed(*b);
            if da >= -1e-9 && db >= -1e-9 {
                out.push(dc.clone());
            } else if da >= -1e-9 || db >= -1e-9 {
                let t = da / (da - db);
                let hit = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
                let (na, nb) = if da >= 0.0 { (*a, hit) } else { (hit, *b) };
                if (nb[0] - na[0]).hypot(nb[1] - na[1]) > 1e-6 {
                    out.push(DrawingCurve {
                        layer: dc.layer,
                        curve: ViewCurve2d::Line { a: na, b: nb },
                        source_edge: dc.source_edge,
                    });
                }
            }
        }
        ViewCurve2d::Circle { center, radius } => {
            let dc_val = signed(*center);
            if dc_val >= *radius - 1e-9 {
                out.push(dc.clone());
            } else if dc_val > -*radius + 1e-9 {
                let nx = if keep_positive { n[0] } else { -n[0] };
                let ny = if keep_positive { n[1] } else { -n[1] };
                let phi = ny.atan2(nx);
                let half = (-dc_val / *radius).clamp(-1.0, 1.0).acos();
                let start = wrap_0_tau(phi - half);
                let sweep = 2.0 * half;
                out.push(DrawingCurve {
                    layer: dc.layer,
                    curve: ViewCurve2d::Arc {
                        center: *center,
                        radius: *radius,
                        start_angle: start,
                        sweep,
                    },
                    source_edge: dc.source_edge,
                });
            }
        }
        ViewCurve2d::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => {
            let dc_val = signed(*center);
            if dc_val >= *radius - 1e-9 {
                out.push(dc.clone());
            } else if dc_val > -*radius + 1e-9 {
                let n_sub = 24usize;
                let mut inside_ranges: Vec<(f64, f64)> = Vec::new();
                let mut cur_start: Option<f64> = None;
                for k in 0..=n_sub {
                    let u = k as f64 / n_sub as f64;
                    let ang = start_angle + u * sweep;
                    let pt = [
                        center[0] + radius * ang.cos(),
                        center[1] + radius * ang.sin(),
                    ];
                    if signed(pt) >= -1e-6 {
                        if cur_start.is_none() {
                            cur_start = Some(u);
                        }
                    } else if let Some(u0) = cur_start.take() {
                        inside_ranges.push((u0, (k.saturating_sub(1)) as f64 / n_sub as f64));
                    }
                }
                if let Some(u0) = cur_start {
                    inside_ranges.push((u0, 1.0));
                }
                for (u0, u1) in inside_ranges {
                    if u1 > u0 + 1e-6 {
                        out.push(DrawingCurve {
                            layer: dc.layer,
                            curve: ViewCurve2d::Arc {
                                center: *center,
                                radius: *radius,
                                start_angle: start_angle + u0 * sweep,
                                sweep: (u1 - u0) * sweep,
                            },
                            source_edge: dc.source_edge,
                        });
                    }
                }
            }
        }
        ViewCurve2d::Nurbs(nc) => {
            let (t0, t1) = nc.domain();
            if let Ok(p) = nc.eval(0.5 * (t0 + t1))
                && signed(p) >= -1e-9
            {
                out.push(dc.clone());
            }
        }
    }
}

fn clip_curve_to_circle(dc: &DrawingCurve, c: [f64; 2], r: f64, out: &mut Vec<DrawingCurve>) {
    match &dc.curve {
        ViewCurve2d::Line { a, b } => {
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let fx = a[0] - c[0];
            let fy = a[1] - c[1];
            let aq = dx * dx + dy * dy;
            if aq <= 1e-18 {
                return;
            }
            let bq = 2.0 * (fx * dx + fy * dy);
            let cq = fx * fx + fy * fy - r * r;
            let disc = bq * bq - 4.0 * aq * cq;
            if disc <= 1e-12 {
                return;
            }
            let sq = disc.sqrt();
            let t0 = ((-bq - sq) / (2.0 * aq)).max(0.0);
            let t1 = ((-bq + sq) / (2.0 * aq)).min(1.0);
            if t1 > t0 + 1e-7 {
                out.push(DrawingCurve {
                    layer: dc.layer,
                    curve: ViewCurve2d::Line {
                        a: [a[0] + t0 * dx, a[1] + t0 * dy],
                        b: [a[0] + t1 * dx, a[1] + t1 * dy],
                    },
                    source_edge: dc.source_edge,
                });
            }
        }
        ViewCurve2d::Circle { center, radius } => {
            let dist = (center[0] - c[0]).hypot(center[1] - c[1]);
            if dist + radius <= r + 1e-7 {
                out.push(dc.clone());
            } else if dist < radius + r - 1e-7 && dist + r > radius + 1e-7 && dist > 1e-12 {
                let cos_a = ((radius * radius + dist * dist - r * r) / (2.0 * radius * dist))
                    .clamp(-1.0, 1.0);
                let half = cos_a.acos();
                let phi = (c[1] - center[1]).atan2(c[0] - center[0]);
                out.push(DrawingCurve {
                    layer: dc.layer,
                    curve: ViewCurve2d::Arc {
                        center: *center,
                        radius: *radius,
                        start_angle: wrap_0_tau(phi - half),
                        sweep: 2.0 * half,
                    },
                    source_edge: dc.source_edge,
                });
            }
        }
        ViewCurve2d::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => {
            let dist = (center[0] - c[0]).hypot(center[1] - c[1]);
            if dist + radius <= r + 1e-7 {
                out.push(dc.clone());
                return;
            }
            let n_sub = 16usize;
            let mut inside_ranges: Vec<(f64, f64)> = Vec::new();
            let mut cur_start: Option<f64> = None;
            for k in 0..=n_sub {
                let u = k as f64 / n_sub as f64;
                let ang = start_angle + u * sweep;
                let px = center[0] + radius * ang.cos();
                let py = center[1] + radius * ang.sin();
                let inside = (px - c[0]).hypot(py - c[1]) <= r + 1e-6;
                match (inside, cur_start) {
                    (true, None) => cur_start = Some(u),
                    (false, Some(u0)) => {
                        inside_ranges.push((u0, (k.saturating_sub(1)) as f64 / n_sub as f64));
                        cur_start = None;
                    }
                    _ => {}
                }
            }
            if let Some(u0) = cur_start {
                inside_ranges.push((u0, 1.0));
            }
            for (u0, u1) in inside_ranges {
                if u1 > u0 + 1e-6 {
                    out.push(DrawingCurve {
                        layer: dc.layer,
                        curve: ViewCurve2d::Arc {
                            center: *center,
                            radius: *radius,
                            start_angle: start_angle + u0 * sweep,
                            sweep: (u1 - u0) * sweep,
                        },
                        source_edge: dc.source_edge,
                    });
                }
            }
        }
        ViewCurve2d::Nurbs(nc) => {
            let (t0, t1) = nc.domain();
            if let Ok(pm) = nc.eval(0.5 * (t0 + t1))
                && (pm[0] - c[0]).hypot(pm[1] - c[1]) <= r + 1e-6
            {
                out.push(dc.clone());
            }
        }
    }
}

fn translate_curve_in_place(curve: &mut ViewCurve2d, delta: [f64; 2]) {
    match curve {
        ViewCurve2d::Line { a, b } => {
            a[0] += delta[0];
            a[1] += delta[1];
            b[0] += delta[0];
            b[1] += delta[1];
        }
        ViewCurve2d::Circle { center, .. } | ViewCurve2d::Arc { center, .. } => {
            center[0] += delta[0];
            center[1] += delta[1];
        }
        ViewCurve2d::Nurbs(nc) => {
            let pts: Vec<[f64; 3]> = nc
                .control_points()
                .iter()
                .map(|&[wu, wv, w]| [wu + delta[0] * w, wv + delta[1] * w, w])
                .collect();
            if let Ok(shifted) = NurbsCurve2d::new(nc.degree(), nc.knots().to_vec(), pts) {
                *nc = shifted;
            }
        }
    }
}

fn scale_and_sort_curves(curves: &mut [DrawingCurve], scale: f64) {
    for dc in curves.iter_mut() {
        scale_curve_in_place(&mut dc.curve, scale);
    }
    curves.sort_by(cmp_drawing_curve);
}

fn scale_curve_in_place(curve: &mut ViewCurve2d, scale: f64) {
    match curve {
        ViewCurve2d::Line { a, b } => {
            *a = [canon_f64(a[0] * scale), canon_f64(a[1] * scale)];
            *b = [canon_f64(b[0] * scale), canon_f64(b[1] * scale)];
        }
        ViewCurve2d::Circle { center, radius } => {
            *center = [canon_f64(center[0] * scale), canon_f64(center[1] * scale)];
            *radius = canon_f64(*radius * scale);
        }
        ViewCurve2d::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => {
            *center = [canon_f64(center[0] * scale), canon_f64(center[1] * scale)];
            *radius = canon_f64(*radius * scale);
            *start_angle = canon_f64(*start_angle);
            *sweep = canon_f64(*sweep);
        }
        ViewCurve2d::Nurbs(nc) => {
            let pts: Vec<[f64; 3]> = nc
                .control_points()
                .iter()
                .map(|&[wu, wv, w]| [canon_f64(wu * scale), canon_f64(wv * scale), w])
                .collect();
            if let Ok(scaled) = NurbsCurve2d::new(nc.degree(), nc.knots().to_vec(), pts) {
                *nc = scaled;
            }
        }
    }
}

fn cmp_drawing_curve(lhs: &DrawingCurve, rhs: &DrawingCurve) -> Ordering {
    lhs.layer
        .cmp(&rhs.layer)
        .then_with(|| cmp_view_curve(&lhs.curve, &rhs.curve))
        .then_with(|| lhs.source_edge.cmp(&rhs.source_edge))
}

fn cmp_view_curve(lhs: &ViewCurve2d, rhs: &ViewCurve2d) -> Ordering {
    let rank = |c: &ViewCurve2d| -> u8 {
        match c {
            ViewCurve2d::Line { .. } => 0,
            ViewCurve2d::Circle { .. } => 1,
            ViewCurve2d::Arc { .. } => 2,
            ViewCurve2d::Nurbs(_) => 3,
        }
    };
    rank(lhs).cmp(&rank(rhs)).then_with(|| match (lhs, rhs) {
        (ViewCurve2d::Line { a: a1, b: b1 }, ViewCurve2d::Line { a: a2, b: b2 }) => {
            cmp_pt2(a1, a2).then_with(|| cmp_pt2(b1, b2))
        }
        (
            ViewCurve2d::Circle {
                center: c1,
                radius: r1,
            },
            ViewCurve2d::Circle {
                center: c2,
                radius: r2,
            },
        ) => cmp_pt2(c1, c2).then_with(|| canon_f64(*r1).total_cmp(&canon_f64(*r2))),
        (
            ViewCurve2d::Arc {
                center: c1,
                radius: r1,
                start_angle: s1,
                sweep: w1,
            },
            ViewCurve2d::Arc {
                center: c2,
                radius: r2,
                start_angle: s2,
                sweep: w2,
            },
        ) => cmp_pt2(c1, c2)
            .then_with(|| canon_f64(*r1).total_cmp(&canon_f64(*r2)))
            .then_with(|| canon_f64(*s1).total_cmp(&canon_f64(*s2)))
            .then_with(|| canon_f64(*w1).total_cmp(&canon_f64(*w2))),
        (ViewCurve2d::Nurbs(n1), ViewCurve2d::Nurbs(n2)) => {
            n1.control_points().len().cmp(&n2.control_points().len())
        }
        _ => Ordering::Equal,
    })
}

fn curves_approx_equal(lhs: &ViewCurve2d, rhs: &ViewCurve2d) -> bool {
    match (lhs, rhs) {
        (ViewCurve2d::Line { a: a1, b: b1 }, ViewCurve2d::Line { a: a2, b: b2 }) => {
            let direct = (a1[0] - a2[0]).hypot(a1[1] - a2[1]) <= 1e-6
                && (b1[0] - b2[0]).hypot(b1[1] - b2[1]) <= 1e-6;
            let rev = (a1[0] - b2[0]).hypot(a1[1] - b2[1]) <= 1e-6
                && (b1[0] - a2[0]).hypot(b1[1] - a2[1]) <= 1e-6;
            direct || rev
        }
        (
            ViewCurve2d::Circle {
                center: c1,
                radius: r1,
            },
            ViewCurve2d::Circle {
                center: c2,
                radius: r2,
            },
        ) => (c1[0] - c2[0]).hypot(c1[1] - c2[1]) <= 1e-6 && (r1 - r2).abs() <= 1e-6,
        _ => false,
    }
}

fn compute_curves_bounds(curves: &[DrawingCurve]) -> ([f64; 2], [f64; 2]) {
    let mut bmin = [f64::INFINITY; 2];
    let mut bmax = [f64::NEG_INFINITY; 2];
    for dc in curves {
        expand_curve_bounds(&dc.curve, &mut bmin, &mut bmax);
    }
    if bmin[0] > bmax[0] {
        ([0.0, 0.0], [0.0, 0.0])
    } else {
        (canon_pt2(bmin), canon_pt2(bmax))
    }
}

fn expand_curve_bounds(curve: &ViewCurve2d, bmin: &mut [f64; 2], bmax: &mut [f64; 2]) {
    let mut exp = |p: [f64; 2]| {
        bmin[0] = bmin[0].min(p[0]);
        bmin[1] = bmin[1].min(p[1]);
        bmax[0] = bmax[0].max(p[0]);
        bmax[1] = bmax[1].max(p[1]);
    };
    match curve {
        ViewCurve2d::Line { a, b } => {
            exp(*a);
            exp(*b);
        }
        ViewCurve2d::Circle { center, radius } => {
            exp([center[0] - radius, center[1] - radius]);
            exp([center[0] + radius, center[1] + radius]);
        }
        ViewCurve2d::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => {
            let steps = 8usize;
            for k in 0..=steps {
                let ang = start_angle + (k as f64 / steps as f64) * sweep;
                exp([
                    center[0] + radius * ang.cos(),
                    center[1] + radius * ang.sin(),
                ]);
            }
        }
        ViewCurve2d::Nurbs(nc) => {
            let (nmin, nmax) = nc.bounding_box();
            exp(nmin);
            exp(nmax);
        }
    }
}

#[inline]
fn cmp_pt2(a: &[f64; 2], b: &[f64; 2]) -> Ordering {
    canon_f64(a[0])
        .total_cmp(&canon_f64(b[0]))
        .then_with(|| canon_f64(a[1]).total_cmp(&canon_f64(b[1])))
}

#[inline]
fn wrap_0_tau(a: f64) -> f64 {
    let w = a.rem_euclid(TAU);
    if (w - TAU).abs() <= 1e-12 { 0.0 } else { w }
}

#[inline]
fn wrap_signed_pi(mut a: f64) -> f64 {
    while a <= -PI {
        a += TAU;
    }
    while a > PI {
        a -= TAU;
    }
    a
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

fn normalize3_hlr(v: [f64; 3], label: &str) -> Result<[f64; 3], DrawError> {
    if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
        return Err(DrawError::Hlr(HlrError::InvalidCamera(format!(
            "{label} has non-finite coordinates"
        ))));
    }
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len <= 1e-12 {
        return Err(DrawError::Hlr(HlrError::InvalidCamera(format!(
            "{label} has near-zero length"
        ))));
    }
    Ok([v[0] / len, v[1] / len, v[2] / len])
}

#[cfg(test)]
mod tests {
    use cadr::brep::{ExtrudeConfig, OriginFeature, extrude_profile};

    use super::*;

    #[test]
    fn views_recover_true_circles_apply_filters_and_support_section_broken_aux()
    -> Result<(), Box<dyn std::error::Error>> {
        let outer = ProfileLoop2d::polygon(&[[0.0, 0.0], [60.0, 0.0], [60.0, 30.0], [0.0, 30.0]])?;
        let hole = ProfileLoop2d::circle([30.0, 15.0], 8.0)?.with_segment_ids(vec![10])?;
        let prof = Profile2d::xy(outer, vec![hole])?;
        let mut model = BrepModel::new();
        let (part_solid, _) = extrude_profile(
            &mut model,
            &prof,
            ExtrudeConfig::new(10.0, false, OriginFeature::new(1, 0)),
        )?;
        let fastener = model.make_box([28.0, 13.0, 10.0], [4.0, 4.0, 6.0])?;

        let filter = HlrFilter {
            excluded_solids: BTreeSet::from([fastener]),
            ..HlrFilter::default()
        };
        let cfg = HlrConfig::default();

        let v_front = project_view(
            1,
            "FRONT",
            &model,
            &[part_solid, fastener],
            ViewSpec::Orthographic {
                dir: OrthoDirection::Front,
                standard: ProjectionStandard::AsmeThirdAngle,
            },
            &filter,
            [60.0, 60.0],
            1.0,
            &cfg,
        )?;
        let v_top = project_view(
            2,
            "TOP",
            &model,
            &[part_solid, fastener],
            ViewSpec::Orthographic {
                dir: OrthoDirection::Top,
                standard: ProjectionStandard::AsmeThirdAngle,
            },
            &filter,
            [60.0, 130.0],
            1.0,
            &cfg,
        )?;
        assert!(
            v_top.curves.iter().any(|c| matches!(
                c.curve,
                ViewCurve2d::Circle { radius, .. } if (radius - 8.0).abs() < 1e-6
            )),
            "expected true Circle recovery for through-hole bore"
        );

        let top_asme = recommended_ortho_origin_mm(
            &v_front,
            v_top.bounds_2d,
            OrthoDirection::Top,
            ProjectionStandard::AsmeThirdAngle,
            25.0,
        );
        let top_iso = recommended_ortho_origin_mm(
            &v_front,
            v_top.bounds_2d,
            OrthoDirection::Top,
            ProjectionStandard::IsoFirstAngle,
            25.0,
        );
        assert!(top_asme[1] > v_front.origin_sheet_mm[1]);
        assert!(top_iso[1] < v_front.origin_sheet_mm[1]);

        let v_half = project_view(
            3,
            "HALF SEC",
            &model,
            &[part_solid],
            ViewSpec::HalfSection {
                cut_planes: [
                    SectionPlane::vertical([30.0, 15.0, 5.0], [0.0, 1.0, 0.0])?,
                    SectionPlane::vertical([30.0, 15.0, 5.0], [1.0, 0.0, 0.0])?,
                ],
                view_dir: [0.0, 1.0, 0.0],
            },
            &HlrFilter::default(),
            [180.0, 60.0],
            1.0,
            &cfg,
        )?;
        assert!(
            v_half
                .curves
                .iter()
                .any(|c| c.layer == DrawingLayer::Center)
        );

        let v_off = project_view(
            4,
            "OFFSET SEC",
            &model,
            &[part_solid],
            ViewSpec::OffsetSection {
                slabs: vec![SectionVolume::new(
                    SectionPlane::vertical([0.0, 5.0, 5.0], [0.0, 1.0, 0.0])?,
                    0.0,
                    Some(20.0),
                )?],
            },
            &HlrFilter::default(),
            [180.0, 140.0],
            1.0,
            &cfg,
        )?;
        assert!(v_off.curves.iter().any(|c| c.layer == DrawingLayer::Hatch));

        let v_broken = project_view(
            5,
            "BROKEN",
            &model,
            &[part_solid],
            ViewSpec::Broken {
                axis_x: true,
                gap_start: -10.0,
                gap_end: 10.0,
            },
            &HlrFilter::default(),
            [280.0, 60.0],
            1.0,
            &cfg,
        )?;
        assert!(
            v_broken.bounds_2d.1[0] - v_broken.bounds_2d.0[0] < 50.0,
            "broken view must shorten overall horizontal span"
        );

        let v_aux = project_view(
            6,
            "AUX",
            &model,
            &[part_solid],
            ViewSpec::Auxiliary {
                plane_normal: [1.0, 1.0, 1.0],
                up_hint: [0.0, 0.0, 1.0],
            },
            &HlrFilter::default(),
            [280.0, 140.0],
            1.0,
            &cfg,
        )?;
        assert!(!v_aux.curves.is_empty());
        Ok(())
    }

    #[test]
    fn coalesces_hole_feature_seam_split_bore_into_single_visible_circle()
    -> Result<(), Box<dyn std::error::Error>> {
        use cadr::brep::{HoleKind, HoleSpec, hole_feature};

        let mut plate_model = BrepModel::new();
        let plate = plate_model.make_box([0.0, 0.0, 0.0], [60.0, 40.0, 10.0])?;
        let spec = HoleSpec::new(
            [30.0, 20.0, 10.0],
            [0.0, 0.0, -1.0],
            HoleKind::through(20.0),
            OriginFeature::new(2, 0),
        );
        let (holed_model, holed_solid, _) = hole_feature(&plate_model, plate, spec)?;

        let top = project_view(
            1,
            "TOP",
            &holed_model,
            &[holed_solid],
            ViewSpec::Orthographic {
                dir: OrthoDirection::Top,
                standard: ProjectionStandard::AsmeThirdAngle,
            },
            &HlrFilter::default(),
            [100.0, 100.0],
            1.0,
            &HlrConfig::default(),
        )?;

        let visible_r10_circles = top
            .curves
            .iter()
            .filter(|c| {
                c.layer == DrawingLayer::Visible
                    && matches!(c.curve, ViewCurve2d::Circle { radius, .. } if (radius - 10.0).abs() < 1e-6)
            })
            .count();
        let visible_r10_arcs = top
            .curves
            .iter()
            .filter(|c| {
                c.layer == DrawingLayer::Visible
                    && matches!(c.curve, ViewCurve2d::Arc { radius, .. } if (radius - 10.0).abs() < 1e-6)
            })
            .count();

        assert_eq!(visible_r10_circles, 1);
        assert_eq!(visible_r10_arcs, 0);
        Ok(())
    }
}
