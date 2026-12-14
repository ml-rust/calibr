//! `StudioState` sketch workspace actions.

use cadr::brep::{BooleanOp, EdgeId};
use cadr::nurbs::NurbsCurve2d;
use calibr::model::{
    BodyId, Dimension, EntityKindDto, LocalRoleDto, OriginFeatureDto, PersistentRefDto, Unit,
};
use calibr::sketch::{
    DragTarget, IconCullConfig, OsnapConfig, PointHandle, Sketch2d, SketchConstraint,
    SketchConstraintId, SketchEntityRef, SketchError, SketchPlane, SketchPointId, SketchSegmentId,
    SketchSegmentKind, SketchSolverConfig, analyze_sketch, apply_profile_boolean_to_sketch,
    compute_constraint_icons, drag_solve, extract_profiles, fillet_corner, fit_scribble_nurbs,
    offset_segments, project_brep_edge, snap_cursor_2d, solve_sketch, trim_segment,
};
use calibr::view::{
    CadScene, OrbitCamera, PickEntity, ProjectionMode, StandardView,
    sketch_dimension_callout_geometry,
};
#[cfg(not(target_arch = "wasm32"))]
use calibr_axp::SketchPointRef;
use calibr_axp::StudioAction;
use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

use super::picking::ray_for_pixel_with;
use super::{ActiveSketchDrag, SketchDimEditState, StudioState, WorkspaceMode, WorkspaceProfile};
use crate::components::icons::CadIcon;
use crate::error::AppError;

pub(crate) fn project_screen_to_sketch_2d_raw(
    camera: &OrbitCamera,
    viewport_size: (u32, u32),
    sketch: &Sketch2d,
    px: f64,
    py: f64,
) -> Option<[f64; 2]> {
    let (ray_origin, ray_dir) = ray_for_pixel_with(camera, viewport_size, px, py);
    let plane = &sketch.plane;
    let p_norm = plane.normal();
    let denom = ray_dir[0] * p_norm[0] + ray_dir[1] * p_norm[1] + ray_dir[2] * p_norm[2];
    if denom.abs() < 1e-9 {
        return None;
    }
    let diff = [
        plane.origin[0] - ray_origin[0],
        plane.origin[1] - ray_origin[1],
        plane.origin[2] - ray_origin[2],
    ];
    let t = (diff[0] * p_norm[0] + diff[1] * p_norm[1] + diff[2] * p_norm[2]) / denom;
    if !t.is_finite() || t < 0.0 {
        return None;
    }
    let hit = [
        ray_origin[0] + ray_dir[0] * t,
        ray_origin[1] + ray_dir[1] * t,
        ray_origin[2] + ray_dir[2] * t,
    ];
    let rel = [
        hit[0] - plane.origin[0],
        hit[1] - plane.origin[1],
        hit[2] - plane.origin[2],
    ];
    Some([
        rel[0] * plane.u_axis[0] + rel[1] * plane.u_axis[1] + rel[2] * plane.u_axis[2],
        rel[0] * plane.v_axis[0] + rel[1] * plane.v_axis[1] + rel[2] * plane.v_axis[2],
    ])
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn project_screen_to_sketch_2d_with(
    camera: &OrbitCamera,
    viewport_size: (u32, u32),
    sketch: &Sketch2d,
    draw_anchor: Option<[f64; 2]>,
    osnap_enabled: bool,
    ortho_enabled: bool,
    px: f64,
    py: f64,
) -> Option<[f64; 2]> {
    let raw_uv = project_screen_to_sketch_2d_raw(camera, viewport_size, sketch, px, py)?;
    let mut cfg = OsnapConfig {
        ortho_enabled,
        ..OsnapConfig::default()
    };
    if !osnap_enabled {
        cfg.enabled.clear();
    }
    Some(snap_cursor_2d(sketch, raw_uv, draw_anchor, &cfg).map_or(raw_uv, |c| c.point))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_sketch_pointer_move(
    active_tool: Option<CadIcon>,
    sketch: &Sketch2d,
    camera: &OrbitCamera,
    viewport_size: (u32, u32),
    draw_anchor: Option<[f64; 2]>,
    osnap_enabled: bool,
    ortho_enabled: bool,
    hover_point: &mut Option<[f64; 2]>,
    scribble_points: &mut Vec<[f64; 2]>,
    px: f64,
    py: f64,
) -> bool {
    let Some(pt) = project_screen_to_sketch_2d_with(
        camera,
        viewport_size,
        sketch,
        draw_anchor,
        osnap_enabled,
        ortho_enabled,
        px,
        py,
    ) else {
        return hover_point.take().is_some();
    };

    let hover_changed =
        hover_point.is_none_or(|prev| (prev[0] - pt[0]).hypot(prev[1] - pt[1]) > 1e-4);
    *hover_point = Some(pt);

    let mut scribble_appended = false;
    if active_tool == Some(CadIcon::Spline) && !scribble_points.is_empty() {
        let far_enough = scribble_points
            .last()
            .is_none_or(|last| (last[0] - pt[0]).hypot(last[1] - pt[1]) > 0.25);
        if far_enough {
            scribble_points.push(pt);
            scribble_appended = true;
        }
    }

    hover_changed || scribble_appended
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_sketch_drag_solve_move(
    drag: &mut crate::state::ActiveSketchDrag,
    sketch: &mut Sketch2d,
    camera: &OrbitCamera,
    viewport_size: (u32, u32),
    ortho_enabled: bool,
    hover_point: &mut Option<[f64; 2]>,
    px: f64,
    py: f64,
) -> bool {
    let Some(target_uv) = project_screen_to_sketch_2d_with(
        camera,
        viewport_size,
        sketch,
        Some(drag.start_uv),
        false,
        ortho_enabled,
        px,
        py,
    ) else {
        return false;
    };
    let cpu = CpuClient::new(CpuDevice::new());
    let cfg = SketchSolverConfig {
        max_iterations: 25,
        ..SketchSolverConfig::default()
    };
    let mut trial = sketch.clone();
    if drag_solve::<CpuRuntime>(
        &mut trial,
        &[DragTarget {
            handle: drag.handle,
            target_xy: target_uv,
        }],
        &cpu,
        DType::F64,
        &cfg,
    )
    .is_ok()
    {
        *sketch = trial;
        drag.current_uv = target_uv;
        *hover_point = Some(target_uv);
        true
    } else {
        false
    }
}

pub(crate) const fn is_sketch_draw_tool_active_parts(
    in_sketch_2d: bool,
    active_tool: Option<CadIcon>,
) -> bool {
    in_sketch_2d
        && matches!(
            active_tool,
            Some(
                CadIcon::Line
                    | CadIcon::Rectangle
                    | CadIcon::Circle
                    | CadIcon::Arc
                    | CadIcon::Spline
                    | CadIcon::Slot
                    | CadIcon::Polygon
                    | CadIcon::Ellipse
            )
        )
}

pub(crate) fn sketch_dim_callout_hits_parts(
    sketch: &Sketch2d,
    camera: &OrbitCamera,
    viewport_size: (u32, u32),
) -> Vec<(SketchConstraintId, [f64; 4], String)> {
    let (vp_w, vp_h) = (viewport_size.0.max(1), viewport_size.1.max(1));
    let mut out = Vec::new();
    for (&cid, entry) in &sketch.constraints {
        if !entry.enabled {
            continue;
        }
        let Some((_, _, uv_text, label)) = sketch_dimension_callout_geometry(
            sketch,
            &entry.constraint,
            entry.driven,
            entry.expr.as_deref(),
        ) else {
            continue;
        };
        let world = sketch.plane.lift_point(uv_text);
        let Some(px) = camera.project_point(world, vp_w, vp_h) else {
            continue;
        };
        let est_w = (label.chars().count() as f64) * 7.8 + 14.0;
        let est_h = 20.0;
        let x0 = f64::from(px[0]) - 6.0;
        let y0 = f64::from(px[1]) - 4.0;
        out.push((cid, [x0, y0, x0 + est_w, y0 + est_h], label));
    }
    out
}

pub(crate) fn sketch_constraint_glyph_hits_parts(
    sketch: &Sketch2d,
    icon_cfg: &IconCullConfig,
    camera: &OrbitCamera,
    viewport_size: (u32, u32),
) -> Vec<(SketchConstraintId, [f64; 2])> {
    let (vp_w, vp_h) = (viewport_size.0.max(1), viewport_size.1.max(1));
    let mut out = Vec::new();
    for icon in compute_constraint_icons(sketch, icon_cfg) {
        if icon.lod == calibr::sketch::IconLodTier::Hidden {
            continue;
        }
        let Some(entry) = sketch.constraints.get(&icon.constraint_id) else {
            continue;
        };
        if matches!(
            entry.constraint,
            SketchConstraint::Distance(_, _, _)
                | SketchConstraint::HorizontalDistance(_, _, _)
                | SketchConstraint::VerticalDistance(_, _, _)
                | SketchConstraint::Radius(_, _)
                | SketchConstraint::Diameter(_, _)
                | SketchConstraint::Angle(_, _, _)
        ) {
            continue;
        }
        let uv = [
            icon.anchor_uv[0] + icon.offset_uv[0],
            icon.anchor_uv[1] + icon.offset_uv[1],
        ];
        let world = sketch.plane.lift_point(uv);
        if let Some(px) = camera.project_point(world, vp_w, vp_h) {
            out.push((icon.constraint_id, [f64::from(px[0]), f64::from(px[1])]));
        }
    }
    out
}

pub(crate) fn pick_sketch_dim_callout_at_parts(
    sketch: &Sketch2d,
    camera: &OrbitCamera,
    viewport_size: (u32, u32),
    px: f64,
    py: f64,
) -> Option<SketchConstraintId> {
    sketch_dim_callout_hits_parts(sketch, camera, viewport_size)
        .into_iter()
        .find(|(_, [x0, y0, x1, y1], _)| {
            px >= x0 - 4.0 && px <= x1 + 4.0 && py >= y0 - 4.0 && py <= y1 + 4.0
        })
        .map(|(cid, _, _)| cid)
}

pub(crate) fn pick_sketch_constraint_glyph_at_parts(
    sketch: &Sketch2d,
    icon_cfg: &IconCullConfig,
    camera: &OrbitCamera,
    viewport_size: (u32, u32),
    px: f64,
    py: f64,
) -> Option<SketchConstraintId> {
    let mut best: Option<(SketchConstraintId, f64)> = None;
    for (cid, pos) in sketch_constraint_glyph_hits_parts(sketch, icon_cfg, camera, viewport_size) {
        let d = (pos[0] - px).hypot(pos[1] - py);
        if d <= 12.0 && best.is_none_or(|(_, bd)| d < bd) {
            best = Some((cid, d));
        }
    }
    best.map(|(cid, _)| cid)
}

pub(crate) fn pick_sketch_constraint_hover_at_parts(
    sketch: &Sketch2d,
    icon_cfg: &IconCullConfig,
    camera: &OrbitCamera,
    viewport_size: (u32, u32),
    px: f64,
    py: f64,
) -> Option<SketchConstraintId> {
    pick_sketch_dim_callout_at_parts(sketch, camera, viewport_size, px, py).or_else(|| {
        pick_sketch_constraint_glyph_at_parts(sketch, icon_cfg, camera, viewport_size, px, py)
    })
}

impl StudioState {
    // -------------------------------------------------------------------------
    // Sketch & Drafting2D Workspace Actions
    // -------------------------------------------------------------------------

    /// Returns the world-space positive-quadrant extent `[0..s]` of the 3D datum-plane triad
    /// quads for `scene`.
    #[must_use]
    pub(crate) fn datum_plane_extent_for_scene(scene: &CadScene) -> f64 {
        scene.bounding_box().map_or_else(
            || {
                let dx = scene.camera.eye[0] - scene.camera.target[0];
                let dy = scene.camera.eye[1] - scene.camera.target[1];
                let dz = scene.camera.eye[2] - scene.camera.target[2];
                let cam_dist = (dx * dx + dy * dy + dz * dz).sqrt();
                (cam_dist * 0.22).clamp(16.0, 32.0)
            },
            |(bmin, bmax)| {
                let span = (bmax[0] - bmin[0])
                    .max(bmax[1] - bmin[1])
                    .max(bmax[2] - bmin[2]);
                (span * 0.22).clamp(14.0, 30.0)
            },
        )
    }

    pub(super) fn ensure_active_sketch(&mut self) -> &mut Sketch2d {
        self.pending_sketch_plane_pick = false;
        &mut self
            .active_sketch
            .get_or_insert_with(|| (Sketch2d::new(SketchPlane::xy()), IconCullConfig::default()))
            .0
    }

    /// Returns `true` when at least one planar B-Rep face is currently selected in the scene.
    #[must_use]
    pub fn has_selected_planar_face(&self) -> bool {
        let Some(eval) = self.last_eval.as_ref() else {
            return false;
        };
        self.scene
            .selection
            .selected_faces
            .iter()
            .any(|&(bid, fid)| {
                eval.bodies
                    .get(&bid)
                    .is_some_and(|b| b.solid.planar_face_profile(fid).is_ok())
            })
    }

    /// Intersects the viewport ray at `(px, py)` against the 3D `XY`/`XZ`/`YZ` datum-plane quads,
    /// returning the closest hit plane slug (`"xy"`, `"xz"`, or `"yz"`).
    #[must_use]
    pub fn pick_datum_plane_at(&self, px: f64, py: f64) -> Option<&'static str> {
        self.pick_datum_plane_hit(px, py).map(|(_, slug)| slug)
    }

    fn pick_datum_plane_hit(&self, px: f64, py: f64) -> Option<(f64, &'static str)> {
        let (ray_origin, ray_dir) = self.ray_for_pixel(px, py);
        let extent = Self::datum_plane_extent_for_scene(&self.scene);
        let offset = if self.sketch_plane_offset_mm.is_finite() {
            self.sketch_plane_offset_mm
        } else {
            0.0
        };
        struct DatumCandidate {
            slug: &'static str,
            origin: [f64; 3],
            normal: [f64; 3],
            u_idx: usize,
            v_idx: usize,
        }
        let candidates = [
            DatumCandidate {
                slug: "xy",
                origin: [0.0, 0.0, offset],
                normal: [0.0, 0.0, 1.0],
                u_idx: 0,
                v_idx: 1,
            },
            DatumCandidate {
                slug: "xz",
                origin: [0.0, offset, 0.0],
                normal: [0.0, 1.0, 0.0],
                u_idx: 0,
                v_idx: 2,
            },
            DatumCandidate {
                slug: "yz",
                origin: [offset, 0.0, 0.0],
                normal: [1.0, 0.0, 0.0],
                u_idx: 1,
                v_idx: 2,
            },
        ];
        let mut best: Option<(f64, &'static str)> = None;
        for cand in candidates {
            let denom = ray_dir[0] * cand.normal[0]
                + ray_dir[1] * cand.normal[1]
                + ray_dir[2] * cand.normal[2];
            if denom.abs() < 1e-8 {
                continue;
            }
            let diff = [
                cand.origin[0] - ray_origin[0],
                cand.origin[1] - ray_origin[1],
                cand.origin[2] - ray_origin[2],
            ];
            let t =
                (diff[0] * cand.normal[0] + diff[1] * cand.normal[1] + diff[2] * cand.normal[2])
                    / denom;
            if !t.is_finite() || t <= 0.0 {
                continue;
            }
            let hit = [
                ray_origin[0] + ray_dir[0] * t,
                ray_origin[1] + ray_dir[1] * t,
                ray_origin[2] + ray_dir[2] * t,
            ];
            const ORIGIN_EPS: f64 = 1e-6;
            let u = hit[cand.u_idx];
            let v = hit[cand.v_idx];
            if (-ORIGIN_EPS..=extent).contains(&u)
                && (-ORIGIN_EPS..=extent).contains(&v)
                && best.is_none_or(|(best_t, _)| t < best_t)
            {
                best = Some((t, cand.slug));
            }
        }
        best
    }

    /// Resolves a primary viewport click while `pending_sketch_plane_pick` is active, comparing
    /// closest planar B-Rep face ray distance against datum-plane quad hits so foreground body faces
    /// win over datum planes behind them.
    pub fn pick_sketch_plane_or_face_at(&mut self, px: f64, py: f64) -> bool {
        if !self.pending_sketch_plane_pick {
            return false;
        }
        let datum_hit = self.pick_datum_plane_hit(px, py);
        let (origin, dir) = self.ray_for_pixel(px, py);
        let edge_tol = self.pixel_pick_tolerance(6.0);
        let vert_tol = self.pixel_pick_tolerance(9.0);
        let bvh = self.cached_bvh();
        let hits = bvh.pick_ray(origin, dir, edge_tol, vert_tol);
        let planar_face_hit = hits
            .into_iter()
            .filter_map(|hit| {
                let PickEntity::Face(face_id) = hit.entity else {
                    return None;
                };
                let is_planar = self
                    .last_eval
                    .as_ref()
                    .and_then(|eval| eval.bodies.get(&hit.body_id))
                    .is_some_and(|b| b.solid.planar_face_profile(face_id).is_ok());
                is_planar.then_some((hit.distance, hit.body_id, face_id))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));

        if let Some((face_t, bid, fid)) = planar_face_hit
            && datum_hit.is_none_or(|(datum_t, _)| face_t <= datum_t + 1e-6)
        {
            self.scene.selection.selected_bodies.clear();
            self.scene.selection.selected_faces.clear();
            self.scene.selection.selected_edges.clear();
            self.scene.selection.selected_faces.insert((bid, fid));
            self.selection_label = format!("Face {} (Body {})", fid.index(), bid.0);
            if let Err(err) = self.start_sketch_on_selected_face() {
                self.toast = Some((true, format!("{err}")));
            }
            return true;
        }

        if let Some((_, plane)) = datum_hit {
            let offset = self.sketch_plane_offset_mm;
            if let Err(err) = self.dispatch_human_action(&StudioAction::SketchStart {
                plane: Some(plane.to_owned()),
                offset_mm: Some(offset),
                body_id: None,
                face_index: None,
            }) {
                self.toast = Some((true, format!("{err}")));
            }
            return true;
        }
        false
    }

    pub(super) fn refresh_sketch_dof(&mut self) {
        if let Some((ref sketch, _)) = self.active_sketch {
            let remaining = analyze_sketch(sketch, 1e-6).map_or(0, |diag| diag.dof.remaining);
            let seg_count = sketch.segments.len();
            let con_count = sketch.constraints.len();
            self.sketch_dof_label =
                format!("Sketch DOF: {remaining} · {seg_count} seg · {con_count} con");
        }
        self.bump_sketch_revision();
    }

    /// Appends a live 2D line segment to the active sketch and updates DOF + viewport overlay.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if adding the line fails.
    pub fn sketch_add_line(&mut self, length_mm: f64) -> Result<(), AppError> {
        let len = length_mm.max(1.0);
        let offset_y = self
            .active_sketch
            .as_ref()
            .map_or(0.0, |(sk, _)| (sk.segments.len() as f64) * 6.0);
        let sketch = self.ensure_active_sketch();
        let _ = sketch.add_line([0.0, offset_y], [len, offset_y], false, false)?;
        self.refresh_sketch_dof();
        self.toast = Some((false, format!("Sketch: added line ({len:.1} mm)")));
        Ok(())
    }

    /// Appends a closed 2D rectangle (4 lines + H/V constraints) to the active sketch and updates DOF.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if adding the rectangle fails.
    pub fn sketch_add_rect(&mut self, width_mm: f64, height_mm: f64) -> Result<(), AppError> {
        let w = width_mm.max(2.0);
        let h = height_mm.max(2.0);
        let offset = self
            .active_sketch
            .as_ref()
            .map_or(0.0, |(sk, _)| (sk.segments.len() as f64) * 3.0);
        let sketch = self.ensure_active_sketch();
        let s0 = sketch.add_line([offset, offset], [offset + w, offset], false, false)?;
        let s1 = sketch.add_line([offset + w, offset], [offset + w, offset + h], false, false)?;
        let s2 = sketch.add_line([offset + w, offset + h], [offset, offset + h], false, false)?;
        let s3 = sketch.add_line([offset, offset + h], [offset, offset], false, false)?;
        let _ = sketch.add_constraint(SketchConstraint::Horizontal(s0));
        let _ = sketch.add_constraint(SketchConstraint::Vertical(s1));
        let _ = sketch.add_constraint(SketchConstraint::Horizontal(s2));
        let _ = sketch.add_constraint(SketchConstraint::Vertical(s3));
        self.refresh_sketch_dof();
        self.toast = Some((false, format!("Sketch: added rectangle {w:.1}×{h:.1} mm")));
        Ok(())
    }

    /// Appends a live 2D circle to the active sketch and updates DOF + viewport overlay.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if adding the circle fails.
    pub fn sketch_add_circle(&mut self, radius_mm: f64) -> Result<(), AppError> {
        let r = radius_mm.max(1.0);
        let cx = self
            .active_sketch
            .as_ref()
            .map_or(20.0, |(sk, _)| 20.0 + (sk.segments.len() as f64) * 8.0);
        let sketch = self.ensure_active_sketch();
        let _ = sketch.add_circle([cx, 15.0], r, false, false)?;
        self.refresh_sketch_dof();
        self.toast = Some((false, format!("Sketch: added circle R{r:.1} mm")));
        Ok(())
    }

    /// Appends a live 2D circular arc to the active sketch and updates DOF + viewport overlay.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if adding the arc fails.
    pub fn sketch_add_arc(&mut self, radius_mm: f64) -> Result<(), AppError> {
        let r = radius_mm.max(1.0);
        let cx = self
            .active_sketch
            .as_ref()
            .map_or(15.0, |(sk, _)| 15.0 + (sk.segments.len() as f64) * 6.0);
        let sketch = self.ensure_active_sketch();
        let _ = sketch.add_arc(
            [cx, 10.0],
            r,
            0.0,
            std::f64::consts::FRAC_PI_2,
            false,
            false,
        )?;
        self.refresh_sketch_dof();
        self.toast = Some((false, format!("Sketch: added 90° arc R{r:.1} mm")));
        Ok(())
    }

    /// Appends a smooth cubic NURBS spline curve to the active sketch and updates DOF.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if interpolating or adding the NURBS segment fails.
    pub fn sketch_add_spline(&mut self) -> Result<(), AppError> {
        let pts = [[0.0, 0.0], [10.0, 8.0], [22.0, 4.0], [32.0, 14.0]];
        let curve = NurbsCurve2d::interpolate(&pts, 3)?;
        let sketch = self.ensure_active_sketch();
        let _ = sketch.add_nurbs(curve, false, false)?;
        self.refresh_sketch_dof();
        self.toast = Some((false, "Sketch: added cubic NURBS spline".to_string()));
        Ok(())
    }

    /// Appends a real dimensional constraint (`Distance` or `Radius`) to the latest sketch entity
    /// and adds a world-space dimension callout.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if constraint creation fails.
    pub fn sketch_add_dimension(&mut self) -> Result<(), AppError> {
        if self
            .active_sketch
            .as_ref()
            .is_none_or(|(sk, _)| sk.segments.is_empty())
        {
            self.sketch_add_line(30.0)?;
        }
        let callout = {
            let sketch = self.ensure_active_sketch();
            let last_seg = sketch.segments.values().next_back().cloned();
            if let Some(seg) = last_seg {
                match seg.kind {
                    SketchSegmentKind::Circle { center, radius }
                    | SketchSegmentKind::Arc { center, radius, .. } => {
                        let _ = sketch.add_constraint(SketchConstraint::Radius(seg.id, radius));
                        let p0 = sketch.plane.lift_point(center);
                        let p1 = sketch.plane.lift_point([center[0] + radius, center[1]]);
                        let pt = sketch
                            .plane
                            .lift_point([center[0] + radius * 0.5, center[1] + 4.0]);
                        Some((p0, p1, pt, format!("R{radius:.1} mm")))
                    }
                    SketchSegmentKind::Line { start, end } => {
                        let len = (end[0] - start[0]).hypot(end[1] - start[1]).max(1.0);
                        let _ = sketch.add_constraint(SketchConstraint::Distance(
                            PointHandle::SegmentStart(seg.id),
                            PointHandle::SegmentEnd(seg.id),
                            len,
                        ));
                        let p0 = sketch.plane.lift_point(start);
                        let p1 = sketch.plane.lift_point(end);
                        let pt = sketch.plane.lift_point([
                            0.5 * (start[0] + end[0]),
                            0.5 * (start[1] + end[1]) + 4.0,
                        ]);
                        Some((p0, p1, pt, format!("{len:.1} mm")))
                    }
                    _ => None,
                }
            } else {
                None
            }
        };
        if let Some(c) = callout {
            self.world_callouts.push(c);
        }
        self.refresh_sketch_dof();
        self.toast = Some((false, "Sketch: added driving dimension".to_string()));
        Ok(())
    }

    /// Appends a geometric constraint (`Horizontal` or `Fixed`) to the latest sketch entity,
    /// runs `solve_sketch`, and updates DOF.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if constraint addition fails.
    pub fn sketch_add_constraint(&mut self) -> Result<(), AppError> {
        if self
            .active_sketch
            .as_ref()
            .is_none_or(|(sk, _)| sk.segments.is_empty())
        {
            self.sketch_add_line(30.0)?;
        }
        {
            let sketch = self.ensure_active_sketch();
            if let Some(seg) = sketch.segments.values().next_back().cloned() {
                let constraint = match seg.kind {
                    SketchSegmentKind::Line { .. } => SketchConstraint::Horizontal(seg.id),
                    _ => SketchConstraint::Fixed(SketchEntityRef::Segment(seg.id)),
                };
                let _ = sketch.add_constraint(constraint);
                let cpu = CpuClient::new(CpuDevice::new());
                let _ = solve_sketch::<CpuRuntime>(
                    sketch,
                    &cpu,
                    DType::F64,
                    &SketchSolverConfig::default(),
                );
            }
        }
        self.refresh_sketch_dof();
        self.toast = Some((
            false,
            "Sketch: applied geometric constraint & solved".to_string(),
        ));
        Ok(())
    }

    /// Trims the most recent sketch segment (using `trim_segment` when intersecting, or shortening cleanly).
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if sketch mutation fails.
    pub fn sketch_trim(&mut self) -> Result<(), AppError> {
        if self
            .active_sketch
            .as_ref()
            .is_none_or(|(sk, _)| sk.segments.is_empty())
        {
            self.sketch_add_line(30.0)?;
        }
        let sketch = self.ensure_active_sketch();
        if let Some(seg) = sketch.segments.values().next_back().cloned() {
            let pick = seg.kind.midpoint().unwrap_or([0.0, 0.0]);
            if trim_segment(sketch, seg.id, pick).is_err() {
                let _ = sketch.remove_segment(seg.id);
            }
        }
        self.refresh_sketch_dof();
        self.toast = Some((false, "Sketch: trimmed active segment".to_string()));
        Ok(())
    }

    /// Extends the most recent sketch line segment by 10 mm and updates DOF.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if sketch mutation fails.
    pub fn sketch_extend(&mut self) -> Result<(), AppError> {
        if self
            .active_sketch
            .as_ref()
            .is_none_or(|(sk, _)| sk.segments.is_empty())
        {
            self.sketch_add_line(20.0)?;
        }
        let sketch = self.ensure_active_sketch();
        if let Some(seg) = sketch.segments.values().next_back().cloned()
            && let SketchSegmentKind::Line { start, end } = seg.kind
        {
            let dx = end[0] - start[0];
            let dy = end[1] - start[1];
            let len = dx.hypot(dy).max(1e-6);
            let next_end = [end[0] + (dx / len) * 10.0, end[1] + (dy / len) * 10.0];
            let _ = sketch.set_segment_kind(
                seg.id,
                SketchSegmentKind::Line {
                    start,
                    end: next_end,
                },
            );
        }
        self.refresh_sketch_dof();
        self.toast = Some((false, "Sketch: extended segment +10.0 mm".to_string()));
        Ok(())
    }

    /// Offsets existing sketch segments by `distance_mm` via `calibr::sketch::offset_segments`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if offsetting fails.
    pub fn sketch_offset(&mut self, distance_mm: f64) -> Result<(), AppError> {
        if self
            .active_sketch
            .as_ref()
            .is_none_or(|(sk, _)| sk.segments.is_empty())
        {
            self.sketch_add_line(30.0)?;
        }
        let sketch = self.ensure_active_sketch();
        let seg_ids: Vec<_> = sketch.segments.keys().copied().take(4).collect();
        let added = offset_segments(sketch, &seg_ids, distance_mm.max(0.5))?;
        self.refresh_sketch_dof();
        self.toast = Some((
            false,
            format!(
                "Sketch: offset {} segments by {distance_mm:.1} mm",
                added.len()
            ),
        ));
        Ok(())
    }

    /// Fillets the corner between the last two sketch segments via `calibr::sketch::fillet_corner`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if sketch mutation fails.
    pub fn sketch_fillet_2d(&mut self, radius_mm: f64) -> Result<(), AppError> {
        if self
            .active_sketch
            .as_ref()
            .is_none_or(|(sk, _)| sk.segments.len() < 2)
        {
            self.sketch_add_rect(30.0, 20.0)?;
        }
        let sketch = self.ensure_active_sketch();
        let ids: Vec<_> = sketch.segments.keys().copied().collect();
        if ids.len() >= 2 {
            let a = ids[ids.len() - 2];
            let b = ids[ids.len() - 1];
            let _ = fillet_corner(sketch, a, b, radius_mm.max(0.5));
        }
        self.refresh_sketch_dof();
        self.toast = Some((false, format!("Sketch: 2D fillet R{radius_mm:.1} mm")));
        Ok(())
    }

    /// Applies a 2D planar Boolean (`Union`, `Difference`, or `Intersection`) to the first two
    /// closed profiles in the active sketch, replacing them with the resulting boundary segments.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if no active sketch exists, fewer than two closed profiles are
    /// extracted, or the 2D Boolean fails.
    pub fn apply_sketch_region_boolean(&mut self, op: BooleanOp) -> Result<usize, AppError> {
        let op_name = match op {
            BooleanOp::Union => "Union",
            BooleanOp::Difference => "Cut",
            BooleanOp::Intersection => "Intersect",
        };
        let regions = {
            let Some((ref sketch, _)) = self.active_sketch else {
                let msg = format!(
                    "Sketch Region {op_name} requires an active sketch with at least 2 closed profiles"
                );
                self.sketch_dof_label = msg.clone();
                self.toast = Some((true, msg));
                return Err(AppError::Sketch(
                    calibr::sketch::SketchError::NoClosedProfile,
                ));
            };
            match extract_profiles(sketch) {
                Ok(r) => r,
                Err(err) => {
                    let msg = format!("Sketch Region {op_name}: {err}");
                    self.sketch_dof_label = msg.clone();
                    self.toast = Some((true, msg));
                    return Err(err.into());
                }
            }
        };

        if regions.len() < 2 {
            let msg = format!(
                "Sketch Region {op_name} requires at least 2 closed profiles (found {})",
                regions.len()
            );
            self.sketch_dof_label = msg.clone();
            self.toast = Some((true, msg.clone()));
            return Err(AppError::Sketch(
                calibr::sketch::SketchError::InvalidOperation(msg),
            ));
        }

        let lhs_id = regions[0].region_id;
        let rhs_id = regions[1].region_id;
        let inserted = {
            let sketch = self.ensure_active_sketch();
            apply_profile_boolean_to_sketch(sketch, lhs_id, rhs_id, op)?
        };
        let count = inserted.len();
        let after_profiles = self
            .active_sketch
            .as_ref()
            .and_then(|(sk, _)| extract_profiles(sk).ok())
            .map_or(0, |p| p.len());
        self.refresh_sketch_dof();
        let status_msg = format!(
            "Sketch Region {op_name}: {after_profiles} profile(s), {count} boundary seg(s)"
        );
        self.sketch_dof_label = status_msg.clone();
        self.toast = Some((false, status_msg));
        Ok(count)
    }

    /// Starts a new 2D sketch anchored on the currently selected planar B-Rep face via
    /// `KernelSolid::planar_face_profile` and projects its boundary edges via `project_brep_edge`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if constructing the sketch plane fails.
    pub fn start_sketch_on_selected_face(&mut self) -> Result<usize, AppError> {
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        }
        let mut projected_count = 0_usize;
        let sketch = if let Some(&(bid, fid)) = self.scene.selection.selected_faces.iter().next()
            && let Some(eval) = self.last_eval.as_ref()
            && let Some(body_state) = eval.bodies.get(&bid)
            && let Ok((profile, _normal)) = body_state.solid.planar_face_profile(fid)
            && let Ok(plane) =
                SketchPlane::from_origin_axes(profile.plane_origin, profile.u_axis, profile.v_axis)
        {
            let mut sk = Sketch2d::new(plane);
            if let Ok(edge_ids) = body_state.solid.face_edge_ids(fid) {
                for (idx, eid) in edge_ids.into_iter().enumerate() {
                    let src_ref = body_state
                        .history
                        .iter()
                        .rev()
                        .find_map(|h| h.edge_result_ref(eid))
                        .map(PersistentRefDto::from)
                        .unwrap_or_else(|| PersistentRefDto {
                            origin: OriginFeatureDto {
                                feature_id: bid.0,
                                step: 0,
                            },
                            kind: EntityKindDto::Edge,
                            role: LocalRoleDto::Side { index: idx as u32 },
                            split_index: 0,
                            lineage_hash: idx as u64,
                        });
                    if project_brep_edge(&mut sk, &body_state.solid.model, eid, src_ref).is_ok() {
                        projected_count += 1;
                    }
                }
            }
            sk
        } else {
            Sketch2d::new(SketchPlane::xy())
        };

        self.pending_sketch_plane_pick = false;
        self.inspector_dismissed = false;
        self.active_sketch = Some((sketch, IconCullConfig::default()));
        self.workspace = WorkspaceMode::Sketch;
        self.sketch_draw_anchor = None;
        self.sketch_hover_point = None;
        self.sketch_scribble_points.clear();
        self.active_sketch_drag = None;
        self.selected_sketch_segments.clear();
        self.selected_sketch_constraint = None;
        self.hovered_sketch_constraint = None;
        self.sketch_dim_edit = None;
        self.sketch_undo_stack.clear();
        self.sketch_redo_stack.clear();
        self.refresh_sketch_dof();
        self.toast = Some((
            false,
            format!("Sketch started on face ({projected_count} projected edges)"),
        ));
        Ok(projected_count)
    }

    pub(super) fn push_sketch_undo(&mut self) {
        if let Some((ref sk, _)) = self.active_sketch {
            self.sketch_undo_stack.push(sk.clone());
            if self.sketch_undo_stack.len() > 64 {
                self.sketch_undo_stack.remove(0);
            }
            self.sketch_redo_stack.clear();
        }
    }

    /// Resolves real PTN provenance (`PersistentRefDto`) for `(bid, eid)` from the evaluated body's
    /// `EvolutionHistory` without synthesizing fake `OriginFeatureDto` entries.
    pub(crate) fn resolve_edge_persistent_ref_dto(
        &self,
        bid: BodyId,
        eid: EdgeId,
    ) -> Result<PersistentRefDto, AppError> {
        let eval = self.last_eval.as_ref().ok_or_else(|| {
            AppError::Cli("no evaluated 3D model available for Convert Entities".to_owned())
        })?;
        let body_state = eval
            .bodies
            .get(&bid)
            .ok_or_else(|| AppError::Cli(format!("body {} not found in evaluation", bid.0)))?;
        let pref = body_state
            .history
            .iter()
            .rev()
            .find_map(|h| h.edge_result_ref(eid))
            .ok_or_else(|| {
                AppError::Cli(format!(
                    "edge {} on body {} has no persistent PTN provenance",
                    eid.index(),
                    bid.0
                ))
            })?;
        Ok(PersistentRefDto::from(pref))
    }

    /// Projects a 3D B-Rep edge `(body_id, edge_index)` onto `active_sketch.plane` with real PTN
    /// provenance (`ProjectedEdgeRef`) and records sketch undo history.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no active sketch exists, PTN provenance is missing, or projection fails.
    pub fn convert_brep_edge_to_sketch(
        &mut self,
        body_id: u64,
        edge_index: u32,
    ) -> Result<SketchSegmentId, AppError> {
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        }
        let bid = BodyId(body_id);
        let eid = {
            let eval = self.last_eval.as_ref().ok_or_else(|| {
                AppError::Cli("no evaluated 3D bodies available for Convert Entities".to_owned())
            })?;
            let body_state = eval.bodies.get(&bid).ok_or_else(|| {
                AppError::Cli(format!("unknown body_id {body_id} for Convert Entities"))
            })?;
            body_state
                .solid
                .edge_ids()
                .into_iter()
                .find(|e| e.index() == edge_index)
                .ok_or_else(|| {
                    AppError::Cli(format!("unknown edge_index {edge_index} on body {body_id}"))
                })?
        };
        let src_ref = self.resolve_edge_persistent_ref_dto(bid, eid)?;
        let model = self
            .last_eval
            .as_ref()
            .and_then(|e| e.bodies.get(&bid))
            .map(|b| b.solid.model.clone())
            .ok_or_else(|| AppError::Cli(format!("missing B-Rep model for body {body_id}")))?;
        self.push_sketch_undo();
        let seg_id = {
            let sketch = self.ensure_active_sketch();
            project_brep_edge(sketch, &model, eid, src_ref)?
        };
        self.selected_sketch_segments.clear();
        self.selected_sketch_segments.insert(seg_id);
        self.refresh_sketch_dof();
        self.toast = Some((
            false,
            format!("Convert Entities: projected Edge {edge_index} (Body {body_id})"),
        ));
        Ok(seg_id)
    }

    /// Projects all currently selected 3D B-Rep edges onto `active_sketch.plane` with real PTN
    /// provenance, returning the count of projected segments.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if an edge lacks provenance or fails projection.
    pub fn convert_selected_edges_to_sketch(&mut self) -> Result<usize, AppError> {
        let edges: Vec<(u64, u32)> = self
            .scene
            .selection
            .selected_edges
            .iter()
            .map(|&(bid, eid)| (bid.0, eid.index()))
            .collect();
        let mut count = 0usize;
        for (bid, eidx) in edges {
            let _ = self.convert_brep_edge_to_sketch(bid, eidx)?;
            count += 1;
        }
        Ok(count)
    }

    /// Sets `is_construction` on all currently selected sketch segments via
    /// [`Sketch2d::set_segment_construction`].
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no active sketch exists or no segments are selected.
    pub fn set_selected_sketch_segments_construction(
        &mut self,
        is_construction: bool,
    ) -> Result<usize, AppError> {
        let selected: Vec<SketchSegmentId> =
            self.selected_sketch_segments.iter().copied().collect();
        if selected.is_empty() {
            return Err(AppError::Cli(
                "select one or more sketch segments to toggle construction".to_owned(),
            ));
        }
        self.push_sketch_undo();
        let mut count = 0usize;
        {
            let Some((sketch, _)) = &mut self.active_sketch else {
                return Err(AppError::Sketch(SketchError::InvalidOperation(
                    "no active sketch".to_owned(),
                )));
            };
            for sid in selected {
                sketch.set_segment_construction(sid, is_construction)?;
                count += 1;
            }
        }
        self.refresh_sketch_dof();
        Ok(count)
    }

    /// Toggles construction mode on selected sketch segments (or toggles default construction draw
    /// mode when no sketch segment is selected).
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no active sketch exists.
    pub fn toggle_sketch_construction(&mut self) -> Result<(), AppError> {
        if self.active_sketch.is_some() && !self.selected_sketch_segments.is_empty() {
            let next_state = self.active_sketch.as_ref().is_some_and(|(sk, _)| {
                self.selected_sketch_segments
                    .iter()
                    .any(|sid| sk.segments.get(sid).is_some_and(|s| !s.is_construction))
            });
            let count = self.set_selected_sketch_segments_construction(next_state)?;
            self.toast = Some((
                false,
                if next_state {
                    format!("Sketch: marked {count} segment(s) as construction")
                } else {
                    format!("Sketch: converted {count} construction segment(s) to solid geometry")
                },
            ));
        } else {
            self.sketch_construction_mode = !self.sketch_construction_mode;
            self.bump_sketch_revision();
            self.toast = Some((
                false,
                if self.sketch_construction_mode {
                    "Sketch: Construction draw mode ON".to_owned()
                } else {
                    "Sketch: Construction draw mode OFF".to_owned()
                },
            ));
        }
        Ok(())
    }

    /// Selects or toggles a sketch segment by ID for Construction / Dimension / Constraint actions.
    pub fn select_sketch_segment(&mut self, sid: SketchSegmentId, append: bool) {
        if !append {
            self.selected_sketch_segments.clear();
        }
        self.selected_sketch_segments.insert(sid);
        self.selected_sketch_constraint = None;
        self.bump_sketch_revision();
    }

    /// Opens the inline `UnitExprInput` + `Driven` toggle popover (`sketch.dim_edit`) for
    /// dimensional constraint `cid` anchored near `screen_pos`.
    pub fn open_sketch_dim_edit(&mut self, cid: SketchConstraintId, screen_pos: [f64; 2]) -> bool {
        let Some((ref sketch, _)) = self.active_sketch else {
            return false;
        };
        let Ok(entry) = sketch.get_constraint(cid) else {
            return false;
        };
        let (default_text, unit) = match entry.constraint {
            SketchConstraint::Distance(_, _, v)
            | SketchConstraint::HorizontalDistance(_, _, v)
            | SketchConstraint::VerticalDistance(_, _, v)
            | SketchConstraint::Radius(_, v)
            | SketchConstraint::Diameter(_, v) => (format!("{v:.2}"), "mm".to_owned()),
            SketchConstraint::Angle(_, _, rad) => {
                (format!("{:.1}", rad.to_degrees()), "deg".to_owned())
            }
            _ => return false,
        };
        let expr_text = entry
            .expr
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or(default_text, str::to_owned);
        self.selected_sketch_constraint = Some(cid);
        self.sketch_dim_edit = Some(SketchDimEditState {
            constraint_id: cid,
            expr_text,
            driven: entry.driven,
            unit,
            screen_pos,
            error: None,
        });
        self.bump_sketch_revision();
        true
    }

    /// Commits an inline `sketch.dim_edit` expression (e.g. `"width * 0.5"`) and `driven` flag
    /// onto the active sketch, solving driving constraints or measuring driven ones.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if expression parsing, validation, or constraint solving fails.
    pub fn commit_sketch_dim_edit(
        &mut self,
        cid: SketchConstraintId,
        expr_raw: &str,
        driven: bool,
    ) -> Result<(), AppError> {
        let trimmed = expr_raw.trim();
        let is_angle = self
            .active_sketch
            .as_ref()
            .and_then(|(sk, _)| sk.get_constraint(cid).ok())
            .is_some_and(|e| matches!(e.constraint, SketchConstraint::Angle(_, _, _)));
        let resolved_val = if is_angle {
            let deg = self.eval_inline_expr(
                &trimmed.replace('°', " deg"),
                Some(Dimension::ANGLE),
                Unit::Deg,
            )?;
            deg.to_radians()
        } else {
            self.eval_inline_length_mm(trimmed)?
        };
        let expr_meta = if trimmed.parse::<f64>().is_ok() {
            None
        } else {
            Some(trimmed.to_owned())
        };
        self.push_sketch_undo();
        let prev_snapshot = self.active_sketch.as_ref().map(|(sk, _)| sk.clone());
        let apply_res: Result<(), AppError> = {
            let Some((sketch, _)) = &mut self.active_sketch else {
                return Err(AppError::Sketch(SketchError::InvalidOperation(
                    "no active sketch".to_owned(),
                )));
            };
            sketch.set_constraint_value(cid, resolved_val)?;
            sketch.set_constraint_expr(cid, expr_meta)?;
            sketch.set_constraint_driven(cid, driven)?;
            if !driven {
                let cpu = CpuClient::new(CpuDevice::new());
                let _ = solve_sketch::<CpuRuntime>(
                    sketch,
                    &cpu,
                    DType::F64,
                    &SketchSolverConfig::default(),
                )?;
            } else {
                sketch.update_driven_constraint_values()?;
            }
            Ok(())
        };
        if let Err(err) = apply_res {
            if let (Some(prev), Some((sk, _))) = (prev_snapshot, &mut self.active_sketch) {
                *sk = prev;
            }
            let _ = self.sketch_undo_stack.pop();
            if let Some(ref mut edit) = self.sketch_dim_edit {
                edit.error = Some(err.to_string());
            }
            return Err(err);
        }
        self.sketch_dim_edit = None;
        self.refresh_sketch_dof();
        let mode_lbl = if driven { "driven" } else { "driving" };
        self.toast = Some((false, format!("Updated {mode_lbl} dimension: {trimmed}")));
        Ok(())
    }

    /// Toggles driving vs driven mode on constraint `cid`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no active sketch exists or `cid` is invalid.
    pub fn toggle_sketch_constraint_driven(
        &mut self,
        cid: SketchConstraintId,
    ) -> Result<bool, AppError> {
        let next_driven = {
            let Some((sketch, _)) = &self.active_sketch else {
                return Err(AppError::Sketch(SketchError::InvalidOperation(
                    "no active sketch".to_owned(),
                )));
            };
            !sketch.get_constraint(cid)?.driven
        };
        self.push_sketch_undo();
        {
            let Some((sketch, _)) = &mut self.active_sketch else {
                return Err(AppError::Sketch(SketchError::InvalidOperation(
                    "no active sketch".to_owned(),
                )));
            };
            sketch.set_constraint_driven(cid, next_driven)?;
            if !next_driven {
                let cpu = CpuClient::new(CpuDevice::new());
                let _ = solve_sketch::<CpuRuntime>(
                    sketch,
                    &cpu,
                    DType::F64,
                    &SketchSolverConfig::default(),
                )?;
            }
        }
        if let Some(ref mut edit) = self.sketch_dim_edit
            && edit.constraint_id == cid
        {
            edit.driven = next_driven;
            if let Some((ref sk, _)) = self.active_sketch
                && let Ok(entry) = sk.get_constraint(cid)
                && let Ok(Some(v)) = sk.measure_constraint_value(&entry.constraint)
            {
                edit.expr_text = if matches!(entry.constraint, SketchConstraint::Angle(_, _, _)) {
                    format!("{:.1}", v.to_degrees())
                } else {
                    format!("{v:.2}")
                };
            }
        }
        self.refresh_sketch_dof();
        Ok(next_driven)
    }

    /// Removes the selected sketch constraint (or selected sketch segment(s)) cleanly with undo.
    pub fn delete_selected_sketch_items(&mut self) -> bool {
        if let Some(cid) = self.selected_sketch_constraint.take() {
            self.push_sketch_undo();
            if let Some((ref mut sk, _)) = self.active_sketch
                && sk.remove_constraint(cid).is_ok()
            {
                if self
                    .sketch_dim_edit
                    .as_ref()
                    .is_some_and(|e| e.constraint_id == cid)
                {
                    self.sketch_dim_edit = None;
                }
                self.refresh_sketch_dof();
                self.toast = Some((false, format!("Removed sketch constraint #{}", cid.0)));
                return true;
            }
        }
        if !self.selected_sketch_segments.is_empty() {
            let sids: Vec<SketchSegmentId> =
                self.selected_sketch_segments.iter().copied().collect();
            self.push_sketch_undo();
            let mut removed = 0usize;
            if let Some((ref mut sk, _)) = self.active_sketch {
                for sid in sids {
                    if sk.remove_segment(sid).is_ok() {
                        removed += 1;
                    }
                }
            }
            self.selected_sketch_segments.clear();
            if removed > 0 {
                self.refresh_sketch_dof();
                self.toast = Some((false, format!("Deleted {removed} sketch segment(s)")));
                return true;
            }
        }
        false
    }

    /// Adds a smart dimension constraint to the currently selected sketch segment and opens
    /// the inline `sketch.dim_edit` popover.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no active sketch or segment selection exists.
    pub fn add_dimension_to_selected_segment(&mut self) -> Result<SketchConstraintId, AppError> {
        let sid = self
            .selected_sketch_segments
            .iter()
            .next()
            .copied()
            .ok_or_else(|| {
                AppError::Cli("click a sketch segment to place a dimension".to_owned())
            })?;
        self.push_sketch_undo();
        let (cid, screen_pos) = {
            let Some((sketch, _)) = &mut self.active_sketch else {
                return Err(AppError::Sketch(SketchError::InvalidOperation(
                    "no active sketch".to_owned(),
                )));
            };
            let seg = sketch.get_segment(sid)?.clone();
            let constraint = match seg.kind {
                SketchSegmentKind::Line { start, end } => {
                    let len = (end[0] - start[0]).hypot(end[1] - start[1]).max(0.1);
                    SketchConstraint::Distance(
                        PointHandle::SegmentStart(sid),
                        PointHandle::SegmentEnd(sid),
                        len,
                    )
                }
                SketchSegmentKind::Circle { radius, .. } => {
                    SketchConstraint::Diameter(sid, 2.0 * radius)
                }
                SketchSegmentKind::Arc { radius, .. }
                | SketchSegmentKind::Slot { radius, .. }
                | SketchSegmentKind::Polygon { radius, .. } => {
                    SketchConstraint::Radius(sid, radius)
                }
                _ => {
                    return Err(AppError::Cli(
                        "dimensioning requires a line, arc, circle, slot, or polygon segment"
                            .to_owned(),
                    ));
                }
            };
            let cid = sketch.add_constraint(constraint)?;
            let uv_mid = seg.kind.midpoint().unwrap_or([0.0, 0.0]);
            let w3 = sketch.plane.lift_point(uv_mid);
            let px = self
                .scene
                .camera
                .project_point(w3, self.viewport_size.0.max(1), self.viewport_size.1.max(1))
                .map_or([320.0, 220.0], |p| [f64::from(p[0]), f64::from(p[1])]);
            (cid, px)
        };
        self.refresh_sketch_dof();
        let _ = self.open_sketch_dim_edit(cid, screen_pos);
        self.toast = Some((false, "Added dimension constraint".to_owned()));
        Ok(cid)
    }

    /// Applies a named geometric constraint (`"horizontal"`, `"vertical"`, `"coincident"`,
    /// `"tangent"`, `"parallel"`, `"perpendicular"`, `"equal"`, `"concentric"`, `"fixed"`) to the
    /// currently selected sketch segment(s) and solves.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the selection does not match the constraint arity or solving fails.
    pub fn apply_constraint_to_selected_segments(&mut self, kind: &str) -> Result<usize, AppError> {
        let sids: Vec<SketchSegmentId> = self.selected_sketch_segments.iter().copied().collect();
        if sids.is_empty() {
            return Err(AppError::Cli(
                "select one or two sketch segments before applying a constraint".to_owned(),
            ));
        }
        self.push_sketch_undo();
        let con_count = {
            let Some((sketch, _)) = &mut self.active_sketch else {
                return Err(AppError::Sketch(SketchError::InvalidOperation(
                    "no active sketch".to_owned(),
                )));
            };
            let norm = kind.trim().to_ascii_lowercase();
            let constraint = match norm.as_str() {
                "horizontal" => SketchConstraint::Horizontal(sids[0]),
                "vertical" => SketchConstraint::Vertical(sids[0]),
                "fixed" => SketchConstraint::Fixed(SketchEntityRef::Segment(sids[0])),
                "coincident" => {
                    let b = *sids.get(1).ok_or_else(|| {
                        AppError::Cli("Coincident requires 2 selected segments".to_owned())
                    })?;
                    SketchConstraint::Coincident(
                        PointHandle::SegmentEnd(sids[0]),
                        PointHandle::SegmentStart(b),
                    )
                }
                "tangent" => {
                    let b = *sids.get(1).ok_or_else(|| {
                        AppError::Cli("Tangent requires 2 selected segments".to_owned())
                    })?;
                    SketchConstraint::Tangent(sids[0], b)
                }
                "parallel" => {
                    let b = *sids.get(1).ok_or_else(|| {
                        AppError::Cli("Parallel requires 2 selected segments".to_owned())
                    })?;
                    SketchConstraint::Parallel(sids[0], b)
                }
                "perpendicular" => {
                    let b = *sids.get(1).ok_or_else(|| {
                        AppError::Cli("Perpendicular requires 2 selected segments".to_owned())
                    })?;
                    SketchConstraint::Perpendicular(sids[0], b)
                }
                "concentric" => {
                    let b = *sids.get(1).ok_or_else(|| {
                        AppError::Cli("Concentric requires 2 selected arcs/circles".to_owned())
                    })?;
                    SketchConstraint::Concentric(sids[0], b)
                }
                "equal" => {
                    let b = *sids.get(1).ok_or_else(|| {
                        AppError::Cli("Equal requires 2 selected segments".to_owned())
                    })?;
                    let sa = sketch.get_segment(sids[0])?;
                    let sb = sketch.get_segment(b)?;
                    if matches!(
                        sa.kind,
                        SketchSegmentKind::Circle { .. } | SketchSegmentKind::Arc { .. }
                    ) && matches!(
                        sb.kind,
                        SketchSegmentKind::Circle { .. } | SketchSegmentKind::Arc { .. }
                    ) {
                        SketchConstraint::EqualRadius(sids[0], b)
                    } else {
                        SketchConstraint::EqualLength(sids[0], b)
                    }
                }
                other => {
                    return Err(AppError::Cli(format!(
                        "unsupported constraint kind `{other}`"
                    )));
                }
            };
            let _ = sketch.add_constraint(constraint)?;
            let cpu = CpuClient::new(CpuDevice::new());
            let _ = solve_sketch::<CpuRuntime>(
                sketch,
                &cpu,
                DType::F64,
                &SketchSolverConfig::default(),
            )?;
            sketch.constraints.len()
        };
        self.refresh_sketch_dof();
        self.toast = Some((false, format!("Applied {kind} constraint & solved")));
        Ok(con_count)
    }

    /// Computes screen-space hit-test boxes `(cid, [x0, y0, x1, y1], label)` for all visible
    /// dimensional constraint callouts in the active sketch.
    #[must_use]
    pub fn sketch_dim_callout_hits(&self) -> Vec<(SketchConstraintId, [f64; 4], String)> {
        let Some((ref sketch, _)) = self.active_sketch else {
            return Vec::new();
        };
        sketch_dim_callout_hits_parts(sketch, &self.scene.camera, self.viewport_size)
    }

    /// Returns screen-space centers `(cid, [x, y])` for visible geometric constraint glyphs.
    #[must_use]
    pub fn sketch_constraint_glyph_hits(&self) -> Vec<(SketchConstraintId, [f64; 2])> {
        let Some((ref sketch, ref icon_cfg)) = self.active_sketch else {
            return Vec::new();
        };
        sketch_constraint_glyph_hits_parts(sketch, icon_cfg, &self.scene.camera, self.viewport_size)
    }

    #[must_use]
    pub(crate) fn pick_sketch_dim_callout_at(
        &self,
        px: f64,
        py: f64,
    ) -> Option<SketchConstraintId> {
        let (sketch, _) = self.active_sketch.as_ref()?;
        pick_sketch_dim_callout_at_parts(sketch, &self.scene.camera, self.viewport_size, px, py)
    }

    #[must_use]
    pub(crate) fn pick_sketch_constraint_glyph_at(
        &self,
        px: f64,
        py: f64,
    ) -> Option<SketchConstraintId> {
        let (sketch, icon_cfg) = self.active_sketch.as_ref()?;
        pick_sketch_constraint_glyph_at_parts(
            sketch,
            icon_cfg,
            &self.scene.camera,
            self.viewport_size,
            px,
            py,
        )
    }

    fn pick_sketch_point_handle_at(&self, px: f64, py: f64) -> Option<(PointHandle, [f64; 2])> {
        let (sketch, _) = self.active_sketch.as_ref()?;
        let uv = project_screen_to_sketch_2d_raw(
            &self.scene.camera,
            self.viewport_size,
            sketch,
            px,
            py,
        )?;
        let tol = self.pixel_pick_tolerance(12.0);
        let mut best: Option<(PointHandle, [f64; 2], f64)> = None;
        let mut consider = |handle: PointHandle, pos: [f64; 2]| {
            let d = (pos[0] - uv[0]).hypot(pos[1] - uv[1]);
            if d <= tol && best.is_none_or(|(_, _, bd)| d < bd) {
                best = Some((handle, pos, d));
            }
        };
        for (&pid, pt) in &sketch.points {
            if !pt.fixed {
                consider(PointHandle::Point(pid), pt.xy);
            }
        }
        for (&sid, seg) in &sketch.segments {
            if seg.fixed {
                continue;
            }
            match seg.kind {
                SketchSegmentKind::Line { start, end } => {
                    consider(PointHandle::SegmentStart(sid), start);
                    consider(PointHandle::SegmentEnd(sid), end);
                }
                SketchSegmentKind::Arc { center, .. } => {
                    consider(PointHandle::SegmentCenter(sid), center);
                    if let Ok(s) = seg.kind.start_point() {
                        consider(PointHandle::SegmentStart(sid), s);
                    }
                    if let Ok(e) = seg.kind.end_point() {
                        consider(PointHandle::SegmentEnd(sid), e);
                    }
                }
                SketchSegmentKind::Circle { center, .. } => {
                    consider(PointHandle::SegmentCenter(sid), center);
                }
                SketchSegmentKind::Ellipse {
                    center, major_end, ..
                } => {
                    consider(PointHandle::SegmentCenter(sid), center);
                    consider(PointHandle::SegmentStart(sid), major_end);
                }
                SketchSegmentKind::Slot { .. } => {
                    if let Some(c) = seg.kind.center_point() {
                        consider(PointHandle::SegmentCenter(sid), c);
                    }
                }
                SketchSegmentKind::Polygon { center, .. } => {
                    consider(PointHandle::SegmentCenter(sid), center);
                    if let Ok(v0) = seg.kind.start_point() {
                        consider(PointHandle::SegmentStart(sid), v0);
                    }
                }
                SketchSegmentKind::Nurbs(_) => {
                    if let Ok(s) = seg.kind.start_point() {
                        consider(PointHandle::SegmentStart(sid), s);
                    }
                    if let Ok(e) = seg.kind.end_point() {
                        consider(PointHandle::SegmentEnd(sid), e);
                    }
                }
            }
        }
        best.map(|(h, pos, _)| (h, pos))
    }

    fn pick_sketch_segment_at(&self, px: f64, py: f64) -> Option<SketchSegmentId> {
        let (sketch, _) = self.active_sketch.as_ref()?;
        let uv = project_screen_to_sketch_2d_raw(
            &self.scene.camera,
            self.viewport_size,
            sketch,
            px,
            py,
        )?;
        let tol = self.pixel_pick_tolerance(10.0);
        let mut best: Option<(SketchSegmentId, f64)> = None;
        for (&sid, seg) in &sketch.segments {
            let Ok((pts, closed)) = seg.kind.sample_polyline(32) else {
                continue;
            };
            if pts.len() < 2 {
                continue;
            }
            let edge_count = if closed { pts.len() } else { pts.len() - 1 };
            let mut min_d = f64::INFINITY;
            for i in 0..edge_count {
                let a = pts[i];
                let b = pts[(i + 1) % pts.len()];
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                let len2 = dx * dx + dy * dy;
                let d = if len2 <= 1e-18 {
                    (uv[0] - a[0]).hypot(uv[1] - a[1])
                } else {
                    let t = (((uv[0] - a[0]) * dx + (uv[1] - a[1]) * dy) / len2).clamp(0.0, 1.0);
                    (uv[0] - (a[0] + t * dx)).hypot(uv[1] - (a[1] + t * dy))
                };
                min_d = min_d.min(d);
            }
            if min_d <= tol && best.is_none_or(|(_, bd)| min_d < bd) {
                best = Some((sid, min_d));
            }
        }
        best.map(|(sid, _)| sid)
    }

    /// Intersects the viewport ray at `(px, py)` with the active sketch plane and snaps via
    /// [`snap_cursor_2d`].
    #[must_use]
    pub fn project_screen_to_sketch_2d(&self, px: f64, py: f64) -> Option<[f64; 2]> {
        let (sketch, _) = self.active_sketch.as_ref()?;
        project_screen_to_sketch_2d_with(
            &self.scene.camera,
            self.viewport_size,
            sketch,
            self.sketch_draw_anchor,
            self.osnap_enabled,
            self.ortho_enabled,
            px,
            py,
        )
    }

    /// Returns `true` when the active workspace/profile is in 2D sketch mode and an interactive
    /// sketch draw tool is selected.
    #[must_use]
    pub const fn is_sketch_draw_tool_active(&self) -> bool {
        let in_2d =
            self.in_sketch_session() || matches!(self.active_profile, WorkspaceProfile::Drafting2d);
        is_sketch_draw_tool_active_parts(in_2d, self.active_tool)
    }

    /// Enters interactive canvas sketch mode for `icon` (`Line`, `Rectangle`, `Circle`, `Arc`,
    /// `Slot`, `Polygon`, `Ellipse`, `Spline`, `ConvertEntities`, or `Measure`) without inserting
    /// hardcoded geometry.
    pub fn enter_sketch_tool(&mut self, icon: CadIcon) {
        if !self.in_sketch_session() && self.active_profile != WorkspaceProfile::Drafting2d {
            self.enter_sketch_session();
        }
        let _ = self.ensure_active_sketch();
        self.active_tool = Some(icon);
        self.sketch_draw_anchor = None;
        self.sketch_hover_point = None;
        self.sketch_scribble_points.clear();
        self.active_sketch_drag = None;
        self.refresh_sketch_dof();
        let prompt = match icon {
            CadIcon::Line => "Line tool: click start and end points on the canvas (Esc to exit)",
            CadIcon::Rectangle => "Rect tool: click opposite corners on the canvas (Esc to exit)",
            CadIcon::Circle => {
                "Circle tool: click center then perimeter point on the canvas (Esc to exit)"
            }
            CadIcon::Arc => {
                "Arc tool: click center then start/radius point on the canvas (Esc to exit)"
            }
            CadIcon::Slot => "Slot tool: click two end centers on the canvas (Esc to exit)",
            CadIcon::Polygon => {
                "Polygon tool: click center then vertex radius on the canvas (Esc to exit)"
            }
            CadIcon::Ellipse => {
                "Ellipse tool: click center then major-axis endpoint on the canvas (Esc to exit)"
            }
            CadIcon::Spline => {
                "Spline tool: press and drag on the canvas to sketch a curve (Esc to exit)"
            }
            CadIcon::ConvertEntities => {
                "Convert Entities: click any 3D B-Rep edge to project onto the sketch plane"
            }
            CadIcon::Measure => {
                "Dimension tool: click a sketch segment to place a driving/driven dimension"
            }
            _ => "Sketch tool active (Esc to exit)",
        };
        self.toast = Some((false, prompt.to_string()));
    }

    /// Cancels an in-progress sketch draw anchor/scribble stroke, or exits the active sketch draw
    /// tool if no anchor is currently placed. Returns `true` when an active sketch state was cleared.
    pub fn cancel_sketch_draw_or_tool(&mut self) -> bool {
        if let Some(drag) = self.active_sketch_drag.take() {
            if let Some((ref mut sk, _)) = self.active_sketch {
                *sk = drag.initial_sketch;
                self.refresh_sketch_dof();
            }
            self.toast = Some((false, "Canceled sketch drag".to_string()));
            return true;
        }
        if self.sketch_dim_edit.take().is_some() {
            self.bump_sketch_revision();
            self.toast = Some((false, "Closed inline dimension editor".to_string()));
            return true;
        }
        if self.sketch_draw_anchor.is_some() || !self.sketch_scribble_points.is_empty() {
            self.sketch_draw_anchor = None;
            self.sketch_scribble_points.clear();
            self.bump_sketch_revision();
            self.toast = Some((false, "Canceled active sketch segment".to_string()));
            return true;
        }
        if self.is_sketch_draw_tool_active()
            || matches!(
                self.active_tool,
                Some(CadIcon::ConvertEntities | CadIcon::Measure)
            )
        {
            self.active_tool = None;
            self.sketch_hover_point = None;
            self.bump_sketch_revision();
            self.toast = Some((false, "Exited sketch tool".to_string()));
            return true;
        }
        false
    }

    /// Handles pointer-down in Sketch or Drafting2D mode for interactive drawing, `Convert Entities`,
    /// `Dimension` placement, inline dimension callout click, constraint glyph click, and `drag_solve`.
    pub fn sketch_pointer_down(&mut self, px: f64, py: f64) -> bool {
        let in_2d =
            self.in_sketch_session() || matches!(self.active_profile, WorkspaceProfile::Drafting2d);
        if !in_2d || self.pending_sketch_plane_pick {
            return false;
        }

        if self.active_tool == Some(CadIcon::ConvertEntities) {
            let (origin, dir) = self.ray_for_pixel(px, py);
            let edge_tol = self.pixel_pick_tolerance(8.0);
            let vert_tol = self.pixel_pick_tolerance(10.0);
            let bvh = self.cached_bvh();
            let hits = bvh.pick_ray(origin, dir, edge_tol, vert_tol);
            if let Some(edge_hit) = hits
                .into_iter()
                .find(|h| matches!(h.entity, PickEntity::Edge(_)))
                && let PickEntity::Edge(eid) = edge_hit.entity
            {
                if let Err(err) = self.convert_brep_edge_to_sketch(edge_hit.body_id.0, eid.index())
                {
                    self.toast = Some((true, format!("{err}")));
                }
                return true;
            }
            self.toast = Some((true, "Convert Entities: click a 3D B-Rep edge".to_owned()));
            return true;
        }

        if self.active_tool == Some(CadIcon::Measure) {
            if let Some(cid) = self.pick_sketch_dim_callout_at(px, py) {
                return self.open_sketch_dim_edit(cid, [px, py]);
            }
            if let Some(sid) = self.pick_sketch_segment_at(px, py) {
                self.selected_sketch_segments.clear();
                self.selected_sketch_segments.insert(sid);
                if let Err(err) = self.add_dimension_to_selected_segment() {
                    self.toast = Some((true, format!("{err}")));
                }
                return true;
            }
            return false;
        }

        if !self.is_sketch_draw_tool_active() {
            if self.active_tool.is_some() {
                return false;
            }
            if let Some(cid) = self.pick_sketch_dim_callout_at(px, py) {
                return self.open_sketch_dim_edit(cid, [px, py]);
            }
            if let Some(cid) = self.pick_sketch_constraint_glyph_at(px, py) {
                self.selected_sketch_constraint = Some(cid);
                self.selected_sketch_segments.clear();
                self.sketch_dim_edit = None;
                self.bump_sketch_revision();
                self.toast = Some((
                    false,
                    format!("Selected constraint #{} (press Delete to remove)", cid.0),
                ));
                return true;
            }
            if let Some((handle, start_uv)) = self.pick_sketch_point_handle_at(px, py)
                && let Some((ref sk, _)) = self.active_sketch
            {
                self.selected_sketch_constraint = None;
                self.sketch_dim_edit = None;
                self.active_sketch_drag = Some(ActiveSketchDrag {
                    handle,
                    initial_sketch: sk.clone(),
                    start_uv,
                    current_uv: start_uv,
                });
                self.sketch_hover_point = Some(start_uv);
                self.bump_sketch_revision();
                return true;
            }
            if let Some(sid) = self.pick_sketch_segment_at(px, py) {
                self.select_sketch_segment(sid, false);
                return true;
            }
            if self.selected_sketch_constraint.take().is_some()
                || !self.selected_sketch_segments.is_empty()
                || self.sketch_dim_edit.take().is_some()
            {
                self.selected_sketch_segments.clear();
                self.bump_sketch_revision();
            }
            return false;
        }

        let Some(tool) = self.active_tool else {
            return false;
        };
        let _ = self.ensure_active_sketch();
        let Some(pt) = self.project_screen_to_sketch_2d(px, py) else {
            return false;
        };
        self.sketch_hover_point = Some(pt);
        if tool == CadIcon::Spline {
            self.sketch_scribble_points.clear();
            self.sketch_scribble_points.push(pt);
            self.sketch_draw_anchor = Some(pt);
            self.bump_sketch_revision();
            self.toast = Some((
                false,
                "Spline: drag on canvas and release to fit curve".to_string(),
            ));
            return true;
        }
        if let Some(anchor) = self.sketch_draw_anchor {
            let dx = pt[0] - anchor[0];
            let dy = pt[1] - anchor[1];
            let dist = dx.hypot(dy);
            if tool == CadIcon::Rectangle && (dx.abs() <= 0.25 || dy.abs() <= 0.25) {
                self.toast = Some((
                    false,
                    "Rect: move pointer diagonally to set non-zero width and height".to_string(),
                ));
                self.bump_sketch_revision();
                return true;
            }
            if dist <= 0.5 {
                self.toast = Some((
                    false,
                    "Move pointer away from start point to finish segment".to_string(),
                ));
                self.bump_sketch_revision();
                return true;
            }
            self.sketch_draw_anchor = None;
            self.push_sketch_undo();
            let is_constr = self.sketch_construction_mode;
            let slot_r = self.sketch_slot_radius_mm.max(0.5);
            let poly_sides = self.sketch_polygon_sides.max(3);
            let msg = {
                let sketch = self.ensure_active_sketch();
                match tool {
                    CadIcon::Line => {
                        let _ = sketch.add_line(anchor, pt, false, is_constr);
                        format!("Sketch: line drawn ({dist:.1} mm)")
                    }
                    CadIcon::Rectangle => {
                        let p0 = anchor;
                        let p1 = [pt[0], anchor[1]];
                        let p2 = pt;
                        let p3 = [anchor[0], pt[1]];
                        if let (Ok(s0), Ok(s1), Ok(s2), Ok(s3)) = (
                            sketch.add_line(p0, p1, false, is_constr),
                            sketch.add_line(p1, p2, false, is_constr),
                            sketch.add_line(p2, p3, false, is_constr),
                            sketch.add_line(p3, p0, false, is_constr),
                        ) {
                            let _ = sketch.add_constraint(SketchConstraint::Horizontal(s0));
                            let _ = sketch.add_constraint(SketchConstraint::Vertical(s1));
                            let _ = sketch.add_constraint(SketchConstraint::Horizontal(s2));
                            let _ = sketch.add_constraint(SketchConstraint::Vertical(s3));
                        }
                        format!(
                            "Sketch: rectangle drawn ({:.1}×{:.1} mm)",
                            dx.abs(),
                            dy.abs()
                        )
                    }
                    CadIcon::Circle => {
                        let _ = sketch.add_circle(anchor, dist, false, is_constr);
                        format!("Sketch: circle drawn (R{dist:.1} mm)")
                    }
                    CadIcon::Arc => {
                        let start_ang = dy.atan2(dx);
                        let _ = sketch.add_arc(
                            anchor,
                            dist,
                            start_ang,
                            std::f64::consts::FRAC_PI_2,
                            false,
                            is_constr,
                        );
                        format!("Sketch: 90° arc drawn (R{dist:.1} mm)")
                    }
                    CadIcon::Slot => {
                        let _ = sketch.add_slot(anchor, pt, slot_r, false, is_constr);
                        format!("Sketch: slot drawn (span {dist:.1} mm, R{slot_r:.1} mm)")
                    }
                    CadIcon::Polygon => {
                        let rot = dy.atan2(dx);
                        let _ = sketch.add_polygon(anchor, dist, poly_sides, rot, false, is_constr);
                        format!("Sketch: {poly_sides}-sided polygon drawn (R{dist:.1} mm)")
                    }
                    CadIcon::Ellipse => {
                        let minor = (dist * 0.5).max(0.5);
                        let _ = sketch.add_ellipse(anchor, pt, minor, false, is_constr);
                        format!("Sketch: ellipse drawn (a={dist:.1}, b={minor:.1} mm)")
                    }
                    _ => "Sketch updated".to_string(),
                }
            };
            self.refresh_sketch_dof();
            self.toast = Some((false, msg));
        } else {
            self.sketch_draw_anchor = Some(pt);
            self.bump_sketch_revision();
            let prompt = match tool {
                CadIcon::Line => format!(
                    "Line start ({:.1}, {:.1}) — click end point (Esc to cancel)",
                    pt[0], pt[1]
                ),
                CadIcon::Rectangle => format!(
                    "Rect corner ({:.1}, {:.1}) — click opposite corner (Esc to cancel)",
                    pt[0], pt[1]
                ),
                CadIcon::Circle => format!(
                    "Circle center ({:.1}, {:.1}) — click perimeter point (Esc to cancel)",
                    pt[0], pt[1]
                ),
                CadIcon::Arc => format!(
                    "Arc center ({:.1}, {:.1}) — click start/radius point (Esc to cancel)",
                    pt[0], pt[1]
                ),
                CadIcon::Slot => format!(
                    "Slot center A ({:.1}, {:.1}) — click center B (Esc to cancel)",
                    pt[0], pt[1]
                ),
                CadIcon::Polygon => format!(
                    "Polygon center ({:.1}, {:.1}) — click vertex radius (Esc to cancel)",
                    pt[0], pt[1]
                ),
                CadIcon::Ellipse => format!(
                    "Ellipse center ({:.1}, {:.1}) — click major axis endpoint (Esc to cancel)",
                    pt[0], pt[1]
                ),
                _ => "Click next point (Esc to cancel)".to_string(),
            };
            self.toast = Some((false, prompt));
        }
        true
    }

    /// Updates `sketch_hover_point`, interactive `drag_solve`, constraint hover highlight, and
    /// freehand `Spline` stroke samples in Sketch or Drafting2D mode.
    pub fn sketch_pointer_move(&mut self, px: f64, py: f64) -> bool {
        if let Some(mut drag) = self.active_sketch_drag.clone() {
            let Some((ref mut sketch, _)) = self.active_sketch else {
                return false;
            };
            if step_sketch_drag_solve_move(
                &mut drag,
                sketch,
                &self.scene.camera,
                self.viewport_size,
                self.ortho_enabled,
                &mut self.sketch_hover_point,
                px,
                py,
            ) {
                self.active_sketch_drag = Some(drag);
                self.refresh_sketch_dof();
                return true;
            }
            return false;
        }
        let in_2d =
            self.in_sketch_session() || matches!(self.active_profile, WorkspaceProfile::Drafting2d);
        if in_2d && self.active_tool.is_none() {
            let next_hover = self
                .pick_sketch_dim_callout_at(px, py)
                .or_else(|| self.pick_sketch_constraint_glyph_at(px, py));
            if next_hover != self.hovered_sketch_constraint {
                self.hovered_sketch_constraint = next_hover;
                self.bump_sketch_revision();
                return true;
            }
            return false;
        }
        if !self.is_sketch_draw_tool_active() {
            return false;
        }
        let _ = self.ensure_active_sketch();
        let Some((ref sketch, _)) = self.active_sketch else {
            return false;
        };
        let changed = step_sketch_pointer_move(
            self.active_tool,
            sketch,
            &self.scene.camera,
            self.viewport_size,
            self.sketch_draw_anchor,
            self.osnap_enabled,
            self.ortho_enabled,
            &mut self.sketch_hover_point,
            &mut self.sketch_scribble_points,
            px,
            py,
        );
        if changed {
            self.bump_sketch_revision();
        }
        changed
    }

    /// Completes an active `drag_solve` session (committing to sketch undo history) or a freehand
    /// `Spline` stroke by fitting a clamped cubic NURBS via [`fit_scribble_nurbs`].
    pub fn sketch_pointer_up(&mut self) -> bool {
        if let Some(drag) = self.active_sketch_drag.take() {
            self.sketch_undo_stack.push(drag.initial_sketch);
            if self.sketch_undo_stack.len() > 64 {
                self.sketch_undo_stack.remove(0);
            }
            self.sketch_redo_stack.clear();
            self.sketch_hover_point = None;
            self.refresh_sketch_dof();
            self.toast = Some((false, "Sketch: committed live drag".to_owned()));
            return true;
        }
        let in_2d = self.workspace == WorkspaceMode::Sketch
            || self.active_profile == WorkspaceProfile::Drafting2d;
        if !in_2d
            || self.active_tool != Some(CadIcon::Spline)
            || self.sketch_scribble_points.is_empty()
        {
            return false;
        }
        let pts = std::mem::take(&mut self.sketch_scribble_points);
        self.sketch_draw_anchor = None;
        if pts.len() < 2 {
            self.bump_sketch_revision();
            return false;
        }
        let is_constr = self.sketch_construction_mode;
        if let Ok(nurbs) = fit_scribble_nurbs(&pts, 0.25, false) {
            self.push_sketch_undo();
            let sketch = self.ensure_active_sketch();
            let _ = sketch.add_segment(SketchSegmentKind::Nurbs(nurbs), false, is_constr);
            self.refresh_sketch_dof();
            self.toast = Some((
                false,
                format!("Fitted NURBS spline from {} samples", pts.len()),
            ));
            return true;
        }
        self.bump_sketch_revision();
        false
    }

    /// Starts or resets an interactive 2D sketch on a standard plane (`"xy"`, `"xz"`, `"yz"`),
    /// `"selected_face"`, or explicit `(body_id, face_index)` planar B-Rep face.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `plane` is unknown or selecting the target face fails.
    pub fn sketch_start(
        &mut self,
        plane: Option<&str>,
        body_face: Option<(u64, u32)>,
    ) -> Result<(), AppError> {
        self.sketch_start_with_offset(plane, None, body_face)
    }

    /// Starts or resets an interactive 2D sketch on a standard plane with optional signed normal
    /// `offset_mm`, `"selected_face"`, or explicit `(body_id, face_index)` planar B-Rep face.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `plane` is unknown, `offset_mm` is non-finite, or selecting the
    /// target face fails.
    pub fn sketch_start_with_offset(
        &mut self,
        plane: Option<&str>,
        offset_mm: Option<f64>,
        body_face: Option<(u64, u32)>,
    ) -> Result<(), AppError> {
        if let Some((body_id, face_index)) = body_face {
            self.select_face(body_id, face_index, false)?;
            let _ = self.start_sketch_on_selected_face()?;
            return Ok(());
        }
        let offset = offset_mm.unwrap_or(0.0);
        if !offset.is_finite() {
            return Err(AppError::Cli(
                "sketch_start offset_mm must be finite".to_owned(),
            ));
        }
        let norm = plane.map(|s| s.trim().to_ascii_lowercase());
        let (sketch_plane, view, label) = match norm.as_deref() {
            None | Some("xy") => {
                let mut sp = SketchPlane::xy();
                sp.origin[2] = offset;
                (sp, StandardView::Top, "XY")
            }
            Some("xz") => {
                let mut sp = SketchPlane::xz();
                sp.origin[1] = offset;
                (sp, StandardView::Front, "XZ")
            }
            Some("yz") => {
                let mut sp = SketchPlane::yz();
                sp.origin[0] = offset;
                (sp, StandardView::Right, "YZ")
            }
            Some("selected_face") => {
                let _ = self.start_sketch_on_selected_face()?;
                return Ok(());
            }
            Some(other) => {
                return Err(AppError::Cli(format!(
                    "unknown sketch plane `{other}` (expected xy, xz, yz, or selected_face)"
                )));
            }
        };
        self.pending_sketch_plane_pick = false;
        self.inspector_dismissed = false;
        self.sketch_plane_offset_mm = offset;
        self.active_sketch = Some((Sketch2d::new(sketch_plane), IconCullConfig::default()));
        self.workspace = WorkspaceMode::Sketch;
        self.sketch_draw_anchor = None;
        self.sketch_hover_point = None;
        self.sketch_scribble_points.clear();
        self.active_sketch_drag = None;
        self.selected_sketch_segments.clear();
        self.selected_sketch_constraint = None;
        self.hovered_sketch_constraint = None;
        self.sketch_dim_edit = None;
        self.sketch_undo_stack.clear();
        self.sketch_redo_stack.clear();
        if self.scene.bodies.is_empty()
            && matches!(norm.as_deref(), None | Some("xy"))
            && offset.abs() <= 1e-9
        {
            self.frame_blank_sketch_camera();
        } else {
            self.snap_view(view);
            self.scene.camera.projection = ProjectionMode::Orthographic;
            self.bump_scene_revision();
        }
        self.refresh_sketch_dof();
        let msg = if offset.abs() > 1e-9 {
            format!("Sketch started on {label} @ {offset:.1} mm")
        } else {
            format!("Sketch started on {label} plane")
        };
        self.toast = Some((false, msg));
        Ok(())
    }

    /// Adds a parameterized geometric or dimensional constraint to the active 2D sketch,
    /// solves via [`solve_sketch`], updates DOF, and returns total constraint count.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no active sketch exists, entity references are invalid, or
    /// constraint addition/solving fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn sketch_add_constraint_spec(
        &mut self,
        kind: &str,
        segment_a: Option<u32>,
        segment_b: Option<u32>,
        point_a: Option<&SketchPointRef>,
        point_b: Option<&SketchPointRef>,
        value_mm: Option<f64>,
    ) -> Result<usize, AppError> {
        let con_count = {
            let Some((sketch, _)) = &mut self.active_sketch else {
                return Err(AppError::Sketch(SketchError::InvalidOperation(
                    "no active sketch".to_owned(),
                )));
            };
            let constraint = match kind.trim().to_ascii_lowercase().as_str() {
                "horizontal" => {
                    let sid = segment_a.ok_or_else(|| {
                        AppError::Cli("horizontal constraint requires segment_a".to_owned())
                    })?;
                    let seg_id = SketchSegmentId(sid);
                    let _ = sketch.get_segment(seg_id)?;
                    SketchConstraint::Horizontal(seg_id)
                }
                "vertical" => {
                    let sid = segment_a.ok_or_else(|| {
                        AppError::Cli("vertical constraint requires segment_a".to_owned())
                    })?;
                    let seg_id = SketchSegmentId(sid);
                    let _ = sketch.get_segment(seg_id)?;
                    SketchConstraint::Vertical(seg_id)
                }
                "coincident" => {
                    let ha = resolve_sketch_point_ref(sketch, point_a, "point_a")?;
                    let hb = resolve_sketch_point_ref(sketch, point_b, "point_b")?;
                    SketchConstraint::Coincident(ha, hb)
                }
                "tangent" => {
                    let sa = segment_a.ok_or_else(|| {
                        AppError::Cli("tangent constraint requires segment_a".to_owned())
                    })?;
                    let sb = segment_b.ok_or_else(|| {
                        AppError::Cli("tangent constraint requires segment_b".to_owned())
                    })?;
                    let id_a = SketchSegmentId(sa);
                    let id_b = SketchSegmentId(sb);
                    let _ = sketch.get_segment(id_a)?;
                    let _ = sketch.get_segment(id_b)?;
                    SketchConstraint::Tangent(id_a, id_b)
                }
                "equal" => {
                    let sa = segment_a.ok_or_else(|| {
                        AppError::Cli("equal constraint requires segment_a".to_owned())
                    })?;
                    let sb = segment_b.ok_or_else(|| {
                        AppError::Cli("equal constraint requires segment_b".to_owned())
                    })?;
                    let id_a = SketchSegmentId(sa);
                    let id_b = SketchSegmentId(sb);
                    let seg_a = sketch.get_segment(id_a)?;
                    let seg_b = sketch.get_segment(id_b)?;
                    if matches!(
                        seg_a.kind,
                        SketchSegmentKind::Circle { .. } | SketchSegmentKind::Arc { .. }
                    ) && matches!(
                        seg_b.kind,
                        SketchSegmentKind::Circle { .. } | SketchSegmentKind::Arc { .. }
                    ) {
                        SketchConstraint::EqualRadius(id_a, id_b)
                    } else {
                        SketchConstraint::EqualLength(id_a, id_b)
                    }
                }
                "distance" => {
                    let ha = resolve_sketch_point_ref(sketch, point_a, "point_a")?;
                    let hb = resolve_sketch_point_ref(sketch, point_b, "point_b")?;
                    let val = value_mm.ok_or_else(|| {
                        AppError::Cli("distance constraint requires value_mm".to_owned())
                    })?;
                    if !val.is_finite() || val <= 0.0 {
                        return Err(AppError::Cli(
                            "distance constraint value_mm must be finite and positive".to_owned(),
                        ));
                    }
                    SketchConstraint::Distance(ha, hb, val)
                }
                "radius" => {
                    let sa = segment_a.ok_or_else(|| {
                        AppError::Cli("radius constraint requires segment_a".to_owned())
                    })?;
                    let val = value_mm.ok_or_else(|| {
                        AppError::Cli("radius constraint requires value_mm".to_owned())
                    })?;
                    if !val.is_finite() || val <= 0.0 {
                        return Err(AppError::Cli(
                            "radius constraint value_mm must be finite and positive".to_owned(),
                        ));
                    }
                    let id_a = SketchSegmentId(sa);
                    let _ = sketch.get_segment(id_a)?;
                    SketchConstraint::Radius(id_a, val)
                }
                other => {
                    return Err(AppError::Cli(format!(
                        "unsupported sketch constraint kind `{other}`"
                    )));
                }
            };
            let _ = sketch.add_constraint(constraint)?;
            let cpu = CpuClient::new(CpuDevice::new());
            let _ = solve_sketch::<CpuRuntime>(
                sketch,
                &cpu,
                DType::F64,
                &SketchSolverConfig::default(),
            )?;
            sketch.constraints.len()
        };
        self.refresh_sketch_dof();
        self.toast = Some((false, format!("Sketch: added {kind} constraint & solved")));
        Ok(con_count)
    }

    /// Trims `segment_id` at the sub-span closest to `pick` (`[u, v]` mm) via [`trim_segment`].
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no active sketch exists, `pick` is non-finite, or trimming fails.
    pub fn sketch_trim_at(&mut self, segment_id: u32, pick: [f64; 2]) -> Result<(), AppError> {
        if !pick.iter().all(|v| v.is_finite()) {
            return Err(AppError::Cli("SketchTrim pick must be finite".to_owned()));
        }
        {
            let Some((sketch, _)) = &mut self.active_sketch else {
                return Err(AppError::Sketch(SketchError::InvalidOperation(
                    "no active sketch".to_owned(),
                )));
            };
            trim_segment(sketch, SketchSegmentId(segment_id), pick)?;
        }
        self.refresh_sketch_dof();
        self.toast = Some((false, format!("Sketch: trimmed segment #{segment_id}")));
        Ok(())
    }

    /// Offsets `segment_ids` by signed `distance_mm` via [`offset_segments`].
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no active sketch exists or offsetting fails.
    pub fn sketch_offset_segments(
        &mut self,
        segment_ids: &[u32],
        distance_mm: f64,
    ) -> Result<usize, AppError> {
        if segment_ids.is_empty() {
            return Err(AppError::Cli(
                "SketchOffset requires at least one segment_id".to_owned(),
            ));
        }
        let added_len = {
            let Some((sketch, _)) = &mut self.active_sketch else {
                return Err(AppError::Sketch(SketchError::InvalidOperation(
                    "no active sketch".to_owned(),
                )));
            };
            let ids: Vec<SketchSegmentId> =
                segment_ids.iter().copied().map(SketchSegmentId).collect();
            offset_segments(sketch, &ids, distance_mm)?.len()
        };
        self.refresh_sketch_dof();
        self.toast = Some((
            false,
            format!("Sketch: offset {added_len} segments by {distance_mm:.1} mm"),
        ));
        Ok(added_len)
    }

    /// Fillets the corner between `seg_a` and `seg_b` with `radius_mm` via [`fillet_corner`].
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no active sketch exists or filleting fails.
    pub fn sketch_fillet_corner(
        &mut self,
        seg_a: u32,
        seg_b: u32,
        radius_mm: f64,
    ) -> Result<(), AppError> {
        {
            let Some((sketch, _)) = &mut self.active_sketch else {
                return Err(AppError::Sketch(SketchError::InvalidOperation(
                    "no active sketch".to_owned(),
                )));
            };
            let _ = fillet_corner(
                sketch,
                SketchSegmentId(seg_a),
                SketchSegmentId(seg_b),
                radius_mm,
            )?;
        }
        self.refresh_sketch_dof();
        self.toast = Some((false, format!("Sketch: 2D fillet R{radius_mm:.1} mm")));
        Ok(())
    }

    /// Applies a 2D planar Boolean (`"union"`, `"cut"`, or `"intersect"`) to the active sketch.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `op` is unknown or Boolean evaluation fails.
    pub fn sketch_region_boolean_op(&mut self, op: &str) -> Result<usize, AppError> {
        let bool_op = match op.trim().to_ascii_lowercase().as_str() {
            "union" => BooleanOp::Union,
            "cut" | "difference" => BooleanOp::Difference,
            "intersect" | "intersection" => BooleanOp::Intersection,
            other => {
                return Err(AppError::Cli(format!(
                    "unknown sketch region boolean op `{other}` (expected union, cut, or intersect)"
                )));
            }
        };
        self.apply_sketch_region_boolean(bool_op)
    }

    /// Finishes (solves and stages closed profiles) or discards the active 2D sketch and returns
    /// to the parent workbench (`Part` by default).
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `discard` is `false` and no active sketch exists or solving fails.
    pub fn sketch_finish(&mut self, discard: bool) -> Result<usize, AppError> {
        self.pending_sketch_plane_pick = false;
        self.inspector_dismissed = false;
        let return_ws = self
            .sketch_session
            .take()
            .map_or(WorkspaceMode::Part, |s| s.return_workspace);
        let next_ws = if matches!(return_ws, WorkspaceMode::Sketch) {
            WorkspaceMode::Part
        } else {
            return_ws
        };
        if discard {
            self.active_sketch = None;
            self.active_tool = None;
            self.sketch_draw_anchor = None;
            self.sketch_hover_point = None;
            self.sketch_scribble_points.clear();
            self.active_sketch_drag = None;
            self.selected_sketch_segments.clear();
            self.selected_sketch_constraint = None;
            self.hovered_sketch_constraint = None;
            self.sketch_dim_edit = None;
            self.sketch_undo_stack.clear();
            self.sketch_redo_stack.clear();
            self.sketch_dof_label.clear();
            self.workspace = next_ws;
            self.restore_3d_camera();
            self.bump_sketch_revision();
            self.sync_active_tab_metadata();
            self.toast = Some((false, "Sketch discarded".to_owned()));
            return Ok(0);
        }
        let (profile_count, sketch_bbox) = {
            let Some((sketch, _)) = &mut self.active_sketch else {
                return Err(AppError::Sketch(SketchError::InvalidOperation(
                    "no active sketch to finish".to_owned(),
                )));
            };
            if !sketch.constraints.is_empty() {
                let cpu = CpuClient::new(CpuDevice::new());
                let _ = solve_sketch::<CpuRuntime>(
                    sketch,
                    &cpu,
                    DType::F64,
                    &SketchSolverConfig::default(),
                )?;
            }
            let count = extract_profiles(sketch).map_or(0, |p| p.len());
            let bbox = sketch_world_bounds(sketch);
            (count, bbox)
        };
        self.active_tool = None;
        self.sketch_draw_anchor = None;
        self.sketch_hover_point = None;
        self.sketch_scribble_points.clear();
        self.active_sketch_drag = None;
        self.selected_sketch_segments.clear();
        self.selected_sketch_constraint = None;
        self.hovered_sketch_constraint = None;
        self.sketch_dim_edit = None;
        self.sketch_undo_stack.clear();
        self.sketch_redo_stack.clear();
        self.refresh_sketch_dof();
        self.workspace = next_ws;
        self.frame_finished_sketch_camera(sketch_bbox);
        self.sync_active_tab_metadata();
        self.toast = Some((
            false,
            format!("Sketch finished ({profile_count} closed profile(s) staged)"),
        ));
        Ok(profile_count)
    }
}

/// Computes the 3D world-space axis-aligned bounding box of all points and segments in `sketch`.
fn sketch_world_bounds(sketch: &Sketch2d) -> Option<([f64; 3], [f64; 3])> {
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut any = false;

    let mut include_uv = |uv: [f64; 2]| {
        if !uv[0].is_finite() || !uv[1].is_finite() {
            return;
        }
        let p = sketch.plane.lift_point(uv);
        if p.iter().all(|v| v.is_finite()) {
            any = true;
            for k in 0..3 {
                bmin[k] = bmin[k].min(p[k]);
                bmax[k] = bmax[k].max(p[k]);
            }
        }
    };

    for pt in sketch.points.values() {
        include_uv(pt.xy);
    }

    for seg in sketch.segments.values() {
        match &seg.kind {
            SketchSegmentKind::Line { start, end } => {
                include_uv(*start);
                include_uv(*end);
            }
            SketchSegmentKind::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                let steps = 16;
                for i in 0..=steps {
                    let ang = start_angle + sweep * (i as f64) / (steps as f64);
                    include_uv([
                        center[0] + radius * ang.cos(),
                        center[1] + radius * ang.sin(),
                    ]);
                }
            }
            SketchSegmentKind::Circle { center, radius } => {
                let steps = 16;
                for i in 0..steps {
                    let ang = std::f64::consts::TAU * (i as f64) / (steps as f64);
                    include_uv([
                        center[0] + radius * ang.cos(),
                        center[1] + radius * ang.sin(),
                    ]);
                }
            }
            SketchSegmentKind::Nurbs(nc) => {
                let (t0, t1) = nc.domain();
                let steps = 16;
                for i in 0..=steps {
                    let t = t0 + (t1 - t0) * (i as f64) / (steps as f64);
                    if let Ok(pt) = nc.eval(t) {
                        include_uv(pt);
                    }
                }
            }
            SketchSegmentKind::Ellipse {
                center,
                major_end,
                minor_radius,
            } => {
                let maj = [major_end[0] - center[0], major_end[1] - center[1]];
                let maj_len = maj[0].hypot(maj[1]);
                if maj_len > 1e-12 {
                    let min_dir = [-maj[1] / maj_len, maj[0] / maj_len];
                    let steps = 16;
                    for i in 0..steps {
                        let ang = std::f64::consts::TAU * (i as f64) / (steps as f64);
                        let (s, c) = ang.sin_cos();
                        include_uv([
                            center[0] + c * maj[0] + s * minor_radius * min_dir[0],
                            center[1] + c * maj[1] + s * minor_radius * min_dir[1],
                        ]);
                    }
                } else {
                    include_uv(*center);
                }
            }
            SketchSegmentKind::Slot {
                center_a,
                center_b,
                radius,
            } => {
                let steps = 8;
                for c in [*center_a, *center_b] {
                    for i in 0..steps {
                        let ang = std::f64::consts::TAU * (i as f64) / (steps as f64);
                        include_uv([c[0] + radius * ang.cos(), c[1] + radius * ang.sin()]);
                    }
                }
            }
            SketchSegmentKind::Polygon {
                center,
                radius,
                sides,
                rotation,
            } => {
                let count = (*sides).max(3);
                for i in 0..count {
                    let ang = rotation + std::f64::consts::TAU * f64::from(i) / f64::from(count);
                    include_uv([
                        center[0] + radius * ang.cos(),
                        center[1] + radius * ang.sin(),
                    ]);
                }
            }
        }
    }

    any.then_some((bmin, bmax))
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_sketch_point_ref(
    sketch: &Sketch2d,
    pref: Option<&SketchPointRef>,
    label: &str,
) -> Result<PointHandle, AppError> {
    let pref =
        pref.ok_or_else(|| AppError::Cli(format!("sketch_add_constraint requires {label}")))?;
    if let Some(pid) = pref.point_id {
        let pt_id = SketchPointId(pid);
        let _ = sketch.get_point(pt_id)?;
        return Ok(PointHandle::Point(pt_id));
    }
    if let Some(sid) = pref.segment_id {
        let seg_id = SketchSegmentId(sid);
        let _ = sketch.get_segment(seg_id)?;
        return match pref
            .handle
            .as_deref()
            .unwrap_or("start")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "start" => Ok(PointHandle::SegmentStart(seg_id)),
            "end" => Ok(PointHandle::SegmentEnd(seg_id)),
            "center" => Ok(PointHandle::SegmentCenter(seg_id)),
            other => Err(AppError::Cli(format!(
                "unknown sketch point handle `{other}` (expected start, end, or center)"
            ))),
        };
    }
    Err(AppError::Cli(format!(
        "{label} must specify point_id or segment_id"
    )))
}
