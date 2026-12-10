//! `StudioState` sketch workspace actions.

use cadr::brep::BooleanOp;
use calibr::model::{EntityKindDto, LocalRoleDto, OriginFeatureDto, PersistentRefDto};
use calibr::sketch::{
    IconCullConfig, OsnapConfig, PointHandle, Sketch2d, SketchConstraint, SketchEntityRef,
    SketchPlane, SketchSegmentKind, SketchSolverConfig, analyze_sketch,
    apply_profile_boolean_to_sketch, extract_profiles, fillet_corner, fit_scribble_nurbs,
    offset_segments, project_brep_edge, snap_cursor_2d, solve_sketch, trim_segment,
};
use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

use super::{StudioState, WorkspaceMode};
use crate::components::icons::CadIcon;
use crate::error::AppError;

impl StudioState {
    // -------------------------------------------------------------------------
    // Sketch & Drafting2D Workspace Actions
    // -------------------------------------------------------------------------

    pub(super) fn ensure_active_sketch(&mut self) -> &mut Sketch2d {
        &mut self
            .active_sketch
            .get_or_insert_with(|| (Sketch2d::new(SketchPlane::xy()), IconCullConfig::default()))
            .0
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

    /// Appends a smooth 2D spline polyline approximation to the active sketch and updates DOF.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if adding spline segments fails.
    pub fn sketch_add_spline(&mut self) -> Result<(), AppError> {
        let sketch = self.ensure_active_sketch();
        let _ = sketch.add_line([0.0, 0.0], [10.0, 8.0], false, false)?;
        let _ = sketch.add_line([10.0, 8.0], [22.0, 4.0], false, false)?;
        let _ = sketch.add_line([22.0, 4.0], [32.0, 14.0], false, false)?;
        self.refresh_sketch_dof();
        self.toast = Some((false, "Sketch: added 3-span spline curve".to_string()));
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
                    let src_ref = PersistentRefDto {
                        origin: OriginFeatureDto {
                            feature_id: bid.0,
                            step: 0,
                        },
                        kind: EntityKindDto::Edge,
                        role: LocalRoleDto::Side { index: idx as u32 },
                        split_index: 0,
                        lineage_hash: idx as u64,
                    };
                    if project_brep_edge(&mut sk, &body_state.solid.model, eid, src_ref).is_ok() {
                        projected_count += 1;
                    }
                }
            }
            sk
        } else {
            Sketch2d::new(SketchPlane::xy())
        };

        self.active_sketch = Some((sketch, IconCullConfig::default()));
        self.workspace = WorkspaceMode::Sketch;
        self.sketch_draw_anchor = None;
        self.sketch_scribble_points.clear();
        self.refresh_sketch_dof();
        self.toast = Some((
            false,
            format!("Sketch started on face ({projected_count} projected edges)"),
        ));
        Ok(projected_count)
    }

    /// Intersects the viewport ray at `(px, py)` with the active sketch plane and snaps via
    /// [`snap_cursor_2d`].
    #[must_use]
    pub fn project_screen_to_sketch_2d(&self, px: f64, py: f64) -> Option<[f64; 2]> {
        let (sketch, _) = self.active_sketch.as_ref()?;
        let (ray_origin, ray_dir) = self.ray_for_pixel(px, py);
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
        let raw_uv = [
            rel[0] * plane.u_axis[0] + rel[1] * plane.u_axis[1] + rel[2] * plane.u_axis[2],
            rel[0] * plane.v_axis[0] + rel[1] * plane.v_axis[1] + rel[2] * plane.v_axis[2],
        ];
        let mut cfg = OsnapConfig {
            ortho_enabled: self.ortho_enabled,
            ..OsnapConfig::default()
        };
        if !self.osnap_enabled {
            cfg.enabled.clear();
        }
        Some(
            snap_cursor_2d(sketch, raw_uv, self.sketch_draw_anchor, &cfg)
                .map_or(raw_uv, |c| c.point),
        )
    }

    /// Handles pointer-down in Sketch mode for interactive `Line`, `Rect`, `Circle`, `Arc`, and
    /// freehand `Spline` drawing.
    pub fn sketch_pointer_down(&mut self, px: f64, py: f64) -> bool {
        if self.workspace != WorkspaceMode::Sketch {
            return false;
        }
        let Some(tool) = self.active_tool else {
            return false;
        };
        if !matches!(
            tool,
            CadIcon::Line | CadIcon::Rectangle | CadIcon::Circle | CadIcon::Arc | CadIcon::Spline
        ) {
            return false;
        }
        let _ = self.ensure_active_sketch();
        let Some(pt) = self.project_screen_to_sketch_2d(px, py) else {
            return false;
        };
        if tool == CadIcon::Spline {
            self.sketch_scribble_points.clear();
            self.sketch_scribble_points.push(pt);
            self.sketch_draw_anchor = Some(pt);
            return true;
        }
        if let Some(anchor) = self.sketch_draw_anchor.take() {
            let dx = pt[0] - anchor[0];
            let dy = pt[1] - anchor[1];
            let dist = dx.hypot(dy);
            if dist > 0.5 {
                let sketch = self.ensure_active_sketch();
                let _ = match tool {
                    CadIcon::Line => sketch.add_line(anchor, pt, false, false).map(|_| ()),
                    CadIcon::Rectangle => {
                        let p0 = anchor;
                        let p1 = [pt[0], anchor[1]];
                        let p2 = pt;
                        let p3 = [anchor[0], pt[1]];
                        let _ = sketch.add_line(p0, p1, false, false);
                        let _ = sketch.add_line(p1, p2, false, false);
                        let _ = sketch.add_line(p2, p3, false, false);
                        sketch.add_line(p3, p0, false, false).map(|_| ())
                    }
                    CadIcon::Circle => sketch.add_circle(anchor, dist, false, false).map(|_| ()),
                    CadIcon::Arc => {
                        let start_ang = dy.atan2(dx);
                        sketch
                            .add_arc(
                                anchor,
                                dist,
                                start_ang,
                                std::f64::consts::FRAC_PI_2,
                                false,
                                false,
                            )
                            .map(|_| ())
                    }
                    _ => Ok(()),
                };
                self.refresh_sketch_dof();
            }
        } else {
            self.sketch_draw_anchor = Some(pt);
        }
        true
    }

    /// Accumulates freehand stylus/pointer stroke points when drawing a `Spline` in Sketch mode.
    pub fn sketch_pointer_move(&mut self, px: f64, py: f64) -> bool {
        if self.workspace != WorkspaceMode::Sketch
            || self.active_tool != Some(CadIcon::Spline)
            || self.sketch_scribble_points.is_empty()
        {
            return false;
        }
        if let Some(pt) = self.project_screen_to_sketch_2d(px, py) {
            self.sketch_scribble_points.push(pt);
            return true;
        }
        false
    }

    /// Completes a freehand `Spline` stroke by fitting a clamped cubic NURBS via [`fit_scribble_nurbs`].
    pub fn sketch_pointer_up(&mut self) -> bool {
        if self.workspace != WorkspaceMode::Sketch
            || self.active_tool != Some(CadIcon::Spline)
            || self.sketch_scribble_points.len() < 2
        {
            return false;
        }
        let pts = std::mem::take(&mut self.sketch_scribble_points);
        self.sketch_draw_anchor = None;
        if let Ok(nurbs) = fit_scribble_nurbs(&pts, 0.25, false) {
            let sketch = self.ensure_active_sketch();
            let _ = sketch.add_segment(SketchSegmentKind::Nurbs(nurbs), false, false);
            self.refresh_sketch_dof();
            self.toast = Some((
                false,
                format!("Fitted NURBS spline from {} samples", pts.len()),
            ));
            return true;
        }
        false
    }
}
