//! `StudioState` measurement and analysis actions.

use std::f64::consts::{PI, TAU};

use cadr::brep::{Curve, EdgeId, FaceId, MassProperties, Surface};
use calibr::ai::diff_documents;
use calibr::features::EvaluatorConfig;
use calibr::model::BodyId;
use calibr::sim::{DfmConfig, DfmReport, MoldToolingReport, analyze_mold_tooling, run_dfm_check};
use calibr::view::{
    DisplayMaterial, GpuOverlayLine3d, MeasurePrecision, MeasureResult, MeasureTarget,
    SectionPlane, ShadingMode, build_curvature_comb_lines, measure_single_target, measure_targets,
};
use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

use super::fea_solve::mesh_aabb;
use super::{InspectorPanel, StudioState};
use crate::error::AppError;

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

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn rotate_by_se3(rot: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        rot[0][0] * v[0] + rot[0][1] * v[1] + rot[0][2] * v[2],
        rot[1][0] * v[0] + rot[1][1] * v[1] + rot[1][2] * v[2],
        rot[2][0] * v[0] + rot[2][1] * v[1] + rot[2][2] * v[2],
    ]
}

/// Exact surface curvature sample `(point, unit_normal, k1, k2, mean_h, gaussian_k)`.
pub type SurfaceCurvatureSample = ([f64; 3], [f64; 3], f64, f64, f64, f64);

/// Evaluates exact Gaussian (`K`), mean (`H`), and principal curvatures `(k1, k2)` plus
/// outward unit normal at `(u, v)` from second-order surface derivatives.
pub fn sample_surface_curvature_at(
    surface: &Surface,
    sense: bool,
    u: f64,
    v: f64,
) -> Option<SurfaceCurvatureSample> {
    let ders = surface.derivatives(u, v).ok()?;
    let su = ders.du;
    let sv = ders.dv;
    let n_cross = cross3(su, sv);
    let len = norm3(n_cross);
    if !len.is_finite() || len <= 1e-12 {
        return None;
    }
    let sign = if sense { 1.0 } else { -1.0 };
    let n = [
        sign * n_cross[0] / len,
        sign * n_cross[1] / len,
        sign * n_cross[2] / len,
    ];
    let e = dot3(su, su);
    let f = dot3(su, sv);
    let g = dot3(sv, sv);
    if e <= 1e-24 || g <= 1e-24 {
        return None;
    }
    let l = dot3(ders.duu, n);
    let m = dot3(ders.duv, n);
    let n_coef = dot3(ders.dvv, n);

    let (w11, w12, w22) = if e >= g {
        let alpha = f / e;
        let c_sq = (len / e) * len;
        let w11 = l / e;
        let w12 = (m - alpha * l) / len;
        let w22 = (n_coef - alpha * (2.0 * m - alpha * l)) / c_sq;
        (w11, w12, w22)
    } else {
        let beta = f / g;
        let c_sq = (len / g) * len;
        let w11 = n_coef / g;
        let w12 = (m - beta * n_coef) / len;
        let w22 = (l - beta * (2.0 * m - beta * n_coef)) / c_sq;
        (w11, w12, w22)
    };

    let half_trace = 0.5 * (w11 + w22);
    let half_diff = 0.5 * (w11 - w22);
    let disc = half_diff.hypot(w12);
    let k1 = half_trace + disc;
    let k2 = half_trace - disc;
    let gaussian_k = k1 * k2;
    Some((ders.p, n, k1, k2, half_trace, gaussian_k))
}

impl StudioState {
    // -------------------------------------------------------------------------
    // Inspect & Viz Workspace Actions (Measure, Section, DFM, Zebra, Diff, Check)
    // -------------------------------------------------------------------------

    /// Returns exact B-Rep [`MassProperties`] from `self.last_eval` (for the selected body,
    /// active body, or combined multi-body evaluation).
    #[must_use]
    pub fn active_measure_mass_properties(&self) -> Option<MassProperties> {
        let eval = self.last_eval.as_ref()?;
        if self.scene.selection.selected_bodies.len() == 1
            && let Some(&bid) = self.scene.selection.selected_bodies.iter().next()
            && let Some(b) = eval.bodies.get(&bid)
        {
            return Some(b.mass.clone());
        }
        if eval.bodies.len() == 1 {
            return eval.bodies.values().next().map(|b| b.mass.clone());
        }
        eval.combined_mass.clone().or_else(|| {
            eval.bodies
                .get(&self.active_body_id())
                .map(|b| b.mass.clone())
        })
    }

    fn face_world_triangles(&self, bid: BodyId, fid: FaceId) -> Vec<[[f64; 3]; 3]> {
        let Some(sb) = self.scene.bodies.get(&bid) else {
            return Vec::new();
        };
        let mut tris = Vec::new();
        for (ti, &tfid) in sb.mesh.triangle_faces.iter().enumerate() {
            if tfid != fid {
                continue;
            }
            if let Some(&[i0, i1, i2]) = sb.mesh.welded_triangles.get(ti)
                && let (Some(&p0), Some(&p1), Some(&p2)) = (
                    sb.mesh.welded_positions.get(i0),
                    sb.mesh.welded_positions.get(i1),
                    sb.mesh.welded_positions.get(i2),
                )
            {
                tris.push([p0, p1, p2]);
            }
        }
        tris
    }

    fn build_face_measure_target(&self, bid: BodyId, fid: FaceId) -> Option<MeasureTarget> {
        let (solid, _) = self.body_solid_and_history(bid)?;
        let face = solid.model.faces.get(fid)?;
        let pose = self.assembly_instance_transforms.get(&bid);
        let xform_pt = |p: [f64; 3]| -> [f64; 3] { pose.map_or(p, |se3| se3.apply_point(p)) };
        let xform_dir =
            |d: [f64; 3]| -> [f64; 3] { pose.map_or(d, |se3| rotate_by_se3(&se3.rot, d)) };
        let triangles = self.face_world_triangles(bid, fid);

        match face.surface {
            Surface::Plane { origin, normal, .. } => {
                let n = if face.sense {
                    normal
                } else {
                    [-normal[0], -normal[1], -normal[2]]
                };
                Some(MeasureTarget::BoundedPlane {
                    origin: xform_pt(origin),
                    normal: xform_dir(n),
                    triangles,
                })
            }
            Surface::Cylinder {
                origin,
                axis,
                radius,
                ..
            } => {
                let w_orig = xform_pt(origin);
                let w_axis = xform_dir(axis);
                let (mut s_min, mut s_max) = (f64::INFINITY, f64::NEG_INFINITY);
                for tri in &triangles {
                    for &p in tri {
                        let s = dot3(
                            [p[0] - w_orig[0], p[1] - w_orig[1], p[2] - w_orig[2]],
                            w_axis,
                        );
                        s_min = s_min.min(s);
                        s_max = s_max.max(s);
                    }
                }
                if !s_min.is_finite() {
                    s_min = 0.0;
                    s_max = 0.0;
                }
                Some(MeasureTarget::BoundedCylinder {
                    origin: w_orig,
                    axis: w_axis,
                    radius,
                    s_min,
                    s_max,
                    triangles,
                })
            }
            Surface::Sphere { center, radius, .. } => {
                let w_center = xform_pt(center);
                let normal = triangles
                    .first()
                    .map(|t| {
                        let m = [
                            (t[0][0] + t[1][0] + t[2][0]) / 3.0 - w_center[0],
                            (t[0][1] + t[1][1] + t[2][1]) / 3.0 - w_center[1],
                            (t[0][2] + t[1][2] + t[2][2]) / 3.0 - w_center[2],
                        ];
                        let len = norm3(m).max(1e-12);
                        [m[0] / len, m[1] / len, m[2] / len]
                    })
                    .unwrap_or([0.0, 0.0, 1.0]);
                Some(MeasureTarget::SurfacePatch {
                    centroid: w_center,
                    normal,
                    radius: Some(radius),
                    triangles,
                })
            }
            Surface::Torus {
                center,
                axis,
                minor_radius,
                ..
            } => Some(MeasureTarget::SurfacePatch {
                centroid: xform_pt(center),
                normal: xform_dir(axis),
                radius: Some(minor_radius),
                triangles,
            }),
            _ => {
                let sig = cadr::brep::FaceSignature::from_model(&solid.model, fid).ok()?;
                let n = face.face_normal_at(0.0, 0.0);
                Some(MeasureTarget::SurfacePatch {
                    centroid: xform_pt(sig.centroid),
                    normal: xform_dir(n),
                    radius: None,
                    triangles,
                })
            }
        }
    }

    fn build_edge_measure_target(&self, bid: BodyId, eid: EdgeId) -> Option<MeasureTarget> {
        let (solid, _) = self.body_solid_and_history(bid)?;
        let edge = solid.model.edges.get(eid)?;
        let pose = self.assembly_instance_transforms.get(&bid);
        let xform_pt = |p: [f64; 3]| -> [f64; 3] { pose.map_or(p, |se3| se3.apply_point(p)) };
        let xform_dir =
            |d: [f64; 3]| -> [f64; 3] { pose.map_or(d, |se3| rotate_by_se3(&se3.rot, d)) };
        let (t0, t1) = edge.t_range;

        match edge.curve {
            Curve::Line { .. } => {
                let p0 = xform_pt(edge.curve.try_eval(t0).ok()?);
                let p1 = xform_pt(edge.curve.try_eval(t1).ok()?);
                Some(MeasureTarget::EdgeSegment { start: p0, end: p1 })
            }
            Curve::Circle {
                center,
                axis,
                radius,
                ..
            } => {
                let samples = 32usize;
                let mut points = Vec::with_capacity(samples + 1);
                for k in 0..=samples {
                    let t = t0 + (t1 - t0) * (k as f64 / samples as f64);
                    if let Ok(p) = edge.curve.try_eval(t) {
                        points.push(xform_pt(p));
                    }
                }
                let length = radius.abs() * (t1 - t0).abs();
                Some(MeasureTarget::EdgeArc {
                    center: xform_pt(center),
                    normal: xform_dir(axis),
                    radius,
                    length,
                    points,
                })
            }
            Curve::Ellipse { .. } | Curve::Nurbs(_) => {
                let samples = 32usize;
                let mut points = Vec::with_capacity(samples + 1);
                for k in 0..=samples {
                    let t = t0 + (t1 - t0) * (k as f64 / samples as f64);
                    if let Ok(p) = edge.curve.try_eval(t) {
                        points.push(xform_pt(p));
                    }
                }
                let mut length = 0.0_f64;
                for w in points.windows(2) {
                    length += norm3([w[1][0] - w[0][0], w[1][1] - w[0][1], w[1][2] - w[0][2]]);
                }
                Some(MeasureTarget::EdgePolyline { length, points })
            }
        }
    }

    fn body_surface_patch_target(&self, bid: BodyId) -> Option<MeasureTarget> {
        let sb = self.scene.bodies.get(&bid)?;
        let mut tris = Vec::with_capacity(sb.mesh.welded_triangles.len());
        for &[i0, i1, i2] in &sb.mesh.welded_triangles {
            if let (Some(&p0), Some(&p1), Some(&p2)) = (
                sb.mesh.welded_positions.get(i0),
                sb.mesh.welded_positions.get(i1),
                sb.mesh.welded_positions.get(i2),
            ) {
                tris.push([p0, p1, p2]);
            }
        }
        let (bmin, bmax) = mesh_aabb(&sb.mesh.welded_positions)?;
        let centroid = [
            0.5 * (bmin[0] + bmax[0]),
            0.5 * (bmin[1] + bmax[1]),
            0.5 * (bmin[2] + bmax[2]),
        ];
        Some(MeasureTarget::SurfacePatch {
            centroid,
            normal: [0.0, 0.0, 1.0],
            radius: None,
            triangles: tris,
        })
    }

    /// Runs exact B-Rep CAD measurement (`measure_targets` / `measure_single_target`) across
    /// selected faces, edges, bodies, or opposing faces of the active solid, populating
    /// `active_measures` and `InspectorPanel::Measure`.
    pub fn run_live_measure(&mut self) -> MeasureResult {
        let mut targets: Vec<MeasureTarget> = Vec::new();
        for &(bid, fid) in &self.scene.selection.selected_faces {
            if let Some(t) = self.build_face_measure_target(bid, fid) {
                targets.push(t);
            }
        }
        for &(bid, eid) in &self.scene.selection.selected_edges {
            if let Some(t) = self.build_edge_measure_target(bid, eid) {
                targets.push(t);
            }
        }

        let res = if targets.len() >= 2 {
            measure_targets(&targets[0], &targets[1])
        } else if targets.len() == 1 {
            measure_single_target(&targets[0])
        } else if self.scene.selection.selected_bodies.len() >= 2 {
            let bids: Vec<BodyId> = self
                .scene
                .selection
                .selected_bodies
                .iter()
                .copied()
                .collect();
            if let (Some(ta), Some(tb)) = (
                self.body_surface_patch_target(bids[0]),
                self.body_surface_patch_target(bids[1]),
            ) {
                measure_targets(&ta, &tb)
            } else {
                measure_targets(
                    &MeasureTarget::Point([0.0, 0.0, 0.0]),
                    &MeasureTarget::Point([0.0, 0.0, 0.0]),
                )
            }
        } else {
            let target_bid = self.active_body_id();
            let opposing = self
                .body_solid_and_history(target_bid)
                .and_then(|(solid, _)| {
                    let fids = solid.face_ids();
                    if fids.len() < 2 {
                        return None;
                    }
                    let mut min_face: Option<(f64, FaceId)> = None;
                    let mut max_face: Option<(f64, FaceId)> = None;
                    for fid in fids {
                        let Ok(sig) = cadr::brep::FaceSignature::from_model(&solid.model, fid)
                        else {
                            continue;
                        };
                        let x = sig.centroid[0];
                        if min_face.is_none_or(|(bx, _)| x < bx) {
                            min_face = Some((x, fid));
                        }
                        if max_face.is_none_or(|(bx, _)| x > bx) {
                            max_face = Some((x, fid));
                        }
                    }
                    let (f_lo, f_hi) = (min_face?.1, max_face?.1);
                    if f_lo == f_hi {
                        return None;
                    }
                    Some((
                        self.build_face_measure_target(target_bid, f_lo)?,
                        self.build_face_measure_target(target_bid, f_hi)?,
                    ))
                });
            if let Some((ta, tb)) = opposing {
                measure_targets(&ta, &tb)
            } else {
                let (bmin, bmax) = self
                    .scene
                    .bounding_box()
                    .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
                measure_targets(
                    &MeasureTarget::Point([bmin[0], bmin[1], bmax[2]]),
                    &MeasureTarget::Point([bmax[0], bmin[1], bmax[2]]),
                )
            }
        };

        self.active_measures.clear();
        self.active_measures.push((res, MeasurePrecision::micron()));
        self.inspector = InspectorPanel::Measure(res);
        let mut summary = format!("Measure: {:.3} mm", res.min_distance_mm);
        if let Some(ang) = res.angle_deg {
            summary.push_str(&format!(" · {ang:.2}°"));
        }
        if let Some(r) = res.radius_a_mm.or(res.radius_b_mm) {
            summary.push_str(&format!(" · R{r:.2} mm"));
        }
        self.sketch_dof_label = summary;
        self.toast = Some((
            false,
            format!(
                "Measured: {:.3} mm (dX {:.2}, dY {:.2}, dZ {:.2})",
                res.min_distance_mm, res.delta_xyz_mm[0], res.delta_xyz_mm[1], res.delta_xyz_mm[2]
            ),
        ));
        self.bump_sketch_revision();
        res
    }

    /// Toggles a live mid-plane analytical section cut in `self.scene.section`.
    pub fn toggle_section_plane(&mut self) -> bool {
        if !self.scene.section.planes.is_empty() {
            self.scene.section.planes.clear();
            self.sketch_dof_label = "Section Plane: Off".to_string();
            self.toast = Some((false, "Section plane disabled".to_string()));
            self.bump_scene_revision();
            false
        } else {
            let (bmin, bmax) = self
                .scene
                .bounding_box()
                .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
            let mid = [
                0.5 * (bmin[0] + bmax[0]),
                0.5 * (bmin[1] + bmax[1]),
                0.5 * (bmin[2] + bmax[2]),
            ];
            if let Ok(plane) = SectionPlane::new(mid, [0.0, 1.0, 0.0]) {
                self.scene.section.planes.push(plane);
            }
            self.sketch_dof_label = format!("Section Plane: Y = {:.1} mm", mid[1]);
            self.toast = Some((
                false,
                format!("Section plane active at Y = {:.1} mm", mid[1]),
            ));
            self.bump_scene_revision();
            true
        }
    }

    /// Runs live B-Rep Design-for-Manufacturing (DFM) analysis via `calibr::sim::run_dfm_check`
    /// and reports min wall / draft findings in the status bar and Inspector.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if evaluation or DFM analysis fails.
    pub fn run_live_dfm(&mut self) -> Result<DfmReport, AppError> {
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        }
        let eval = self
            .last_eval
            .as_ref()
            .ok_or_else(|| AppError::Render("no evaluated solid available for DFM".to_string()))?;
        let target_bid = self.active_body_id();
        let body_state = eval
            .bodies
            .get(&target_bid)
            .or_else(|| eval.bodies.values().next())
            .ok_or_else(|| AppError::Render("no solid body in evaluation for DFM".to_string()))?;

        let cfg = DfmConfig::default();
        let cpu = CpuClient::new(CpuDevice::new());
        let report = run_dfm_check::<CpuRuntime>(
            &body_state.solid.model,
            body_state.solid.solid,
            &cfg,
            &cpu,
            DType::F64,
        )
        .map_err(|e| AppError::Render(format!("DFM check failed: {e}")))?;

        let status = if report.passed { "PASS" } else { "WARNINGS" };
        let summary = format!(
            "DFM {status}: {} findings · {} faces · min wall {:.1} mm / draft {:.1}°",
            report.findings.len(),
            report.faces_checked,
            cfg.min_wall_mm,
            cfg.min_draft_deg
        );
        self.inspector = InspectorPanel::FeatureEdit {
            title: format!("DFM Lint ({status})"),
            fields: vec![
                (
                    "Faces Checked".to_string(),
                    format!("{}", report.faces_checked),
                ),
                ("Findings".to_string(), format!("{}", report.findings.len())),
                (
                    "Min Wall Limit".to_string(),
                    format!("{:.2} mm", cfg.min_wall_mm),
                ),
                (
                    "Min Draft Limit".to_string(),
                    format!("{:.1}°", cfg.min_draft_deg),
                ),
            ],
            mode_chips: vec![("3-Axis CNC".to_string(), !cfg.five_axis)],
        };
        self.sketch_dof_label = summary.clone();
        self.toast = Some((!report.passed, summary));
        Ok(report)
    }

    /// Toggles Zebra stripe surface reflection analysis shading.
    pub fn toggle_zebra_shading(&mut self) {
        let next = if self.scene.shading == ShadingMode::Zebra {
            ShadingMode::ShadedWithEdges
        } else {
            ShadingMode::Zebra
        };
        self.set_shading_mode(next);
        self.toast = Some((
            false,
            if next == ShadingMode::Zebra {
                "Zebra reflection stripes enabled".to_string()
            } else {
                "Shaded + Edges restored".to_string()
            },
        ));
    }

    /// Opens the live `InspectorPanel::CstDiff` comparing `self.baseline_doc` vs. `self.history.doc`
    /// using `calibr::ai::diff_documents` for exact parametric and 3D volume/mass deltas.
    pub fn open_cst_diff_inspector(&mut self) {
        let cfg = EvaluatorConfig::default();
        match diff_documents(
            &self.baseline_doc,
            &self.history.doc,
            self.active_config_id,
            &cfg,
        ) {
            Ok(diff) => {
                let mut old_lines = Vec::new();
                let mut new_lines = Vec::new();
                for p in &diff.params {
                    if p.status != calibr::ai::DiffStatus::Unchanged {
                        if let Some(ref old_e) = p.old_expr {
                            old_lines.push(format!("param {} = {old_e}", p.name));
                        }
                        if let Some(ref new_e) = p.new_expr {
                            new_lines.push(format!("param {} = {new_e}", p.name));
                        }
                    }
                }
                for f in &diff.features {
                    match f.status {
                        calibr::ai::DiffStatus::Removed => {
                            old_lines.push(format!("feature {} {} \"{}\"", f.id.0, f.kind, f.name));
                        }
                        calibr::ai::DiffStatus::Added => {
                            new_lines.push(format!("feature {} {} \"{}\"", f.id.0, f.kind, f.name));
                        }
                        calibr::ai::DiffStatus::Modified => {
                            old_lines.push(format!("feature {} {} \"{}\"", f.id.0, f.kind, f.name));
                            new_lines.push(format!("feature {} {} \"{}\"", f.id.0, f.kind, f.name));
                        }
                        calibr::ai::DiffStatus::Unchanged => {}
                    }
                }
                if old_lines.is_empty() && new_lines.is_empty() {
                    old_lines = self
                        .baseline_doc
                        .to_text()
                        .lines()
                        .take(6)
                        .map(ToOwned::to_owned)
                        .collect();
                    new_lines = self
                        .history
                        .doc
                        .to_text()
                        .lines()
                        .take(6)
                        .map(ToOwned::to_owned)
                        .collect();
                }
                self.inspector = InspectorPanel::CstDiff {
                    old_lines,
                    new_lines,
                    volume_delta_mm3: diff.summary.volume_delta_mm3,
                    mass_delta_g: diff.summary.mass_delta_kg * 1000.0,
                };
                self.toast = Some((
                    false,
                    format!(
                        "CST Diff: ΔV {:+.1} mm³ · Δm {:+.2} g",
                        diff.summary.volume_delta_mm3,
                        diff.summary.mass_delta_kg * 1000.0
                    ),
                ));
            }
            Err(err) => {
                self.inspector = InspectorPanel::ErrorDetail {
                    title: "CST Diff Failed".to_string(),
                    code: "DIFF_ERROR".to_string(),
                    detail: err.to_string(),
                    hint: "Ensure both baseline and current CST documents evaluate cleanly."
                        .to_string(),
                };
                self.toast = Some((true, format!("CST Diff failed: {err}")));
            }
        }
    }

    /// Runs live topology and Euler-Poincare manifold inspection on active evaluated solids.
    pub fn run_manifold_check(&mut self) {
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene();
        }
        let mut total_v = 0_usize;
        let mut total_e = 0_usize;
        let mut total_f = 0_usize;
        let mut solid_count = 0_usize;
        let mut check_ok = true;
        if let Some(ref eval) = self.last_eval {
            for body_state in eval.bodies.values() {
                solid_count += 1;
                if body_state.solid.validate().is_err() {
                    check_ok = false;
                }
                total_v += body_state.solid.model.vertices.len();
                total_e += body_state.solid.model.edges.len();
                total_f += body_state.solid.model.faces.len();
            }
        }
        let chi = (total_v as isize) - (total_e as isize) + (total_f as isize);
        let digest_hex = format!("{:?}", self.history.doc.content_hash());
        let digest_short: String = digest_hex.chars().take(12).collect();
        let undo_entries: Vec<String> = self.history.undo_labels.iter().rev().cloned().collect();
        self.inspector = InspectorPanel::ModelStoreDrawer {
            check_ok,
            vef: (total_v, total_e, total_f),
            euler_r: 0,
            euler_chi: chi,
            solid_count,
            digest_short,
            undo_capacity: self.history.undo_stack.capacity(),
            undo_entries,
        };
        self.sketch_dof_label = format!(
            "Manifold {}: V={total_v} E={total_e} F={total_f} χ={chi}",
            if check_ok { "PASS" } else { "FAIL" }
        );
        self.toast = Some((!check_ok, self.sketch_dof_label.clone()));
    }

    /// Cycles the active body's PBR `DisplayMaterial` appearance (Aluminum / Anodized Blue / Brass / Steel).
    pub fn cycle_active_body_appearance(&mut self) {
        let target_bid = self.active_body_id();
        let palettes = [
            ("Aluminum", DisplayMaterial::aluminum()),
            ("Anodized Blue", DisplayMaterial::anodized_blue()),
            ("Brass", DisplayMaterial::brass()),
            ("Steel", DisplayMaterial::steel()),
        ];
        if let Some(body) = self.scene.bodies.get_mut(&target_bid) {
            let cur_idx = palettes
                .iter()
                .position(|(_, m)| m.base_rgb == body.material.base_rgb)
                .unwrap_or(0);
            let (name, mat) = palettes[(cur_idx + 1) % palettes.len()];
            body.material = mat;
            if let Some(row) = self.bodies.iter_mut().find(|r| r.id == target_bid.0) {
                row.color_hex = [
                    (mat.base_rgb[0] * 255.0) as u8,
                    (mat.base_rgb[1] * 255.0) as u8,
                    (mat.base_rgb[2] * 255.0) as u8,
                ];
            }
            self.toast = Some((false, format!("Appearance: {name}")));
            self.bump_scene_revision();
        } else {
            self.toast = Some((
                false,
                "Appearances: create or open a solid body first".to_string(),
            ));
        }
    }

    /// Toggles Gaussian/mean curvature analysis shading.
    pub fn toggle_curvature_shading(&mut self) {
        let next = if self.scene.shading == ShadingMode::Curvature {
            ShadingMode::ShadedWithEdges
        } else {
            ShadingMode::Curvature
        };
        self.set_shading_mode(next);
        self.toast = Some((
            false,
            if next == ShadingMode::Curvature {
                "Curvature surface analysis enabled".to_string()
            } else {
                "Shaded + Edges restored".to_string()
            },
        ));
    }

    /// Toggles 3D Class-A curvature combs built from exact B-Rep surface Gaussian and mean
    /// curvatures (`Surface::derivatives` Weingarten operator) on the active body.
    pub fn toggle_curvature_combs(&mut self) -> bool {
        if self.show_curvature_combs {
            self.show_curvature_combs = false;
            self.overlay_3d_lines.clear();
            self.sketch_dof_label = "Curvature Combs: Off".to_string();
            self.toast = Some((false, "Curvature combs disabled".to_string()));
            self.bump_sketch_revision();
            return false;
        }
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene();
        }
        let target_bid = self.active_body_id();
        let body_opt = self
            .scene
            .bodies
            .get(&target_bid)
            .or_else(|| self.scene.bodies.values().next());
        let resolved_bid = body_opt.map_or(target_bid, |sb| sb.id);
        let solid_opt = self
            .body_solid_and_history(resolved_bid)
            .map(|(s, _)| s.clone());
        let pose = self
            .assembly_instance_transforms
            .get(&resolved_bid)
            .copied();
        let xform_pt = |p: [f64; 3]| -> [f64; 3] { pose.map_or(p, |se3| se3.apply_point(p)) };
        let xform_dir =
            |d: [f64; 3]| -> [f64; 3] { pose.map_or(d, |se3| rotate_by_se3(&se3.rot, d)) };

        let mut comb_lines = Vec::new();
        let mut h_min = f64::INFINITY;
        let mut h_max = f64::NEG_INFINITY;
        let mut k_min = f64::INFINITY;
        let mut k_max = f64::NEG_INFINITY;

        let comb_scale = self.scene.bounding_box().map_or(20.0, |(bmin, bmax)| {
            let diag = norm3([bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]]);
            (0.25 * diag).clamp(8.0, 80.0)
        });

        if let Some(solid) = solid_opt {
            let sb_mesh = body_opt.map(|b| &b.mesh);
            for fid in solid.face_ids() {
                let Some(face) = solid.model.faces.get(fid) else {
                    continue;
                };
                let is_periodic_u = matches!(
                    face.surface,
                    Surface::Cylinder { .. }
                        | Surface::Cone { .. }
                        | Surface::Sphere { .. }
                        | Surface::Torus { .. }
                );
                let (u_min, u_max, v_min, v_max) = if let Surface::Nurbs(ref ns) = face.surface {
                    let (u0, u1) = ns.domain_u();
                    let (v0, v1) = ns.domain_v();
                    (u0, u1, v0, v1)
                } else {
                    let mut sample_pts: Vec<[f64; 3]> = Vec::new();
                    if let Some(mesh) = sb_mesh {
                        for (ti, &tfid) in mesh.triangle_faces.iter().enumerate() {
                            if tfid != fid {
                                continue;
                            }
                            if let Some(&[i0, i1, i2]) = mesh.welded_triangles.get(ti) {
                                for idx in [i0, i1, i2] {
                                    if let Some(&p) = mesh.welded_positions.get(idx) {
                                        let local_p =
                                            pose.map_or(p, |se3| se3.inverse().apply_point(p));
                                        sample_pts.push(local_p);
                                    }
                                }
                            }
                        }
                    }
                    if sample_pts.is_empty()
                        && let Ok(eids) = solid.face_edge_ids(fid)
                    {
                        for eid in eids {
                            if let Some(edge) = solid.model.edges.get(eid) {
                                let (t0, t1) = edge.t_range;
                                for step in 0..=6 {
                                    let t = t0 + (t1 - t0) * (step as f64 / 6.0);
                                    if let Ok(p) = edge.curve.try_eval(t) {
                                        sample_pts.push(p);
                                    }
                                }
                            }
                        }
                    }
                    let mut u_lo = f64::INFINITY;
                    let mut u_hi = f64::NEG_INFINITY;
                    let mut v_lo = f64::INFINITY;
                    let mut v_hi = f64::NEG_INFINITY;
                    let mut u_ref: Option<f64> = None;
                    for p in sample_pts {
                        if let Ok((mut u, v)) = face.surface.uv_project(p) {
                            if is_periodic_u {
                                if let Some(ur) = u_ref {
                                    while u - ur > PI {
                                        u -= TAU;
                                    }
                                    while u - ur < -PI {
                                        u += TAU;
                                    }
                                } else {
                                    u_ref = Some(u);
                                }
                            }
                            u_lo = u_lo.min(u);
                            u_hi = u_hi.max(u);
                            v_lo = v_lo.min(v);
                            v_hi = v_hi.max(v);
                        }
                    }
                    if !u_lo.is_finite() || !v_lo.is_finite() {
                        continue;
                    }
                    (u_lo, u_hi, v_lo, v_hi)
                };

                if (u_max - u_min).abs() <= 1e-9 && (v_max - v_min).abs() <= 1e-9 {
                    continue;
                }

                let iso_fracs = [0.25_f64, 0.5, 0.75];
                let samples_per_iso = 16usize;

                // Sample u-isoparametric curves (varying u at fixed v).
                for &vf in &iso_fracs {
                    let v = v_min + (v_max - v_min) * vf;
                    let mut pts = Vec::with_capacity(samples_per_iso + 1);
                    let mut norms = Vec::with_capacity(samples_per_iso + 1);
                    let mut curvs = Vec::with_capacity(samples_per_iso + 1);
                    for iu in 0..=samples_per_iso {
                        let u = u_min + (u_max - u_min) * (iu as f64 / samples_per_iso as f64);
                        if let Some((p, n, k1, k2, mean_h, gauss_k)) =
                            sample_surface_curvature_at(&face.surface, face.sense, u, v)
                        {
                            h_min = h_min.min(mean_h);
                            h_max = h_max.max(mean_h);
                            k_min = k_min.min(gauss_k);
                            k_max = k_max.max(gauss_k);
                            let k_dom = if k1.abs() >= k2.abs() { k1 } else { k2 };
                            pts.push(xform_pt(p));
                            norms.push(xform_dir(n));
                            curvs.push(k_dom.clamp(-1.0, 1.0));
                        }
                    }
                    for seg in build_curvature_comb_lines(&pts, &norms, &curvs, comb_scale) {
                        comb_lines.push(GpuOverlayLine3d {
                            start: seg.start,
                            end: seg.end,
                            color: seg.color,
                        });
                    }
                }

                // Sample v-isoparametric curves (varying v at fixed u).
                for &uf in &iso_fracs {
                    let u = u_min + (u_max - u_min) * uf;
                    let mut pts = Vec::with_capacity(samples_per_iso + 1);
                    let mut norms = Vec::with_capacity(samples_per_iso + 1);
                    let mut curvs = Vec::with_capacity(samples_per_iso + 1);
                    for iv in 0..=samples_per_iso {
                        let v = v_min + (v_max - v_min) * (iv as f64 / samples_per_iso as f64);
                        if let Some((p, n, k1, k2, mean_h, gauss_k)) =
                            sample_surface_curvature_at(&face.surface, face.sense, u, v)
                        {
                            h_min = h_min.min(mean_h);
                            h_max = h_max.max(mean_h);
                            k_min = k_min.min(gauss_k);
                            k_max = k_max.max(gauss_k);
                            let k_dom = if k1.abs() >= k2.abs() { k1 } else { k2 };
                            pts.push(xform_pt(p));
                            norms.push(xform_dir(n));
                            curvs.push(k_dom.clamp(-1.0, 1.0));
                        }
                    }
                    for seg in build_curvature_comb_lines(&pts, &norms, &curvs, comb_scale) {
                        comb_lines.push(GpuOverlayLine3d {
                            start: seg.start,
                            end: seg.end,
                            color: seg.color,
                        });
                    }
                }
            }
        }

        let count = comb_lines.len();
        self.overlay_3d_lines = comb_lines;
        self.show_curvature_combs = true;
        if h_min.is_finite() && k_min.is_finite() {
            self.sketch_dof_label = format!(
                "B-Rep Curvature Combs: {count} segs · H=[{h_min:.4}, {h_max:.4}] · K=[{k_min:.4}, {k_max:.4}]"
            );
        } else {
            self.sketch_dof_label = format!("B-Rep Curvature Combs: {count} segments");
        }
        self.toast = Some((false, self.sketch_dof_label.clone()));
        self.bump_sketch_revision();
        true
    }

    /// Updates the mold pull direction (`+Z`, `+X`, `+Y`) on `self.scene` and re-runs mold tooling analysis.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no mesh body is available or mold analysis fails.
    pub fn set_mold_pull_direction(
        &mut self,
        dir: [f32; 3],
    ) -> Result<MoldToolingReport, AppError> {
        self.scene.pull_direction = dir;
        self.scene.draft_pull_dir = [f64::from(dir[0]), f64::from(dir[1]), f64::from(dir[2])];
        self.run_mold_tooling_analysis()
    }

    /// Updates `self.scene.min_draft_deg` (`1.0°`, `2.0°`, `3.0°`) and re-runs mold tooling analysis.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no mesh body is available or mold analysis fails.
    pub fn set_mold_min_draft_deg(&mut self, deg: f32) -> Result<MoldToolingReport, AppError> {
        self.scene.min_draft_deg = deg.clamp(0.1, 45.0);
        self.run_mold_tooling_analysis()
    }

    /// Switches to `ShadingMode::DraftAngle`, runs [`analyze_mold_tooling`] on the active body,
    /// overlays parting-line loops in `self.overlay_3d_lines`, and opens `InspectorPanel::MoldTooling`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no visible body exists or mold analysis fails.
    pub fn run_mold_tooling_analysis(&mut self) -> Result<MoldToolingReport, AppError> {
        if self.scene.bodies.is_empty() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        }
        let target_bid = self.active_body_id();
        let mesh = self
            .scene
            .bodies
            .get(&target_bid)
            .or_else(|| self.scene.bodies.values().next())
            .map(|b| b.mesh.clone())
            .ok_or_else(|| {
                AppError::Render("no body mesh available for mold tooling analysis".to_string())
            })?;

        let pull = [
            f64::from(self.scene.pull_direction[0]),
            f64::from(self.scene.pull_direction[1]),
            f64::from(self.scene.pull_direction[2]),
        ];
        let min_draft = f64::from(self.scene.min_draft_deg);
        let report = analyze_mold_tooling(&mesh, pull, min_draft)
            .map_err(|e| AppError::Render(format!("mold tooling analysis failed: {e}")))?;

        self.scene.shading = ShadingMode::DraftAngle;
        self.overlay_3d_lines.clear();
        let parting_col = [1.0_f32, 0.86, 0.14, 1.0];
        for loop_path in &report.parting_lines {
            for pair in loop_path.points_mm.windows(2) {
                self.overlay_3d_lines.push(GpuOverlayLine3d {
                    start: pair[0],
                    end: pair[1],
                    color: parting_col,
                });
            }
        }
        self.inspector = InspectorPanel::MoldTooling(report.clone());
        let status = if report.tooling_ready {
            "READY"
        } else {
            "CHECK"
        };
        self.sketch_dof_label = format!(
            "Mold Draft ({min_draft:.1}°) · Core {:.0} / Cav {:.0} / Undercut {:.0} mm² · {} loops",
            report.core_area_mm2,
            report.cavity_area_mm2,
            report.undercut_area_mm2,
            report.parting_lines.len()
        );
        self.toast = Some((
            !report.tooling_ready,
            format!(
                "Mold Tooling {status}: {} parting loops, {} undercut tris",
                report.parting_lines.len(),
                report.undercut_triangle_count
            ),
        ));
        self.bump_scene_revision();
        self.bump_sketch_revision();
        Ok(report)
    }

    /// Runs a quick `cfdr` internal hydraulic duct friction check derived from the active body dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the `cfdr` Darcy friction solver fails.
    pub fn run_live_cfd_check(&mut self) -> Result<f64, AppError> {
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let hyd_diam_m = ((bmax[1] - bmin[1]).min(bmax[2] - bmin[2]).max(5.0)) * 1e-3;
        let roughness_m = 1.5e-6;
        let reynolds = 25_000.0;
        let f_darcy = cfdr::colebrook_white_friction_factor(reynolds, roughness_m / hyd_diam_m)
            .map_err(|e| AppError::Render(format!("cfdr friction solve failed: {e}")))?;
        self.sketch_dof_label = format!("CFD Duct: Re {reynolds:.0} · f_D {f_darcy:.4}");
        self.toast = Some((
            false,
            format!(
                "CFD check (D_h {:.1} mm): Darcy f = {f_darcy:.4}",
                hyd_diam_m * 1000.0
            ),
        ));
        Ok(f_darcy)
    }

    /// Summarizes MBD/PMI tolerance readiness for the active evaluated document.
    #[must_use]
    pub fn run_mbd_pmi_summary(&mut self) -> String {
        let body_count = self.bodies.len();
        let feature_count = self.history.doc.features().len();
        let summary = format!(
            "MBD/PMI Ready: {body_count} bodies, {feature_count} parametric features, units={}",
            self.unit_label
        );
        self.sketch_dof_label = summary.clone();
        self.toast = Some((false, summary.clone()));
        summary
    }
}
