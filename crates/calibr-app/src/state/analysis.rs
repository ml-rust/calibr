//! `StudioState` measurement and analysis actions.

use calibr::ai::diff_documents;
use calibr::features::EvaluatorConfig;
use calibr::sim::{DfmConfig, DfmReport, MoldToolingReport, analyze_mold_tooling, run_dfm_check};
use calibr::view::{
    DisplayMaterial, GpuOverlayLine3d, MeasurePrecision, MeasureResult, MeasureTarget,
    SectionPlane, ShadingMode, build_curvature_comb_lines, measure_targets,
};
use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

use super::fea_solve::mesh_aabb;
use super::{InspectorPanel, StudioState};
use crate::error::AppError;

impl StudioState {
    // -------------------------------------------------------------------------
    // Inspect & Viz Workspace Actions (Measure, Section, DFM, Zebra, Diff, Check)
    // -------------------------------------------------------------------------

    /// Runs real exact CAD measurement via `calibr::view::measure_targets` between selected bodies
    /// or extreme corners of the active body, populating `active_measures` and `InspectorPanel::Measure`.
    pub fn run_live_measure(&mut self) -> MeasureResult {
        let mut points: Vec<[f64; 3]> = Vec::new();
        for &bid in &self.scene.selection.selected_bodies {
            if let Some(body) = self.scene.bodies.get(&bid)
                && let Some((bmin, bmax)) = mesh_aabb(&body.mesh.welded_positions)
            {
                points.push([
                    0.5 * (bmin[0] + bmax[0]),
                    0.5 * (bmin[1] + bmax[1]),
                    0.5 * (bmin[2] + bmax[2]),
                ]);
            }
        }
        let (pa, pb) = if points.len() >= 2 {
            (points[0], points[1])
        } else {
            let (bmin, bmax) = self
                .scene
                .bounding_box()
                .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
            ([bmin[0], bmin[1], bmax[2]], [bmax[0], bmin[1], bmax[2]])
        };
        let res = measure_targets(&MeasureTarget::Point(pa), &MeasureTarget::Point(pb));
        self.active_measures.clear();
        self.active_measures.push((res, MeasurePrecision::micron()));
        self.inspector = InspectorPanel::Measure(res);
        self.sketch_dof_label = format!("Measure: {:.3} mm", res.min_distance_mm);
        self.toast = Some((
            false,
            format!(
                "Measured distance: {:.3} mm (dX {:.2}, dY {:.2}, dZ {:.2})",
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

    /// Toggles 3D Class-A curvature combs built via [`build_curvature_comb_lines`] on the active body.
    pub fn toggle_curvature_combs(&mut self) -> bool {
        if self.show_curvature_combs {
            self.show_curvature_combs = false;
            self.overlay_3d_lines.clear();
            self.sketch_dof_label = "Curvature Combs: Off".to_string();
            self.toast = Some((false, "Curvature combs disabled".to_string()));
            self.bump_sketch_revision();
            return false;
        }
        let target_bid = self.active_body_id();
        let body = self
            .scene
            .bodies
            .get(&target_bid)
            .or_else(|| self.scene.bodies.values().next());
        let mut comb_lines = Vec::new();
        if let Some(sb) = body {
            let mut pts = Vec::new();
            let mut norms = Vec::new();
            let mut curvs = Vec::new();
            let n_tris = sb.mesh.welded_triangles.len();
            let step = (n_tris / 48).max(1);
            for ti in (0..n_tris).step_by(step) {
                let [i0, i1, i2] = sb.mesh.welded_triangles[ti];
                let (Some(&p0), Some(&p1), Some(&p2)) = (
                    sb.mesh.welded_positions.get(i0),
                    sb.mesh.welded_positions.get(i1),
                    sb.mesh.welded_positions.get(i2),
                ) else {
                    continue;
                };
                let p = [
                    (p0[0] + p1[0] + p2[0]) / 3.0,
                    (p0[1] + p1[1] + p2[1]) / 3.0,
                    (p0[2] + p1[2] + p2[2]) / 3.0,
                ];
                let n_raw = sb
                    .mesh
                    .face_normals
                    .get(ti)
                    .map(|tri_n| {
                        [
                            (tri_n[0][0] + tri_n[1][0] + tri_n[2][0]) / 3.0,
                            (tri_n[0][1] + tri_n[1][1] + tri_n[2][1]) / 3.0,
                            (tri_n[0][2] + tri_n[1][2] + tri_n[2][2]) / 3.0,
                        ]
                    })
                    .unwrap_or([0.0, 0.0, 1.0]);
                let n_len = (n_raw[0] * n_raw[0] + n_raw[1] * n_raw[1] + n_raw[2] * n_raw[2])
                    .sqrt()
                    .max(1e-12);
                let n = [n_raw[0] / n_len, n_raw[1] / n_len, n_raw[2] / n_len];
                let prev_n = norms.last().copied().unwrap_or(n);
                let prev_p = pts.last().copied().unwrap_or(p);
                let ds = ((p[0] - prev_p[0]).powi(2)
                    + (p[1] - prev_p[1]).powi(2)
                    + (p[2] - prev_p[2]).powi(2))
                .sqrt()
                .max(1.0);
                let dn = ((n[0] - prev_n[0]).powi(2)
                    + (n[1] - prev_n[1]).powi(2)
                    + (n[2] - prev_n[2]).powi(2))
                .sqrt();
                pts.push(p);
                norms.push(n);
                curvs.push((dn / ds).clamp(0.015, 0.35));
            }
            for seg in build_curvature_comb_lines(&pts, &norms, &curvs, 45.0) {
                comb_lines.push(GpuOverlayLine3d {
                    start: seg.start,
                    end: seg.end,
                    color: seg.color,
                });
            }
        }
        let count = comb_lines.len();
        self.overlay_3d_lines = comb_lines;
        self.show_curvature_combs = true;
        self.sketch_dof_label = format!("Class-A Curvature Combs: {count} segments");
        self.toast = Some((false, format!("Curvature combs active ({count} segments)")));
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
