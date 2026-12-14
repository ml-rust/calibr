//! `StudioState` sheet-metal actions.

use std::collections::BTreeMap;
use std::path::Path;

use cadr::hlr::HlrConfig;
use calibr::draw::{
    DrawingSheet, HlrFilter, PartMetadata as DrawPartMetadata, ProjectionStandard, SheetSize,
    ViewSpec, export_sheet_dxf, project_view,
};
use calibr::features::{BendDirection, FlatPattern};
use calibr::model::{BodyId, CstPatch, FeatureDecl, FeatureId, PatchOp};
use calibr::view::GpuOverlayLine3d;

use super::{InspectorPanel, StudioState};
use crate::error::AppError;

fn normalize_allowance_key(model: &str) -> &'static str {
    match model.trim().to_ascii_lowercase().as_str() {
        "din6935" | "din_6935" | "din 6935" => "din6935",
        "v_die" | "vdie" | "table" | "bend_table" | "bendtable" | "bend table"
        | "bend table (v-die)" | "standard_v_die" => "v_die",
        _ => "k_factor",
    }
}

fn normalize_sheet_direction(direction: &str) -> &'static str {
    if direction.trim().eq_ignore_ascii_case("down") {
        "down"
    } else {
        "up"
    }
}

fn normalize_sheet_relief(relief: &str) -> &'static str {
    match relief.trim().to_ascii_lowercase().as_str() {
        "mitered" => "mitered",
        "round" | "round_corner" | "roundcorner" => "round_corner",
        "obround" => "obround",
        "rectangular" | "rect" => "rectangular",
        _ => "tear",
    }
}

fn normalize_sheet_edge(edge: &str) -> &'static str {
    match edge.trim().to_ascii_lowercase().as_str() {
        "left" | "-x" => "left",
        "front" | "-y" => "front",
        "back" | "+y" => "back",
        _ => "right",
    }
}

impl StudioState {
    // -------------------------------------------------------------------------
    // SheetMetal Workspace Actions
    // -------------------------------------------------------------------------

    /// Resolves a picked 3D edge midpoint on `body_id` to the closest sheet-metal perimeter edge
    /// (`"left"`, `"right"`, `"front"`, or `"back"`).
    #[must_use]
    pub fn resolve_sheet_edge_from_point(
        &self,
        body_id: BodyId,
        point_mm: [f64; 3],
    ) -> &'static str {
        let Some((bmin, bmax)) = self.body_bounding_box(body_id) else {
            return "right";
        };
        let candidates = [
            ("left", (point_mm[0] - bmin[0]).abs()),
            ("right", (bmax[0] - point_mm[0]).abs()),
            ("front", (point_mm[1] - bmin[1]).abs()),
            ("back", (bmax[1] - point_mm[1]).abs()),
        ];
        candidates
            .into_iter()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map_or("right", |(name, _)| name)
    }

    fn resolve_sheet_target_body(&self, requested: Option<BodyId>) -> Result<BodyId, AppError> {
        if let Some(bid) = requested {
            let has_sheet = self.history.doc.features().iter().any(|f| {
                f.body == Some(bid)
                    && (f.kind.eq_ignore_ascii_case("sheet_base_flange")
                        || f.kind.eq_ignore_ascii_case("sheet_contour_flange")
                        || f.kind.eq_ignore_ascii_case("contour_flange"))
            });
            if has_sheet {
                return Ok(bid);
            }
        }
        self.history
            .doc
            .features()
            .iter()
            .rev()
            .find(|f| {
                f.kind.eq_ignore_ascii_case("sheet_base_flange")
                    || f.kind.eq_ignore_ascii_case("sheet_contour_flange")
                    || f.kind.eq_ignore_ascii_case("contour_flange")
            })
            .and_then(|f| f.body)
            .ok_or_else(|| {
                AppError::Cli(
                    "create a sheet-metal base flange or contour flange first".to_string(),
                )
            })
    }

    /// Appends a real `sheet_base_flange` CST feature and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn sheet_base_flange(&mut self) -> Result<FeatureId, AppError> {
        self.sheet_base_flange_with(100.0, 60.0, 2.0, 0.44)
    }

    /// Appends a parameterized `sheet_base_flange` CST feature using `KFactor` and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn sheet_base_flange_with(
        &mut self,
        width_mm: f64,
        depth_mm: f64,
        thickness_mm: f64,
        k_factor: f64,
    ) -> Result<FeatureId, AppError> {
        self.sheet_base_flange_with_model(width_mm, depth_mm, thickness_mm, "k_factor", k_factor)
    }

    /// Appends a parameterized `sheet_base_flange` CST feature with explicit `BendAllowanceModel`
    /// (`"k_factor"`, `"din6935"`, or `"v_die"`) and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn sheet_base_flange_with_model(
        &mut self,
        width_mm: f64,
        depth_mm: f64,
        thickness_mm: f64,
        allowance_model: &str,
        k_factor: f64,
    ) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let bid = self.next_body_id();
        let label = format!("Base Flange {}", fid.0);
        let model_key = normalize_allowance_key(allowance_model);
        let mut params = BTreeMap::new();
        params.insert("width".to_string(), format!("{width_mm:.2} mm"));
        params.insert("depth".to_string(), format!("{depth_mm:.2} mm"));
        params.insert("thickness".to_string(), format!("{thickness_mm:.2} mm"));
        params.insert("allowance".to_string(), model_key.to_string());
        if model_key == "k_factor" {
            params.insert("k_factor".to_string(), format!("{k_factor:.3}"));
        }
        let mut decl =
            FeatureDecl::new(fid, "sheet_base_flange", label.clone()).with_params(params);
        decl.body = Some(bid);
        let patch = CstPatch::new(vec![
            PatchOp::UpsertBody {
                id: bid,
                name: label.clone(),
            },
            PatchOp::InsertFeature {
                before: self.insert_before_feature(),
                feature: Box::new(decl),
            },
        ]);
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((
            false,
            format!(
                "Added {label} ({width_mm:.0}×{depth_mm:.0}×{thickness_mm:.1} mm · {model_key})"
            ),
        ));
        Ok(fid)
    }

    /// Appends a real `sheet_edge_flange` CST feature on the active sheet-metal body.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no sheet-metal body exists or evaluation fails.
    pub fn sheet_edge_flange(&mut self) -> Result<FeatureId, AppError> {
        self.sheet_edge_flange_with("right", 25.0, 90.0, 2.0)
    }

    /// Appends a parameterized `sheet_edge_flange` CST feature and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no sheet-metal body exists or evaluation fails.
    pub fn sheet_edge_flange_with(
        &mut self,
        edge: &str,
        length_mm: f64,
        angle_deg: f64,
        radius_mm: f64,
    ) -> Result<FeatureId, AppError> {
        self.sheet_edge_flange_full(None, edge, length_mm, angle_deg, radius_mm, "up", "tear")
    }

    /// Appends a full `sheet_edge_flange` CST feature with direction and corner/miter relief.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no sheet-metal body exists or evaluation fails.
    #[allow(clippy::too_many_arguments)]
    pub fn sheet_edge_flange_full(
        &mut self,
        target_body: Option<BodyId>,
        edge: &str,
        length_mm: f64,
        angle_deg: f64,
        radius_mm: f64,
        direction: &str,
        relief: &str,
    ) -> Result<FeatureId, AppError> {
        let target_body = self.resolve_sheet_target_body(target_body)?;
        let fid = self.next_feature_id();
        let label = format!("Edge Flange {}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("edge".to_string(), normalize_sheet_edge(edge).to_string());
        params.insert("length".to_string(), format!("{length_mm:.2} mm"));
        params.insert("angle".to_string(), format!("{angle_deg:.2} deg"));
        params.insert("radius".to_string(), format!("{radius_mm:.2} mm"));
        params.insert(
            "direction".to_string(),
            normalize_sheet_direction(direction).to_string(),
        );
        params.insert(
            "relief".to_string(),
            normalize_sheet_relief(relief).to_string(),
        );
        let mut decl = FeatureDecl::new(fid, "sheet_edge_flange", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((
            false,
            format!("Added {label} ({length_mm:.0} mm @ {angle_deg:.0}°)"),
        ));
        Ok(fid)
    }

    /// Appends a `sheet_hem` CST feature (`Closed` or `Teardrop`) onto a sheet-metal edge.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no sheet-metal body exists or evaluation fails.
    #[allow(clippy::too_many_arguments)]
    pub fn sheet_hem_with(
        &mut self,
        target_body: Option<BodyId>,
        edge: &str,
        length_mm: f64,
        radius_mm: f64,
        direction: &str,
        hem_kind: &str,
        gap_mm: f64,
    ) -> Result<FeatureId, AppError> {
        let target_body = self.resolve_sheet_target_body(target_body)?;
        let fid = self.next_feature_id();
        let label = format!("Sheet Hem {}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("edge".to_string(), normalize_sheet_edge(edge).to_string());
        params.insert("length".to_string(), format!("{length_mm:.2} mm"));
        params.insert("radius".to_string(), format!("{radius_mm:.2} mm"));
        params.insert(
            "direction".to_string(),
            normalize_sheet_direction(direction).to_string(),
        );
        if hem_kind.trim().eq_ignore_ascii_case("teardrop") {
            params.insert("kind".to_string(), "teardrop".to_string());
            params.insert("gap".to_string(), format!("{gap_mm:.2} mm"));
        } else {
            params.insert("kind".to_string(), "closed".to_string());
        }
        let mut decl = FeatureDecl::new(fid, "sheet_hem", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Added {label} ({length_mm:.1} mm)")));
        Ok(fid)
    }

    /// Appends a `sheet_jog` CST feature onto a sheet-metal edge.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no sheet-metal body exists or evaluation fails.
    #[allow(clippy::too_many_arguments)]
    pub fn sheet_jog_with(
        &mut self,
        target_body: Option<BodyId>,
        edge: &str,
        offset_mm: f64,
        run_mm: f64,
        angle_deg: f64,
        radius_mm: f64,
        direction: &str,
    ) -> Result<FeatureId, AppError> {
        let target_body = self.resolve_sheet_target_body(target_body)?;
        let fid = self.next_feature_id();
        let label = format!("Sheet Jog {}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("edge".to_string(), normalize_sheet_edge(edge).to_string());
        params.insert("offset".to_string(), format!("{offset_mm:.2} mm"));
        params.insert("run".to_string(), format!("{run_mm:.2} mm"));
        params.insert("angle".to_string(), format!("{angle_deg:.2} deg"));
        params.insert("radius".to_string(), format!("{radius_mm:.2} mm"));
        params.insert(
            "direction".to_string(),
            normalize_sheet_direction(direction).to_string(),
        );
        let mut decl = FeatureDecl::new(fid, "sheet_jog", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((
            false,
            format!("Added {label} (offset {offset_mm:.1} mm, run {run_mm:.1} mm)"),
        ));
        Ok(fid)
    }

    /// Appends a `sheet_contour_flange` (`sheet_metal::v2::ContourFlangeSpec`) CST feature
    /// from a named 2D sketch profile and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if patching or evaluation fails.
    pub fn sheet_contour_flange_with(
        &mut self,
        profile_sketch: &str,
        extrude_width_mm: f64,
        thickness_mm: f64,
        inner_radius_mm: f64,
        allowance_model: &str,
        k_factor: f64,
    ) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let bid = self.next_body_id();
        let label = format!("Contour Flange {}", fid.0);
        let model_key = normalize_allowance_key(allowance_model);
        let mut params = BTreeMap::new();
        params.insert("profile_sketch".to_string(), profile_sketch.to_string());
        params.insert("width".to_string(), format!("{extrude_width_mm:.2} mm"));
        params.insert("thickness".to_string(), format!("{thickness_mm:.2} mm"));
        params.insert("radius".to_string(), format!("{inner_radius_mm:.2} mm"));
        params.insert("allowance".to_string(), model_key.to_string());
        if model_key == "k_factor" {
            params.insert("k_factor".to_string(), format!("{k_factor:.3}"));
        }
        let mut decl =
            FeatureDecl::new(fid, "sheet_contour_flange", label.clone()).with_params(params);
        decl.body = Some(bid);
        let patch = CstPatch::new(vec![
            PatchOp::UpsertBody {
                id: bid,
                name: label.clone(),
            },
            PatchOp::InsertFeature {
                before: self.insert_before_feature(),
                feature: Box::new(decl),
            },
        ]);
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((
            false,
            format!("Added {label} ({extrude_width_mm:.0}×{thickness_mm:.1} mm · {model_key})"),
        ));
        Ok(fid)
    }

    /// Returns the real evaluated flat pattern from `PartEvaluation.flat_patterns` for the active
    /// sheet-metal body and populates 3D bend-line overlays.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no sheet-metal body has an evaluated flat pattern.
    pub fn sheet_unfold_flat_pattern(&mut self) -> Result<FlatPattern, AppError> {
        self.sheet_unfold_flat_pattern_with(None, true)
    }

    /// Returns the evaluated [`FlatPattern`] for `target_body` (or active sheet-metal body) and
    /// optionally populates `self.overlay_3d_lines` with 3D cylindrical bend-line centerlines.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if evaluation or unfolding fails.
    pub fn sheet_unfold_flat_pattern_with(
        &mut self,
        target_body: Option<BodyId>,
        show_bend_lines: bool,
    ) -> Result<FlatPattern, AppError> {
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        }
        let eval = self
            .last_eval
            .as_ref()
            .ok_or_else(|| AppError::Render("no evaluated sheet-metal document".to_string()))?;
        let target_bid = target_body.unwrap_or_else(|| self.active_body_id());
        let (resolved_bid, flat) = eval
            .flat_patterns
            .get(&target_bid)
            .map(|fp| (target_bid, fp.clone()))
            .or_else(|| {
                eval.flat_patterns
                    .iter()
                    .next()
                    .map(|(&bid, fp)| (bid, fp.clone()))
            })
            .ok_or_else(|| {
                AppError::Render("no evaluated sheet-metal flat pattern found".to_string())
            })?;

        self.overlay_3d_lines.clear();
        if show_bend_lines {
            let mut bend_lines_3d = Vec::new();
            if let Some(body_state) = eval.bodies.get(&resolved_bid) {
                let mut seen_axes: Vec<[f64; 3]> = Vec::new();
                for fid in body_state.solid.face_ids() {
                    if let Ok(cyl) = body_state.solid.face_cylinder_info(fid) {
                        let mid_s = 0.5 * (cyl.s_min + cyl.s_max);
                        let mid = [
                            cyl.origin[0] + mid_s * cyl.axis[0],
                            cyl.origin[1] + mid_s * cyl.axis[1],
                            cyl.origin[2] + mid_s * cyl.axis[2],
                        ];
                        let dup = seen_axes.iter().any(|prev| {
                            let dx = prev[0] - mid[0];
                            let dy = prev[1] - mid[1];
                            let dz = prev[2] - mid[2];
                            (dx * dx + dy * dy + dz * dz).sqrt() < 1e-3
                        });
                        if dup {
                            continue;
                        }
                        seen_axes.push(mid);
                        let p0 = [
                            cyl.origin[0] + cyl.s_min * cyl.axis[0],
                            cyl.origin[1] + cyl.s_min * cyl.axis[1],
                            cyl.origin[2] + cyl.s_min * cyl.axis[2],
                        ];
                        let p1 = [
                            cyl.origin[0] + cyl.s_max * cyl.axis[0],
                            cyl.origin[1] + cyl.s_max * cyl.axis[1],
                            cyl.origin[2] + cyl.s_max * cyl.axis[2],
                        ];
                        let color = if cyl.is_exterior_boss {
                            [0.18_f32, 0.58, 0.98, 0.95]
                        } else {
                            [0.98_f32, 0.62, 0.16, 0.95]
                        };
                        bend_lines_3d.push(GpuOverlayLine3d {
                            start: p0,
                            end: p1,
                            color,
                        });
                    }
                }
            }
            if bend_lines_3d.is_empty() {
                for bl in &flat.bend_lines {
                    let color = if bl.direction == BendDirection::Up {
                        [0.18_f32, 0.58, 0.98, 0.95]
                    } else {
                        [0.98_f32, 0.62, 0.16, 0.95]
                    };
                    bend_lines_3d.push(GpuOverlayLine3d {
                        start: [bl.start[0], bl.start[1], 0.0],
                        end: [bl.end[0], bl.end[1], 0.0],
                        color,
                    });
                }
            }
            self.overlay_3d_lines = bend_lines_3d;
        }

        let [fw, fh] = flat.bounding_rect_mm;
        let n_bends = flat.bend_lines.len();
        let avg_k = if n_bends > 0 {
            flat.bend_lines.iter().map(|b| b.k_factor).sum::<f64>() / (n_bends as f64)
        } else {
            0.0
        };
        self.inspector = InspectorPanel::FeatureEdit {
            title: "Sheet Metal Flat Pattern".to_string(),
            fields: vec![
                ("Flat Width".to_string(), format!("{fw:.2} mm")),
                ("Flat Height".to_string(), format!("{fh:.2} mm")),
                ("Bend Lines".to_string(), format!("{n_bends}")),
                (
                    "Cut Length".to_string(),
                    format!("{:.2} mm", flat.total_cut_length_mm),
                ),
                ("Effective K".to_string(), format!("{avg_k:.3}")),
            ],
            mode_chips: vec![
                ("Evaluated".to_string(), true),
                ("3D Bend Overlay".to_string(), show_bend_lines),
            ],
        };
        self.sketch_dof_label = format!("Flat Blank: {fw:.1}×{fh:.1} mm · {n_bends} bends");
        self.toast = Some((
            false,
            format!("Unfolded flat pattern: {fw:.2} × {fh:.2} mm ({n_bends} bends)"),
        ));
        self.bump_sketch_revision();
        Ok(flat)
    }

    /// Exports the active evaluated sheet-metal [`FlatPattern`] (including `BEND_UP` / `BEND_DOWN`
    /// layers and true-arc holes/reliefs) to an AC1015 ASCII DXF file at `path`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no flat pattern exists or DXF export/writing fails.
    pub fn sheet_export_flat_pattern_dxf(&mut self, path: &Path) -> Result<usize, AppError> {
        let flat = self.sheet_unfold_flat_pattern_with(None, true)?;
        let dxf_text = build_flat_pattern_dxf_string(&flat, &self.doc_title)?;
        let bytes = dxf_text.into_bytes();
        std::fs::write(path, &bytes)?;
        self.toast = Some((
            false,
            format!(
                "Exported flat-pattern DXF ({} B, {} bends) → {}",
                bytes.len(),
                flat.bend_lines.len(),
                path.display()
            ),
        ));
        Ok(bytes.len())
    }
}

/// Serializes `flat` into an AC1015 ASCII DXF document with `VISIBLE`, `BEND_UP`, and `BEND_DOWN` layers.
///
/// # Errors
///
/// Returns [`AppError`] if flat-pattern projection or DXF serialization fails.
pub fn build_flat_pattern_dxf_string(
    flat: &FlatPattern,
    part_title: &str,
) -> Result<String, AppError> {
    let bend_lines: Vec<([f64; 2], [f64; 2], bool, String)> = flat
        .bend_lines
        .iter()
        .map(|bl| {
            let dir_str = if bl.direction == BendDirection::Up {
                "UP"
            } else {
                "DN"
            };
            (
                bl.start,
                bl.end,
                bl.direction == BendDirection::Up,
                format!("{dir_str} R{:.1} {:.0}°", bl.inner_radius_mm, bl.angle_deg),
            )
        })
        .collect();
    let dummy_model = cadr::brep::BrepModel::new();
    let view = project_view(
        1,
        "FLAT PATTERN",
        &dummy_model,
        &[],
        ViewSpec::FlatPattern {
            profile: flat.profile.clone(),
            bend_lines,
        },
        &HlrFilter::default(),
        [40.0, 40.0],
        1.0,
        &HlrConfig::default(),
    )
    .map_err(|e| AppError::Render(format!("flat-pattern view projection failed: {e}")))?;

    let mut sheet = DrawingSheet::new(
        SheetSize::A3,
        ProjectionStandard::AsmeThirdAngle,
        DrawPartMetadata {
            title: part_title.to_string(),
            ..DrawPartMetadata::default()
        },
    );
    sheet.add_view(view);
    export_sheet_dxf(&sheet)
        .map_err(|e| AppError::Render(format!("flat-pattern DXF export failed: {e}")))
}

#[cfg(test)]
mod tests {
    use super::normalize_allowance_key;

    #[test]
    fn normalize_allowance_key_maps_bend_table_variants() {
        assert_eq!(normalize_allowance_key("BendTable"), "v_die");
        assert_eq!(normalize_allowance_key("bend_table"), "v_die");
        assert_eq!(normalize_allowance_key("Bend Table (V-Die)"), "v_die");
        assert_eq!(normalize_allowance_key("v_die"), "v_die");
        assert_eq!(normalize_allowance_key("DIN6935"), "din6935");
        assert_eq!(normalize_allowance_key("KFactor"), "k_factor");
    }
}
