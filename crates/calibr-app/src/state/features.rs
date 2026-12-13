//! `StudioState` feature-append actions.

use std::collections::BTreeMap;

use calibr::model::{BodyId, CstItem, CstPatch, FeatureDecl, FeatureId, PatchOp};

use super::{FeatureTreeRow, MakerShapeKind, StudioState};
use crate::error::AppError;

impl StudioState {
    /// Appends a Maker primitive shape feature to the CST document through [`CommandHistory`](crate::document::CommandHistory)
    /// and evaluates it into live B-Rep geometry.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or live B-Rep evaluation fails.
    pub fn append_maker_shape(&mut self, shape: MakerShapeKind) -> Result<FeatureId, AppError> {
        self.append_maker_shape_with_params(shape, shape.default_params())
    }

    /// Appends a parameterized Maker rectangular box primitive through [`CommandHistory`](crate::document::CommandHistory).
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or live B-Rep evaluation fails.
    pub fn append_maker_box_with(
        &mut self,
        width_mm: f64,
        depth_mm: f64,
        height_mm: f64,
    ) -> Result<FeatureId, AppError> {
        let mut params = BTreeMap::new();
        params.insert("role".to_string(), "solid".to_string());
        params.insert("width".to_string(), format!("{width_mm:.2} mm"));
        params.insert("depth".to_string(), format!("{depth_mm:.2} mm"));
        params.insert("height".to_string(), format!("{height_mm:.2} mm"));
        self.append_maker_shape_with_params(MakerShapeKind::Box, params)
    }

    fn append_maker_shape_with_params(
        &mut self,
        shape: MakerShapeKind,
        params: BTreeMap<String, String>,
    ) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let bid = self.next_body_id();
        let label = format!("{} {}", shape.label(), fid.0);
        let mut decl = FeatureDecl::new(fid, shape.cst_kind(), label.clone()).with_params(params);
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
        for row in &mut self.features {
            row.is_selected = false;
        }
        if let Some(row) = self.features.iter_mut().find(|r| r.id == fid.0) {
            row.is_selected = true;
        } else {
            self.features.push(FeatureTreeRow {
                id: fid.0,
                body_id: Some(bid.0),
                icon: shape.icon(),
                label: label.clone(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: true,
            });
        }
        self.selection_label = format!("Feature: {label}");
        self.toast = Some((false, format!("Added Maker shape: {label}")));
        Ok(fid)
    }

    /// Toggles the active body or selected Maker feature between Solid and Hole roles (`H`)
    /// and re-evaluates the live B-Rep document.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if recording the role change or re-evaluation fails.
    pub fn toggle_active_body_hole_role(&mut self) -> Result<bool, AppError> {
        let target_body_id = self.active_body_id().0;

        let is_now_hole = if self.hole_bodies.contains(&target_body_id) {
            self.hole_bodies.remove(&target_body_id);
            false
        } else {
            self.hole_bodies.insert(target_body_id);
            true
        };
        let role_str = if is_now_hole { "hole" } else { "solid" };

        let selected_fid = self
            .features
            .iter()
            .find(|f| f.is_selected)
            .map(|f| FeatureId(f.id))
            .filter(|fid| {
                self.history
                    .doc
                    .items()
                    .iter()
                    .any(|item| matches!(item, CstItem::Feature(f) if f.id == *fid))
            })
            .or_else(|| self.latest_feature_id_for_body(BodyId(target_body_id)));

        let Some(fid) = selected_fid else {
            self.toast = Some((
                false,
                format!("Body {target_body_id} role: {}", role_str.to_uppercase()),
            ));
            self.bump_scene_revision();
            return Ok(is_now_hole);
        };

        let patch = CstPatch::single(PatchOp::UpdateFeatureParam {
            feature_id: fid,
            key: "role".to_string(),
            value: Some(role_str.to_string()),
        });

        self.apply_cst_patch(patch, format!("Set Body {target_body_id} {role_str}"))?;
        if is_now_hole {
            self.hole_bodies.insert(target_body_id);
        } else {
            self.hole_bodies.remove(&target_body_id);
        }
        self.toast = Some((
            false,
            format!("Body {target_body_id} role: {}", role_str.to_uppercase()),
        ));
        Ok(is_now_hole)
    }

    /// Appends a parametric `boolean` feature (`"union"`, `"cut"`, or `"intersect"`) combining
    /// `target_body` and `tool_body` and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the operation mode is invalid, bodies match, or the CST patch / evaluation fails.
    pub fn append_boolean_feature(
        &mut self,
        op: &str,
        target_body: BodyId,
        tool_body: BodyId,
    ) -> Result<FeatureId, AppError> {
        let norm_op = match op.trim().to_ascii_lowercase().as_str() {
            "" | "union" | "add" | "fuse" => "union",
            "cut" | "difference" | "diff" | "subtract" => "cut",
            "intersect" | "intersection" | "common" => "intersect",
            other => {
                return Err(AppError::Cli(format!(
                    "unsupported boolean operation `{other}`"
                )));
            }
        };
        if target_body == tool_body {
            return Err(AppError::Cli(format!(
                "boolean `{norm_op}` requires two distinct bodies (got Body {})",
                target_body.0
            )));
        }
        let fid = self.next_feature_id();
        let op_title = match norm_op {
            "cut" => "Cut",
            "intersect" => "Intersect",
            _ => "Union",
        };
        let label = format!("Boolean {op_title} {}", fid.0);
        let mut deps = Vec::new();
        for body in [target_body, tool_body] {
            if let Some(dep_fid) = self.latest_feature_id_for_body(body)
                && !deps.contains(&dep_fid)
            {
                deps.push(dep_fid);
            }
        }
        let mut params = BTreeMap::new();
        params.insert("op".to_string(), norm_op.to_string());
        params.insert("target".to_string(), target_body.0.to_string());
        params.insert("tool".to_string(), tool_body.0.to_string());
        params.insert("consume_tool".to_string(), "true".to_string());
        let mut decl = FeatureDecl::new(fid, "boolean", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Boolean {op_title}"))?;
        self.scene.selection.selected_bodies.remove(&tool_body);
        for row in &mut self.features {
            row.is_selected = row.id == fid.0;
        }
        self.toast = Some((false, format!("Applied {label}")));
        Ok(fid)
    }

    /// Appends a Maker boolean `group` feature (`Ctrl+G`) through [`CommandHistory`](crate::document::CommandHistory) and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn group_maker_selection(&mut self) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let label = format!("Group {}", fid.0);
        let body_ids = self.doc_body_ids();
        let target_list = format!(
            "[{}]",
            body_ids
                .iter()
                .map(|b| b.0.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
        let deps: Vec<FeatureId> = self
            .history
            .doc
            .features()
            .into_iter()
            .map(|f| f.id)
            .collect();
        let mut params = BTreeMap::new();
        params.insert("target_bodies".to_string(), target_list);
        let mut decl = FeatureDecl::new(fid, "group", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = body_ids.first().copied();
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Group {label}"))?;
        for row in &mut self.features {
            row.is_selected = row.id == fid.0;
        }
        self.toast = Some((false, format!("Grouped selection: {label} (Ctrl+G)")));
        Ok(fid)
    }

    /// Appends a Maker `align` feature through [`CommandHistory`](crate::document::CommandHistory) and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn align_maker_selection(&mut self) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let label = format!("Align {}", fid.0);
        let body_ids = self.doc_body_ids();
        let bodies_list = format!(
            "[{}]",
            body_ids
                .iter()
                .map(|b| b.0.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
        let deps: Vec<FeatureId> = self
            .history
            .doc
            .features()
            .into_iter()
            .map(|f| f.id)
            .collect();
        let mut params = BTreeMap::new();
        params.insert("bodies".to_string(), bodies_list);
        params.insert("axis_x".to_string(), "center".to_string());
        params.insert("axis_y".to_string(), "center".to_string());
        let decl = FeatureDecl::new(fid, "align", label.clone())
            .with_deps(deps)
            .with_params(params);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Align {label}"))?;
        self.toast = Some((false, format!("Aligned selection: {label}")));
        Ok(fid)
    }

    /// Appends a Maker `drop_to_workplane` feature (`D`) through [`CommandHistory`](crate::document::CommandHistory) and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn drop_to_workplane(&mut self) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let label = format!("Drop Workplane {}", fid.0);
        let target_body = self.active_body_id();
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("plane_z".to_string(), "0 mm".to_string());
        let mut decl = FeatureDecl::new(fid, "drop_to_workplane", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Drop to workplane ({label})"))?;
        self.toast = Some((false, "Dropped active body to XY workplane (D)".to_string()));
        Ok(fid)
    }

    /// Appends a parametric `box` (boss or cut) extrusion feature to `self.history.doc` and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or B-Rep evaluation fails.
    pub fn append_extrude_feature(&mut self, cut: bool) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let target_body = self.active_body_id();
        let (bmin, bmax) = self
            .last_eval
            .as_ref()
            .and_then(|eval| eval.bodies.get(&target_body))
            .and_then(|body| body.solid.bounding_box().ok())
            .or_else(|| self.scene.bounding_box())
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));

        let mut best_face: Option<([f64; 3], f64)> = None;
        if let Some(eval) = &self.last_eval
            && let Some(body) = eval.bodies.get(&target_body)
        {
            let mut best_area = 0.0_f64;
            for face_id in body.solid.face_ids() {
                if let Ok(sig) = body.solid.face_signature(face_id)
                    && sig.kind == cadr::brep::SurfaceKind::Plane
                    && sig.normal[2] > 0.7
                    && sig.area > best_area
                {
                    best_area = sig.area;
                    best_face = Some((sig.centroid, sig.area));
                }
            }
        }

        let (cx, cy, face_z, sx, sy) = if let Some((centroid, area)) = best_face {
            let span = (area.sqrt() * 0.35).clamp(4.0, 20.0);
            let max_sx = ((bmax[0] - bmin[0]) * 0.45).max(4.0);
            let max_sy = ((bmax[1] - bmin[1]) * 0.45).max(4.0);
            (
                centroid[0],
                centroid[1],
                centroid[2],
                span.min(max_sx),
                span.min(max_sy),
            )
        } else {
            (
                0.5 * (bmin[0] + bmax[0]),
                0.5 * (bmin[1] + bmax[1]),
                bmax[2],
                ((bmax[0] - bmin[0]) * 0.35).clamp(8.0, 30.0),
                ((bmax[1] - bmin[1]) * 0.35).clamp(8.0, 24.0),
            )
        };
        let (z0, sz) = if cut {
            let cut_depth = ((bmax[2] - bmin[2]) * 0.6).clamp(4.0, 20.0);
            (face_z - cut_depth + 0.5, cut_depth)
        } else {
            let overlap = ((bmax[2] - bmin[2]) * 0.25).clamp(0.0, 0.1);
            (face_z - overlap, 10.0 + overlap)
        };

        let label = if cut {
            format!("Cut Extrude {}", fid.0)
        } else {
            format!("Boss Extrude {}", fid.0)
        };
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert(
            "origin".to_string(),
            format!(
                "[{:.2} mm, {:.2} mm, {:.2} mm]",
                cx - 0.5 * sx,
                cy - 0.5 * sy,
                z0
            ),
        );
        params.insert("width".to_string(), format!("{sx:.2} mm"));
        params.insert("depth".to_string(), format!("{sy:.2} mm"));
        params.insert("height".to_string(), format!("{sz:.2} mm"));
        if cut {
            params.insert("cut".to_string(), "true".to_string());
        }
        let mut decl = FeatureDecl::new(fid, "box", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Added {label}")));
        Ok(fid)
    }

    /// Appends a through-`hole` feature centered on the active body's top face and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or B-Rep evaluation fails.
    pub fn append_hole_feature(&mut self, diameter_mm: f64) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let target_body = self.active_body_id();
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let cx = 0.5 * (bmin[0] + bmax[0]);
        let cy = 0.5 * (bmin[1] + bmax[1]);
        let top_z = bmax[2];
        let label = format!("Hole D{diameter_mm:.0} #{}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("diameter".to_string(), format!("{diameter_mm:.2} mm"));
        params.insert("depth".to_string(), "through".to_string());
        params.insert(
            "entry_point".to_string(),
            format!("[{cx:.2} mm, {cy:.2} mm, {top_z:.2} mm]"),
        );
        params.insert("direction".to_string(), "[0, 0, -1]".to_string());
        let mut decl = FeatureDecl::new(fid, "hole", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Added {label}")));
        Ok(fid)
    }

    /// Appends a `fillet` feature on the active body and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or B-Rep evaluation fails.
    pub fn append_fillet_feature(&mut self, radius_mm: f64) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let target_body = self.active_body_id();
        let label = format!("Fillet R{radius_mm:.1} #{}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("radius".to_string(), format!("{radius_mm:.2} mm"));
        params.insert("edges".to_string(), "sharp".to_string());
        let mut decl = FeatureDecl::new(fid, "fillet", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Added {label}")));
        Ok(fid)
    }

    /// Appends a `chamfer` feature on the active body and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or B-Rep evaluation fails.
    pub fn append_chamfer_feature(&mut self, distance_mm: f64) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let target_body = self.active_body_id();
        let label = format!("Chamfer C{distance_mm:.1} #{}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("distance".to_string(), format!("{distance_mm:.2} mm"));
        params.insert("edges".to_string(), "sharp".to_string());
        let mut decl = FeatureDecl::new(fid, "chamfer", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Added {label}")));
        Ok(fid)
    }

    // -------------------------------------------------------------------------
    // Part Workspace Actions (Revolve, Shell, Pattern, Mirror, Direct Edit)
    // -------------------------------------------------------------------------

    /// Appends a parametric `cylinder` (revolved solid) feature and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn append_revolve_feature(&mut self) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let bid = self.next_body_id();
        let label = format!("Revolve {}", fid.0);
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let mut params = BTreeMap::new();
        params.insert(
            "plane_origin".to_string(),
            format!(
                "[{:.2} mm, {:.2} mm, {:.2} mm]",
                bmax[0] + 15.0,
                0.5 * (bmin[1] + bmax[1]),
                bmin[2]
            ),
        );
        params.insert("center".to_string(), "[0 mm, 0 mm]".to_string());
        params.insert("radius".to_string(), "12 mm".to_string());
        params.insert("height".to_string(), "24 mm".to_string());
        let mut decl = FeatureDecl::new(fid, "cylinder", label.clone()).with_params(params);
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
        self.toast = Some((false, format!("Added {label}")));
        Ok(fid)
    }

    /// Appends a `shell` hollowing feature on the active body and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn append_shell_feature(&mut self, thickness_mm: f64) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let target_body = self.active_body_id();
        let label = format!("Shell {thickness_mm:.1}mm #{}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let (bmin, bmax) = self
            .body_bounding_box(target_body)
            .or_else(|| self.scene.bounding_box())
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let cx = 0.5 * (bmin[0] + bmax[0]);
        let cy = 0.5 * (bmin[1] + bmax[1]);
        let top_z = bmax[2];
        let mut params = BTreeMap::new();
        params.insert("thickness".to_string(), format!("{thickness_mm:.2} mm"));
        params.insert(
            "open_faces".to_string(),
            format!("near:[{cx:.2} mm, {cy:.2} mm, {top_z:.2} mm]"),
        );
        params.insert("face_tol".to_string(), "1.0 mm".to_string());
        let mut decl = FeatureDecl::new(fid, "shell", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Added {label}")));
        Ok(fid)
    }

    /// Appends a `linear_pattern` feature duplicating the active body along `+X` and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn append_linear_pattern_feature(&mut self) -> Result<FeatureId, AppError> {
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let spacing = ((bmax[0] - bmin[0]) + 12.0).max(24.0);
        self.append_linear_pattern_feature_with(2, spacing, [1.0, 0.0, 0.0])
    }

    /// Appends a parameterized `linear_pattern` feature along `direction` and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn append_linear_pattern_feature_with(
        &mut self,
        count: usize,
        spacing_mm: f64,
        direction: [f64; 3],
    ) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let target_body = self.active_body_id();
        let spacing = spacing_mm.max(0.1);
        let inst_count = count.clamp(2, 64);
        let label = format!("Linear Pattern {}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert(
            "direction".to_string(),
            format!(
                "[{:.3}, {:.3}, {:.3}]",
                direction[0], direction[1], direction[2]
            ),
        );
        params.insert("count".to_string(), inst_count.to_string());
        params.insert("spacing".to_string(), format!("{spacing:.1} mm"));
        let mut decl = FeatureDecl::new(fid, "linear_pattern", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Added {label}")));
        Ok(fid)
    }

    /// Appends a `mirror` feature across the YZ plane and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn append_mirror_feature(&mut self) -> Result<FeatureId, AppError> {
        self.append_mirror_feature_on("yz")
    }

    /// Appends a `mirror` feature across `plane` (`"xy"`, `"xz"`, or `"yz"`) and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn append_mirror_feature_on(&mut self, plane: &str) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let target_body = self.active_body_id();
        let label = format!("Mirror {}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let norm_plane = match plane.trim().to_ascii_lowercase().as_str() {
            "xy" => "xy",
            "xz" => "xz",
            _ => "yz",
        };
        let mut params = BTreeMap::new();
        params.insert("plane".to_string(), norm_plane.to_string());
        let mut decl = FeatureDecl::new(fid, "mirror", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Added {label}")));
        Ok(fid)
    }

    /// Appends a parametric `draft` feature tapering side faces by `angle_deg` degrees.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if patching or B-Rep evaluation fails.
    pub fn append_draft_feature(&mut self, angle_deg: f64) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let target_body = self.active_body_id();
        let label = format!("Draft {angle_deg:.1}° #{}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("angle_deg".to_string(), format!("{angle_deg:.2}"));
        params.insert("pull_direction".to_string(), "[0, 0, 1]".to_string());
        let mut decl = FeatureDecl::new(fid, "draft", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Added {label}")));
        Ok(fid)
    }
}
