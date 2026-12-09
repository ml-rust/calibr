//! `StudioState` 2D drafting and drawing-sheet actions.

use super::StudioState;
use crate::components::icons::CadIcon;
use crate::document::build_drawing_sheet_render_from_eval;
use crate::error::AppError;

impl StudioState {
    /// Parses and executes a 2D drafting or 3D studio command string (`LINE`, `CIRCLE`, `ARC`,
    /// `RECT`, `OFFSET`, `TRIM`, `LAYER`, `BLOCK`, `XREF`, `DIM`, `EXTRUDE`, `HOLE`, `FILLET`,
    /// `CHAMFER`, `ZOOM`, `FIT`, `UNDO`, `REDO`, `FEA`), mutating live sketch or CST state.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `raw` is empty, unrecognized, or the underlying action fails.
    pub fn dispatch_drafting_command(&mut self, raw: &str) -> Result<String, AppError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(AppError::Cli("empty command".to_string()));
        }
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let head = parts.next().unwrap_or_default().to_ascii_uppercase();
        let arg = parts
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let arg_f64 = arg
            .as_deref()
            .and_then(|s| self.eval_inline_length_mm(s).ok())
            .filter(|v| v.is_finite() && *v > 0.0);

        let (canonical, icon) = match head.as_str() {
            "LINE" | "L" => {
                let len = arg_f64.unwrap_or(30.0);
                self.sketch_add_line(len)?;
                ("LINE", CadIcon::Line)
            }
            "CIRCLE" | "C" => {
                let radius = arg_f64.unwrap_or(12.0);
                self.sketch_add_circle(radius)?;
                ("CIRCLE", CadIcon::Circle)
            }
            "ARC" | "A" => {
                let radius = arg_f64.unwrap_or(14.0);
                self.sketch_add_arc(radius)?;
                ("ARC", CadIcon::Arc)
            }
            "RECT" | "REC" => {
                let side = arg_f64.unwrap_or(24.0);
                self.sketch_add_rect(side, side * 0.75)?;
                ("RECT", CadIcon::Rectangle)
            }
            "OFFSET" | "O" => {
                let dist = arg_f64.unwrap_or(4.0);
                self.sketch_offset(dist)?;
                ("OFFSET", CadIcon::Offset2d)
            }
            "TRIM" | "TR" => {
                self.sketch_trim()?;
                ("TRIM", CadIcon::Trim)
            }
            "LAYER" | "LA" => {
                self.drafting_add_layer(arg.as_deref());
                ("LAYER", CadIcon::Layers)
            }
            "BLOCK" | "B" => {
                self.drafting_add_block(arg.as_deref())?;
                ("BLOCK", CadIcon::Folder)
            }
            "XREF" | "XR" => {
                self.drafting_attach_xref(arg.as_deref());
                ("XREF", CadIcon::Folder)
            }
            "DIM" | "D" => {
                self.sketch_add_dimension()?;
                ("DIM", CadIcon::Measure)
            }
            "EXTRUDE" | "E" => {
                let _ = self.append_extrude_feature(false)?;
                ("EXTRUDE", CadIcon::Extrude)
            }
            "HOLE" => {
                let dia = arg_f64.unwrap_or(8.0);
                let _ = self.append_hole_feature(dia)?;
                ("HOLE", CadIcon::Hole)
            }
            "FILLET" | "F" => {
                let rad = arg_f64.unwrap_or(2.0);
                let _ = self.append_fillet_feature(rad)?;
                ("FILLET", CadIcon::Fillet)
            }
            "CHAMFER" | "CH" => {
                let dist = arg_f64.unwrap_or(1.5);
                let _ = self.append_chamfer_feature(dist)?;
                ("CHAMFER", CadIcon::Chamfer)
            }
            "ZOOM" | "Z" => {
                let delta = if arg.as_deref() == Some("out") {
                    1.0
                } else {
                    -1.0
                };
                self.zoom_by(delta, 0.0, 0.0);
                ("ZOOM", CadIcon::Search)
            }
            "FIT" => {
                let _ = self.fit_all();
                ("FIT", CadIcon::Cube)
            }
            "UNDO" | "U" => {
                let _ = self.undo()?;
                ("UNDO", CadIcon::Undo)
            }
            "REDO" => {
                let _ = self.redo()?;
                ("REDO", CadIcon::Redo)
            }
            "FEA" => {
                let _ = self.run_live_fea()?;
                ("FEA", CadIcon::Sim)
            }
            _ => {
                return Err(AppError::Cli(format!(
                    "unknown command '{head}' (expected LINE, CIRCLE, ARC, RECT, OFFSET, TRIM, LAYER, BLOCK, XREF, DIM, EXTRUDE, HOLE, FILLET, CHAMFER, ZOOM, FIT, UNDO, REDO, FEA)"
                )));
            }
        };

        self.active_tool = Some(icon);
        let entry = match arg {
            Some(ref a) => format!("{canonical} {a}"),
            None => canonical.to_string(),
        };
        self.drafting_command_log.push(entry.clone());
        self.drafting_command_input.clear();
        let snap_tag = if self.osnap_enabled { "OSNAP" } else { "FREE" };
        let ortho_tag = if self.ortho_enabled { " · ORTHO" } else { "" };
        self.toast = Some((false, format!("CMD: {entry} [{snap_tag}{ortho_tag}]")));
        self.bump_sketch_revision();
        Ok(entry)
    }

    /// Appends a new paper-space layout sheet (`Sheet N`) and selects it, returning its index.
    pub fn add_paper_sheet(&mut self) -> usize {
        let next_num = self.paper_sheets.len() + 1;
        let name = format!("Sheet {next_num}");
        self.paper_sheets.push(name.clone());
        let idx = self.paper_sheets.len().saturating_sub(1);
        self.active_sheet_index = idx;
        self.toast = Some((false, format!("Added drawing layout: {name}")));
        idx
    }

    /// Selects paper-space layout sheet at `index` if in bounds.
    pub fn select_paper_sheet(&mut self, index: usize) {
        if index < self.paper_sheets.len() {
            self.active_sheet_index = index;
        }
    }

    /// Returns the active paper-space sheet title.
    #[must_use]
    pub fn active_sheet_name(&self) -> &str {
        self.paper_sheets
            .get(self.active_sheet_index)
            .map_or("Sheet 1", String::as_str)
    }

    /// Adds or activates a 2D drafting layer.
    pub fn drafting_add_layer(&mut self, name: Option<&str>) {
        let layer_name = match name {
            Some(n) if !n.trim().is_empty() => n.trim().to_ascii_uppercase(),
            _ => format!("LAYER_{}", self.drafting_layers.len() + 1),
        };
        if !self.drafting_layers.contains(&layer_name) {
            self.drafting_layers.push(layer_name.clone());
        }
        self.active_layer = layer_name.clone();
        self.sketch_dof_label =
            format!("Layer: {layer_name} ({} total)", self.drafting_layers.len());
        self.toast = Some((false, format!("Active layer: {layer_name}")));
        self.bump_sketch_revision();
    }

    /// Defines and inserts a reusable 2D drafting block into the active sketch.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if inserting the block geometry fails.
    pub fn drafting_add_block(&mut self, name: Option<&str>) -> Result<(), AppError> {
        let block_name = match name {
            Some(n) if !n.trim().is_empty() => n.trim().to_string(),
            _ => format!("BLK_{}", self.drafting_blocks.len() + 1),
        };
        self.drafting_blocks.push(block_name.clone());
        self.sketch_add_rect(12.0, 12.0)?;
        self.toast = Some((false, format!("Inserted 2D block: {block_name}")));
        Ok(())
    }

    /// Attaches an external drawing reference (XREF) entry to the active 2D sheet.
    pub fn drafting_attach_xref(&mut self, name: Option<&str>) {
        let xref_name = match name {
            Some(n) if !n.trim().is_empty() => n.trim().to_string(),
            _ => format!("ref_sheet_{}.dxf", self.drafting_xrefs.len() + 1),
        };
        if !self.drafting_xrefs.contains(&xref_name) {
            self.drafting_xrefs.push(xref_name.clone());
        }
        self.sketch_dof_label =
            format!("XREF attached: {xref_name} ({})", self.drafting_xrefs.len());
        self.toast = Some((false, format!("Attached XREF: {xref_name}")));
        self.bump_sketch_revision();
    }

    // -------------------------------------------------------------------------
    // Drawing Workspace Actions
    // -------------------------------------------------------------------------

    /// Rebuilds the live [`calibr::view::DrawingSheetRender`] projected from the active evaluated
    /// `BrepModel` via `calibr::draw::project_view`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if evaluation or HLR view projection fails.
    pub fn rebuild_drawing_sheet(
        &mut self,
        include_section: bool,
        include_dims: bool,
        show_title_block: bool,
    ) -> Result<usize, AppError> {
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        }
        let eval = self
            .last_eval
            .as_ref()
            .ok_or_else(|| AppError::Render("no evaluated solid for drawing sheet".to_string()))?;
        let sheet = build_drawing_sheet_render_from_eval(
            eval,
            &self.doc_title,
            &self.active_config,
            &self.unit_label,
            include_section,
            include_dims,
            show_title_block,
        )?;
        let n_views = sheet.views.len();
        self.scene.drawing_sheet = Some(sheet);
        self.sketch_dof_label = format!("Drawing: {n_views} HLR views projected");
        self.toast = Some((false, format!("Projected {n_views} live HLR drawing views")));
        self.bump_scene_revision();
        Ok(n_views)
    }
}
