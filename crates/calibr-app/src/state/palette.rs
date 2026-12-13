//! `StudioState` command palette actions and palette item tables.

use cadr::brep::{Profile2d, ProfileSegment2d};

use super::{CommandPaletteItem, FeatureBuilderKind, StudioState, ToolSetupKind, WorkspaceProfile};
use crate::components::icons::CadIcon;
use crate::error::AppError;

impl StudioState {
    // -------------------------------------------------------------------------
    // Live Ctrl+K Command Palette & Configuration Family Switching
    // -------------------------------------------------------------------------

    /// Filters the open `Ctrl+K` command palette list by `query`.
    pub fn filter_command_palette(&mut self, query: &str) {
        let ranked = palette_items_for_profile(self.active_profile);
        let q = query.trim().to_ascii_lowercase();
        let filtered = if q.is_empty() {
            ranked
        } else {
            ranked
                .into_iter()
                .filter(|(label, shortcut, _)| {
                    label.to_ascii_lowercase().contains(&q)
                        || shortcut.to_ascii_lowercase().contains(&q)
                })
                .collect()
        };
        self.command_palette = Some((query.to_string(), filtered));
    }

    /// Executes a `Ctrl+K` palette command by label or canonical ID, closing the palette.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the command is unrecognized or the underlying action fails.
    pub fn execute_palette_command(&mut self, cmd_id: &str) -> Result<String, AppError> {
        let key = cmd_id.trim().to_ascii_lowercase();
        self.command_palette = None;
        match key.as_str() {
            "extrude boss" | "extrude" => {
                self.open_feature_builder(FeatureBuilderKind::Extrude);
                Ok("Extrude Boss".to_string())
            }
            "cut extrude" | "cut" => {
                self.open_feature_builder(FeatureBuilderKind::Cut);
                Ok("Cut Extrude".to_string())
            }
            "fillet edges" | "fillet" | "bevel / fillet" | "bevel" => {
                self.open_feature_builder(FeatureBuilderKind::Fillet);
                Ok("Fillet Edges".to_string())
            }
            "chamfer edges" | "chamfer" => {
                self.open_feature_builder(FeatureBuilderKind::Chamfer);
                Ok("Chamfer Edges".to_string())
            }
            "offset face" | "offset_face" => {
                self.start_direct_edit_op("OffsetFace", "+2.00 mm (Normal)");
                Ok("Offset Face".to_string())
            }
            "boolean" => {
                self.open_tool_setup(ToolSetupKind::Boolean);
                Ok("Boolean".to_string())
            }
            "knife imprint" | "knife" => {
                self.start_direct_edit_op("KnifeImprint", "Sketch / Edge Imprint");
                Ok("Knife Imprint".to_string())
            }
            "replace face" | "replace_face" => {
                self.start_direct_edit_op("ReplaceFace", "Target Surface");
                Ok("Replace Face".to_string())
            }
            "delete face + heal" | "delete_face" | "delete + heal" => {
                self.start_direct_edit_op("DeleteFace", "Remove + Heal");
                Ok("Delete Face + Heal".to_string())
            }
            "move / draft face" | "draft" => {
                self.open_feature_builder(FeatureBuilderKind::Draft);
                Ok("Move / Draft Face".to_string())
            }
            "measure distance" | "measure" => {
                let _ = self.run_live_measure();
                Ok("Measure Distance".to_string())
            }
            "section plane" | "section" => {
                let _ = self.toggle_section_plane();
                Ok("Section Plane".to_string())
            }
            "add box primitive" | "add_box" => {
                self.open_tool_setup(ToolSetupKind::AddBox);
                Ok("Add Box Primitive".to_string())
            }
            "toggle solid / hole" | "toggle_hole" => {
                let _ = self.toggle_active_body_hole_role()?;
                Ok("Toggle Solid / Hole".to_string())
            }
            "group selection" | "group" => {
                self.open_tool_setup(ToolSetupKind::Boolean);
                Ok("Group Selection".to_string())
            }
            "drop to workplane" | "drop" => {
                let _ = self.drop_to_workplane()?;
                Ok("Drop to Workplane".to_string())
            }
            "quick dimensions hud" | "dim_hud" => {
                self.open_dim_hud();
                Ok("Quick Dimensions HUD".to_string())
            }
            "2d line" | "line" => {
                self.enter_sketch_tool(CadIcon::Line);
                Ok("2D Line".to_string())
            }
            "2d circle" | "circle" => {
                self.enter_sketch_tool(CadIcon::Circle);
                Ok("2D Circle".to_string())
            }
            "2d offset" | "offset" => {
                self.open_tool_setup(ToolSetupKind::SketchOffset);
                Ok("2D Offset".to_string())
            }
            "2d trim" | "trim" => {
                self.open_tool_setup(ToolSetupKind::SketchTrim);
                Ok("2D Trim".to_string())
            }
            "toggle osnap" | "osnap" => {
                let _ = self.toggle_osnap();
                Ok("Toggle OSNAP".to_string())
            }
            "toggle ortho" | "ortho" => {
                let _ = self.toggle_ortho();
                Ok("Toggle ORTHO".to_string())
            }
            "generate fea mesh" | "mesh" => {
                let _ = self.sim_generate_mesh()?;
                Ok("Generate FEA Mesh".to_string())
            }
            "apply fixture" | "fixture" => {
                self.sim_assign_fixed_support();
                Ok("Apply Fixture".to_string())
            }
            "apply structural load" | "load" => {
                self.sim_assign_load(None);
                Ok("Apply Structural Load".to_string())
            }
            "von mises stress" | "fea" | "run fea" => {
                let _ = self.run_live_fea()?;
                Ok("Von Mises Stress".to_string())
            }
            "zebra stripes" | "zebra" => {
                self.toggle_zebra_shading();
                Ok("Zebra Stripes".to_string())
            }
            "toggle theme" | "theme" => {
                self.toggle_theme();
                Ok("Toggle Theme".to_string())
            }
            "toggle zen mode" | "zen" => {
                self.toggle_zen_mode();
                Ok("Toggle Zen Mode".to_string())
            }
            "cycle interface size" | "interface size" | "ui zoom" => {
                let pct = self.cycle_ui_zoom_percent();
                Ok(format!("Interface Size: {pct}%"))
            }
            "interface size: 90%" | "ui zoom 90" => {
                let _ = self.set_ui_zoom_percent(90);
                Ok("Interface Size: 90%".to_string())
            }
            "interface size: 100%" | "ui zoom 100" => {
                let _ = self.set_ui_zoom_percent(100);
                Ok("Interface Size: 100%".to_string())
            }
            "interface size: 110%" | "ui zoom 110" => {
                let _ = self.set_ui_zoom_percent(110);
                Ok("Interface Size: 110%".to_string())
            }
            "interface size: 125%" | "ui zoom 125" => {
                let _ = self.set_ui_zoom_percent(125);
                Ok("Interface Size: 125%".to_string())
            }
            "export step / mesh" | "export" => {
                self.open_export_modal();
                Ok("Export STEP / Mesh".to_string())
            }
            _ => Err(AppError::Cli(format!("unknown palette command '{cmd_id}'"))),
        }
    }
}

pub(super) fn icon_for_feature_kind(kind: &str) -> CadIcon {
    match kind.trim().to_ascii_lowercase().as_str() {
        "box" | "wedge" | "prism" => CadIcon::Cube,
        "cylinder" | "cone" | "extrude" | "extrude_rect" => CadIcon::Extrude,
        "cut" => CadIcon::CutExtrude,
        "hole" => CadIcon::Hole,
        "fillet" => CadIcon::Fillet,
        "chamfer" => CadIcon::Chamfer,
        "revolve" | "sphere" | "torus" => CadIcon::Revolve,
        "group" => CadIcon::Layers,
        "align" => CadIcon::Constraint,
        "drop_to_workplane" | "drop" => CadIcon::MoveFace,
        "sketch" | "text3d" | "text_3d" | "text" => CadIcon::Sketch,
        _ => CadIcon::Part,
    }
}

pub(super) fn profile_outer_points_cst(profile: &Profile2d) -> Option<String> {
    let mut pts: Vec<[f64; 2]> = Vec::new();
    for seg in &profile.outer.segments {
        match seg {
            ProfileSegment2d::Line { start, .. } => pts.push(*start),
            ProfileSegment2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                let steps = 8_usize;
                for i in 0..steps {
                    let t = start_angle + sweep * (i as f64) / (steps as f64);
                    pts.push([center[0] + radius * t.cos(), center[1] + radius * t.sin()]);
                }
            }
            ProfileSegment2d::Circle { center, radius, .. } => {
                let steps = 24_usize;
                for i in 0..steps {
                    let t = std::f64::consts::TAU * (i as f64) / (steps as f64);
                    pts.push([center[0] + radius * t.cos(), center[1] + radius * t.sin()]);
                }
            }
            ProfileSegment2d::Nurbs(curve) => {
                let (u0, u1) = curve.domain();
                let steps = 12_usize;
                for i in 0..steps {
                    let u = u0 + (u1 - u0) * (i as f64) / (steps as f64);
                    if let Ok(p) = curve.eval(u) {
                        pts.push(p);
                    }
                }
            }
        }
    }
    if pts.len() < 3 {
        return None;
    }
    let formatted: Vec<String> = pts
        .into_iter()
        .map(|[x, y]| format!("[{x:.3} mm, {y:.3} mm]"))
        .collect();
    Some(format!("[{}]", formatted.join(", ")))
}

/// Default deterministic command list shown in the `Ctrl+K` command palette for MCAD.
#[must_use]
pub fn default_palette_items() -> Vec<CommandPaletteItem> {
    palette_items_for_profile(WorkspaceProfile::Mcad)
}

/// Returns `Ctrl+K` command palette entries prioritized for `profile`.
#[must_use]
pub fn palette_items_for_profile(profile: WorkspaceProfile) -> Vec<CommandPaletteItem> {
    let mut items = match profile {
        WorkspaceProfile::Mcad => vec![
            (
                "Extrude Boss".to_string(),
                "E".to_string(),
                CadIcon::Extrude,
            ),
            (
                "Cut Extrude".to_string(),
                "Shift+E".to_string(),
                CadIcon::CutExtrude,
            ),
            ("Fillet Edges".to_string(), "F".to_string(), CadIcon::Fillet),
            (
                "Chamfer Edges".to_string(),
                "C".to_string(),
                CadIcon::Chamfer,
            ),
            (
                "Measure Distance".to_string(),
                "M".to_string(),
                CadIcon::Measure,
            ),
            (
                "Section Plane".to_string(),
                "X".to_string(),
                CadIcon::Section,
            ),
        ],
        WorkspaceProfile::Direct => vec![
            ("Extrude".to_string(), "E".to_string(), CadIcon::Extrude),
            (
                "Bevel / Fillet".to_string(),
                "B".to_string(),
                CadIcon::Fillet,
            ),
            ("Chamfer".to_string(), "C".to_string(), CadIcon::Chamfer),
            (
                "Offset Face".to_string(),
                "O".to_string(),
                CadIcon::OffsetFace,
            ),
            ("Boolean".to_string(), "Q".to_string(), CadIcon::CutExtrude),
            ("Knife Imprint".to_string(), "K".to_string(), CadIcon::Trim),
            (
                "Replace Face".to_string(),
                "".to_string(),
                CadIcon::MoveFace,
            ),
            (
                "Delete Face + Heal".to_string(),
                "X".to_string(),
                CadIcon::DeleteFace,
            ),
            (
                "Move / Draft Face".to_string(),
                "".to_string(),
                CadIcon::MoveFace,
            ),
        ],
        WorkspaceProfile::Maker => vec![
            (
                "Add Box Primitive".to_string(),
                "".to_string(),
                CadIcon::Cube,
            ),
            (
                "Toggle Solid / Hole".to_string(),
                "H".to_string(),
                CadIcon::CutExtrude,
            ),
            (
                "Group Selection".to_string(),
                "Ctrl+G".to_string(),
                CadIcon::Layers,
            ),
            (
                "Drop to Workplane".to_string(),
                "D".to_string(),
                CadIcon::MoveFace,
            ),
            (
                "Quick Dimensions HUD".to_string(),
                "N".to_string(),
                CadIcon::Measure,
            ),
        ],
        WorkspaceProfile::Drafting2d => vec![
            ("2D Line".to_string(), "LINE".to_string(), CadIcon::Line),
            (
                "2D Circle".to_string(),
                "CIRCLE".to_string(),
                CadIcon::Circle,
            ),
            (
                "2D Offset".to_string(),
                "OFFSET".to_string(),
                CadIcon::Offset2d,
            ),
            ("2D Trim".to_string(), "TRIM".to_string(), CadIcon::Trim),
            (
                "Toggle OSNAP".to_string(),
                "F3".to_string(),
                CadIcon::Constraint,
            ),
            (
                "Toggle ORTHO".to_string(),
                "F8".to_string(),
                CadIcon::Measure,
            ),
        ],
        WorkspaceProfile::SimCam => vec![
            (
                "Generate FEA Mesh".to_string(),
                "".to_string(),
                CadIcon::Sim,
            ),
            ("Apply Fixture".to_string(), "".to_string(), CadIcon::Lock),
            (
                "Apply Structural Load".to_string(),
                "".to_string(),
                CadIcon::MoveFace,
            ),
            (
                "Von Mises Stress".to_string(),
                "".to_string(),
                CadIcon::Inspect,
            ),
        ],
        WorkspaceProfile::Viz => vec![
            (
                "Zebra Stripes".to_string(),
                "".to_string(),
                CadIcon::Inspect,
            ),
            (
                "Section Plane".to_string(),
                "X".to_string(),
                CadIcon::Section,
            ),
            ("Toggle Theme".to_string(), "".to_string(), CadIcon::Sun),
        ],
    };

    items.push(("Toggle Zen Mode".to_string(), "Z".to_string(), CadIcon::Zen));
    items.push((
        "Export STEP / Mesh".to_string(),
        "Ctrl+Shift+E".to_string(),
        CadIcon::Export,
    ));
    items.push((
        "Cycle Interface Size".to_string(),
        "".to_string(),
        CadIcon::Zen,
    ));
    for pct in crate::settings::UI_ZOOM_PRESETS {
        items.push((
            format!("Interface Size: {pct}%"),
            "".to_string(),
            CadIcon::Zen,
        ));
    }
    items
}
