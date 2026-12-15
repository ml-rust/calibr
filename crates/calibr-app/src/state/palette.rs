//! `StudioState` command palette actions and palette item tables.

use cadr::brep::{Profile2d, ProfileSegment2d};
use calibr::view::FeaPlotMode;

use super::{
    CommandPaletteItem, FeatureBuilderKind, InspectorPanel, SimBrowserSelection,
    SimCollectorTarget, SimSetupTab, StudioState, ToolSetupKind, WorkspaceMode, WorkspaceProfile,
};
use crate::components::icons::CadIcon;
use crate::error::AppError;

fn palette_aliases_for_label(label: &str) -> &'static [&'static str] {
    match label {
        "Simulation Supports" => &["fixture", "apply fixture", "supports", "fixed support"],
        "Simulation Run Study" => &["solve", "run study", "run fea", "fea"],
        "Simulation Results" => &[
            "von mises",
            "von mises stress",
            "results",
            "factor of safety",
        ],
        "Simulation Design Study" => &["design study", "optimization", "doe"],
        "Inspect Ergonomics" => &[
            "ergonomics",
            "ergonomic analysis",
            "manikin",
            "rula",
            "reba",
        ],
        "Manufacturing Additive Preflight" => {
            &["print check", "3d print", "additive preflight", "preflight"]
        }
        "Motion Sync Mates" => &["sync mates", "mates", "mbd"],
        "Manufacturing NC Program" => &[
            "g-code",
            "gcode",
            "nc program",
            "post g-code",
            "post processor",
        ],
        _ => &[],
    }
}

fn palette_item_matches_query(label: &str, shortcut: &str, query_lower: &str) -> bool {
    label.to_ascii_lowercase().contains(query_lower)
        || shortcut.to_ascii_lowercase().contains(query_lower)
        || palette_aliases_for_label(label)
            .iter()
            .any(|alias| alias.contains(query_lower))
}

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
                .filter(|(label, shortcut, _)| palette_item_matches_query(label, shortcut, &q))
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
            "simulation supports" | "supports" | "apply fixture" | "fixture" => {
                self.set_workspace(WorkspaceMode::Sim);
                self.open_sim_setup_inspector();
                self.sim_setup.supports_section_open = true;
                self.sim_setup.selected_node = SimBrowserSelection::Support(0);
                self.sim_setup.active_support_idx = 0;
                self.sim_setup.expanded_support_id = self.sim_setup.supports.first().map(|s| s.id);
                self.sim_setup.expanded_load_id = None;
                self.active_sim_collector = Some(SimCollectorTarget::Fixed);
                Ok("Simulation Supports".to_string())
            }
            "apply structural load" | "load" => {
                self.sim_assign_load(None);
                Ok("Apply Structural Load".to_string())
            }
            "simulation run study" | "run study" | "solve" | "fea" | "run fea" => {
                self.set_workspace(WorkspaceMode::Sim);
                self.open_sim_setup_inspector();
                let _ = self.run_live_fea()?;
                Ok("Simulation Run Study".to_string())
            }
            "simulation results" | "von mises stress" | "von mises" | "results" => {
                self.set_workspace(WorkspaceMode::Sim);
                self.sim_setup.plot_mode = FeaPlotMode::VonMises;
                self.sim_setup.selected_node = SimBrowserSelection::Results;
                self.sim_setup.active_tab = SimSetupTab::Results;
                self.inspector = InspectorPanel::SimSetup;
                if self.sim_setup.last_fea_result.is_some() {
                    self.apply_fea_post_settings();
                }
                self.bump_sketch_revision();
                Ok("Simulation Results".to_string())
            }
            "simulation design study" | "design study" => {
                self.set_workspace(WorkspaceMode::Sim);
                self.open_design_study();
                Ok("Simulation Design Study".to_string())
            }
            "inspect ergonomics" | "ergonomics" => {
                self.set_workspace(WorkspaceMode::Inspect);
                self.open_ergonomic_analysis();
                Ok("Inspect Ergonomics".to_string())
            }
            "manufacturing additive preflight" | "additive preflight" | "print check" => {
                self.set_workspace(WorkspaceMode::Cam);
                self.open_print_preflight();
                Ok("Manufacturing Additive Preflight".to_string())
            }
            "motion sync mates" | "sync mates" => {
                self.set_workspace(WorkspaceMode::Motion);
                self.open_motion_setup();
                self.sync_motion_from_assembly(true);
                Ok("Motion Sync Mates".to_string())
            }
            "manufacturing nc program" | "nc program" | "g-code" | "gcode" | "post g-code" => {
                self.set_workspace(WorkspaceMode::Cam);
                self.open_cam_setup();
                self.cam.tab = "Post".to_owned();
                if self.cam.program.is_some() {
                    let _ = self.post_process_cam_dialect(self.cam.dialect);
                }
                Ok("Manufacturing NC Program".to_string())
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
            (
                "Simulation Supports".to_string(),
                "".to_string(),
                CadIcon::Support,
            ),
            (
                "Apply Structural Load".to_string(),
                "".to_string(),
                CadIcon::Load,
            ),
            (
                "Simulation Run Study".to_string(),
                "".to_string(),
                CadIcon::Play,
            ),
            (
                "Simulation Results".to_string(),
                "".to_string(),
                CadIcon::Chart,
            ),
            (
                "Simulation Design Study".to_string(),
                "".to_string(),
                CadIcon::Sim,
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
    for (label, icon) in [
        ("Simulation Supports", CadIcon::Support),
        ("Simulation Run Study", CadIcon::Play),
        ("Simulation Results", CadIcon::Chart),
        ("Simulation Design Study", CadIcon::Sim),
        ("Inspect Ergonomics", CadIcon::Inspect),
        ("Manufacturing Additive Preflight", CadIcon::Manufacturing),
        ("Motion Sync Mates", CadIcon::Motion),
        ("Manufacturing NC Program", CadIcon::Code),
    ] {
        if !items.iter().any(|(existing, _, _)| existing == label) {
            items.push((label.to_string(), String::new(), icon));
        }
    }
    items
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_palette_legacy_aliases_resolve_to_v02_owners() -> Result<(), AppError> {
        let cases = [
            ("fixture", "Simulation Supports"),
            ("solve", "Simulation Run Study"),
            ("von mises", "Simulation Results"),
            ("design study", "Simulation Design Study"),
            ("ergonomics", "Inspect Ergonomics"),
            ("print check", "Manufacturing Additive Preflight"),
            ("sync mates", "Motion Sync Mates"),
            ("g-code", "Manufacturing NC Program"),
            ("nc program", "Manufacturing NC Program"),
        ];

        for profile in [WorkspaceProfile::Mcad, WorkspaceProfile::SimCam] {
            let mut state = StudioState::default();
            state.set_profile(profile);
            state.toggle_command_palette();
            for (query, expected_owner) in cases {
                state.filter_command_palette(query);
                let results = &state
                    .command_palette
                    .as_ref()
                    .ok_or_else(|| AppError::Cli("missing open command palette".to_owned()))?
                    .1;
                assert!(
                    results.iter().any(|(label, _, _)| label == expected_owner),
                    "query '{query}' in {profile:?} must match '{expected_owner}', got: {results:?}"
                );
            }
        }

        let mut exec_state = StudioState::default();
        assert_eq!(
            exec_state.execute_palette_command("Simulation Supports")?,
            "Simulation Supports"
        );
        assert_eq!(exec_state.workspace, WorkspaceMode::Sim);
        assert_eq!(exec_state.inspector, InspectorPanel::SimSetup);
        assert_eq!(
            exec_state.sim_setup.selected_node,
            SimBrowserSelection::Support(0)
        );
        assert!(exec_state.sim_setup.fixed_set.is_empty());
        assert!(exec_state.sim_setup.supports.is_empty());
        assert_eq!(
            exec_state.active_sim_collector,
            Some(SimCollectorTarget::Fixed)
        );

        assert_eq!(
            exec_state.execute_palette_command("Simulation Results")?,
            "Simulation Results"
        );
        assert_eq!(exec_state.workspace, WorkspaceMode::Sim);
        assert_eq!(exec_state.sim_setup.active_tab, SimSetupTab::Results);

        assert_eq!(
            exec_state.execute_palette_command("Simulation Design Study")?,
            "Simulation Design Study"
        );
        assert_eq!(exec_state.inspector, InspectorPanel::DesignStudy);

        assert_eq!(
            exec_state.execute_palette_command("Inspect Ergonomics")?,
            "Inspect Ergonomics"
        );
        assert_eq!(exec_state.workspace, WorkspaceMode::Inspect);
        assert_eq!(exec_state.inspector, InspectorPanel::Ergonomics);

        assert_eq!(
            exec_state.execute_palette_command("Manufacturing Additive Preflight")?,
            "Manufacturing Additive Preflight"
        );
        assert_eq!(exec_state.workspace, WorkspaceMode::Cam);
        assert_eq!(exec_state.inspector, InspectorPanel::PrintPreflight);

        assert_eq!(
            exec_state.execute_palette_command("Motion Sync Mates")?,
            "Motion Sync Mates"
        );
        assert_eq!(exec_state.workspace, WorkspaceMode::Motion);
        assert_eq!(exec_state.inspector, InspectorPanel::MotionSetup);

        assert_eq!(
            exec_state.execute_palette_command("Manufacturing NC Program")?,
            "Manufacturing NC Program"
        );
        assert_eq!(exec_state.workspace, WorkspaceMode::Cam);
        assert_eq!(exec_state.inspector, InspectorPanel::CamSetup);
        assert_eq!(exec_state.cam.tab, "Post");
        Ok(())
    }
}
