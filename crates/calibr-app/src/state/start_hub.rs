//! Start hub samples, tutorials, and `StudioState` start-hub actions.

use calibr::model::CstDocument;
use calibr::view::ThemeMode;

use super::{InspectorPanel, SimSetupState, StudioState, WorkspaceMode};
use crate::document::CommandHistory;
use crate::error::AppError;
use crate::settings::UserSettings;

/// Curated parametric sample document offered on the Start Hub.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartHubSample {
    /// Stable sample identifier (for example `"mounting-bracket"`).
    pub id: &'static str,
    /// Display title shown on the Start Hub sample card.
    pub title: &'static str,
    /// Short engineering summary describing geometry and workflow.
    pub subtitle: &'static str,
    /// Category badge label (`Part`, `Sheet Metal`, `Simulation`, `Parametric`).
    pub category: &'static str,
    /// Canonical `.calibr` CST document source evaluated via `evaluate_document_with_store`.
    pub cst_source: &'static str,
}

/// Interactive step-by-step CST onboarding tutorial state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnboardingTutorial {
    /// Stable tutorial identifier (for example `"sketch-extrude"`).
    pub id: &'static str,
    /// Human-readable tutorial title.
    pub title: &'static str,
    /// Ordered instructional steps displayed as the user progresses.
    pub steps: Vec<String>,
    /// Zero-based index of the currently active step in `steps`.
    pub current_step: usize,
}

/// Returns the 5 curated parametric Start Hub sample documents.
#[must_use]
pub fn start_hub_samples() -> Vec<StartHubSample> {
    vec![
        StartHubSample {
            id: "mounting-bracket",
            title: "Mounting Bracket",
            subtitle: "Multi-body machined L-bracket with counterbored holes, shaft bore, and corner rounds",
            category: "Part",
            cst_source: concat!(
                "calibr 1\n",
                "units mm\n",
                "lifecycle in_work\n",
                "active_config 1\n",
                "param flange_w = 64 mm\n",
                "param span_y = 42 mm\n",
                "param web_h = 46 mm\n",
                "param wall = 12 mm\n",
                "body 1 \"Machined Bracket\"\n",
                "body 2 \"Bearing Clamp\"\n",
                "body 3 \"M6 Bolt A\"\n",
                "body 4 \"M6 Bolt B\"\n",
                "feature 1 extrude \"L-Flange Base\" body=1 {\n",
                "    plane = xz\n",
                "    points = [[0 mm, 0 mm], [64 mm, 0 mm], [64 mm, 12 mm], [14 mm, 12 mm], [14 mm, 46 mm], [0 mm, 46 mm]]\n",
                "    distance = span_y\n",
                "    symmetric = true\n",
                "}\n",
                "feature 2 hole \"Clamp Mount A\" body=1 deps=1 {\n",
                "    entry_point = [46 mm, -11 mm, 12 mm]\n",
                "    direction = -z\n",
                "    diameter = 6.5 mm\n",
                "    cbore_diameter = 11 mm\n",
                "    cbore_depth = 4 mm\n",
                "    depth = through\n",
                "}\n",
                "feature 3 hole \"Clamp Mount B\" body=1 deps=2 {\n",
                "    entry_point = [46 mm, 11 mm, 12 mm]\n",
                "    direction = -z\n",
                "    diameter = 6.5 mm\n",
                "    cbore_diameter = 11 mm\n",
                "    cbore_depth = 4 mm\n",
                "    depth = through\n",
                "}\n",
                "feature 4 hole \"Shaft Bore\" body=1 deps=3 {\n",
                "    entry_point = [14 mm, 0 mm, 30 mm]\n",
                "    direction = -x\n",
                "    diameter = 14 mm\n",
                "    depth = through\n",
                "}\n",
                "feature 5 fillet \"Corner Rounds\" body=1 deps=4 {\n",
                "    radius = 4 mm\n",
                "    edges = near:[64 mm, -21 mm, 6 mm] | [64 mm, 21 mm, 6 mm]\n",
                "    edge_tol = 2 mm\n",
                "}\n",
                "feature 6 cylinder \"Clamp Housing\" body=2 {\n",
                "    plane = yz@14 mm\n",
                "    center = [0 mm, 30 mm]\n",
                "    radius = 12 mm\n",
                "    height = 24 mm\n",
                "}\n",
                "feature 7 hole \"Bearing Bore\" body=2 deps=6 {\n",
                "    entry_point = [38 mm, 0 mm, 30 mm]\n",
                "    direction = -x\n",
                "    diameter = 14 mm\n",
                "    depth = through\n",
                "}\n",
                "feature 8 cylinder \"Fastener M6-A\" body=3 {\n",
                "    plane = xy@4 mm\n",
                "    center = [46 mm, -11 mm]\n",
                "    radius = 3.2 mm\n",
                "    height = 12 mm\n",
                "}\n",
                "feature 9 cylinder \"Fastener M6-B\" body=4 {\n",
                "    plane = xy@4 mm\n",
                "    center = [46 mm, 11 mm]\n",
                "    radius = 3.2 mm\n",
                "    height = 12 mm\n",
                "}\n",
                "config 1 \"Production\" {\n",
                "    material = \"6061-T6\"\n",
                "    part_number = \"BRK-204\"\n",
                "}\n",
            ),
        },
        StartHubSample {
            id: "sheet-metal-u-bracket",
            title: "Sheet-Metal U-Bracket",
            subtitle: "2.0 mm 5052-H32 base flange with dual 90° bends (K=0.44) and live flat-pattern unfold",
            category: "Sheet Metal",
            cst_source: concat!(
                "calibr 1\n",
                "units mm\n",
                "lifecycle in_work\n",
                "param thickness = 2 mm\n",
                "param k_factor = 0.44\n",
                "param bend_r = 2 mm\n",
                "body 1 \"Sheet-Metal U-Bracket\"\n",
                "feature 1 sheet_base_flange \"Base Flange\" body=1 {\n",
                "    width = 100 mm\n",
                "    depth = 60 mm\n",
                "    thickness = 2 mm\n",
                "    k_factor = 0.44\n",
                "}\n",
                "feature 2 sheet_edge_flange \"Right Edge Flange\" body=1 deps=1 {\n",
                "    edge = right\n",
                "    length = 28 mm\n",
                "    angle = 90 deg\n",
                "    radius = 2 mm\n",
                "}\n",
                "feature 3 sheet_edge_flange \"Left Edge Flange\" body=1 deps=2 {\n",
                "    edge = left\n",
                "    length = 28 mm\n",
                "    angle = 90 deg\n",
                "    radius = 2 mm\n",
                "}\n",
            ),
        },
        StartHubSample {
            id: "fea-l-bracket",
            title: "6061-T6 FEA L-Bracket",
            subtitle: "Cantilever aluminum L-bracket ready for tetrahedral meshing and Von Mises static stress",
            category: "Simulation",
            cst_source: concat!(
                "calibr 1\n",
                "units mm\n",
                "lifecycle in_work\n",
                "active_config 1\n",
                "param arm_x = 70 mm\n",
                "param arm_z = 50 mm\n",
                "param width_y = 32 mm\n",
                "param wall = 10 mm\n",
                "body 1 \"6061-T6 FEA L-Bracket\"\n",
                "feature 1 extrude \"L-Bracket Profile\" body=1 {\n",
                "    plane = xz\n",
                "    points = [[0 mm, 0 mm], [70 mm, 0 mm], [70 mm, 10 mm], [10 mm, 10 mm], [10 mm, 50 mm], [0 mm, 50 mm]]\n",
                "    distance = width_y\n",
                "    symmetric = true\n",
                "}\n",
                "feature 2 hole \"Anchor Mount Bore\" body=1 deps=1 {\n",
                "    entry_point = [52 mm, 0 mm, 10 mm]\n",
                "    direction = -z\n",
                "    diameter = 8 mm\n",
                "    depth = through\n",
                "}\n",
                "feature 3 hole \"Load Clevis Bore\" body=1 deps=2 {\n",
                "    entry_point = [10 mm, 0 mm, 36 mm]\n",
                "    direction = -x\n",
                "    diameter = 8 mm\n",
                "    depth = through\n",
                "}\n",
                "config 1 \"6061-T6\" {\n",
                "    material = \"6061-T6\"\n",
                "    part_number = \"FEA-LBRK-01\"\n",
                "}\n",
            ),
        },
        StartHubSample {
            id: "parametric-coin-sorter",
            title: "Parametric Coin Sorter",
            subtitle: "Equation-driven sorter tray with four calibrated coin drop apertures",
            category: "Parametric",
            cst_source: concat!(
                "calibr 1\n",
                "units mm\n",
                "lifecycle in_work\n",
                "param tray_len = 140 mm\n",
                "param tray_w = 48 mm\n",
                "param tray_h = 12 mm\n",
                "param slot_d1 = 18.5 mm\n",
                "param slot_d2 = 20.0 mm\n",
                "param slot_d3 = 22.0 mm\n",
                "param slot_d4 = 25.0 mm\n",
                "body 1 \"Parametric Coin Sorter\"\n",
                "feature 1 box \"Sorter Tray Plate\" body=1 {\n",
                "    origin = [0 mm, 0 mm, 0 mm]\n",
                "    width = tray_len\n",
                "    depth = tray_w\n",
                "    height = tray_h\n",
                "}\n",
                "feature 2 hole \"Coin Aperture 1\" body=1 deps=1 {\n",
                "    entry_point = [22 mm, 24 mm, 12 mm]\n",
                "    direction = -z\n",
                "    diameter = 18.5 mm\n",
                "    depth = through\n",
                "}\n",
                "feature 3 hole \"Coin Aperture 2\" body=1 deps=2 {\n",
                "    entry_point = [54 mm, 24 mm, 12 mm]\n",
                "    direction = -z\n",
                "    diameter = 20.0 mm\n",
                "    depth = through\n",
                "}\n",
                "feature 4 hole \"Coin Aperture 3\" body=1 deps=3 {\n",
                "    entry_point = [88 mm, 24 mm, 12 mm]\n",
                "    direction = -z\n",
                "    diameter = 22.0 mm\n",
                "    depth = through\n",
                "}\n",
                "feature 5 hole \"Coin Aperture 4\" body=1 deps=4 {\n",
                "    entry_point = [122 mm, 24 mm, 12 mm]\n",
                "    direction = -z\n",
                "    diameter = 25.0 mm\n",
                "    depth = through\n",
                "}\n",
            ),
        },
        StartHubSample {
            id: "side-mirror-housing",
            title: "Automotive Side-Mirror Housing",
            subtitle: "Aerodynamic drafted injection-molded mirror shell with 3° mold draft, actuator boss, and mounting bore",
            category: "Surface / Mold",
            cst_source: concat!(
                "calibr 1\n",
                "units mm\n",
                "lifecycle in_work\n",
                "param housing_len = 135 mm\n",
                "param housing_w = 78 mm\n",
                "param shell_h = 46 mm\n",
                "param draft_deg = 3.0\n",
                "body 1 \"Side-Mirror Housing\"\n",
                "feature 1 extrude \"Aero Shell Blank\" body=1 {\n",
                "    plane = xy\n",
                "    points = [[0 mm, 10 mm], [26 mm, 0 mm], [108 mm, 0 mm], [135 mm, 18 mm], [135 mm, 60 mm], [104 mm, 78 mm], [22 mm, 78 mm], [0 mm, 64 mm]]\n",
                "    distance = shell_h\n",
                "}\n",
                "feature 2 draft \"Outer Mold Draft 3deg\" body=1 deps=1 {\n",
                "    pull_direction = [0, 0, 1]\n",
                "    neutral_origin = [0 mm, 0 mm, 0 mm]\n",
                "    angle_deg = draft_deg\n",
                "}\n",
                "feature 3 hole \"Actuator Harness Bore\" body=1 deps=2 {\n",
                "    entry_point = [42 mm, 39 mm, 46 mm]\n",
                "    direction = -z\n",
                "    diameter = 16 mm\n",
                "    depth = through\n",
                "}\n",
                "feature 4 hole \"Mirror Mount Boss\" body=1 deps=3 {\n",
                "    entry_point = [98 mm, 39 mm, 46 mm]\n",
                "    direction = -z\n",
                "    diameter = 10 mm\n",
                "    depth = through\n",
                "}\n",
            ),
        },
    ]
}

/// Returns the catalog of interactive step-by-step CST onboarding tutorials.
#[must_use]
pub fn start_hub_tutorials() -> Vec<OnboardingTutorial> {
    vec![
        OnboardingTutorial {
            id: "sketch-extrude",
            title: "Parametric Sketch & Extrude",
            steps: vec![
                "Switch to the Sketch workspace (key 3) and draw a closed rectangle profile.".to_string(),
                "Add horizontal/vertical constraints and verify DOF reaches zero in the status strip.".to_string(),
                "Switch to Part (key 1) and run Extrude Boss to build a parametric solid.".to_string(),
                "Add a corner Fillet or through Hole, then test Ctrl+Z / Ctrl+Y undo history.".to_string(),
            ],
            current_step: 0,
        },
        OnboardingTutorial {
            id: "parametric-equations",
            title: "Equation-Driven Dimensions",
            steps: vec![
                "Open the Mounting Bracket or Parametric Coin Sorter sample.".to_string(),
                "Press N to open the Quick Dimensions HUD and edit a parameter expression.".to_string(),
                "Commit with Enter to trigger cached CST regeneration via ModelStore.".to_string(),
                "Open the Inspector (Ctrl+1) to inspect mass and volume deltas.".to_string(),
            ],
            current_step: 0,
        },
        OnboardingTutorial {
            id: "sheet-metal-unfold",
            title: "Sheet-Metal Bend & Unfold",
            steps: vec![
                "Load the Sheet-Metal U-Bracket sample in the SheetMetal workspace.".to_string(),
                "Inspect the thickness (2.0 mm) and K-factor (0.44) parameters in the Left Dock.".to_string(),
                "Click Flat Pattern in the tool strip to compute bend allowances and cut length.".to_string(),
                "Export the unfolded profile to DXF or SVG via Ctrl+Shift+E.".to_string(),
            ],
            current_step: 0,
        },
        OnboardingTutorial {
            id: "fea-stress-check",
            title: "Static FEA Stress Check",
            steps: vec![
                "Load the 6061-T6 FEA L-Bracket sample in the Sim workspace.".to_string(),
                "Assign a Fixed Support and Structural Load in the Sim Setup inspector.".to_string(),
                "Generate the tetrahedral mesh and run the Von Mises static solver.".to_string(),
                "Inspect peak Von Mises stress and safety factor in the scalar colorbar.".to_string(),
            ],
            current_step: 0,
        },
    ]
}

impl StudioState {
    /// Creates an interactive launch [`StudioState`] with the Start Hub overlay visible.
    #[must_use]
    pub fn with_start_hub() -> Self {
        let mut state = crate::scenes::default_launch_state();
        state.show_start_hub = true;
        let settings = UserSettings::load_default();
        if !settings.studio.dark_theme {
            state.theme = ThemeMode::Light;
            state.scene.theme = ThemeMode::Light;
        }
        let mut popup = settings.copilot_popup;
        if !popup.docked_right {
            popup.clamp_to_viewport(state.viewport_size.0 as f32, state.viewport_size.1 as f32);
        }
        state.copilot.popup = popup;
        state.copilot.prompt_history = settings.studio.prompt_history.clone();
        state.copilot.settings = settings;
        state.copilot.sync_context_limit_from_settings();
        state
    }

    /// Opens the full-overlay Start / Home Hub.
    pub fn open_start_hub(&mut self) {
        self.show_start_hub = true;
    }

    /// Closes the full-overlay Start / Home Hub and returns to the active workspace.
    pub fn dismiss_start_hub(&mut self) {
        self.show_start_hub = false;
    }

    pub(super) fn record_recent_file(&mut self, entry: String) {
        self.recent_files.retain(|existing| existing != &entry);
        self.recent_files.insert(0, entry);
        self.recent_files.truncate(8);
    }

    /// Creates a clean starter document configured for `mode` and dismisses the Start Hub.
    pub fn create_new_document_for_mode(&mut self, mode: WorkspaceMode) {
        self.close_explode_panel();
        self.explode_steps.clear();
        self.assembly_joints.clear();
        self.kinematic_base_meshes.clear();
        self.isolated_body = None;
        self.isolated_instance = None;
        self.pre_isolation_visibility.clear();
        self.workspace = mode;
        self.active_tool = None;
        self.inspector = InspectorPanel::Hidden;
        self.mesh_bodies.clear();
        self.converted_brep_bodies.clear();
        self.active_sketch = None;
        self.scene.scalar_legend = None;
        self.scene.drawing_sheet = None;
        self.overlay_3d_lines.clear();

        let (title, doc) = match mode {
            WorkspaceMode::SheetMetal => {
                let src = concat!(
                    "calibr 1\n",
                    "units mm\n",
                    "lifecycle in_work\n",
                    "param thickness = 2 mm\n",
                    "param k_factor = 0.44\n",
                    "body 1 \"Base Flange\"\n",
                    "feature 1 sheet_base_flange \"Base Flange\" body=1 {\n",
                    "    width = 100 mm\n",
                    "    depth = 60 mm\n",
                    "    thickness = 2 mm\n",
                    "    k_factor = 0.44\n",
                    "}\n",
                );
                let parsed = CstDocument::parse(src)
                    .unwrap_or_else(|_| crate::document::default_cst_document());
                ("untitled_sheet.calibr", parsed)
            }
            WorkspaceMode::Assembly => (
                "untitled_assembly.calibr",
                crate::document::default_cst_document(),
            ),
            WorkspaceMode::Drawing => (
                "untitled_drawing.calibr",
                crate::document::default_cst_document(),
            ),
            WorkspaceMode::Surface => (
                "untitled_surface.calibr",
                crate::document::default_cst_document(),
            ),
            WorkspaceMode::Inspect => (
                "untitled_mesh.calibr",
                crate::document::default_cst_document(),
            ),
            WorkspaceMode::Sketch => (
                "untitled_sketch.calibr",
                crate::document::default_cst_document(),
            ),
            WorkspaceMode::Sim => (
                "untitled_sim.calibr",
                crate::document::default_cst_document(),
            ),
            WorkspaceMode::Part => (
                "untitled_part.calibr",
                crate::document::default_cst_document(),
            ),
            WorkspaceMode::Render => (
                "untitled_render.calibr",
                crate::document::default_cst_document(),
            ),
        };

        self.doc_title = title.to_string();
        self.set_cst_document(doc);
        let _ = self.fit_all();
        self.show_start_hub = false;
        self.toast = Some((false, format!("Created new {} document", mode.label())));
    }

    /// Loads a curated Start Hub sample by `sample_id`, evaluates it via
    /// `evaluate_document_with_store`, fits the camera, and dismisses the Start Hub.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `sample_id` is unknown or CST parsing/evaluation fails.
    pub fn open_sample(&mut self, sample_id: &str) -> Result<(), AppError> {
        self.close_explode_panel();
        self.explode_steps.clear();
        self.assembly_joints.clear();
        self.kinematic_base_meshes.clear();
        self.isolated_body = None;
        self.isolated_instance = None;
        self.pre_isolation_visibility.clear();
        let sample = start_hub_samples()
            .into_iter()
            .find(|s| s.id == sample_id)
            .ok_or_else(|| AppError::Cli(format!("unknown start hub sample '{sample_id}'")))?;

        let doc = CstDocument::parse(sample.cst_source)?;
        self.baseline_doc = doc.clone();
        self.history = CommandHistory::new(doc, 128);
        self.doc_title = format!("{}.calibr", sample.id);
        self.workspace = match sample.category {
            "Sheet Metal" => WorkspaceMode::SheetMetal,
            "Simulation" => WorkspaceMode::Sim,
            _ => WorkspaceMode::Part,
        };
        if sample.category == "Simulation" {
            self.sim_setup = SimSetupState::default();
        }
        self.active_tool = None;
        self.inspector = InspectorPanel::Hidden;
        self.mesh_bodies.clear();
        self.converted_brep_bodies.clear();
        self.active_sketch = None;
        self.scene.scalar_legend = None;
        self.scene.drawing_sheet = None;
        self.overlay_3d_lines.clear();
        self.active_config_id = None;
        self.configs = vec!["Default".to_string()];
        self.active_config = "Default".to_string();
        self.sync_configs_from_doc();
        self.params = self.history.extract_param_rows();
        self.last_eval = None;
        self.last_eval_digest = None;
        let _ = self.evaluate_and_sync_scene()?;
        let _ = self.fit_all();
        self.record_recent_file(self.doc_title.clone());
        self.show_start_hub = false;
        self.toast = Some((false, format!("Opened sample: {}", sample.title)));
        Ok(())
    }

    /// Starts an interactive onboarding tutorial by `tutorial_id` and dismisses the Start Hub.
    pub fn start_tutorial(&mut self, tutorial_id: &str) -> bool {
        let Some(tutorial) = start_hub_tutorials()
            .into_iter()
            .find(|t| t.id == tutorial_id)
        else {
            return false;
        };
        let first_step = tutorial
            .steps
            .first()
            .cloned()
            .unwrap_or_else(|| "Follow the guided steps.".to_string());
        let title = tutorial.title;
        self.active_tutorial = Some(tutorial);
        self.show_start_hub = false;
        self.toast = Some((false, format!("Tutorial [{title}] Step 1: {first_step}")));
        true
    }

    /// Advances the active onboarding tutorial by one step, completing and clearing it after the last step.
    pub fn advance_tutorial_step(&mut self) -> bool {
        let Some(ref mut tutorial) = self.active_tutorial else {
            return false;
        };
        let next = tutorial.current_step + 1;
        if next >= tutorial.steps.len() {
            let title = tutorial.title;
            self.active_tutorial = None;
            self.toast = Some((false, format!("Completed tutorial: {title}")));
            return false;
        }
        tutorial.current_step = next;
        let step_num = next + 1;
        let total = tutorial.steps.len();
        let step_text = tutorial.steps[next].clone();
        let title = tutorial.title;
        self.toast = Some((
            false,
            format!("Tutorial [{title}] Step {step_num}/{total}: {step_text}"),
        ));
        true
    }
}
