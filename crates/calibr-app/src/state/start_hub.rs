//! Start hub samples, tutorials, and `StudioState` start-hub actions.

use calibr::model::CstDocument;
use calibr::view::OrbitCamera;
use calibr_axp::{
    OnboardingTutorialSpec, StudioAction, TutorialPredicate, TutorialStep,
    is_tutorial_control_action,
};
use serde::{Deserialize, Serialize};

use super::{InspectorPanel, SimSetupState, StudioState, WorkspaceMode};
use crate::document::CommandHistory;
use crate::error::AppError;
use crate::settings::{UserSettings, detect_os_theme_hint, normalize_ui_zoom_percent};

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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OnboardingTutorial {
    /// Stable tutorial identifier (for example `"sketch-extrude"`).
    pub id: String,
    /// Human-readable tutorial title.
    pub title: String,
    /// Ordered interactive steps displayed as the user progresses.
    pub steps: Vec<TutorialStep>,
    /// Zero-based index of the currently active step in `steps`.
    #[serde(default)]
    pub current_step: usize,
}

impl From<OnboardingTutorialSpec> for OnboardingTutorial {
    fn from(spec: OnboardingTutorialSpec) -> Self {
        Self {
            id: spec.id,
            title: spec.title,
            steps: spec.steps,
            current_step: spec.current_step,
        }
    }
}

impl From<&OnboardingTutorial> for OnboardingTutorialSpec {
    fn from(tut: &OnboardingTutorial) -> Self {
        Self {
            id: tut.id.clone(),
            title: tut.title.clone(),
            steps: tut.steps.clone(),
            current_step: tut.current_step,
        }
    }
}

impl OnboardingTutorial {
    /// Parses and validates an [`OnboardingTutorial`] from a serialized `tutorial.json` payload.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string if JSON decoding fails or required fields are invalid.
    pub fn from_json(raw: &str) -> Result<Self, String> {
        let spec: OnboardingTutorialSpec =
            serde_json::from_str(raw).map_err(|err| format!("invalid tutorial JSON: {err}"))?;
        spec.validate()?;
        Ok(Self::from(spec))
    }

    /// Returns a reference to the currently active [`TutorialStep`], if `current_step` is in bounds.
    #[must_use]
    pub fn current_step_ref(&self) -> Option<&TutorialStep> {
        self.steps.get(self.current_step)
    }

    /// Evaluates whether `pred` is satisfied by the current `state`.
    #[must_use]
    pub fn evaluate_predicate(pred: &TutorialPredicate, state: &StudioState) -> bool {
        match pred {
            TutorialPredicate::BodyCountAtLeast { count } => state.bodies.len() >= *count,
            TutorialPredicate::WorkspaceIs { workspace } => state
                .workspace
                .label()
                .eq_ignore_ascii_case(workspace.trim()),
            TutorialPredicate::FeatureCountAtLeast { count } => state.features.len() >= *count,
            TutorialPredicate::HasSketch => state.active_sketch.is_some(),
        }
    }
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
            id: "sketch-extrude".to_owned(),
            title: "Parametric Sketch & Extrude".to_owned(),
            steps: vec![
                TutorialStep {
                    title: "Switch to Sketch".to_owned(),
                    narration: "Switch to the Sketch workspace (key 3) to start a planar sketch."
                        .to_owned(),
                    action: Some(StudioAction::WorkspaceSet {
                        workspace: "sketch".to_owned(),
                    }),
                    target_semantic_id: Some("tool.create-sketch".to_owned()),
                    predicate: Some(TutorialPredicate::WorkspaceIs {
                        workspace: "sketch".to_owned(),
                    }),
                },
                TutorialStep {
                    title: "Draw Closed Profile".to_owned(),
                    narration:
                        "Draw a closed rectangle profile and verify DOF reaches zero in the status strip."
                            .to_owned(),
                    action: Some(StudioAction::SketchDrawRect {
                        min: [0.0, 0.0],
                        max: [40.0, 25.0],
                    }),
                    target_semantic_id: Some("tool.rect".to_owned()),
                    predicate: Some(TutorialPredicate::HasSketch),
                },
                TutorialStep {
                    title: "Enter Part Workbench".to_owned(),
                    narration:
                        "Switch to Part (key 1) and prepare to extrude a parametric solid."
                            .to_owned(),
                    action: Some(StudioAction::WorkspaceSet {
                        workspace: "part".to_owned(),
                    }),
                    target_semantic_id: Some("tool.finish-sketch".to_owned()),
                    predicate: Some(TutorialPredicate::WorkspaceIs {
                        workspace: "part".to_owned(),
                    }),
                },
                TutorialStep {
                    title: "Build Parametric Solid".to_owned(),
                    narration:
                        "Extrude or open a parametric sample, then inspect the feature tree and undo history."
                            .to_owned(),
                    action: Some(StudioAction::DocOpenSample {
                        sample_id: "mounting-bracket".to_owned(),
                    }),
                    target_semantic_id: Some("hud.fit".to_owned()),
                    predicate: Some(TutorialPredicate::BodyCountAtLeast { count: 1 }),
                },
            ],
            current_step: 0,
        },
        OnboardingTutorial {
            id: "parametric-equations".to_owned(),
            title: "Equation-Driven Dimensions".to_owned(),
            steps: vec![
                TutorialStep {
                    title: "Open Sample Model".to_owned(),
                    narration: "Open the Mounting Bracket parametric sample.".to_owned(),
                    action: Some(StudioAction::DocOpenSample {
                        sample_id: "mounting-bracket".to_owned(),
                    }),
                    target_semantic_id: Some("topbar.workspace-switcher".to_owned()),
                    predicate: Some(TutorialPredicate::BodyCountAtLeast { count: 1 }),
                },
                TutorialStep {
                    title: "Edit Parameter Expression".to_owned(),
                    narration:
                        "Press N or update a named parameter expression to regenerate the model."
                            .to_owned(),
                    action: Some(StudioAction::ParamSet {
                        name: "flange_w".to_owned(),
                        value: "72 mm".to_owned(),
                    }),
                    target_semantic_id: Some("left.params".to_owned()),
                    predicate: Some(TutorialPredicate::FeatureCountAtLeast { count: 1 }),
                },
                TutorialStep {
                    title: "Fit Viewport".to_owned(),
                    narration: "Fit the updated solid cleanly into the 3D viewport.".to_owned(),
                    action: Some(StudioAction::ViewFit),
                    target_semantic_id: Some("hud.fit".to_owned()),
                    predicate: None,
                },
            ],
            current_step: 0,
        },
        OnboardingTutorial {
            id: "sheet-metal-unfold".to_owned(),
            title: "Sheet-Metal Bend & Unfold".to_owned(),
            steps: vec![
                TutorialStep {
                    title: "Switch to SheetMetal".to_owned(),
                    narration: "Open the SheetMetal workspace to inspect bends and K-factor."
                        .to_owned(),
                    action: Some(StudioAction::WorkspaceSet {
                        workspace: "sheetmetal".to_owned(),
                    }),
                    target_semantic_id: Some("topbar.workspace-switcher".to_owned()),
                    predicate: Some(TutorialPredicate::WorkspaceIs {
                        workspace: "sheetmetal".to_owned(),
                    }),
                },
                TutorialStep {
                    title: "Load Sheet-Metal Sample".to_owned(),
                    narration: "Load the Sheet-Metal Bracket sample and inspect parameters."
                        .to_owned(),
                    action: Some(StudioAction::DocOpenSample {
                        sample_id: "sheet-metal-bracket".to_owned(),
                    }),
                    target_semantic_id: Some("left.tree".to_owned()),
                    predicate: Some(TutorialPredicate::BodyCountAtLeast { count: 1 }),
                },
                TutorialStep {
                    title: "Inspect Isometric View".to_owned(),
                    narration: "Switch to Isometric view to review bend radii and flanges."
                        .to_owned(),
                    action: Some(StudioAction::ViewStandard {
                        view: "iso".to_owned(),
                    }),
                    target_semantic_id: Some("hud.iso".to_owned()),
                    predicate: None,
                },
            ],
            current_step: 0,
        },
        OnboardingTutorial {
            id: "fea-stress-check".to_owned(),
            title: "Static FEA Stress Check".to_owned(),
            steps: vec![
                TutorialStep {
                    title: "Load Bracket Geometry".to_owned(),
                    narration: "Load the 6061-T6 L-Bracket sample before running FEA.".to_owned(),
                    action: Some(StudioAction::DocOpenSample {
                        sample_id: "mounting-bracket".to_owned(),
                    }),
                    target_semantic_id: Some("topbar.workspace-switcher".to_owned()),
                    predicate: Some(TutorialPredicate::BodyCountAtLeast { count: 1 }),
                },
                TutorialStep {
                    title: "Enter Simulation Workbench".to_owned(),
                    narration: "Switch to the Sim workspace to configure loads and mesh density."
                        .to_owned(),
                    action: Some(StudioAction::WorkspaceSet {
                        workspace: "sim".to_owned(),
                    }),
                    target_semantic_id: Some("topbar.workspace-switcher".to_owned()),
                    predicate: Some(TutorialPredicate::WorkspaceIs {
                        workspace: "sim".to_owned(),
                    }),
                },
                TutorialStep {
                    title: "Solve Linear Static FEA".to_owned(),
                    narration: "Generate the tetrahedral mesh and run the Von Mises static solver."
                        .to_owned(),
                    action: Some(StudioAction::SimRunFea),
                    target_semantic_id: Some("inspector.panel".to_owned()),
                    predicate: None,
                },
            ],
            current_step: 0,
        },
    ]
}

impl StudioState {
    /// Creates an interactive launch [`StudioState`] with the Start Hub overlay visible.
    #[must_use]
    pub fn with_start_hub() -> Self {
        let mut state = Self::blank();
        state.show_start_hub = true;
        let mut settings = UserSettings::load_default();
        let normalized_zoom = normalize_ui_zoom_percent(settings.studio.ui_zoom_percent);
        settings.studio.ui_zoom_percent = normalized_zoom;
        state.ui_zoom_percent = normalized_zoom;
        state.invert_scroll_zoom = settings.studio.invert_scroll_zoom;
        state.nav_preset = crate::settings::parse_nav_preset(&settings.studio.nav_preset);
        let resolved_theme = settings.studio.theme.resolve(detect_os_theme_hint());
        state.apply_resolved_theme(resolved_theme);
        let mut popup = settings.copilot_popup;
        if !popup.docked_right {
            popup.clamp_to_viewport(state.viewport_size.0 as f32, state.viewport_size.1 as f32);
        }
        state.copilot.popup = popup;
        state.recent_files = settings
            .studio
            .recent_files
            .iter()
            .take(8)
            .cloned()
            .collect();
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
        self.copilot.settings.studio.recent_files = self.recent_files.clone();
        self.save_settings_if_interactive();
    }

    /// Creates a clean blank document configured for `mode` and dismisses the Start Hub.
    pub fn create_new_document_for_mode(&mut self, mode: WorkspaceMode) {
        self.copilot_discard_pending_patch();
        crate::document::strip_preview_ghost_bodies(&mut self.scene);
        self.close_explode_panel();
        self.explode_steps.clear();
        self.assembly_joints.clear();
        self.kinematic_base_meshes.clear();
        self.clear_motion_runtime();
        self.cam = crate::cam::CamWorkbenchState::default();
        self.isolated_body = None;
        self.isolated_instance = None;
        self.pre_isolation_visibility.clear();
        self.collapsed_bodies.clear();
        self.workspace = mode;
        self.sketch_session =
            (mode == WorkspaceMode::Sketch).then_some(super::SketchSessionState {
                return_workspace: WorkspaceMode::Part,
            });
        self.active_tool = None;
        self.inspector = InspectorPanel::Hidden;
        self.inspector_dismissed = false;
        self.pending_sketch_plane_pick = false;
        self.sketch_plane_offset_mm = 0.0;
        self.active_sim_collector = None;
        self.material_library_modal = super::MaterialLibraryModalState::default();
        self.design_table_modal = super::DesignTableModalState::default();
        self.focused_semantic_id = None;
        self.mesh_bodies.clear();
        self.converted_brep_bodies.clear();
        self.active_sketch = None;
        self.active_measures.clear();
        self.world_triad_anchor = None;
        self.world_callouts.clear();
        self.colored_callouts.clear();
        self.witness_lines.clear();
        self.mass_summary = None;
        self.active_gizmo_handles.clear();
        self.active_gizmo_drag = None;
        self.sketch_draw_anchor = None;
        self.sketch_hover_point = None;
        self.sketch_scribble_points.clear();
        self.pending_sketch_plane_pick = false;
        self.sketch_plane_offset_mm = 0.0;
        self.active_sim_collector = None;
        self.material_library_modal = super::MaterialLibraryModalState::default();
        self.design_table_modal = super::DesignTableModalState::default();
        self.focused_semantic_id = None;
        self.scene.scalar_legend = None;
        self.scene.drawing_sheet = None;
        self.scene.overlay_meshes.clear();
        self.overlay_3d_lines.clear();

        let title = match mode {
            WorkspaceMode::SheetMetal => "untitled_sheet.calibr",
            WorkspaceMode::Assembly => "untitled_assembly.calibr",
            WorkspaceMode::Drawing => "untitled_drawing.calibr",
            WorkspaceMode::Surface => "untitled_surface.calibr",
            WorkspaceMode::Inspect => "untitled_mesh.calibr",
            WorkspaceMode::Sketch => "untitled_sketch.calibr",
            WorkspaceMode::Sim => "untitled_sim.calibr",
            WorkspaceMode::Cam => "untitled_cam.calibr",
            WorkspaceMode::Motion => "untitled_motion.calibr",
            WorkspaceMode::Part => "untitled_part.calibr",
            WorkspaceMode::Render => "untitled_render.calibr",
        };

        self.doc_title = title.to_string();
        self.set_cst_document(crate::document::blank_cst_document());
        self.sync_active_tab_metadata();
        self.scene.camera = OrbitCamera::default();
        if mode == WorkspaceMode::Sketch {
            let _ = self.ensure_active_sketch();
            self.refresh_sketch_dof();
            self.frame_blank_sketch_camera();
        } else {
            self.restore_3d_camera();
        }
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
        self.copilot_discard_pending_patch();
        crate::document::strip_preview_ghost_bodies(&mut self.scene);
        self.close_explode_panel();
        self.explode_steps.clear();
        self.assembly_joints.clear();
        self.kinematic_base_meshes.clear();
        self.clear_motion_runtime();
        self.cam = crate::cam::CamWorkbenchState::default();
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
        self.inspector_dismissed = false;
        self.pending_sketch_plane_pick = false;
        self.sketch_plane_offset_mm = 0.0;
        self.active_sim_collector = None;
        self.material_library_modal = super::MaterialLibraryModalState::default();
        self.design_table_modal = super::DesignTableModalState::default();
        self.focused_semantic_id = None;
        self.mesh_bodies.clear();
        self.converted_brep_bodies.clear();
        self.active_sketch = None;
        self.scene.scalar_legend = None;
        self.scene.drawing_sheet = None;
        self.scene.overlay_meshes.clear();
        self.overlay_3d_lines.clear();
        self.active_config_id = None;
        self.configs = vec!["Default".to_string()];
        self.active_config = "Default".to_string();
        self.sync_configs_from_doc();
        self.params = self.history.extract_param_rows();
        self.last_eval = None;
        self.last_eval_digest = None;
        let _ = self.evaluate_and_sync_scene()?;
        self.restore_3d_camera();
        self.record_recent_file(self.doc_title.clone());
        self.show_start_hub = false;
        #[cfg(not(target_arch = "wasm32"))]
        self.sync_live_axp_engine();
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
        self.activate_tutorial(tutorial);
        true
    }

    /// Starts an interactive onboarding tutorial directly from a serialized [`OnboardingTutorialSpec`].
    pub fn start_tutorial_from_spec(&mut self, spec: OnboardingTutorialSpec) {
        let mut tutorial = OnboardingTutorial::from(spec);
        if tutorial.steps.is_empty() {
            self.active_tutorial = None;
            return;
        }
        if tutorial.current_step >= tutorial.steps.len() {
            tutorial.current_step = 0;
        }
        self.activate_tutorial(tutorial);
    }

    fn activate_tutorial(&mut self, tutorial: OnboardingTutorial) {
        let step_num = tutorial.current_step + 1;
        let step_text = tutorial.current_step_ref().map_or_else(
            || "Follow the guided steps.".to_owned(),
            |s| s.narration.clone(),
        );
        let title = tutorial.title.clone();
        self.active_tutorial = Some(tutorial);
        self.show_start_hub = false;
        self.toast = Some((
            false,
            format!("Tutorial [{title}] Step {step_num}: {step_text}"),
        ));
    }

    /// Executes the active onboarding tutorial step's `Show Me` action through `dispatch_action`.
    ///
    /// # Errors
    ///
    /// Returns an error message when no active step has an executable action or dispatch fails.
    pub fn run_tutorial_show_me(&mut self) -> Result<(), String> {
        let action = self
            .active_tutorial
            .as_ref()
            .and_then(OnboardingTutorial::current_step_ref)
            .and_then(|step| step.action.clone())
            .ok_or_else(|| "active tutorial step has no Show Me action".to_owned())?;
        if is_tutorial_control_action(&action) {
            return Err(format!(
                "tutorial Show Me cannot execute tutorial control action `{}`",
                action.action_name()
            ));
        }
        self.dispatch_action(&action)
            .map(|_| ())
            .map_err(|err| err.to_string())
    }

    /// Advances the active onboarding tutorial by one step, completing and clearing it after the last step.
    pub fn advance_tutorial_step(&mut self) -> bool {
        let Some(ref mut tutorial) = self.active_tutorial else {
            return false;
        };
        let next = tutorial.current_step + 1;
        if next >= tutorial.steps.len() {
            let title = tutorial.title.clone();
            self.active_tutorial = None;
            self.toast = Some((false, format!("Completed tutorial: {title}")));
            return false;
        }
        tutorial.current_step = next;
        let step_num = next + 1;
        let total = tutorial.steps.len();
        let step_text = tutorial.steps[next].narration.clone();
        let title = tutorial.title.clone();
        self.toast = Some((
            false,
            format!("Tutorial [{title}] Step {step_num}/{total}: {step_text}"),
        ));
        true
    }
}
