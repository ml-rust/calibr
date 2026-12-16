//! Canonical `trajectory.json` schema, strict validator, and tutorial compiler spec.

use serde::{Deserialize, Serialize};

use crate::controller::StudioAction;

/// Supported `trajectory.json` schema version.
pub const TRAJECTORY_SCHEMA_VERSION: u32 = 1;

const MIN_RESOLUTION_PX: u32 = 16;
const MAX_RESOLUTION_PX: u32 = 16_384;
const MIN_UI_SCALE: f32 = 0.5;
const MAX_UI_SCALE: f32 = 3.0;
const MIN_MOTION_FPS: u32 = 1;
const MAX_MOTION_FPS: u32 = 120;
const MIN_PACE_WPM: u32 = 60;
const MAX_PACE_WPM: u32 = 300;

/// Versioned deterministic Studio walkthrough trajectory (`trajectory.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Trajectory {
    /// Must equal [`TRAJECTORY_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Stable kebab/snake-case identifier for the trajectory.
    pub id: String,
    /// Human-readable walkthrough title.
    pub title: String,
    /// Short summary of the engineering task demonstrated by the trajectory.
    pub description: String,
    /// Optional render dimensions `[width, height]` in physical pixels (even values in `16..=16384`).
    #[serde(default)]
    pub resolution: Option<[u32; 2]>,
    /// Optional HiDPI UI layout scale in `0.5..=3.0` (defaults to `1.0`).
    #[serde(default)]
    pub ui_scale: Option<f32>,
    /// Optional motion interpolation frame rate in `1..=120` (defaults to `60`).
    #[serde(default)]
    pub motion_fps: Option<u32>,
    /// Optional narration pacing floor in words per minute (`60..=300`).
    #[serde(default)]
    pub pace_wpm: Option<u32>,
    /// Optional workbench and 3D viewport theme (`"light"` or `"dark"`).
    #[serde(default)]
    pub theme: Option<String>,
    /// Optional playback tempo multiplier (`>= 0.0`, defaults to `1.0`).
    /// `0.0` skips waits and animations for instant audit replay; `< 1.0` slows down; `> 1.0` speeds up.
    #[serde(default)]
    pub tempo: Option<f64>,
    /// Optional initial document title and active tab label (for example `"cantilever-beam.calibr"`).
    #[serde(default)]
    pub doc_title: Option<String>,
    /// Optional initial `.calibr` CST document applied before step 1.
    #[serde(default)]
    pub initial_cst: Option<String>,
    /// Ordered sequence of deterministic Studio actions and assertions.
    pub steps: Vec<TrajectoryStep>,
}

/// Optional per-step motion choreography beat durations in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepTransition {
    /// Pointer glide duration in milliseconds.
    #[serde(default)]
    pub glide_ms: u64,
    /// Click-ripple duration in milliseconds.
    #[serde(default)]
    pub click_ms: u64,
    /// Camera interpolation duration in milliseconds.
    #[serde(default)]
    pub camera_ms: u64,
}

/// Single step in a [`Trajectory`] recording narration, action, camera, and assertions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrajectoryStep {
    /// Chapter label used for video chapter markers and guide headings.
    pub chapter: String,
    /// Concise step title.
    pub title: String,
    /// Spoken or written explanation shown in guides and tutorial overlays.
    pub narration: String,
    /// Authoritative [`StudioAction`] dispatched during replay.
    pub action: StudioAction,
    /// Optional semantic UI identifier for pointer targeting and spotlighting.
    #[serde(default)]
    pub target_semantic_id: Option<String>,
    /// Optional explicit 3D camera pose applied after executing `action`.
    #[serde(default)]
    pub camera: Option<TrajectoryCamera>,
    /// Step hold/transition duration in milliseconds (`> 0`).
    pub duration_ms: u64,
    /// Optional explicit motion flag for video frame stepping.
    #[serde(default)]
    pub motion: Option<bool>,
    /// Optional per-step motion choreography beat durations in milliseconds.
    #[serde(default)]
    pub transition: Option<StepTransition>,
    /// Optional deterministic state assertions evaluated after `action`.
    #[serde(default)]
    pub assert: Option<StepAssertion>,
}

/// Explicit 3D camera pose for a [`TrajectoryStep`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrajectoryCamera {
    /// Camera eye position `[x, y, z]` in millimeters.
    pub eye: [f64; 3],
    /// Camera look-at target `[x, y, z]` in millimeters.
    pub target: [f64; 3],
    /// Camera up direction vector `[x, y, z]`.
    pub up: [f64; 3],
    /// Optional vertical field of view in degrees (`0.0 < fov_y < 180.0`).
    #[serde(default)]
    pub fov_y: Option<f64>,
}

/// Deterministic post-action state assertions for a [`TrajectoryStep`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepAssertion {
    /// Expected exact evaluated solid body count.
    #[serde(default)]
    pub body_count: Option<usize>,
    /// Inclusive `[min, max]` evaluated solid volume bounds in cubic millimeters.
    #[serde(default)]
    pub volume_mm3: Option<[f64; 2]>,
    /// Expected watertightness of evaluated solid bodies.
    #[serde(default)]
    pub watertight: Option<bool>,
    /// Expected active Studio workspace label (case-insensitive match).
    #[serde(default)]
    pub workspace: Option<String>,
    /// Minimum required SSIM score (`0.0..=1.0`) when comparing against a reference PNG.
    #[serde(default)]
    pub ssim_min: Option<f64>,
    /// Exclusive upper bound (`<`) on solved FEA minimum Factor of Safety (`sim_setup.min_fos`).
    #[serde(default)]
    pub min_fos_lt: Option<f64>,
    /// Inclusive lower bound (`>=`) on solved FEA minimum Factor of Safety (`sim_setup.min_fos`).
    #[serde(default)]
    pub min_fos_ge: Option<f64>,
    /// Expected exploded-view separation factor (`0.0..=1.0`, checked within `±0.05`).
    #[serde(default)]
    pub explode_factor: Option<f64>,
}

/// State predicate enabling automatic progression in interactive onboarding tutorials.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[serde(deny_unknown_fields)]
pub enum TutorialPredicate {
    /// Advances when at least `count` solid bodies exist in the active document.
    BodyCountAtLeast {
        /// Minimum required solid body count.
        count: usize,
    },
    /// Advances when the active workspace matches `workspace` (case-insensitive).
    WorkspaceIs {
        /// Expected workspace identifier (for example `"part"` or `"sketch"`).
        workspace: String,
    },
    /// Advances when at least `count` features exist in the feature tree.
    FeatureCountAtLeast {
        /// Minimum required feature count.
        count: usize,
    },
    /// Advances when an active 2D sketch is open in the Studio session.
    HasSketch,
}

/// Interactive step rendered in the in-app Start Hub tutorial HUD (`tutorial.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TutorialStep {
    /// Concise step title.
    pub title: String,
    /// Instructional guidance shown in the tutorial HUD.
    pub narration: String,
    /// Optional 1-click [`StudioAction`] executed by **Show Me**.
    #[serde(default)]
    pub action: Option<StudioAction>,
    /// Optional semantic UI element identifier highlighted while this step is active.
    #[serde(default)]
    pub target_semantic_id: Option<String>,
    /// Optional state predicate that auto-advances this step when satisfied.
    #[serde(default)]
    pub predicate: Option<TutorialPredicate>,
}

/// Serializable interactive onboarding tutorial specification (`tutorial.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OnboardingTutorialSpec {
    /// Stable tutorial identifier.
    pub id: String,
    /// Display title shown in Start Hub cards and the tutorial HUD.
    pub title: String,
    /// Ordered interactive tutorial steps.
    pub steps: Vec<TutorialStep>,
    /// Zero-based active step cursor.
    #[serde(default)]
    pub current_step: usize,
}

/// Returns `true` when `action` controls tutorial lifecycle (`tutorial_start`,
/// `tutorial_advance`, `tutorial_dismiss`, or `tutorial_show_me`) and must not
/// be nested inside a tutorial or trajectory step.
#[must_use]
pub const fn is_tutorial_control_action(action: &StudioAction) -> bool {
    matches!(
        action,
        StudioAction::TutorialStart { .. }
            | StudioAction::TutorialAdvance
            | StudioAction::TutorialDismiss
            | StudioAction::TutorialShowMe
    )
}

impl OnboardingTutorialSpec {
    /// Validates identifiers, step bounds, and forbids recursive tutorial-control actions.
    ///
    /// # Errors
    ///
    /// Returns an actionable error string when metadata or any step action is invalid.
    pub fn validate(&self) -> Result<(), String> {
        if self.id.trim().is_empty() {
            return Err("tutorial id must not be empty".to_owned());
        }
        if self.title.trim().is_empty() {
            return Err("tutorial title must not be empty".to_owned());
        }
        if self.steps.is_empty() {
            return Err("tutorial steps must not be empty".to_owned());
        }
        if self.current_step >= self.steps.len() {
            return Err(format!(
                "tutorial current_step ({}) out of bounds for {} steps",
                self.current_step,
                self.steps.len()
            ));
        }
        for (idx, step) in self.steps.iter().enumerate() {
            if let Some(action) = &step.action
                && is_tutorial_control_action(action)
            {
                return Err(format!(
                    "tutorial step {} (`{}`) cannot invoke tutorial control action `{}`",
                    idx + 1,
                    step.title,
                    action.action_name()
                ));
            }
        }
        Ok(())
    }
}

impl Trajectory {
    /// Parses a [`Trajectory`] from JSON and validates all invariants.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string if JSON parsing or [`Self::validate`] fails.
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let trajectory: Self =
            serde_json::from_str(raw).map_err(|err| format!("invalid trajectory JSON: {err}"))?;
        trajectory.validate()?;
        Ok(trajectory)
    }

    /// Validates schema version, identifiers, resolution, cameras, durations, and assertions.
    ///
    /// # Errors
    ///
    /// Returns an actionable validation error describing the invalid field or step index.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != TRAJECTORY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported trajectory schema_version {}; expected {TRAJECTORY_SCHEMA_VERSION}",
                self.schema_version
            ));
        }
        if self.id.trim().is_empty() {
            return Err("trajectory id must not be empty".to_owned());
        }
        if self.title.trim().is_empty() {
            return Err("trajectory title must not be empty".to_owned());
        }
        if self.steps.is_empty() {
            return Err("trajectory steps must not be empty".to_owned());
        }
        if let Some(scale) = self.ui_scale
            && (!scale.is_finite() || !(MIN_UI_SCALE..=MAX_UI_SCALE).contains(&scale))
        {
            return Err(format!(
                "trajectory ui_scale ({scale}) must lie in [{MIN_UI_SCALE}, {MAX_UI_SCALE}]"
            ));
        }
        if let Some(fps) = self.motion_fps
            && !(MIN_MOTION_FPS..=MAX_MOTION_FPS).contains(&fps)
        {
            return Err(format!(
                "trajectory motion_fps ({fps}) must lie in [{MIN_MOTION_FPS}, {MAX_MOTION_FPS}]"
            ));
        }
        if let Some(wpm) = self.pace_wpm
            && !(MIN_PACE_WPM..=MAX_PACE_WPM).contains(&wpm)
        {
            return Err(format!(
                "trajectory pace_wpm ({wpm}) must lie in [{MIN_PACE_WPM}, {MAX_PACE_WPM}]"
            ));
        }
        if let Some(theme) = &self.theme
            && theme != "light"
            && theme != "dark"
        {
            return Err(format!(
                "trajectory theme `{theme}` must be \"light\" or \"dark\""
            ));
        }
        if let Some(tempo) = self.tempo
            && (!tempo.is_finite() || tempo < 0.0)
        {
            return Err(format!(
                "trajectory tempo ({tempo}) must be finite and >= 0.0"
            ));
        }
        let scale = self.ui_scale.unwrap_or(1.0);
        if let Some([w, h]) = self.resolution {
            if !(MIN_RESOLUTION_PX..=MAX_RESOLUTION_PX).contains(&w)
                || !(MIN_RESOLUTION_PX..=MAX_RESOLUTION_PX).contains(&h)
            {
                return Err(format!(
                    "trajectory resolution [{w}, {h}] out of range [{MIN_RESOLUTION_PX}, {MAX_RESOLUTION_PX}]"
                ));
            }
            if !w.is_multiple_of(2) || !h.is_multiple_of(2) {
                return Err(format!(
                    "trajectory resolution [{w}, {h}] must use even width and height"
                ));
            }
            let logical_w = (w as f32 / scale).round() as u32;
            let logical_h = (h as f32 / scale).round() as u32;
            let roundtrip_w = (logical_w as f32 * scale).round() as u32;
            let roundtrip_h = (logical_h as f32 * scale).round() as u32;
            if logical_w == 0 || logical_h == 0 || roundtrip_w != w || roundtrip_h != h {
                return Err(format!(
                    "trajectory resolution [{w}, {h}] is not an exact physical round-trip at ui_scale {scale}"
                ));
            }
        }

        for (idx, step) in self.steps.iter().enumerate() {
            validate_step(idx + 1, step)?;
        }
        Ok(())
    }

    /// Compiles this [`Trajectory`] into an interactive [`OnboardingTutorialSpec`].
    #[must_use]
    pub fn to_tutorial_spec(&self) -> OnboardingTutorialSpec {
        let steps = self
            .steps
            .iter()
            .map(|step| TutorialStep {
                title: step.title.clone(),
                narration: step.narration.clone(),
                action: Some(step.action.clone()),
                target_semantic_id: step.target_semantic_id.clone(),
                predicate: step.assert.as_ref().and_then(assertion_to_predicate),
            })
            .collect();
        OnboardingTutorialSpec {
            id: self.id.clone(),
            title: self.title.clone(),
            steps,
            current_step: 0,
        }
    }

    /// Groups consecutive steps sharing the same `chapter` into `(chapter_title, start_ms)`.
    #[must_use]
    pub fn chapters(&self) -> Vec<(String, u64)> {
        let mut out: Vec<(String, u64)> = Vec::new();
        let mut elapsed_ms = 0u64;
        for step in &self.steps {
            let is_new = out
                .last()
                .is_none_or(|(prev_title, _)| prev_title != &step.chapter);
            if is_new {
                out.push((step.chapter.clone(), elapsed_ms));
            }
            elapsed_ms = elapsed_ms.saturating_add(step.duration_ms);
        }
        out
    }
}

fn validate_step(step_num: usize, step: &TrajectoryStep) -> Result<(), String> {
    if step.chapter.trim().is_empty() {
        return Err(format!("step {step_num} chapter must not be empty"));
    }
    if step.title.trim().is_empty() {
        return Err(format!("step {step_num} title must not be empty"));
    }
    if step.narration.trim().is_empty() {
        return Err(format!("step {step_num} narration must not be empty"));
    }
    if step.duration_ms == 0 {
        return Err(format!(
            "step {step_num} (`{}`) duration_ms must be greater than 0",
            step.title
        ));
    }
    if is_tutorial_control_action(&step.action) {
        return Err(format!(
            "step {step_num} (`{}`) cannot invoke tutorial control action `{}`",
            step.title,
            step.action.action_name()
        ));
    }
    if let Some(cam) = &step.camera {
        validate_camera(step_num, cam)?;
    }
    if let Some(assertion) = &step.assert {
        validate_assertion(step_num, assertion)?;
    }
    Ok(())
}

fn validate_camera(step_num: usize, cam: &TrajectoryCamera) -> Result<(), String> {
    if !all_finite(cam.eye) || !all_finite(cam.target) || !all_finite(cam.up) {
        return Err(format!(
            "step {step_num} camera vectors must contain finite coordinates"
        ));
    }
    let dx = cam.eye[0] - cam.target[0];
    let dy = cam.eye[1] - cam.target[1];
    let dz = cam.eye[2] - cam.target[2];
    if dx * dx + dy * dy + dz * dz <= 1e-12 {
        return Err(format!(
            "step {step_num} camera eye and target must not coincide"
        ));
    }
    let up_sq = cam.up[0] * cam.up[0] + cam.up[1] * cam.up[1] + cam.up[2] * cam.up[2];
    if up_sq <= 1e-12 {
        return Err(format!("step {step_num} camera up vector must be non-zero"));
    }
    if let Some(fov_y) = cam.fov_y
        && (!fov_y.is_finite() || fov_y <= 0.0 || fov_y >= 180.0)
    {
        return Err(format!(
            "step {step_num} camera fov_y ({fov_y}) must lie in (0.0, 180.0)"
        ));
    }
    Ok(())
}

fn validate_assertion(step_num: usize, assertion: &StepAssertion) -> Result<(), String> {
    if let Some([min_v, max_v]) = assertion.volume_mm3
        && (!min_v.is_finite() || !max_v.is_finite() || min_v < 0.0 || min_v > max_v)
    {
        return Err(format!(
            "step {step_num} assert.volume_mm3 [{min_v}, {max_v}] is invalid"
        ));
    }
    if let Some(ws) = &assertion.workspace
        && ws.trim().is_empty()
    {
        return Err(format!(
            "step {step_num} assert.workspace must not be empty when set"
        ));
    }
    if let Some(ssim) = assertion.ssim_min
        && (!ssim.is_finite() || !(0.0..=1.0).contains(&ssim))
    {
        return Err(format!(
            "step {step_num} assert.ssim_min ({ssim}) must lie in [0.0, 1.0]"
        ));
    }
    if let Some(lt) = assertion.min_fos_lt
        && (!lt.is_finite() || lt <= 0.0)
    {
        return Err(format!(
            "step {step_num} assert.min_fos_lt ({lt}) must be finite and positive"
        ));
    }
    if let Some(ge) = assertion.min_fos_ge
        && (!ge.is_finite() || ge <= 0.0)
    {
        return Err(format!(
            "step {step_num} assert.min_fos_ge ({ge}) must be finite and positive"
        ));
    }
    if let (Some(ge), Some(lt)) = (assertion.min_fos_ge, assertion.min_fos_lt)
        && ge >= lt
    {
        return Err(format!(
            "step {step_num} assert.min_fos_ge ({ge}) must be < assert.min_fos_lt ({lt})"
        ));
    }
    if let Some(factor) = assertion.explode_factor
        && (!factor.is_finite() || !(0.0..=1.0).contains(&factor))
    {
        return Err(format!(
            "step {step_num} assert.explode_factor ({factor}) must lie in [0.0, 1.0]"
        ));
    }
    Ok(())
}

fn all_finite(vec3: [f64; 3]) -> bool {
    vec3.iter().all(|v| v.is_finite())
}

fn assertion_to_predicate(assertion: &StepAssertion) -> Option<TutorialPredicate> {
    if let Some(count) = assertion.body_count {
        return Some(TutorialPredicate::BodyCountAtLeast { count });
    }
    if let Some(ws) = &assertion.workspace {
        return Some(TutorialPredicate::WorkspaceIs {
            workspace: ws.clone(),
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_trajectory() -> Trajectory {
        Trajectory {
            schema_version: TRAJECTORY_SCHEMA_VERSION,
            id: "mounting_bracket_intro".to_owned(),
            title: "Mounting Bracket Walkthrough".to_owned(),
            description: "Build and inspect a 6061-T6 L-bracket.".to_owned(),
            resolution: Some([1280, 720]),
            ui_scale: None,
            motion_fps: None,
            pace_wpm: None,
            theme: None,
            tempo: None,
            doc_title: None,
            initial_cst: None,
            steps: vec![
                TrajectoryStep {
                    chapter: "Setup".to_owned(),
                    title: "Switch to Part".to_owned(),
                    narration: "Open the Part modeling workbench.".to_owned(),
                    action: StudioAction::WorkspaceSet {
                        workspace: "part".to_owned(),
                    },
                    target_semantic_id: Some("workspace.part".to_owned()),
                    camera: None,
                    duration_ms: 800,
                    motion: Some(false),
                    transition: None,
                    assert: Some(StepAssertion {
                        workspace: Some("part".to_owned()),
                        ..StepAssertion::default()
                    }),
                },
                TrajectoryStep {
                    chapter: "Setup".to_owned(),
                    title: "Fit View".to_owned(),
                    narration: "Center the camera on the workspace.".to_owned(),
                    action: StudioAction::ViewFit,
                    target_semantic_id: Some("view.fit".to_owned()),
                    camera: Some(TrajectoryCamera {
                        eye: [120.0, -120.0, 90.0],
                        target: [20.0, 20.0, 15.0],
                        up: [0.0, 0.0, 1.0],
                        fov_y: Some(38.0),
                    }),
                    duration_ms: 700,
                    motion: Some(true),
                    transition: None,
                    assert: None,
                },
                TrajectoryStep {
                    chapter: "Modeling".to_owned(),
                    title: "Add Base Flange".to_owned(),
                    narration: "Insert the base flange box.".to_owned(),
                    action: StudioAction::SidebarAppendMakerShape {
                        shape: "box".to_owned(),
                    },
                    target_semantic_id: None,
                    camera: None,
                    duration_ms: 1200,
                    motion: Some(true),
                    transition: None,
                    assert: Some(StepAssertion {
                        body_count: Some(1),
                        watertight: Some(true),
                        ..StepAssertion::default()
                    }),
                },
            ],
        }
    }

    #[test]
    fn trajectory_json_round_trip_and_tutorial_conversion() -> Result<(), Box<dyn std::error::Error>>
    {
        let traj = sample_trajectory();
        traj.validate()?;

        let raw = serde_json::to_string_pretty(&traj)?;
        let decoded = Trajectory::from_json_str(&raw)?;
        assert_eq!(traj, decoded);

        let chapters = decoded.chapters();
        assert_eq!(
            chapters,
            vec![("Setup".to_owned(), 0), ("Modeling".to_owned(), 1500)]
        );

        let tutorial = decoded.to_tutorial_spec();
        assert_eq!(tutorial.id, "mounting_bracket_intro");
        assert_eq!(tutorial.steps.len(), 3);
        assert_eq!(
            tutorial.steps[0].predicate,
            Some(TutorialPredicate::WorkspaceIs {
                workspace: "part".to_owned()
            })
        );
        assert_eq!(tutorial.steps[1].predicate, None);
        assert_eq!(
            tutorial.steps[2].predicate,
            Some(TutorialPredicate::BodyCountAtLeast { count: 1 })
        );
        Ok(())
    }

    #[test]
    fn trajectory_rejects_unknown_fields_and_invalid_values()
    -> Result<(), Box<dyn std::error::Error>> {
        let traj = sample_trajectory();
        let mut value = serde_json::to_value(&traj)?;
        if let Some(obj) = value.as_object_mut() {
            obj.insert("unexpected_field".to_owned(), serde_json::json!(true));
        }
        let raw_unknown = serde_json::to_string(&value)?;
        assert!(Trajectory::from_json_str(&raw_unknown).is_err());

        let mut bad_version = traj.clone();
        bad_version.schema_version = 99;
        assert!(bad_version.validate().is_err());

        let mut bad_res = traj.clone();
        bad_res.resolution = Some([1281, 720]);
        assert!(bad_res.validate().is_err());

        let mut zero_dur = traj.clone();
        zero_dur.steps[0].duration_ms = 0;
        assert!(zero_dur.validate().is_err());

        let mut bad_ssim = traj.clone();
        bad_ssim.steps[0].assert = Some(StepAssertion {
            ssim_min: Some(1.5),
            ..StepAssertion::default()
        });
        assert!(bad_ssim.validate().is_err());

        let mut bad_fos_order = traj.clone();
        bad_fos_order.steps[0].assert = Some(StepAssertion {
            min_fos_ge: Some(2.5),
            min_fos_lt: Some(2.0),
            ..StepAssertion::default()
        });
        assert!(bad_fos_order.validate().is_err());

        let mut bad_explode = traj;
        bad_explode.steps[0].assert = Some(StepAssertion {
            explode_factor: Some(1.2),
            ..StepAssertion::default()
        });
        assert!(bad_explode.validate().is_err());
        Ok(())
    }

    #[test]
    fn trajectory_and_tutorial_reject_recursive_tutorial_control_actions() {
        for forbidden in [
            StudioAction::TutorialShowMe,
            StudioAction::TutorialAdvance,
            StudioAction::TutorialDismiss,
            StudioAction::TutorialStart {
                tutorial_id: "sketch-extrude".to_owned(),
            },
        ] {
            let mut traj = sample_trajectory();
            traj.steps[0].action = forbidden.clone();
            assert!(
                traj.validate().is_err(),
                "trajectory should reject `{}`",
                forbidden.action_name()
            );

            let spec = OnboardingTutorialSpec {
                id: "bad-tutorial".to_owned(),
                title: "Bad Tutorial".to_owned(),
                steps: vec![TutorialStep {
                    title: "Recursive".to_owned(),
                    narration: "Must fail validation.".to_owned(),
                    action: Some(forbidden.clone()),
                    target_semantic_id: None,
                    predicate: None,
                }],
                current_step: 0,
            };
            assert!(
                spec.validate().is_err(),
                "tutorial spec should reject `{}`",
                forbidden.action_name()
            );
        }
    }

    #[test]
    fn trajectory_validates_hidpi_scale_motion_fps_pace_wpm_and_transition()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut traj = sample_trajectory();
        traj.resolution = Some([2560, 1440]);
        traj.ui_scale = Some(2.0);
        traj.motion_fps = Some(60);
        traj.pace_wpm = Some(140);
        traj.steps[0].transition = Some(StepTransition {
            glide_ms: 280,
            click_ms: 120,
            camera_ms: 450,
        });
        traj.validate()?;

        let raw = serde_json::to_string_pretty(&traj)?;
        let decoded = Trajectory::from_json_str(&raw)?;
        assert_eq!(traj, decoded);

        let mut bad_scale_low = traj.clone();
        bad_scale_low.ui_scale = Some(0.25);
        assert!(bad_scale_low.validate().is_err());

        let mut bad_scale_high = traj.clone();
        bad_scale_high.ui_scale = Some(3.5);
        assert!(bad_scale_high.validate().is_err());

        let mut bad_roundtrip = traj.clone();
        bad_roundtrip.resolution = Some([1000, 720]);
        bad_roundtrip.ui_scale = Some(3.0);
        assert!(bad_roundtrip.validate().is_err());

        let mut bad_fps_zero = traj.clone();
        bad_fps_zero.motion_fps = Some(0);
        assert!(bad_fps_zero.validate().is_err());

        let mut bad_fps_high = traj.clone();
        bad_fps_high.motion_fps = Some(121);
        assert!(bad_fps_high.validate().is_err());

        let mut bad_wpm_low = traj.clone();
        bad_wpm_low.pace_wpm = Some(59);
        assert!(bad_wpm_low.validate().is_err());

        let mut bad_wpm_high = traj.clone();
        bad_wpm_high.pace_wpm = Some(301);
        assert!(bad_wpm_high.validate().is_err());

        for valid_theme in [None, Some("light"), Some("dark")] {
            let mut themed = traj.clone();
            themed.theme = valid_theme.map(str::to_owned);
            themed.validate()?;
        }
        for invalid_theme in ["sepia", "LIGHT", ""] {
            let mut themed = traj.clone();
            themed.theme = Some(invalid_theme.to_owned());
            assert!(
                themed.validate().is_err(),
                "expected theme `{invalid_theme}` to fail validation"
            );
        }
        Ok(())
    }

    #[test]
    fn trajectory_validates_tempo_and_doc_title_roundtrip() -> Result<(), Box<dyn std::error::Error>>
    {
        let mut traj = sample_trajectory();
        traj.doc_title = Some("cantilever-beam.calibr".to_owned());

        for valid_tempo in [0.0, 0.5, 1.0, 2.0] {
            traj.tempo = Some(valid_tempo);
            traj.validate()?;
            let raw = serde_json::to_string(&traj)?;
            let decoded = Trajectory::from_json_str(&raw)?;
            assert_eq!(decoded, traj);
            assert_eq!(decoded.tempo, Some(valid_tempo));
            assert_eq!(decoded.doc_title.as_deref(), Some("cantilever-beam.calibr"));
        }

        for invalid_tempo in [-0.01, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad = traj.clone();
            bad.tempo = Some(invalid_tempo);
            assert!(
                bad.validate().is_err(),
                "expected invalid tempo `{invalid_tempo}` to fail validation"
            );
        }
        Ok(())
    }
}
