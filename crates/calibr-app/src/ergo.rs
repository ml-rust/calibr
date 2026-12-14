//! Interactive ergonomic analysis state, evaluator, and 3D manikin overlay synchronization
//! backed by [`calibr_ergo`].

use calibr::view::SceneBvh;
use calibr_ergo::{
    ArmIkResult, ArmSide, BalanceResult, ClearanceResult, CouplingQuality, ManikinProfile,
    ManikinSkeleton, ManikinSpec, NioshLiftInput, NioshResult, PostureMode, ReachEnvelope,
    RebaInput, RebaResult, RulaInput, RulaResult, Sex, SightlineResult, build_manikin_overlays,
    evaluate_balance, evaluate_niosh_lift, evaluate_reach, evaluate_reba, evaluate_rula,
    evaluate_sightline, evaluate_sphere_clearance, solve_arm_ik,
};
use serde::{Deserialize, Serialize};

use crate::state::{InspectorPanel, StudioState};

/// Maximum Levenberg-Marquardt iterations for interactive 7-DOF arm IK evaluation.
const ERGO_IK_MAX_ITER: usize = 64;

/// Complete live ergonomic evaluation snapshot for the current manikin and CAD scene.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ErgoAnalysisReport {
    /// 7-DOF Levenberg-Marquardt arm IK result when `use_ik` is enabled.
    pub ik: Option<ArmIkResult>,
    /// Primary (comfortable) and secondary (maximum) reach envelope metrics.
    pub reach: ReachEnvelope,
    /// Binocular sightline occlusion and ISO 9241 / MIL-STD-1472 viewing-cone result.
    pub sightline: SightlineResult,
    /// Rapid Upper Limb Assessment (RULA) score and action level.
    pub rula: RulaResult,
    /// Rapid Entire Body Assessment (REBA) score and risk tier.
    pub reba: RebaResult,
    /// Revised NIOSH (1991) Lifting Equation multipliers, RWL, and Lifting Index.
    pub niosh: NioshResult,
    /// Whole-body center-of-mass and base-of-support stability margin.
    pub balance: BalanceResult,
    /// Spherical hand/tool envelope clearance against the CAD scene BVH.
    pub clearance: ClearanceResult,
}

/// Interactive state for the Ergonomic Analysis inspector panel and 3D manikin overlay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ErgoPanelState {
    /// Whether the 3D ergonomic manikin overlay is currently visible in the viewport.
    pub enabled: bool,
    /// ANSUR II biological sex cohort.
    pub sex: Sex,
    /// Anthropometric population percentile or PCA boundary profile.
    pub profile: ManikinProfile,
    /// Standing or seated manikin stance posture.
    pub posture: PostureMode,
    /// World-space manikin base anchor in mm (floor midpoint standing, seat reference seated).
    pub base_origin_mm: [f64; 3],
    /// Facing heading angle in degrees about world `+Z` (`90°` faces `+Y` toward the origin).
    pub facing_yaw_deg: f64,
    /// Active upper extremity evaluated for IK, reach, RULA/REBA, and hand clearance.
    pub active_arm: ArmSide,
    /// World-space reach and sightline target point in mm.
    pub reach_target_mm: [f64; 3],
    /// Enables 7-DOF Levenberg-Marquardt arm IK toward `reach_target_mm`.
    pub use_ik: bool,
    /// Renders primary and secondary spherical reach envelopes around the active shoulder.
    pub show_reach_envelope: bool,
    /// External handheld load mass in kg.
    pub held_load_kg: f64,
    /// Whether the posture is held statically (> 1 min) or repeated (> 4/min).
    pub repeated_or_static: bool,
    /// Hand-to-object grip coupling quality for REBA and Revised NIOSH (1991).
    pub coupling: CouplingQuality,
    /// Spherical hand/tool clearance radius in mm.
    pub hand_radius_mm: f64,
    /// Forward trunk flexion angle in degrees (`0°` upright).
    #[serde(default)]
    pub trunk_flex_deg: f64,
    /// Forward neck flexion angle in degrees (`0°` upright).
    #[serde(default)]
    pub neck_flex_deg: f64,
    /// NIOSH horizontal lift distance `H` in cm.
    pub niosh_horizontal_cm: f64,
    /// NIOSH vertical hand height `V` in cm.
    pub niosh_vertical_cm: f64,
    /// NIOSH vertical lift travel distance `D` in cm.
    pub niosh_travel_cm: f64,
    /// NIOSH trunk asymmetry angle `A` in degrees.
    pub niosh_asymmetry_deg: f64,
    /// NIOSH average lifting frequency in lifts per minute.
    pub niosh_lifts_per_min: f64,
    /// NIOSH continuous lifting duration in hours.
    pub niosh_duration_hours: f64,
    /// Most recent evaluated ergonomic report, if computed.
    #[serde(skip)]
    pub report: Option<ErgoAnalysisReport>,
}

impl Default for ErgoPanelState {
    fn default() -> Self {
        Self {
            enabled: false,
            sex: Sex::Female,
            profile: ManikinProfile::Percentile50,
            posture: PostureMode::Standing,
            base_origin_mm: [0.0, -550.0, 0.0],
            facing_yaw_deg: 90.0,
            active_arm: ArmSide::Right,
            reach_target_mm: [0.0, 0.0, 950.0],
            use_ik: true,
            show_reach_envelope: true,
            held_load_kg: 2.0,
            repeated_or_static: false,
            coupling: CouplingQuality::Good,
            hand_radius_mm: 45.0,
            trunk_flex_deg: 0.0,
            neck_flex_deg: 0.0,
            niosh_horizontal_cm: 35.0,
            niosh_vertical_cm: 75.0,
            niosh_travel_cm: 25.0,
            niosh_asymmetry_deg: 0.0,
            niosh_lifts_per_min: 1.0,
            niosh_duration_hours: 1.0,
            report: None,
        }
    }
}

#[inline]
fn sanitize_finite(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn sanitize_nonneg_finite(v: f64) -> f64 {
    if v.is_finite() && v >= 0.0 { v } else { 0.0 }
}

impl ErgoPanelState {
    /// Normalizes numeric inputs to finite, domain-valid values while preserving
    /// out-of-range NIOSH semantics handled by [`evaluate_niosh_lift`].
    fn sanitize_inputs(&mut self) {
        self.base_origin_mm = self.base_origin_mm.map(sanitize_finite);
        self.facing_yaw_deg = sanitize_finite(self.facing_yaw_deg);
        self.held_load_kg = sanitize_nonneg_finite(self.held_load_kg);
        self.hand_radius_mm = sanitize_nonneg_finite(self.hand_radius_mm);
        self.trunk_flex_deg = sanitize_finite(self.trunk_flex_deg).clamp(-30.0, 90.0);
        self.neck_flex_deg = sanitize_finite(self.neck_flex_deg).clamp(-45.0, 75.0);
        if self.niosh_horizontal_cm.is_finite() && self.niosh_horizontal_cm < 0.0 {
            self.niosh_horizontal_cm = 0.0;
        }
        if self.niosh_travel_cm.is_finite() {
            self.niosh_travel_cm = self.niosh_travel_cm.abs();
        }
        if self.niosh_asymmetry_deg.is_finite() {
            self.niosh_asymmetry_deg = self.niosh_asymmetry_deg.abs();
        }
        if self.niosh_duration_hours.is_finite() && self.niosh_duration_hours < 0.0 {
            self.niosh_duration_hours = 0.0;
        }
    }
}

impl StudioState {
    /// Opens the Ergonomic Analysis inspector, enables the 3D manikin overlay, auto-places the
    /// reach target at the CAD scene bounding-box center (when bodies exist) with the manikin
    /// positioned in front of the part, and runs [`Self::recompute_ergonomics`].
    pub fn open_ergonomic_analysis(&mut self) {
        if self.exploded_view || self.inspector == InspectorPanel::ExplodedView {
            self.close_explode_panel();
        }
        self.inspector = InspectorPanel::Ergonomics;
        self.ergo.enabled = true;

        if let Some((bmin, bmax)) = self.scene.bounding_box()
            && bmin.iter().chain(bmax.iter()).all(|v| v.is_finite())
        {
            let center = [
                0.5 * (bmin[0] + bmax[0]),
                0.5 * (bmin[1] + bmax[1]),
                0.5 * (bmin[2] + bmax[2]),
            ];
            self.ergo.reach_target_mm = center;
            let z_offset = match self.ergo.posture {
                PostureMode::Standing => 950.0,
                PostureMode::Seated => 450.0,
            };
            self.ergo.base_origin_mm = [center[0], bmin[1] - 450.0, center[2] - z_offset];
            self.ergo.facing_yaw_deg = 90.0;
        }

        self.recompute_ergonomics();
    }

    /// Re-evaluates manikin kinematics, 7-DOF arm IK, reach, sightline occlusion, RULA, REBA,
    /// Revised NIOSH (1991), balance, and spherical hand clearance against the live CAD scene,
    /// synchronizing `self.scene.overlays` when `self.ergo.enabled` is true.
    pub fn recompute_ergonomics(&mut self) {
        self.ergo.sanitize_inputs();
        let spec = ManikinSpec {
            sex: self.ergo.sex,
            profile: self.ergo.profile,
            posture: self.ergo.posture,
            base_origin_mm: self.ergo.base_origin_mm,
            facing_yaw_deg: self.ergo.facing_yaw_deg,
        };
        let mut skeleton = ManikinSkeleton::from_spec(spec);
        skeleton.set_spine_flexion(self.ergo.trunk_flex_deg, self.ergo.neck_flex_deg);

        let ik = if self.ergo.use_ik {
            Some(solve_arm_ik(
                &mut skeleton,
                self.ergo.active_arm,
                self.ergo.reach_target_mm,
                ERGO_IK_MAX_ITER,
            ))
        } else {
            None
        };

        let bvh = SceneBvh::build(&self.scene);
        let reach = evaluate_reach(&skeleton, self.ergo.active_arm, self.ergo.reach_target_mm);
        let sightline = evaluate_sightline(
            skeleton.eye_midpoint(),
            skeleton.forward_dir(),
            self.ergo.reach_target_mm,
            &bvh,
        );

        let rula_input = RulaInput::from_skeleton(
            &skeleton,
            self.ergo.active_arm,
            self.ergo.held_load_kg,
            self.ergo.repeated_or_static,
        );
        let rula = evaluate_rula(&rula_input);

        let reba_input = RebaInput::from_skeleton(
            &skeleton,
            self.ergo.active_arm,
            self.ergo.held_load_kg,
            self.ergo.coupling,
        );
        let reba = evaluate_reba(&reba_input);

        let niosh_input = NioshLiftInput {
            horizontal_cm: self.ergo.niosh_horizontal_cm,
            vertical_cm: self.ergo.niosh_vertical_cm,
            travel_cm: self.ergo.niosh_travel_cm,
            asymmetry_deg: self.ergo.niosh_asymmetry_deg,
            frequency_lifts_per_min: self.ergo.niosh_lifts_per_min,
            duration_hours: self.ergo.niosh_duration_hours,
            coupling: self.ergo.coupling,
            load_kg: self.ergo.held_load_kg,
        };
        let niosh = evaluate_niosh_lift(&niosh_input);

        let hand_pos = match self.ergo.active_arm {
            ArmSide::Left => skeleton.l_hand,
            ArmSide::Right => skeleton.r_hand,
        };
        let balance = evaluate_balance(&skeleton, self.ergo.held_load_kg, Some(hand_pos));
        let clearance = evaluate_sphere_clearance(hand_pos, self.ergo.hand_radius_mm, &bvh);

        self.ergo.report = Some(ErgoAnalysisReport {
            ik,
            reach,
            sightline,
            rula,
            reba,
            niosh,
            balance,
            clearance,
        });

        if self.ergo.enabled {
            self.scene.overlays = build_manikin_overlays(
                &skeleton,
                self.ergo.active_arm,
                Some(rula.grand_score),
                self.ergo.show_reach_envelope,
                Some(self.ergo.reach_target_mm),
                sightline.visible,
            );
        } else {
            self.scene.overlays.clear();
        }
        self.bump_scene_revision();
    }

    /// Disables the 3D ergonomic manikin overlay and clears `self.scene.overlays`.
    pub fn clear_ergonomic_overlay(&mut self) {
        self.ergo.enabled = false;
        self.scene.overlays.clear();
        self.bump_scene_revision();
    }
}

#[cfg(test)]
mod tests {
    use calibr_ergo::ManikinProfile;

    use crate::scenes::default_launch_state;
    use crate::state::InspectorPanel;

    #[test]
    fn open_ergonomic_analysis_evaluates_live_scene_and_emits_overlays() -> Result<(), String> {
        let mut app = default_launch_state();
        assert!(
            !app.scene.bodies.is_empty(),
            "default launch state must contain CAD bodies"
        );

        app.open_ergonomic_analysis();

        assert_eq!(app.inspector, InspectorPanel::Ergonomics);
        assert!(app.ergo.enabled);
        assert!(
            !app.scene.overlays.is_empty(),
            "enabled manikin must emit 3D viewport overlays"
        );

        let report = app.ergo.report.ok_or_else(|| {
            "open_ergonomic_analysis must populate ErgoAnalysisReport".to_string()
        })?;
        assert!(
            (1..=7).contains(&report.rula.grand_score),
            "RULA grand score must be in 1..=7, got {}",
            report.rula.grand_score
        );
        assert!(
            (1..=4).contains(&report.rula.action_level),
            "RULA action level must be in 1..=4, got {}",
            report.rula.action_level
        );
        assert!(
            (1..=15).contains(&report.reba.grand_score),
            "REBA grand score must be in 1..=15, got {}",
            report.reba.grand_score
        );
        assert!(
            report.niosh.rwl_kg.is_finite() && report.niosh.rwl_kg > 0.0,
            "NIOSH RWL must be positive and finite, got {}",
            report.niosh.rwl_kg
        );
        assert!(
            report.clearance.min_surface_distance_mm.is_finite()
                && report.clearance.clearance_mm.is_finite(),
            "hand clearance against non-empty CAD scene must be finite"
        );
        assert!(
            report.ik.is_some(),
            "IK result must be populated when use_ik is true"
        );
        Ok(())
    }

    #[test]
    fn switching_percentile_and_load_updates_scores_deterministically_and_clear_removes_overlays()
    -> Result<(), String> {
        let mut app = default_launch_state();
        app.open_ergonomic_analysis();

        app.ergo.profile = ManikinProfile::Percentile5;
        app.ergo.held_load_kg = 1.0;
        app.ergo.repeated_or_static = false;
        app.recompute_ergonomics();
        let report_p5_light = app
            .ergo
            .report
            .ok_or_else(|| "P5 light report".to_string())?;

        app.ergo.profile = ManikinProfile::Percentile95;
        app.recompute_ergonomics();
        let report_p95_light = app
            .ergo
            .report
            .ok_or_else(|| "P95 light report".to_string())?;

        assert!(
            report_p95_light.reach.secondary_radius_mm > report_p5_light.reach.secondary_radius_mm,
            "95th-percentile manikin must have larger reach envelope than 5th-percentile"
        );

        app.ergo.held_load_kg = 15.0;
        app.ergo.repeated_or_static = true;
        app.recompute_ergonomics();
        let report_p95_heavy = app
            .ergo
            .report
            .ok_or_else(|| "P95 heavy report".to_string())?;

        assert!(
            report_p95_heavy.rula.grand_score >= report_p95_light.rula.grand_score,
            "heavier static load must not lower RULA grand score"
        );
        assert!(
            report_p95_heavy.reba.grand_score > report_p95_light.reba.grand_score,
            "15 kg load must raise REBA grand score over 1 kg load"
        );
        assert!(
            report_p95_heavy.niosh.lifting_index > report_p95_light.niosh.lifting_index,
            "15 kg load must raise NIOSH Lifting Index over 1 kg load"
        );

        // Determinism check: recomputing with identical inputs yields bit-identical report.
        app.recompute_ergonomics();
        let report_p95_heavy_repeat = app.ergo.report.ok_or_else(|| "repeat report".to_string())?;
        assert_eq!(report_p95_heavy, report_p95_heavy_repeat);

        // Clearing overlay disables manikin and removes all overlay lines.
        app.clear_ergonomic_overlay();
        assert!(!app.ergo.enabled);
        assert!(app.scene.overlays.is_empty());
        Ok(())
    }

    #[test]
    fn ergo_spine_flexion_and_niosh_inputs_update_analysis_report_and_arm_overlay()
    -> Result<(), String> {
        use calibr_ergo::ArmSide;

        let mut app = default_launch_state();
        app.open_ergonomic_analysis();
        let baseline = app
            .ergo
            .report
            .ok_or_else(|| "missing baseline ergo report".to_string())?;
        let right_overlays = app.scene.overlays.clone();

        app.ergo.active_arm = ArmSide::Left;
        app.ergo.trunk_flex_deg = 50.0;
        app.ergo.neck_flex_deg = 25.0;
        app.ergo.niosh_horizontal_cm = 55.0;
        app.ergo.niosh_vertical_cm = 30.0;
        app.ergo.niosh_travel_cm = 60.0;
        app.ergo.niosh_asymmetry_deg = 45.0;
        app.ergo.niosh_lifts_per_min = 4.0;
        app.ergo.niosh_duration_hours = 2.0;
        app.recompute_ergonomics();

        let updated = app
            .ergo
            .report
            .ok_or_else(|| "missing updated ergo report".to_string())?;
        assert!(
            updated.rula.score_b > baseline.rula.score_b,
            "trunk and neck flexion must raise RULA score B"
        );
        assert!(
            updated.reba.grand_score > baseline.reba.grand_score,
            "trunk and neck flexion must raise REBA grand score"
        );
        assert!(
            updated.niosh.rwl_kg < baseline.niosh.rwl_kg,
            "harder NIOSH lift geometry/frequency must reduce RWL"
        );
        assert_ne!(
            app.scene.overlays, right_overlays,
            "switching to Left arm and flexing spine must update 3D manikin overlays"
        );
        Ok(())
    }
}
