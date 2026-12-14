//! Analytical benchmarks for ANSUR II anthropometry, 7-DOF IK, RULA/REBA/NIOSH, BVH clearance, and vision.

use cadr::brep::{BrepModel, TessellationLod};
use calibr_ergo::{
    Anthropometry, ArmSide, CouplingQuality, ManikinProfile, ManikinSkeleton, ManikinSpec,
    NioshLiftInput, PostureMode, RebaInput, RulaInput, SaeJ826Package, Sex, build_manikin_overlays,
    compute_sae_j826_eyellipse, evaluate_balance, evaluate_niosh_lift, evaluate_reach,
    evaluate_reba, evaluate_rula, evaluate_sightline, evaluate_sphere_clearance, solve_arm_ik,
};
use calibr_model::BodyId;
use calibr_view::{CadScene, DisplayMaterial, SceneBvh, ViewError};

#[test]
fn ik_7dof_converges_on_three_targets_and_rejects_unreachable() {
    let spec = ManikinSpec {
        sex: Sex::Male,
        profile: ManikinProfile::Percentile50,
        posture: PostureMode::Standing,
        base_origin_mm: [0.0, 0.0, 0.0],
        facing_yaw_deg: 0.0,
    };
    let mut skel = ManikinSkeleton::from_spec(spec);
    let sh = skel.r_shoulder;

    let reachable_targets = [
        [sh[0] + 380.0, sh[1] - 60.0, sh[2] - 180.0],
        [sh[0] + 480.0, sh[1] + 40.0, sh[2] + 30.0],
        [sh[0] + 260.0, sh[1] - 240.0, sh[2] + 320.0],
    ];

    for target in reachable_targets {
        let res = solve_arm_ik(&mut skel, ArmSide::Right, target, 80);
        assert!(
            res.reachable,
            "expected target {target:?} to be reachable, residual={}",
            res.residual_mm
        );
        assert!(
            res.residual_mm < 1e-4,
            "expected residual < 1e-4 mm for {target:?}, got {}",
            res.residual_mm
        );
        assert!(res.angles.is_within_limits());
        for k in 0..3 {
            assert!((skel.r_hand[k] - res.end_effector_mm[k]).abs() < 1e-9);
        }
    }

    let far_target = [sh[0] + 1500.0, sh[1], sh[2] + 200.0];
    let far_res = solve_arm_ik(&mut skel, ArmSide::Right, far_target, 60);
    assert!(!far_res.reachable);
    assert!(far_res.residual_mm > 500.0);
    assert!(far_res.angles.is_within_limits());

    let reach_in = evaluate_reach(&skel, ArmSide::Right, reachable_targets[0]);
    assert!(reach_in.target_in_primary);
    assert!(reach_in.target_in_secondary);

    let reach_out = evaluate_reach(&skel, ArmSide::Right, far_target);
    assert!(!reach_out.target_in_primary);
    assert!(!reach_out.target_in_secondary);

    let bal = evaluate_balance(&skel, 0.0, None);
    assert!(bal.stable);
    assert!(bal.support_margin_mm > 0.0);
}

#[test]
fn rula_neutral_and_extreme_benchmarks() {
    let spec = ManikinSpec {
        sex: Sex::Female,
        profile: ManikinProfile::Percentile50,
        posture: PostureMode::Seated,
        base_origin_mm: [0.0, 0.0, 0.0],
        facing_yaw_deg: 0.0,
    };
    let skel = ManikinSkeleton::from_spec(spec);
    let neutral_in = RulaInput::from_skeleton(&skel, ArmSide::Right, 0.0, false);
    let neutral_res = evaluate_rula(&neutral_in);
    assert!(
        neutral_res.grand_score <= 2,
        "expected neutral RULA <= 2, got {}",
        neutral_res.grand_score
    );
    assert_eq!(neutral_res.action_level, 1);

    let extreme_in = RulaInput {
        upper_arm_flex_deg: 120.0,
        shoulder_raised: true,
        upper_arm_abducted: true,
        arm_supported: false,
        lower_arm_flex_deg: 130.0,
        lower_arm_across_midline: true,
        wrist_flex_deg: 35.0,
        wrist_deviated: true,
        wrist_twist_extreme: true,
        neck_flex_deg: 30.0,
        neck_twisted: true,
        neck_side_bent: true,
        trunk_flex_deg: 70.0,
        trunk_twisted: true,
        trunk_side_bent: true,
        legs_supported: false,
        load_kg: 15.0,
        repeated_or_static: true,
    };
    let extreme_res = evaluate_rula(&extreme_in);
    assert_eq!(extreme_res.grand_score, 7);
    assert_eq!(extreme_res.action_level, 4);
}

#[test]
fn reba_neutral_and_severe_benchmarks() {
    let spec = ManikinSpec {
        sex: Sex::Male,
        profile: ManikinProfile::Percentile50,
        posture: PostureMode::Seated,
        base_origin_mm: [0.0, 0.0, 0.0],
        facing_yaw_deg: 0.0,
    };
    let skel = ManikinSkeleton::from_spec(spec);
    let neutral_in = RebaInput::from_skeleton(&skel, ArmSide::Right, 0.0, CouplingQuality::Good);
    let neutral_res = evaluate_reba(&neutral_in);
    assert!(
        neutral_res.grand_score <= 2,
        "expected neutral REBA <= 2, got {}",
        neutral_res.grand_score
    );

    let severe_in = RebaInput {
        trunk_flex_deg: 65.0,
        trunk_twisted_or_bent: true,
        neck_flex_deg: 30.0,
        neck_twisted_or_bent: true,
        legs_bilateral: false,
        knee_flex_deg: 70.0,
        load_kg: 15.0,
        shock_force: true,
        upper_arm_flex_deg: 110.0,
        shoulder_raised: true,
        upper_arm_abducted: true,
        arm_supported: false,
        lower_arm_flex_deg: 120.0,
        wrist_flex_deg: 30.0,
        wrist_deviated_or_twisted: true,
        coupling: CouplingQuality::Unacceptable,
        activity_score: 2,
    };
    let severe_res = evaluate_reba(&severe_in);
    assert!(
        severe_res.grand_score >= 11,
        "expected severe REBA >= 11, got {}",
        severe_res.grand_score
    );
    assert_eq!(severe_res.risk_level, "Very High");
}

#[test]
fn niosh_1991_optimal_and_asymmetric_benchmarks() {
    let optimal = NioshLiftInput {
        horizontal_cm: 25.0,
        vertical_cm: 75.0,
        travel_cm: 25.0,
        asymmetry_deg: 0.0,
        frequency_lifts_per_min: 0.2,
        duration_hours: 0.5,
        coupling: CouplingQuality::Good,
        load_kg: 15.0,
    };
    let opt_res = evaluate_niosh_lift(&optimal);
    assert!((opt_res.rwl_kg - 23.0).abs() < 1e-9);
    assert!((opt_res.lifting_index - (15.0 / 23.0)).abs() < 1e-9);
    assert_eq!(opt_res.risk_level, "Acceptable");

    let asym = NioshLiftInput {
        horizontal_cm: 40.0,
        vertical_cm: 30.0,
        travel_cm: 50.0,
        asymmetry_deg: 45.0,
        frequency_lifts_per_min: 1.0,
        duration_hours: 1.0,
        coupling: CouplingQuality::Fair,
        load_kg: 12.0,
    };
    let asym_res = evaluate_niosh_lift(&asym);
    let expected_rwl = 23.0
        * (25.0 / 40.0)
        * (1.0 - 0.003 * 45.0)
        * (0.82 + 4.5 / 50.0)
        * (1.0 - 0.0032 * 45.0)
        * 0.94
        * 0.95;
    assert!(
        (asym_res.rwl_kg - expected_rwl).abs() < 1e-6,
        "expected RWL {expected_rwl}, got {}",
        asym_res.rwl_kg
    );
    assert!((asym_res.fm - 0.94).abs() < 1e-12);
    assert!((asym_res.cm - 0.95).abs() < 1e-12);
}

#[test]
fn exact_sphere_clearance_and_bvh_sightline() -> Result<(), ViewError> {
    let mut model = BrepModel::new();
    let solid = model.make_box([500.0, -50.0, 1400.0], [100.0, 100.0, 100.0])?;
    let mut scene = CadScene::new();
    scene.add_solid(
        BodyId(1),
        "ObstacleBox",
        &model,
        solid,
        TessellationLod::Fine,
        DisplayMaterial::aluminum(),
    )?;
    let bvh = SceneBvh::build(&scene);

    // Face clearance: center at x=460 -> exact distance 40.0 mm to x=500 face.
    let clear = evaluate_sphere_clearance([460.0, 0.0, 1450.0], 25.0, &bvh);
    assert!(!clear.collision);
    assert_eq!(clear.closest_body, Some(BodyId(1)));
    assert!((clear.min_surface_distance_mm - 40.0).abs() < 1e-9);
    assert!((clear.clearance_mm - 15.0).abs() < 1e-9);

    // Colliding sphere: center at x=485, r=25 -> clearance = -10.0 mm.
    let hit = evaluate_sphere_clearance([485.0, 0.0, 1450.0], 25.0, &bvh);
    assert!(hit.collision);
    assert!((hit.min_surface_distance_mm - 15.0).abs() < 1e-9);
    assert!((hit.clearance_mm + 10.0).abs() < 1e-9);

    // Edge distance: center at (497, -54, 1450) -> 3-4-5 triangle to edge (500, -50, 1450).
    let edge = evaluate_sphere_clearance([497.0, -54.0, 1450.0], 4.0, &bvh);
    assert!(!edge.collision);
    assert!((edge.min_surface_distance_mm - 5.0).abs() < 1e-9);
    assert!((edge.clearance_mm - 1.0).abs() < 1e-9);

    // Occluded sightline through the box at x = 500.
    let occ = evaluate_sightline(
        [0.0, 0.0, 1450.0],
        [1.0, 0.0, 0.0],
        [800.0, 0.0, 1450.0],
        &bvh,
    );
    assert!(!occ.visible);
    assert_eq!(occ.occluder_body, Some(BodyId(1)));
    let hit_dist = occ.hit_distance_mm.ok_or(ViewError::EmptyScene)?;
    assert!((hit_dist - 500.0).abs() < 1e-6);

    // Unoccluded sightline passing above the box.
    let vis = evaluate_sightline(
        [0.0, 0.0, 1450.0],
        [1.0, 0.0, 0.0],
        [800.0, 0.0, 1600.0],
        &bvh,
    );
    assert!(vis.visible);
    assert_eq!(vis.occluder_body, None);
    assert!(vis.in_optimal_cone);
    assert!(vis.in_comfortable_cone);

    // SAE J826 eyellipse & overlay smoke check.
    let anthro = Anthropometry::from_ansur2(Sex::Male, ManikinProfile::Percentile50);
    let eye = compute_sae_j826_eyellipse(
        &SaeJ826Package {
            h_point_mm: [0.0, 0.0, 350.0],
            torso_recline_deg: 24.0,
            seat_track_travel_mm: 200.0,
        },
        &anthro,
    );
    assert!(eye.center_mm[2] > 900.0);
    assert!((eye.left_eye_mm[1] - eye.right_eye_mm[1] - 63.0).abs() < 1e-9);

    let skel = ManikinSkeleton::from_spec(ManikinSpec {
        sex: Sex::Male,
        profile: ManikinProfile::Percentile50,
        posture: PostureMode::Standing,
        base_origin_mm: [0.0, 0.0, 0.0],
        facing_yaw_deg: 0.0,
    });
    let overlays = build_manikin_overlays(
        &skel,
        ArmSide::Right,
        Some(2),
        true,
        Some([800.0, 0.0, 1600.0]),
        true,
    );
    assert!(overlays.len() > 150);

    Ok(())
}

#[test]
fn ansur2_percentiles_and_pca_boundary_ordering() {
    for sex in [Sex::Female, Sex::Male] {
        let p5 = Anthropometry::from_ansur2(sex, ManikinProfile::Percentile5);
        let p50 = Anthropometry::from_ansur2(sex, ManikinProfile::Percentile50);
        let p95 = Anthropometry::from_ansur2(sex, ManikinProfile::Percentile95);

        assert!(p5.stature_mm < p50.stature_mm && p50.stature_mm < p95.stature_mm);
        assert!(
            p5.sitting_height_mm < p50.sitting_height_mm
                && p50.sitting_height_mm < p95.sitting_height_mm
        );
        assert!(
            p5.eye_height_sitting_mm < p50.eye_height_sitting_mm
                && p50.eye_height_sitting_mm < p95.eye_height_sitting_mm
        );
        assert!(
            p5.shoulder_height_sitting_mm < p50.shoulder_height_sitting_mm
                && p50.shoulder_height_sitting_mm < p95.shoulder_height_sitting_mm
        );
        assert!(
            p5.acromial_breadth_mm < p50.acromial_breadth_mm
                && p50.acromial_breadth_mm < p95.acromial_breadth_mm
        );
        assert!(p5.upper_arm_mm < p50.upper_arm_mm && p50.upper_arm_mm < p95.upper_arm_mm);
        assert!(p5.forearm_mm < p50.forearm_mm && p50.forearm_mm < p95.forearm_mm);
        assert!(p5.hand_length_mm < p50.hand_length_mm && p50.hand_length_mm < p95.hand_length_mm);
        assert!(p5.thigh_mm < p50.thigh_mm && p50.thigh_mm < p95.thigh_mm);
        assert!(p5.shank_mm < p50.shank_mm && p50.shank_mm < p95.shank_mm);
        assert!(p5.foot_length_mm < p50.foot_length_mm && p50.foot_length_mm < p95.foot_length_mm);
        assert!(p5.body_mass_kg < p50.body_mass_kg && p50.body_mass_kg < p95.body_mass_kg);
    }

    let tall_slender = Anthropometry::from_ansur2(
        Sex::Male,
        ManikinProfile::BoundaryPca {
            z_stature: 2.0,
            z_bmi: -1.5,
            z_proportion: 0.0,
        },
    );
    let short_heavy = Anthropometry::from_ansur2(
        Sex::Male,
        ManikinProfile::BoundaryPca {
            z_stature: -2.0,
            z_bmi: 2.0,
            z_proportion: 0.0,
        },
    );
    let long_torso_short_arm = Anthropometry::from_ansur2(
        Sex::Male,
        ManikinProfile::BoundaryPca {
            z_stature: 0.0,
            z_bmi: 0.0,
            z_proportion: 2.0,
        },
    );
    let median = Anthropometry::from_ansur2(Sex::Male, ManikinProfile::Percentile50);

    assert!(tall_slender.stature_mm > short_heavy.stature_mm);
    assert!(short_heavy.body_mass_kg > tall_slender.body_mass_kg);
    assert!(long_torso_short_arm.sitting_height_mm > median.sitting_height_mm);
    assert!(long_torso_short_arm.upper_arm_mm < median.upper_arm_mm);
    assert!(long_torso_short_arm.forearm_mm < median.forearm_mm);
}

#[test]
fn build_manikin_overlays_switches_reach_envelope_between_left_and_right_arm() {
    let skel = ManikinSkeleton::from_spec(ManikinSpec {
        sex: Sex::Female,
        profile: ManikinProfile::Percentile50,
        posture: PostureMode::Standing,
        base_origin_mm: [0.0, 0.0, 0.0],
        facing_yaw_deg: 90.0,
    });
    let left_lines = build_manikin_overlays(&skel, ArmSide::Left, Some(2), true, None, true);
    let right_lines = build_manikin_overlays(&skel, ArmSide::Right, Some(2), true, None, true);
    assert_eq!(left_lines.len(), right_lines.len());

    // Reach envelope sphere segments begin at index 18 (after 18 skeleton link segments).
    let left_env_x_avg: f64 =
        left_lines[18..].iter().map(|l| l.start[0]).sum::<f64>() / (left_lines[18..].len() as f64);
    let right_env_x_avg: f64 = right_lines[18..].iter().map(|l| l.start[0]).sum::<f64>()
        / (right_lines[18..].len() as f64);

    assert!(
        (left_env_x_avg - skel.l_shoulder[0]).abs() < 1e-6,
        "left reach envelope must center on l_shoulder"
    );
    assert!(
        (right_env_x_avg - skel.r_shoulder[0]).abs() < 1e-6,
        "right reach envelope must center on r_shoulder"
    );
    assert!(
        (left_env_x_avg - right_env_x_avg).abs() > 200.0,
        "left and right shoulder reach spheres must be separated laterally"
    );
}

#[test]
fn spine_and_neck_flexion_kinematics_updates_torso_head_and_rula_reba() {
    let spec = ManikinSpec {
        sex: Sex::Male,
        profile: ManikinProfile::Percentile50,
        posture: PostureMode::Standing,
        base_origin_mm: [0.0, 0.0, 0.0],
        facing_yaw_deg: 0.0,
    };
    let upright = ManikinSkeleton::from_spec(spec);
    let mut flexed = upright;
    flexed.set_spine_flexion(45.0, 25.0);

    // Facing +X (yaw = 0 deg): forward trunk flexion moves thorax/head/hands toward +X and lower Z.
    assert!(flexed.thorax[0] > upright.thorax[0] + 150.0);
    assert!(flexed.thorax[2] < upright.thorax[2] - 80.0);
    assert!(flexed.head[0] > flexed.thorax[0]);
    assert!((flexed.trunk_flex_deg - 45.0).abs() < 1e-9);
    assert!((flexed.neck_flex_deg - 25.0).abs() < 1e-9);

    let rula_up = evaluate_rula(&RulaInput::from_skeleton(
        &upright,
        ArmSide::Right,
        2.0,
        false,
    ));
    let rula_flx = evaluate_rula(&RulaInput::from_skeleton(
        &flexed,
        ArmSide::Right,
        2.0,
        false,
    ));
    assert!(rula_flx.score_b > rula_up.score_b);

    let reba_up = evaluate_reba(&RebaInput::from_skeleton(
        &upright,
        ArmSide::Right,
        2.0,
        CouplingQuality::Good,
    ));
    let reba_flx = evaluate_reba(&RebaInput::from_skeleton(
        &flexed,
        ArmSide::Right,
        2.0,
        CouplingQuality::Good,
    ));
    assert!(reba_flx.grand_score > reba_up.grand_score);
}
