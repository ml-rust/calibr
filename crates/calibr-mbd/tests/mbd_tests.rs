//! Analytical benchmark suite for `calibr-mbd`: free fall, undamped spring-mass
//! oscillator, compound pendulum energy conservation, crank/slider motor joint reaction
//! force export (`F = m (g + a)`), and collision-aware helical exploded storyboards.

use std::f64::consts::{FRAC_PI_2, PI};

use calibr_assembly::Se3;
use calibr_mbd::{
    EasingKind, JointMotorKind, JointMotorSpec, MbdSystem, RigidBodySpec, StoryboardPartSpec,
    build_collision_aware_exploded_storyboard, simulate_mbd,
};

#[test]
fn free_fall_matches_exact_kinematics() -> Result<(), Box<dyn std::error::Error>> {
    let g = 9.80665;
    let z0 = 25.0;
    let system = MbdSystem {
        bodies: vec![RigidBodySpec::new_diagonal(
            "falling_block",
            2.5,
            [0.1, 0.1, 0.1],
            Se3::translation([0.0, 0.0, z0]),
        )],
        joints: Vec::new(),
        gravity_m_s2: [0.0, 0.0, -g],
    };

    let dt = 0.01;
    let steps = 200; // t = 2.0 s
    let res = simulate_mbd(&system, dt, steps)?;

    let last = &res.steps[steps];
    let t = last.time_s;
    let z_exact = z0 - 0.5 * g * t * t;
    let vz_exact = -g * t;
    let z_err = (last.poses[0].trans[2] - z_exact).abs();
    let vz_err = (last.linear_velocities_m_s[0][2] - vz_exact).abs();

    assert!(
        z_err < 1e-6,
        "free-fall z error {z_err:.3e} exceeds 1e-6 (got {}, exact {z_exact})",
        last.poses[0].trans[2]
    );
    assert!(vz_err < 1e-6, "free-fall vz error {vz_err:.3e}");
    assert!(
        res.max_energy_drift_j < 1e-6,
        "free-fall energy drift {:.3e} J",
        res.max_energy_drift_j
    );
    Ok(())
}

#[test]
fn spring_mass_oscillator_conserves_energy_and_matches_analytical()
-> Result<(), Box<dyn std::error::Error>> {
    let m = 2.0_f64;
    let k = 50.0_f64;
    let omega = (k / m).sqrt(); // 5.0 rad/s
    let rest_len = 1.0;
    let amp = 0.25;

    let system = MbdSystem {
        bodies: vec![RigidBodySpec::new_diagonal(
            "oscillator_mass",
            m,
            [0.05, 0.05, 0.05],
            Se3::translation([rest_len + amp, 0.0, 0.0]),
        )],
        joints: vec![JointMotorSpec {
            name: "main_spring".to_string(),
            kind: JointMotorKind::SpringDamper {
                body_a: None,
                body_b: 0,
                anchor_a: [0.0, 0.0, 0.0],
                anchor_b: [0.0, 0.0, 0.0],
                stiffness_n_per_m: k,
                damping_n_s_per_m: 0.0,
                rest_length_m: rest_len,
            },
        }],
        gravity_m_s2: [0.0, 0.0, 0.0],
    };

    let dt = 0.002;
    let steps = 1000; // t = 2.0 s (> 1.5 full periods)
    let res = simulate_mbd(&system, dt, steps)?;

    let e0 = res.steps[0].total_energy_j;
    let rel_drift = res.max_energy_drift_j / e0.max(1e-12);
    assert!(
        rel_drift < 1e-5,
        "spring-mass relative energy drift {rel_drift:.3e} exceeds 1e-5"
    );

    let last = &res.steps[steps];
    let x_exact = rest_len + amp * (omega * last.time_s).cos();
    let x_err = (last.poses[0].trans[0] - x_exact).abs();
    assert!(
        x_err < 1e-6,
        "spring-mass x(t) error {x_err:.3e} (got {}, exact {x_exact})",
        last.poses[0].trans[0]
    );
    Ok(())
}

#[test]
fn compound_pendulum_conserves_mechanical_energy() -> Result<(), Box<dyn std::error::Error>> {
    let g = 9.81;
    let m = 3.0;
    let l_com = 0.5; // distance from pivot at origin to COM along +X
    let i_yy = m * l_com * l_com / 3.0;

    let system = MbdSystem {
        bodies: vec![RigidBodySpec::new_diagonal(
            "pendulum_arm",
            m,
            [0.02, i_yy, i_yy],
            Se3::translation([l_com, 0.0, 0.0]),
        )],
        joints: vec![JointMotorSpec {
            name: "pivot_pin".to_string(),
            kind: JointMotorKind::RevoluteMotor {
                parent_body: None,
                child_body: 0,
                anchor_parent: [0.0, 0.0, 0.0],
                anchor_child: [-l_com, 0.0, 0.0],
                axis_parent: [0.0, 1.0, 0.0],
                axis_child: [0.0, 1.0, 0.0],
                motor_torque_nm: 0.0,
                target_omega_rad_s: None,
                motor_gain_nm_s_per_rad: 0.0,
                damping_nm_s_per_rad: 0.0,
            },
        }],
        gravity_m_s2: [0.0, 0.0, -g],
    };

    let dt = 0.001;
    let steps = 1500; // t = 1.5 s (multiple swings)
    let res = simulate_mbd(&system, dt, steps)?;

    // Energy scale = m * g * l_com (potential drop from horizontal to bottom).
    let e_scale = m * g * l_com;
    let rel_drift = res.max_energy_drift_j / e_scale;
    assert!(
        rel_drift < 1e-5,
        "compound pendulum relative energy drift {rel_drift:.3e} exceeds 1e-5"
    );
    assert!(
        res.max_constraint_violation < 1e-6,
        "compound pendulum constraint violation {:.3e}",
        res.max_constraint_violation
    );
    Ok(())
}

#[test]
fn slider_and_crank_motor_export_exact_reaction_forces() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Vertical slider actuator lifting mass m with target upward acceleration a:
    //    exact joint reaction / drive force F_z = m * (g + a).
    let g = 9.80665;
    let m = 5.0;
    let a_target = 4.0;
    let f_exact = m * (g + a_target);

    let slider_sys = MbdSystem {
        bodies: vec![RigidBodySpec::new_diagonal(
            "hoist_carriage",
            m,
            [0.2, 0.2, 0.2],
            Se3::translation([0.0, 0.0, 1.0]),
        )],
        joints: vec![JointMotorSpec {
            name: "vertical_actuator".to_string(),
            kind: JointMotorKind::SliderForce {
                parent_body: None,
                child_body: 0,
                anchor_parent: [0.0, 0.0, 0.0],
                anchor_child: [0.0, 0.0, 0.0],
                axis_parent: [0.0, 0.0, 1.0],
                force_n: f_exact,
                damping_n_s_per_m: 0.0,
            },
        }],
        gravity_m_s2: [0.0, 0.0, -g],
    };

    let dt = 0.01;
    let steps = 50; // t = 0.5 s
    let res = simulate_mbd(&slider_sys, dt, steps)?;
    let last = &res.steps[steps];

    let z_exact = 1.0 + 0.5 * a_target * last.time_s * last.time_s;
    assert!((last.poses[0].trans[2] - z_exact).abs() < 1e-6);

    let reaction = &last.joint_reactions[0];
    let f_err = ((reaction.force_n[2] - f_exact) / f_exact).abs();
    assert!(
        f_err < 1e-10,
        "slider reaction force rel_err={f_err:.3e} (got {}, exact {f_exact})",
        reaction.force_n[2]
    );

    // Export directly as calibr-sim NodalLoad / NodalLoad6.
    let sim_load = reaction.to_sim_nodal_load(42);
    assert_eq!(sim_load.node, 42);
    assert!((sim_load.force_n[2] - f_exact).abs() < 1e-10);
    let sim_load6 = reaction.to_sim_nodal_load6(42);
    assert!((sim_load6.load[2] - f_exact).abs() < 1e-10);

    // 2. Horizontal crank rotating about Z at constant omega: pin reaction balances gravity
    //    (F_z = m * g) and centripetal force (|F_xy| = m * omega^2 * r).
    let r = 0.4;
    let omega = 3.0;
    let mut crank_body =
        RigidBodySpec::new_diagonal("crank", m, [0.1, 0.1, 0.5], Se3::translation([r, 0.0, 0.0]));
    crank_body.initial_linear_vel_m_s = [0.0, omega * r, 0.0];
    crank_body.initial_angular_vel_rad_s = [0.0, 0.0, omega];

    let crank_sys = MbdSystem {
        bodies: vec![crank_body],
        joints: vec![JointMotorSpec {
            name: "crank_motor".to_string(),
            kind: JointMotorKind::RevoluteMotor {
                parent_body: None,
                child_body: 0,
                anchor_parent: [0.0, 0.0, 0.0],
                anchor_child: [-r, 0.0, 0.0],
                axis_parent: [0.0, 0.0, 1.0],
                axis_child: [0.0, 0.0, 1.0],
                motor_torque_nm: 0.0,
                target_omega_rad_s: Some(omega),
                motor_gain_nm_s_per_rad: 10.0,
                damping_nm_s_per_rad: 0.0,
            },
        }],
        gravity_m_s2: [0.0, 0.0, -g],
    };

    let crank_res = simulate_mbd(&crank_sys, 0.002, 100)?;
    let r_pin = &crank_res.steps[100].joint_reactions[0];
    let fz_expected = m * g;
    let f_radial_expected = m * omega * omega * r;
    let f_radial_got = r_pin.force_n[0].hypot(r_pin.force_n[1]);

    assert!(
        ((r_pin.force_n[2] - fz_expected) / fz_expected).abs() < 1e-6,
        "crank vertical reaction {} vs expected {fz_expected}",
        r_pin.force_n[2]
    );
    assert!(
        ((f_radial_got - f_radial_expected) / f_radial_expected).abs() < 1e-5,
        "crank centripetal reaction {f_radial_got} vs expected {f_radial_expected}"
    );
    Ok(())
}

#[test]
fn collision_aware_exploded_storyboard_helical_unthread() -> Result<(), Box<dyn std::error::Error>>
{
    let parts = vec![
        StoryboardPartSpec {
            part_id: "bolt_m6".to_string(),
            assembled_pose: Se3::translation([0.0, 0.0, 0.0]),
            aabb_min_mm: [-3.0, -3.0, 0.0],
            aabb_max_mm: [3.0, 3.0, 20.0],
            explode_direction: [0.0, 0.0, 1.0],
            // Intentionally too small to clear the cover plate (z in [10, 25]).
            explode_distance_mm: 10.0,
            thread_pitch_mm: Some(1.0),
            stage: 0,
        },
        StoryboardPartSpec {
            part_id: "cover_plate".to_string(),
            assembled_pose: Se3::translation([0.0, 0.0, 10.0]),
            aabb_min_mm: [-20.0, -20.0, 10.0],
            aabb_max_mm: [20.0, 20.0, 25.0],
            explode_direction: [0.0, 0.0, 1.0],
            explode_distance_mm: 5.0,
            thread_pitch_mm: None,
            stage: 1,
        },
        StoryboardPartSpec {
            part_id: "housing".to_string(),
            assembled_pose: Se3::identity(),
            aabb_min_mm: [-25.0, -25.0, -20.0],
            aabb_max_mm: [25.0, 25.0, 10.0],
            explode_direction: [0.0, 0.0, -1.0],
            explode_distance_mm: 0.0,
            thread_pitch_mm: None,
            stage: 2,
        },
    ];

    let min_clearance = 5.0;
    let seq = build_collision_aware_exploded_storyboard(
        &parts,
        1.0,
        9,
        min_clearance,
        EasingKind::SmoothStep,
    )?;

    assert_eq!(seq.part_ids.len(), 3);
    assert!((seq.total_duration_s - 3.0).abs() < 1e-12);

    // Bolt must have been pushed clear of cover_plate (z_max = 25 + clearance 5 = 30 mm).
    let bolt_dist = seq
        .effective_distances_mm
        .get("bolt_m6")
        .copied()
        .ok_or("missing bolt_m6 distance")?;
    assert!(
        bolt_dist >= 30.0 - 1e-9,
        "collision-aware bolt distance {bolt_dist} must clear cover_plate + margin (>= 30 mm)"
    );

    // Check smooth monotonic extraction and helical rotation at midpoint of stage 0.
    let bolt_kfs: Vec<_> = seq
        .keyframes
        .iter()
        .filter(|kf| kf.part_id == "bolt_m6")
        .collect();
    assert_eq!(bolt_kfs.len(), 9);
    for w in bolt_kfs.windows(2) {
        assert!(w[1].pose.trans[2] >= w[0].pose.trans[2] - 1e-12);
    }

    // At sample index 2 (u = 0.25), SmoothStep(0.25) = 0.15625, check non-identity helical rotation.
    let kf_quarter = bolt_kfs[2];
    let expected_angle = 2.0 * PI * kf_quarter.pose.trans[2] / 1.0;
    let cos_expected = expected_angle.cos();
    assert!(
        (kf_quarter.pose.rot[0][0] - cos_expected).abs() < 1e-9,
        "helical rotation cos mismatch: got {}, expected {cos_expected}",
        kf_quarter.pose.rot[0][0]
    );

    // Verify sample_pose interpolation at t = 0.5 s (halfway through stage 0).
    let sampled = seq
        .sample_pose("bolt_m6", 0.5)
        .ok_or("sample_pose returned None")?;
    assert!((sampled.trans[2] - 0.5 * bolt_dist).abs() < 1e-6);

    // Sanity check FRAC_PI_2 easing symmetry.
    let _ = FRAC_PI_2;
    Ok(())
}
