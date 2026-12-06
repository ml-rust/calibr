//! 3D rigid-body multi-body dynamics (MBD) solver with RK4 time integration,
//! exact Index-1 Newton-Euler joint constraints, energy accounting, and exportable
//! `calibr-sim` joint reaction boundary loads.

use calibr_assembly::Se3;
use calibr_sim::{NodalLoad, NodalLoad6};
use serde::{Deserialize, Serialize};

use crate::error::{
    MbdError, add3, cross3, dot3, mul_mat3, mul_mat3_vec3, norm3, normalize3, orthonormal_basis,
    orthonormalize_rot, scale3, skew3, solve_dense_linear_system, sub3, transpose3,
};

/// Rigid body inertial and initial kinematic specification in consistent SI units
/// (`m`, `kg`, `s`, `N`, `N*m`, `rad`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RigidBodySpec {
    /// Human-readable body identifier.
    pub name: String,
    /// Total mass in kilograms (`> 0` for dynamic bodies).
    pub mass_kg: f64,
    /// Symmetric positive-definite 3x3 inertia tensor about the center of mass in body frame (`kg*m^2`).
    pub inertia_body_kg_m2: [[f64; 3]; 3],
    /// Initial world pose `SE(3)` (rotation `SO(3)` and center-of-mass translation in meters).
    pub initial_pose: Se3,
    /// Initial world-frame linear velocity in `m/s`.
    pub initial_linear_vel_m_s: [f64; 3],
    /// Initial world-frame angular velocity in `rad/s`.
    pub initial_angular_vel_rad_s: [f64; 3],
    /// When `true`, the body is fixed to ground with zero acceleration.
    pub is_fixed: bool,
}

impl RigidBodySpec {
    /// Constructs a dynamic rigid body with diagonal body-frame inertia `[Ixx, Iyy, Izz]`.
    #[must_use]
    pub fn new_diagonal(
        name: impl Into<String>,
        mass_kg: f64,
        inertia_diag_kg_m2: [f64; 3],
        initial_pose: Se3,
    ) -> Self {
        Self {
            name: name.into(),
            mass_kg,
            inertia_body_kg_m2: [
                [inertia_diag_kg_m2[0], 0.0, 0.0],
                [0.0, inertia_diag_kg_m2[1], 0.0],
                [0.0, 0.0, inertia_diag_kg_m2[2]],
            ],
            initial_pose,
            initial_linear_vel_m_s: [0.0; 3],
            initial_angular_vel_rad_s: [0.0; 3],
            is_fixed: false,
        }
    }
}

/// Mechanical joint, actuator, or compliant coupling between two bodies (or ground and a body).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum JointMotorKind {
    /// 1-DOF revolute pin joint with optional drive torque, velocity-servo motor, and rotary damping.
    RevoluteMotor {
        /// Parent body index (`None` attaches to inertial ground).
        parent_body: Option<usize>,
        /// Child body index.
        child_body: usize,
        /// Joint anchor in parent local frame (or world frame when `parent_body` is `None`), in meters.
        anchor_parent: [f64; 3],
        /// Joint anchor in child local frame, in meters.
        anchor_child: [f64; 3],
        /// Revolution axis in parent local frame (or world frame when `parent_body` is `None`).
        axis_parent: [f64; 3],
        /// Revolution axis in child local frame.
        axis_child: [f64; 3],
        /// Constant applied motor torque about the revolution axis in `N*m`.
        motor_torque_nm: f64,
        /// Optional target angular velocity `omega` in `rad/s` for proportional velocity control.
        target_omega_rad_s: Option<f64>,
        /// Proportional velocity-servo gain in `N*m*s/rad` (`>= 0`).
        motor_gain_nm_s_per_rad: f64,
        /// Viscous rotational damping in `N*m*s/rad` (`>= 0`).
        damping_nm_s_per_rad: f64,
    },
    /// 1-DOF prismatic slider joint with applied axial force and linear viscous damping.
    SliderForce {
        /// Parent body index (`None` attaches to inertial ground).
        parent_body: Option<usize>,
        /// Child body index.
        child_body: usize,
        /// Reference anchor in parent local frame (or world frame when `parent_body` is `None`), in meters.
        anchor_parent: [f64; 3],
        /// Reference anchor in child local frame, in meters.
        anchor_child: [f64; 3],
        /// Sliding direction axis in parent local frame (or world frame when `parent_body` is `None`).
        axis_parent: [f64; 3],
        /// Applied axial actuator force along `axis_parent` in Newtons.
        force_n: f64,
        /// Linear viscous damping along the slider axis in `N*s/m` (`>= 0`).
        damping_n_s_per_m: f64,
    },
    /// Point-to-point linear translational spring-damper force element.
    SpringDamper {
        /// First body index (`None` attaches to inertial ground).
        body_a: Option<usize>,
        /// Second body index.
        body_b: usize,
        /// Attachment point in `body_a` local frame (or world frame if `None`), in meters.
        anchor_a: [f64; 3],
        /// Attachment point in `body_b` local frame, in meters.
        anchor_b: [f64; 3],
        /// Linear spring stiffness `k` in `N/m` (`>= 0`).
        stiffness_n_per_m: f64,
        /// Linear viscous damping `c` in `N*s/m` (`>= 0`).
        damping_n_s_per_m: f64,
        /// Unstretched free length `L_0` in meters (`>= 0`).
        rest_length_m: f64,
    },
}

/// Named joint or actuator entry in an [`MbdSystem`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointMotorSpec {
    /// Human-readable joint or actuator name.
    pub name: String,
    /// Mechanical joint/actuator definition.
    pub kind: JointMotorKind,
}

/// Complete multi-body dynamics system definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MbdSystem {
    /// Rigid bodies indexed by `0..bodies.len()`.
    pub bodies: Vec<RigidBodySpec>,
    /// Joints, motors, and spring-dampers acting on `bodies`.
    pub joints: Vec<JointMotorSpec>,
    /// Uniform gravitational acceleration vector `[gx, gy, gz]` in `m/s^2`.
    pub gravity_m_s2: [f64; 3],
}

impl Default for MbdSystem {
    fn default() -> Self {
        Self {
            bodies: Vec::new(),
            joints: Vec::new(),
            gravity_m_s2: [0.0, 0.0, -9.80665],
        }
    }
}

/// World-frame joint reaction force and torque exerted by the parent (or ground) on the child body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointReactionForce {
    /// Index of the joint in `MbdSystem::joints`.
    pub joint_index: usize,
    /// Name of the joint.
    pub joint_name: String,
    /// Simulation timestamp in seconds.
    pub time_s: f64,
    /// World-frame reaction force `[Fx, Fy, Fz]` in Newtons.
    pub force_n: [f64; 3],
    /// World-frame reaction torque `[Tx, Ty, Tz]` in `N*m`.
    pub torque_nm: [f64; 3],
}

impl JointReactionForce {
    /// Exports this joint reaction force directly as a `calibr-sim` 3-DOF [`NodalLoad`] in Newtons.
    #[must_use]
    pub const fn to_sim_nodal_load(&self, node: usize) -> NodalLoad {
        NodalLoad {
            node,
            force_n: self.force_n,
        }
    }

    /// Exports this joint reaction force and torque as a `calibr-sim` 6-DOF [`NodalLoad6`]
    /// (`[Fx, Fy, Fz]` in `N`, `[Mx, My, Mz]` converted to `N*mm`).
    #[must_use]
    pub fn to_sim_nodal_load6(&self, node: usize) -> NodalLoad6 {
        NodalLoad6 {
            node,
            load: [
                self.force_n[0],
                self.force_n[1],
                self.force_n[2],
                self.torque_nm[0] * 1000.0,
                self.torque_nm[1] * 1000.0,
                self.torque_nm[2] * 1000.0,
            ],
        }
    }
}

/// Snapshot of system kinematics, mechanical energy, and joint reactions at one time step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MbdTimeStep {
    /// Simulation time in seconds.
    pub time_s: f64,
    /// World `SE(3)` pose per body (translation in meters).
    pub poses: Vec<Se3>,
    /// World linear velocity per body in `m/s`.
    pub linear_velocities_m_s: Vec<[f64; 3]>,
    /// World angular velocity per body in `rad/s`.
    pub angular_velocities_rad_s: Vec<[f64; 3]>,
    /// Total system kinetic energy (translational + rotational) in Joules.
    pub kinetic_energy_j: f64,
    /// Total system potential energy (gravitational + elastic springs) in Joules.
    pub potential_energy_j: f64,
    /// Total mechanical energy `KE + PE` in Joules.
    pub total_energy_j: f64,
    /// Joint reaction forces and torques at this instant.
    pub joint_reactions: Vec<JointReactionForce>,
}

/// Complete trajectory and energy diagnostics returned by [`simulate_mbd`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MbdSimulationResult {
    /// Time history including initial state (`t = 0`) through `steps * dt_s`.
    pub steps: Vec<MbdTimeStep>,
    /// Maximum absolute drift `|E(t) - E(0)|` in Joules across the trajectory.
    pub max_energy_drift_j: f64,
    /// Maximum positional/rotational constraint violation magnitude across the trajectory.
    pub max_constraint_violation: f64,
}

#[derive(Clone)]
struct BodyState {
    pos: [f64; 3],
    rot: [[f64; 3]; 3],
    vel: [f64; 3],
    omega: [f64; 3],
}

struct AccelEval {
    lin_acc: Vec<[f64; 3]>,
    ang_acc: Vec<[f64; 3]>,
    reactions: Vec<JointReactionForce>,
    max_violation: f64,
}

fn validate_system(system: &MbdSystem) -> Result<(), MbdError> {
    if system.bodies.is_empty() {
        return Err(MbdError::InvalidParameter(
            "MbdSystem must contain at least one RigidBodySpec".to_string(),
        ));
    }
    if !system.gravity_m_s2.iter().all(|g| g.is_finite()) {
        return Err(MbdError::InvalidParameter(
            "gravity_m_s2 must be finite".to_string(),
        ));
    }
    let n = system.bodies.len();
    for (bi, b) in system.bodies.iter().enumerate() {
        if !b.is_fixed && (!b.mass_kg.is_finite() || b.mass_kg <= 0.0) {
            return Err(MbdError::InvalidParameter(format!(
                "dynamic body {bi} ('{}') mass_kg must be finite and > 0",
                b.name
            )));
        }
        for row in &b.inertia_body_kg_m2 {
            for &entry in row {
                if !entry.is_finite() {
                    return Err(MbdError::InvalidParameter(format!(
                        "body {bi} inertia tensor contains non-finite entry"
                    )));
                }
            }
        }
    }
    for (ji, j) in system.joints.iter().enumerate() {
        match &j.kind {
            JointMotorKind::RevoluteMotor {
                parent_body,
                child_body,
                axis_parent,
                axis_child,
                ..
            } => {
                if *child_body >= n {
                    return Err(MbdError::InvalidParameter(format!(
                        "joint {ji} child_body {child_body} >= {n}"
                    )));
                }
                if let Some(p) = parent_body
                    && (*p >= n || *p == *child_body)
                {
                    return Err(MbdError::InvalidParameter(format!(
                        "joint {ji} invalid parent_body {p}"
                    )));
                }
                normalize3(*axis_parent, "revolute axis_parent")?;
                normalize3(*axis_child, "revolute axis_child")?;
            }
            JointMotorKind::SliderForce {
                parent_body,
                child_body,
                axis_parent,
                ..
            } => {
                if *child_body >= n {
                    return Err(MbdError::InvalidParameter(format!(
                        "joint {ji} child_body {child_body} >= {n}"
                    )));
                }
                if let Some(p) = parent_body
                    && (*p >= n || *p == *child_body)
                {
                    return Err(MbdError::InvalidParameter(format!(
                        "joint {ji} invalid parent_body {p}"
                    )));
                }
                normalize3(*axis_parent, "slider axis_parent")?;
            }
            JointMotorKind::SpringDamper {
                body_a,
                body_b,
                stiffness_n_per_m,
                damping_n_s_per_m,
                rest_length_m,
                ..
            } => {
                if *body_b >= n {
                    return Err(MbdError::InvalidParameter(format!(
                        "spring {ji} body_b {body_b} >= {n}"
                    )));
                }
                if let Some(a) = body_a
                    && (*a >= n || *a == *body_b)
                {
                    return Err(MbdError::InvalidParameter(format!(
                        "spring {ji} invalid body_a {a}"
                    )));
                }
                if !stiffness_n_per_m.is_finite()
                    || *stiffness_n_per_m < 0.0
                    || !damping_n_s_per_m.is_finite()
                    || *damping_n_s_per_m < 0.0
                    || !rest_length_m.is_finite()
                    || *rest_length_m < 0.0
                {
                    return Err(MbdError::InvalidParameter(format!(
                        "spring {ji} stiffness, damping, and rest_length_m must be finite and >= 0"
                    )));
                }
            }
        }
    }
    Ok(())
}

fn world_anchor_and_vel(
    states: &[BodyState],
    body: Option<usize>,
    local_anchor: [f64; 3],
) -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
    if let Some(idx) = body {
        let st = &states[idx];
        let r = mul_mat3_vec3(&st.rot, local_anchor);
        let x = add3(st.pos, r);
        let v = add3(st.vel, cross3(st.omega, r));
        (x, r, v, st.omega)
    } else {
        (local_anchor, [0.0; 3], [0.0; 3], [0.0; 3])
    }
}

fn world_dir(states: &[BodyState], body: Option<usize>, local_dir: [f64; 3]) -> [f64; 3] {
    if let Some(idx) = body {
        mul_mat3_vec3(&states[idx].rot, local_dir)
    } else {
        local_dir
    }
}

fn evaluate_accelerations(
    system: &MbdSystem,
    states: &[BodyState],
    time_s: f64,
) -> Result<AccelEval, MbdError> {
    let n_bodies = system.bodies.len();
    let n_vel = 6 * n_bodies;

    // 1. External forces and torques (gravity + motors + springs + dampers).
    let mut f_ext = vec![[0.0_f64; 3]; n_bodies];
    let mut t_ext = vec![[0.0_f64; 3]; n_bodies];
    for (bi, b) in system.bodies.iter().enumerate() {
        if !b.is_fixed {
            f_ext[bi] = scale3(system.gravity_m_s2, b.mass_kg);
        }
    }

    // Track explicit actuator forces/torques per joint for reaction reporting.
    let mut joint_applied_force = vec![[0.0_f64; 3]; system.joints.len()];
    let mut joint_applied_torque = vec![[0.0_f64; 3]; system.joints.len()];

    // Constraint row metadata: (joint_index, row_offset, n_rows)
    let mut constraint_rows: Vec<(Vec<(usize, f64)>, f64)> = Vec::new();
    let mut joint_constraint_slices: Vec<(usize, usize)> = Vec::with_capacity(system.joints.len());
    let mut max_violation = 0.0_f64;

    for (ji, joint) in system.joints.iter().enumerate() {
        let start_row = constraint_rows.len();
        match &joint.kind {
            JointMotorKind::RevoluteMotor {
                parent_body,
                child_body,
                anchor_parent,
                anchor_child,
                axis_parent,
                axis_child,
                motor_torque_nm,
                target_omega_rad_s,
                motor_gain_nm_s_per_rad,
                damping_nm_s_per_rad,
            } => {
                let (xp, rp, _vp, wp) = world_anchor_and_vel(states, *parent_body, *anchor_parent);
                let (xc, rc, _vc, wc) =
                    world_anchor_and_vel(states, Some(*child_body), *anchor_child);
                let ax_p_local = normalize3(*axis_parent, "revolute axis_parent")?;
                let ax_c_local = normalize3(*axis_child, "revolute axis_child")?;
                let ax_p_w = world_dir(states, *parent_body, ax_p_local);
                let ax_c_w = world_dir(states, Some(*child_body), ax_c_local);
                let (u_local, v_local) = orthonormal_basis(ax_p_local);
                let u_w = world_dir(states, *parent_body, u_local);
                let v_w = world_dir(states, *parent_body, v_local);

                // Applied motor + viscous damping torque along revolution axis.
                let rel_omega = dot3(sub3(wc, wp), ax_p_w);
                let servo = target_omega_rad_s
                    .map(|w_tgt| motor_gain_nm_s_per_rad * (w_tgt - rel_omega))
                    .unwrap_or(0.0);
                let tau_scalar = motor_torque_nm + servo - damping_nm_s_per_rad * rel_omega;
                let tau_vec = scale3(ax_p_w, tau_scalar);
                t_ext[*child_body] = add3(t_ext[*child_body], tau_vec);
                if let Some(p) = *parent_body {
                    t_ext[p] = sub3(t_ext[p], tau_vec);
                }
                joint_applied_torque[ji] = tau_vec;

                // 3 positional pin constraints: x_c - x_p = 0
                let pos_err = sub3(xc, xp);
                max_violation = max_violation.max(norm3(pos_err));
                let skew_rc = skew3(rc);
                let skew_rp = skew3(rp);
                let conv_pos = sub3(cross3(wc, cross3(wc, rc)), cross3(wp, cross3(wp, rp)));
                for d in 0..3 {
                    let mut row = Vec::with_capacity(8);
                    row.push((6 * child_body + d, 1.0));
                    for (k, &s_val) in skew_rc[d].iter().enumerate() {
                        row.push((6 * child_body + 3 + k, -s_val));
                    }
                    if let Some(p) = *parent_body {
                        row.push((6 * p + d, -1.0));
                        for (k, &s_val) in skew_rp[d].iter().enumerate() {
                            row.push((6 * p + 3 + k, s_val));
                        }
                    }
                    constraint_rows.push((row, -conv_pos[d]));
                }

                // 2 rotational axis-alignment constraints: u_w . ax_c_w = 0, v_w . ax_c_w = 0
                for orth in [u_w, v_w] {
                    max_violation = max_violation.max(dot3(orth, ax_c_w).abs());
                    let c_vec = cross3(ax_c_w, orth);
                    let conv_rot = dot3(cross3(wp, cross3(wp, orth)), ax_c_w)
                        + 2.0 * dot3(cross3(wp, orth), cross3(wc, ax_c_w))
                        + dot3(orth, cross3(wc, cross3(wc, ax_c_w)));
                    let mut row = Vec::with_capacity(6);
                    for (k, &c_val) in c_vec.iter().enumerate() {
                        row.push((6 * child_body + 3 + k, c_val));
                    }
                    if let Some(p) = *parent_body {
                        for (k, &c_val) in c_vec.iter().enumerate() {
                            row.push((6 * p + 3 + k, -c_val));
                        }
                    }
                    constraint_rows.push((row, -conv_rot));
                }
            }
            JointMotorKind::SliderForce {
                parent_body,
                child_body,
                anchor_parent,
                anchor_child,
                axis_parent,
                force_n,
                damping_n_s_per_m,
            } => {
                let (xp, rp, vp, wp) = world_anchor_and_vel(states, *parent_body, *anchor_parent);
                let (xc, rc, vc, wc) =
                    world_anchor_and_vel(states, Some(*child_body), *anchor_child);
                let ax_local = normalize3(*axis_parent, "slider axis_parent")?;
                let ax_w = world_dir(states, *parent_body, ax_local);
                let (u_local, v_local) = orthonormal_basis(ax_local);
                let u_w = world_dir(states, *parent_body, u_local);
                let v_w = world_dir(states, *parent_body, v_local);

                let d_vec = sub3(xc, xp);
                let d_dot = sub3(vc, vp);
                let v_slide = dot3(d_dot, ax_w);
                let f_axial = force_n - damping_n_s_per_m * v_slide;
                let f_vec = scale3(ax_w, f_axial);
                f_ext[*child_body] = add3(f_ext[*child_body], f_vec);
                t_ext[*child_body] = add3(t_ext[*child_body], cross3(rc, f_vec));
                if let Some(p) = *parent_body {
                    f_ext[p] = sub3(f_ext[p], f_vec);
                    t_ext[p] = sub3(t_ext[p], cross3(rp, f_vec));
                }
                joint_applied_force[ji] = f_vec;

                // 2 lateral constraints: u_w . d = 0, v_w . d = 0
                for orth in [u_w, v_w] {
                    max_violation = max_violation.max(dot3(orth, d_vec).abs());
                    let rc_x_o = cross3(rc, orth);
                    let rp_x_o = cross3(rp, orth);
                    let o_x_d = cross3(orth, d_vec);
                    let conv = dot3(cross3(wp, cross3(wp, orth)), d_vec)
                        + 2.0 * dot3(cross3(wp, orth), d_dot)
                        + dot3(
                            orth,
                            sub3(cross3(wc, cross3(wc, rc)), cross3(wp, cross3(wp, rp))),
                        );
                    let mut row = Vec::with_capacity(12);
                    for k in 0..3 {
                        row.push((6 * child_body + k, orth[k]));
                        row.push((6 * child_body + 3 + k, rc_x_o[k]));
                    }
                    if let Some(p) = *parent_body {
                        for k in 0..3 {
                            row.push((6 * p + k, -orth[k]));
                            row.push((6 * p + 3 + k, o_x_d[k] - rp_x_o[k]));
                        }
                    }
                    constraint_rows.push((row, -conv));
                }

                // 3 rotational lock constraints: alpha_c - alpha_p = 0
                for d in 0..3 {
                    let mut row = Vec::with_capacity(2);
                    row.push((6 * child_body + 3 + d, 1.0));
                    if let Some(p) = *parent_body {
                        row.push((6 * p + 3 + d, -1.0));
                    }
                    constraint_rows.push((row, 0.0));
                }
            }
            JointMotorKind::SpringDamper {
                body_a,
                body_b,
                anchor_a,
                anchor_b,
                stiffness_n_per_m,
                damping_n_s_per_m,
                rest_length_m,
            } => {
                let (xa, ra, va, _) = world_anchor_and_vel(states, *body_a, *anchor_a);
                let (xb, rb, vb, _) = world_anchor_and_vel(states, Some(*body_b), *anchor_b);
                let diff = sub3(xb, xa);
                let dist = norm3(diff);
                if dist > 1e-12 {
                    let dir = scale3(diff, dist.recip());
                    let stretch = dist - rest_length_m;
                    let rel_vel = dot3(sub3(vb, va), dir);
                    let f_mag = -(stiffness_n_per_m * stretch + damping_n_s_per_m * rel_vel);
                    let f_on_b = scale3(dir, f_mag);
                    f_ext[*body_b] = add3(f_ext[*body_b], f_on_b);
                    t_ext[*body_b] = add3(t_ext[*body_b], cross3(rb, f_on_b));
                    if let Some(a) = *body_a {
                        f_ext[a] = sub3(f_ext[a], f_on_b);
                        t_ext[a] = sub3(t_ext[a], cross3(ra, f_on_b));
                    }
                    joint_applied_force[ji] = f_on_b;
                }
            }
        }
        joint_constraint_slices.push((start_row, constraint_rows.len() - start_row));
    }

    // 2. Assemble Index-1 DAE saddle-point matrix:
    //    [ M   -J^T ] [ a      ] = [ f_ext - gyro ]
    //    [ J    0   ] [ lambda ]   [ rhs_c        ]
    let n_c = constraint_rows.len();
    let dim = n_vel + n_c;
    let mut mat = vec![0.0_f64; dim * dim];
    let mut rhs = vec![0.0_f64; dim];

    for (bi, b) in system.bodies.iter().enumerate() {
        let base = 6 * bi;
        if b.is_fixed {
            for d in 0..6 {
                mat[(base + d) * dim + (base + d)] = 1.0;
                rhs[base + d] = 0.0;
            }
        } else {
            let r = &states[bi].rot;
            let rt = transpose3(r);
            let i_world = mul_mat3(&mul_mat3(r, &b.inertia_body_kg_m2), &rt);
            let w = states[bi].omega;
            let gyro = cross3(w, mul_mat3_vec3(&i_world, w));
            let net_t = sub3(t_ext[bi], gyro);

            for d in 0..3 {
                mat[(base + d) * dim + (base + d)] = b.mass_kg;
                rhs[base + d] = f_ext[bi][d];
            }
            for r_i in 0..3 {
                for c_i in 0..3 {
                    mat[(base + 3 + r_i) * dim + (base + 3 + c_i)] = i_world[r_i][c_i];
                }
                rhs[base + 3 + r_i] = net_t[r_i];
            }
        }
    }

    for (ci, (entries, c_rhs)) in constraint_rows.iter().enumerate() {
        let c_idx = n_vel + ci;
        rhs[c_idx] = *c_rhs;
        for &(col, val) in entries {
            let body_idx = col / 6;
            if system.bodies[body_idx].is_fixed {
                continue;
            }
            mat[c_idx * dim + col] += val;
            mat[col * dim + c_idx] -= val;
        }
    }

    let sol = solve_dense_linear_system(&mat, &rhs, dim)?;

    let mut lin_acc = Vec::with_capacity(n_bodies);
    let mut ang_acc = Vec::with_capacity(n_bodies);
    for bi in 0..n_bodies {
        let base = 6 * bi;
        lin_acc.push([sol[base], sol[base + 1], sol[base + 2]]);
        ang_acc.push([sol[base + 3], sol[base + 4], sol[base + 5]]);
    }

    let mut reactions = Vec::with_capacity(system.joints.len());
    for (ji, joint) in system.joints.iter().enumerate() {
        let (start, count) = joint_constraint_slices[ji];
        let mut force_n = joint_applied_force[ji];
        let mut torque_nm = joint_applied_torque[ji];

        match &joint.kind {
            JointMotorKind::RevoluteMotor {
                parent_body,
                child_body,
                axis_parent,
                axis_child,
                ..
            } if count == 5 => {
                // lambda[0..3] is the exact 3D pin reaction force on child.
                force_n = add3(
                    force_n,
                    [
                        sol[n_vel + start],
                        sol[n_vel + start + 1],
                        sol[n_vel + start + 2],
                    ],
                );
                let ax_p_local = normalize3(*axis_parent, "revolute axis_parent")?;
                let ax_c_local = normalize3(*axis_child, "revolute axis_child")?;
                let ax_c_w = world_dir(states, Some(*child_body), ax_c_local);
                let (u_local, v_local) = orthonormal_basis(ax_p_local);
                let u_w = world_dir(states, *parent_body, u_local);
                let v_w = world_dir(states, *parent_body, v_local);
                let t1 = scale3(cross3(ax_c_w, u_w), sol[n_vel + start + 3]);
                let t2 = scale3(cross3(ax_c_w, v_w), sol[n_vel + start + 4]);
                torque_nm = add3(torque_nm, add3(t1, t2));
            }
            JointMotorKind::SliderForce {
                parent_body,
                axis_parent,
                ..
            } if count == 5 => {
                let ax_local = normalize3(*axis_parent, "slider axis_parent")?;
                let (u_local, v_local) = orthonormal_basis(ax_local);
                let u_w = world_dir(states, *parent_body, u_local);
                let v_w = world_dir(states, *parent_body, v_local);
                let f_lat = add3(
                    scale3(u_w, sol[n_vel + start]),
                    scale3(v_w, sol[n_vel + start + 1]),
                );
                force_n = add3(force_n, f_lat);
                torque_nm = add3(
                    torque_nm,
                    [
                        sol[n_vel + start + 2],
                        sol[n_vel + start + 3],
                        sol[n_vel + start + 4],
                    ],
                );
            }
            _ => {}
        }

        reactions.push(JointReactionForce {
            joint_index: ji,
            joint_name: joint.name.clone(),
            time_s,
            force_n,
            torque_nm,
        });
    }

    Ok(AccelEval {
        lin_acc,
        ang_acc,
        reactions,
        max_violation,
    })
}

fn compute_energies(system: &MbdSystem, states: &[BodyState]) -> (f64, f64) {
    let mut ke = 0.0_f64;
    let mut pe = 0.0_f64;

    for (bi, b) in system.bodies.iter().enumerate() {
        if b.is_fixed {
            continue;
        }
        let st = &states[bi];
        let v_sq = dot3(st.vel, st.vel);
        let r = &st.rot;
        let rt = transpose3(r);
        let i_world = mul_mat3(&mul_mat3(r, &b.inertia_body_kg_m2), &rt);
        let iw = mul_mat3_vec3(&i_world, st.omega);
        ke += 0.5 * b.mass_kg * v_sq + 0.5 * dot3(st.omega, iw);
        pe += -b.mass_kg * dot3(system.gravity_m_s2, st.pos);
    }

    for joint in &system.joints {
        if let JointMotorKind::SpringDamper {
            body_a,
            body_b,
            anchor_a,
            anchor_b,
            stiffness_n_per_m,
            rest_length_m,
            ..
        } = &joint.kind
        {
            let (xa, _, _, _) = world_anchor_and_vel(states, *body_a, *anchor_a);
            let (xb, _, _, _) = world_anchor_and_vel(states, Some(*body_b), *anchor_b);
            let stretch = norm3(sub3(xb, xa)) - rest_length_m;
            pe += 0.5 * stiffness_n_per_m * stretch * stretch;
        }
    }

    (ke, pe)
}

fn rot_deriv(omega: [f64; 3], rot: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    mul_mat3(&skew3(omega), rot)
}

fn add_scaled_rot(base: &[[f64; 3]; 3], dr: &[[f64; 3]; 3], s: f64) -> [[f64; 3]; 3] {
    let mut out = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = base[i][j] + s * dr[i][j];
        }
    }
    out
}

fn step_rk4(
    system: &MbdSystem,
    s0: &[BodyState],
    t0: f64,
    dt: f64,
) -> Result<(Vec<BodyState>, AccelEval), MbdError> {
    let n = s0.len();

    let k1 = evaluate_accelerations(system, s0, t0)?;
    let dr1: Vec<[[f64; 3]; 3]> = s0.iter().map(|s| rot_deriv(s.omega, &s.rot)).collect();

    let mut s1 = Vec::with_capacity(n);
    for i in 0..n {
        if system.bodies[i].is_fixed {
            s1.push(s0[i].clone());
        } else {
            s1.push(BodyState {
                pos: add3(s0[i].pos, scale3(s0[i].vel, 0.5 * dt)),
                rot: orthonormalize_rot(&add_scaled_rot(&s0[i].rot, &dr1[i], 0.5 * dt))?,
                vel: add3(s0[i].vel, scale3(k1.lin_acc[i], 0.5 * dt)),
                omega: add3(s0[i].omega, scale3(k1.ang_acc[i], 0.5 * dt)),
            });
        }
    }
    let k2 = evaluate_accelerations(system, &s1, t0 + 0.5 * dt)?;
    let dr2: Vec<[[f64; 3]; 3]> = s1.iter().map(|s| rot_deriv(s.omega, &s.rot)).collect();

    let mut s2 = Vec::with_capacity(n);
    for i in 0..n {
        if system.bodies[i].is_fixed {
            s2.push(s0[i].clone());
        } else {
            s2.push(BodyState {
                pos: add3(s0[i].pos, scale3(s1[i].vel, 0.5 * dt)),
                rot: orthonormalize_rot(&add_scaled_rot(&s0[i].rot, &dr2[i], 0.5 * dt))?,
                vel: add3(s0[i].vel, scale3(k2.lin_acc[i], 0.5 * dt)),
                omega: add3(s0[i].omega, scale3(k2.ang_acc[i], 0.5 * dt)),
            });
        }
    }
    let k3 = evaluate_accelerations(system, &s2, t0 + 0.5 * dt)?;
    let dr3: Vec<[[f64; 3]; 3]> = s2.iter().map(|s| rot_deriv(s.omega, &s.rot)).collect();

    let mut s3 = Vec::with_capacity(n);
    for i in 0..n {
        if system.bodies[i].is_fixed {
            s3.push(s0[i].clone());
        } else {
            s3.push(BodyState {
                pos: add3(s0[i].pos, scale3(s2[i].vel, dt)),
                rot: orthonormalize_rot(&add_scaled_rot(&s0[i].rot, &dr3[i], dt))?,
                vel: add3(s0[i].vel, scale3(k3.lin_acc[i], dt)),
                omega: add3(s0[i].omega, scale3(k3.ang_acc[i], dt)),
            });
        }
    }
    let k4 = evaluate_accelerations(system, &s3, t0 + dt)?;
    let dr4: Vec<[[f64; 3]; 3]> = s3.iter().map(|s| rot_deriv(s.omega, &s.rot)).collect();

    let mut next = Vec::with_capacity(n);
    for i in 0..n {
        if system.bodies[i].is_fixed {
            next.push(s0[i].clone());
        } else {
            let v_avg = scale3(
                add3(
                    add3(s0[i].vel, scale3(s1[i].vel, 2.0)),
                    add3(scale3(s2[i].vel, 2.0), s3[i].vel),
                ),
                1.0 / 6.0,
            );
            let a_avg = scale3(
                add3(
                    add3(k1.lin_acc[i], scale3(k2.lin_acc[i], 2.0)),
                    add3(scale3(k3.lin_acc[i], 2.0), k4.lin_acc[i]),
                ),
                1.0 / 6.0,
            );
            let alpha_avg = scale3(
                add3(
                    add3(k1.ang_acc[i], scale3(k2.ang_acc[i], 2.0)),
                    add3(scale3(k3.ang_acc[i], 2.0), k4.ang_acc[i]),
                ),
                1.0 / 6.0,
            );
            let mut r_raw = [[0.0_f64; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    r_raw[r][c] = s0[i].rot[r][c]
                        + (dt / 6.0)
                            * (dr1[i][r][c]
                                + 2.0 * dr2[i][r][c]
                                + 2.0 * dr3[i][r][c]
                                + dr4[i][r][c]);
                }
            }
            next.push(BodyState {
                pos: add3(s0[i].pos, scale3(v_avg, dt)),
                rot: orthonormalize_rot(&r_raw)?,
                vel: add3(s0[i].vel, scale3(a_avg, dt)),
                omega: add3(s0[i].omega, scale3(alpha_avg, dt)),
            });
        }
    }

    Ok((next, k1))
}

fn snapshot_step(
    system: &MbdSystem,
    states: &[BodyState],
    time_s: f64,
    reactions: Vec<JointReactionForce>,
) -> MbdTimeStep {
    let (ke, pe) = compute_energies(system, states);
    MbdTimeStep {
        time_s,
        poses: states
            .iter()
            .map(|s| Se3 {
                rot: s.rot,
                trans: s.pos,
            })
            .collect(),
        linear_velocities_m_s: states.iter().map(|s| s.vel).collect(),
        angular_velocities_rad_s: states.iter().map(|s| s.omega).collect(),
        kinetic_energy_j: ke,
        potential_energy_j: pe,
        total_energy_j: ke + pe,
        joint_reactions: reactions,
    }
}

/// Integrates the multi-body rigid dynamics system forward for `steps` steps of size `dt_s`
/// using classical 4th-order Runge-Kutta (RK4) with exact Index-1 joint constraints.
pub fn simulate_mbd(
    system: &MbdSystem,
    dt_s: f64,
    steps: usize,
) -> Result<MbdSimulationResult, MbdError> {
    validate_system(system)?;
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(MbdError::InvalidParameter(format!(
            "dt_s must be finite and > 0, got {dt_s}"
        )));
    }

    let mut states: Vec<BodyState> = system
        .bodies
        .iter()
        .map(|b| {
            Ok(BodyState {
                pos: b.initial_pose.trans,
                rot: orthonormalize_rot(&b.initial_pose.rot)?,
                vel: b.initial_linear_vel_m_s,
                omega: b.initial_angular_vel_rad_s,
            })
        })
        .collect::<Result<Vec<_>, MbdError>>()?;

    let mut history = Vec::with_capacity(steps + 1);
    let init_eval = evaluate_accelerations(system, &states, 0.0)?;
    let mut max_violation = init_eval.max_violation;
    let init_step = snapshot_step(system, &states, 0.0, init_eval.reactions);
    let e0 = init_step.total_energy_j;
    history.push(init_step);

    let mut max_energy_drift_j = 0.0_f64;
    for step_idx in 1..=steps {
        let t_prev = ((step_idx - 1) as f64) * dt_s;
        let t_curr = (step_idx as f64) * dt_s;
        let (next_states, _) = step_rk4(system, &states, t_prev, dt_s)?;
        states = next_states;
        let eval_curr = evaluate_accelerations(system, &states, t_curr)?;
        max_violation = max_violation.max(eval_curr.max_violation);
        let snap = snapshot_step(system, &states, t_curr, eval_curr.reactions);
        max_energy_drift_j = max_energy_drift_j.max((snap.total_energy_j - e0).abs());
        history.push(snap);
    }

    Ok(MbdSimulationResult {
        steps: history,
        max_energy_drift_j,
        max_constraint_violation: max_violation,
    })
}
