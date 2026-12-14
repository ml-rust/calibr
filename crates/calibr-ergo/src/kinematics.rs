//! 17-joint ergonomic manikin skeleton, coupled anatomical joint limits, 7-DOF Levenberg-Marquardt arm IK,
//! reach envelope analysis, and Winter (2009) whole-body center-of-mass balance evaluation.

use serde::{Deserialize, Serialize};

use crate::anthropometry::{Anthropometry, ManikinSpec, PostureMode};

/// Left or right upper extremity selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ArmSide {
    /// Left arm.
    Left,
    /// Right arm.
    Right,
}

/// Seven-DOF arm joint angles in radians with coupled anatomical range limits.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct ArmAngles {
    /// Glenohumeral flexion (`+`) / extension (`-`) in radians (`[-0.87, 3.14]`).
    pub shoulder_flex: f64,
    /// Glenohumeral abduction (`+`) / adduction (`-`) in radians (`[-0.35, 2.97]`).
    pub shoulder_abd: f64,
    /// Glenohumeral axial rotation in radians (`[-1.57, 1.57]`).
    pub shoulder_rot: f64,
    /// Elbow flexion in radians (`[0.0, 2.53]`).
    pub elbow_flex: f64,
    /// Forearm pronation (`+`) / supination (`-`) in radians (`[-1.48, 1.48]`).
    pub forearm_pro: f64,
    /// Wrist flexion (`+`) / extension (`-`) in radians (`[-1.22, 1.31]`).
    pub wrist_flex: f64,
    /// Wrist ulnar (`+`) / radial (`-`) deviation in radians (`[-0.35, 0.52]`).
    pub wrist_dev: f64,
}

impl ArmAngles {
    const MIN_SHOULDER_FLEX: f64 = -0.87;
    const MAX_SHOULDER_FLEX: f64 = std::f64::consts::PI;
    const MIN_SHOULDER_ABD: f64 = -0.35;
    const MAX_SHOULDER_ABD: f64 = 2.97;
    const MIN_SHOULDER_ROT: f64 = -1.57;
    const MAX_SHOULDER_ROT: f64 = 1.57;
    const MIN_ELBOW_FLEX: f64 = 0.0;
    const MAX_ELBOW_FLEX: f64 = 2.53;
    const MIN_FOREARM_PRO: f64 = -1.48;
    const MAX_FOREARM_PRO: f64 = 1.48;
    const MIN_WRIST_FLEX: f64 = -1.22;
    const MAX_WRIST_FLEX: f64 = 1.31;
    const MIN_WRIST_DEV: f64 = -0.35;
    const MAX_WRIST_DEV: f64 = 0.52;

    /// Packs the 7 joint angles into a fixed-size array.
    #[inline]
    #[must_use]
    pub const fn to_array(self) -> [f64; 7] {
        [
            self.shoulder_flex,
            self.shoulder_abd,
            self.shoulder_rot,
            self.elbow_flex,
            self.forearm_pro,
            self.wrist_flex,
            self.wrist_dev,
        ]
    }

    /// Unpacks a 7-element array into [`ArmAngles`].
    #[inline]
    #[must_use]
    pub const fn from_array(a: [f64; 7]) -> Self {
        Self {
            shoulder_flex: a[0],
            shoulder_abd: a[1],
            shoulder_rot: a[2],
            elbow_flex: a[3],
            forearm_pro: a[4],
            wrist_flex: a[5],
            wrist_dev: a[6],
        }
    }

    /// Enforces individual anatomical joint limits and coupled shoulder elevation-abduction limits in place.
    pub fn clamp_coupled_limits(&mut self) {
        self.shoulder_flex =
            sanitize(self.shoulder_flex).clamp(Self::MIN_SHOULDER_FLEX, Self::MAX_SHOULDER_FLEX);
        self.shoulder_abd =
            sanitize(self.shoulder_abd).clamp(Self::MIN_SHOULDER_ABD, Self::MAX_SHOULDER_ABD);
        self.shoulder_rot =
            sanitize(self.shoulder_rot).clamp(Self::MIN_SHOULDER_ROT, Self::MAX_SHOULDER_ROT);
        self.elbow_flex =
            sanitize(self.elbow_flex).clamp(Self::MIN_ELBOW_FLEX, Self::MAX_ELBOW_FLEX);
        self.forearm_pro =
            sanitize(self.forearm_pro).clamp(Self::MIN_FOREARM_PRO, Self::MAX_FOREARM_PRO);
        self.wrist_flex =
            sanitize(self.wrist_flex).clamp(Self::MIN_WRIST_FLEX, Self::MAX_WRIST_FLEX);
        self.wrist_dev = sanitize(self.wrist_dev).clamp(Self::MIN_WRIST_DEV, Self::MAX_WRIST_DEV);

        // Coupled shoulder extension-adduction restriction behind the torso.
        if self.shoulder_flex < 0.0 {
            let ext_frac = (1.0 + self.shoulder_flex / (-Self::MIN_SHOULDER_FLEX)).clamp(0.0, 1.0);
            let min_abd = Self::MIN_SHOULDER_ABD * ext_frac;
            if self.shoulder_abd < min_abd {
                self.shoulder_abd = min_abd;
            }
        }

        // Coupled glenohumeral elevation-abduction cone boundary.
        if self.shoulder_flex > 0.0 && self.shoulder_abd > 0.0 {
            let nf = self.shoulder_flex / Self::MAX_SHOULDER_FLEX;
            let na = self.shoulder_abd / Self::MAX_SHOULDER_ABD;
            let quad = nf * nf + na * na;
            const CONE_LIMIT_SQ: f64 = 1.25;
            if quad > CONE_LIMIT_SQ {
                let scale = (CONE_LIMIT_SQ / quad).sqrt();
                self.shoulder_flex *= scale;
                self.shoulder_abd *= scale;
            }
        }
    }

    /// Returns `true` when all 7 angles satisfy both individual and coupled anatomical limits.
    #[must_use]
    pub fn is_within_limits(self) -> bool {
        let mut clamped = self;
        clamped.clamp_coupled_limits();
        let a = self.to_array();
        let b = clamped.to_array();
        (0..7).all(|i| a[i].is_finite() && (a[i] - b[i]).abs() <= 1e-9)
    }
}

/// World-space 3D ergonomic manikin skeleton with 17+ anatomical landmarks and bilateral 7-DOF arms.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ManikinSkeleton {
    /// Pelvis / sacrum center in mm.
    pub pelvis: [f64; 3],
    /// Lumbar spine (L4/L5) joint in mm.
    pub lumbar: [f64; 3],
    /// Upper thorax (T1/C7 sternal notch) joint in mm.
    pub thorax: [f64; 3],
    /// Cervical spine / neck base joint in mm.
    pub neck: [f64; 3],
    /// Cranial vertex / head center in mm.
    pub head: [f64; 3],
    /// Left binocular eyepoint in mm.
    pub left_eye: [f64; 3],
    /// Right binocular eyepoint in mm.
    pub right_eye: [f64; 3],
    /// Left glenohumeral (shoulder) joint in mm.
    pub l_shoulder: [f64; 3],
    /// Left elbow joint in mm.
    pub l_elbow: [f64; 3],
    /// Left wrist joint in mm.
    pub l_wrist: [f64; 3],
    /// Left hand tip (dactylion) in mm.
    pub l_hand: [f64; 3],
    /// Right glenohumeral (shoulder) joint in mm.
    pub r_shoulder: [f64; 3],
    /// Right elbow joint in mm.
    pub r_elbow: [f64; 3],
    /// Right wrist joint in mm.
    pub r_wrist: [f64; 3],
    /// Right hand tip (dactylion) in mm.
    pub r_hand: [f64; 3],
    /// Left hip joint in mm.
    pub l_hip: [f64; 3],
    /// Left knee joint in mm.
    pub l_knee: [f64; 3],
    /// Left ankle joint in mm.
    pub l_ankle: [f64; 3],
    /// Right hip joint in mm.
    pub r_hip: [f64; 3],
    /// Right knee joint in mm.
    pub r_knee: [f64; 3],
    /// Right ankle joint in mm.
    pub r_ankle: [f64; 3],
    /// Right 7-DOF arm joint angles in radians.
    pub right_arm: ArmAngles,
    /// Left 7-DOF arm joint angles in radians.
    pub left_arm: ArmAngles,
    /// Forward trunk flexion angle in degrees (`0°` upright).
    pub trunk_flex_deg: f64,
    /// Forward neck flexion angle in degrees (`0°` upright).
    pub neck_flex_deg: f64,
    /// Placement and population specification.
    pub spec: ManikinSpec,
    /// ANSUR II anthropometric dimensions.
    pub anthro: Anthropometry,
}

impl ManikinSkeleton {
    /// Builds a neutral standing or seated skeleton from `spec`.
    #[must_use]
    pub fn from_spec(spec: ManikinSpec) -> Self {
        let anthro = Anthropometry::from_ansur2(spec.sex, spec.profile);
        let (fwd, right, up) = basis_from_yaw(spec.facing_yaw_deg);
        let origin = sanitize3(spec.base_origin_mm);

        let hip_half_w = 0.24 * anthro.acromial_breadth_mm;
        let shoulder_half_w = 0.5 * anthro.acromial_breadth_mm;
        let ankle_h = 0.045 * anthro.stature_mm;
        let pelvis_to_seat = 97.0;

        let (pelvis, l_hip, r_hip, l_knee, r_knee, l_ankle, r_ankle) = match spec.posture {
            PostureMode::Standing => {
                let l_ankle = add3(
                    add3(origin, scale3(right, -hip_half_w)),
                    scale3(up, ankle_h),
                );
                let r_ankle = add3(add3(origin, scale3(right, hip_half_w)), scale3(up, ankle_h));
                let l_knee = add3(l_ankle, scale3(up, anthro.shank_mm));
                let r_knee = add3(r_ankle, scale3(up, anthro.shank_mm));
                let l_hip = add3(l_knee, scale3(up, anthro.thigh_mm));
                let r_hip = add3(r_knee, scale3(up, anthro.thigh_mm));
                let pelvis = scale3(add3(l_hip, r_hip), 0.5);
                (pelvis, l_hip, r_hip, l_knee, r_knee, l_ankle, r_ankle)
            }
            PostureMode::Seated => {
                let pelvis = add3(origin, scale3(up, pelvis_to_seat));
                let l_hip = add3(pelvis, scale3(right, -hip_half_w));
                let r_hip = add3(pelvis, scale3(right, hip_half_w));
                let l_knee = add3(l_hip, scale3(fwd, anthro.thigh_mm));
                let r_knee = add3(r_hip, scale3(fwd, anthro.thigh_mm));
                let l_ankle = add3(l_knee, scale3(up, -anthro.shank_mm));
                let r_ankle = add3(r_knee, scale3(up, -anthro.shank_mm));
                (pelvis, l_hip, r_hip, l_knee, r_knee, l_ankle, r_ankle)
            }
        };

        let seat_z_ref = sub3(pelvis, scale3(up, pelvis_to_seat));
        let shoulder_z = anthro.shoulder_height_sitting_mm;
        let eye_z = anthro.eye_height_sitting_mm;
        let head_z = anthro.sitting_height_mm;
        let lumbar_z = pelvis_to_seat + 0.32 * (shoulder_z - pelvis_to_seat);
        let neck_z = shoulder_z + 0.35 * (eye_z - shoulder_z);

        let lumbar = add3(seat_z_ref, scale3(up, lumbar_z));
        let thorax = add3(seat_z_ref, scale3(up, shoulder_z));
        let neck = add3(seat_z_ref, scale3(up, neck_z));
        let head = add3(seat_z_ref, scale3(up, head_z));

        let eye_center = add3(add3(seat_z_ref, scale3(up, eye_z)), scale3(fwd, 60.0));
        let half_ipd = 31.5;
        let left_eye = add3(eye_center, scale3(right, -half_ipd));
        let right_eye = add3(eye_center, scale3(right, half_ipd));

        let l_shoulder = add3(thorax, scale3(right, -shoulder_half_w));
        let r_shoulder = add3(thorax, scale3(right, shoulder_half_w));

        let default_arm = match spec.posture {
            PostureMode::Standing => ArmAngles::default(),
            PostureMode::Seated => ArmAngles {
                elbow_flex: 1.4,
                ..ArmAngles::default()
            },
        };

        let (l_elbow, l_wrist, l_hand) =
            forward_kinematics_arm(l_shoulder, ArmSide::Left, default_arm, &anthro, fwd, right);
        let (r_elbow, r_wrist, r_hand) =
            forward_kinematics_arm(r_shoulder, ArmSide::Right, default_arm, &anthro, fwd, right);

        Self {
            pelvis,
            lumbar,
            thorax,
            neck,
            head,
            left_eye,
            right_eye,
            l_shoulder,
            l_elbow,
            l_wrist,
            l_hand,
            r_shoulder,
            r_elbow,
            r_wrist,
            r_hand,
            l_hip,
            l_knee,
            l_ankle,
            r_hip,
            r_knee,
            r_ankle,
            right_arm: default_arm,
            left_arm: default_arm,
            trunk_flex_deg: 0.0,
            neck_flex_deg: 0.0,
            spec,
            anthro,
        }
    }

    /// Returns the world-space horizontal facing unit vector of this manikin.
    #[inline]
    #[must_use]
    pub fn forward_dir(&self) -> [f64; 3] {
        basis_from_yaw(self.spec.facing_yaw_deg).0
    }

    /// Returns the binocular midpoint between `left_eye` and `right_eye` in mm.
    #[inline]
    #[must_use]
    pub fn eye_midpoint(&self) -> [f64; 3] {
        scale3(add3(self.left_eye, self.right_eye), 0.5)
    }

    /// Recomputes forward kinematics for `side` from its stored [`ArmAngles`].
    pub fn update_arm_fk(&mut self, side: ArmSide) {
        let (fwd, right, _) = basis_from_yaw(self.spec.facing_yaw_deg);
        match side {
            ArmSide::Left => {
                self.left_arm.clamp_coupled_limits();
                let (e, w, h) = forward_kinematics_arm(
                    self.l_shoulder,
                    ArmSide::Left,
                    self.left_arm,
                    &self.anthro,
                    fwd,
                    right,
                );
                self.l_elbow = e;
                self.l_wrist = w;
                self.l_hand = h;
            }
            ArmSide::Right => {
                self.right_arm.clamp_coupled_limits();
                let (e, w, h) = forward_kinematics_arm(
                    self.r_shoulder,
                    ArmSide::Right,
                    self.right_arm,
                    &self.anthro,
                    fwd,
                    right,
                );
                self.r_elbow = e;
                self.r_wrist = w;
                self.r_hand = h;
            }
        }
    }

    /// Applies forward trunk and neck flexion angles (degrees, clamped to anatomical range)
    /// and updates spine, head, eye, shoulder, and arm joint positions via forward kinematics.
    pub fn set_spine_flexion(&mut self, trunk_flex_deg: f64, neck_flex_deg: f64) {
        let trunk_deg = sanitize(trunk_flex_deg).clamp(-30.0, 90.0);
        let neck_deg = sanitize(neck_flex_deg).clamp(-45.0, 75.0);
        self.trunk_flex_deg = trunk_deg;
        self.neck_flex_deg = neck_deg;

        let (fwd, right, up) = basis_from_yaw(self.spec.facing_yaw_deg);
        let pelvis_to_seat = 97.0;
        let shoulder_z = self.anthro.shoulder_height_sitting_mm;
        let eye_z = self.anthro.eye_height_sitting_mm;
        let head_z = self.anthro.sitting_height_mm;
        let lumbar_z = pelvis_to_seat + 0.32 * (shoulder_z - pelvis_to_seat);
        let neck_z = shoulder_z + 0.35 * (eye_z - shoulder_z);

        let lumbar_h = lumbar_z - pelvis_to_seat;
        let thorax_h = shoulder_z - pelvis_to_seat;
        let neck_h = neck_z - pelvis_to_seat;
        let head_h = head_z - pelvis_to_seat;
        let eye_h = eye_z - pelvis_to_seat;

        let flex_axis = scale3(right, -1.0);
        let r_trunk = rot_axis(flex_axis, trunk_deg.to_radians());
        let trunk_up = mat3_vec(r_trunk, up);

        self.lumbar = add3(self.pelvis, scale3(trunk_up, lumbar_h));
        self.thorax = add3(self.pelvis, scale3(trunk_up, thorax_h));
        self.neck = add3(self.pelvis, scale3(trunk_up, neck_h));

        let r_head = rot_axis(flex_axis, (trunk_deg + neck_deg).to_radians());
        let head_up = mat3_vec(r_head, up);
        let head_fwd = mat3_vec(r_head, fwd);
        self.head = add3(self.neck, scale3(head_up, head_h - neck_h));
        let eye_center = add3(
            add3(self.neck, scale3(head_up, eye_h - neck_h)),
            scale3(head_fwd, 60.0),
        );
        let half_ipd = 31.5;
        self.left_eye = add3(eye_center, scale3(right, -half_ipd));
        self.right_eye = add3(eye_center, scale3(right, half_ipd));

        let shoulder_half_w = 0.5 * self.anthro.acromial_breadth_mm;
        self.l_shoulder = add3(self.thorax, scale3(right, -shoulder_half_w));
        self.r_shoulder = add3(self.thorax, scale3(right, shoulder_half_w));
        self.update_arm_fk(ArmSide::Left);
        self.update_arm_fk(ArmSide::Right);
    }
}

/// Output of the 7-DOF Levenberg-Marquardt arm inverse-kinematics solver.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ArmIkResult {
    /// Converged 7-DOF joint angles clamped to coupled anatomical limits.
    pub angles: ArmAngles,
    /// Achieved hand-tip world position in mm.
    pub end_effector_mm: [f64; 3],
    /// Euclidean position error `||target_mm - end_effector_mm||` in mm.
    pub residual_mm: f64,
    /// `true` when `residual_mm < 1e-2` mm (target reached within anatomical limits).
    pub reachable: bool,
    /// Number of Levenberg-Marquardt iterations executed.
    pub iterations: usize,
}

/// Solves 7-DOF arm inverse kinematics for `side` to reach `target_mm` using damped least squares
/// (Levenberg-Marquardt) with null-space comfort bias and coupled anatomical joint clamping.
///
/// Updates `skeleton`'s arm angles and joint positions in place.
pub fn solve_arm_ik(
    skeleton: &mut ManikinSkeleton,
    side: ArmSide,
    target_mm: [f64; 3],
    max_iter: usize,
) -> ArmIkResult {
    let (fwd, right, up) = basis_from_yaw(skeleton.spec.facing_yaw_deg);
    let shoulder = match side {
        ArmSide::Left => skeleton.l_shoulder,
        ArmSide::Right => skeleton.r_shoulder,
    };
    let mut current = match side {
        ArmSide::Left => skeleton.left_arm,
        ArmSide::Right => skeleton.right_arm,
    };

    if !is_finite3(target_mm) {
        current.clamp_coupled_limits();
        match side {
            ArmSide::Left => skeleton.left_arm = current,
            ArmSide::Right => skeleton.right_arm = current,
        }
        skeleton.update_arm_fk(side);
        let end_effector_mm = match side {
            ArmSide::Left => skeleton.l_hand,
            ArmSide::Right => skeleton.r_hand,
        };
        return ArmIkResult {
            angles: current,
            end_effector_mm,
            residual_mm: f64::INFINITY,
            reachable: false,
            iterations: 0,
        };
    }

    let side_sign = match side {
        ArmSide::Right => 1.0,
        ArmSide::Left => -1.0,
    };
    let out = scale3(right, side_sign);
    let anthro = skeleton.anthro;

    let seed_geo = geometric_arm_seed(shoulder, target_mm, &anthro, fwd, out, up);
    let iters_budget = max_iter.max(1);

    let mut best = run_lm_from_seed(
        seed_geo,
        shoulder,
        side,
        &anthro,
        fwd,
        right,
        target_mm,
        iters_budget,
    );

    if best.residual_mm > 1e-4 {
        let alt_seed = if current.elbow_flex < 0.2 {
            ArmAngles {
                shoulder_flex: 0.5,
                shoulder_abd: 0.2,
                elbow_flex: 0.8,
                ..ArmAngles::default()
            }
        } else {
            current
        };
        let alt = run_lm_from_seed(
            alt_seed,
            shoulder,
            side,
            &anthro,
            fwd,
            right,
            target_mm,
            iters_budget,
        );
        if alt.residual_mm < best.residual_mm {
            best = alt;
        }
    }

    match side {
        ArmSide::Left => skeleton.left_arm = best.angles,
        ArmSide::Right => skeleton.right_arm = best.angles,
    }
    skeleton.update_arm_fk(side);

    best
}

/// Primary (comfortable) and secondary (maximum) spherical reach envelope metrics for one arm.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReachEnvelope {
    /// World-space shoulder joint center in mm.
    pub shoulder_mm: [f64; 3],
    /// Primary comfortable reach radius from the shoulder in mm (ISO 14738 / 90° elbow work zone).
    pub primary_radius_mm: f64,
    /// Secondary maximum extended reach radius from the shoulder in mm.
    pub secondary_radius_mm: f64,
    /// `true` when `target_mm` lies within `primary_radius_mm`.
    pub target_in_primary: bool,
    /// `true` when `target_mm` lies within `secondary_radius_mm`.
    pub target_in_secondary: bool,
}

/// Evaluates whether `target_mm` falls inside the primary and secondary reach envelopes of `side`.
#[must_use]
pub fn evaluate_reach(
    skeleton: &ManikinSkeleton,
    side: ArmSide,
    target_mm: [f64; 3],
) -> ReachEnvelope {
    let shoulder = match side {
        ArmSide::Left => skeleton.l_shoulder,
        ArmSide::Right => skeleton.r_shoulder,
    };
    let forearm_hand = skeleton.anthro.forearm_mm + skeleton.anthro.hand_length_mm;
    let primary_radius_mm = skeleton.anthro.upper_arm_mm.hypot(forearm_hand);
    let secondary_radius_mm = skeleton.anthro.upper_arm_mm + forearm_hand;
    let dist = norm3(sub3(target_mm, shoulder));

    ReachEnvelope {
        shoulder_mm: shoulder,
        primary_radius_mm,
        secondary_radius_mm,
        target_in_primary: dist <= primary_radius_mm,
        target_in_secondary: dist <= secondary_radius_mm,
    }
}

/// Whole-body center-of-mass and base-of-support stability analysis using Winter (2009) segment mass fractions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BalanceResult {
    /// Combined human + external load center of mass in world mm.
    pub com_mm: [f64; 3],
    /// Signed horizontal margin from projected COM to support polygon boundary in mm (`>= 0` is inside).
    pub support_margin_mm: f64,
    /// `true` when `support_margin_mm >= 0.0`.
    pub stable: bool,
}

/// Evaluates whole-body center of mass and horizontal stability margin with an optional handheld load.
#[must_use]
pub fn evaluate_balance(
    skeleton: &ManikinSkeleton,
    held_load_kg: f64,
    load_position_mm: Option<[f64; 3]>,
) -> BalanceResult {
    let m = skeleton.anthro.body_mass_kg.max(1.0);
    let (fwd, right, _) = basis_from_yaw(skeleton.spec.facing_yaw_deg);

    let head_neck = lerp3(skeleton.neck, skeleton.head, 0.5);
    let upper_thorax = lerp3(skeleton.lumbar, skeleton.thorax, 0.65);
    let l_uarm = lerp3(skeleton.l_shoulder, skeleton.l_elbow, 0.436);
    let r_uarm = lerp3(skeleton.r_shoulder, skeleton.r_elbow, 0.436);
    let l_farm = lerp3(skeleton.l_elbow, skeleton.l_wrist, 0.430);
    let r_farm = lerp3(skeleton.r_elbow, skeleton.r_wrist, 0.430);
    let l_hand = lerp3(skeleton.l_wrist, skeleton.l_hand, 0.506);
    let r_hand = lerp3(skeleton.r_wrist, skeleton.r_hand, 0.506);
    let l_thigh = lerp3(skeleton.l_hip, skeleton.l_knee, 0.433);
    let r_thigh = lerp3(skeleton.r_hip, skeleton.r_knee, 0.433);
    let l_shank = lerp3(skeleton.l_knee, skeleton.l_ankle, 0.433);
    let r_shank = lerp3(skeleton.r_knee, skeleton.r_ankle, 0.433);
    let foot_off = scale3(fwd, 0.35 * skeleton.anthro.foot_length_mm);
    let l_foot = add3(skeleton.l_ankle, foot_off);
    let r_foot = add3(skeleton.r_ankle, foot_off);

    // Winter (2009) Table 4.1 anthropometric segment mass fractions (sum = 1.000).
    let segments: [(f64, [f64; 3]); 16] = [
        (0.081, head_neck),
        (0.216, upper_thorax),
        (0.139, skeleton.lumbar),
        (0.142, skeleton.pelvis),
        (0.028, l_uarm),
        (0.028, r_uarm),
        (0.016, l_farm),
        (0.016, r_farm),
        (0.006, l_hand),
        (0.006, r_hand),
        (0.100, l_thigh),
        (0.100, r_thigh),
        (0.0465, l_shank),
        (0.0465, r_shank),
        (0.0145, l_foot),
        (0.0145, r_foot),
    ];

    let mut weighted = [0.0_f64; 3];
    let mut total_mass = 0.0_f64;
    for (frac, pos) in segments {
        let seg_m = frac * m;
        weighted = add3(weighted, scale3(pos, seg_m));
        total_mass += seg_m;
    }

    let load_kg = if held_load_kg.is_finite() && held_load_kg > 0.0 {
        held_load_kg
    } else {
        0.0
    };
    if load_kg > 0.0 {
        let load_pos = match load_position_mm {
            Some(p) if is_finite3(p) => p,
            _ => scale3(add3(skeleton.l_hand, skeleton.r_hand), 0.5),
        };
        weighted = add3(weighted, scale3(load_pos, load_kg));
        total_mass += load_kg;
    }

    let com_mm = scale3(weighted, 1.0 / total_mass.max(1e-9));

    // Project COM into horizontal (forward, right) coordinates relative to support base.
    let (ref_pt, min_f, max_f, min_r, max_r) = match skeleton.spec.posture {
        PostureMode::Standing => {
            let ankle_mid = scale3(add3(skeleton.l_ankle, skeleton.r_ankle), 0.5);
            let half_stance = 0.5 * norm3(sub3(skeleton.r_ankle, skeleton.l_ankle)) + 45.0;
            let heel = -0.25 * skeleton.anthro.foot_length_mm;
            let toe = 0.75 * skeleton.anthro.foot_length_mm;
            (ankle_mid, heel, toe, -half_stance, half_stance)
        }
        PostureMode::Seated => {
            let half_seat = 0.5 * norm3(sub3(skeleton.r_hip, skeleton.l_hip)) + 80.0;
            let knee_fwd = dot3(sub3(skeleton.r_knee, skeleton.pelvis), fwd).max(200.0);
            (skeleton.pelvis, -140.0, knee_fwd, -half_seat, half_seat)
        }
    };

    let rel = sub3(com_mm, ref_pt);
    let f = dot3(rel, fwd);
    let r = dot3(rel, right);

    let margin_f = (f - min_f).min(max_f - f);
    let margin_r = (r - min_r).min(max_r - r);
    let support_margin_mm = margin_f.min(margin_r);

    BalanceResult {
        com_mm,
        support_margin_mm,
        stable: support_margin_mm >= 0.0,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_lm_from_seed(
    mut angles: ArmAngles,
    shoulder: [f64; 3],
    side: ArmSide,
    anthro: &Anthropometry,
    fwd: [f64; 3],
    right: [f64; 3],
    target_mm: [f64; 3],
    max_iter: usize,
) -> ArmIkResult {
    angles.clamp_coupled_limits();
    let neutral = ArmAngles {
        shoulder_flex: 0.25,
        shoulder_abd: 0.1,
        shoulder_rot: 0.0,
        elbow_flex: 0.75,
        forearm_pro: 0.0,
        wrist_flex: 0.0,
        wrist_dev: 0.0,
    }
    .to_array();

    let mut pos = forward_kinematics_arm(shoulder, side, angles, anthro, fwd, right).2;
    let mut err = sub3(target_mm, pos);
    let mut res = norm3(err);
    let mut lambda = 1e-2_f64;
    let mut iters = 0usize;

    for iter in 0..max_iter {
        iters = iter + 1;
        if res < 1e-6 {
            break;
        }

        let q = angles.to_array();
        let jac = compute_jacobian_3x7(q, shoulder, side, anthro, fwd, right);

        // Normal equations: H = J^T J + lambda * I_7, g = J^T e
        let mut h = [[0.0_f64; 7]; 7];
        let mut g = [0.0_f64; 7];
        for i in 0..7 {
            g[i] = jac[0][i] * err[0] + jac[1][i] * err[1] + jac[2][i] * err[2];
            for j in 0..7 {
                h[i][j] = jac[0][i] * jac[0][j] + jac[1][i] * jac[1][j] + jac[2][i] * jac[2][j];
            }
            h[i][i] += lambda;
        }

        let Some(dq_task) = solve_spd_7x7(&h, &g) else {
            lambda = (lambda * 10.0).min(1e6);
            continue;
        };

        // Null-space comfort projection: dq_null = (I - H^{-1} J^T J) * (q_neutral - q)
        let mut dq_comfort = [0.0_f64; 7];
        for i in 0..7 {
            dq_comfort[i] = neutral[i] - q[i];
        }
        let mut j_c = [0.0_f64; 3];
        for row in 0..3 {
            let mut s = 0.0;
            for col in 0..7 {
                s += jac[row][col] * dq_comfort[col];
            }
            j_c[row] = s;
        }
        let mut jt_jc = [0.0_f64; 7];
        for i in 0..7 {
            jt_jc[i] = jac[0][i] * j_c[0] + jac[1][i] * j_c[1] + jac[2][i] * j_c[2];
        }
        let null_weight = if res > 1e-2 { 0.04 } else { 0.0 };
        let dq_with_null = if null_weight > 0.0
            && let Some(proj) = solve_spd_7x7(&h, &jt_jc)
        {
            let mut combined = [0.0_f64; 7];
            for i in 0..7 {
                combined[i] = dq_task[i] + null_weight * (dq_comfort[i] - proj[i]);
            }
            combined
        } else {
            dq_task
        };

        let cand_null = apply_step(q, dq_with_null);
        let pos_null = forward_kinematics_arm(shoulder, side, cand_null, anthro, fwd, right).2;
        let res_null = norm3(sub3(target_mm, pos_null));

        if res_null < res {
            angles = cand_null;
            pos = pos_null;
            err = sub3(target_mm, pos);
            res = res_null;
            lambda = (lambda * 0.3).max(1e-9);
            continue;
        }

        // Fall back to pure task step without null-space comfort bias.
        let cand_task = apply_step(q, dq_task);
        let pos_task = forward_kinematics_arm(shoulder, side, cand_task, anthro, fwd, right).2;
        let res_task = norm3(sub3(target_mm, pos_task));

        if res_task < res {
            angles = cand_task;
            pos = pos_task;
            err = sub3(target_mm, pos);
            res = res_task;
            lambda = (lambda * 0.5).max(1e-9);
        } else {
            lambda = (lambda * 5.0).min(1e6);
            if lambda >= 1e6 {
                break;
            }
        }
    }

    ArmIkResult {
        angles,
        end_effector_mm: pos,
        residual_mm: res,
        reachable: res < 1e-2,
        iterations: iters,
    }
}

fn apply_step(q: [f64; 7], dq: [f64; 7]) -> ArmAngles {
    let mut next = [0.0_f64; 7];
    for i in 0..7 {
        let step = if dq[i].is_finite() {
            dq[i].clamp(-0.6, 0.6)
        } else {
            0.0
        };
        next[i] = q[i] + step;
    }
    let mut ang = ArmAngles::from_array(next);
    ang.clamp_coupled_limits();
    ang
}

fn geometric_arm_seed(
    shoulder: [f64; 3],
    target_mm: [f64; 3],
    anthro: &Anthropometry,
    fwd: [f64; 3],
    out: [f64; 3],
    up: [f64; 3],
) -> ArmAngles {
    let delta = sub3(target_mm, shoulder);
    let dist = norm3(delta).max(1e-6);
    let df = dot3(delta, fwd);
    let d_out = dot3(delta, out);
    let du = dot3(delta, up);

    let l1 = anthro.upper_arm_mm;
    let l2 = anthro.forearm_mm + anthro.hand_length_mm;
    let cos_elbow = ((dist * dist - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)).clamp(-1.0, 1.0);
    let elbow_flex = cos_elbow.acos().clamp(0.15, 2.35);

    let elev_plane = df.hypot(-du);
    let shoulder_abd = d_out.atan2(elev_plane.max(1e-6));
    let raw_flex = df.atan2(-du);
    let shoulder_flex = raw_flex - 0.35 * elbow_flex;

    let mut seed = ArmAngles {
        shoulder_flex,
        shoulder_abd,
        shoulder_rot: 0.0,
        elbow_flex,
        forearm_pro: 0.0,
        wrist_flex: 0.0,
        wrist_dev: 0.0,
    };
    seed.clamp_coupled_limits();
    seed
}

fn compute_jacobian_3x7(
    q: [f64; 7],
    shoulder: [f64; 3],
    side: ArmSide,
    anthro: &Anthropometry,
    fwd: [f64; 3],
    right: [f64; 3],
) -> [[f64; 7]; 3] {
    let h = 1e-6_f64;
    let inv_2h = 0.5 / h;
    let mut jac = [[0.0_f64; 7]; 3];

    for col in 0..7 {
        let mut qp = q;
        let mut qm = q;
        qp[col] += h;
        qm[col] -= h;
        let pp = forward_kinematics_arm(
            shoulder,
            side,
            ArmAngles::from_array(qp),
            anthro,
            fwd,
            right,
        )
        .2;
        let pm = forward_kinematics_arm(
            shoulder,
            side,
            ArmAngles::from_array(qm),
            anthro,
            fwd,
            right,
        )
        .2;
        jac[0][col] = (pp[0] - pm[0]) * inv_2h;
        jac[1][col] = (pp[1] - pm[1]) * inv_2h;
        jac[2][col] = (pp[2] - pm[2]) * inv_2h;
    }

    jac
}

fn forward_kinematics_arm(
    shoulder: [f64; 3],
    side: ArmSide,
    angles: ArmAngles,
    anthro: &Anthropometry,
    fwd: [f64; 3],
    right: [f64; 3],
) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let side_sign = match side {
        ArmSide::Right => 1.0,
        ArmSide::Left => -1.0,
    };
    let down = [0.0, 0.0, -1.0];
    let abd_axis = scale3(fwd, -side_sign);

    let r_flex = rot_axis(right, angles.shoulder_flex);
    let r_abd = rot_axis(abd_axis, angles.shoulder_abd);
    let r_rot = rot_axis(down, side_sign * angles.shoulder_rot);
    let r_shoulder = mat3_mul(mat3_mul(r_flex, r_abd), r_rot);

    let upper_dir = mat3_vec(r_shoulder, down);
    let elbow = add3(shoulder, scale3(upper_dir, anthro.upper_arm_mm));

    let r_elbow = mat3_mul(r_shoulder, rot_axis(right, angles.elbow_flex));
    let forearm_dir = mat3_vec(r_elbow, down);
    let wrist = add3(elbow, scale3(forearm_dir, anthro.forearm_mm));

    let r_forearm = mat3_mul(r_elbow, rot_axis(down, side_sign * angles.forearm_pro));
    let r_wrist = mat3_mul(
        mat3_mul(r_forearm, rot_axis(right, angles.wrist_flex)),
        rot_axis(abd_axis, angles.wrist_dev),
    );
    let hand_dir = mat3_vec(r_wrist, down);
    let hand = add3(wrist, scale3(hand_dir, anthro.hand_length_mm));

    (elbow, wrist, hand)
}

fn solve_spd_7x7(a: &[[f64; 7]; 7], b: &[f64; 7]) -> Option<[f64; 7]> {
    let mut l = [[0.0_f64; 7]; 7];
    for i in 0..7 {
        for j in 0..=i {
            let mut sum = a[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    return None;
                }
                l[i][i] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }

    let mut y = [0.0_f64; 7];
    for i in 0..7 {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i][k] * y[k];
        }
        y[i] = sum / l[i][i];
    }

    let mut x = [0.0_f64; 7];
    for i in (0..7).rev() {
        let mut sum = y[i];
        for k in (i + 1)..7 {
            sum -= l[k][i] * x[k];
        }
        x[i] = sum / l[i][i];
        if !x[i].is_finite() {
            return None;
        }
    }
    Some(x)
}

fn basis_from_yaw(yaw_deg: f64) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let yaw = if yaw_deg.is_finite() {
        yaw_deg.to_radians()
    } else {
        0.0
    };
    let (s, c) = yaw.sin_cos();
    let fwd = [c, s, 0.0];
    let right = [s, -c, 0.0];
    let up = [0.0, 0.0, 1.0];
    (fwd, right, up)
}

fn rot_axis(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
    let len = norm3(axis);
    if !len.is_finite() || len <= 1e-15 || !angle.is_finite() {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let ux = axis[0] / len;
    let uy = axis[1] / len;
    let uz = axis[2] / len;
    let (s, c) = angle.sin_cos();
    let omc = 1.0 - c;
    [
        [
            c + ux * ux * omc,
            ux * uy * omc - uz * s,
            ux * uz * omc + uy * s,
        ],
        [
            uy * ux * omc + uz * s,
            c + uy * uy * omc,
            uy * uz * omc - ux * s,
        ],
        [
            uz * ux * omc - uy * s,
            uz * uy * omc + ux * s,
            c + uz * uz * omc,
        ],
    ]
}

#[inline]
fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

#[inline]
fn mat3_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn sanitize(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn sanitize3(v: [f64; 3]) -> [f64; 3] {
    [sanitize(v[0]), sanitize(v[1]), sanitize(v[2])]
}

#[inline]
fn is_finite3(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    add3(a, scale3(sub3(b, a), t))
}
