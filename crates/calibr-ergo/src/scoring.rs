//! Exact published RULA (McAtamney & Corlett 1993), REBA (Hignett & McAtamney 2000),
//! and Revised NIOSH 1991 (Waters et al. 1993) ergonomic risk scoring.

use serde::{Deserialize, Serialize};

use crate::kinematics::{ArmSide, ManikinSkeleton};

/// Hand-to-object grip coupling quality used by REBA and Revised NIOSH (1991).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CouplingQuality {
    /// Well-fitting handles or optimal grip cutouts.
    Good,
    /// Acceptable hand hold, fingers flexed ~90° without ideal handles.
    Fair,
    /// Awkward, bulky, or slippery grip with poor hand hold.
    Poor,
    /// Unsafe or absent hand hold (REBA score `+3`, NIOSH poor multiplier).
    Unacceptable,
}

/// Posture and loading inputs for Rapid Upper Limb Assessment (RULA).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RulaInput {
    /// Upper arm flexion (`+`) / extension (`-`) angle in degrees.
    pub upper_arm_flex_deg: f64,
    /// Shoulder is elevated (`+1`).
    pub shoulder_raised: bool,
    /// Upper arm is abducted (`+1`).
    pub upper_arm_abducted: bool,
    /// Arm is supported or person is leaning (`-1`).
    pub arm_supported: bool,
    /// Lower arm (elbow) flexion angle in degrees.
    pub lower_arm_flex_deg: f64,
    /// Working across midline or out to side (`+1`).
    pub lower_arm_across_midline: bool,
    /// Wrist flexion (`+`) / extension (`-`) angle in degrees.
    pub wrist_flex_deg: f64,
    /// Wrist radial/ulnar deviation from midline (`+1`).
    pub wrist_deviated: bool,
    /// Forearm twisted near end of pronation/supination range (`2` vs `1`).
    pub wrist_twist_extreme: bool,
    /// Neck flexion (`+`) / extension (`-`) angle in degrees.
    pub neck_flex_deg: f64,
    /// Neck twisted (`+1`).
    pub neck_twisted: bool,
    /// Neck side-bent (`+1`).
    pub neck_side_bent: bool,
    /// Trunk flexion angle in degrees (`0°` upright).
    pub trunk_flex_deg: f64,
    /// Trunk twisted (`+1`).
    pub trunk_twisted: bool,
    /// Trunk side-bent (`+1`).
    pub trunk_side_bent: bool,
    /// Legs and feet are well supported and balanced (`1` vs `2`).
    pub legs_supported: bool,
    /// Held or applied external load in kg.
    pub load_kg: f64,
    /// Posture is static (> 1 min) or repeated (> 4/min).
    pub repeated_or_static: bool,
}

impl RulaInput {
    /// Extracts a [`RulaInput`] directly from a posed [`ManikinSkeleton`].
    #[must_use]
    pub fn from_skeleton(
        skeleton: &ManikinSkeleton,
        side: ArmSide,
        load_kg: f64,
        repeated_or_static: bool,
    ) -> Self {
        let arm = match side {
            ArmSide::Left => skeleton.left_arm,
            ArmSide::Right => skeleton.right_arm,
        };
        let upper_arm_flex_deg = arm.shoulder_flex.to_degrees();
        let abd_deg = arm.shoulder_abd.to_degrees();
        let lower_arm_flex_deg = arm.elbow_flex.to_degrees();
        let wrist_flex_deg = arm.wrist_flex.to_degrees();
        let wrist_dev_deg = arm.wrist_dev.to_degrees();
        let forearm_pro_deg = arm.forearm_pro.to_degrees();

        Self {
            upper_arm_flex_deg,
            shoulder_raised: upper_arm_flex_deg > 110.0,
            upper_arm_abducted: abd_deg > 20.0,
            arm_supported: false,
            lower_arm_flex_deg,
            lower_arm_across_midline: abd_deg < -10.0 || abd_deg > 45.0,
            wrist_flex_deg,
            wrist_deviated: wrist_dev_deg.abs() > 10.0,
            wrist_twist_extreme: forearm_pro_deg.abs() > 45.0,
            neck_flex_deg: skeleton.neck_flex_deg,
            neck_twisted: false,
            neck_side_bent: false,
            trunk_flex_deg: skeleton.trunk_flex_deg,
            trunk_twisted: false,
            trunk_side_bent: false,
            legs_supported: true,
            load_kg: nonneg_finite(load_kg),
            repeated_or_static,
        }
    }
}

/// Rapid Upper Limb Assessment (RULA) result per McAtamney & Corlett (1993).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RulaResult {
    /// Combined arm/wrist Score A (`Table A + muscle + force`).
    pub score_a: u8,
    /// Combined neck/trunk/leg Score B (`Table B + muscle + force`).
    pub score_b: u8,
    /// Final RULA Grand Score from Table C (`1..=7`).
    pub grand_score: u8,
    /// Action level (`1..=4`).
    pub action_level: u8,
    /// Human-readable action level recommendation.
    pub summary: &'static str,
}

/// Evaluates RULA using exact McAtamney & Corlett (1993) Tables A, B, and C.
#[must_use]
pub fn evaluate_rula(input: &RulaInput) -> RulaResult {
    let ua = upper_arm_posture_score(
        input.upper_arm_flex_deg,
        input.shoulder_raised,
        input.upper_arm_abducted,
        input.arm_supported,
    );

    let la_base: u8 = if (60.0..=100.0).contains(&input.lower_arm_flex_deg) {
        1
    } else {
        2
    };
    let la = (la_base + u8::from(input.lower_arm_across_midline)).clamp(1, 3) as usize;

    let w_base: u8 = if input.wrist_flex_deg.abs() <= 2.0 {
        1
    } else if input.wrist_flex_deg.abs() <= 15.0 {
        2
    } else {
        3
    };
    let w = (w_base + u8::from(input.wrist_deviated)).clamp(1, 4) as usize;
    let wt = if input.wrist_twist_extreme { 2 } else { 1 };

    let table_a = RULA_TABLE_A[ua - 1][la - 1][w - 1][wt - 1];
    let muscle = u8::from(input.repeated_or_static);
    let force = rula_force_score(input.load_kg, input.repeated_or_static);
    let score_a = table_a.saturating_add(muscle).saturating_add(force);

    let neck_base: u8 = if input.neck_flex_deg < 0.0 {
        4
    } else if input.neck_flex_deg <= 10.0 {
        1
    } else if input.neck_flex_deg <= 20.0 {
        2
    } else {
        3
    };
    let neck = (neck_base + u8::from(input.neck_twisted) + u8::from(input.neck_side_bent))
        .clamp(1, 6) as usize;

    let trunk_base: u8 = if input.trunk_flex_deg <= 2.0 {
        1
    } else if input.trunk_flex_deg <= 20.0 {
        2
    } else if input.trunk_flex_deg <= 60.0 {
        3
    } else {
        4
    };
    let trunk = (trunk_base + u8::from(input.trunk_twisted) + u8::from(input.trunk_side_bent))
        .clamp(1, 6) as usize;
    let legs = if input.legs_supported { 1 } else { 2 };

    let table_b = RULA_TABLE_B[neck - 1][trunk - 1][legs - 1];
    let score_b = table_b.saturating_add(muscle).saturating_add(force);

    let row = (score_a.clamp(1, 8) - 1) as usize;
    let col = (score_b.clamp(1, 7) - 1) as usize;
    let grand_score = RULA_TABLE_C[row][col];

    let (action_level, summary) = match grand_score {
        1..=2 => (1, "Acceptable posture"),
        3..=4 => (2, "Further investigation; change may be needed"),
        5..=6 => (3, "Investigation and changes required soon"),
        _ => (4, "Investigation and changes required immediately"),
    };

    RulaResult {
        score_a,
        score_b,
        grand_score,
        action_level,
        summary,
    }
}

fn rula_force_score(load_kg: f64, repeated_or_static: bool) -> u8 {
    let kg = nonneg_finite(load_kg);
    if kg < 2.0 {
        0
    } else if kg <= 10.0 {
        if repeated_or_static { 2 } else { 1 }
    } else if repeated_or_static {
        3
    } else {
        2
    }
}

/// Posture, load, coupling, and activity inputs for Rapid Entire Body Assessment (REBA).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RebaInput {
    /// Trunk flexion (`+`) / extension (`-`) in degrees.
    pub trunk_flex_deg: f64,
    /// Trunk twisted or side-bent (`+1`).
    pub trunk_twisted_or_bent: bool,
    /// Neck flexion (`+`) / extension (`-`) in degrees.
    pub neck_flex_deg: f64,
    /// Neck twisted or side-bent (`+1`).
    pub neck_twisted_or_bent: bool,
    /// Bilateral weight-bearing or seated (`1`) versus unilateral/unstable (`2`).
    pub legs_bilateral: bool,
    /// Knee flexion angle in degrees (`30..=60` adds `+1`, `>60` adds `+2`).
    pub knee_flex_deg: f64,
    /// External load or force in kg.
    pub load_kg: f64,
    /// Rapid or shock buildup of force (`+1`).
    pub shock_force: bool,
    /// Upper arm flexion (`+`) / extension (`-`) in degrees.
    pub upper_arm_flex_deg: f64,
    /// Shoulder raised (`+1`).
    pub shoulder_raised: bool,
    /// Upper arm abducted (`+1`).
    pub upper_arm_abducted: bool,
    /// Arm supported or gravity-assisted (`-1`).
    pub arm_supported: bool,
    /// Lower arm (elbow) flexion angle in degrees.
    pub lower_arm_flex_deg: f64,
    /// Wrist flexion (`+`) / extension (`-`) angle in degrees.
    pub wrist_flex_deg: f64,
    /// Wrist deviated or twisted (`+1`).
    pub wrist_deviated_or_twisted: bool,
    /// Hand-object grip coupling quality.
    pub coupling: CouplingQuality,
    /// Activity score (`0..=3`: static, repeated small-range, or rapid large posture changes).
    pub activity_score: u8,
}

impl RebaInput {
    /// Extracts a [`RebaInput`] directly from a posed [`ManikinSkeleton`].
    #[must_use]
    pub fn from_skeleton(
        skeleton: &ManikinSkeleton,
        side: ArmSide,
        load_kg: f64,
        coupling: CouplingQuality,
    ) -> Self {
        let arm = match side {
            ArmSide::Left => skeleton.left_arm,
            ArmSide::Right => skeleton.right_arm,
        };
        let upper_arm_flex_deg = arm.shoulder_flex.to_degrees();
        let abd_deg = arm.shoulder_abd.to_degrees();
        let lower_arm_flex_deg = arm.elbow_flex.to_degrees();
        let wrist_flex_deg = arm.wrist_flex.to_degrees();
        let wrist_dev_deg = arm.wrist_dev.to_degrees();
        let forearm_pro_deg = arm.forearm_pro.to_degrees();

        Self {
            trunk_flex_deg: skeleton.trunk_flex_deg,
            trunk_twisted_or_bent: false,
            neck_flex_deg: skeleton.neck_flex_deg,
            neck_twisted_or_bent: false,
            legs_bilateral: true,
            knee_flex_deg: 0.0,
            load_kg: nonneg_finite(load_kg),
            shock_force: false,
            upper_arm_flex_deg,
            shoulder_raised: upper_arm_flex_deg > 110.0,
            upper_arm_abducted: abd_deg > 20.0,
            arm_supported: false,
            lower_arm_flex_deg,
            wrist_flex_deg,
            wrist_deviated_or_twisted: wrist_dev_deg.abs() > 10.0 || forearm_pro_deg.abs() > 45.0,
            coupling,
            activity_score: 0,
        }
    }
}

/// Rapid Entire Body Assessment (REBA) result per Hignett & McAtamney (2000).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RebaResult {
    /// Trunk/neck/legs Score A (`Table A + load`).
    pub score_a: u8,
    /// Upper/lower arm/wrist Score B (`Table B + coupling`).
    pub score_b: u8,
    /// Final REBA Grand Score (`Table C + activity`, `1..=15`).
    pub grand_score: u8,
    /// Published REBA risk tier (`Negligible`, `Low`, `Medium`, `High`, `Very High`).
    pub risk_level: &'static str,
}

/// Evaluates REBA using exact Hignett & McAtamney (2000) Tables A, B, and C.
#[must_use]
pub fn evaluate_reba(input: &RebaInput) -> RebaResult {
    let trunk_base: u8 = if input.trunk_flex_deg.abs() <= 2.0 {
        1
    } else if input.trunk_flex_deg.abs() <= 20.0 {
        2
    } else if input.trunk_flex_deg < -20.0 || input.trunk_flex_deg <= 60.0 {
        3
    } else {
        4
    };
    let trunk = (trunk_base + u8::from(input.trunk_twisted_or_bent)).clamp(1, 5) as usize;

    let neck_base: u8 = if (0.0..=20.0).contains(&input.neck_flex_deg) {
        1
    } else {
        2
    };
    let neck = (neck_base + u8::from(input.neck_twisted_or_bent)).clamp(1, 3) as usize;

    let legs_base: u8 = if input.legs_bilateral { 1 } else { 2 };
    let knee_add: u8 = if input.knee_flex_deg > 60.0 {
        2
    } else if input.knee_flex_deg >= 30.0 {
        1
    } else {
        0
    };
    let legs = (legs_base + knee_add).clamp(1, 4) as usize;

    let table_a = REBA_TABLE_A[trunk - 1][neck - 1][legs - 1];
    let load_kg = nonneg_finite(input.load_kg);
    let load_score: u8 = if load_kg < 5.0 {
        0
    } else if load_kg <= 10.0 {
        1
    } else {
        2
    } + u8::from(input.shock_force);
    let score_a = table_a.saturating_add(load_score);

    let ua = upper_arm_posture_score(
        input.upper_arm_flex_deg,
        input.shoulder_raised,
        input.upper_arm_abducted,
        input.arm_supported,
    );

    let la: usize = if (60.0..=100.0).contains(&input.lower_arm_flex_deg) {
        1
    } else {
        2
    };

    let w_base: u8 = if input.wrist_flex_deg.abs() <= 15.0 {
        1
    } else {
        2
    };
    let w = (w_base + u8::from(input.wrist_deviated_or_twisted)).clamp(1, 3) as usize;

    let table_b = REBA_TABLE_B[ua - 1][la - 1][w - 1];
    let coupling_score: u8 = match input.coupling {
        CouplingQuality::Good => 0,
        CouplingQuality::Fair => 1,
        CouplingQuality::Poor => 2,
        CouplingQuality::Unacceptable => 3,
    };
    let score_b = table_b.saturating_add(coupling_score);

    let row = (score_a.clamp(1, 12) - 1) as usize;
    let col = (score_b.clamp(1, 12) - 1) as usize;
    let grand_score = REBA_TABLE_C[row][col].saturating_add(input.activity_score.min(3));

    let risk_level = match grand_score {
        0..=1 => "Negligible",
        2..=3 => "Low",
        4..=7 => "Medium",
        8..=10 => "High",
        _ => "Very High",
    };

    RebaResult {
        score_a,
        score_b,
        grand_score,
        risk_level,
    }
}

/// Inputs for the Revised NIOSH (1991) Lifting Equation (Waters et al. 1993).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NioshLiftInput {
    /// Horizontal distance `H` from midpoint between ankles to hands in cm.
    pub horizontal_cm: f64,
    /// Vertical height `V` of the hands above the floor in cm.
    pub vertical_cm: f64,
    /// Vertical travel distance `D` between lift origin and destination in cm.
    pub travel_cm: f64,
    /// Angle of asymmetry `A` (trunk twist from sagittal plane) in degrees.
    pub asymmetry_deg: f64,
    /// Average lifting frequency in lifts per minute.
    pub frequency_lifts_per_min: f64,
    /// Continuous lifting duration in hours (`<= 1.0`, `<= 2.0`, `<= 8.0`).
    pub duration_hours: f64,
    /// Hand-object coupling quality.
    pub coupling: CouplingQuality,
    /// Actual lifted load weight in kg.
    pub load_kg: f64,
}

/// Revised NIOSH (1991) Lifting Equation multipliers, Recommended Weight Limit, and Lifting Index.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NioshResult {
    /// Horizontal Multiplier (`HM = min(1, 25 / H)`).
    pub hm: f64,
    /// Vertical Multiplier (`VM = max(0, 1 - 0.003 * |V - 75|)`).
    pub vm: f64,
    /// Distance Multiplier (`DM = min(1, 0.82 + 4.5 / D)`).
    pub dm: f64,
    /// Asymmetric Multiplier (`AM = max(0, 1 - 0.0032 * A)`).
    pub am: f64,
    /// Frequency Multiplier (`FM`) from Waters et al. (1993) Table 5.
    pub fm: f64,
    /// Coupling Multiplier (`CM`) from Waters et al. (1993) Table 7.
    pub cm: f64,
    /// Recommended Weight Limit (`RWL = 23 * HM * VM * DM * AM * FM * CM`) in kg.
    pub rwl_kg: f64,
    /// Lifting Index (`LI = load_kg / rwl_kg`).
    pub lifting_index: f64,
    /// Risk tier (`Acceptable`, `Moderate`, `High`, `Very High`).
    pub risk_level: &'static str,
}

/// Evaluates the Revised NIOSH (1991) Lifting Equation (`LC = 23.0 kg`, Waters et al. 1993).
#[must_use]
pub fn evaluate_niosh_lift(input: &NioshLiftInput) -> NioshResult {
    const LOAD_CONSTANT_KG: f64 = 23.0;

    let h = input.horizontal_cm;
    let hm = if !h.is_finite() || h > 63.0 {
        0.0
    } else {
        (25.0 / h.max(25.0)).min(1.0)
    };

    let v = input.vertical_cm;
    let vm = if !v.is_finite() || !(0.0..=175.0).contains(&v) {
        0.0
    } else {
        (1.0 - 0.003 * (v - 75.0).abs()).max(0.0)
    };

    let d = input.travel_cm.abs();
    let dm = if !d.is_finite() || d > 175.0 {
        0.0
    } else {
        (0.82 + 4.5 / d.max(25.0)).min(1.0)
    };

    let a = input.asymmetry_deg.abs();
    let am = if !a.is_finite() || a > 135.0 {
        0.0
    } else {
        (1.0 - 0.0032 * a).max(0.0)
    };

    let fm = niosh_frequency_multiplier(
        input.frequency_lifts_per_min,
        input.duration_hours,
        v < 75.0,
    );
    let cm = niosh_coupling_multiplier(input.coupling, v < 75.0);

    let rwl_kg = LOAD_CONSTANT_KG * hm * vm * dm * am * fm * cm;
    let load_kg = nonneg_finite(input.load_kg);
    let lifting_index = if rwl_kg > 1e-9 {
        load_kg / rwl_kg
    } else if load_kg > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };

    let risk_level = if lifting_index <= 1.0 {
        "Acceptable"
    } else if lifting_index <= 2.0 {
        "Moderate"
    } else if lifting_index <= 3.0 {
        "High"
    } else {
        "Very High"
    };

    NioshResult {
        hm,
        vm,
        dm,
        am,
        fm,
        cm,
        rwl_kg,
        lifting_index,
        risk_level,
    }
}

fn niosh_coupling_multiplier(coupling: CouplingQuality, v_lt_75: bool) -> f64 {
    match coupling {
        CouplingQuality::Good => 1.00,
        CouplingQuality::Fair => {
            if v_lt_75 {
                0.95
            } else {
                1.00
            }
        }
        CouplingQuality::Poor | CouplingQuality::Unacceptable => 0.90,
    }
}

/// Waters et al. (1993) Table 5 Frequency Multiplier with linear interpolation between table rows.
fn niosh_frequency_multiplier(freq: f64, duration_hours: f64, v_lt_75: bool) -> f64 {
    if !freq.is_finite() || !duration_hours.is_finite() || freq < 0.0 || duration_hours > 8.0 {
        return 0.0;
    }
    if freq > 15.0 {
        return 0.0;
    }

    // Columns: [<=1h (V<75), <=1h (V>=75), <=2h (V<75), <=2h (V>=75), <=8h (V<75), <=8h (V>=75)]
    const FM_TABLE: [(f64, [f64; 6]); 17] = [
        (0.2, [1.00, 1.00, 0.95, 0.95, 0.85, 0.85]),
        (0.5, [0.97, 0.97, 0.92, 0.92, 0.81, 0.81]),
        (1.0, [0.94, 0.94, 0.88, 0.88, 0.75, 0.75]),
        (2.0, [0.91, 0.91, 0.84, 0.84, 0.65, 0.65]),
        (3.0, [0.88, 0.88, 0.79, 0.79, 0.55, 0.55]),
        (4.0, [0.84, 0.84, 0.72, 0.72, 0.45, 0.45]),
        (5.0, [0.80, 0.80, 0.60, 0.60, 0.35, 0.35]),
        (6.0, [0.75, 0.75, 0.50, 0.50, 0.27, 0.27]),
        (7.0, [0.70, 0.70, 0.42, 0.42, 0.22, 0.22]),
        (8.0, [0.60, 0.60, 0.35, 0.35, 0.18, 0.18]),
        (9.0, [0.52, 0.52, 0.30, 0.30, 0.00, 0.15]),
        (10.0, [0.45, 0.45, 0.26, 0.26, 0.00, 0.13]),
        (11.0, [0.41, 0.41, 0.00, 0.23, 0.00, 0.00]),
        (12.0, [0.37, 0.37, 0.00, 0.21, 0.00, 0.00]),
        (13.0, [0.00, 0.34, 0.00, 0.00, 0.00, 0.00]),
        (14.0, [0.00, 0.31, 0.00, 0.00, 0.00, 0.00]),
        (15.0, [0.00, 0.28, 0.00, 0.00, 0.00, 0.00]),
    ];

    let dur_col = if duration_hours <= 1.0 {
        0
    } else if duration_hours <= 2.0 {
        2
    } else {
        4
    };
    let col = dur_col + usize::from(!v_lt_75);

    if freq <= FM_TABLE[0].0 {
        return FM_TABLE[0].1[col];
    }
    for win in FM_TABLE.windows(2) {
        let (f0, row0) = win[0];
        let (f1, row1) = win[1];
        if freq <= f1 {
            let t = ((freq - f0) / (f1 - f0)).clamp(0.0, 1.0);
            return row0[col] + t * (row1[col] - row0[col]);
        }
    }
    0.0
}

#[inline]
fn nonneg_finite(v: f64) -> f64 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

fn upper_arm_posture_score(
    upper_arm_flex_deg: f64,
    shoulder_raised: bool,
    upper_arm_abducted: bool,
    arm_supported: bool,
) -> usize {
    let ua_base: i8 = if upper_arm_flex_deg < -20.0 {
        2
    } else if upper_arm_flex_deg <= 20.0 {
        1
    } else if upper_arm_flex_deg <= 45.0 {
        2
    } else if upper_arm_flex_deg <= 90.0 {
        3
    } else {
        4
    };
    (ua_base + i8::from(shoulder_raised) + i8::from(upper_arm_abducted) - i8::from(arm_supported))
        .clamp(1, 6) as usize
}

// Published McAtamney & Corlett (1993) RULA Table A: [upper_arm 1..=6][lower_arm 1..=3][wrist 1..=4][twist 1..=2]
const RULA_TABLE_A: [[[[u8; 2]; 4]; 3]; 6] = [
    // Upper arm 1
    [
        [[1, 2], [2, 2], [2, 3], [3, 3]],
        [[2, 2], [2, 2], [3, 3], [3, 3]],
        [[2, 3], [3, 3], [3, 3], [4, 4]],
    ],
    // Upper arm 2
    [
        [[2, 3], [3, 3], [3, 4], [4, 4]],
        [[3, 3], [3, 3], [3, 4], [4, 4]],
        [[3, 4], [4, 4], [4, 4], [5, 5]],
    ],
    // Upper arm 3
    [
        [[3, 3], [4, 4], [4, 4], [5, 5]],
        [[3, 4], [4, 4], [4, 4], [5, 5]],
        [[4, 4], [4, 4], [4, 5], [5, 5]],
    ],
    // Upper arm 4
    [
        [[4, 4], [4, 4], [4, 5], [5, 5]],
        [[4, 4], [4, 4], [4, 5], [5, 5]],
        [[4, 4], [4, 5], [5, 5], [6, 6]],
    ],
    // Upper arm 5
    [
        [[5, 5], [5, 5], [5, 6], [6, 7]],
        [[5, 6], [6, 6], [6, 7], [7, 7]],
        [[6, 6], [6, 7], [7, 7], [7, 8]],
    ],
    // Upper arm 6
    [
        [[7, 7], [7, 7], [7, 8], [8, 9]],
        [[8, 8], [8, 8], [8, 9], [9, 9]],
        [[9, 9], [9, 9], [9, 9], [9, 9]],
    ],
];

// Published McAtamney & Corlett (1993) RULA Table B: [neck 1..=6][trunk 1..=6][legs 1..=2]
const RULA_TABLE_B: [[[u8; 2]; 6]; 6] = [
    [[1, 3], [2, 3], [3, 4], [5, 5], [6, 6], [7, 7]],
    [[2, 3], [2, 3], [4, 5], [5, 5], [6, 7], [7, 7]],
    [[3, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, 7]],
    [[5, 5], [5, 6], [6, 7], [7, 7], [7, 7], [8, 8]],
    [[7, 7], [7, 7], [7, 8], [8, 8], [8, 8], [8, 8]],
    [[8, 8], [8, 8], [8, 8], [8, 9], [9, 9], [9, 9]],
];

// Published McAtamney & Corlett (1993) RULA Table C: [score_a 1..=8+][score_b 1..=7+]
const RULA_TABLE_C: [[u8; 7]; 8] = [
    [1, 2, 3, 3, 4, 5, 5],
    [2, 2, 3, 4, 4, 5, 5],
    [3, 3, 3, 4, 4, 5, 6],
    [3, 3, 3, 4, 5, 6, 6],
    [4, 4, 4, 5, 6, 7, 7],
    [4, 4, 5, 6, 6, 7, 7],
    [5, 5, 6, 6, 7, 7, 7],
    [5, 5, 6, 7, 7, 7, 7],
];

// Published Hignett & McAtamney (2000) REBA Table A: [trunk 1..=5][neck 1..=3][legs 1..=4]
const REBA_TABLE_A: [[[u8; 4]; 3]; 5] = [
    [[1, 2, 3, 4], [1, 2, 3, 4], [3, 3, 5, 6]],
    [[2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7]],
    [[2, 4, 5, 6], [4, 5, 6, 7], [5, 6, 7, 8]],
    [[3, 5, 6, 7], [5, 6, 7, 8], [6, 7, 8, 9]],
    [[4, 6, 7, 8], [6, 7, 8, 9], [7, 8, 9, 9]],
];

// Published Hignett & McAtamney (2000) REBA Table B: [upper_arm 1..=6][lower_arm 1..=2][wrist 1..=3]
const REBA_TABLE_B: [[[u8; 3]; 2]; 6] = [
    [[1, 2, 2], [1, 2, 3]],
    [[1, 2, 3], [2, 3, 4]],
    [[3, 4, 5], [4, 5, 5]],
    [[4, 5, 5], [5, 6, 7]],
    [[6, 7, 8], [7, 8, 8]],
    [[7, 8, 8], [8, 9, 9]],
];

// Published Hignett & McAtamney (2000) REBA Table C: [score_a 1..=12][score_b 1..=12]
const REBA_TABLE_C: [[u8; 12]; 12] = [
    [1, 1, 1, 2, 3, 3, 4, 5, 6, 7, 7, 7],
    [1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 7, 8],
    [2, 3, 3, 3, 4, 5, 6, 7, 7, 8, 8, 8],
    [3, 4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9],
    [4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9, 9],
    [6, 6, 6, 7, 8, 8, 9, 9, 10, 10, 10, 10],
    [7, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11, 11],
    [8, 8, 8, 9, 10, 10, 10, 10, 10, 11, 11, 11],
    [9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12],
    [10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 12],
    [11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12],
    [12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12],
];
