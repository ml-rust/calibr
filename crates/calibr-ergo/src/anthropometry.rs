//! Public-domain ANSUR II (Gordon et al. 2014) multivariate anthropometry and boundary PCA manikins.

use serde::{Deserialize, Serialize};

/// Biological sex cohort from the ANSUR II anthropometric survey.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Sex {
    /// Female cohort (ANSUR II, N = 1986).
    Female,
    /// Male cohort (ANSUR II, N = 4082).
    Male,
}

/// Primary manikin stance posture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PostureMode {
    /// Upright standing posture with feet planted at `base_origin_mm`.
    Standing,
    /// Upright seated posture with ischial seat reference at `base_origin_mm`.
    Seated,
}

/// Anthropometric population target or multivariate PCA boundary manikin.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ManikinProfile {
    /// 5th-percentile population manikin (`z = -1.6449`).
    Percentile5,
    /// 50th-percentile median population manikin (`z = 0.0`).
    Percentile50,
    /// 95th-percentile population manikin (`z = +1.6449`).
    Percentile95,
    /// Multivariate boundary manikin along orthogonal size, mass, and torso/limb proportion axes.
    BoundaryPca {
        /// Standard normal score along overall skeletal stature (PC1, clamped to `[-4.0, 4.0]`).
        z_stature: f64,
        /// Standard normal score along body mass and breadth (PC2, clamped to `[-4.0, 4.0]`).
        z_bmi: f64,
        /// Standard normal score along torso-to-limb proportion (PC3, positive = longer torso, shorter limbs).
        z_proportion: f64,
    },
}

/// ANSUR II millimeter segment lengths and body mass for an ergonomic manikin.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Anthropometry {
    /// Standing stature from floor to vertex in mm.
    pub stature_mm: f64,
    /// Seated vertex height above seat surface in mm.
    pub sitting_height_mm: f64,
    /// Seated eye height above seat surface in mm.
    pub eye_height_sitting_mm: f64,
    /// Seated acromial (shoulder) height above seat surface in mm.
    pub shoulder_height_sitting_mm: f64,
    /// Biacromial shoulder breadth in mm.
    pub acromial_breadth_mm: f64,
    /// Upper arm link length (acromion to radiale) in mm.
    pub upper_arm_mm: f64,
    /// Forearm link length (radiale to stylion) in mm.
    pub forearm_mm: f64,
    /// Hand length (stylion to dactylion) in mm.
    pub hand_length_mm: f64,
    /// Thigh link length (hip joint to knee joint) in mm.
    pub thigh_mm: f64,
    /// Shank link length (knee joint to ankle joint) in mm.
    pub shank_mm: f64,
    /// Foot length (heel to toe) in mm.
    pub foot_length_mm: f64,
    /// Total body mass in kg.
    pub body_mass_kg: f64,
}

#[derive(Clone, Copy)]
struct Ansur2Stats {
    stature: (f64, f64),
    sitting_height: (f64, f64),
    eye_height_sitting: (f64, f64),
    shoulder_height_sitting: (f64, f64),
    acromial_breadth: (f64, f64),
    upper_arm: (f64, f64),
    forearm: (f64, f64),
    hand_length: (f64, f64),
    thigh: (f64, f64),
    shank: (f64, f64),
    foot_length: (f64, f64),
    body_mass_kg: (f64, f64),
}

const ANSUR2_MALE: Ansur2Stats = Ansur2Stats {
    stature: (1756.2, 68.6),
    sitting_height: (918.4, 35.7),
    eye_height_sitting: (804.0, 33.4),
    shoulder_height_sitting: (601.5, 28.4),
    acromial_breadth: (415.7, 19.2),
    upper_arm: (340.0, 16.8),
    forearm: (269.5, 14.3),
    hand_length: (193.3, 9.9),
    thigh: (448.0, 23.5),
    shank: (440.0, 22.8),
    foot_length: (271.1, 13.1),
    body_mass_kg: (85.5, 14.2),
};

const ANSUR2_FEMALE: Ansur2Stats = Ansur2Stats {
    stature: (1628.5, 64.2),
    sitting_height: (860.1, 33.1),
    eye_height_sitting: (751.4, 31.2),
    shoulder_height_sitting: (561.2, 26.5),
    acromial_breadth: (365.4, 18.0),
    upper_arm: (311.5, 15.6),
    forearm: (243.0, 13.1),
    hand_length: (179.5, 9.3),
    thigh: (416.0, 21.8),
    shank: (404.0, 20.5),
    foot_length: (246.2, 12.1),
    body_mass_kg: (67.8, 11.0),
};

const Z_P95: f64 = 1.644_853_626_951_472_2;

#[inline]
fn clamp_z(v: f64) -> f64 {
    if v.is_finite() {
        v.clamp(-4.0, 4.0)
    } else {
        0.0
    }
}

impl Anthropometry {
    /// Constructs physically consistent ANSUR II dimensions for `sex` and `profile`.
    ///
    /// Uses principal-component covariance loadings across overall stature (PC1),
    /// mass/breadth (PC2), and torso-versus-limb proportion (PC3) so boundary manikins
    /// maintain consistent anatomical ordering.
    #[must_use]
    pub fn from_ansur2(sex: Sex, profile: ManikinProfile) -> Self {
        let s = match sex {
            Sex::Female => ANSUR2_FEMALE,
            Sex::Male => ANSUR2_MALE,
        };

        let (z_stat, z_bmi, z_prop) = match profile {
            ManikinProfile::Percentile5 => (-Z_P95, -0.5 * Z_P95, 0.0),
            ManikinProfile::Percentile50 => (0.0, 0.0, 0.0),
            ManikinProfile::Percentile95 => (Z_P95, 0.5 * Z_P95, 0.0),
            ManikinProfile::BoundaryPca {
                z_stature,
                z_bmi,
                z_proportion,
            } => (clamp_z(z_stature), clamp_z(z_bmi), clamp_z(z_proportion)),
        };

        let stature_mm = (s.stature.0 + s.stature.1 * z_stat).max(1100.0);
        let sitting_height_mm =
            (s.sitting_height.0 + s.sitting_height.1 * (0.88 * z_stat + 0.45 * z_prop)).max(550.0);
        let eye_height_sitting_mm = (s.eye_height_sitting.0
            + s.eye_height_sitting.1 * (0.88 * z_stat + 0.45 * z_prop))
            .clamp(450.0, (sitting_height_mm - 75.0).max(450.0));
        let shoulder_height_sitting_mm = (s.shoulder_height_sitting.0
            + s.shoulder_height_sitting.1 * (0.85 * z_stat + 0.45 * z_prop))
            .clamp(350.0, (eye_height_sitting_mm - 120.0).max(350.0));
        let acromial_breadth_mm = (s.acromial_breadth.0
            + s.acromial_breadth.1 * (0.72 * z_stat + 0.42 * z_bmi))
            .max(240.0);
        let upper_arm_mm =
            (s.upper_arm.0 + s.upper_arm.1 * (0.86 * z_stat - 0.45 * z_prop)).max(200.0);
        let forearm_mm = (s.forearm.0 + s.forearm.1 * (0.86 * z_stat - 0.45 * z_prop)).max(160.0);
        let hand_length_mm =
            (s.hand_length.0 + s.hand_length.1 * (0.80 * z_stat - 0.25 * z_prop)).max(120.0);
        let thigh_mm = (s.thigh.0 + s.thigh.1 * (0.88 * z_stat - 0.45 * z_prop)).max(280.0);
        let shank_mm = (s.shank.0 + s.shank.1 * (0.88 * z_stat - 0.45 * z_prop)).max(260.0);
        let foot_length_mm =
            (s.foot_length.0 + s.foot_length.1 * (0.82 * z_stat - 0.20 * z_prop)).max(160.0);
        let body_mass_kg =
            (s.body_mass_kg.0 + s.body_mass_kg.1 * (0.45 * z_stat + 0.85 * z_bmi)).max(35.0);

        Self {
            stature_mm,
            sitting_height_mm,
            eye_height_sitting_mm,
            shoulder_height_sitting_mm,
            acromial_breadth_mm,
            upper_arm_mm,
            forearm_mm,
            hand_length_mm,
            thigh_mm,
            shank_mm,
            foot_length_mm,
            body_mass_kg,
        }
    }
}

/// Complete placement and population specification for an ergonomic CAD manikin.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ManikinSpec {
    /// Biological sex cohort.
    pub sex: Sex,
    /// Population percentile or PCA boundary profile.
    pub profile: ManikinProfile,
    /// Standing or seated posture mode.
    pub posture: PostureMode,
    /// World-space reference anchor in mm (floor midpoint between ankles when standing, seat reference when seated).
    pub base_origin_mm: [f64; 3],
    /// Facing heading angle in degrees about world `+Z` (`0°` faces `+X`, `90°` faces `+Y`).
    pub facing_yaw_deg: f64,
}
