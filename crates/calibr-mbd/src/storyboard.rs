//! Collision-aware exploded assembly storyboard generation with smooth easing
//! and helical fastener unthreading.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;

use calibr_assembly::Se3;
use serde::{Deserialize, Serialize};

use crate::error::{MbdError, add3, dot3, normalize3, scale3, sub3};

/// Interpolation easing profile between storyboard keyframes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EasingKind {
    /// Constant velocity linear ramp `u`.
    Linear,
    /// Smooth C1 Hermite ramp `3 u^2 - 2 u^3`.
    SmoothStep,
    /// Symmetric cubic ease-in/ease-out (`4 u^3` for `u < 0.5`).
    CubicInOut,
}

impl EasingKind {
    /// Evaluates the easing curve on `u` clamped to `[0.0, 1.0]`.
    #[must_use]
    pub fn eval(self, u: f64) -> f64 {
        let t = u.clamp(0.0, 1.0);
        match self {
            Self::Linear => t,
            Self::SmoothStep => t * t * (3.0 - 2.0 * t),
            Self::CubicInOut => {
                if t < 0.5 {
                    4.0 * t * t * t
                } else {
                    1.0 - (-2.0 * t + 2.0).powi(3) * 0.5
                }
            }
        }
    }
}

/// Part specification used to construct a collision-aware exploded assembly storyboard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoryboardPartSpec {
    /// Unique part identifier.
    pub part_id: String,
    /// Assembled world `SE(3)` pose (translation in millimeters).
    pub assembled_pose: Se3,
    /// Axis-aligned bounding box minimum corner in millimeters at `assembled_pose`.
    pub aabb_min_mm: [f64; 3],
    /// Axis-aligned bounding box maximum corner in millimeters at `assembled_pose`.
    pub aabb_max_mm: [f64; 3],
    /// Desired extraction direction (normalized automatically).
    pub explode_direction: [f64; 3],
    /// Nominal extraction distance in millimeters (`>= 0`).
    pub explode_distance_mm: f64,
    /// Optional thread pitch in millimeters (`> 0`); when present, applies helical unthreading
    /// rotation `theta = 2 * pi * displacement / pitch` around `explode_direction`.
    pub thread_pitch_mm: Option<f64>,
    /// Extraction stage index (lower stages disassemble first).
    pub stage: usize,
}

/// Single timed pose keyframe for one assembly part.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoryboardKeyframe {
    /// Keyframe timestamp in seconds.
    pub time_s: f64,
    /// Target part identifier.
    pub part_id: String,
    /// World `SE(3)` pose at `time_s` (translation in millimeters).
    pub pose: Se3,
    /// Easing profile applied on the segment leading into this keyframe.
    pub easing: EasingKind,
}

/// Complete exploded assembly storyboard sequence with deterministic `BTreeSet` part inventory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoryboardSequence {
    /// Total storyboard duration in seconds.
    pub total_duration_s: f64,
    /// Ordered list of keyframes across all parts.
    pub keyframes: Vec<StoryboardKeyframe>,
    /// Distinct part identifiers participating in this storyboard.
    pub part_ids: BTreeSet<String>,
    /// Effective collision-cleared explosion distance in millimeters per `part_id`.
    pub effective_distances_mm: BTreeMap<String, f64>,
}

impl StoryboardSequence {
    /// Samples the pose of `part_id` at `time_s` by linearly interpolating translation
    /// and selecting the bracketed keyframe rotation (exact at all keyframe timestamps).
    #[must_use]
    pub fn sample_pose(&self, part_id: &str, time_s: f64) -> Option<Se3> {
        let mut part_kfs: Vec<&StoryboardKeyframe> = self
            .keyframes
            .iter()
            .filter(|kf| kf.part_id == part_id)
            .collect();
        if part_kfs.is_empty() {
            return None;
        }
        part_kfs.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
        if time_s <= part_kfs[0].time_s {
            return Some(part_kfs[0].pose);
        }
        let last = part_kfs[part_kfs.len() - 1];
        if time_s >= last.time_s {
            return Some(last.pose);
        }
        for pair in part_kfs.windows(2) {
            let a = pair[0];
            let b = pair[1];
            if time_s >= a.time_s && time_s <= b.time_s {
                let dt = b.time_s - a.time_s;
                let u = if dt <= 1e-12 {
                    1.0
                } else {
                    (time_s - a.time_s) / dt
                };
                let trans = add3(a.pose.trans, scale3(sub3(b.pose.trans, a.pose.trans), u));
                let rot = if u < 0.5 { a.pose.rot } else { b.pose.rot };
                return Some(Se3 { rot, trans });
            }
        }
        Some(last.pose)
    }
}

fn aabbs_overlap_with_margin(
    a_min: [f64; 3],
    a_max: [f64; 3],
    b_min: [f64; 3],
    b_max: [f64; 3],
    margin: f64,
) -> bool {
    for d in 0..3 {
        if a_max[d] + margin <= b_min[d] || b_max[d] + margin <= a_min[d] {
            return false;
        }
    }
    true
}

fn required_clearance_distance(
    part: &StoryboardPartSpec,
    dir: [f64; 3],
    obstacles: &[([f64; 3], [f64; 3])],
    min_clearance_mm: f64,
) -> f64 {
    let mut dist = part.explode_distance_mm;
    for &(obs_min, obs_max) in obstacles {
        let shifted_min = add3(part.aabb_min_mm, scale3(dir, dist));
        let shifted_max = add3(part.aabb_max_mm, scale3(dir, dist));
        if !aabbs_overlap_with_margin(shifted_min, shifted_max, obs_min, obs_max, min_clearance_mm)
        {
            continue;
        }
        // Project both AABBs onto `dir` and advance `dist` past the obstacle's forward extent.
        let mut p_min_proj = f64::INFINITY;
        let mut o_max_proj = f64::NEG_INFINITY;
        for sx in [0usize, 1] {
            for sy in [0usize, 1] {
                for sz in [0usize, 1] {
                    let pc = [
                        if sx == 0 {
                            part.aabb_min_mm[0]
                        } else {
                            part.aabb_max_mm[0]
                        },
                        if sy == 0 {
                            part.aabb_min_mm[1]
                        } else {
                            part.aabb_max_mm[1]
                        },
                        if sz == 0 {
                            part.aabb_min_mm[2]
                        } else {
                            part.aabb_max_mm[2]
                        },
                    ];
                    let oc = [
                        if sx == 0 { obs_min[0] } else { obs_max[0] },
                        if sy == 0 { obs_min[1] } else { obs_max[1] },
                        if sz == 0 { obs_min[2] } else { obs_max[2] },
                    ];
                    p_min_proj = p_min_proj.min(dot3(pc, dir));
                    o_max_proj = o_max_proj.max(dot3(oc, dir));
                }
            }
        }
        let needed = (o_max_proj - p_min_proj) + min_clearance_mm;
        if needed > dist {
            dist = needed;
        }
    }
    dist
}

/// Builds a collision-aware exploded assembly storyboard with staged extraction,
/// smooth eased translation, and helical unthreading for threaded fasteners.
pub fn build_collision_aware_exploded_storyboard(
    parts: &[StoryboardPartSpec],
    stage_duration_s: f64,
    samples_per_stage: usize,
    min_clearance_mm: f64,
    easing: EasingKind,
) -> Result<StoryboardSequence, MbdError> {
    if parts.is_empty() {
        return Err(MbdError::InvalidParameter(
            "storyboard requires at least one StoryboardPartSpec".to_string(),
        ));
    }
    if !stage_duration_s.is_finite() || stage_duration_s <= 0.0 {
        return Err(MbdError::InvalidParameter(format!(
            "stage_duration_s must be finite and > 0, got {stage_duration_s}"
        )));
    }
    if samples_per_stage < 2 {
        return Err(MbdError::InvalidParameter(format!(
            "samples_per_stage must be >= 2, got {samples_per_stage}"
        )));
    }
    if !min_clearance_mm.is_finite() || min_clearance_mm < 0.0 {
        return Err(MbdError::InvalidParameter(format!(
            "min_clearance_mm must be finite and >= 0, got {min_clearance_mm}"
        )));
    }

    let mut by_stage: BTreeMap<usize, Vec<&StoryboardPartSpec>> = BTreeMap::new();
    let mut part_ids = BTreeSet::new();
    for part in parts {
        if !part.explode_distance_mm.is_finite() || part.explode_distance_mm < 0.0 {
            return Err(MbdError::InvalidParameter(format!(
                "part '{}' explode_distance_mm must be finite and >= 0",
                part.part_id
            )));
        }
        if let Some(pitch) = part.thread_pitch_mm
            && (!pitch.is_finite() || pitch <= 0.0)
        {
            return Err(MbdError::InvalidParameter(format!(
                "part '{}' thread_pitch_mm must be finite and > 0",
                part.part_id
            )));
        }
        if !part_ids.insert(part.part_id.clone()) {
            return Err(MbdError::InvalidParameter(format!(
                "duplicate part_id '{}' in storyboard",
                part.part_id
            )));
        }
        normalize3(part.explode_direction, "explode_direction")?;
        by_stage.entry(part.stage).or_default().push(part);
    }

    let mut current_aabbs: BTreeMap<String, ([f64; 3], [f64; 3])> = parts
        .iter()
        .map(|p| (p.part_id.clone(), (p.aabb_min_mm, p.aabb_max_mm)))
        .collect();

    let mut keyframes = Vec::new();
    let mut effective_distances_mm = BTreeMap::new();
    let mut stage_start_s = 0.0_f64;

    for stage_parts in by_stage.values() {
        for part in stage_parts {
            let dir = normalize3(part.explode_direction, "explode_direction")?;
            let obstacles: Vec<([f64; 3], [f64; 3])> = current_aabbs
                .iter()
                .filter(|(id, _)| *id != &part.part_id)
                .map(|(_, &aabb)| aabb)
                .collect();
            let eff_dist = required_clearance_distance(part, dir, &obstacles, min_clearance_mm);
            effective_distances_mm.insert(part.part_id.clone(), eff_dist);

            for s_idx in 0..samples_per_stage {
                let u = (s_idx as f64) / ((samples_per_stage - 1) as f64);
                let alpha = easing.eval(u);
                let disp = eff_dist * alpha;
                let time_s = stage_start_s + stage_duration_s * u;
                let shift = scale3(dir, disp);

                let pose = if let Some(pitch) = part.thread_pitch_mm {
                    let angle_rad = TAU * disp / pitch;
                    let rot_se3 = Se3::rotation_axis_angle(dir, angle_rad)?;
                    let rotated = rot_se3.compose(&part.assembled_pose);
                    Se3 {
                        rot: rotated.rot,
                        trans: add3(part.assembled_pose.trans, shift),
                    }
                } else {
                    Se3 {
                        rot: part.assembled_pose.rot,
                        trans: add3(part.assembled_pose.trans, shift),
                    }
                };

                keyframes.push(StoryboardKeyframe {
                    time_s,
                    part_id: part.part_id.clone(),
                    pose,
                    easing,
                });
            }

            let final_shift = scale3(dir, eff_dist);
            current_aabbs.insert(
                part.part_id.clone(),
                (
                    add3(part.aabb_min_mm, final_shift),
                    add3(part.aabb_max_mm, final_shift),
                ),
            );
        }
        stage_start_s += stage_duration_s;
    }

    Ok(StoryboardSequence {
        total_duration_s: stage_start_s,
        keyframes,
        part_ids,
        effective_distances_mm,
    })
}
