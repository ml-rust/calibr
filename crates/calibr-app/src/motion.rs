//! Interactive Motion / Multi-Body Dynamics (MBD) Workbench state, assembly mate conversion,
//! exact B-Rep inertia dynamics simulation, and drift-free timeline playback for Calibr Studio.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::TessellatedMesh;
use calibr::assembly::{KinematicJointKind, MateKind, Se3};
use calibr::mbd::{
    JointMotorKind, JointMotorSpec, MbdSimulationResult, MbdSystem, RigidBodySpec, simulate_mbd,
};
use calibr::model::BodyId;
use calibr_axp::brep_inertia_kg_m2;
use serde::{Deserialize, Serialize};

use crate::error::AppError;
use crate::state::{InspectorPanel, StudioState, WorkspaceMode};

/// Supported rigid-body joint/driver types in `MotionWorkbenchState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MotionJointKind {
    /// 1-DOF revolute pin joint with motor torque / velocity servo / damping.
    RevoluteMotor,
    /// 1-DOF prismatic slider joint with axial force and viscous damping.
    SliderForce,
    /// Point-to-point linear spring-damper actuator.
    SpringDamper,
}

impl MotionJointKind {
    /// Human-readable joint driver label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::RevoluteMotor => "Revolute Motor",
            Self::SliderForce => "Slider Force",
            Self::SpringDamper => "Spring-Damper",
        }
    }
}

/// Editable MBD joint/driver specification stored in [`MotionWorkbenchState`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MotionJointEntry {
    /// Stable joint entry identifier.
    pub id: u64,
    /// User-visible joint name.
    pub name: String,
    /// Joint/actuator family.
    pub kind: MotionJointKind,
    /// Whether this joint participates in MBD simulation.
    pub enabled: bool,
    /// Parent body ID (`None` attaches to inertial ground).
    pub parent_body: Option<BodyId>,
    /// Child body ID driven by this joint.
    pub child_body: BodyId,
    /// Joint anchor in parent local frame (or world frame when `parent_body` is `None`) in mm.
    pub anchor_parent_mm: [f64; 3],
    /// Joint anchor in child local frame in mm.
    pub anchor_child_mm: [f64; 3],
    /// Joint axis vector `[ax, ay, az]`.
    pub axis: [f64; 3],
    /// Constant applied motor torque in `N*m` (`RevoluteMotor`).
    pub motor_torque_nm: f64,
    /// Optional target angular velocity in `rad/s` (`RevoluteMotor`).
    pub target_omega_rad_s: Option<f64>,
    /// Proportional velocity-servo gain in `N*m*s/rad` (`RevoluteMotor`).
    pub motor_gain: f64,
    /// Viscous damping (`N*m*s/rad` for revolute, `N*s/m` for slider/spring).
    pub damping: f64,
    /// Constant axial force in `N` (`SliderForce`).
    pub force_n: f64,
    /// Linear spring stiffness in `N/m` (`SpringDamper`).
    pub stiffness_n_per_m: f64,
    /// Unstretched spring free length in mm (`SpringDamper`).
    pub rest_length_mm: f64,
}

/// Interactive Motion / MBD Workbench state stored on [`StudioState`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MotionWorkbenchState {
    /// Configured rigid-body joints, motors, and spring-dampers.
    pub joints: Vec<MotionJointEntry>,
    /// Monotonic joint entry ID allocator.
    pub next_joint_id: u64,
    /// Zero-based selected joint index inside `joints`.
    pub selected_joint_idx: usize,
    /// Bodies pinned fixed to inertial ground in MBD simulation.
    pub fixed_bodies: BTreeSet<BodyId>,
    /// Total simulation duration in seconds.
    pub duration_s: f64,
    /// Integration time step `dt` in seconds.
    pub time_step_s: f64,
    /// Downward gravitational acceleration magnitude in `m/s^2`.
    pub gravity_m_s2: f64,
    /// Most recent solved MBD trajectory and energy diagnostics.
    pub result: Option<MbdSimulationResult>,
    /// Ordered body IDs matching indices in `result.steps[k].poses`.
    pub simulated_body_ids: Vec<BodyId>,
    /// Initial world-space center of mass `[x, y, z]` in mm for each simulated body at `t = 0`.
    pub simulated_base_coms_mm: Vec<[f64; 3]>,
    /// Initial world-space `SO(3)` rotation matrix for each simulated body at `t = 0`.
    pub simulated_base_rots: Vec<[[f64; 3]; 3]>,
    /// Baseline scene meshes & transforms captured before MBD playback transforms (prevents drift).
    #[serde(skip)]
    pub base_meshes: BTreeMap<BodyId, (TessellatedMesh, Se3)>,
    /// Current zero-based playback step index into `result.steps`.
    pub playback_step: usize,
    /// Whether interactive timeline playback is currently running.
    pub playing: bool,
    /// Status summary string displayed in `MotionSetup`.
    pub status: Option<String>,
    /// Most recent MBD solver or validation error message.
    pub error: Option<String>,
}

impl Default for MotionWorkbenchState {
    fn default() -> Self {
        Self {
            joints: Vec::new(),
            next_joint_id: 1,
            selected_joint_idx: 0,
            fixed_bodies: BTreeSet::new(),
            duration_s: 1.0,
            time_step_s: 0.005,
            gravity_m_s2: 9.806_65,
            result: None,
            simulated_body_ids: Vec::new(),
            simulated_base_coms_mm: Vec::new(),
            simulated_base_rots: Vec::new(),
            base_meshes: BTreeMap::new(),
            playback_step: 0,
            playing: false,
            status: None,
            error: None,
        }
    }
}

pub(crate) fn parse_motion_joint_kind(raw: &str) -> Result<MotionJointKind, AppError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "revolute" | "revolute_motor" | "hinge" => Ok(MotionJointKind::RevoluteMotor),
        "slider" | "slider_force" | "prismatic" => Ok(MotionJointKind::SliderForce),
        "spring_damper" | "spring" => Ok(MotionJointKind::SpringDamper),
        other => Err(AppError::Cli(format!(
            "unknown motion joint kind '{other}'; expected revolute, slider, or spring_damper"
        ))),
    }
}

fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

fn mat3_transpose(a: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

fn mat3_mul_vec3(a: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

fn normalize_axis_or(axis: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if n.is_finite() && n > 1.0e-9 {
        [axis[0] / n, axis[1] / n, axis[2] / n]
    } else {
        fallback
    }
}

/// Parameters for creating a new joint/driver in [`MotionWorkbenchState`].
#[derive(Debug, Clone, PartialEq)]
pub struct MotionJointCreateSpec {
    /// Optional human-readable joint name.
    pub name: Option<String>,
    /// Joint/actuator family.
    pub kind: MotionJointKind,
    /// Parent body ID (`None` attaches to inertial ground).
    pub parent_body: Option<BodyId>,
    /// Child body ID driven by this joint.
    pub child_body: BodyId,
    /// Optional joint axis vector `[ax, ay, az]` (defaults to `+Z`).
    pub axis: Option<[f64; 3]>,
    /// Applied motor torque in `N*m` (`RevoluteMotor`).
    pub motor_torque_nm: Option<f64>,
    /// Applied axial force in `N` (`SliderForce`).
    pub force_n: Option<f64>,
    /// Spring stiffness in `N/m` (`SpringDamper`).
    pub stiffness_n_per_m: Option<f64>,
}

struct MotionBodySource {
    body_id: BodyId,
    name: String,
    mass_kg: f64,
    centroid_mm: [f64; 3],
    inertia_centroid: [[f64; 3]; 3],
}

impl StudioState {
    fn body_local_mass_summary(&self, bid: BodyId) -> Option<(String, [f64; 3])> {
        if let Some(body) = self.last_eval.as_deref().and_then(|ev| ev.bodies.get(&bid)) {
            return Some((body.name.clone(), body.mass.centroid));
        }
        if let Some(rec) = self.assembly_components.get(&bid) {
            let density_mm = if rec.density_kg_m3.is_finite() && rec.density_kg_m3 > 0.0 {
                rec.density_kg_m3 * 1.0e-9
            } else {
                7.85e-6
            };
            if let Ok(mp) = rec.solid.mass_properties(density_mm) {
                return Some((rec.name.clone(), mp.centroid));
            }
        }
        None
    }

    fn collect_motion_body_sources(&self) -> Result<Vec<MotionBodySource>, AppError> {
        let mut seen = BTreeSet::new();
        let mut sources = Vec::new();
        if let Some(eval) = self.last_eval.as_deref() {
            for (&bid, body) in &eval.bodies {
                if seen.insert(bid) {
                    sources.push(MotionBodySource {
                        body_id: bid,
                        name: body.name.clone(),
                        mass_kg: body.mass.mass.max(1.0e-6),
                        centroid_mm: body.mass.centroid,
                        inertia_centroid: body.mass.inertia_centroid,
                    });
                }
            }
        }
        for (&bid, rec) in &self.assembly_components {
            if !seen.insert(bid) {
                continue;
            }
            let density_mm = if rec.density_kg_m3.is_finite() && rec.density_kg_m3 > 0.0 {
                rec.density_kg_m3 * 1.0e-9
            } else {
                7.85e-6
            };
            let mp = rec.solid.mass_properties(density_mm).map_err(|err| {
                AppError::Render(format!(
                    "failed to compute mass properties for assembly body {}: {err}",
                    bid.0
                ))
            })?;
            sources.push(MotionBodySource {
                body_id: bid,
                name: rec.name.clone(),
                mass_kg: mp.mass.max(1.0e-6),
                centroid_mm: mp.centroid,
                inertia_centroid: mp.inertia_centroid,
            });
        }
        Ok(sources)
    }

    fn auto_ground_base_body_id(&self) -> Option<BodyId> {
        let driven_children: BTreeSet<BodyId> = self
            .motion
            .joints
            .iter()
            .filter(|j| j.enabled)
            .map(|j| j.child_body)
            .collect();
        let mut seen = BTreeSet::new();
        let mut candidates = Vec::new();
        if let Some(eval) = self.last_eval.as_deref() {
            for &bid in eval.bodies.keys() {
                if seen.insert(bid) {
                    candidates.push(bid);
                }
            }
        }
        for &bid in self.assembly_components.keys() {
            if seen.insert(bid) {
                candidates.push(bid);
            }
        }
        for &bid in self.scene.bodies.keys() {
            if seen.insert(bid) {
                candidates.push(bid);
            }
        }
        for b in &self.bodies {
            let bid = BodyId(b.id);
            if seen.insert(bid) {
                candidates.push(bid);
            }
        }
        if candidates.contains(&BodyId(1)) && !driven_children.contains(&BodyId(1)) {
            return Some(BodyId(1));
        }
        candidates
            .into_iter()
            .find(|bid| !driven_children.contains(bid))
    }

    /// Opens `InspectorPanel::MotionSetup` and populates joints from assembly mates when empty.
    pub fn open_motion_setup(&mut self) {
        if self.exploded_view || self.inspector == InspectorPanel::ExplodedView {
            self.close_explode_panel();
        }
        self.inspector = InspectorPanel::MotionSetup;
        self.sync_motion_from_assembly(false);
        if self.motion.fixed_bodies.is_empty()
            && let Some(base_bid) = self.auto_ground_base_body_id()
        {
            self.motion.fixed_bodies.insert(base_bid);
        }
    }

    /// Converts existing `assembly_mates` and `assembly_joints` into [`MotionJointEntry`] items
    /// when `motion.joints` is empty or `force_replace` is `true`.
    pub fn sync_motion_from_assembly(&mut self, force_replace: bool) {
        if !self.motion.joints.is_empty() && !force_replace {
            return;
        }
        let mut entries = Vec::new();
        let mut next_id = 1_u64;

        for kj in &self.assembly_joints {
            let parent_body = Some(BodyId(kj.parent.0));
            let child_body = BodyId(kj.child.0);
            let kind = match kj.kind {
                KinematicJointKind::Fixed => continue,
                KinematicJointKind::Revolute { .. } | KinematicJointKind::Continuous { .. } => {
                    MotionJointKind::RevoluteMotor
                }
                KinematicJointKind::Prismatic { .. } => MotionJointKind::SliderForce,
            };
            let parent_se3 = parent_body
                .and_then(|pbid| self.assembly_instance_transforms.get(&pbid))
                .copied()
                .unwrap_or_else(Se3::identity);
            entries.push(MotionJointEntry {
                id: next_id,
                name: kj.name.clone(),
                kind,
                enabled: true,
                parent_body,
                child_body,
                anchor_parent_mm: kj.origin_local_mm,
                anchor_child_mm: [0.0, 0.0, 0.0],
                axis: normalize_axis_or(parent_se3.apply_dir(kj.axis_local), [0.0, 0.0, 1.0]),
                motor_torque_nm: 0.0,
                target_omega_rad_s: None,
                motor_gain: 1.0,
                damping: 0.0,
                force_n: 0.0,
                stiffness_n_per_m: 50.0,
                rest_length_mm: 0.0,
            });
            next_id += 1;
        }

        if entries.is_empty() {
            for mate in &self.assembly_mates {
                if !mate.enabled {
                    continue;
                }
                let kind = match mate.kind {
                    MateKind::Revolute | MateKind::Concentric { .. } | MateKind::Cylindrical => {
                        MotionJointKind::RevoluteMotor
                    }
                    MateKind::Slider => MotionJointKind::SliderForce,
                    MateKind::Distance { .. } => MotionJointKind::SpringDamper,
                    _ => continue,
                };
                let rest_mm = match mate.kind {
                    MateKind::Distance { distance_mm, .. } => distance_mm.abs(),
                    _ => 0.0,
                };
                let parent_se3 = self
                    .assembly_instance_transforms
                    .get(&BodyId(mate.instance_a.0))
                    .copied()
                    .unwrap_or_else(Se3::identity);
                let anchor_parent_mm = if matches!(
                    mate.kind,
                    MateKind::Concentric { .. } | MateKind::Cylindrical
                ) {
                    self.joint_anchor_in_parent_mm(
                        Some(BodyId(mate.instance_a.0)),
                        BodyId(mate.instance_b.0),
                        mate.frame_b.origin,
                    )
                } else {
                    mate.frame_a.origin
                };
                entries.push(MotionJointEntry {
                    id: next_id,
                    name: mate.name.clone(),
                    kind,
                    enabled: true,
                    parent_body: Some(BodyId(mate.instance_a.0)),
                    child_body: BodyId(mate.instance_b.0),
                    anchor_parent_mm,
                    anchor_child_mm: mate.frame_b.origin,
                    axis: normalize_axis_or(
                        parent_se3.apply_dir(mate.frame_a.axis),
                        [0.0, 0.0, 1.0],
                    ),
                    motor_torque_nm: 0.0,
                    target_omega_rad_s: None,
                    motor_gain: 1.0,
                    damping: 0.0,
                    force_n: 0.0,
                    stiffness_n_per_m: 50.0,
                    rest_length_mm: rest_mm,
                });
                next_id += 1;
            }
        }

        self.motion.joints = entries;
        self.motion.next_joint_id = next_id;
        self.motion.selected_joint_idx = 0;
    }

    /// Appends a new joint/driver to [`MotionWorkbenchState`] and selects it.
    pub fn add_motion_joint(&mut self, spec: MotionJointCreateSpec) -> Result<u64, AppError> {
        let MotionJointCreateSpec {
            name,
            kind,
            parent_body,
            child_body,
            axis,
            motor_torque_nm,
            force_n,
            stiffness_n_per_m,
        } = spec;
        if !self.scene.bodies.contains_key(&child_body)
            && !self
                .last_eval
                .as_ref()
                .is_some_and(|ev| ev.bodies.contains_key(&child_body))
            && !self.assembly_components.contains_key(&child_body)
        {
            return Err(AppError::Cli(format!(
                "motion joint child_body {} does not exist in active scene",
                child_body.0
            )));
        }
        if parent_body == Some(child_body) {
            return Err(AppError::Cli(
                "motion joint parent_body and child_body must differ".to_owned(),
            ));
        }

        let id = self.motion.next_joint_id;
        self.motion.next_joint_id = self.motion.next_joint_id.saturating_add(1);
        let child_centroid = self
            .body_local_mass_summary(child_body)
            .map_or([0.0, 0.0, 0.0], |(_, c)| c);
        let anchor_parent_mm =
            self.joint_anchor_in_parent_mm(parent_body, child_body, child_centroid);
        let anchor_child_mm = child_centroid;

        // Driven child bodies must be unpinned so joint actuators can move them.
        self.motion.fixed_bodies.remove(&child_body);

        let entry = MotionJointEntry {
            id,
            name: name.unwrap_or_else(|| format!("{} #{id}", kind.label())),
            kind,
            enabled: true,
            parent_body,
            child_body,
            anchor_parent_mm,
            anchor_child_mm,
            axis: normalize_axis_or(axis.unwrap_or([0.0, 0.0, 1.0]), [0.0, 0.0, 1.0]),
            motor_torque_nm: motor_torque_nm.unwrap_or(if kind == MotionJointKind::RevoluteMotor {
                2.0
            } else {
                0.0
            }),
            target_omega_rad_s: None,
            motor_gain: 1.0,
            damping: 0.0,
            force_n: force_n.unwrap_or(if kind == MotionJointKind::SliderForce {
                25.0
            } else {
                0.0
            }),
            stiffness_n_per_m: stiffness_n_per_m.unwrap_or(500.0).max(0.0),
            rest_length_mm: 20.0,
        };
        self.motion.joints.push(entry);
        self.motion.selected_joint_idx = self.motion.joints.len().saturating_sub(1);
        Ok(id)
    }

    fn joint_anchor_in_parent_mm(
        &self,
        parent: Option<BodyId>,
        child: BodyId,
        anchor_child_mm: [f64; 3],
    ) -> [f64; 3] {
        let child_se3 = self
            .assembly_instance_transforms
            .get(&child)
            .copied()
            .unwrap_or_else(Se3::identity);
        let world_anchor_mm = child_se3.apply_point(anchor_child_mm);
        match parent {
            Some(pbid) => {
                let parent_se3 = self
                    .assembly_instance_transforms
                    .get(&pbid)
                    .copied()
                    .unwrap_or_else(Se3::identity);
                parent_se3.inverse().apply_point(world_anchor_mm)
            }
            None => world_anchor_mm,
        }
    }

    /// Updates `parent_body` on joint `joint_idx` while keeping the joint anchor aligned in world space.
    pub(crate) fn retarget_motion_joint_parent(
        &mut self,
        joint_idx: usize,
        next_parent: Option<BodyId>,
    ) {
        let Some(&(child_body, anchor_child_mm)) = self
            .motion
            .joints
            .get(joint_idx)
            .map(|e| (e.child_body, e.anchor_child_mm))
            .as_ref()
        else {
            return;
        };
        if next_parent == Some(child_body) {
            return;
        }
        let next_anchor_parent_mm =
            self.joint_anchor_in_parent_mm(next_parent, child_body, anchor_child_mm);
        if let Some(entry_mut) = self.motion.joints.get_mut(joint_idx) {
            entry_mut.parent_body = next_parent;
            entry_mut.anchor_parent_mm = next_anchor_parent_mm;
        }
    }

    /// Updates `child_body` on joint `joint_idx`, unpins it, and aligns anchors at the child's centroid.
    pub(crate) fn retarget_motion_joint_child(&mut self, joint_idx: usize, next_child: BodyId) {
        let Some(parent_body) = self.motion.joints.get(joint_idx).map(|e| e.parent_body) else {
            return;
        };
        if parent_body == Some(next_child) {
            return;
        }
        let child_centroid = self
            .body_local_mass_summary(next_child)
            .map_or([0.0, 0.0, 0.0], |(_, c)| c);
        let next_anchor_parent_mm =
            self.joint_anchor_in_parent_mm(parent_body, next_child, child_centroid);
        self.motion.fixed_bodies.remove(&next_child);
        if let Some(entry_mut) = self.motion.joints.get_mut(joint_idx) {
            entry_mut.child_body = next_child;
            entry_mut.anchor_child_mm = child_centroid;
            entry_mut.anchor_parent_mm = next_anchor_parent_mm;
        }
    }

    /// Runs `calibr-mbd` rigid-body simulation using exact B-Rep inertia tensors (`kg*mm^2 -> kg*m^2`),
    /// assembly mates, and configured [`MotionJointEntry`] drivers.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no bodies are evaluated, parameters are invalid, or `simulate_mbd` fails.
    pub fn run_motion_simulation(&mut self) -> Result<(), AppError> {
        self.restore_motion_baseline();
        self.motion.playing = false;

        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        }
        if !self.motion.duration_s.is_finite()
            || self.motion.duration_s <= 0.0
            || self.motion.duration_s > 60.0
        {
            return Err(AppError::Cli(
                "duration_s must be finite and in (0, 60]".to_owned(),
            ));
        }
        if !self.motion.time_step_s.is_finite()
            || self.motion.time_step_s <= 0.0
            || self.motion.time_step_s > self.motion.duration_s
        {
            return Err(AppError::Cli(
                "time_step_s must be finite, > 0, and <= duration_s".to_owned(),
            ));
        }
        if !self.motion.gravity_m_s2.is_finite() {
            return Err(AppError::Cli("gravity_m_s2 must be finite".to_owned()));
        }

        let sources = self.collect_motion_body_sources()?;
        if sources.is_empty() {
            return Err(AppError::Render(
                "no evaluated 3D bodies available for MBD simulation".to_owned(),
            ));
        }

        if self.motion.fixed_bodies.is_empty()
            && let Some(base_bid) = self.auto_ground_base_body_id()
        {
            self.motion.fixed_bodies.insert(base_bid);
        }

        // Capture baseline scene meshes & transforms before simulation/playback.
        self.motion.base_meshes.clear();
        for (&bid, body) in &self.scene.bodies {
            let base_se3 = self
                .assembly_instance_transforms
                .get(&bid)
                .copied()
                .unwrap_or_else(Se3::identity);
            self.motion
                .base_meshes
                .insert(bid, (body.mesh.clone(), base_se3));
        }

        let mut body_index_map: BTreeMap<BodyId, (usize, [f64; 3], Se3)> = BTreeMap::new();
        let mut simulated_body_ids = Vec::with_capacity(sources.len());
        let mut simulated_base_coms_mm = Vec::with_capacity(sources.len());
        let mut simulated_base_rots = Vec::with_capacity(sources.len());
        let mut mbd_bodies = Vec::with_capacity(sources.len());

        for (idx, src) in sources.into_iter().enumerate() {
            let bid = src.body_id;
            let base_se3 = self
                .assembly_instance_transforms
                .get(&bid)
                .copied()
                .unwrap_or_else(Se3::identity);
            let com_world_mm = base_se3.apply_point(src.centroid_mm);
            let com_world_m = [
                com_world_mm[0] * 1.0e-3,
                com_world_mm[1] * 1.0e-3,
                com_world_mm[2] * 1.0e-3,
            ];
            let mass_kg = src.mass_kg;
            let inertia_body_kg_m2 = brep_inertia_kg_m2(src.inertia_centroid);
            let is_fixed = self.motion.fixed_bodies.contains(&bid);

            body_index_map.insert(bid, (idx, src.centroid_mm, base_se3));
            simulated_body_ids.push(bid);
            simulated_base_coms_mm.push(com_world_mm);
            simulated_base_rots.push(base_se3.rot);

            mbd_bodies.push(RigidBodySpec {
                name: src.name,
                mass_kg,
                inertia_body_kg_m2,
                initial_pose: Se3 {
                    rot: base_se3.rot,
                    trans: com_world_m,
                },
                initial_linear_vel_m_s: [0.0; 3],
                initial_angular_vel_rad_s: [0.0; 3],
                is_fixed,
            });
        }

        let mut mbd_joints: Vec<JointMotorSpec> = Vec::new();
        for entry in &self.motion.joints {
            if !entry.enabled {
                continue;
            }
            let Some(&(child_idx, child_centroid_mm, child_se3)) =
                body_index_map.get(&entry.child_body)
            else {
                continue;
            };
            let (parent_idx, parent_se3_opt, anchor_parent_m) = match entry.parent_body {
                Some(pbid) => {
                    let Some(&(p_idx, p_centroid_mm, p_se3)) = body_index_map.get(&pbid) else {
                        continue;
                    };
                    if p_idx == child_idx {
                        continue;
                    }
                    (
                        Some(p_idx),
                        Some(p_se3),
                        [
                            (entry.anchor_parent_mm[0] - p_centroid_mm[0]) * 1.0e-3,
                            (entry.anchor_parent_mm[1] - p_centroid_mm[1]) * 1.0e-3,
                            (entry.anchor_parent_mm[2] - p_centroid_mm[2]) * 1.0e-3,
                        ],
                    )
                }
                None => (
                    None,
                    None,
                    [
                        entry.anchor_parent_mm[0] * 1.0e-3,
                        entry.anchor_parent_mm[1] * 1.0e-3,
                        entry.anchor_parent_mm[2] * 1.0e-3,
                    ],
                ),
            };
            let anchor_child_m = [
                (entry.anchor_child_mm[0] - child_centroid_mm[0]) * 1.0e-3,
                (entry.anchor_child_mm[1] - child_centroid_mm[1]) * 1.0e-3,
                (entry.anchor_child_mm[2] - child_centroid_mm[2]) * 1.0e-3,
            ];
            let world_axis = normalize_axis_or(entry.axis, [0.0, 0.0, 1.0]);
            let axis_parent = parent_se3_opt.map_or(world_axis, |se3| {
                normalize_axis_or(se3.inverse().apply_dir(world_axis), world_axis)
            });
            let axis_child =
                normalize_axis_or(child_se3.inverse().apply_dir(world_axis), world_axis);
            let kind = match entry.kind {
                MotionJointKind::RevoluteMotor => JointMotorKind::RevoluteMotor {
                    parent_body: parent_idx,
                    child_body: child_idx,
                    anchor_parent: anchor_parent_m,
                    anchor_child: anchor_child_m,
                    axis_parent,
                    axis_child,
                    motor_torque_nm: entry.motor_torque_nm,
                    target_omega_rad_s: entry.target_omega_rad_s,
                    motor_gain_nm_s_per_rad: entry.motor_gain.max(0.0),
                    damping_nm_s_per_rad: entry.damping.max(0.0),
                },
                MotionJointKind::SliderForce => JointMotorKind::SliderForce {
                    parent_body: parent_idx,
                    child_body: child_idx,
                    anchor_parent: anchor_parent_m,
                    anchor_child: anchor_child_m,
                    axis_parent,
                    force_n: entry.force_n,
                    damping_n_s_per_m: entry.damping.max(0.0),
                },
                MotionJointKind::SpringDamper => JointMotorKind::SpringDamper {
                    body_a: parent_idx,
                    body_b: child_idx,
                    anchor_a: anchor_parent_m,
                    anchor_b: anchor_child_m,
                    stiffness_n_per_m: entry.stiffness_n_per_m.max(0.0),
                    damping_n_s_per_m: entry.damping.max(0.0),
                    rest_length_m: entry.rest_length_mm.max(0.0) * 1.0e-3,
                },
            };
            mbd_joints.push(JointMotorSpec {
                name: entry.name.clone(),
                kind,
            });
        }

        if mbd_joints.is_empty()
            && !self.assembly_mates.is_empty()
            && let Some(eval) = self.last_eval.as_deref()
        {
            mbd_joints = calibr_axp::mates_to_mbd_joints(eval, &self.assembly_mates);
        }

        let steps = ((self.motion.duration_s / self.motion.time_step_s)
            .round()
            .clamp(1.0, 2000.0)) as usize;
        let dt_s = self.motion.duration_s / (steps as f64);
        let system = MbdSystem {
            bodies: mbd_bodies,
            joints: mbd_joints,
            gravity_m_s2: [0.0, 0.0, -self.motion.gravity_m_s2.abs()],
        };
        let res = simulate_mbd(&system, dt_s, steps).map_err(|e| {
            let msg = e.to_string();
            self.motion.error = Some(msg.clone());
            AppError::Render(msg)
        })?;

        let total_steps = res.steps.len();
        self.motion.result = Some(res);
        self.motion.simulated_body_ids = simulated_body_ids;
        self.motion.simulated_base_coms_mm = simulated_base_coms_mm;
        self.motion.simulated_base_rots = simulated_base_rots;
        self.motion.playback_step = 0;
        self.motion.error = None;
        let msg = format!(
            "Simulated {} steps ({} bodies, {} joints)",
            total_steps.saturating_sub(1),
            system.bodies.len(),
            system.joints.len()
        );
        self.motion.status = Some(msg.clone());
        self.toast = Some((false, msg));
        Ok(())
    }

    /// Scrubs the Motion simulation timeline to zero-based `step` and updates `self.scene.bodies`
    /// from `base_meshes` without cumulative floating-point drift.
    pub fn scrub_motion_step(&mut self, step: usize) -> Result<(), AppError> {
        let Some(ref res) = self.motion.result else {
            return Err(AppError::Cli(
                "run Motion simulation before scrubbing timeline".to_owned(),
            ));
        };
        if res.steps.is_empty() {
            return Err(AppError::Render(
                "Motion simulation result contains zero steps".to_owned(),
            ));
        }
        let clamped = step.min(res.steps.len().saturating_sub(1));
        let frame = &res.steps[clamped];

        for (idx, &bid) in self.motion.simulated_body_ids.iter().enumerate() {
            let Some((base_mesh, _)) = self.motion.base_meshes.get(&bid) else {
                continue;
            };
            let Some(pose_k) = frame.poses.get(idx) else {
                continue;
            };
            let com_0_mm = self
                .motion
                .simulated_base_coms_mm
                .get(idx)
                .copied()
                .unwrap_or([0.0, 0.0, 0.0]);
            let r0 = self
                .motion
                .simulated_base_rots
                .get(idx)
                .copied()
                .unwrap_or_else(|| Se3::identity().rot);
            let r_delta = mat3_mul(&pose_k.rot, &mat3_transpose(&r0));
            let com_k_mm = [
                pose_k.trans[0] * 1000.0,
                pose_k.trans[1] * 1000.0,
                pose_k.trans[2] * 1000.0,
            ];
            let rot_com0 = mat3_mul_vec3(&r_delta, com_0_mm);
            let t_delta = [
                com_k_mm[0] - rot_com0[0],
                com_k_mm[1] - rot_com0[1],
                com_k_mm[2] - rot_com0[2],
            ];
            let delta_se3 = Se3 {
                rot: r_delta,
                trans: t_delta,
            };

            if let Some(existing) = self.scene.bodies.get(&bid) {
                let name = existing.name.clone();
                let mat = existing.material;
                let is_fastener = existing.is_fastener;
                let visible = existing.visible;
                let mut mesh = base_mesh.clone();
                for p in &mut mesh.welded_positions {
                    *p = delta_se3.apply_point(*p);
                }
                for tri_n in &mut mesh.face_normals {
                    for n in tri_n.iter_mut() {
                        *n = mat3_mul_vec3(&r_delta, *n);
                    }
                }
                let _ = self.scene.add_mesh(bid, name, mesh, mat, is_fastener);
                if let Some(updated) = self.scene.bodies.get_mut(&bid) {
                    updated.visible = visible;
                }
            }
        }

        self.motion.playback_step = clamped;
        self.bump_geometry_revision();
        Ok(())
    }

    /// Resets Motion playback to step `0` and restores baseline body meshes without drift.
    pub fn reset_motion_playback(&mut self) {
        self.motion.playing = false;
        self.motion.playback_step = 0;
        self.restore_motion_baseline();
    }

    /// Restores captured baseline meshes onto `self.scene.bodies` without clearing `motion.result`.
    pub fn restore_motion_baseline(&mut self) {
        if self.motion.base_meshes.is_empty() {
            return;
        }
        let snapshot: Vec<(BodyId, TessellatedMesh)> = self
            .motion
            .base_meshes
            .iter()
            .map(|(bid, (mesh, _))| (*bid, mesh.clone()))
            .collect();
        for (bid, base_mesh) in snapshot {
            if let Some(existing) = self.scene.bodies.get(&bid) {
                let name = existing.name.clone();
                let mat = existing.material;
                let is_fastener = existing.is_fastener;
                let visible = existing.visible;
                let _ = self.scene.add_mesh(bid, name, base_mesh, mat, is_fastener);
                if let Some(updated) = self.scene.bodies.get_mut(&bid) {
                    updated.visible = visible;
                }
            }
        }
        self.bump_geometry_revision();
    }

    pub(crate) fn clear_motion_runtime(&mut self) {
        self.restore_motion_baseline();
        self.motion.playing = false;
        self.motion.playback_step = 0;
        self.motion.result = None;
        self.motion.fixed_bodies.clear();
        self.motion.simulated_body_ids.clear();
        self.motion.simulated_base_coms_mm.clear();
        self.motion.simulated_base_rots.clear();
        self.motion.base_meshes.clear();
    }

    pub(crate) fn clear_motion_ui_on_workspace_switch(
        &mut self,
        prev_workspace: WorkspaceMode,
        next_workspace: WorkspaceMode,
    ) {
        if next_workspace == WorkspaceMode::Motion {
            return;
        }
        let had_motion = self.inspector == InspectorPanel::MotionSetup;
        if had_motion {
            self.inspector = InspectorPanel::Hidden;
        }
        if prev_workspace == WorkspaceMode::Motion || had_motion {
            self.reset_motion_playback();
        }
    }
}
