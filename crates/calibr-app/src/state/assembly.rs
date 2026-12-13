//! `StudioState` assembly mates, instances, and kinematics.

use std::collections::BTreeMap;

use calibr::assembly::{
    AssemblyScene, ComponentDef, ComponentId, InstanceId, InstanceNode, InterferenceConfig,
    InterferenceReport, JointId, MateDiagnostic, MateFrame, MateId, MateKind, MateSolverConfig,
    MateSpec, MateStatus, PartMetadata as AsmPartMetadata, Se3, check_interference_and_clearance,
    diagnose_mates, solve_assembly, solve_kinematic_joint_driver,
};
use calibr::model::{BodyId, CstPatch, FeatureDecl, FeatureId, PatchOp};
use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

use super::StudioState;
use super::fea_solve::mesh_aabb;
use crate::error::AppError;

impl StudioState {
    // -------------------------------------------------------------------------
    // Assembly Workspace Actions (Insert, Mate, Interference, Explode)
    // -------------------------------------------------------------------------

    /// Inserts a new component body offset along `+X` into the active CST document and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if inserting or evaluating the component fails.
    pub fn assembly_insert_part(&mut self) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let bid = self.next_body_id();
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let label = format!("Component {}", bid.0);
        let mut params = BTreeMap::new();
        params.insert(
            "origin".to_string(),
            format!(
                "[{:.2} mm, {:.2} mm, {:.2} mm]",
                bmax[0] + 15.0,
                bmin[1],
                bmin[2]
            ),
        );
        params.insert("width".to_string(), "30 mm".to_string());
        params.insert("depth".to_string(), "30 mm".to_string());
        params.insert("height".to_string(), "16 mm".to_string());
        let mut decl = FeatureDecl::new(fid, "box", label.clone()).with_params(params);
        decl.body = Some(bid);
        let patch = CstPatch::new(vec![
            PatchOp::UpsertBody {
                id: bid,
                name: label.clone(),
            },
            PatchOp::InsertFeature {
                before: self.insert_before_feature(),
                feature: Box::new(decl),
            },
        ]);
        self.apply_cst_patch(patch, format!("Insert {label}"))?;
        self.toast = Some((false, format!("Inserted assembly part: {label}")));
        Ok(fid)
    }

    fn build_assembly_scene_from_eval(&mut self) -> Result<AssemblyScene, AppError> {
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        }
        let mut asm = AssemblyScene::new();
        if let Some(eval) = self.last_eval.as_ref() {
            for (idx, (&bid, body_state)) in eval.bodies.iter().enumerate() {
                let cid = ComponentId(bid.0);
                let iid = InstanceId(bid.0);
                let meta = AsmPartMetadata {
                    part_number: format!("PN-{:03}", bid.0),
                    name: body_state.name.clone(),
                    revision: "A".to_string(),
                    material: "Al 6061-T6".to_string(),
                    is_buy_cots: false,
                    vendor_sku: None,
                    bom_excluded: false,
                };
                let comp =
                    ComponentDef::from_solid(cid, meta, body_state.solid.clone(), 2_700.0, false)
                        .map_err(|e| {
                        AppError::Render(format!("assembly component build failed: {e}"))
                    })?;
                asm.add_component(comp);
                asm.add_instance(InstanceNode {
                    id: iid,
                    name: body_state.name.clone(),
                    component: cid,
                    parent: None,
                    config_id: None,
                    local_se3: Se3::identity(),
                    grounded: idx == 0,
                    suppressed: false,
                });
            }
        } else if !self.scene.bodies.is_empty() {
            for (idx, (&bid, body)) in self.scene.bodies.iter().enumerate() {
                let cid = ComponentId(bid.0);
                let iid = InstanceId(bid.0);
                let local_bbox = body.local_aabb.unwrap_or(([0.0; 3], [10.0, 10.0, 10.0]));
                let comp = ComponentDef {
                    id: cid,
                    meta: AsmPartMetadata {
                        part_number: format!("PN-{:03}", bid.0),
                        name: body.name.clone(),
                        revision: "A".to_string(),
                        material: "Al 6061-T6".to_string(),
                        is_buy_cots: false,
                        vendor_sku: None,
                        bom_excluded: false,
                    },
                    solid: None,
                    local_bbox,
                    density_kg_m3: 2_700.0,
                    cots_mass_override: None,
                    is_fastener: body.is_fastener,
                };
                asm.add_component(comp);
                asm.add_instance(InstanceNode {
                    id: iid,
                    name: body.name.clone(),
                    component: cid,
                    parent: None,
                    config_id: None,
                    local_se3: Se3::identity(),
                    grounded: idx == 0,
                    suppressed: false,
                });
            }
        } else {
            return Err(AppError::Render(
                "no evaluated bodies for assembly".to_string(),
            ));
        }
        for joint in &self.assembly_joints {
            asm.add_joint(joint.clone());
        }
        Ok(asm)
    }

    /// Drives kinematic joint `joint_id` to `target_value` (`rad` for revolute/continuous, `m` for
    /// prismatic) via [`solve_kinematic_joint_driver`] and applies the solved `Se3` poses to `self.scene`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if building the assembly scene, solving the joint driver, or resolving
    /// world transforms fails.
    pub fn step_kinematic_joint(
        &mut self,
        joint_id: JointId,
        target_value: f64,
    ) -> Result<(), AppError> {
        for (&bid, body) in &self.scene.bodies {
            self.kinematic_base_meshes
                .entry(bid)
                .or_insert_with(|| body.mesh.clone());
        }
        let asm = self.build_assembly_scene_from_eval()?;
        let motion = solve_kinematic_joint_driver(&asm, joint_id, target_value, 4)
            .map_err(|e| AppError::Render(format!("kinematic joint drive failed: {e}")))?;
        let final_step = motion.steps.last().ok_or_else(|| {
            AppError::Render("kinematic joint solve produced no steps".to_string())
        })?;
        let worlds = final_step
            .scene
            .world_transforms()
            .map_err(|e| AppError::Render(format!("kinematic world transforms failed: {e}")))?;

        let base_snapshot = self.kinematic_base_meshes.clone();
        for (&bid, base_mesh) in &base_snapshot {
            if let Some(body) = self.scene.bodies.get_mut(&bid) {
                body.mesh = base_mesh.clone();
            }
            let pose = worlds
                .get(&InstanceId(bid.0))
                .copied()
                .unwrap_or_else(Se3::identity);
            let _ = self.transform_scene_body_se3(bid, pose);
        }

        self.sketch_dof_label = format!(
            "Joint {} solved @ {:.3} (residual {:.2e})",
            joint_id.0, target_value, final_step.report.residual_norm
        );
        self.toast = Some((
            false,
            format!(
                "Joint {} stepped to {:.3} ({} steps)",
                joint_id.0,
                target_value,
                motion.steps.len()
            ),
        ));
        self.bump_geometry_revision();
        Ok(())
    }

    /// Adds a coincident mate between the first two assembly instances, solves via `solve_assembly`,
    /// and commits the solved `Se3` body poses back into `self.scene`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if building or solving the assembly fails.
    pub fn assembly_add_mate(&mut self) -> Result<(), AppError> {
        if self.scene.bodies.len() < 2 {
            let _ = self.assembly_insert_part()?;
        }
        let mut asm = self.build_assembly_scene_from_eval()?;
        let ids: Vec<InstanceId> = asm.instances.keys().copied().collect();
        if ids.len() < 2 {
            return Err(AppError::Render(
                "at least two assembly instances are required for mating".to_string(),
            ));
        }
        let bbox_a = asm
            .components
            .get(&ComponentId(ids[0].0))
            .map(|c| c.local_bbox)
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let bbox_b = asm
            .components
            .get(&ComponentId(ids[1].0))
            .map(|c| c.local_bbox)
            .unwrap_or(([95.0, 0.0, 0.0], [125.0, 30.0, 16.0]));
        let anchor_a = [
            bbox_a.1[0],
            0.5 * (bbox_a.0[1] + bbox_a.1[1]),
            0.5 * (bbox_a.0[2] + bbox_a.1[2]),
        ];
        let anchor_b = [
            bbox_b.0[0],
            0.5 * (bbox_b.0[1] + bbox_b.1[1]),
            0.5 * (bbox_b.0[2] + bbox_b.1[2]),
        ];
        let frame_a = MateFrame::new(anchor_a, [1.0, 0.0, 0.0])
            .map_err(|e| AppError::Render(format!("mate frame A failed: {e}")))?;
        let frame_b = MateFrame::new(anchor_b, [1.0, 0.0, 0.0])
            .map_err(|e| AppError::Render(format!("mate frame B failed: {e}")))?;
        let mate_spec = MateSpec {
            id: MateId((self.assembly_mates.len() as u64) + 1),
            name: "Coincident X-Face".to_string(),
            instance_a: ids[0],
            frame_a,
            instance_b: ids[1],
            frame_b,
            kind: MateKind::Coincident { flipped: false },
            enabled: true,
        };
        asm.add_mate(mate_spec.clone());
        self.assembly_mates.push(mate_spec);
        let cpu = CpuClient::new(CpuDevice::new());
        let report =
            solve_assembly::<CpuRuntime>(&mut asm, &cpu, DType::F64, &MateSolverConfig::default())
                .map_err(|e| AppError::Render(format!("assembly mate solve failed: {e}")))?;

        // Commit solved SE(3) poses back into live CadScene bodies so mated parts move in viewport.
        let mut moved_bodies = 0_usize;
        for (&iid, inst) in &asm.instances {
            let pose = inst.local_se3;
            let is_identity = pose.trans.iter().all(|v| v.abs() <= 1e-9)
                && (pose.rot[0][0] - 1.0).abs() <= 1e-9
                && (pose.rot[1][1] - 1.0).abs() <= 1e-9
                && (pose.rot[2][2] - 1.0).abs() <= 1e-9;
            if is_identity {
                continue;
            }
            let bid = BodyId(iid.0);
            if self.transform_scene_body_se3(bid, pose) {
                moved_bodies += 1;
            }
        }
        self.sketch_dof_label = format!(
            "Mate solved · residual {:.2e} ({} iters, {moved_bodies} moved)",
            report.residual_norm, report.iterations
        );
        self.kinematic_base_meshes.clear();
        self.toast = Some((
            false,
            format!(
                "Mate solved: Coincident ({} iters, residual {:.2e}, {moved_bodies} bodies moved)",
                report.iterations, report.residual_norm
            ),
        ));
        self.bump_geometry_revision();
        Ok(())
    }

    /// Creates and solves an assembly mate between optional `part_a` and `part_b`
    /// (`"coincident"`, `"concentric"`, `"distance"`, `"parallel"`, `"perpendicular"`),
    /// committing solved `Se3` poses back into `self.scene`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if fewer than two parts exist, a part name is unknown, or solving fails.
    pub fn assembly_add_mate_between(
        &mut self,
        part_a: Option<&str>,
        part_b: Option<&str>,
        mate_kind: Option<&str>,
        offset_mm: Option<f64>,
    ) -> Result<serde_json::Value, AppError> {
        if self.scene.bodies.len() < 2 {
            let _ = self.assembly_insert_part()?;
        }
        let mut asm = self.build_assembly_scene_from_eval()?;
        let ids: Vec<InstanceId> = asm.instances.keys().copied().collect();
        if ids.len() < 2 {
            return Err(AppError::Render(
                "at least two assembly instances are required for mating".to_string(),
            ));
        }

        let mut lookup: BTreeMap<String, InstanceId> = BTreeMap::new();
        for (&iid, inst) in &asm.instances {
            lookup.insert(inst.name.to_ascii_lowercase(), iid);
            lookup.insert(iid.0.to_string(), iid);
        }
        let inst_a = match part_a {
            Some(raw) => *lookup
                .get(&raw.trim().to_ascii_lowercase())
                .ok_or_else(|| AppError::Cli(format!("unknown assembly part_a `{raw}`")))?,
            None => ids[0],
        };
        let inst_b = match part_b {
            Some(raw) => *lookup
                .get(&raw.trim().to_ascii_lowercase())
                .ok_or_else(|| AppError::Cli(format!("unknown assembly part_b `{raw}`")))?,
            None => ids
                .iter()
                .copied()
                .find(|&id| id != inst_a)
                .ok_or_else(|| AppError::Render("missing second assembly instance".to_string()))?,
        };
        if inst_a == inst_b {
            return Err(AppError::Cli(
                "assembly mate requires two distinct parts".to_string(),
            ));
        }

        let kind_label = mate_kind
            .unwrap_or("coincident")
            .trim()
            .to_ascii_lowercase();
        let kind = match kind_label.as_str() {
            "coincident" => MateKind::Coincident { flipped: false },
            "concentric" => MateKind::Concentric { aligned: true },
            "distance" => MateKind::Distance {
                distance_mm: offset_mm.unwrap_or(0.0),
                flipped: false,
            },
            "parallel" => MateKind::Parallel,
            "perpendicular" => MateKind::Perpendicular,
            other => {
                return Err(AppError::Cli(format!(
                    "unsupported mate_kind `{other}`; expected coincident, concentric, distance, parallel, or perpendicular"
                )));
            }
        };

        let bbox_a = asm
            .components
            .get(&ComponentId(inst_a.0))
            .map(|c| c.local_bbox)
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let bbox_b = asm
            .components
            .get(&ComponentId(inst_b.0))
            .map(|c| c.local_bbox)
            .unwrap_or(([95.0, 0.0, 0.0], [125.0, 30.0, 16.0]));
        let anchor_a = [
            bbox_a.1[0],
            0.5 * (bbox_a.0[1] + bbox_a.1[1]),
            0.5 * (bbox_a.0[2] + bbox_a.1[2]),
        ];
        let anchor_b = [
            bbox_b.0[0],
            0.5 * (bbox_b.0[1] + bbox_b.1[1]),
            0.5 * (bbox_b.0[2] + bbox_b.1[2]),
        ];
        let frame_a = MateFrame::new(anchor_a, [1.0, 0.0, 0.0])
            .map_err(|e| AppError::Render(format!("mate frame A failed: {e}")))?;
        let frame_b = MateFrame::new(anchor_b, [1.0, 0.0, 0.0])
            .map_err(|e| AppError::Render(format!("mate frame B failed: {e}")))?;
        let mate_id = MateId((self.assembly_mates.len() as u64) + 1);
        let mate_spec = MateSpec {
            id: mate_id,
            name: format!("{kind_label} mate"),
            instance_a: inst_a,
            frame_a,
            instance_b: inst_b,
            frame_b,
            kind,
            enabled: true,
        };
        asm.add_mate(mate_spec.clone());
        self.assembly_mates.push(mate_spec);
        let cpu = CpuClient::new(CpuDevice::new());
        let report =
            solve_assembly::<CpuRuntime>(&mut asm, &cpu, DType::F64, &MateSolverConfig::default())
                .map_err(|e| AppError::Render(format!("assembly mate solve failed: {e}")))?;

        let mut moved_bodies = 0_usize;
        for (&iid, inst) in &asm.instances {
            let pose = inst.local_se3;
            let is_identity = pose.trans.iter().all(|v| v.abs() <= 1e-9)
                && (pose.rot[0][0] - 1.0).abs() <= 1e-9
                && (pose.rot[1][1] - 1.0).abs() <= 1e-9
                && (pose.rot[2][2] - 1.0).abs() <= 1e-9;
            if is_identity {
                continue;
            }
            let bid = BodyId(iid.0);
            if self.transform_scene_body_se3(bid, pose) {
                moved_bodies += 1;
            }
        }
        self.sketch_dof_label = format!(
            "Mate solved · residual {:.2e} ({} iters, {moved_bodies} moved)",
            report.residual_norm, report.iterations
        );
        self.kinematic_base_meshes.clear();
        self.toast = Some((
            false,
            format!(
                "Mate solved: {kind_label} ({} iters, residual {:.2e}, {moved_bodies} bodies moved)",
                report.iterations, report.residual_norm
            ),
        ));
        self.bump_geometry_revision();
        #[cfg(not(target_arch = "wasm32"))]
        self.sync_live_axp_engine();
        Ok(serde_json::json!({
            "mate_id": mate_id.0,
            "mate_kind": kind_label,
            "iterations": report.iterations,
            "residual_norm": report.residual_norm,
            "moved_bodies": moved_bodies,
        }))
    }

    fn transform_scene_body_se3(&mut self, bid: BodyId, pose: Se3) -> bool {
        let Some(body) = self.scene.bodies.get_mut(&bid) else {
            return false;
        };
        for p in &mut body.mesh.welded_positions {
            *p = pose.apply_point(*p);
        }
        for tri_n in &mut body.mesh.face_normals {
            let r = &pose.rot;
            for n in tri_n.iter_mut() {
                *n = [
                    r[0][0] * n[0] + r[0][1] * n[1] + r[0][2] * n[2],
                    r[1][0] * n[0] + r[1][1] * n[1] + r[1][2] * n[2],
                    r[2][0] * n[0] + r[2][1] * n[1] + r[2][2] * n[2],
                ];
            }
        }
        let mesh = body.mesh.clone();
        let name = body.name.clone();
        let mat = body.material;
        let is_fastener = body.is_fastener;
        let visible = body.visible;
        let _ = self.scene.add_mesh(bid, name, mesh, mat, is_fastener);
        if let Some(updated) = self.scene.bodies.get_mut(&bid) {
            updated.visible = visible;
        }
        true
    }

    /// Runs exact B-Rep interference and clearance analysis via `calibr::assembly::check_interference_and_clearance`,
    /// populating `self.scene.overlays` with 3D diagnostic highlights for interferences and active mate conflicts.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if building the assembly scene or running interference fails.
    pub fn assembly_check_interference(&mut self) -> Result<InterferenceReport, AppError> {
        let mut asm = self.build_assembly_scene_from_eval()?;
        for mate in &self.assembly_mates {
            asm.add_mate(mate.clone());
        }
        let cfg = InterferenceConfig {
            min_clearance_mm: 1.0,
            ..InterferenceConfig::default()
        };
        let report = check_interference_and_clearance(&asm, &cfg)
            .map_err(|e| AppError::Render(format!("interference check failed: {e}")))?;

        let solved_poses = asm.world_transforms().unwrap_or_default();
        let mate_diags = diagnose_mates(&asm, &solved_poses, 0.05, 0.1);
        let mut instance_bounds: BTreeMap<InstanceId, ([f64; 3], [f64; 3])> = BTreeMap::new();
        for (&bid, body) in &self.scene.bodies {
            if let Some(aabb) = body.local_aabb {
                instance_bounds.insert(InstanceId(bid.0), aabb);
            }
        }
        self.scene.overlays = crate::assembly_diag::build_assembly_diagnostic_overlays_with_bounds(
            &mate_diags,
            Some(&report),
            &instance_bounds,
        );
        self.bump_sketch_revision();

        let summary = format!(
            "Interference: {} hits · {} clearance violations ({} pairs)",
            report.interferences.len(),
            report.clearance_violations.len(),
            report.broad_phase_pairs
        );
        self.sketch_dof_label = summary.clone();
        self.toast = Some((!report.interferences.is_empty(), summary));
        Ok(report)
    }

    /// Diagnoses all active assembly mates in `self.assembly_mates` via [`diagnose_mates`] and
    /// populates `self.scene.overlays` with 3D red/amber viewport diagnostic markers.
    pub fn assembly_diagnose_mates(&mut self) -> Vec<MateDiagnostic> {
        let mut asm = self
            .build_assembly_scene_from_eval()
            .unwrap_or_else(|_| AssemblyScene::new());
        for mate in &self.assembly_mates {
            asm.add_mate(mate.clone());
        }
        let solved_poses = asm.world_transforms().unwrap_or_default();
        let diags = diagnose_mates(&asm, &solved_poses, 0.05, 0.1);
        self.scene.overlays =
            crate::assembly_diag::build_assembly_diagnostic_overlays(&diags, None);
        self.bump_sketch_revision();

        let conflicting = diags
            .iter()
            .filter(|d| d.status == MateStatus::Conflicting)
            .count();
        let over_constrained = diags
            .iter()
            .filter(|d| d.status == MateStatus::OverConstrained)
            .count();
        let summary = format!(
            "Mates: {} total · {conflicting} conflicting · {over_constrained} over-constrained",
            diags.len()
        );
        self.sketch_dof_label = summary.clone();
        self.toast = Some((conflicting > 0, summary));
        diags
    }

    pub(super) fn scene_body_centroid(&self, bid: BodyId) -> [f64; 3] {
        let Some(body) = self.scene.bodies.get(&bid) else {
            return [0.0, 0.0, 0.0];
        };
        if body.mesh.welded_positions.is_empty() {
            return [0.0, 0.0, 0.0];
        }
        let n = body.mesh.welded_positions.len() as f64;
        let mut sum = [0.0_f64; 3];
        for p in &body.mesh.welded_positions {
            sum[0] += p[0];
            sum[1] += p[1];
            sum[2] += p[2];
        }
        [sum[0] / n, sum[1] / n, sum[2] / n]
    }

    pub(super) fn assembled_body_aabb(&self, bid: BodyId) -> ([f64; 3], [f64; 3]) {
        let cur_offset = self
            .exploded_offsets
            .get(&bid)
            .copied()
            .unwrap_or([0.0, 0.0, 0.0]);
        let (mn, mx) = self
            .scene
            .bodies
            .get(&bid)
            .and_then(|b| mesh_aabb(&b.mesh.welded_positions))
            .unwrap_or(([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]));
        (
            [
                mn[0] - cur_offset[0],
                mn[1] - cur_offset[1],
                mn[2] - cur_offset[2],
            ],
            [
                mx[0] - cur_offset[0],
                mx[1] - cur_offset[1],
                mx[2] - cur_offset[2],
            ],
        )
    }

    pub(super) fn assembled_body_centroid(&self, bid: BodyId) -> [f64; 3] {
        let cur_offset = self
            .exploded_offsets
            .get(&bid)
            .copied()
            .unwrap_or([0.0, 0.0, 0.0]);
        let cur = self.scene_body_centroid(bid);
        [
            cur[0] - cur_offset[0],
            cur[1] - cur_offset[1],
            cur[2] - cur_offset[2],
        ]
    }
}
