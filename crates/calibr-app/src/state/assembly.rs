//! `StudioState` assembly mates, hardware catalog, BOM, interference, and kinematics.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;

use cadr::brep::{EvolutionHistory, OriginFeature, Surface, TessellationLod};
use calibr::assembly::{
    AssemblyScene, BomKind, BomTable, ComponentDef, ComponentId, HardwareKind, HardwareSpec,
    ImperialFastenerSize, InstanceId, InstanceNode, InterferenceConfig, InterferenceReport,
    JointId, MateDiagnostic, MateFrame, MateId, MateKind, MateSolverConfig, MateSpec, MateStatus,
    PartMetadata as AsmPartMetadata, Se3, asme_hex_bolt_spec, asme_hex_nut_spec,
    asme_plain_washer_spec, asme_shcs_spec, check_interference_and_clearance, diagnose_mates,
    din_countersunk_screw_spec, generate_ebom, generate_hardware_solid, generate_mbom,
    solve_assembly, solve_kinematic_joint_driver,
};
use calibr::features::{
    EvaluatorConfig, HistoryRoleKind, KernelSolid, enrich_step_history, evaluate_document,
    parse_entity_anchor,
};
use calibr::model::{BodyId, CstDocument, EntityKindDto, FeatureId};
use calibr::step::{StepBodyKind, StepImportConfig, import_step};
use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

use super::fea_solve::mesh_aabb;
use super::{AssemblyComponentRecord, BodyTreeRow, InspectorPanel, StudioState, ToolSetupState};
use crate::document::default_material_for_index;
use crate::error::AppError;

const STEEL_DENSITY_KG_M3: f64 = 7_850.0;

fn metric_thread_diameter_mm(size: &str) -> Option<f64> {
    match size.trim().to_ascii_uppercase().as_str() {
        "M3" => Some(3.0),
        "M4" => Some(4.0),
        "M5" => Some(5.0),
        "M6" => Some(6.0),
        "M8" => Some(8.0),
        "M10" => Some(10.0),
        "M12" => Some(12.0),
        "M16" => Some(16.0),
        _ => None,
    }
}

fn imperial_size_from_label(size: &str) -> Option<ImperialFastenerSize> {
    match size.trim().to_ascii_uppercase().as_str() {
        "#6-32" | "NO6" | "#6" => Some(ImperialFastenerSize::No6),
        "#8-32" | "NO8" | "#8" => Some(ImperialFastenerSize::No8),
        "#10-24" | "NO10" | "#10" => Some(ImperialFastenerSize::No10),
        "1/4-20" | "1/4" | "QUARTER" => Some(ImperialFastenerSize::Quarter),
        "5/16-18" | "5/16" | "FIVESIXTEENTHS" => Some(ImperialFastenerSize::FiveSixteenths),
        "3/8-16" | "3/8" | "THREEEIGHTHS" => Some(ImperialFastenerSize::ThreeEighths),
        "1/2-13" | "1/2" | "HALF" => Some(ImperialFastenerSize::Half),
        _ => None,
    }
}

pub(crate) fn build_hardware_spec(
    hardware_kind: &str,
    size: &str,
    length_mm: f64,
) -> Result<HardwareSpec, AppError> {
    let clean_len = if length_mm.is_finite() && length_mm > 0.0 {
        length_mm
    } else {
        20.0
    };
    let kind_lower = hardware_kind.trim().to_ascii_lowercase();
    if kind_lower.contains("asme b18.3") || kind_lower == "asme_shcs" {
        let imp = imperial_size_from_label(size).unwrap_or(ImperialFastenerSize::Quarter);
        return Ok(asme_shcs_spec(imp, clean_len / 25.4));
    }
    if kind_lower.contains("asme b18.2.1") || kind_lower.contains("hex bolt") {
        let imp = imperial_size_from_label(size).unwrap_or(ImperialFastenerSize::Quarter);
        return Ok(asme_hex_bolt_spec(imp, clean_len / 25.4));
    }
    if kind_lower.contains("asme b18.2.2") || kind_lower.contains("hex nut") {
        let imp = imperial_size_from_label(size).unwrap_or(ImperialFastenerSize::Quarter);
        return Ok(asme_hex_nut_spec(imp));
    }
    if kind_lower.contains("asme b18.21.1") || kind_lower.contains("washer") {
        let imp = imperial_size_from_label(size).unwrap_or(ImperialFastenerSize::Quarter);
        return Ok(asme_plain_washer_spec(imp));
    }
    if kind_lower.contains("din 7991") || kind_lower.contains("countersunk") {
        let d = metric_thread_diameter_mm(size).unwrap_or(6.0);
        return Ok(din_countersunk_screw_spec(d, clean_len));
    }

    let thread_d_mm = metric_thread_diameter_mm(size).unwrap_or(8.0);
    Ok(HardwareSpec {
        kind: HardwareKind::SocketHeadCapScrew {
            thread_d_mm,
            length_mm: clean_len,
        },
        standard_code: "ISO 4762".to_string(),
        part_number: format!(
            "ISO4762-M{}-{}",
            thread_d_mm.round() as u32,
            clean_len.round() as u32
        ),
        material: "Alloy Steel 12.9".to_string(),
        density_kg_m3: STEEL_DENSITY_KG_M3,
    })
}

pub(crate) fn is_identity_se3(pose: Se3) -> bool {
    pose.trans.iter().all(|v| v.abs() <= 1e-9)
        && (pose.rot[0][0] - 1.0).abs() <= 1e-9
        && (pose.rot[1][1] - 1.0).abs() <= 1e-9
        && (pose.rot[2][2] - 1.0).abs() <= 1e-9
        && pose.rot[0][1].abs() <= 1e-9
        && pose.rot[0][2].abs() <= 1e-9
        && pose.rot[1][0].abs() <= 1e-9
        && pose.rot[1][2].abs() <= 1e-9
        && pose.rot[2][0].abs() <= 1e-9
        && pose.rot[2][1].abs() <= 1e-9
}

/// Strips a redundant trailing ` (<std>)` code when `name` already begins with that
/// whitespace-stripped standard designation (e.g. `ISO4762-M10-25 (ISO 4762)` -> `ISO4762-M10-25`).
#[must_use]
pub(crate) fn clean_body_display_label(name: &str) -> &str {
    if let Some((prefix, std_tag)) = name.rsplit_once(" (")
        && let Some(std_inner) = std_tag.strip_suffix(')')
    {
        let mut pi = prefix.bytes().filter(|b| !b.is_ascii_whitespace());
        let mut si = std_inner.bytes().filter(|b| !b.is_ascii_whitespace());
        let has_std_chars = !std_inner.trim().is_empty();
        let matches_prefix = loop {
            match (si.next(), pi.next()) {
                (None, _) => break has_std_chars,
                (Some(sb), Some(pb)) if sb.eq_ignore_ascii_case(&pb) => continue,
                _ => break false,
            }
        };
        if matches_prefix {
            return prefix;
        }
    }
    name
}

fn format_hardware_display_label(part_number: &str, standard_code: &str) -> String {
    let std_compact: String = standard_code
        .chars()
        .filter(|ch| !ch.is_whitespace())
        .collect();
    if !std_compact.is_empty()
        && part_number
            .to_ascii_uppercase()
            .starts_with(&std_compact.to_ascii_uppercase())
    {
        part_number.to_owned()
    } else {
        format!("{part_number} ({standard_code})")
    }
}

fn component_has_grounded(asm: &AssemblyScene, start: InstanceId) -> bool {
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(start);
    queue.push_back(start);
    while let Some(cur) = queue.pop_front() {
        if asm.instances.get(&cur).is_some_and(|n| n.grounded) {
            return true;
        }
        for mate in asm.mates.values() {
            if !mate.enabled {
                continue;
            }
            if mate.instance_a == cur && visited.insert(mate.instance_b) {
                queue.push_back(mate.instance_b);
            } else if mate.instance_b == cur && visited.insert(mate.instance_a) {
                queue.push_back(mate.instance_a);
            }
        }
        for joint in asm.joints.values() {
            if joint.parent == cur && visited.insert(joint.child) {
                queue.push_back(joint.child);
            } else if joint.child == cur && visited.insert(joint.parent) {
                queue.push_back(joint.parent);
            }
        }
    }
    false
}

fn is_axial_fastener(asm: &AssemblyScene, inst: InstanceId) -> bool {
    asm.instances
        .get(&inst)
        .and_then(|node| asm.components.get(&node.component))
        .is_some_and(|comp| {
            comp.is_fastener && comp.local_bbox.0[2] < -1e-3 && comp.local_bbox.1[2] > 1e-3
        })
}

fn normalize_dir3_or(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len.is_finite() && len > 1e-12 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        fallback
    }
}

fn cross3_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn orthonormal_pair(axis: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let u = normalize_dir3_or(axis, [1.0, 0.0, 0.0]);
    let ref_v = if u[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let e1 = normalize_dir3_or(cross3_f64(u, ref_v), [0.0, 1.0, 0.0]);
    let e2 = normalize_dir3_or(cross3_f64(u, e1), [0.0, 0.0, 1.0]);
    (e1, e2)
}

impl StudioState {
    // -------------------------------------------------------------------------
    // Assembly Workspace Actions (Insert, Mate, BOM, Interference, Explode)
    // -------------------------------------------------------------------------

    /// Inserts a standard ISO/DIN/ASME fastener from `calibr_assembly::hardware` into the active assembly.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if generating the B-Rep hardware solid or tessellating fails.
    pub fn insert_hardware_fastener(
        &mut self,
        hardware_kind: &str,
        size: &str,
        length_mm: f64,
    ) -> Result<BodyId, AppError> {
        let spec = build_hardware_spec(hardware_kind, size, length_mm)?;
        let bid = self.next_body_id();
        let origin = OriginFeature::new(bid.0, 0);
        let (solid, _mass) = generate_hardware_solid(&spec, origin)
            .map_err(|e| AppError::Render(format!("hardware generation failed: {e}")))?;

        let mut hist = EvolutionHistory::default();
        enrich_step_history(
            None,
            None,
            &solid,
            origin,
            HistoryRoleKind::Primitive,
            &mut hist,
        )?;

        let label = format_hardware_display_label(&spec.part_number, &spec.standard_code);
        let local_bbox = solid
            .bounding_box()
            .unwrap_or(([-5.0, -5.0, -20.0], [5.0, 5.0, 8.0]));
        let initial_se3 = if let Some((bmin, bmax)) = self.scene.bounding_box() {
            Se3 {
                rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                trans: [
                    (bmax[0] + 15.0) - local_bbox.0[0],
                    0.5 * (bmin[1] + bmax[1]) - 0.5 * (local_bbox.0[1] + local_bbox.1[1]),
                    0.5 * (bmin[2] + bmax[2]) - 0.5 * (local_bbox.0[2] + local_bbox.1[2]),
                ],
            }
        } else {
            Se3::identity()
        };

        let record = AssemblyComponentRecord {
            body_id: bid,
            name: label.clone(),
            solid,
            history: vec![hist],
            part_number: spec.part_number,
            material: spec.material,
            density_kg_m3: spec.density_kg_m3,
            is_fastener: true,
            is_buy_cots: true,
            vendor_sku: Some(spec.standard_code),
        };
        self.register_assembly_component(record, initial_se3)?;
        self.toast = Some((false, format!("Inserted fastener: {label}")));
        self.sketch_dof_label = format!("Assembly: {} bodies", self.scene.bodies.len());
        Ok(bid)
    }

    /// Inserts one or more components from a `.calibr` or `.step` file into the active assembly.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if reading, parsing, evaluating, or importing the file fails.
    pub fn assembly_insert_file(&mut self, path: &Path) -> Result<Vec<BodyId>, AppError> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        let file_stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Part")
            .to_string();

        let mut inserted = Vec::new();
        match ext.as_str() {
            "calibr" => {
                let src = std::fs::read_to_string(path)?;
                let doc = CstDocument::parse(&src)?;
                let empty_sketches = BTreeMap::new();
                let eval =
                    evaluate_document(&doc, None, &empty_sketches, &EvaluatorConfig::default())?;
                if eval.bodies.is_empty() {
                    return Err(AppError::Render(format!(
                        "`{}` evaluated with zero solid bodies",
                        path.display()
                    )));
                }
                for (idx, (_, body_state)) in eval.bodies.into_iter().enumerate() {
                    let bid = self.next_body_id();
                    let local_bbox = body_state
                        .solid
                        .bounding_box()
                        .unwrap_or(([0.0; 3], [20.0, 20.0, 20.0]));
                    let initial_se3 = if let Some((bmin, bmax)) = self.scene.bounding_box() {
                        Se3 {
                            rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                            trans: [
                                (bmax[0] + 15.0) - local_bbox.0[0],
                                bmin[1] - local_bbox.0[1],
                                bmin[2] - local_bbox.0[2],
                            ],
                        }
                    } else {
                        Se3::identity()
                    };
                    let name = if body_state.name.trim().is_empty() {
                        format!("{file_stem} #{}", idx + 1)
                    } else {
                        body_state.name.clone()
                    };
                    let rec = AssemblyComponentRecord {
                        body_id: bid,
                        name,
                        solid: body_state.solid,
                        history: body_state.history,
                        part_number: format!(
                            "ASM-{}-{:02}",
                            file_stem.to_ascii_uppercase(),
                            idx + 1
                        ),
                        material: "Al 6061-T6".to_string(),
                        density_kg_m3: 2_700.0,
                        is_fastener: false,
                        is_buy_cots: false,
                        vendor_sku: None,
                    };
                    self.register_assembly_component(rec, initial_se3)?;
                    inserted.push(bid);
                }
            }
            "step" | "stp" => {
                let src = std::fs::read_to_string(path)?;
                let imported = import_step(&src, &StepImportConfig::default())?;
                for (idx, body) in imported.bodies.iter().enumerate() {
                    let StepBodyKind::ClosedSolid(solid_id) = body.kind else {
                        continue;
                    };
                    let solid = KernelSolid::new(imported.model.clone(), solid_id)?;
                    let bid = self.next_body_id();
                    let origin = OriginFeature::new(bid.0, 0);
                    let mut hist = EvolutionHistory::default();
                    enrich_step_history(
                        None,
                        None,
                        &solid,
                        origin,
                        HistoryRoleKind::Primitive,
                        &mut hist,
                    )?;
                    let local_bbox = solid
                        .bounding_box()
                        .unwrap_or(([0.0; 3], [20.0, 20.0, 20.0]));
                    let initial_se3 = if let Some((bmin, bmax)) = self.scene.bounding_box() {
                        Se3 {
                            rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                            trans: [
                                (bmax[0] + 15.0) - local_bbox.0[0],
                                bmin[1] - local_bbox.0[1],
                                bmin[2] - local_bbox.0[2],
                            ],
                        }
                    } else {
                        Se3::identity()
                    };
                    let name = if body.name.trim().is_empty() {
                        format!("{file_stem} Solid {}", idx + 1)
                    } else {
                        body.name.clone()
                    };
                    let rec = AssemblyComponentRecord {
                        body_id: bid,
                        name,
                        solid,
                        history: vec![hist],
                        part_number: format!(
                            "STEP-{}-{:02}",
                            file_stem.to_ascii_uppercase(),
                            idx + 1
                        ),
                        material: "Steel".to_string(),
                        density_kg_m3: STEEL_DENSITY_KG_M3,
                        is_fastener: false,
                        is_buy_cots: false,
                        vendor_sku: None,
                    };
                    self.register_assembly_component(rec, initial_se3)?;
                    inserted.push(bid);
                }
                if inserted.is_empty() {
                    return Err(AppError::Render(format!(
                        "STEP file `{}` contained no closed solids",
                        path.display()
                    )));
                }
            }
            _ => {
                return Err(AppError::Cli(format!(
                    "unsupported assembly component `.{ext}` (expected .calibr or .step/.stp)"
                )));
            }
        }

        self.toast = Some((
            false,
            format!("Inserted {} component(s) from {file_stem}", inserted.len()),
        ));
        self.sketch_dof_label = format!("Assembly: {} bodies", self.scene.bodies.len());
        Ok(inserted)
    }

    fn register_assembly_component(
        &mut self,
        record: AssemblyComponentRecord,
        initial_se3: Se3,
    ) -> Result<(), AppError> {
        let bid = record.body_id;
        let idx = self.scene.bodies.len();
        let mat = default_material_for_index(idx);
        self.scene.add_solid(
            bid,
            record.name.clone(),
            &record.solid.model,
            record.solid.solid,
            TessellationLod::Fine,
            mat,
        )?;
        if let Some(sb) = self.scene.bodies.get_mut(&bid) {
            sb.is_fastener = record.is_fastener;
        }
        self.bodies.push(BodyTreeRow {
            id: bid.0,
            label: record.name.clone(),
            is_open_surface: false,
            visible: true,
            color_hex: [
                (mat.base_rgb[0] * 255.0) as u8,
                (mat.base_rgb[1] * 255.0) as u8,
                (mat.base_rgb[2] * 255.0) as u8,
            ],
        });
        self.assembly_components.insert(bid, record);
        self.assembly_instance_transforms.insert(bid, initial_se3);
        if !is_identity_se3(initial_se3) {
            let _ = self.apply_body_se3_from_local(bid, initial_se3);
        }
        self.bump_geometry_revision();
        #[cfg(not(target_arch = "wasm32"))]
        self.sync_live_axp_engine();
        Ok(())
    }

    /// Inserts a default ISO 4762 M8x20 socket-head cap screw hardware component offset along `+X`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if generating or adding the hardware component fails.
    pub fn assembly_insert_part(&mut self) -> Result<FeatureId, AppError> {
        let bid = self.insert_hardware_fastener("ISO 4762 SHCS", "M8", 20.0)?;
        Ok(FeatureId(bid.0))
    }

    pub(crate) fn build_assembly_scene_from_eval(&mut self) -> Result<AssemblyScene, AppError> {
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        }
        let mut asm = AssemblyScene::new();
        let mut seen_bids = BTreeSet::new();
        let mut idx_counter = 0_usize;

        if let Some(eval) = self.last_eval.as_ref() {
            for (&bid, body_state) in &eval.bodies {
                seen_bids.insert(bid);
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
                let local_se3 = self
                    .assembly_instance_transforms
                    .get(&bid)
                    .copied()
                    .unwrap_or_else(Se3::identity);
                asm.add_instance(InstanceNode {
                    id: iid,
                    name: body_state.name.clone(),
                    component: cid,
                    parent: None,
                    config_id: None,
                    local_se3,
                    grounded: idx_counter == 0,
                    suppressed: false,
                });
                idx_counter += 1;
            }
        }

        for (&bid, rec) in &self.assembly_components {
            if !seen_bids.insert(bid) {
                continue;
            }
            let cid = ComponentId(bid.0);
            let iid = InstanceId(bid.0);
            let meta = AsmPartMetadata {
                part_number: rec.part_number.clone(),
                name: rec.name.clone(),
                revision: "A".to_string(),
                material: rec.material.clone(),
                is_buy_cots: rec.is_buy_cots,
                vendor_sku: rec.vendor_sku.clone(),
                bom_excluded: false,
            };
            let comp = ComponentDef::from_solid(
                cid,
                meta,
                rec.solid.clone(),
                rec.density_kg_m3,
                rec.is_fastener,
            )
            .map_err(|e| AppError::Render(format!("assembly component build failed: {e}")))?;
            asm.add_component(comp);
            let local_se3 = self
                .assembly_instance_transforms
                .get(&bid)
                .copied()
                .unwrap_or_else(Se3::identity);
            asm.add_instance(InstanceNode {
                id: iid,
                name: rec.name.clone(),
                component: cid,
                parent: None,
                config_id: None,
                local_se3,
                grounded: idx_counter == 0,
                suppressed: false,
            });
            idx_counter += 1;
        }

        if idx_counter == 0 && !self.scene.bodies.is_empty() {
            let bids: Vec<BodyId> = self.scene.bodies.keys().copied().collect();
            for (idx, bid) in bids.into_iter().enumerate() {
                let local_bbox = self.assembled_body_aabb(bid);
                let Some(body) = self.scene.bodies.get(&bid) else {
                    continue;
                };
                let cid = ComponentId(bid.0);
                let iid = InstanceId(bid.0);
                let comp = ComponentDef {
                    id: cid,
                    meta: AsmPartMetadata {
                        part_number: format!("PN-{:03}", bid.0),
                        name: body.name.clone(),
                        revision: "A".to_string(),
                        material: "Al 6061-T6".to_string(),
                        is_buy_cots: body.is_fastener,
                        vendor_sku: None,
                        bom_excluded: false,
                    },
                    solid: None,
                    local_bbox,
                    density_kg_m3: if body.is_fastener {
                        STEEL_DENSITY_KG_M3
                    } else {
                        2_700.0
                    },
                    cots_mass_override: None,
                    is_fastener: body.is_fastener,
                };
                asm.add_component(comp);
                let local_se3 = self
                    .assembly_instance_transforms
                    .get(&bid)
                    .copied()
                    .unwrap_or_else(Se3::identity);
                asm.add_instance(InstanceNode {
                    id: iid,
                    name: body.name.clone(),
                    component: cid,
                    parent: None,
                    config_id: None,
                    local_se3,
                    grounded: idx == 0,
                    suppressed: false,
                });
                idx_counter += 1;
            }
        }
        if idx_counter == 0 {
            return Err(AppError::Render(
                "no evaluated bodies for assembly".to_string(),
            ));
        }

        for mate in &self.assembly_mates {
            asm.add_mate(mate.clone());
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
            let base_se3 = self
                .assembly_instance_transforms
                .get(&bid)
                .copied()
                .unwrap_or_else(Se3::identity);
            self.kinematic_base_meshes
                .entry(bid)
                .or_insert_with(|| (body.mesh.clone(), base_se3));
        }
        let mut asm = self.build_assembly_scene_from_eval()?;
        for (&bid, (_, base_se3)) in &self.kinematic_base_meshes {
            if let Some(inst) = asm.instances.get_mut(&InstanceId(bid.0)) {
                inst.local_se3 = *base_se3;
            }
        }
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
        for (&bid, (base_mesh, _base_se3)) in &base_snapshot {
            if let Some(body) = self.scene.bodies.get_mut(&bid) {
                body.mesh = base_mesh.clone();
            }
            let pose = worlds
                .get(&InstanceId(bid.0))
                .copied()
                .unwrap_or_else(Se3::identity);
            self.assembly_instance_transforms.insert(bid, pose);
            let _ = self.apply_body_se3_from_local(bid, pose);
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

    fn resolve_best_face_mate_frame(
        &self,
        bid: BodyId,
        world_pose: Se3,
        prefer_dir_world: [f64; 3],
        prefer_cylindrical: bool,
    ) -> Result<MateFrame, AppError> {
        let (solid, history) = self.body_solid_and_history(bid).ok_or_else(|| {
            AppError::Render(format!("missing B-Rep solid for assembly body {}", bid.0))
        })?;
        type BestFaceCandidate = (cadr::brep::FaceId, f64, f64, [f64; 3], [f64; 3]);
        let mut best_face: Option<BestFaceCandidate> = None;
        for (fid, face) in solid.model.faces.iter() {
            let is_cyl = matches!(face.surface, Surface::Cylinder { .. });
            let is_planar = matches!(face.surface, Surface::Plane { .. });
            if !is_cyl && !is_planar {
                continue;
            }
            let sig = cadr::brep::FaceSignature::from_model(&solid.model, fid)?;
            let local_axis = match face.surface {
                Surface::Cylinder { axis, .. } => axis,
                _ => face.face_normal_at(0.0, 0.0),
            };
            let world_axis = world_pose.apply_dir(local_axis);
            let align = world_axis[0] * prefer_dir_world[0]
                + world_axis[1] * prefer_dir_world[1]
                + world_axis[2] * prefer_dir_world[2];
            let world_centroid = world_pose.apply_point(sig.centroid);
            let extent = world_centroid[0] * prefer_dir_world[0]
                + world_centroid[1] * prefer_dir_world[1]
                + world_centroid[2] * prefer_dir_world[2];
            let score = if prefer_cylindrical {
                if is_cyl { 10.0 + align.abs() } else { align }
            } else if is_planar {
                10.0 + align
            } else {
                align
            };
            if best_face.is_none_or(|(_, best_score, best_ext, _, _)| {
                score > best_score + 1e-4
                    || ((score - best_score).abs() <= 1e-4 && extent > best_ext)
            }) {
                best_face = Some((fid, score, extent, sig.centroid, local_axis));
            }
        }
        let (fid, _, _, fallback_origin, fallback_axis) = best_face.ok_or_else(|| {
            AppError::Render(format!("no planar/cylindrical face on body {}", bid.0))
        })?;
        if let Some(anchor_str) = self.resolve_face_ptn_anchor(bid, fid)
            && let Ok(entity_anchor) = parse_entity_anchor(&anchor_str, EntityKindDto::Face)
            && let Ok(frame) =
                MateFrame::from_face_anchor(solid, history, &entity_anchor, FeatureId(bid.0))
        {
            return Ok(frame);
        }
        MateFrame::new(fallback_origin, fallback_axis)
            .map_err(|e| AppError::Render(format!("mate frame resolution failed: {e}")))
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_concentric_fastener_seating(
        &mut self,
        asm: &mut AssemblyScene,
        host_inst: InstanceId,
        host_pose: Se3,
        host_frame: &mut MateFrame,
        fast_inst: InstanceId,
        fast_pose: Se3,
        fast_frame: &mut MateFrame,
    ) -> Result<(), AppError> {
        // Canonicalize revolved fastener seating plane at local [0, 0, 0] with head outward +Z.
        *fast_frame = MateFrame::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
            .map_err(|e| AppError::Render(format!("fastener concentric frame failed: {e}")))?;

        let p_h = host_pose.apply_point(host_frame.origin);
        let u_h = normalize_dir3_or(host_pose.apply_dir(host_frame.axis), [1.0, 0.0, 0.0]);
        let host_bid = BodyId(host_inst.0);
        let host_explode = self
            .exploded_offsets
            .get(&host_bid)
            .copied()
            .unwrap_or([0.0, 0.0, 0.0]);

        let (mut t_min, mut t_max) = (f64::INFINITY, f64::NEG_INFINITY);
        if let Some(body) = self.scene.bodies.get(&host_bid) {
            for p in &body.mesh.welded_positions {
                let d = [
                    (p[0] - host_explode[0]) - p_h[0],
                    (p[1] - host_explode[1]) - p_h[1],
                    (p[2] - host_explode[2]) - p_h[2],
                ];
                let t = d[0] * u_h[0] + d[1] * u_h[1] + d[2] * u_h[2];
                t_min = t_min.min(t);
                t_max = t_max.max(t);
            }
        }
        if !t_min.is_finite() || !t_max.is_finite() {
            return Ok(());
        }

        let end_neg = (
            [
                p_h[0] + t_min * u_h[0],
                p_h[1] + t_min * u_h[1],
                p_h[2] + t_min * u_h[2],
            ],
            [-u_h[0], -u_h[1], -u_h[2]],
        );
        let end_pos = (
            [
                p_h[0] + t_max * u_h[0],
                p_h[1] + t_max * u_h[1],
                p_h[2] + t_max * u_h[2],
            ],
            u_h,
        );

        let fast_bbox = asm
            .instances
            .get(&fast_inst)
            .and_then(|n| asm.components.get(&n.component))
            .map_or(([-5.0, -5.0, -20.0], [5.0, 5.0, 8.0]), |c| c.local_bbox);
        let head_r =
            0.5 * ((fast_bbox.1[0] - fast_bbox.0[0]).max(fast_bbox.1[1] - fast_bbox.0[1])).max(2.0);
        let probe_r = (0.9 * head_r).max(1.0);
        let head_h = fast_bbox.1[2].max(4.0);

        let bvh = self.cached_bvh();
        let end_blocked = |end_pt: [f64; 3], outward: [f64; 3]| -> bool {
            let (e1, e2) = orthonormal_pair(outward);
            let ring = [e1, [-e1[0], -e1[1], -e1[2]], e2, [-e2[0], -e2[1], -e2[2]]];
            let shoot = [-outward[0], -outward[1], -outward[2]];
            ring.iter().any(|r| {
                let start = [
                    end_pt[0] + outward[0] * head_h + r[0] * probe_r,
                    end_pt[1] + outward[1] * head_h + r[1] * probe_r,
                    end_pt[2] + outward[2] * head_h + r[2] * probe_r,
                ];
                bvh.pick_ray(start, shoot, 0.0, 0.0)
                    .first()
                    .is_some_and(|hit| {
                        hit.body_id != host_bid
                            && hit.body_id != BodyId(fast_inst.0)
                            && hit.distance <= head_h + 0.5
                    })
            })
        };

        let neg_blocked = end_blocked(end_neg.0, end_neg.1);
        let pos_blocked = end_blocked(end_pos.0, end_pos.1);
        let fast_center = self.assembled_body_centroid(BodyId(fast_inst.0));
        let host_mid = [
            0.5 * (end_neg.0[0] + end_pos.0[0]),
            0.5 * (end_neg.0[1] + end_pos.0[1]),
            0.5 * (end_neg.0[2] + end_pos.0[2]),
        ];
        let side_dot = (fast_center[0] - host_mid[0]) * u_h[0]
            + (fast_center[1] - host_mid[1]) * u_h[1]
            + (fast_center[2] - host_mid[2]) * u_h[2];

        let (seating_w, outward_w) = if neg_blocked && !pos_blocked {
            end_pos
        } else if pos_blocked && !neg_blocked {
            end_neg
        } else if side_dot >= 0.0 {
            end_pos
        } else {
            end_neg
        };

        let host_inv = host_pose.inverse();
        *host_frame = MateFrame::new(
            host_inv.apply_point(seating_w),
            host_inv.apply_dir(outward_w),
        )
        .map_err(|e| AppError::Render(format!("host concentric frame failed: {e}")))?;

        // Seed fastener seating origin onto host entry plane so Concentric axially seats head flush.
        if let Some(node) = asm.instances.get_mut(&fast_inst) {
            let mut seeded = fast_pose;
            seeded.trans = seating_w;
            node.local_se3 = seeded;
        }
        Ok(())
    }

    fn resolve_explicit_mate_frame(
        &self,
        bid: BodyId,
        anchor_opt: Option<&str>,
        cached_frame: Option<([f64; 3], [f64; 3])>,
    ) -> Result<Option<MateFrame>, AppError> {
        if let Some(raw_anchor) = anchor_opt
            && let Some((solid, history)) = self.body_solid_and_history(bid)
            && let Ok(entity_anchor) = parse_entity_anchor(raw_anchor, EntityKindDto::Face)
            && let Ok(frame) =
                MateFrame::from_face_anchor(solid, history, &entity_anchor, FeatureId(bid.0))
        {
            return Ok(Some(frame));
        }
        if let Some((origin, axis)) = cached_frame {
            let frame = MateFrame::new(origin, axis)
                .map_err(|e| AppError::Render(format!("invalid picked mate frame: {e}")))?;
            return Ok(Some(frame));
        }
        Ok(None)
    }

    /// Adds a coincident mate between the first two assembly instances using `MateFrame::from_face_anchor`,
    /// solves via `solve_assembly`, and persists the solved `Se3` body poses in `StudioState`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if building or solving the assembly fails.
    pub fn assembly_add_mate(&mut self) -> Result<(), AppError> {
        let _ = self.assembly_add_mate_between(None, None, Some("Coincident"), None)?;
        Ok(())
    }

    /// Solves an assembly mate configured from `ToolSetupState` (`ToolSetupKind::AssemblyMate`),
    /// resolving dual Class B collectors via `MateFrame::from_face_anchor` across all 17 `MateKind`s
    /// and persisting solved `Se3` poses across re-eval.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if fewer than two instances exist, parameters are invalid, or solving fails.
    pub fn assembly_add_mate_from_setup(
        &mut self,
        setup: &ToolSetupState,
    ) -> Result<serde_json::Value, AppError> {
        let mode_norm = setup
            .mode
            .trim()
            .to_ascii_lowercase()
            .replace([' ', '_'], "");
        let val_mm = if matches!(
            mode_norm.as_str(),
            "coincident"
                | "concentric"
                | "parallel"
                | "perpendicular"
                | "tangent"
                | "symmetric"
                | "revolute"
                | "slider"
                | "cylindrical"
                | "ball"
        ) || setup.primary_value.trim().is_empty()
        {
            0.0
        } else if mode_norm == "angle" {
            let clean = setup.primary_value.trim().replace('°', " deg");
            self.eval_inline_expr(
                &clean,
                Some(calibr::model::Dimension::ANGLE),
                calibr::model::Unit::Deg,
            )?
        } else if mode_norm == "gear" {
            self.eval_inline_expr(
                &setup.primary_value,
                Some(calibr::model::Dimension::DIMENSIONLESS),
                calibr::model::Unit::Dimensionless,
            )?
        } else {
            self.eval_inline_length_mm(&setup.primary_value)?
        };
        let part_a_str = setup.mate_body_a.map(|id| id.to_string());
        let part_b_str = setup.mate_body_b.map(|id| id.to_string());
        self.execute_assembly_mate_solve(
            part_a_str.as_deref(),
            part_b_str.as_deref(),
            Some(&setup.mode),
            Some(val_mm),
            setup.mate_anchor_a.as_deref(),
            setup.mate_frame_a,
            setup.mate_anchor_b.as_deref(),
            setup.mate_frame_b,
            setup.mate_flipped,
        )
    }

    /// Creates and solves an assembly mate between optional `part_a` and `part_b` across all 17 `MateKind`
    /// variants, persisting solved `Se3` poses in `self.assembly_instance_transforms` and `self.scene`.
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
        self.execute_assembly_mate_solve(
            part_a, part_b, mate_kind, offset_mm, None, None, None, None, false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_assembly_mate_solve(
        &mut self,
        part_a: Option<&str>,
        part_b: Option<&str>,
        mate_kind: Option<&str>,
        scalar_val: Option<f64>,
        anchor_a: Option<&str>,
        cached_frame_a: Option<([f64; 3], [f64; 3])>,
        anchor_b: Option<&str>,
        cached_frame_b: Option<([f64; 3], [f64; 3])>,
        flipped: bool,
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

        let kind_raw = mate_kind.unwrap_or("coincident").trim();
        let kind_lower = kind_raw.to_ascii_lowercase().replace([' ', '_'], "");
        let prefer_cyl = matches!(
            kind_lower.as_str(),
            "concentric" | "revolute" | "cylindrical" | "screw"
        );

        let pose_a = asm
            .instances
            .get(&inst_a)
            .map_or_else(Se3::identity, |n| n.local_se3);
        let pose_b = asm
            .instances
            .get(&inst_b)
            .map_or_else(Se3::identity, |n| n.local_se3);
        let ca = self.assembled_body_centroid(BodyId(inst_a.0));
        let cb = self.assembled_body_centroid(BodyId(inst_b.0));
        let delta = [cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]];
        let d_len = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        let dir_ab = if d_len > 1e-6 {
            [delta[0] / d_len, delta[1] / d_len, delta[2] / d_len]
        } else {
            [1.0, 0.0, 0.0]
        };

        let explicit_a =
            self.resolve_explicit_mate_frame(BodyId(inst_a.0), anchor_a, cached_frame_a)?;
        let explicit_b =
            self.resolve_explicit_mate_frame(BodyId(inst_b.0), anchor_b, cached_frame_b)?;
        let auto_picked = explicit_a.is_none() && explicit_b.is_none();

        let mut frame_a = match explicit_a {
            Some(f) => f,
            None => {
                self.resolve_best_face_mate_frame(BodyId(inst_a.0), pose_a, dir_ab, prefer_cyl)?
            }
        };
        let mut frame_b = match explicit_b {
            Some(f) => f,
            None => self.resolve_best_face_mate_frame(
                BodyId(inst_b.0),
                pose_b,
                [-dir_ab[0], -dir_ab[1], -dir_ab[2]],
                prefer_cyl,
            )?,
        };

        let fastener_a = is_axial_fastener(&asm, inst_a);
        let fastener_b = is_axial_fastener(&asm, inst_b);
        if !component_has_grounded(&asm, inst_a) && !component_has_grounded(&asm, inst_b) {
            let anchor_inst = if fastener_a && !fastener_b {
                inst_b
            } else {
                inst_a
            };
            if let Some(node) = asm.instances.get_mut(&anchor_inst) {
                node.grounded = true;
            }
        }
        if kind_lower == "concentric" && (fastener_a ^ fastener_b) {
            if fastener_b {
                self.prepare_concentric_fastener_seating(
                    &mut asm,
                    inst_a,
                    pose_a,
                    &mut frame_a,
                    inst_b,
                    pose_b,
                    &mut frame_b,
                )?;
            } else {
                self.prepare_concentric_fastener_seating(
                    &mut asm,
                    inst_b,
                    pose_b,
                    &mut frame_b,
                    inst_a,
                    pose_a,
                    &mut frame_a,
                )?;
            }
        }

        // When auto-selecting outward opposing faces, face-to-face mating requires opposing normals.
        let effective_flipped = if auto_picked { !flipped } else { flipped };
        let val = scalar_val.unwrap_or(0.0);

        let kind = match kind_lower.as_str() {
            "coincident" => MateKind::Coincident {
                flipped: effective_flipped,
            },
            "concentric" => MateKind::Concentric { aligned: !flipped },
            "parallel" => MateKind::Parallel,
            "perpendicular" => MateKind::Perpendicular,
            "distance" => MateKind::Distance {
                distance_mm: val,
                flipped,
            },
            "angle" => MateKind::Angle {
                angle_rad: val.to_radians(),
            },
            "revolute" => MateKind::Revolute,
            "slider" => MateKind::Slider,
            "cylindrical" => MateKind::Cylindrical,
            "ball" => MateKind::Ball,
            "gear" => MateKind::Gear {
                ratio: if val.abs() > 1e-6 { val } else { 1.0 },
            },
            "rackandpinion" => MateKind::RackAndPinion {
                pitch_radius_mm: if val > 1e-6 { val } else { 10.0 },
            },
            "slot" => MateKind::Slot {
                axis_a: frame_a.axis,
                origin_a: frame_a.origin,
                length: if val > 1e-6 { val } else { 20.0 },
                point_b: frame_b.origin,
            },
            "cam" => MateKind::Cam {
                center_a: frame_a.origin,
                axis_a: frame_a.axis,
                radius: if val > 1e-6 { val } else { 12.0 },
                point_b: frame_b.origin,
            },
            "screw" => MateKind::Screw {
                axis_a: frame_a.axis,
                origin_a: frame_a.origin,
                axis_b: frame_b.axis,
                origin_b: frame_b.origin,
                pitch: if val.abs() > 1e-6 { val } else { 1.25 },
            },
            "width" => {
                let span = if val.abs() > 1e-6 { val } else { 10.0 };
                let plane_a2 = MateFrame::new(
                    [
                        frame_a.origin[0] + frame_a.axis[0] * span,
                        frame_a.origin[1] + frame_a.axis[1] * span,
                        frame_a.origin[2] + frame_a.axis[2] * span,
                    ],
                    frame_a.axis,
                )
                .map_err(|e| AppError::Render(format!("width mate plane_a2 failed: {e}")))?;
                MateKind::Width {
                    plane_a1: frame_a,
                    plane_a2,
                    point_b: frame_b.origin,
                }
            }
            "symmetric" => MateKind::Symmetric {
                mirror_plane_origin: [0.0, 0.0, 0.0],
                mirror_plane_normal: [1.0, 0.0, 0.0],
                point_a: frame_a.origin,
                point_b: frame_b.origin,
            },
            other => {
                return Err(AppError::Cli(format!("unsupported mate_kind `{other}`")));
            }
        };

        let mate_id = MateId(
            self.assembly_mates
                .iter()
                .map(|m| m.id.0)
                .max()
                .unwrap_or(0)
                + 1,
        );
        let mate_spec = MateSpec {
            id: mate_id,
            name: format!("{kind_raw} mate"),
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
            let bid = BodyId(iid.0);
            let pose = inst.local_se3;
            let prev_pose = self
                .assembly_instance_transforms
                .insert(bid, pose)
                .unwrap_or_else(Se3::identity);
            if self.apply_body_se3_from_local(bid, pose)
                && (!is_identity_se3(pose) || !is_identity_se3(prev_pose))
            {
                moved_bodies += 1;
            }
        }
        self.sketch_dof_label = format!(
            "Mate solved · {} DOF · residual {:.2e} ({} iters, {moved_bodies} moved)",
            report.remaining_dof, report.residual_norm, report.iterations
        );
        self.kinematic_base_meshes.clear();
        self.toast = Some((
            false,
            format!(
                "Mate solved: {kind_raw} · {} DOF ({} iters, residual {:.2e}, {moved_bodies} moved)",
                report.remaining_dof, report.iterations, report.residual_norm
            ),
        ));
        self.bump_geometry_revision();
        #[cfg(not(target_arch = "wasm32"))]
        self.sync_live_axp_engine();
        Ok(serde_json::json!({
            "mate_id": mate_id.0,
            "mate_kind": kind_raw.to_ascii_lowercase(),
            "remaining_dof": report.remaining_dof,
            "redundant_equations": report.redundant_equations,
            "iterations": report.iterations,
            "residual_norm": report.residual_norm,
            "moved_bodies": moved_bodies,
        }))
    }

    /// Deletes mate `mate_id` from `self.assembly_mates` and re-solves remaining mates.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if re-solving remaining mates fails.
    pub fn assembly_remove_mate(&mut self, mate_id: MateId) -> Result<(), AppError> {
        self.assembly_mates.retain(|m| m.id != mate_id);
        let mut asm = self.build_assembly_scene_from_eval()?;
        let cpu = CpuClient::new(CpuDevice::new());
        let report =
            solve_assembly::<CpuRuntime>(&mut asm, &cpu, DType::F64, &MateSolverConfig::default())
                .map_err(|e| AppError::Render(format!("assembly mate re-solve failed: {e}")))?;
        for (&iid, inst) in &asm.instances {
            let bid = BodyId(iid.0);
            self.assembly_instance_transforms
                .insert(bid, inst.local_se3);
            let _ = self.apply_body_se3_from_local(bid, inst.local_se3);
        }
        self.sketch_dof_label = format!(
            "Mates: {} active · {} DOF · residual {:.2e}",
            self.assembly_mates.len(),
            report.remaining_dof,
            report.residual_norm
        );
        self.bump_geometry_revision();
        Ok(())
    }

    pub(crate) fn apply_body_se3_from_local(&mut self, bid: BodyId, pose: Se3) -> bool {
        let local_solid = self.body_solid_and_history(bid).map(|(s, _)| s.clone());
        if let Some(solid) = local_solid
            && let Ok(mut mesh) = solid
                .model
                .tessellate_solid(solid.solid, TessellationLod::Fine)
        {
            for p in &mut mesh.welded_positions {
                *p = pose.apply_point(*p);
            }
            let r = &pose.rot;
            for tri_n in &mut mesh.face_normals {
                for n in tri_n.iter_mut() {
                    *n = [
                        r[0][0] * n[0] + r[0][1] * n[1] + r[0][2] * n[2],
                        r[1][0] * n[0] + r[1][1] * n[1] + r[1][2] * n[2],
                        r[2][0] * n[0] + r[2][1] * n[1] + r[2][2] * n[2],
                    ];
                }
            }
            if let Some(existing) = self.scene.bodies.get(&bid) {
                let name = existing.name.clone();
                let mat = existing.material;
                let is_fastener = existing.is_fastener;
                let visible = existing.visible;
                let _ = self.scene.add_mesh(bid, name, mesh, mat, is_fastener);
                if let Some(updated) = self.scene.bodies.get_mut(&bid) {
                    updated.visible = visible;
                }
                return true;
            }
        }
        self.transform_scene_body_se3(bid, pose)
    }

    pub(super) fn transform_scene_body_se3(&mut self, bid: BodyId, pose: Se3) -> bool {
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

    /// Generates `eBOM` or `mBOM` via `calibr_assembly::bom`, stores it, and opens `InspectorPanel::AssemblyBom`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if building the assembly scene or computing the BOM fails.
    pub fn open_assembly_bom(&mut self) -> Result<BomTable, AppError> {
        let bom = self.refresh_assembly_bom()?;
        self.inspector = InspectorPanel::AssemblyBom;
        self.bump_layout_revision();
        Ok(bom)
    }

    /// Recomputes `self.assembly_last_bom` for `self.assembly_bom_kind` via `generate_ebom`/`generate_mbom`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if building the assembly scene or generating the BOM fails.
    pub fn refresh_assembly_bom(&mut self) -> Result<BomTable, AppError> {
        let asm = self.build_assembly_scene_from_eval()?;
        let bom = match self.assembly_bom_kind {
            BomKind::Engineering => generate_ebom(&asm),
            BomKind::Manufacturing => generate_mbom(&asm),
        }
        .map_err(|e| AppError::Render(format!("BOM generation failed: {e}")))?;
        let summary = format!(
            "BOM: {} items · {:.3} kg",
            bom.lines.len(),
            bom.total_mass_kg
        );
        self.assembly_last_bom = Some(bom.clone());
        self.sketch_dof_label = summary.clone();
        self.toast = Some((false, summary));
        Ok(bom)
    }

    /// Runs interference check and opens `InspectorPanel::AssemblyInterference`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if building the assembly scene or running interference fails.
    pub fn open_assembly_interference(&mut self) -> Result<InterferenceReport, AppError> {
        let report = self.assembly_check_interference()?;
        self.inspector = InspectorPanel::AssemblyInterference;
        self.bump_layout_revision();
        Ok(report)
    }

    /// Runs exact B-Rep interference and clearance analysis via `calibr::assembly::check_interference_and_clearance`,
    /// populating `self.scene.overlays` with 3D diagnostic highlights for interferences and active mate conflicts.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if building the assembly scene or running interference fails.
    pub fn assembly_check_interference(&mut self) -> Result<InterferenceReport, AppError> {
        let asm = self.build_assembly_scene_from_eval()?;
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
        self.assembly_last_interference = Some(report.clone());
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
        let asm = self
            .build_assembly_scene_from_eval()
            .unwrap_or_else(|_| AssemblyScene::new());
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

    pub(crate) fn scene_body_centroid(&self, bid: BodyId) -> [f64; 3] {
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
