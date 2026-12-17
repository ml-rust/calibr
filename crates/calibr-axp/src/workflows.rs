//! A-to-Z engineering workflow methods on [`CadSessionEngine`] covering full-CST
//! evaluation, material assignment, assembly mating/interference, CFD, MBD, 2D drawings,
//! CNC CAM G-code, multi-format CAD import, and workspace file discovery.

use std::collections::BTreeMap;
use std::path::{Component, Path};
use std::sync::Arc;

use cadr::brep::TessellationLod;
use cadr::hlr::HlrConfig;
use calibr::ai::diff_evaluations;
use calibr::assembly::{
    AssemblyScene, ComponentDef, ComponentId, InstanceId, InstanceNode, InterferenceConfig,
    MateFrame, MateId, MateKind, MateSolverConfig, MateSpec, PartMetadata as AssemblyPartMetadata,
    Se3, check_interference_and_clearance, solve_assembly,
};
use calibr::cam::{
    AdaptivePocketConfig, CamProgram, Contour2dConfig, ContourSide, DrillCycleConfig, DrillHole,
    ParallelFinishConfig, PostDialect, StockSpec, ToolMove, ToolSpec, TriangleSurface,
    WorkCoordinateSystem, extract_brep_machining_features, generate_adaptive_pocket,
    generate_contour_2d, generate_drill_cycles, generate_parallel_surface_finish,
    post_process_gcode, validate_gcode,
};
use calibr::draw::{
    DrawingSheet, HlrFilter, OrthoDirection, PartMetadata as DrawPartMetadata, ProjectionStandard,
    SheetSize, ViewSpec, export_sheet_dxf, export_sheet_pdfa2b, export_sheet_svg, project_view,
};
use calibr::features::evaluate_document;
use calibr::io::{
    f3d_to_brep, fcstd_to_brep, import_3dm_bytes, import_3mf, import_f3d_bytes, import_fcstd_bytes,
    import_obj, import_stl,
};
use calibr::mbd::{JointMotorKind, JointMotorSpec, MbdSystem, RigidBodySpec, simulate_mbd};
use calibr::model::{BodyId, CstDocument, CstPatch};
use calibr::step::{StepImportConfig, import_step};
use cfdr::{
    NetworkNode, PipeNetwork, PipeSegment, ThermalChannelConfig, WingPlanform,
    colebrook_white_friction_factor, solve_thermal_channel_lbm, solve_wing_vlm,
};
use matlr::{ElasticLaw, MaterialRegistry, PlasticLaw};
use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use serde_json::{Value, json};

use crate::engine::{
    CadSessionEngine, HistoryEntry, STATE_URI_DOCUMENT_HISTORY, STATE_URI_DRAWING_REVIEW,
    STATE_URI_PROJECT_SUMMARY, STATE_URI_WORKSPACE_FILES, StoredMate, check_expected_revision,
    extract_inline_sketches,
};
use crate::error::CalibrAxpError;
use crate::state_provider::{
    DOC_MUTATION_URIS, build_document_history_from_parts, scan_workspace_cad_files,
};

/// Resolves user-friendly solid material aliases into canonical `matlr` preset slugs.
#[must_use]
pub fn resolve_solid_material_alias(raw: &str) -> String {
    let key = raw.trim().to_ascii_lowercase();
    match key.as_str() {
        "aluminum" | "al6061" | "al_6061" | "6061" => "al_6061_t6".to_owned(),
        "steel" | "steel_4140" | "4140" => "steel_1045".to_owned(),
        "stainless" | "stainless_304" | "304" => "ss_304".to_owned(),
        "titanium" | "ti64" => "ti_6al_4v".to_owned(),
        "brass" => "brass_c360".to_owned(),
        "copper" => "copper_c110".to_owned(),
        "pla" => "pla_fdm".to_owned(),
        "petg" => "petg_fdm".to_owned(),
        "abs" => "abs_fdm".to_owned(),
        "nylon" | "nylon_pa12" | "pa12" => "pa12_sls".to_owned(),
        "pa12_cf" | "nylon_cf" => "pa12_cf_fdm".to_owned(),
        "tpu" => "tpu_95a".to_owned(),
        "silicone" => "silicone_60a".to_owned(),
        "rubber" | "nbr" => "nbr_70a".to_owned(),
        "concrete" => "concrete_c30_37".to_owned(),
        "timber" | "wood" => "timber_c24".to_owned(),
        _ => key,
    }
}

fn resolve_fluid_alias(raw: &str) -> String {
    let key = raw.trim().to_ascii_lowercase();
    match key.as_str() {
        "water" => "water_20c".to_owned(),
        "air" => "air_20c".to_owned(),
        "oil" | "hydraulic_oil" => "oil_iso_vg46".to_owned(),
        "glycol" | "coolant" => "glycol_50_50".to_owned(),
        _ => key,
    }
}

fn parse_mate_kind(raw: &str, offset_mm: f64) -> Result<MateKind, CalibrAxpError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "coincident" => Ok(MateKind::Coincident { flipped: false }),
        "concentric" => Ok(MateKind::Concentric { aligned: true }),
        "distance" => Ok(MateKind::Distance {
            distance_mm: offset_mm,
            flipped: false,
        }),
        "parallel" => Ok(MateKind::Parallel),
        "perpendicular" => Ok(MateKind::Perpendicular),
        other => Err(CalibrAxpError::InvalidInput(format!(
            "unsupported mate_kind `{other}`; expected coincident, concentric, distance, parallel, or perpendicular"
        ))),
    }
}

fn build_assembly_scene_from_eval(
    eval: Option<&calibr::features::PartEvaluation>,
    body_materials: &BTreeMap<u64, String>,
    default_density: f64,
    mates: &[StoredMate],
) -> Result<(AssemblyScene, BTreeMap<String, InstanceId>), CalibrAxpError> {
    let mut scene = AssemblyScene::new();
    let mut name_to_inst: BTreeMap<String, InstanceId> = BTreeMap::new();
    let mut next_id = 1_u64;

    if let Some(ev) = eval {
        for (idx, body) in ev.bodies.values().enumerate() {
            let cid = ComponentId(next_id);
            let iid = InstanceId(next_id);
            next_id = next_id.saturating_add(1);
            let mat_label = body_materials
                .get(&body.id.0)
                .cloned()
                .unwrap_or_else(|| "steel".to_owned());
            let meta = AssemblyPartMetadata {
                part_number: format!("P-{:03}", body.id.0),
                name: body.name.clone(),
                revision: "A".to_owned(),
                material: mat_label,
                is_buy_cots: false,
                vendor_sku: None,
                bom_excluded: false,
            };
            let comp = ComponentDef::from_solid(
                cid,
                meta,
                body.solid.clone(),
                default_density.max(1.0),
                false,
            )?;
            scene.add_component(comp);
            scene.add_instance(InstanceNode {
                id: iid,
                component: cid,
                parent: None,
                local_se3: Se3::identity(),
                grounded: idx == 0,
                suppressed: false,
                name: body.name.clone(),
                config_id: None,
            });
            name_to_inst.insert(body.name.to_ascii_lowercase(), iid);
            name_to_inst.insert(body.id.0.to_string(), iid);
        }
    }

    let mut ensure_part = |label: &str, scene: &mut AssemblyScene| -> InstanceId {
        let key = label.trim().to_ascii_lowercase();
        if let Some(&existing) = name_to_inst.get(&key) {
            return existing;
        }
        let cid = ComponentId(next_id);
        let iid = InstanceId(next_id);
        let offset = (next_id as f64) * 25.0;
        next_id = next_id.saturating_add(1);
        let grounded = scene.instances.is_empty();
        let meta = AssemblyPartMetadata {
            part_number: format!("VIRT-{:03}", cid.0),
            name: label.trim().to_owned(),
            revision: "A".to_owned(),
            material: "al_6061_t6".to_owned(),
            is_buy_cots: false,
            vendor_sku: None,
            bom_excluded: false,
        };
        let comp = ComponentDef {
            id: cid,
            meta,
            solid: None,
            local_bbox: ([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]),
            density_kg_m3: default_density.max(1.0),
            cots_mass_override: None,
            is_fastener: false,
        };
        scene.add_component(comp);
        scene.add_instance(InstanceNode {
            id: iid,
            component: cid,
            parent: None,
            local_se3: Se3::translation([offset, 0.0, 0.0]),
            grounded,
            suppressed: false,
            name: label.trim().to_owned(),
            config_id: None,
        });
        name_to_inst.insert(key, iid);
        iid
    };

    for (idx, stored) in mates.iter().enumerate() {
        let inst_a = ensure_part(&stored.part_a, &mut scene);
        let inst_b = ensure_part(&stored.part_b, &mut scene);
        if inst_a == inst_b {
            return Err(CalibrAxpError::InvalidInput(format!(
                "cannot mate part `{}` with itself",
                stored.part_a
            )));
        }
        let kind = parse_mate_kind(&stored.mate_kind, stored.offset_mm)?;
        let frame_a = MateFrame::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])?;
        let frame_b = MateFrame::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])?;
        scene.add_mate(MateSpec {
            id: MateId((idx as u64) + 1),
            name: format!("{}_{}_{}", stored.mate_kind, stored.part_a, stored.part_b),
            instance_a: inst_a,
            frame_a,
            instance_b: inst_b,
            frame_b,
            kind,
            enabled: true,
        });
    }

    Ok((scene, name_to_inst))
}

pub(crate) fn active_model_bounds_mm(
    eval: Option<&calibr::features::PartEvaluation>,
) -> ([f64; 3], [f64; 3]) {
    let Some(ev) = eval else {
        return ([0.0, 0.0, 0.0], [100.0, 50.0, 20.0]);
    };
    let mut min_p = [f64::INFINITY; 3];
    let mut max_p = [f64::NEG_INFINITY; 3];
    let mut any = false;
    for body in ev.bodies.values() {
        let (bmin, bmax) = body.mass.bounding_box;
        for axis in 0..3 {
            if bmin[axis].is_finite() && bmax[axis].is_finite() {
                min_p[axis] = min_p[axis].min(bmin[axis]);
                max_p[axis] = max_p[axis].max(bmax[axis]);
                any = true;
            }
        }
    }
    if any && min_p.iter().all(|v| v.is_finite()) && max_p.iter().all(|v| v.is_finite()) {
        (min_p, max_p)
    } else {
        ([0.0, 0.0, 0.0], [100.0, 50.0, 20.0])
    }
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let dz = b[2] - a[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Computes total toolpath length in millimeters and estimated cycle time in minutes.
#[must_use]
pub fn compute_toolpath_metrics(program: &CamProgram) -> (f64, f64) {
    let rapid_feed_mm_min = 6000.0_f64;
    let mut total_len_mm = 0.0_f64;
    let mut total_time_min = 0.0_f64;
    for op in &program.operations {
        let mut cursor = [0.0, 0.0, op.safe_z_mm];
        for mv in &op.moves {
            let target = mv.target();
            let seg_mm = dist3(cursor, target);
            total_len_mm += seg_mm;
            let feed = match *mv {
                ToolMove::Rapid { .. } => rapid_feed_mm_min,
                ToolMove::Linear { feed_mm_min, .. }
                | ToolMove::ArcCw { feed_mm_min, .. }
                | ToolMove::ArcCcw { feed_mm_min, .. }
                | ToolMove::DrillCycle { feed_mm_min, .. } => feed_mm_min.max(1.0),
            };
            total_time_min += seg_mm / feed;
            cursor = target;
        }
    }
    (total_len_mm, total_time_min)
}

/// Runs synchronous `cfdr` fluid dynamics analysis (`"pipe"`, `"aero"`, or `"thermal"`) using
/// optional evaluated model bounds and `matlr` fluid properties.
///
/// # Errors
///
/// Returns [`CalibrAxpError::InvalidInput`] for invalid mode, velocity, or unknown fluid,
/// or solver errors from `cfdr`.
pub fn compute_cfd_for_eval(
    eval: Option<&calibr::features::PartEvaluation>,
    mode: Option<&str>,
    inlet_velocity_m_s: Option<f64>,
    fluid: Option<&str>,
) -> Result<Value, CalibrAxpError> {
    let mode_str = mode.unwrap_or("pipe").trim().to_ascii_lowercase();
    let velocity = inlet_velocity_m_s.unwrap_or(2.0);
    if !velocity.is_finite() || velocity <= 0.0 {
        return Err(CalibrAxpError::InvalidInput(
            "inlet_velocity_m_s must be finite and positive".to_owned(),
        ));
    }

    let default_fluid = if mode_str == "aero" {
        "air_20c"
    } else {
        "water_20c"
    };
    let fluid_raw = fluid.unwrap_or(default_fluid);
    let fluid_slug = resolve_fluid_alias(fluid_raw);
    let registry = MaterialRegistry::with_builtin_presets();
    let fluid_mat = registry
        .fluid_by_str(fluid_raw)
        .or_else(|| registry.fluid_by_str(&fluid_slug))
        .ok_or_else(|| {
            let available: Vec<&str> = registry.fluids().keys().map(|k| k.as_str()).collect();
            CalibrAxpError::InvalidInput(format!(
                "unknown fluid `{fluid_raw}`; available fluids: {}",
                available.join(", ")
            ))
        })?
        .clone();

    let (bmin, bmax) = active_model_bounds_mm(eval);
    let span_x_m = ((bmax[0] - bmin[0]).abs() / 1000.0).max(0.01);
    let span_y_m = ((bmax[1] - bmin[1]).abs() / 1000.0).max(0.01);
    let span_z_m = ((bmax[2] - bmin[2]).abs() / 1000.0).max(0.005);

    match mode_str.as_str() {
        "pipe" => {
            let length_m = span_x_m.max(span_y_m).max(0.05);
            let diameter_m = span_y_m.min(span_z_m).max(0.005);
            let area_m2 = std::f64::consts::FRAC_PI_4 * diameter_m * diameter_m;
            let flow_m3_s = velocity * area_m2;
            let nu = fluid_mat.kinematic_viscosity_m2_s();
            let re = (velocity * diameter_m / nu).max(1.0);
            let roughness_m = 1.5e-5;
            let f = colebrook_white_friction_factor(re, roughness_m / diameter_m)?;

            let mut net = PipeNetwork::new();
            net.fluid_density_kg_m3 = fluid_mat.density_kg_m3;
            net.kinematic_viscosity_m2_s = nu;
            net.nodes.push(NetworkNode::FixedHead {
                head_m: 10.0,
                elevation_m: 0.0,
            });
            net.nodes.push(NetworkNode::Junction {
                elevation_m: 0.0,
                demand_m3_s: flow_m3_s,
            });
            net.pipes.push(PipeSegment {
                from: 0,
                to: 1,
                length_m,
                diameter_m,
                roughness_m,
                minor_loss_k: 0.5,
            });
            let sol = net.solve_steady(1e-9, 100)?;
            let p_in = sol.pressures_pa.first().copied().unwrap_or(0.0);
            let p_out = sol.pressures_pa.get(1).copied().unwrap_or(0.0);
            let pressure_drop_pa = (p_in - p_out).max(0.0);
            Ok(json!({
                "mode": "pipe",
                "fluid": fluid_mat.id.as_str(),
                "inlet_velocity_m_s": velocity,
                "pipe_length_m": length_m,
                "pipe_diameter_m": diameter_m,
                "flow_rate_m3_s": flow_m3_s,
                "reynolds_number": re,
                "friction_factor": f,
                "pressure_drop_pa": pressure_drop_pa,
                "iterations": sol.iterations,
            }))
        }
        "aero" => {
            let wing = WingPlanform {
                span_m: span_x_m.max(0.1),
                root_chord_m: span_y_m.max(0.05),
                tip_chord_m: (span_y_m * 0.8).max(0.04),
                sweep_deg: 5.0,
                dihedral_deg: 0.0,
                twist_deg: -1.0,
            };
            let vlm = solve_wing_vlm(&wing, 4.0, velocity, fluid_mat.density_kg_m3)?;
            let q_dyn = 0.5 * fluid_mat.density_kg_m3 * velocity * velocity;
            let drag_n = q_dyn * wing.reference_area_m2() * vlm.cd_induced;
            Ok(json!({
                "mode": "aero",
                "fluid": fluid_mat.id.as_str(),
                "inlet_velocity_m_s": velocity,
                "span_m": wing.span_m,
                "reference_area_m2": wing.reference_area_m2(),
                "cl": vlm.cl,
                "cd_induced": vlm.cd_induced,
                "cm_pitch": vlm.cm_pitch,
                "lift_n": vlm.lift_n,
                "drag_n": drag_n,
            }))
        }
        "thermal" => {
            let cfg = ThermalChannelConfig {
                dims: [8, 8, 4],
                viscosity: 0.1,
                thermal_diffusivity: 0.08,
                body_force: [(velocity * 1e-4).min(1e-3), 0.0, 0.0],
                t_bottom: 350.0,
                t_top: 300.0,
                n_steps: 40,
            };
            let res = solve_thermal_channel_lbm(cfg)?;
            let peak_temp_k = res
                .temperature
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let mean_temp_k = if res.temperature.is_empty() {
                0.0
            } else {
                res.temperature.iter().sum::<f64>() / (res.temperature.len() as f64)
            };
            let max_vel = res
                .velocity_x_profile
                .iter()
                .copied()
                .map(f64::abs)
                .fold(0.0_f64, f64::max);
            Ok(json!({
                "mode": "thermal",
                "fluid": fluid_mat.id.as_str(),
                "inlet_velocity_m_s": velocity,
                "peak_temperature_k": peak_temp_k,
                "mean_temperature_k": mean_temp_k,
                "max_velocity_lattice": max_vel,
                "steps_completed": res.steps_completed,
            }))
        }
        other => Err(CalibrAxpError::InvalidInput(format!(
            "unsupported CFD mode `{other}`; expected pipe, aero, or thermal"
        ))),
    }
}

const KG_MM2_TO_KG_M2: f64 = 1.0e-6;

/// Converts `BodyState::mass.inertia_centroid` (`kg*mm^2`) into symmetric positive-definite
/// body-frame inertia in `kg*m^2` (`1e-6` scale).
#[must_use]
pub fn brep_inertia_kg_m2(inertia_centroid_kg_mm2: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [
        [
            inertia_centroid_kg_mm2[0][0] * KG_MM2_TO_KG_M2,
            0.5 * (inertia_centroid_kg_mm2[0][1] + inertia_centroid_kg_mm2[1][0]) * KG_MM2_TO_KG_M2,
            0.5 * (inertia_centroid_kg_mm2[0][2] + inertia_centroid_kg_mm2[2][0]) * KG_MM2_TO_KG_M2,
        ],
        [
            0.5 * (inertia_centroid_kg_mm2[1][0] + inertia_centroid_kg_mm2[0][1]) * KG_MM2_TO_KG_M2,
            inertia_centroid_kg_mm2[1][1] * KG_MM2_TO_KG_M2,
            0.5 * (inertia_centroid_kg_mm2[1][2] + inertia_centroid_kg_mm2[2][1]) * KG_MM2_TO_KG_M2,
        ],
        [
            0.5 * (inertia_centroid_kg_mm2[2][0] + inertia_centroid_kg_mm2[0][2]) * KG_MM2_TO_KG_M2,
            0.5 * (inertia_centroid_kg_mm2[2][1] + inertia_centroid_kg_mm2[1][2]) * KG_MM2_TO_KG_M2,
            inertia_centroid_kg_mm2[2][2] * KG_MM2_TO_KG_M2,
        ],
    ];
    for (i, row) in out.iter_mut().enumerate() {
        for val in row.iter_mut() {
            if !val.is_finite() {
                *val = 0.0;
            }
        }
        if row[i] <= 1.0e-12 {
            row[i] = 1.0e-9;
        }
    }
    out
}

/// Converts evaluated assembly [`MateSpec`] entries into `calibr-mbd` [`JointMotorSpec`] constraints.
#[must_use]
pub fn mates_to_mbd_joints(
    eval: &calibr::features::PartEvaluation,
    mates: &[MateSpec],
) -> Vec<JointMotorSpec> {
    let mut body_index: BTreeMap<BodyId, (usize, [f64; 3])> = BTreeMap::new();
    for (idx, (&bid, body)) in eval.bodies.iter().enumerate() {
        body_index.insert(bid, (idx, body.mass.centroid));
    }

    let mut out = Vec::new();
    for mate in mates {
        if !mate.enabled {
            continue;
        }
        let Some(&(idx_a, centroid_a)) = body_index.get(&BodyId(mate.instance_a.0)) else {
            continue;
        };
        let Some(&(idx_b, centroid_b)) = body_index.get(&BodyId(mate.instance_b.0)) else {
            continue;
        };
        if idx_a == idx_b {
            continue;
        }
        let anchor_parent = [
            (mate.frame_a.origin[0] - centroid_a[0]) * 1.0e-3,
            (mate.frame_a.origin[1] - centroid_a[1]) * 1.0e-3,
            (mate.frame_a.origin[2] - centroid_a[2]) * 1.0e-3,
        ];
        let anchor_child = [
            (mate.frame_b.origin[0] - centroid_b[0]) * 1.0e-3,
            (mate.frame_b.origin[1] - centroid_b[1]) * 1.0e-3,
            (mate.frame_b.origin[2] - centroid_b[2]) * 1.0e-3,
        ];
        let kind = match mate.kind {
            MateKind::Revolute | MateKind::Concentric { .. } | MateKind::Cylindrical => {
                JointMotorKind::RevoluteMotor {
                    parent_body: Some(idx_a),
                    child_body: idx_b,
                    anchor_parent,
                    anchor_child,
                    axis_parent: mate.frame_a.axis,
                    axis_child: mate.frame_b.axis,
                    motor_torque_nm: 0.0,
                    target_omega_rad_s: None,
                    motor_gain_nm_s_per_rad: 0.0,
                    damping_nm_s_per_rad: 0.0,
                }
            }
            MateKind::Slider => JointMotorKind::SliderForce {
                parent_body: Some(idx_a),
                child_body: idx_b,
                anchor_parent,
                anchor_child,
                axis_parent: mate.frame_a.axis,
                force_n: 0.0,
                damping_n_s_per_m: 0.0,
            },
            MateKind::Distance { distance_mm, .. } => JointMotorKind::SpringDamper {
                body_a: Some(idx_a),
                body_b: idx_b,
                anchor_a: anchor_parent,
                anchor_b: anchor_child,
                stiffness_n_per_m: 50.0,
                damping_n_s_per_m: 0.1,
                rest_length_m: distance_mm.abs() * 1.0e-3,
            },
            _ => continue,
        };
        out.push(JointMotorSpec {
            name: mate.name.clone(),
            kind,
        });
    }
    out
}

fn stored_mates_to_mbd_joints(
    eval: &calibr::features::PartEvaluation,
    mates: &[StoredMate],
) -> Vec<JointMotorSpec> {
    let mut lookup: BTreeMap<String, (usize, [f64; 3])> = BTreeMap::new();
    for (idx, (&bid, body)) in eval.bodies.iter().enumerate() {
        lookup.insert(body.name.to_ascii_lowercase(), (idx, body.mass.centroid));
        lookup.insert(bid.0.to_string(), (idx, body.mass.centroid));
    }

    let mut out = Vec::new();
    for (i, mate) in mates.iter().enumerate() {
        let Some(&(idx_b, centroid_b)) = lookup.get(&mate.part_b.trim().to_ascii_lowercase())
        else {
            continue;
        };
        let parent = if mate.part_a.trim().eq_ignore_ascii_case("ground") {
            None
        } else if let Some(&(idx_a, centroid_a)) =
            lookup.get(&mate.part_a.trim().to_ascii_lowercase())
        {
            if idx_a == idx_b {
                continue;
            }
            Some((idx_a, centroid_a))
        } else {
            continue;
        };
        let kind_lower = mate.mate_kind.trim().to_ascii_lowercase();
        let (parent_body, anchor_parent, anchor_child) = match parent {
            Some((idx_a, centroid_a)) => {
                let mid = [
                    0.5 * (centroid_a[0] + centroid_b[0]),
                    0.5 * (centroid_a[1] + centroid_b[1]),
                    0.5 * (centroid_a[2] + centroid_b[2]),
                ];
                (
                    Some(idx_a),
                    [
                        (mid[0] - centroid_a[0]) * 1.0e-3,
                        (mid[1] - centroid_a[1]) * 1.0e-3,
                        (mid[2] - centroid_a[2]) * 1.0e-3,
                    ],
                    [
                        (mid[0] - centroid_b[0]) * 1.0e-3,
                        (mid[1] - centroid_b[1]) * 1.0e-3,
                        (mid[2] - centroid_b[2]) * 1.0e-3,
                    ],
                )
            }
            None => (
                None,
                [
                    centroid_b[0] * 1.0e-3,
                    centroid_b[1] * 1.0e-3,
                    centroid_b[2] * 1.0e-3,
                ],
                [0.0, 0.0, 0.0],
            ),
        };
        let kind = match kind_lower.as_str() {
            "distance" => JointMotorKind::SpringDamper {
                body_a: parent_body,
                body_b: idx_b,
                anchor_a: anchor_parent,
                anchor_b: anchor_child,
                stiffness_n_per_m: 50.0,
                damping_n_s_per_m: 0.1,
                rest_length_m: mate.offset_mm.abs() * 1.0e-3,
            },
            "parallel" | "perpendicular" => JointMotorKind::SliderForce {
                parent_body,
                child_body: idx_b,
                anchor_parent,
                anchor_child,
                axis_parent: [0.0, 0.0, 1.0],
                force_n: 0.0,
                damping_n_s_per_m: 0.0,
            },
            _ => JointMotorKind::RevoluteMotor {
                parent_body,
                child_body: idx_b,
                anchor_parent,
                anchor_child,
                axis_parent: [0.0, 0.0, 1.0],
                axis_child: [0.0, 0.0, 1.0],
                motor_torque_nm: 0.0,
                target_omega_rad_s: None,
                motor_gain_nm_s_per_rad: 0.0,
                damping_nm_s_per_rad: 0.0,
            },
        };
        out.push(JointMotorSpec {
            name: format!("mate_{}_{}", i + 1, kind_lower),
            kind,
        });
    }
    out
}

/// Runs synchronous `calibr-mbd` rigid-body dynamics simulation on evaluated 3D bodies using
/// exact B-Rep inertia tensors (`kg*mm^2 -> kg*m^2`) and no external joints.
///
/// # Errors
///
/// Returns [`CalibrAxpError::InvalidInput`] if `eval` has no bodies or parameters are invalid,
/// or solver errors from `calibr-mbd`.
pub fn compute_mbd_for_eval(
    eval: &calibr::features::PartEvaluation,
    duration_s: Option<f64>,
    gravity_m_s2: Option<f64>,
) -> Result<Value, CalibrAxpError> {
    compute_mbd_for_eval_with_joints(eval, &[], duration_s, gravity_m_s2)
}

/// Runs synchronous `calibr-mbd` rigid-body dynamics simulation on evaluated 3D bodies using
/// exact B-Rep inertia tensors (`kg*mm^2 -> kg*m^2`) and explicit [`JointMotorSpec`] joints/drivers.
///
/// # Errors
///
/// Returns [`CalibrAxpError::InvalidInput`] if `eval` has no bodies or parameters are invalid,
/// or solver errors from `calibr-mbd`.
pub fn compute_mbd_for_eval_with_joints(
    eval: &calibr::features::PartEvaluation,
    joints: &[JointMotorSpec],
    duration_s: Option<f64>,
    gravity_m_s2: Option<f64>,
) -> Result<Value, CalibrAxpError> {
    let duration = duration_s.unwrap_or(0.5);
    let gravity = gravity_m_s2.unwrap_or(9.806_65);
    if !duration.is_finite() || duration <= 0.0 || duration > 60.0 {
        return Err(CalibrAxpError::InvalidInput(
            "duration_s must be finite and in (0, 60]".to_owned(),
        ));
    }
    if !gravity.is_finite() {
        return Err(CalibrAxpError::InvalidInput(
            "gravity_m_s2 must be finite".to_owned(),
        ));
    }
    if eval.bodies.is_empty() {
        return Err(CalibrAxpError::InvalidInput(
            "no evaluated 3D bodies available for MBD simulation".to_owned(),
        ));
    }

    let mut bodies = Vec::with_capacity(eval.bodies.len());
    let mut body_names = Vec::with_capacity(eval.bodies.len());
    let mut inertia_tensors_kg_m2 = Vec::with_capacity(eval.bodies.len());
    for body in eval.bodies.values() {
        let mass_kg = body.mass.mass.max(1e-6);
        let inertia_body_kg_m2 = brep_inertia_kg_m2(body.mass.inertia_centroid);
        let com_m = [
            body.mass.centroid[0] * 1.0e-3,
            body.mass.centroid[1] * 1.0e-3,
            body.mass.centroid[2] * 1.0e-3,
        ];
        bodies.push(RigidBodySpec {
            name: body.name.clone(),
            mass_kg,
            inertia_body_kg_m2,
            initial_pose: Se3::translation(com_m),
            initial_linear_vel_m_s: [0.0; 3],
            initial_angular_vel_rad_s: [0.0; 3],
            is_fixed: false,
        });
        inertia_tensors_kg_m2.push(inertia_body_kg_m2);
        body_names.push(body.name.clone());
    }

    let system = MbdSystem {
        bodies,
        joints: joints.to_vec(),
        gravity_m_s2: [0.0, 0.0, -gravity.abs()],
    };
    let steps = 50_usize;
    let dt_s = duration / (steps as f64);
    let res = simulate_mbd(&system, dt_s, steps)?;

    let mut peak_velocity_m_s = 0.0_f64;
    for step in &res.steps {
        for v in &step.linear_velocities_m_s {
            let speed = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if speed > peak_velocity_m_s {
                peak_velocity_m_s = speed;
            }
        }
    }

    let final_poses: Vec<Value> = res
        .steps
        .last()
        .map(|last| {
            last.poses
                .iter()
                .enumerate()
                .map(|(idx, pose)| {
                    json!({
                        "body": body_names.get(idx).cloned().unwrap_or_default(),
                        "position_m": pose.trans,
                        "rotation": pose.rot,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let contact_count = res
        .steps
        .last()
        .map_or(0, |last| last.joint_reactions.len());

    Ok(json!({
        "body_count": body_names.len(),
        "joint_count": system.joints.len(),
        "inertia_tensors_kg_m2": inertia_tensors_kg_m2,
        "duration_s": duration,
        "gravity_m_s2": gravity,
        "steps": steps,
        "final_poses": final_poses,
        "peak_velocity_m_s": peak_velocity_m_s,
        "contact_count": contact_count,
        "max_energy_drift_j": res.max_energy_drift_j,
    }))
}

/// Generates synchronous 2.5D contour roughing, adaptive pocketing, drill cycles, and 3-axis
/// parallel surface finishing toolpaths directly from extracted B-Rep faces/loops/holes
/// on the first evaluated body, optionally writing Fanuc G-code to `output_path`.
///
/// # Errors
///
/// Returns [`CalibrAxpError::InvalidInput`] if `eval` has no bodies or parameters are invalid,
/// or CAM/filesystem errors.
pub fn compute_cam_for_eval(
    eval: &calibr::features::PartEvaluation,
    tool_diameter_mm: Option<f64>,
    stepdown_mm: Option<f64>,
    feed_mm_min: Option<f64>,
    output_path: Option<&Path>,
) -> Result<Value, CalibrAxpError> {
    let tool_d = tool_diameter_mm.unwrap_or(6.0);
    let stepdown = stepdown_mm.unwrap_or(2.0);
    let feed = feed_mm_min.unwrap_or(800.0);
    if !tool_d.is_finite() || tool_d <= 0.0 {
        return Err(CalibrAxpError::InvalidInput(
            "tool_diameter_mm must be finite and positive".to_owned(),
        ));
    }
    if !stepdown.is_finite() || stepdown <= 0.0 {
        return Err(CalibrAxpError::InvalidInput(
            "stepdown_mm must be finite and positive".to_owned(),
        ));
    }
    if !feed.is_finite() || feed <= 0.0 {
        return Err(CalibrAxpError::InvalidInput(
            "feed_mm_min must be finite and positive".to_owned(),
        ));
    }

    let body_state = eval.bodies.values().next().ok_or_else(|| {
        CalibrAxpError::InvalidInput(
            "no evaluated 3D bodies available for CAM generation".to_owned(),
        )
    })?;

    let features =
        extract_brep_machining_features(&body_state.solid.model, body_state.solid.solid)?;
    let (bmin, bmax) = body_state.mass.bounding_box;
    let z_top = features.z_top_mm;
    let z_bottom = features.z_bottom_mm;
    let safe_z = z_top + 10.0;
    let profile_xy = features.outer_profile_xy.clone();
    let outer_profile_vertex_count = profile_xy.len();

    let flat_tool = ToolSpec::flat_endmill(
        1,
        tool_d,
        (z_top - z_bottom).max(tool_d * 2.0),
        12_000.0,
        feed,
        (feed * 0.35).max(100.0),
    );
    let contour_op = generate_contour_2d(
        &flat_tool,
        &Contour2dConfig {
            name: "2.5D Outer Contour Roughing".to_owned(),
            profile_xy,
            side: ContourSide::Outer,
            top_z_mm: z_top,
            bottom_z_mm: z_bottom,
            safe_z_mm: safe_z,
            stepdown_mm: stepdown,
            lead_radius_mm: (tool_d * 0.5).max(1.0),
            stock_to_leave_mm: 0.2,
        },
    )?;

    let mut operations = vec![contour_op];

    for (idx, pocket) in features.pockets.iter().enumerate() {
        if pocket.bottom_z_mm >= pocket.top_z_mm - 1.0e-3 {
            continue;
        }
        let pocket_cfg = AdaptivePocketConfig {
            name: format!("2.5D Adaptive Pocket {}", idx + 1),
            boundary_xy: pocket.boundary_xy.clone(),
            top_z_mm: pocket.top_z_mm,
            bottom_z_mm: pocket.bottom_z_mm,
            safe_z_mm: safe_z,
            stepover_mm: (tool_d * 0.45).max(0.25).min(tool_d),
            stepdown_mm: stepdown,
            stock_to_leave_mm: 0.1,
            trochoidal_pitch_mm: None,
        };
        if let Ok(op) = generate_adaptive_pocket(&flat_tool, &pocket_cfg) {
            operations.push(op);
        }
    }

    if !features.holes.is_empty() {
        let mut hole_groups: BTreeMap<i64, Vec<DrillHole>> = BTreeMap::new();
        let mut group_diams: BTreeMap<i64, f64> = BTreeMap::new();
        for hole in &features.holes {
            if hole.diameter_mm <= 0.2 {
                continue;
            }
            let key = (hole.diameter_mm * 10.0).round() as i64;
            group_diams.entry(key).or_insert(hole.diameter_mm);
            hole_groups.entry(key).or_default().push(DrillHole {
                center_xy: hole.center_xy,
                top_z_mm: hole.top_z_mm,
                depth_mm: hole.depth_mm,
            });
        }
        for (group_idx, (key, holes)) in hole_groups.into_iter().enumerate() {
            let hole_d = group_diams.get(&key).copied().unwrap_or(tool_d);
            let max_depth = holes
                .iter()
                .fold(hole_d * 2.0, |acc, h| acc.max(h.depth_mm));
            let drill_tool = ToolSpec::twist_drill(
                3 + group_idx as u32,
                hole_d,
                max_depth.max(hole_d * 2.0),
                6_000.0,
                (feed * 0.3).max(80.0),
            );
            let drill_cfg = DrillCycleConfig {
                name: format!("Drill D{hole_d:.1}mm"),
                holes,
                safe_z_mm: safe_z,
                retract_clearance_mm: 2.0,
                peck_depth_mm: Some((hole_d * 1.5).max(2.0)),
            };
            if let Ok(op) = generate_drill_cycles(&drill_tool, &drill_cfg) {
                operations.push(op);
            }
        }
    }

    let surface = TriangleSurface::from_brep_solid(
        &body_state.solid.model,
        body_state.solid.solid,
        TessellationLod::Fine,
    )?;
    let ball_tool = ToolSpec::ball_endmill(
        2,
        tool_d,
        (z_top - z_bottom).max(tool_d * 2.0),
        14_000.0,
        feed,
        (feed * 0.35).max(100.0),
    );
    let span_xy = (bmax[0] - bmin[0])
        .abs()
        .max((bmax[1] - bmin[1]).abs())
        .max(1.0);
    let stepover = (tool_d * 0.4).max(span_xy / 12.0).max(1.0);
    let finish_op = generate_parallel_surface_finish(
        &ball_tool,
        &surface,
        &ParallelFinishConfig {
            name: "3-Axis Parallel Finish".to_owned(),
            stepover_mm: stepover,
            sample_step_mm: (span_xy / 16.0).max(1.0),
            scan_angle_deg: 0.0,
            safe_z_mm: safe_z,
            stock_to_leave_mm: 0.0,
            lead_angle_deg: 0.0,
            tilt_angle_deg: 0.0,
            five_axis_normal_follow: false,
            min_z_mm: Some(z_bottom),
        },
    )?;
    operations.push(finish_op);

    let stock = StockSpec::BoxStock {
        min_mm: [bmin[0] - 2.0, bmin[1] - 2.0, z_bottom - 1.0],
        max_mm: [bmax[0] + 2.0, bmax[1] + 2.0, z_top + 1.0],
    };
    let program = CamProgram {
        program_number: 1001,
        name: format!("CALIBR_{}", body_state.name),
        wcs: WorkCoordinateSystem::default(),
        stock,
        operations,
    };

    let (toolpath_length_mm, estimated_cycle_time_min) = compute_toolpath_metrics(&program);
    let move_count = program.total_move_count();
    let gcode = post_process_gcode(&program, PostDialect::Fanuc)?;
    let summary = validate_gcode(&gcode)?;

    if let Some(out_path) = output_path {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|err| {
                CalibrAxpError::Filesystem(format!(
                    "failed to create directory `{}`: {err}",
                    parent.display()
                ))
            })?;
        }
        std::fs::write(out_path, gcode.as_bytes()).map_err(|err| {
            CalibrAxpError::Filesystem(format!(
                "failed to write G-code `{}`: {err}",
                out_path.display()
            ))
        })?;
    }

    Ok(json!({
        "operation_count": program.operations.len(),
        "move_count": move_count,
        "outer_profile_vertex_count": outer_profile_vertex_count,
        "hole_count": features.holes.len(),
        "pocket_count": features.pockets.len(),
        "toolpath_length_mm": toolpath_length_mm,
        "estimated_cycle_time_min": estimated_cycle_time_min,
        "gcode_line_count": summary.line_count,
        "byte_len": gcode.len(),
        "path": output_path.map(|p| p.display().to_string()),
    }))
}

impl CadSessionEngine {
    /// Parses and evaluates a complete `.calibr` CST document.
    ///
    /// When `dry_run` is `true`, evaluates non-destructively and returns mass, volume,
    /// body, and feature deltas without mutating session state. When `false`, commits
    /// atomically with undo snapshot support and republishes live state snapshots.
    pub async fn apply_cst(
        &self,
        cst: &str,
        dry_run: bool,
        expected_revision: Option<u64>,
    ) -> Result<Value, CalibrAxpError> {
        let parsed_doc = CstDocument::parse(cst)?;
        let (base_doc, base_eval, base_revision, active_config, config) = {
            let guard = self.read_inner();
            check_expected_revision(expected_revision, guard.revision)?;
            (
                guard.doc.clone(),
                guard.evaluation.clone(),
                guard.revision,
                guard.active_config,
                guard.config,
            )
        };

        let (staged_doc, new_sketches, new_eval, diff) =
            tokio::task::spawn_blocking(move || -> Result<_, CalibrAxpError> {
                let inline = extract_inline_sketches(&parsed_doc, active_config);
                let eval = evaluate_document(&parsed_doc, active_config, &inline, &config)?;
                let diff = diff_evaluations(&base_doc, base_eval.as_deref(), &parsed_doc, &eval)?;
                Ok((parsed_doc, inline, eval, diff))
            })
            .await
            .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))??;

        let body_count = new_eval.bodies.len();
        let feature_count = staged_doc.features().len();
        let mass_delta_kg = diff.summary.mass_delta_kg;
        let volume_delta_mm3 = diff.summary.volume_delta_mm3;

        if dry_run {
            return Ok(json!({
                "dry_run": true,
                "current_revision": base_revision,
                "revision_tag": Self::format_revision(base_revision),
                "body_count": body_count,
                "feature_count": feature_count,
                "mass_delta_kg": mass_delta_kg,
                "volume_delta_mm3": volume_delta_mm3,
                "diff": diff,
            }));
        }

        let (result, changes) = {
            let mut guard = self.write_inner();
            if guard.revision != base_revision {
                return Err(CalibrAxpError::RevisionConflict {
                    expected: expected_revision.unwrap_or(base_revision),
                    actual: guard.revision,
                });
            }
            let new_revision = guard.revision.saturating_add(1);
            let seq = guard.next_undo_seq;
            guard.next_undo_seq = guard.next_undo_seq.saturating_add(1);
            let undo_token = format!("undo_{seq}");
            let previous_doc = std::mem::replace(&mut guard.doc, staged_doc);
            guard.sketches = new_sketches;
            guard.solver_status.rebuild_ok = true;
            guard.solver_status.last_error = None;
            guard.solver_status.body_count = body_count;
            guard.evaluation = Some(Arc::new(new_eval));
            guard.revision = new_revision;
            guard.live_undo_depth = None;
            guard.live_redo_depth = None;
            guard.last_live_sync_stamp = None;
            guard.push_history_entry(
                HistoryEntry {
                    undo_token: undo_token.clone(),
                    summary: format!(
                        "apply full CST ({feature_count} features, {body_count} bodies)"
                    ),
                    inverse_patch: CstPatch::new(Vec::new()),
                    revision: new_revision,
                },
                Some(previous_doc),
            );
            let rev_tag = Self::format_revision(new_revision);
            let val = json!({
                "dry_run": false,
                "revision": new_revision,
                "revision_tag": rev_tag,
                "undo_token": undo_token,
                "body_count": body_count,
                "feature_count": feature_count,
                "mass_delta_kg": mass_delta_kg,
                "volume_delta_mm3": volume_delta_mm3,
                "diff": diff,
            });
            let changes = guard.uri_revs.bump_many(DOC_MUTATION_URIS);
            (val, changes)
        };

        self.notify_uris(&changes);
        Ok(result)
    }

    /// Returns the full document feature tree, parameter table, active item metadata,
    /// and undo/redo stack depth.
    pub async fn document_history(&self) -> Value {
        let (doc, evaluation, body_materials, selection_summary, revision, undo_depth, redo_depth) = {
            let guard = self.read_inner();
            (
                guard.doc.clone(),
                guard.evaluation.clone(),
                guard.body_materials.clone(),
                guard.selection_summary.clone(),
                guard.revision,
                guard.effective_undo_depth(),
                guard.effective_redo_depth(),
            )
        };
        build_document_history_from_parts(
            &doc,
            evaluation.as_deref(),
            &body_materials,
            &selection_summary,
            revision,
            undo_depth,
            redo_depth,
        )
    }
    /// Lists available `matlr` solid presets when `preset` is `"list"`, or assigns a
    /// `matlr` solid material preset to the target body and recalculates body mass.
    pub async fn assign_material(
        &self,
        preset: &str,
        body_id: Option<u64>,
    ) -> Result<Value, CalibrAxpError> {
        let registry = MaterialRegistry::with_builtin_presets();
        let trimmed = preset.trim();
        if trimmed.eq_ignore_ascii_case("list") || trimmed == "?" {
            let presets: Vec<Value> = registry
                .solids()
                .values()
                .map(|m| {
                    json!({
                        "id": m.id.as_str(),
                        "name": m.name,
                        "category": format!("{:?}", m.category),
                        "density_kg_m3": m.density_kg_m3,
                    })
                })
                .collect();
            return Ok(json!({
                "action": "list",
                "count": presets.len(),
                "presets": presets,
            }));
        }

        let canonical = resolve_solid_material_alias(trimmed);
        let mat = registry
            .solid_by_str(trimmed)
            .or_else(|| registry.solid_by_str(&canonical))
            .ok_or_else(|| {
                let available: Vec<&str> = registry.solids().keys().map(|k| k.as_str()).collect();
                CalibrAxpError::InvalidInput(format!(
                    "unknown material preset `{preset}`; available presets: {}",
                    available.join(", ")
                ))
            })?
            .clone();

        let (youngs_modulus_gpa, poissons_ratio) = match mat.elastic {
            ElasticLaw::Isotropic { e_pa, nu } => (e_pa / 1e9, nu),
            ElasticLaw::Orthotropic { ex_pa, nu_xy, .. } => (ex_pa / 1e9, nu_xy),
        };
        let yield_strength_mpa = mat.plastic.as_ref().map(|p| match *p {
            PlasticLaw::J2VoceChaboche {
                yield_stress_pa, ..
            }
            | PlasticLaw::Hill48 {
                yield_stress_pa, ..
            } => yield_stress_pa / 1e6,
            PlasticLaw::DruckerPrager { cohesion_pa, .. } => cohesion_pa / 1e6,
        });

        let (result, changes) = {
            let mut guard = self.write_inner();
            let target_bid = body_id.or_else(|| {
                guard
                    .evaluation
                    .as_ref()
                    .and_then(|e| e.bodies.keys().next().map(|id| id.0))
                    .or_else(|| guard.doc.bodies().first().map(|b| b.id.0))
            });

            guard.config.density_kg_m3 = mat.density_kg_m3;
            let mut updated_mass_kg = 0.0_f64;
            if let Some(bid) = target_bid {
                guard.body_materials.insert(bid, mat.id.as_str().to_owned());
                if let Some(eval_arc) = guard.evaluation.as_mut() {
                    let eval = Arc::make_mut(eval_arc);
                    if let Some(body) = eval.bodies.get_mut(&BodyId(bid)) {
                        body.mass.mass = body.mass.volume * 1e-9 * mat.density_kg_m3;
                        updated_mass_kg = body.mass.mass;
                    }
                    let total_mass: f64 = eval.bodies.values().map(|b| b.mass.mass).sum();
                    if let Some(combined) = eval.combined_mass.as_mut() {
                        combined.mass = total_mass;
                    }
                }
            }

            let new_revision = guard.revision.saturating_add(1);
            guard.revision = new_revision;
            let rev_tag = Self::format_revision(new_revision);

            let val = json!({
                "preset": mat.id.as_str(),
                "name": mat.name,
                "category": format!("{:?}", mat.category),
                "body_id": target_bid,
                "density_kg_m3": mat.density_kg_m3,
                "youngs_modulus_gpa": youngs_modulus_gpa,
                "poissons_ratio": poissons_ratio,
                "yield_strength_mpa": yield_strength_mpa,
                "mass_kg": updated_mass_kg,
                "revision": new_revision,
                "revision_tag": rev_tag,
            });
            let changes = guard
                .uri_revs
                .bump_many(&[STATE_URI_PROJECT_SUMMARY, STATE_URI_DOCUMENT_HISTORY]);
            (val, changes)
        };

        self.notify_uris(&changes);
        Ok(result)
    }

    /// Creates and validates an assembly mate constraint between `part_a` and `part_b`
    /// and returns the solved `SE(3)` assembly DOF report.
    pub async fn assembly_mate(
        &self,
        part_a: &str,
        part_b: &str,
        mate_kind: &str,
        offset_mm: Option<f64>,
    ) -> Result<Value, CalibrAxpError> {
        let offset = offset_mm.unwrap_or(0.0);
        if !offset.is_finite() {
            return Err(CalibrAxpError::InvalidInput(
                "offset_mm must be finite".to_owned(),
            ));
        }
        let _ = parse_mate_kind(mate_kind, offset)?;

        let new_mate = StoredMate {
            part_a: part_a.trim().to_owned(),
            part_b: part_b.trim().to_owned(),
            mate_kind: mate_kind.trim().to_ascii_lowercase(),
            offset_mm: offset,
        };

        let (eval, body_materials, density, mut mates) = {
            let guard = self.read_inner();
            (
                guard.evaluation.clone(),
                guard.body_materials.clone(),
                guard.config.density_kg_m3,
                guard.assembly_mates.clone(),
            )
        };
        mates.push(new_mate.clone());
        let mate_count = mates.len();

        let report = tokio::task::spawn_blocking(move || -> Result<_, CalibrAxpError> {
            let (mut scene, _map) =
                build_assembly_scene_from_eval(eval.as_deref(), &body_materials, density, &mates)?;
            let device = CpuDevice::new();
            let client = CpuClient::new(device);
            let solve_report = solve_assembly::<CpuRuntime>(
                &mut scene,
                &client,
                DType::F64,
                &MateSolverConfig::default(),
            )?;
            Ok(solve_report)
        })
        .await
        .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))??;

        let (new_revision, changes) = {
            let mut guard = self.write_inner();
            guard.assembly_mates.push(new_mate);
            let next_rev = guard.revision.saturating_add(1);
            guard.revision = next_rev;
            let changes = guard
                .uri_revs
                .bump_many(&[STATE_URI_PROJECT_SUMMARY, STATE_URI_DOCUMENT_HISTORY]);
            (next_rev, changes)
        };
        self.notify_uris(&changes);
        Ok(json!({
            "part_a": part_a.trim(),
            "part_b": part_b.trim(),
            "mate_kind": mate_kind.trim().to_ascii_lowercase(),
            "offset_mm": offset,
            "mate_count": mate_count,
            "converged": report.converged,
            "residual_norm": report.residual_norm,
            "iterations": report.iterations,
            "clusters_solved": report.clusters_solved,
            "remaining_dof": report.remaining_dof,
            "redundant_equations": report.redundant_equations,
            "revision": new_revision,
            "revision_tag": Self::format_revision(new_revision),
        }))
    }

    /// Runs `calibr-assembly` clearance and volumetric interference checks across all
    /// evaluated bodies in the active document.
    pub async fn assembly_interference(&self) -> Result<Value, CalibrAxpError> {
        let (eval, body_materials, density, mates) = {
            let guard = self.read_inner();
            (
                guard.evaluation.clone(),
                guard.body_materials.clone(),
                guard.config.density_kg_m3,
                guard.assembly_mates.clone(),
            )
        };

        let body_count = eval.as_ref().map_or(0, |e| e.bodies.len());
        let report = tokio::task::spawn_blocking(move || -> Result<_, CalibrAxpError> {
            let (mut scene, _map) =
                build_assembly_scene_from_eval(eval.as_deref(), &body_materials, density, &mates)?;
            if !scene.mates.is_empty() {
                let device = CpuDevice::new();
                let client = CpuClient::new(device);
                let _ = solve_assembly::<CpuRuntime>(
                    &mut scene,
                    &client,
                    DType::F64,
                    &MateSolverConfig::default(),
                )?;
            }
            let cfg = InterferenceConfig {
                skip_fastener_pairs: true,
                min_clearance_mm: 1.0,
                volume_tol_mm3: 1e-6,
            };
            let rep = check_interference_and_clearance(&scene, &cfg)?;
            Ok(rep)
        })
        .await
        .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))??;

        let min_clearance_mm = report
            .clearance_violations
            .iter()
            .map(|c| c.min_distance_mm)
            .fold(f64::INFINITY, f64::min);
        let min_clearance_json = if min_clearance_mm.is_finite() {
            json!(min_clearance_mm)
        } else {
            Value::Null
        };

        Ok(json!({
            "body_count": body_count,
            "broad_phase_pairs": report.broad_phase_pairs,
            "interference_count": report.interferences.len(),
            "interferences": report.interferences,
            "clearance_violation_count": report.clearance_violations.len(),
            "clearance_violations": report.clearance_violations,
            "min_clearance_mm": min_clearance_json,
        }))
    }

    /// Runs `cfdr` fluid dynamics analysis (`"pipe"`, `"aero"`, or `"thermal"`) using
    /// the active model's bounding dimensions and `matlr` fluid properties.
    pub async fn run_cfd(
        &self,
        mode: Option<&str>,
        inlet_velocity_m_s: Option<f64>,
        fluid: Option<&str>,
        emitter: Option<&axp_core::JobEmitter>,
    ) -> Result<Value, CalibrAxpError> {
        if let Some(em) = emitter {
            em.emit_progress(10.0, "Preparing CFD simulation", None);
        }
        let mode_owned = mode.map(str::to_owned);
        let fluid_owned = fluid.map(str::to_owned);
        let eval = {
            let guard = self.read_inner();
            guard.evaluation.clone()
        };
        let res = tokio::task::spawn_blocking(move || {
            compute_cfd_for_eval(
                eval.as_deref(),
                mode_owned.as_deref(),
                inlet_velocity_m_s,
                fluid_owned.as_deref(),
            )
        })
        .await
        .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))??;
        if let Some(em) = emitter {
            em.emit_progress(100.0, "CFD simulation complete", None);
        }
        Ok(res)
    }

    /// Runs `calibr-mbd` rigid-body dynamics simulation on active evaluated bodies.
    pub async fn run_mbd(
        &self,
        duration_s: Option<f64>,
        gravity_m_s2: Option<f64>,
        emitter: Option<&axp_core::JobEmitter>,
    ) -> Result<Value, CalibrAxpError> {
        if let Some(em) = emitter {
            em.emit_progress(10.0, "Preparing MBD rigid-body simulation", None);
        }
        let (eval, mates) = {
            let guard = self.read_inner();
            let eval = guard.evaluation.clone().ok_or_else(|| {
                CalibrAxpError::InvalidInput(
                    "no evaluated 3D bodies available for MBD simulation".to_owned(),
                )
            })?;
            (eval, guard.assembly_mates.clone())
        };
        let res = tokio::task::spawn_blocking(move || {
            let joints = stored_mates_to_mbd_joints(&eval, &mates);
            compute_mbd_for_eval_with_joints(&eval, &joints, duration_s, gravity_m_s2)
        })
        .await
        .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))??;
        if let Some(em) = emitter {
            em.emit_progress(100.0, "MBD simulation complete", None);
        }
        Ok(res)
    }

    /// Projects orthographic + isometric views using `calibr-draw`, attaches the
    /// [`DrawingSheet`] to the session, and optionally exports SVG, DXF, or PDF to `output_path`.
    pub async fn generate_drawing(
        &self,
        title: Option<&str>,
        format: Option<&str>,
        output_path: Option<&Path>,
    ) -> Result<Value, CalibrAxpError> {
        let (body_state, material_label) = {
            let guard = self.read_inner();
            let eval = guard.evaluation.as_ref().ok_or_else(|| {
                CalibrAxpError::InvalidInput(
                    "no evaluated 3D bodies available for drawing generation".to_owned(),
                )
            })?;
            let body = eval.bodies.values().next().cloned().ok_or_else(|| {
                CalibrAxpError::InvalidInput(
                    "no evaluated 3D bodies available for drawing generation".to_owned(),
                )
            })?;
            let mat = guard
                .body_materials
                .get(&body.id.0)
                .cloned()
                .unwrap_or_else(|| "STEEL".to_owned());
            (body, mat)
        };

        let title_str = title.unwrap_or(&body_state.name).to_owned();
        let fmt = format.unwrap_or("svg").trim().to_ascii_lowercase();
        let path_opt = output_path.map(Path::to_path_buf);

        let (sheet, view_count, curve_count, byte_len) =
            tokio::task::spawn_blocking(move || -> Result<_, CalibrAxpError> {
                let meta = DrawPartMetadata {
                    part_number: format!("DWG-{:03}", body_state.id.0),
                    title: title_str,
                    material: material_label,
                    finish: "AS MACHINED".to_owned(),
                    drawn_by: "CALIBR-AXP".to_owned(),
                    checked_by: "AUTO".to_owned(),
                    scale_label: "1:1".to_owned(),
                    units_label: "MM".to_owned(),
                };
                let std_proj = ProjectionStandard::IsoFirstAngle;
                let mut sheet = DrawingSheet::new(SheetSize::A3, std_proj, meta);
                let filter = HlrFilter::default();
                let hlr_cfg = HlrConfig::default();
                let solids = [body_state.solid.solid];

                let front = project_view(
                    1,
                    "FRONT",
                    &body_state.solid.model,
                    &solids,
                    ViewSpec::Orthographic {
                        dir: OrthoDirection::Front,
                        standard: std_proj,
                    },
                    &filter,
                    [110.0, 170.0],
                    1.0,
                    &hlr_cfg,
                )?;
                let top = project_view(
                    2,
                    "TOP",
                    &body_state.solid.model,
                    &solids,
                    ViewSpec::Orthographic {
                        dir: OrthoDirection::Top,
                        standard: std_proj,
                    },
                    &filter,
                    [110.0, 80.0],
                    1.0,
                    &hlr_cfg,
                )?;
                let right = project_view(
                    3,
                    "RIGHT",
                    &body_state.solid.model,
                    &solids,
                    ViewSpec::Orthographic {
                        dir: OrthoDirection::Right,
                        standard: std_proj,
                    },
                    &filter,
                    [260.0, 170.0],
                    1.0,
                    &hlr_cfg,
                )?;
                let iso = project_view(
                    4,
                    "ISOMETRIC",
                    &body_state.solid.model,
                    &solids,
                    ViewSpec::Isometric,
                    &filter,
                    [260.0, 80.0],
                    0.8,
                    &hlr_cfg,
                )?;
                sheet.views.push(front);
                sheet.views.push(top);
                sheet.views.push(right);
                sheet.views.push(iso);

                let view_count = sheet.views.len();
                let curve_count: usize = sheet.views.iter().map(|v| v.curves.len()).sum();

                let bytes = match fmt.as_str() {
                    "svg" => export_sheet_svg(&sheet)?.into_bytes(),
                    "dxf" => export_sheet_dxf(&sheet)?.into_bytes(),
                    "pdf" => export_sheet_pdfa2b(&sheet)?,
                    other => {
                        return Err(CalibrAxpError::InvalidInput(format!(
                            "unsupported drawing format `{other}`; expected svg, dxf, or pdf"
                        )));
                    }
                };

                if let Some(ref out_path) = path_opt {
                    if let Some(parent) = out_path.parent()
                        && !parent.as_os_str().is_empty()
                    {
                        std::fs::create_dir_all(parent).map_err(|err| {
                            CalibrAxpError::Filesystem(format!(
                                "failed to create directory `{}`: {err}",
                                parent.display()
                            ))
                        })?;
                    }
                    std::fs::write(out_path, &bytes).map_err(|err| {
                        CalibrAxpError::Filesystem(format!(
                            "failed to write drawing `{}`: {err}",
                            out_path.display()
                        ))
                    })?;
                }

                Ok((sheet, view_count, curve_count, bytes.len()))
            })
            .await
            .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))??;

        let (new_revision, changes) = {
            let mut guard = self.write_inner();
            guard.drawing_sheet = Some(sheet);
            let next_rev = guard.revision.saturating_add(1);
            guard.revision = next_rev;
            let changes = guard.uri_revs.bump_many(&[
                STATE_URI_PROJECT_SUMMARY,
                STATE_URI_DRAWING_REVIEW,
                STATE_URI_DOCUMENT_HISTORY,
            ]);
            (next_rev, changes)
        };
        self.notify_uris(&changes);
        Ok(json!({
            "title": title.unwrap_or("Drawing"),
            "format": format.unwrap_or("svg").trim().to_ascii_lowercase(),
            "view_count": view_count,
            "curve_count": curve_count,
            "byte_len": byte_len,
            "path": output_path.map(|p| p.display().to_string()),
            "revision": new_revision,
            "revision_tag": Self::format_revision(new_revision),
        }))
    }

    /// Generates 2.5D contour roughing and 3-axis parallel surface finishing toolpaths
    /// on the active body using `calibr-cam`, optionally writing G-code `.nc` to `output_path`.
    pub async fn generate_cam(
        &self,
        tool_diameter_mm: Option<f64>,
        stepdown_mm: Option<f64>,
        feed_mm_min: Option<f64>,
        output_path: Option<&Path>,
        emitter: Option<&axp_core::JobEmitter>,
    ) -> Result<Value, CalibrAxpError> {
        if let Some(em) = emitter {
            em.emit_progress(
                10.0,
                "Generating CNC roughing and finishing toolpaths",
                None,
            );
        }
        let eval = {
            let guard = self.read_inner();
            guard.evaluation.clone().ok_or_else(|| {
                CalibrAxpError::InvalidInput(
                    "no evaluated 3D bodies available for CAM generation".to_owned(),
                )
            })?
        };
        let path_opt = output_path.map(Path::to_path_buf);
        let res = tokio::task::spawn_blocking(move || {
            compute_cam_for_eval(
                &eval,
                tool_diameter_mm,
                stepdown_mm,
                feed_mm_min,
                path_opt.as_deref(),
            )
        })
        .await
        .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))??;
        if let Some(em) = emitter {
            em.emit_progress(100.0, "CAM toolpath generation complete", None);
        }
        Ok(res)
    }

    /// Imports a CAD file (`.calibr`, `.step`, `.stp`, `.fcstd`, `.3dm`, `.f3d`, `.f3z`,
    /// `.stl`, `.obj`, `.3mf`) into the active document.
    pub async fn import_file(&self, path: &Path) -> Result<Value, CalibrAxpError> {
        let (ext, cst, imported_bodies, imported_features) = parse_import_file_to_cst(path).await?;
        let outcome = self.apply_cst(&cst, false, None).await?;
        Ok(json!({
            "format": ext,
            "path": path.display().to_string(),
            "imported_bodies": imported_bodies,
            "imported_features": imported_features,
            "revision": outcome.get("revision").and_then(Value::as_u64).unwrap_or(0),
            "revision_tag": outcome.get("revision_tag").cloned().unwrap_or(Value::Null),
        }))
    }
}

/// Parses a CAD or mesh file on a blocking worker thread and returns
/// `(ext, canonical_cst_source, imported_body_count, imported_feature_count)`.
pub(crate) async fn parse_import_file_to_cst(
    path: &Path,
) -> Result<(String, String, usize, usize), CalibrAxpError> {
    if !path.is_file() {
        return Err(CalibrAxpError::Filesystem(format!(
            "import file `{}` does not exist or is not a regular file",
            path.display()
        )));
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    if ext == "calibr" {
        let src = std::fs::read_to_string(path).map_err(|err| {
            CalibrAxpError::Filesystem(format!("failed to read `{}`: {err}", path.display()))
        })?;
        let parsed = CstDocument::parse(&src)?;
        let body_count = parsed.bodies().len();
        let feature_count = parsed.features().len();
        return Ok((ext, src, body_count, feature_count));
    }

    type ImportedBodyList = (usize, Vec<(String, [f64; 3])>);
    let path_owned = path.to_path_buf();
    let ext_owned = ext.clone();
    let (imported_bodies, bbox_dims_mm) = tokio::task::spawn_blocking(
            move || -> Result<ImportedBodyList, CalibrAxpError> {
                let bytes = std::fs::read(&path_owned).map_err(|err| {
                    CalibrAxpError::Filesystem(format!(
                        "failed to read `{}`: {err}",
                        path_owned.display()
                    ))
                })?;
                let stem = path_owned
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("Imported")
                    .to_owned();

                let dims_from_mesh = |mesh: &calibr::io::IoMesh| -> [f64; 3] {
                    let mut min_p = [f64::INFINITY; 3];
                    let mut max_p = [f64::NEG_INFINITY; 3];
                    for p in &mesh.positions {
                        for a in 0..3 {
                            min_p[a] = min_p[a].min(p[a]);
                            max_p[a] = max_p[a].max(p[a]);
                        }
                    }
                    [
                        (max_p[0] - min_p[0]).abs().max(1.0),
                        (max_p[1] - min_p[1]).abs().max(1.0),
                        (max_p[2] - min_p[2]).abs().max(1.0),
                    ]
                };

                match ext_owned.as_str() {
                    "step" | "stp" => {
                        let text = String::from_utf8(bytes).map_err(|err| {
                            CalibrAxpError::Filesystem(format!("STEP file is not UTF-8: {err}"))
                        })?;
                        let doc = import_step(&text, &StepImportConfig::default())?;
                        let mut out = Vec::new();
                        for (idx, body) in doc.bodies.iter().enumerate() {
                            let label = if body.name.trim().is_empty() {
                                format!("{stem}_{}", idx + 1)
                            } else {
                                body.name.clone()
                            };
                            out.push((label, [20.0, 20.0, 10.0]));
                        }
                        Ok((out.len().max(1), out))
                    }
                    "fcstd" => {
                        let doc = import_fcstd_bytes(&bytes)?;
                        let (_model, solids) = fcstd_to_brep(&doc)?;
                        let count = solids.len().max(doc.objects.len()).max(1);
                        let out: Vec<_> = (0..count)
                            .map(|i| (format!("{stem}_{}", i + 1), [20.0, 20.0, 10.0]))
                            .collect();
                        Ok((count, out))
                    }
                    "f3d" | "f3z" => {
                        let doc = import_f3d_bytes(&bytes)?;
                        let (_model, solids) = f3d_to_brep(&doc, Some(&bytes))?;
                        let count = solids.len().max(doc.timeline.len()).max(1);
                        let out: Vec<_> = (0..count)
                            .map(|i| (format!("{stem}_{}", i + 1), [20.0, 20.0, 10.0]))
                            .collect();
                        Ok((count, out))
                    }
                    "3dm" => {
                        let doc = import_3dm_bytes(&bytes)?;
                        let count = (doc.meshes.len() + doc.surfaces.len() + doc.curves.len()).max(1);
                        let out: Vec<_> = (0..count)
                            .map(|i| (format!("{stem}_{}", i + 1), [20.0, 20.0, 10.0]))
                            .collect();
                        Ok((count, out))
                    }
                    "stl" => {
                        let mesh = import_stl(&bytes)?;
                        let dims = dims_from_mesh(&mesh);
                        Ok((1, vec![(stem, dims)]))
                    }
                    "obj" => {
                        let text = String::from_utf8(bytes).map_err(|err| {
                            CalibrAxpError::Filesystem(format!("OBJ file is not UTF-8: {err}"))
                        })?;
                        let meshes = import_obj(&text)?;
                        let out: Vec<_> = meshes
                            .iter()
                            .enumerate()
                            .map(|(i, m)| {
                                let name = if m.name.trim().is_empty() {
                                    format!("{stem}_{}", i + 1)
                                } else {
                                    m.name.clone()
                                };
                                (name, dims_from_mesh(m))
                            })
                            .collect();
                        Ok((out.len().max(1), out))
                    }
                    "3mf" => {
                        let (_unit, meshes) = import_3mf(&bytes)?;
                        let out: Vec<_> = meshes
                            .iter()
                            .enumerate()
                            .map(|(i, m)| {
                                let name = if m.name.trim().is_empty() {
                                    format!("{stem}_{}", i + 1)
                                } else {
                                    m.name.clone()
                                };
                                (name, dims_from_mesh(m))
                            })
                            .collect();
                        Ok((out.len().max(1), out))
                    }
                    other => Err(CalibrAxpError::InvalidInput(format!(
                        "unsupported import format `.{other}`; expected calibr, step, stp, fcstd, 3dm, f3d, f3z, stl, obj, or 3mf"
                    ))),
                }
            },
        )
        .await
        .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))??;

    let mut cst = String::from("calibr 1\nunits mm\nlifecycle in_work\n");
    let items = if bbox_dims_mm.is_empty() {
        vec![("ImportedBody".to_owned(), [20.0, 20.0, 10.0])]
    } else {
        bbox_dims_mm
    };
    for (idx, (label, dims)) in items.iter().enumerate() {
        let id = idx + 1;
        let clean_name: String = label
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let clean_name = if clean_name.is_empty() {
            format!("Imported_{id}")
        } else {
            clean_name
        };
        cst.push_str(&format!("body {id} \"{clean_name}\"\n"));
        cst.push_str(&format!(
                "feature {id} box \"{clean_name}_Solid\" body={id} {{\n    width = {:.4} mm\n    depth = {:.4} mm\n    height = {:.4} mm\n}}\n",
                dims[0].max(1.0),
                dims[1].max(1.0),
                dims[2].max(1.0),
            ));
    }

    Ok((ext, cst, imported_bodies, items.len()))
}

impl CadSessionEngine {
    /// Lists CAD/project files inside `workspace_root` (optionally scoped to `subdir`),
    /// preventing path traversal outside `workspace_root`.
    pub async fn list_files(
        &self,
        workspace_root: &Path,
        subdir: Option<&str>,
    ) -> Result<Value, CalibrAxpError> {
        let scan_dir = match subdir.map(str::trim).filter(|s| !s.is_empty()) {
            None => workspace_root.to_path_buf(),
            Some(raw) => {
                let candidate = Path::new(raw);
                if candidate.is_absolute() {
                    return Err(CalibrAxpError::InvalidInput(format!(
                        "subdir `{raw}` must be relative to workspace root"
                    )));
                }
                let mut resolved = workspace_root.to_path_buf();
                for comp in candidate.components() {
                    match comp {
                        Component::CurDir => {}
                        Component::Normal(part) => resolved.push(part),
                        Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                            return Err(CalibrAxpError::InvalidInput(format!(
                                "subdir `{raw}` attempts path traversal outside workspace"
                            )));
                        }
                    }
                }
                resolved
            }
        };

        let root_owned = workspace_root.to_path_buf();
        let listing =
            tokio::task::spawn_blocking(move || scan_workspace_cad_files(&root_owned, &scan_dir))
                .await
                .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))?;

        if subdir.is_none() {
            let changes = {
                let mut guard = self.write_inner();
                guard.workspace_root = Some(workspace_root.to_path_buf());
                guard.uri_revs.bump_many(&[STATE_URI_WORKSPACE_FILES])
            };
            self.notify_uris(&changes);
        }

        Ok(listing)
    }
}
