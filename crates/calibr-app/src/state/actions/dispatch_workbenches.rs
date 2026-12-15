//! Domain and workbench [`StudioAction`] handlers on [`StudioState`].

use calibr::ai::{
    DEFAULT_OPTIMIZE_MAX_ITERATIONS, DEFAULT_OPTIMIZE_MIN_FOS, MAX_OPTIMIZE_ITERATIONS,
    MIN_OPTIMIZE_ITERATIONS, OptimizeGoal,
};
use calibr::assembly::JointId;
use calibr::draw::{export_sheet_dxf, export_sheet_pdfa2b, export_sheet_svg};
use calibr::model::BodyId;
use calibr::sim::ElementOrder;
use calibr::view::FeaPlotMode;
use calibr_axp::ActorKind;
use serde_json::{Value, json};

use super::super::{
    InspectorPanel, OptimizeSimOverrides, SimBodyMaterial, SimStudyKind, StudioState, WorkspaceMode,
};
use super::helpers::{parse_ergo_posture, parse_render_quality_preset};
use crate::document::build_hlr_drawing_sheet_from_eval;
use crate::error::AppError;
use crate::render_studio::execute_path_trace_render;
use crate::study::execute_design_study;

impl StudioState {
    pub(super) fn action_sim_apply_material(
        &mut self,
        slug: &str,
    ) -> Result<(String, Value), AppError> {
        let out = {
            let first_body = self
                .bodies
                .iter()
                .find(|b| !self.hole_bodies.contains(&b.id) && !b.is_open_surface)
                .map(|b| BodyId(b.id))
                .or_else(|| {
                    self.last_eval
                        .as_ref()
                        .and_then(|e| e.bodies.keys().next().copied())
                });
            let target_body = self.sim_setup.material_modal_target_body;
            if !self
                .sim_setup
                .apply_matlr_preset_for_body(target_body, first_body, slug)
            {
                return Err(AppError::Render(format!(
                    "unknown matlr material preset '{slug}'"
                )));
            }
            let applied = target_body.map_or_else(
                || SimBodyMaterial::from_setup_default(&self.sim_setup),
                |bid| self.sim_setup.effective_material_for_body(bid),
            );
            self.sim_setup.material_modal_target_body = None;
            self.material_library_modal.open = false;
            self.text_input_focused = false;
            self.bump_sketch_revision();
            self.toast = Some((false, format!("Material: {}", applied.material_name)));
            (
                format!("Applied FEA material preset '{}'", applied.material_name),
                json!({
                    "material_id": applied.material_id,
                    "material_name": applied.material_name,
                    "youngs_modulus_mpa": applied.youngs_modulus_mpa,
                    "poissons_ratio": applied.poissons_ratio,
                    "yield_mpa": applied.yield_strength_mpa,
                    "body_id": target_body.map(|b| b.0),
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_sim_generate_mesh(&mut self) -> Result<(String, Value), AppError> {
        let out = {
            let (nodes, elements) = self.sim_generate_mesh()?;
            (
                format!("Generated FEA mesh ({nodes} nodes, {elements} elements)"),
                json!({
                    "nodes": nodes,
                    "elements": elements,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_sim_run_fea(&mut self) -> Result<(String, Value), AppError> {
        let out = {
            let von_mises_mpa = self.run_live_fea()?;
            (
                format!("FEA solve complete (max von Mises {von_mises_mpa:.2} MPa)"),
                json!({
                    "von_mises_mpa": von_mises_mpa,
                    "min_fos": self.sim_setup.min_fos,
                    "buckling_load_factor": self.sim_setup.buckling_load_factor,
                    "modal_frequency_count": self.sim_setup.modal_frequencies_hz.len(),
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_design_study_refresh(&mut self) -> Result<(String, Value), AppError> {
        let out = {
            self.refresh_design_study_variables();
            let var_names: Vec<&str> = self
                .design_study
                .variables
                .iter()
                .map(|v| v.name.as_str())
                .collect();
            (
                format!(
                    "Refreshed {} design study variable(s)",
                    self.design_study.variables.len()
                ),
                json!({
                    "variable_count": self.design_study.variables.len(),
                    "variables": var_names,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_design_study_run(&mut self) -> Result<(String, Value), AppError> {
        let out = {
            if self.design_study.variables.is_empty() {
                self.refresh_design_study_variables();
            }
            let (input, stamp) = self
                .prepare_design_study_input_stamped(None)
                .map_err(AppError::Render)?;
            let result = match execute_design_study(input) {
                Ok(res) => res,
                Err(err) => {
                    let _ = self.fail_design_study_if_active(stamp, &err);
                    return Err(AppError::Render(err));
                }
            };
            let eval_count = result.total_evaluations;
            let pareto_count = result.pareto_front.len();
            let infeasible_count = result.infeasible_geometry_count;
            self.apply_design_study_result(result);
            (
                format!("Design study complete ({eval_count} evals, {pareto_count} Pareto)"),
                json!({
                    "eval_count": eval_count,
                    "pareto_count": pareto_count,
                    "infeasible_count": infeasible_count,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_design_study_cancel(&mut self) -> Result<(String, Value), AppError> {
        let out = {
            self.cancel_design_study();
            (
                "Cancelled design study".to_owned(),
                json!({
                    "running": self.design_study.running,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_ergo_recompute(&mut self) -> Result<(String, Value), AppError> {
        let out = {
            self.ergo.enabled = true;
            self.recompute_ergonomics();
            let (rula_score, reba_score, ergo_risk_level, reach_ok) =
                if let Some(report) = self.ergo.report {
                    (
                        Some(report.rula.grand_score),
                        Some(report.reba.grand_score),
                        format!("{:?}", report.reba.risk_level),
                        report.reach.target_in_secondary,
                    )
                } else {
                    (None, None, "None".to_owned(), false)
                };
            (
                format!("Recomputed ergonomics (risk {ergo_risk_level})"),
                json!({
                    "enabled": self.ergo.enabled,
                    "posture": format!("{:?}", self.ergo.posture),
                    "rula_score": rula_score,
                    "reba_score": reba_score,
                    "ergo_risk_level": ergo_risk_level,
                    "within_secondary_reach": reach_ok,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_ergo_set_posture(
        &mut self,
        posture: &str,
    ) -> Result<(String, Value), AppError> {
        let out = {
            let mode = parse_ergo_posture(posture)?;
            self.ergo.posture = mode;
            self.ergo.enabled = true;
            self.recompute_ergonomics();
            let ergo_risk_level = self
                .ergo
                .report
                .map(|r| format!("{:?}", r.reba.risk_level))
                .unwrap_or_else(|| "None".to_owned());
            (
                format!("Set ergonomic posture to {mode:?}"),
                json!({
                    "posture": format!("{mode:?}"),
                    "ergo_risk_level": ergo_risk_level,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_print_preflight_recompute(&mut self) -> Result<(String, Value), AppError> {
        let out = {
            self.recompute_print_preflight();
            let (ready_to_print, body_count, overhang_triangles, floating_bodies) =
                if let Some(report) = &self.print_preflight.report {
                    let overhangs: usize = report
                        .bodies
                        .iter()
                        .map(|b| b.overhang_triangle_count)
                        .sum();
                    let floating = report
                        .bodies
                        .iter()
                        .filter(|b| b.floating_above_bed)
                        .count();
                    (
                        report.ready_to_print,
                        report.bodies.len(),
                        overhangs,
                        floating,
                    )
                } else {
                    (false, 0, 0, 0)
                };
            (
                format!("Print pre-flight complete ({body_count} bodies, ready={ready_to_print})"),
                json!({
                    "ready_to_print": ready_to_print,
                    "body_count": body_count,
                    "overhang_triangles": overhang_triangles,
                    "floating_bodies": floating_bodies,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_print_preflight_clear_highlights(
        &mut self,
    ) -> Result<(String, Value), AppError> {
        let out = {
            self.clear_print_preflight_highlights();
            (
                "Cleared print pre-flight highlights".to_owned(),
                json!({
                    "overlay_count": self.scene.overlays.len(),
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_render_studio_set_quality(
        &mut self,
        preset: &str,
    ) -> Result<(String, Value), AppError> {
        let out = {
            let parsed = parse_render_quality_preset(preset)?;
            if self.render_studio.running {
                return Err(AppError::Render(
                    "cannot change render quality while a render job is running".to_owned(),
                ));
            }
            self.render_studio.preset = parsed;
            self.render_studio.target_samples = parsed.target_samples();
            let (w, h) = parsed.dimensions();
            (
                format!("Set Render Studio quality to {}", parsed.label()),
                json!({
                    "preset": parsed.label(),
                    "render_size": [w, h],
                    "target_samples": parsed.target_samples(),
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_render_studio_run(
        &mut self,
        output_path: Option<&str>,
        actor: ActorKind,
    ) -> Result<(String, Value), AppError> {
        let out = {
            let confined_output = match output_path {
                Some(raw) => Some(
                    self.confine_external_output_path(raw, actor)?
                        .display()
                        .to_string(),
                ),
                None => None,
            };
            let (input, stamp) = self
                .prepare_render_job_input_stamped(confined_output)
                .map_err(AppError::Render)?;
            let output = match execute_path_trace_render(input) {
                Ok(out) => out,
                Err(err) => {
                    let _ = self.fail_render_job_if_active(stamp, &err);
                    return Err(AppError::Render(err));
                }
            };
            let width = output.width;
            let height = output.height;
            let samples_completed = output.samples_completed;
            let saved_path = output.output_path.clone();
            self.apply_render_job_output(output);
            (
                format!("Rendered {width}x{height} ({samples_completed} spp)"),
                json!({
                    "render_size": [width, height],
                    "samples_completed": samples_completed,
                    "output_path": saved_path,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_render_studio_cancel(&mut self) -> Result<(String, Value), AppError> {
        let out = {
            self.cancel_render_job();
            (
                "Cancelled Render Studio job".to_owned(),
                json!({
                    "running": self.render_studio.running,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_doc_save(
        &mut self,
        path: &str,
        actor: ActorKind,
    ) -> Result<(String, Value), AppError> {
        let out = {
            let resolved = self.confine_workspace_write_path(path, actor)?;
            let is_calibr = resolved
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("calibr"));
            if !is_calibr {
                return Err(AppError::Cli(format!(
                    "doc_save requires a .calibr file extension, got '{}'",
                    resolved.display()
                )));
            }
            if let Some(parent) = resolved.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let bytes_written = self.save_document(&resolved)?;
            let rev = self.geometry_revision;
            (
                format!("Saved {} ({bytes_written} B)", resolved.display()),
                json!({
                    "path": resolved.display().to_string(),
                    "bytes_written": bytes_written,
                    "revision": rev,
                    "revision_tag": format!("rev-{rev}"),
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_doc_open(
        &mut self,
        path: &str,
        actor: ActorKind,
    ) -> Result<(String, Value), AppError> {
        let out = {
            let resolved = self.confine_workspace_read_path(path, actor)?;
            if !resolved.is_file() {
                return Err(AppError::Cli(format!(
                    "document path is not an existing file: '{}'",
                    resolved.display()
                )));
            }
            let ext = resolved
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase)
                .unwrap_or_default();
            let supported = matches!(
                ext.as_str(),
                "calibr"
                    | "step"
                    | "stp"
                    | "igs"
                    | "iges"
                    | "stl"
                    | "3mf"
                    | "obj"
                    | "fcstd"
                    | "f3d"
                    | "f3z"
                    | "3dm"
                    | "svg"
                    | "dxf"
                    | "glb"
                    | "gltf"
            );
            if !supported {
                return Err(AppError::Cli(format!(
                    "unsupported CAD file extension '.{ext}' for '{}'",
                    resolved.display()
                )));
            }
            self.open_file(&resolved)?;
            let rev = self.geometry_revision;
            (
                format!("Opened {}", resolved.display()),
                json!({
                    "path": resolved.display().to_string(),
                    "body_count": self.scene.bodies.len(),
                    "feature_count": self.features.len(),
                    "revision": rev,
                    "revision_tag": format!("rev-{rev}"),
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_select_body(
        &mut self,
        body_id: u64,
        append: bool,
    ) -> Result<(String, Value), AppError> {
        let out = {
            self.select_body(body_id, append)?;
            let bodies: Vec<u64> = self
                .scene
                .selection
                .selected_bodies
                .iter()
                .map(|b| b.0)
                .collect();
            (
                format!("Selected {}", self.selection_label),
                json!({
                    "body_id": body_id,
                    "append": append,
                    "selected_bodies": bodies,
                    "selection_label": self.selection_label,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_select_face(
        &mut self,
        body_id: u64,
        face_index: u32,
        append: bool,
    ) -> Result<(String, Value), AppError> {
        let out = {
            self.select_face(body_id, face_index, append)?;
            let faces: Vec<[u64; 2]> = self
                .scene
                .selection
                .selected_faces
                .iter()
                .map(|&(bid, fid)| [bid.0, u64::from(fid.index())])
                .collect();
            (
                format!("Selected {}", self.selection_label),
                json!({
                    "body_id": body_id,
                    "face_index": face_index,
                    "append": append,
                    "selected_faces": faces,
                    "selection_label": self.selection_label,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_select_edge(
        &mut self,
        body_id: u64,
        edge_index: u32,
        append: bool,
    ) -> Result<(String, Value), AppError> {
        let out = {
            self.select_edge(body_id, edge_index, append)?;
            let edges: Vec<[u64; 2]> = self
                .scene
                .selection
                .selected_edges
                .iter()
                .map(|&(bid, eid)| [bid.0, u64::from(eid.index())])
                .collect();
            (
                format!("Selected {}", self.selection_label),
                json!({
                    "body_id": body_id,
                    "edge_index": edge_index,
                    "append": append,
                    "selected_edges": edges,
                    "selection_label": self.selection_label,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_clear_selection(&mut self) -> Result<(String, Value), AppError> {
        let out = {
            self.clear_selection();
            (
                "Cleared selection".to_owned(),
                json!({
                    "selection_label": self.selection_label,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_sim_set_fixed_support(
        &mut self,
        face_set: Option<&str>,
        body_id: Option<u64>,
        face_index: Option<u32>,
    ) -> Result<(String, Value), AppError> {
        let out = {
            let body_face = match (body_id, face_index) {
                (Some(b), Some(f)) => Some((b, f)),
                (None, None) => None,
                _ => {
                    return Err(AppError::Cli(
                        "sim_set_fixed_support requires both body_id and face_index".to_owned(),
                    ));
                }
            };
            self.sim_set_fixed_support(face_set, body_face)?;
            (
                format!("Assigned fixed support: {}", self.sim_setup.fixed_set),
                json!({
                    "fixed_set": self.sim_setup.fixed_set,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_sim_set_load(
        &mut self,
        force_n: Option<[f64; 3]>,
        face_set: Option<&str>,
        body_id: Option<u64>,
        face_index: Option<u32>,
    ) -> Result<(String, Value), AppError> {
        let out = {
            let body_face = match (body_id, face_index) {
                (Some(b), Some(f)) => Some((b, f)),
                (None, None) => None,
                _ => {
                    return Err(AppError::Cli(
                        "sim_set_load requires both body_id and face_index".to_owned(),
                    ));
                }
            };
            self.sim_set_load(force_n, face_set, body_face)?;
            (
                format!(
                    "Assigned load {:?} N on {}",
                    self.sim_setup.load_force_n, self.sim_setup.load_set
                ),
                json!({
                    "load_set": self.sim_setup.load_set,
                    "load_force_n": self.sim_setup.load_force_n,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_sketch_start(
        &mut self,
        plane: Option<&str>,
        offset_mm: Option<f64>,
        body_id: Option<u64>,
        face_index: Option<u32>,
    ) -> Result<(String, Value), AppError> {
        let out = {
            let body_face = match (body_id, face_index) {
                (Some(b), Some(f)) => Some((b, f)),
                (None, None) => None,
                _ => {
                    return Err(AppError::Cli(
                        "sketch_start requires both body_id and face_index".to_owned(),
                    ));
                }
            };
            self.sketch_start_with_offset(plane, offset_mm, body_face)?;
            let (seg_count, con_count, dof_label) = self.active_sketch.as_ref().map_or(
                (0, 0, self.sketch_dof_label.clone()),
                |(sk, _)| {
                    (
                        sk.segments.len(),
                        sk.constraints.len(),
                        self.sketch_dof_label.clone(),
                    )
                },
            );
            (
                "Started 2D sketch".to_owned(),
                json!({
                    "workspace": self.workspace.label(),
                    "plane": plane,
                    "segment_count": seg_count,
                    "constraint_count": con_count,
                    "dof": dof_label,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_sketch_add_constraint(
        &mut self,
        kind: &str,
        segment_a: Option<u32>,
        segment_b: Option<u32>,
        point_a: Option<&calibr_axp::SketchPointRef>,
        point_b: Option<&calibr_axp::SketchPointRef>,
        value_mm: Option<f64>,
    ) -> Result<(String, Value), AppError> {
        let out = {
            let con_count = self.sketch_add_constraint_spec(
                kind, segment_a, segment_b, point_a, point_b, value_mm,
            )?;
            let seg_count = self
                .active_sketch
                .as_ref()
                .map_or(0, |(sk, _)| sk.segments.len());
            (
                format!("Added {kind} sketch constraint"),
                json!({
                    "kind": kind,
                    "segment_count": seg_count,
                    "constraint_count": con_count,
                    "dof": self.sketch_dof_label,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_sketch_trim(
        &mut self,
        segment_id: u32,
        pick: [f64; 2],
    ) -> Result<(String, Value), AppError> {
        let out = {
            self.sketch_trim_at(segment_id, pick)?;
            let seg_count = self
                .active_sketch
                .as_ref()
                .map_or(0, |(sk, _)| sk.segments.len());
            (
                format!("Trimmed sketch segment #{segment_id}"),
                json!({
                    "segment_id": segment_id,
                    "segment_count": seg_count,
                    "dof": self.sketch_dof_label,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_sketch_offset(
        &mut self,
        segment_ids: &[u32],
        distance_mm: f64,
    ) -> Result<(String, Value), AppError> {
        let out = {
            let added = self.sketch_offset_segments(segment_ids, distance_mm)?;
            let seg_count = self
                .active_sketch
                .as_ref()
                .map_or(0, |(sk, _)| sk.segments.len());
            (
                format!("Offset {added} sketch segments by {distance_mm:.1} mm"),
                json!({
                    "added_count": added,
                    "segment_count": seg_count,
                    "dof": self.sketch_dof_label,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_sketch_fillet(
        &mut self,
        seg_a: u32,
        seg_b: u32,
        radius_mm: f64,
    ) -> Result<(String, Value), AppError> {
        let out = {
            self.sketch_fillet_corner(seg_a, seg_b, radius_mm)?;
            let seg_count = self
                .active_sketch
                .as_ref()
                .map_or(0, |(sk, _)| sk.segments.len());
            (
                format!("Filleted sketch corner R{radius_mm:.1} mm"),
                json!({
                    "segment_count": seg_count,
                    "dof": self.sketch_dof_label,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_sketch_region_boolean(
        &mut self,
        op: &str,
    ) -> Result<(String, Value), AppError> {
        let out = {
            let boundary_segs = self.sketch_region_boolean_op(op)?;
            let seg_count = self
                .active_sketch
                .as_ref()
                .map_or(0, |(sk, _)| sk.segments.len());
            (
                format!("Applied sketch region boolean `{op}` ({boundary_segs} segs)"),
                json!({
                    "op": op,
                    "boundary_segments": boundary_segs,
                    "segment_count": seg_count,
                    "dof": self.sketch_dof_label,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_sketch_finish(
        &mut self,
        discard: bool,
    ) -> Result<(String, Value), AppError> {
        let out = {
            let profile_count = self.sketch_finish(discard)?;
            (
                if discard {
                    "Discarded active sketch".to_owned()
                } else {
                    format!("Finished sketch ({profile_count} profiles staged)")
                },
                json!({
                    "discarded": discard,
                    "profile_count": profile_count,
                    "workspace": self.workspace.label(),
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_assembly_insert(&mut self) -> Result<(String, Value), AppError> {
        let out = {
            let fid = self.assembly_insert_part()?;
            (
                format!("Inserted assembly component (feature #{})", fid.0),
                json!({
                    "feature_id": fid.0,
                    "body_count": self.bodies.len(),
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_assembly_add_mate(
        &mut self,
        part_a: Option<&str>,
        part_b: Option<&str>,
        mate_kind: Option<&str>,
        offset_mm: Option<f64>,
    ) -> Result<(String, Value), AppError> {
        let out = {
            let data = self.assembly_add_mate_between(part_a, part_b, mate_kind, offset_mm)?;
            (
                format!(
                    "Solved assembly mate ({})",
                    mate_kind.unwrap_or("coincident")
                ),
                data,
            )
        };
        Ok(out)
    }

    pub(super) fn action_assembly_check_interference(
        &mut self,
    ) -> Result<(String, Value), AppError> {
        let out = {
            let report = self.assembly_check_interference()?;
            (
                format!(
                    "Checked assembly interference ({} hits, {} clearance violations)",
                    report.interferences.len(),
                    report.clearance_violations.len()
                ),
                json!({
                    "interference_count": report.interferences.len(),
                    "clearance_violation_count": report.clearance_violations.len(),
                    "broad_phase_pairs": report.broad_phase_pairs,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_assembly_step_joint(
        &mut self,
        joint_id: u64,
        target_value: f64,
    ) -> Result<(String, Value), AppError> {
        let out = {
            self.step_kinematic_joint(JointId(joint_id), target_value)?;
            (
                format!("Stepped joint {joint_id} to {target_value:.3}"),
                json!({
                    "joint_id": joint_id,
                    "target_value": target_value,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_drawing_generate(
        &mut self,
        include_section: bool,
        include_dims: Option<bool>,
        show_title_block: Option<bool>,
        export_format: Option<&str>,
        export_path: Option<&str>,
        actor: ActorKind,
    ) -> Result<(String, Value), AppError> {
        let out = {
            let prev_workspace = self.workspace;
            let view_count = self.rebuild_drawing_sheet(
                include_section,
                include_dims.unwrap_or(true),
                show_title_block.unwrap_or(true),
            )?;
            if prev_workspace != WorkspaceMode::Drawing {
                self.set_workspace(WorkspaceMode::Drawing);
                self.toast = Some((
                    false,
                    format!("Projected {view_count} live HLR drawing views"),
                ));
            }
            let mut out_data = json!({
                "view_count": view_count,
                "workspace": self.workspace.label(),
            });
            if let Some(raw_path) = export_path {
                let out_path = self.confine_external_output_path(raw_path, actor)?;
                let fmt = export_format
                    .unwrap_or_else(|| {
                        out_path
                            .extension()
                            .and_then(|e| e.to_str())
                            .unwrap_or("svg")
                    })
                    .trim()
                    .to_ascii_lowercase();
                let sheet = if let Some(active_cfg) = self.paper_sheets.get(self.active_sheet_index)
                {
                    if let Some(ref resolved) = active_cfg.resolved_sheet {
                        resolved.clone()
                    } else {
                        crate::document::build_hlr_drawing_sheet_configured(
                            self.last_eval.as_deref(),
                            &self.assembly_components,
                            &self.assembly_instance_transforms,
                            active_cfg,
                            &self.doc_title,
                        )?
                    }
                } else {
                    let eval = self.last_eval.as_ref().ok_or_else(|| {
                        AppError::Render("no evaluated solid for drawing export".to_owned())
                    })?;
                    build_hlr_drawing_sheet_from_eval(eval, &self.doc_title)?
                };
                let bytes = match fmt.as_str() {
                    "svg" => export_sheet_svg(&sheet)
                        .map(String::into_bytes)
                        .map_err(|err| AppError::Render(err.to_string()))?,
                    "dxf" => export_sheet_dxf(&sheet)
                        .map(String::into_bytes)
                        .map_err(|err| AppError::Render(err.to_string()))?,
                    "pdf" | "pdf/a-2b" | "pdfa" | "pdfa2b" | "pdf-a-2b" => {
                        export_sheet_pdfa2b(&sheet)
                            .map_err(|err| AppError::Render(err.to_string()))?
                    }
                    other => {
                        return Err(AppError::Cli(format!(
                            "unsupported drawing export_format `{other}` (expected svg, dxf, pdf, or pdf/a-2b)"
                        )));
                    }
                };
                if let Some(parent) = out_path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent).map_err(|err| {
                        AppError::Render(format!(
                            "failed to create drawing export directory `{}`: {err}",
                            parent.display()
                        ))
                    })?;
                }
                std::fs::write(&out_path, &bytes).map_err(|err| {
                    AppError::Render(format!(
                        "failed to write drawing `{}`: {err}",
                        out_path.display()
                    ))
                })?;
                out_data["format"] = json!(fmt);
                out_data["byte_len"] = json!(bytes.len());
                out_data["path"] = json!(out_path.display().to_string());
            }
            (
                format!("Generated 2D drawing ({view_count} views)"),
                out_data,
            )
        };
        Ok(out)
    }

    pub(super) fn action_cam_generate(
        &mut self,
        tool_diameter_mm: Option<f64>,
        stepdown_mm: Option<f64>,
        feed_mm_min: Option<f64>,
        output_path: Option<&str>,
        actor: ActorKind,
    ) -> Result<(String, Value), AppError> {
        let out = {
            if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
                let _ = self.evaluate_and_sync_scene()?;
            }
            let confined = match output_path {
                Some(raw) => Some(self.confine_external_output_path(raw, actor)?),
                None => None,
            };
            let eval = self.last_eval.as_deref().ok_or_else(|| {
                AppError::Render("no evaluated 3D bodies available for CAM generation".to_owned())
            })?;
            let data = calibr_axp::compute_cam_for_eval(
                eval,
                tool_diameter_mm,
                stepdown_mm,
                feed_mm_min,
                confined.as_deref(),
            )
            .map_err(|err| AppError::Render(err.to_string()))?;
            let ops = data["operation_count"].as_u64().unwrap_or(0);
            let moves = data["move_count"].as_u64().unwrap_or(0);
            let summary = format!("Generated CAM toolpaths ({ops} ops, {moves} moves)");
            self.toast = Some((false, summary.clone()));
            (summary, data)
        };
        Ok(out)
    }

    pub(super) fn action_sim_run_cfd(
        &mut self,
        mode: Option<&str>,
        inlet_velocity_m_s: Option<f64>,
        fluid: Option<&str>,
    ) -> Result<(String, Value), AppError> {
        let out = {
            if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
                let _ = self.evaluate_and_sync_scene()?;
            }
            let data = calibr_axp::compute_cfd_for_eval(
                self.last_eval.as_deref(),
                mode,
                inlet_velocity_m_s,
                fluid,
            )
            .map_err(|err| AppError::Render(err.to_string()))?;
            let mode_label = data["mode"].as_str().unwrap_or("pipe");
            let summary = format!("CFD simulation complete ({mode_label})");
            self.toast = Some((false, summary.clone()));
            (summary, data)
        };
        Ok(out)
    }

    pub(super) fn action_sim_run_mbd(
        &mut self,
        duration_s: Option<f64>,
        gravity_m_s2: Option<f64>,
    ) -> Result<(String, Value), AppError> {
        let out = {
            if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
                let _ = self.evaluate_and_sync_scene()?;
            }
            let eval = self.last_eval.as_deref().ok_or_else(|| {
                AppError::Render("no evaluated 3D bodies available for MBD simulation".to_owned())
            })?;
            let joints = calibr_axp::mates_to_mbd_joints(eval, &self.assembly_mates);
            let data = calibr_axp::compute_mbd_for_eval_with_joints(
                eval,
                &joints,
                duration_s,
                gravity_m_s2,
            )
            .map_err(|err| AppError::Render(err.to_string()))?;
            let steps = data["steps"].as_u64().unwrap_or(0);
            let summary = format!("MBD simulation complete ({steps} steps)");
            self.toast = Some((false, summary.clone()));
            (summary, data)
        };
        Ok(out)
    }

    pub(super) fn action_sim_open_setup(&mut self) -> Result<(String, Value), AppError> {
        let out = {
            self.open_sim_setup_inspector();
            (
                "Opened FEA Simulation Setup".to_owned(),
                json!({ "inspector": "SimSetup" }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_sim_set_element_order(
        &mut self,
        order: &str,
    ) -> Result<(String, Value), AppError> {
        let out = {
            let norm = order.trim().to_ascii_lowercase();
            let elem_order = match norm.as_str() {
                "tet4" => ElementOrder::Tet4,
                "tet10" => ElementOrder::Tet10Straight,
                other => {
                    return Err(AppError::Cli(format!(
                        "unknown element order '{other}'; expected tet4 or tet10"
                    )));
                }
            };
            self.sim_setup.element_order = elem_order;
            self.bump_sketch_revision();
            let order_label = match elem_order {
                ElementOrder::Tet4 => "Tet4",
                ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => "Tet10",
            };
            self.toast = Some((false, format!("Mesh element order: {order_label}")));
            (
                format!("Set FEA element order to {norm}"),
                json!({ "element_order": norm }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_sim_set_study_kind(
        &mut self,
        kind: &str,
    ) -> Result<(String, Value), AppError> {
        let out = {
            let norm = kind.trim().to_ascii_lowercase();
            let study = match norm.as_str() {
                "static" => SimStudyKind::Static,
                "modal" => SimStudyKind::Modal,
                "buckling" => SimStudyKind::Buckling,
                "h_adaptive" => SimStudyKind::HAdaptive,
                "orthotropic" => SimStudyKind::Orthotropic,
                "thermo_mech" => SimStudyKind::ThermoMech,
                "thermal" => SimStudyKind::Thermal,
                "simp" => SimStudyKind::Simp,
                "contact" => SimStudyKind::Contact,
                "bolt_preload" => SimStudyKind::BoltPreload,
                "elastoplastic" => SimStudyKind::Elastoplastic,
                other => {
                    return Err(AppError::Cli(format!(
                        "unknown FEA study kind '{other}'; expected static, modal, buckling, h_adaptive, orthotropic, thermo_mech, thermal, simp, contact, bolt_preload, or elastoplastic"
                    )));
                }
            };
            self.sim_setup.study_kind = study;
            self.sim_setup.active_tab = super::super::SimSetupTab::Setup;
            self.update_sim_overlay_arrows();
            self.bump_sketch_revision();
            (
                format!("Set FEA study kind to {}", study.label()),
                json!({ "study_kind": study.label() }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_sim_set_plot_mode(
        &mut self,
        mode: &str,
    ) -> Result<(String, Value), AppError> {
        let out = {
            let norm = mode.trim().to_ascii_lowercase();
            let plot_mode = match norm.as_str() {
                "von_mises" => FeaPlotMode::VonMises,
                "displacement" => FeaPlotMode::Displacement,
                "fos" => FeaPlotMode::FactorOfSafety,
                "temperature" => FeaPlotMode::Temperature,
                "density" => FeaPlotMode::Density,
                "plastic_strain" => FeaPlotMode::PlasticStrain,
                other => {
                    return Err(AppError::Cli(format!(
                        "unknown FEA plot mode '{other}'; expected von_mises, displacement, fos, temperature, density, or plastic_strain"
                    )));
                }
            };
            self.sim_setup.plot_mode = plot_mode;
            self.sim_setup.active_tab = super::super::SimSetupTab::Results;
            self.apply_fea_post_settings();
            self.bump_scene_revision();
            (
                format!("Set FEA plot mode to {norm}"),
                json!({ "plot_mode": norm }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_sim_remove_support(
        &mut self,
        index: Option<usize>,
        id: Option<u64>,
    ) -> Result<(String, Value), AppError> {
        let out = {
            self.sim_setup.reconcile_legacy_sync();
            if self.sim_setup.supports.is_empty() {
                return Err(AppError::Cli("no supports to remove".to_owned()));
            }
            let pos = if let Some(target_id) = id {
                self.sim_setup
                    .supports
                    .iter()
                    .position(|s| s.id == target_id)
                    .ok_or_else(|| AppError::Cli(format!("support id {target_id} not found")))?
            } else {
                let idx = index.unwrap_or(self.sim_setup.active_support_idx);
                if idx >= self.sim_setup.supports.len() {
                    return Err(AppError::Cli(format!(
                        "support index {idx} out of range (len={})",
                        self.sim_setup.supports.len()
                    )));
                }
                idx
            };
            let removed = self.sim_setup.supports.remove(pos);
            self.sim_setup.sync_items_to_legacy();
            self.update_sim_overlay_arrows();
            self.bump_sketch_revision();
            (
                format!("Removed support '{}'", removed.name),
                json!({
                    "removed_id": removed.id,
                    "count": self.sim_setup.supports.len(),
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_sim_select_support(
        &mut self,
        index: usize,
    ) -> Result<(String, Value), AppError> {
        let out = {
            self.sim_setup.reconcile_legacy_sync();
            if index >= self.sim_setup.supports.len() {
                return Err(AppError::Cli(format!(
                    "support index {index} out of range (len={})",
                    self.sim_setup.supports.len()
                )));
            }
            self.sim_setup.active_support_idx = index;
            self.sim_setup.supports_section_open = true;
            self.sim_setup.expanded_support_id = Some(self.sim_setup.supports[index].id);
            self.sim_setup.expanded_load_id = None;
            self.inspector = InspectorPanel::SimSetup;
            self.bump_sketch_revision();
            (
                format!("Selected support index {index}"),
                json!({ "active_support_idx": index }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_sim_remove_load(
        &mut self,
        index: Option<usize>,
        id: Option<u64>,
    ) -> Result<(String, Value), AppError> {
        let out = {
            self.sim_setup.reconcile_legacy_sync();
            if self.sim_setup.loads.is_empty() {
                return Err(AppError::Cli("no loads to remove".to_owned()));
            }
            let pos = if let Some(target_id) = id {
                self.sim_setup
                    .loads
                    .iter()
                    .position(|l| l.id == target_id)
                    .ok_or_else(|| AppError::Cli(format!("load id {target_id} not found")))?
            } else {
                let idx = index.unwrap_or(self.sim_setup.active_load_idx);
                if idx >= self.sim_setup.loads.len() {
                    return Err(AppError::Cli(format!(
                        "load index {idx} out of range (len={})",
                        self.sim_setup.loads.len()
                    )));
                }
                idx
            };
            let removed = self.sim_setup.loads.remove(pos);
            self.sim_setup.sync_items_to_legacy();
            self.update_sim_overlay_arrows();
            self.bump_sketch_revision();
            (
                format!("Removed load '{}'", removed.name),
                json!({
                    "removed_id": removed.id,
                    "count": self.sim_setup.loads.len(),
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_sim_select_load(
        &mut self,
        index: usize,
    ) -> Result<(String, Value), AppError> {
        let out = {
            self.sim_setup.reconcile_legacy_sync();
            if index >= self.sim_setup.loads.len() {
                return Err(AppError::Cli(format!(
                    "load index {index} out of range (len={})",
                    self.sim_setup.loads.len()
                )));
            }
            self.sim_setup.active_load_idx = index;
            self.sim_setup.loads_section_open = true;
            self.sim_setup.expanded_load_id = Some(self.sim_setup.loads[index].id);
            self.sim_setup.expanded_support_id = None;
            self.inspector = InspectorPanel::SimSetup;
            self.bump_sketch_revision();
            (
                format!("Selected load index {index}"),
                json!({ "active_load_idx": index }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_cam_open_setup(&mut self) -> Result<(String, Value), AppError> {
        let out = {
            self.open_cam_setup();
            (
                "Opened CAM Setup".to_owned(),
                json!({
                    "inspector": "CamSetup",
                    "operation_count": self.cam.operations.len(),
                    "tool_count": self.cam.tools.len(),
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_cam_simulate_stock(&mut self) -> Result<(String, Value), AppError> {
        let out = {
            self.simulate_cam_stock()?;
            let removed = self
                .cam
                .dexel_grid
                .as_ref()
                .and_then(|g| g.removed_volume_mm3().ok())
                .unwrap_or(0.0);
            let passed = self.cam.gouge_report.is_none_or(|g| g.passed);
            (
                self.cam
                    .status
                    .clone()
                    .unwrap_or_else(|| "Simulated dexel stock".to_owned()),
                json!({
                    "removed_volume_mm3": removed,
                    "gouge_passed": passed,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_cam_set_dialect(
        &mut self,
        dialect: &str,
    ) -> Result<(String, Value), AppError> {
        let out = {
            let parsed = crate::cam::parse_post_dialect(dialect)?;
            self.post_process_cam_dialect(parsed)?;
            let lines = self.cam.gcode_summary.as_ref().map_or(0, |s| s.line_count);
            (
                format!(
                    "Set CAM post dialect to {}",
                    crate::cam::post_dialect_label(parsed)
                ),
                json!({
                    "dialect": dialect,
                    "gcode_line_count": lines,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_cam_toggle_overlay(
        &mut self,
        backplot: Option<bool>,
        stock: Option<bool>,
    ) -> Result<(String, Value), AppError> {
        let out = {
            self.cam.show_backplot = backplot.unwrap_or(!self.cam.show_backplot);
            self.cam.show_dexel_preview = stock.unwrap_or(self.cam.show_dexel_preview);
            self.refresh_cam_overlays();
            (
                format!(
                    "CAM overlays: backplot={}, stock={}",
                    self.cam.show_backplot, self.cam.show_dexel_preview
                ),
                json!({
                    "show_backplot": self.cam.show_backplot,
                    "show_dexel_preview": self.cam.show_dexel_preview,
                    "overlay_lines": self.overlay_3d_lines.len(),
                    "overlay_meshes": self.scene.overlay_meshes.len(),
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_motion_open_setup(&mut self) -> Result<(String, Value), AppError> {
        let out = {
            self.open_motion_setup();
            (
                "Opened Motion Setup".to_owned(),
                json!({
                    "inspector": "MotionSetup",
                    "joint_count": self.motion.joints.len(),
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_motion_simulate(
        &mut self,
        duration_s: Option<f64>,
        time_step_s: Option<f64>,
        gravity_m_s2: Option<f64>,
    ) -> Result<(String, Value), AppError> {
        let out = {
            if let Some(d) = duration_s {
                self.motion.duration_s = d;
            }
            if let Some(dt) = time_step_s {
                self.motion.time_step_s = dt;
            }
            if let Some(g) = gravity_m_s2 {
                self.motion.gravity_m_s2 = g;
            }
            self.run_motion_simulation()?;
            let steps = self.motion.result.as_ref().map_or(0, |r| r.steps.len());
            (
                self.motion
                    .status
                    .clone()
                    .unwrap_or_else(|| "Motion simulation complete".to_owned()),
                json!({
                    "step_count": steps,
                    "joint_count": self.motion.joints.len(),
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_motion_scrub(&mut self, step: usize) -> Result<(String, Value), AppError> {
        let out = {
            self.motion.playing = false;
            self.scrub_motion_step(step)?;
            let actual = self.motion.playback_step;
            (
                format!("Scrubbed Motion timeline to step {actual}"),
                json!({
                    "playback_step": actual,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_motion_reset(&mut self) -> Result<(String, Value), AppError> {
        let out = {
            self.reset_motion_playback();
            (
                "Reset Motion timeline to baseline".to_owned(),
                json!({
                    "playback_step": 0,
                    "playing": false,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_motion_toggle_play(&mut self) -> Result<(String, Value), AppError> {
        let out = {
            if self.motion.result.is_none() {
                self.run_motion_simulation()?;
            }
            self.motion.playing = !self.motion.playing;
            (
                if self.motion.playing {
                    "Motion playback started".to_owned()
                } else {
                    "Motion playback paused".to_owned()
                },
                json!({
                    "playing": self.motion.playing,
                    "playback_step": self.motion.playback_step,
                }),
            )
        };
        Ok(out)
    }

    pub(super) fn action_assistant_optimize_design(
        &mut self,
        min_fos: Option<f64>,
        max_disp_mm: Option<f64>,
        max_mass_g: Option<f64>,
        target_param: Option<&str>,
        max_iters: Option<usize>,
        overrides: OptimizeSimOverrides,
    ) -> Result<(String, Value), AppError> {
        let resolved_min_fos = if min_fos.is_none() && max_disp_mm.is_none() && max_mass_g.is_none()
        {
            Some(DEFAULT_OPTIMIZE_MIN_FOS)
        } else {
            min_fos
        };
        let target_params: Vec<String> = target_param
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .into_iter()
            .collect();
        let goal = OptimizeGoal {
            min_fos: resolved_min_fos,
            max_disp_mm,
            max_mass_g,
            target_params,
            max_iterations: max_iters
                .unwrap_or(DEFAULT_OPTIMIZE_MAX_ITERATIONS)
                .clamp(MIN_OPTIMIZE_ITERATIONS, MAX_OPTIMIZE_ITERATIONS),
        };
        let run = self
            .copilot_run_design_optimize_with_overrides(goal, &overrides)
            .map_err(AppError::Render)?;
        let status = if run.outcome.already_satisfied {
            "already_satisfied"
        } else if run.outcome.converged {
            "converged"
        } else {
            "max_iterations_reached"
        };
        Ok((
            run.message.clone(),
            json!({
                "status": status,
                "converged": run.outcome.converged,
                "already_satisfied": run.outcome.already_satisfied,
                "iterations": run.outcome.iterations,
                "target_param": run.outcome.target_param,
                "param_before": run.outcome.param_before,
                "param_after": run.outcome.param_after,
                "param_unit": run.outcome.param_unit,
                "before": run.outcome.before,
                "after": run.outcome.after,
                "patch": run.outcome.patch,
                "history": run.outcome.history,
                "patch_staged": run.patch_staged,
                "has_pending_patch": self.copilot.pending_patch.is_some(),
                "goal_summary": run.goal_summary,
                "dry_run": true,
            }),
        ))
    }
}
