//! Revision-stamped compute job preparation, blocking worker execution, and
//! non-blocking result commitment for heavy CAD, FEA, Design Study, and Render jobs.

#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::AtomicBool;

#[cfg(not(target_arch = "wasm32"))]
use calibr::ai::OptimizeGoal;
#[cfg(not(target_arch = "wasm32"))]
use calibr::features::PartEvaluation;
use calibr::model::ContentHash;
#[cfg(not(target_arch = "wasm32"))]
use calibr_axp::{ActivityPhase, ActorKind, StudioAction, StudioActionResult};
#[cfg(not(target_arch = "wasm32"))]
use calibr_study::StudyResult;
#[cfg(not(target_arch = "wasm32"))]
use serde_json::json;

use super::StudioState;
#[cfg(not(target_arch = "wasm32"))]
use super::{
    ClosedLoopOutcome, CopilotPlaybookKind, FeaSolveInput, FeaSolveOutput, OptimizeSimOverrides,
    PreparedOptimizeJob, SimMeshInput, SimMeshOutput, build_optimize_goal,
    execute_design_optimize_job, execute_fea_solve, execute_sim_mesh, optimize_run_summary_to_json,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::automation::build_studio_automation_state;
#[cfg(not(target_arch = "wasm32"))]
use crate::error::AppError;
#[cfg(not(target_arch = "wasm32"))]
use crate::render_studio::{RenderJobInput, RenderJobOutput, execute_path_trace_render};
#[cfg(not(target_arch = "wasm32"))]
use crate::study::{DesignStudyInput, execute_design_study};

/// Monotonic document-geometry and job-ownership stamp captured when preparing
/// an offloaded compute job (`SimGenerateMesh`, `SimRunFea`, `DesignStudyRun`, `RenderStudioRun`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputeRevisionStamp {
    /// `StudioState::geometry_revision` at job preparation time (camera orbit does not bump this).
    pub geometry_revision: u64,
    /// `CstDocument::content_hash()` at job preparation time.
    pub doc_hash: ContentHash,
    /// Globally unique monotonic job identifier assigned by [`StudioState::next_compute_stamp`].
    pub job_id: u64,
}

/// Discriminant identifying an offloaded compute job family for active-job error cleanup.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ComputeJobKind {
    SimGenerateMesh,
    SimRunFea,
    DesignStudyRun,
    RenderStudioRun,
    CamGenerate,
    SimRunCfd,
    SimRunMbd,
    AssistantOptimizeDesign,
}

/// Self-contained `Send + 'static` heavy compute job prepared on the UI thread
/// and executed off-thread on `tokio::task::spawn_blocking`.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub(crate) enum PreparedComputeJob {
    SimGenerateMesh {
        input: Box<SimMeshInput>,
        stamp: ComputeRevisionStamp,
    },
    SimRunFea {
        input: Box<FeaSolveInput>,
        stamp: ComputeRevisionStamp,
    },
    DesignStudyRun {
        input: Box<DesignStudyInput>,
        stamp: ComputeRevisionStamp,
    },
    RenderStudioRun {
        input: Box<RenderJobInput>,
        stamp: ComputeRevisionStamp,
    },
    CamGenerate {
        eval: Option<Arc<PartEvaluation>>,
        tool_diameter_mm: Option<f64>,
        stepdown_mm: Option<f64>,
        feed_mm_min: Option<f64>,
        output_path: Option<PathBuf>,
        stamp: ComputeRevisionStamp,
    },
    SimRunCfd {
        eval: Option<Arc<PartEvaluation>>,
        mode: Option<String>,
        inlet_velocity_m_s: Option<f64>,
        fluid: Option<String>,
        stamp: ComputeRevisionStamp,
    },
    SimRunMbd {
        eval: Option<Arc<PartEvaluation>>,
        joints: Vec<calibr::mbd::JointMotorSpec>,
        duration_s: Option<f64>,
        gravity_m_s2: Option<f64>,
        stamp: ComputeRevisionStamp,
    },
    AssistantOptimizeDesign {
        job: Box<PreparedOptimizeJob>,
        stamp: ComputeRevisionStamp,
        is_playbook: bool,
        post_chat_message: bool,
    },
}

#[cfg(not(target_arch = "wasm32"))]
impl PreparedComputeJob {
    #[must_use]
    pub(crate) const fn failure_handle(&self) -> (ComputeJobKind, ComputeRevisionStamp) {
        match self {
            Self::SimGenerateMesh { stamp, .. } => (ComputeJobKind::SimGenerateMesh, *stamp),
            Self::SimRunFea { stamp, .. } => (ComputeJobKind::SimRunFea, *stamp),
            Self::DesignStudyRun { stamp, .. } => (ComputeJobKind::DesignStudyRun, *stamp),
            Self::RenderStudioRun { stamp, .. } => (ComputeJobKind::RenderStudioRun, *stamp),
            Self::CamGenerate { stamp, .. } => (ComputeJobKind::CamGenerate, *stamp),
            Self::SimRunCfd { stamp, .. } => (ComputeJobKind::SimRunCfd, *stamp),
            Self::SimRunMbd { stamp, .. } => (ComputeJobKind::SimRunMbd, *stamp),
            Self::AssistantOptimizeDesign { stamp, .. } => {
                (ComputeJobKind::AssistantOptimizeDesign, *stamp)
            }
        }
    }
}

/// Completed outcome produced by [`execute_compute_job`] and committed back onto [`StudioState`].
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub(crate) enum ComputeJobOutcome {
    SimGenerateMesh {
        stamp: ComputeRevisionStamp,
        result: Result<SimMeshOutput, AppError>,
    },
    SimRunFea {
        stamp: ComputeRevisionStamp,
        result: Result<Box<FeaSolveOutput>, AppError>,
    },
    DesignStudyRun {
        stamp: ComputeRevisionStamp,
        result: Result<StudyResult, String>,
    },
    RenderStudioRun {
        stamp: ComputeRevisionStamp,
        result: Result<RenderJobOutput, String>,
    },
    CamGenerate {
        stamp: ComputeRevisionStamp,
        result: Result<serde_json::Value, AppError>,
    },
    SimRunCfd {
        stamp: ComputeRevisionStamp,
        result: Result<serde_json::Value, AppError>,
    },
    SimRunMbd {
        stamp: ComputeRevisionStamp,
        result: Result<serde_json::Value, AppError>,
    },
    AssistantOptimizeDesign {
        stamp: ComputeRevisionStamp,
        goal: OptimizeGoal,
        is_playbook: bool,
        post_chat_message: bool,
        result: Result<ClosedLoopOutcome, String>,
    },
}

/// Result of [`StudioState::prepare_live_action`] routing lightweight actions immediately
/// and heavy compute actions to a background blocking worker.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub(crate) enum PreparedLiveAction {
    Immediate(Box<Result<StudioActionResult, String>>),
    Offloaded(Box<PreparedComputeJob>),
}

/// Executes a prepared heavy compute job purely off the UI thread with zero locks held.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn execute_compute_job(job: PreparedComputeJob) -> ComputeJobOutcome {
    match job {
        PreparedComputeJob::SimGenerateMesh { input, stamp } => {
            ComputeJobOutcome::SimGenerateMesh {
                stamp,
                result: execute_sim_mesh(*input),
            }
        }
        PreparedComputeJob::SimRunFea { input, stamp } => ComputeJobOutcome::SimRunFea {
            stamp,
            result: execute_fea_solve(*input).map(Box::new),
        },
        PreparedComputeJob::DesignStudyRun { input, stamp } => ComputeJobOutcome::DesignStudyRun {
            stamp,
            result: execute_design_study(*input),
        },
        PreparedComputeJob::RenderStudioRun { input, stamp } => {
            ComputeJobOutcome::RenderStudioRun {
                stamp,
                result: execute_path_trace_render(*input),
            }
        }
        PreparedComputeJob::CamGenerate {
            eval,
            tool_diameter_mm,
            stepdown_mm,
            feed_mm_min,
            output_path,
            stamp,
        } => {
            let result = eval
                .as_deref()
                .ok_or_else(|| {
                    AppError::Render(
                        "no evaluated 3D bodies available for CAM generation".to_owned(),
                    )
                })
                .and_then(|ev| {
                    calibr_axp::compute_cam_for_eval(
                        ev,
                        tool_diameter_mm,
                        stepdown_mm,
                        feed_mm_min,
                        output_path.as_deref(),
                    )
                    .map_err(|err| AppError::Render(err.to_string()))
                });
            ComputeJobOutcome::CamGenerate { stamp, result }
        }
        PreparedComputeJob::SimRunCfd {
            eval,
            mode,
            inlet_velocity_m_s,
            fluid,
            stamp,
        } => {
            let result = calibr_axp::compute_cfd_for_eval(
                eval.as_deref(),
                mode.as_deref(),
                inlet_velocity_m_s,
                fluid.as_deref(),
            )
            .map_err(|err| AppError::Render(err.to_string()));
            ComputeJobOutcome::SimRunCfd { stamp, result }
        }
        PreparedComputeJob::SimRunMbd {
            eval,
            joints,
            duration_s,
            gravity_m_s2,
            stamp,
        } => {
            let result = eval
                .as_deref()
                .ok_or_else(|| {
                    AppError::Render(
                        "no evaluated 3D bodies available for MBD simulation".to_owned(),
                    )
                })
                .and_then(|ev| {
                    calibr_axp::compute_mbd_for_eval_with_joints(
                        ev,
                        &joints,
                        duration_s,
                        gravity_m_s2,
                    )
                    .map_err(|err| AppError::Render(err.to_string()))
                });
            ComputeJobOutcome::SimRunMbd { stamp, result }
        }
        PreparedComputeJob::AssistantOptimizeDesign {
            job,
            stamp,
            is_playbook,
            post_chat_message,
        } => {
            let goal = job.goal.clone();
            ComputeJobOutcome::AssistantOptimizeDesign {
                stamp,
                goal,
                is_playbook,
                post_chat_message,
                result: execute_design_optimize_job(*job),
            }
        }
    }
}

impl StudioState {
    /// Allocates a fresh monotonic [`ComputeRevisionStamp`] capturing `self.geometry_revision`,
    /// `self.history.doc.content_hash()`, and an incremented `self.next_compute_job_id`.
    pub fn next_compute_stamp(&mut self) -> ComputeRevisionStamp {
        self.next_compute_job_id = self.next_compute_job_id.saturating_add(1);
        ComputeRevisionStamp {
            geometry_revision: self.geometry_revision,
            doc_hash: self.history.doc.content_hash(),
            job_id: self.next_compute_job_id,
        }
    }

    /// Returns `true` when neither 3D geometry nor CST document content changed since `stamp`
    /// (`scene_revision` changes such as camera orbit/pan/zoom keep `stamp` valid).
    #[must_use]
    pub fn is_compute_stamp_current(&self, stamp: ComputeRevisionStamp) -> bool {
        self.geometry_revision == stamp.geometry_revision
            && self.history.doc.content_hash() == stamp.doc_hash
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl StudioState {
    /// Prepares an incoming live AXP [`StudioAction`] on the UI thread, dispatching lightweight
    /// actions synchronously and snapshotting heavy compute actions for `spawn_blocking`.
    pub(crate) fn prepare_live_action(&mut self, action: &StudioAction) -> PreparedLiveAction {
        match action {
            StudioAction::SimGenerateMesh => match self.prepare_sim_mesh_input() {
                Ok((input, stamp)) => {
                    PreparedLiveAction::Offloaded(Box::new(PreparedComputeJob::SimGenerateMesh {
                        input: Box::new(input),
                        stamp,
                    }))
                }
                Err(err) => PreparedLiveAction::Immediate(Box::new(Err(err.to_string()))),
            },
            StudioAction::SimRunFea => {
                let cancel = Some(Arc::new(AtomicBool::new(false)));
                match self.prepare_fea_solve_input_stamped(cancel) {
                    Ok((input, stamp)) => {
                        PreparedLiveAction::Offloaded(Box::new(PreparedComputeJob::SimRunFea {
                            input: Box::new(input),
                            stamp,
                        }))
                    }
                    Err(err) => PreparedLiveAction::Immediate(Box::new(Err(err.to_string()))),
                }
            }
            StudioAction::DesignStudyRun => {
                if self.design_study.variables.is_empty() {
                    self.refresh_design_study_variables();
                }
                let cancel = Some(Arc::new(AtomicBool::new(false)));
                match self.prepare_design_study_input_stamped(cancel) {
                    Ok((input, stamp)) => PreparedLiveAction::Offloaded(Box::new(
                        PreparedComputeJob::DesignStudyRun {
                            input: Box::new(input),
                            stamp,
                        },
                    )),
                    Err(err) => PreparedLiveAction::Immediate(Box::new(Err(err))),
                }
            }
            StudioAction::RenderStudioRun { output_path } => {
                let confined = match output_path {
                    Some(raw) => {
                        match self.confine_external_output_path(raw, ActorKind::ExternalController)
                        {
                            Ok(path) => Some(path.display().to_string()),
                            Err(err) => {
                                return PreparedLiveAction::Immediate(Box::new(Err(
                                    err.to_string()
                                )));
                            }
                        }
                    }
                    None => None,
                };
                match self.prepare_render_job_input_stamped(confined) {
                    Ok((input, stamp)) => PreparedLiveAction::Offloaded(Box::new(
                        PreparedComputeJob::RenderStudioRun {
                            input: Box::new(input),
                            stamp,
                        },
                    )),
                    Err(err) => PreparedLiveAction::Immediate(Box::new(Err(err))),
                }
            }
            StudioAction::CamGenerate {
                tool_diameter_mm,
                stepdown_mm,
                feed_mm_min,
                output_path,
            } => {
                if self.last_eval.is_none()
                    && !self.history.doc.features().is_empty()
                    && let Err(err) = self.evaluate_and_sync_scene()
                {
                    return PreparedLiveAction::Immediate(Box::new(Err(err.to_string())));
                }
                let confined = match output_path {
                    Some(raw) => {
                        match self.confine_external_output_path(raw, ActorKind::ExternalController)
                        {
                            Ok(path) => Some(path),
                            Err(err) => {
                                return PreparedLiveAction::Immediate(Box::new(Err(
                                    err.to_string()
                                )));
                            }
                        }
                    }
                    None => None,
                };
                let eval = self.last_eval.clone();
                let stamp = self.next_compute_stamp();
                PreparedLiveAction::Offloaded(Box::new(PreparedComputeJob::CamGenerate {
                    eval,
                    tool_diameter_mm: *tool_diameter_mm,
                    stepdown_mm: *stepdown_mm,
                    feed_mm_min: *feed_mm_min,
                    output_path: confined,
                    stamp,
                }))
            }
            StudioAction::SimRunCfd {
                mode,
                inlet_velocity_m_s,
                fluid,
            } => {
                if self.last_eval.is_none()
                    && !self.history.doc.features().is_empty()
                    && let Err(err) = self.evaluate_and_sync_scene()
                {
                    return PreparedLiveAction::Immediate(Box::new(Err(err.to_string())));
                }
                let eval = self.last_eval.clone();
                let stamp = self.next_compute_stamp();
                PreparedLiveAction::Offloaded(Box::new(PreparedComputeJob::SimRunCfd {
                    eval,
                    mode: mode.clone(),
                    inlet_velocity_m_s: *inlet_velocity_m_s,
                    fluid: fluid.clone(),
                    stamp,
                }))
            }
            StudioAction::SimRunMbd {
                duration_s,
                gravity_m_s2,
            } => {
                if self.last_eval.is_none()
                    && !self.history.doc.features().is_empty()
                    && let Err(err) = self.evaluate_and_sync_scene()
                {
                    return PreparedLiveAction::Immediate(Box::new(Err(err.to_string())));
                }
                let eval = self.last_eval.clone();
                let joints = eval
                    .as_deref()
                    .map(|ev| calibr_axp::mates_to_mbd_joints(ev, &self.assembly_mates))
                    .unwrap_or_default();
                let stamp = self.next_compute_stamp();
                PreparedLiveAction::Offloaded(Box::new(PreparedComputeJob::SimRunMbd {
                    eval,
                    joints,
                    duration_s: *duration_s,
                    gravity_m_s2: *gravity_m_s2,
                    stamp,
                }))
            }
            StudioAction::AssistantOptimizeDesign {
                min_fos,
                max_disp_mm,
                max_mass_g,
                target_param,
                max_iters,
                material,
                load_newtons,
                fixed_set,
                load_set,
                target_edge_mm,
            } => {
                let goal = build_optimize_goal(
                    *min_fos,
                    *max_disp_mm,
                    *max_mass_g,
                    target_param.as_deref(),
                    *max_iters,
                );
                let overrides = OptimizeSimOverrides {
                    material: material.clone(),
                    load_newtons: *load_newtons,
                    fixed_set: fixed_set.clone(),
                    load_set: load_set.clone(),
                    target_edge_mm: *target_edge_mm,
                };
                match self.prepare_design_optimize_job_stamped(goal, overrides) {
                    Ok(job) => {
                        let stamp = job.stamp;
                        PreparedLiveAction::Offloaded(Box::new(
                            PreparedComputeJob::AssistantOptimizeDesign {
                                job: Box::new(job),
                                stamp,
                                is_playbook: false,
                                post_chat_message: false,
                            },
                        ))
                    }
                    Err(err) => PreparedLiveAction::Immediate(Box::new(Err(err))),
                }
            }
            StudioAction::AssistantRunPlaybook { playbook }
                if matches!(
                    super::actions::parse_copilot_playbook(playbook),
                    Ok(CopilotPlaybookKind::RunFeaAndReinforce)
                ) =>
            {
                match self.prepare_design_optimize_job_stamped(
                    OptimizeGoal::default(),
                    OptimizeSimOverrides::default(),
                ) {
                    Ok(job) => {
                        let stamp = job.stamp;
                        PreparedLiveAction::Offloaded(Box::new(
                            PreparedComputeJob::AssistantOptimizeDesign {
                                job: Box::new(job),
                                stamp,
                                is_playbook: true,
                                post_chat_message: true,
                            },
                        ))
                    }
                    Err(err) => PreparedLiveAction::Immediate(Box::new(Err(err))),
                }
            }
            _ => PreparedLiveAction::Immediate(Box::new(
                self.dispatch_action(action).map_err(|err| err.to_string()),
            )),
        }
    }

    /// Clears active job flags for `handle` only if `handle`'s `job_id` still owns the slot.
    pub(crate) fn fail_compute_job_if_active(
        &mut self,
        handle: (ComputeJobKind, ComputeRevisionStamp),
        err: &str,
    ) -> bool {
        let (kind, stamp) = handle;
        match kind {
            ComputeJobKind::SimGenerateMesh | ComputeJobKind::SimRunFea => {
                self.fail_fea_job_if_active(stamp, err)
            }
            ComputeJobKind::DesignStudyRun => self.fail_design_study_if_active(stamp, err),
            ComputeJobKind::RenderStudioRun => self.fail_render_job_if_active(stamp, err),
            ComputeJobKind::CamGenerate
            | ComputeJobKind::SimRunCfd
            | ComputeJobKind::SimRunMbd
            | ComputeJobKind::AssistantOptimizeDesign => false,
        }
    }

    /// Commits a completed [`ComputeJobOutcome`] onto `self` after verifying job ownership and
    /// `(geometry_revision, doc_hash)`, then synchronizes automation and publishes activity.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the worker failed, the job was superseded, or document geometry
    /// changed while the job was executing.
    pub(crate) fn apply_compute_result(
        &mut self,
        outcome: ComputeJobOutcome,
    ) -> Result<StudioActionResult, AppError> {
        let (action_name, summary, data) = match outcome {
            ComputeJobOutcome::SimGenerateMesh { stamp, result } => {
                let output = match result {
                    Ok(out) => out,
                    Err(err) => {
                        self.fail_fea_job_if_active(stamp, &err.to_string());
                        self.sync_automation();
                        self.sync_live_axp_engine();
                        return Err(err);
                    }
                };
                let nodes = output.node_count;
                let elements = output.element_count;
                let was_active = self.sim_setup.active_job_id == stamp.job_id;
                if !self.try_apply_sim_mesh_output(output, stamp)? {
                    return self.reject_non_committed_compute(was_active);
                }
                (
                    "sim_generate_mesh",
                    format!("Generated FEA mesh ({nodes} nodes, {elements} elements)"),
                    json!({
                        "nodes": nodes,
                        "elements": elements,
                    }),
                )
            }
            ComputeJobOutcome::SimRunFea { stamp, result } => {
                let output = match result {
                    Ok(out) => out,
                    Err(err) => {
                        self.fail_fea_job_if_active(stamp, &err.to_string());
                        self.sync_automation();
                        self.sync_live_axp_engine();
                        return Err(err);
                    }
                };
                let output = *output;
                let von_mises_mpa = output.peak_metric();
                let was_active = self.sim_setup.active_job_id == stamp.job_id;
                if !self.try_apply_fea_solve_output(output, stamp)? {
                    return self.reject_non_committed_compute(was_active);
                }
                (
                    "sim_run_fea",
                    format!("FEA solve complete (max von Mises {von_mises_mpa:.2} MPa)"),
                    json!({
                        "von_mises_mpa": von_mises_mpa,
                        "min_fos": self.sim_setup.min_fos,
                        "buckling_load_factor": self.sim_setup.buckling_load_factor,
                        "modal_frequency_count": self.sim_setup.modal_frequencies_hz.len(),
                    }),
                )
            }
            ComputeJobOutcome::DesignStudyRun { stamp, result } => {
                let study_result = match result {
                    Ok(res) => res,
                    Err(err) => {
                        self.fail_design_study_if_active(stamp, &err);
                        self.sync_automation();
                        self.sync_live_axp_engine();
                        return Err(AppError::Render(err));
                    }
                };
                let eval_count = study_result.total_evaluations;
                let pareto_count = study_result.pareto_front.len();
                let infeasible_count = study_result.infeasible_geometry_count;
                let was_active = self.design_study.active_job_id == stamp.job_id;
                if !self.try_apply_design_study_result(study_result, stamp)? {
                    return self.reject_non_committed_compute(was_active);
                }
                (
                    "design_study_run",
                    format!("Design study complete ({eval_count} evals, {pareto_count} Pareto)"),
                    json!({
                        "eval_count": eval_count,
                        "pareto_count": pareto_count,
                        "infeasible_count": infeasible_count,
                    }),
                )
            }
            ComputeJobOutcome::RenderStudioRun { stamp, result } => {
                let output = match result {
                    Ok(out) => out,
                    Err(err) => {
                        self.fail_render_job_if_active(stamp, &err);
                        self.sync_automation();
                        self.sync_live_axp_engine();
                        return Err(AppError::Render(err));
                    }
                };
                let width = output.width;
                let height = output.height;
                let samples_completed = output.samples_completed;
                let saved_path = output.output_path.clone();
                let was_active = self.render_studio.active_job_id == stamp.job_id;
                if !self.try_apply_render_job_output(output, stamp)? {
                    return self.reject_non_committed_compute(was_active);
                }
                (
                    "render_studio_run",
                    format!("Rendered {width}x{height} ({samples_completed} spp)"),
                    json!({
                        "render_size": [width, height],
                        "samples_completed": samples_completed,
                        "output_path": saved_path,
                    }),
                )
            }
            ComputeJobOutcome::CamGenerate { stamp, result } => {
                let data = match result {
                    Ok(val) => val,
                    Err(err) => {
                        self.sync_automation();
                        self.sync_live_axp_engine();
                        return Err(err);
                    }
                };
                if !self.is_compute_stamp_current(stamp) {
                    return self.reject_non_committed_compute(true);
                }
                let ops = data["operation_count"].as_u64().unwrap_or(0);
                let moves = data["move_count"].as_u64().unwrap_or(0);
                let summary = format!("Generated CAM toolpaths ({ops} ops, {moves} moves)");
                self.toast = Some((false, summary.clone()));
                ("cam_generate", summary, data)
            }
            ComputeJobOutcome::SimRunCfd { stamp, result } => {
                let data = match result {
                    Ok(val) => val,
                    Err(err) => {
                        self.sync_automation();
                        self.sync_live_axp_engine();
                        return Err(err);
                    }
                };
                if !self.is_compute_stamp_current(stamp) {
                    return self.reject_non_committed_compute(true);
                }
                let mode = data["mode"].as_str().unwrap_or("pipe");
                let summary = format!("CFD simulation complete ({mode})");
                self.toast = Some((false, summary.clone()));
                ("sim_run_cfd", summary, data)
            }
            ComputeJobOutcome::SimRunMbd { stamp, result } => {
                let data = match result {
                    Ok(val) => val,
                    Err(err) => {
                        self.sync_automation();
                        self.sync_live_axp_engine();
                        return Err(err);
                    }
                };
                if !self.is_compute_stamp_current(stamp) {
                    return self.reject_non_committed_compute(true);
                }
                let steps = data["steps"].as_u64().unwrap_or(0);
                let summary = format!("MBD simulation complete ({steps} steps)");
                self.toast = Some((false, summary.clone()));
                ("sim_run_mbd", summary, data)
            }
            ComputeJobOutcome::AssistantOptimizeDesign {
                stamp,
                goal,
                is_playbook,
                post_chat_message,
                result,
            } => {
                let closed_loop = match result {
                    Ok(res) => res,
                    Err(err) => {
                        self.toast = Some((true, err.clone()));
                        self.sync_automation();
                        self.sync_live_axp_engine();
                        return Err(AppError::Render(err));
                    }
                };
                if !self.is_compute_stamp_current(stamp) {
                    return self.reject_non_committed_compute(true);
                }
                let run = self
                    .apply_design_optimize_outcome(goal, closed_loop, post_chat_message)
                    .map_err(AppError::Render)?;
                if is_playbook {
                    let title = CopilotPlaybookKind::RunFeaAndReinforce.title();
                    (
                        "assistant_run_playbook",
                        format!("Ran playbook '{title}'"),
                        json!({
                            "playbook": title,
                            "playbook_report": run.message,
                        }),
                    )
                } else {
                    (
                        "assistant_optimize_design",
                        run.message.clone(),
                        optimize_run_summary_to_json(&run, self.copilot.pending_patch.is_some()),
                    )
                }
            }
        };

        self.sync_automation();
        self.sync_live_axp_engine();
        let snapshot = build_studio_automation_state(self);
        let phase = ActivityPhase::ViewportUpdated {
            view_label: snapshot.active_view.view_label.clone(),
            entity_count: snapshot.body_count,
        };
        let detail = Some(format!("{action_name}: {summary}"));
        self.publish_activity(ActorKind::ExternalController, phase, detail);

        Ok(StudioActionResult {
            ok: true,
            summary,
            toast: self.toast.as_ref().map(|(_, msg)| msg.clone()),
            state: Some(snapshot),
            data,
        })
    }

    fn reject_non_committed_compute(
        &self,
        was_active: bool,
    ) -> Result<StudioActionResult, AppError> {
        self.sync_automation();
        self.sync_live_axp_engine();
        if was_active {
            Err(AppError::Render(
                "stale compute result: document geometry changed during execution".to_owned(),
            ))
        } else {
            Err(AppError::Render(
                "compute job was superseded by a newer job".to_owned(),
            ))
        }
    }
}
