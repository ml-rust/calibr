//! Revision-stamped compute job preparation, blocking worker execution, and
//! non-blocking result commitment for heavy CAD, FEA, Design Study, and Render jobs.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::AtomicBool;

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
    FeaSolveInput, FeaSolveOutput, SimMeshInput, SimMeshOutput, execute_fea_solve, execute_sim_mesh,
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
}

/// Self-contained `Send + 'static` heavy compute job prepared on the UI thread
/// and executed off-thread on `tokio::task::spawn_blocking`.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub(crate) enum PreparedComputeJob {
    SimGenerateMesh {
        input: SimMeshInput,
        stamp: ComputeRevisionStamp,
    },
    SimRunFea {
        input: FeaSolveInput,
        stamp: ComputeRevisionStamp,
    },
    DesignStudyRun {
        input: DesignStudyInput,
        stamp: ComputeRevisionStamp,
    },
    RenderStudioRun {
        input: RenderJobInput,
        stamp: ComputeRevisionStamp,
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
                result: execute_sim_mesh(input),
            }
        }
        PreparedComputeJob::SimRunFea { input, stamp } => ComputeJobOutcome::SimRunFea {
            stamp,
            result: execute_fea_solve(input).map(Box::new),
        },
        PreparedComputeJob::DesignStudyRun { input, stamp } => ComputeJobOutcome::DesignStudyRun {
            stamp,
            result: execute_design_study(input),
        },
        PreparedComputeJob::RenderStudioRun { input, stamp } => {
            ComputeJobOutcome::RenderStudioRun {
                stamp,
                result: execute_path_trace_render(input),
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
            StudioAction::SimGenerateMesh => {
                match self.prepare_sim_mesh_input() {
                    Ok((input, stamp)) => PreparedLiveAction::Offloaded(Box::new(
                        PreparedComputeJob::SimGenerateMesh { input, stamp },
                    )),
                    Err(err) => PreparedLiveAction::Immediate(Box::new(Err(err.to_string()))),
                }
            }
            StudioAction::SimRunFea => {
                let cancel = Some(Arc::new(AtomicBool::new(false)));
                match self.prepare_fea_solve_input_stamped(cancel) {
                    Ok((input, stamp)) => {
                        PreparedLiveAction::Offloaded(Box::new(PreparedComputeJob::SimRunFea {
                            input,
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
                        PreparedComputeJob::DesignStudyRun { input, stamp },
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
                        PreparedComputeJob::RenderStudioRun { input, stamp },
                    )),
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
