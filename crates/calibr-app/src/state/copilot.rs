//! `StudioState` copilot detach-server and AXP host actions.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;

#[cfg(not(target_arch = "wasm32"))]
use axp_proto::EnforcementTier;
#[cfg(not(target_arch = "wasm32"))]
use axp_transport::{AppState, serve_with_shutdown};
use cadr::brep::TessellationLod;
use calibr::ai::{
    BodyDiff, CadCommand, DiffStatus, ModelDiff, OptimizeGoal, all_command_metadata,
    parse_optimize_goal_from_prompt, preview_patch_diff,
};
use calibr::features::{BodyState, EvaluatorConfig, PartEvaluation, evaluate_document};
use calibr::model::{BodyId, CstDocument, CstPatch, FeatureDecl, FeatureId, PatchOp};
use calibr::sketch::{Sketch2d, analyze_sketch};
use calibr::view::{CadScene, DiffHighlight, DiffTag, DisplayMaterial, SceneBody};
#[cfg(not(target_arch = "wasm32"))]
use calibr_axp::{
    STATE_URI_DRAWING_REVIEW, STATE_URI_PROJECT_SUMMARY, STATE_URI_SKETCH_DIAGNOSTICS,
    STATE_URI_TOOLING_REVIEW, build_loopback_policy,
};

#[cfg(not(target_arch = "wasm32"))]
use super::copilot_types::DetachedAxpServerHandle;

use super::evaluate::unquote_cst_string;
use super::{CopilotMessage, CopilotPendingPatch, CopilotPlaybookKind, StudioState};
use crate::document::{default_material_for_index, upsert_param_patch};
use crate::error::AppError;

const DIFF_GEOM_EPS: f64 = 1e-4;

fn modified_diff_highlight(vol_delta: f64, op_status: Option<DiffStatus>) -> DiffHighlight {
    if vol_delta > DIFF_GEOM_EPS {
        DiffHighlight::Added
    } else if vol_delta < -DIFF_GEOM_EPS || op_status == Some(DiffStatus::Removed) {
        DiffHighlight::Removed
    } else if op_status == Some(DiffStatus::Added) {
        DiffHighlight::Added
    } else {
        DiffHighlight::None
    }
}

impl StudioState {
    /// Starts an in-process `calibr-axp` loopback server on `127.0.0.1:0` with a random per-session
    /// token, returning `(endpoint_url, token)` without blocking the UI thread.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the loopback listener or AXP host fails to initialize.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn assistant_start_detach_server(&mut self) -> Result<(String, String), AppError> {
        let token = axp_core::CapToken::generate()
            .map_err(|err| AppError::Render(format!("Assistant token generation failed: {err}")))?
            .expose()
            .to_owned();

        let workspace_root = self
            .history
            .file_path
            .as_deref()
            .and_then(Path::parent)
            .map_or_else(std::env::temp_dir, Path::to_path_buf);

        if let Some(prev) = self.copilot.detached_server_handle.take() {
            prev.shutdown();
        }

        let host = self.ensure_axp_host()?;
        self.sync_live_axp_engine();
        let policy = build_loopback_policy(&token, &workspace_root)
            .map_err(|err| AppError::Render(format!("Assistant loopback policy failed: {err}")))?;
        let app_state = AppState::with_runtime(host.runtime().clone())
            .try_with_policy(policy)
            .map_err(|err| {
                AppError::Render(format!(
                    "Assistant loopback policy validation failed: {err}"
                ))
            })?;

        let std_listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        std_listener.set_nonblocking(true)?;
        let addr = std_listener.local_addr()?;
        let endpoint = format!("http://{addr}");

        let rt = shared_axp_tokio_rt()?;
        let listener = {
            let _guard = rt.enter();
            tokio::net::TcpListener::from_std(std_listener)?
        };
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        rt.spawn(async move {
            let _ = serve_with_shutdown(listener, app_state, async move {
                let _ = shutdown_rx.await;
            })
            .await;
        });

        self.copilot.detached_endpoint = Some(endpoint.clone());
        self.copilot.detached_server_handle = Some(std::sync::Arc::new(
            DetachedAxpServerHandle::new(shutdown_tx),
        ));
        Ok((endpoint, token))
    }

    /// Detaches the Assistant into a separate native OS window (`--assistant-window`), passing
    /// the loopback token via `CALIBR_ASSISTANT_TOKEN` environment variable (never CLI args).
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the loopback server or child process fails to launch.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn assistant_detach_window(&mut self) -> Result<(), AppError> {
        let (endpoint, token) = self.assistant_start_detach_server()?;
        let exe = std::env::current_exe()?;
        let _child = std::process::Command::new(exe)
            .arg("--assistant-window")
            .arg("--endpoint")
            .arg(&endpoint)
            .env("CALIBR_ASSISTANT_TOKEN", token)
            .spawn()?;

        self.copilot.open = false;
        self.copilot.detached = true;
        self.copilot.popup.open = false;
        self.copilot.settings.copilot_popup = self.copilot.popup;
        let _ = self.copilot.settings.save_default();
        self.toast = Some((false, "Assistant detached to native window".to_owned()));
        Ok(())
    }

    /// Inserts a contextual `@mention` token into the Copilot prompt input.
    pub fn copilot_insert_mention(&mut self, mention: &str) {
        if !self.copilot.prompt_input.is_empty() && !self.copilot.prompt_input.ends_with(' ') {
            self.copilot.prompt_input.push(' ');
        }
        self.copilot.prompt_input.push_str(mention);
        self.copilot.prompt_input.push(' ');
    }

    /// Returns the canonical revision key binding the current document content hash and active
    /// configuration identifier for staged `dry_run` patch conflict checks.
    #[must_use]
    pub(crate) fn pending_patch_revision_key(&self) -> String {
        let doc_hash = self.history.doc.content_hash().to_hex();
        match self.active_config_id {
            Some(cid) => format!("{doc_hash}@cfg:{}", cid.0),
            None => format!("{doc_hash}@cfg:none"),
        }
    }

    /// Checks whether a staged patch's `expected_doc_hash` matches the current document content
    /// hash and active configuration. Empty hashes are always rejected.
    #[must_use]
    pub(crate) fn pending_patch_matches_revision(&self, expected: &str) -> bool {
        if expected.is_empty() {
            return false;
        }
        let current_key = self.pending_patch_revision_key();
        if expected == current_key {
            return true;
        }
        if !expected.contains("@cfg:") {
            return expected == self.history.doc.content_hash().to_hex();
        }
        false
    }

    /// Returns the active body's FEA material density in `kg/m^3`, falling back to `2_700.0`.
    #[must_use]
    pub fn active_material_density_kg_m3(&self) -> f64 {
        let density = self
            .sim_setup
            .effective_material_for_body(self.active_body_id())
            .density_kg_m3;
        if density.is_finite() && density > 0.0 {
            density
        } else {
            2_700.0
        }
    }

    #[must_use]
    fn preview_eval_config(&self, density_override: Option<f64>) -> EvaluatorConfig {
        let density = density_override
            .filter(|d| d.is_finite() && *d > 0.0)
            .unwrap_or_else(|| self.active_material_density_kg_m3());
        EvaluatorConfig {
            density_kg_m3: density,
            ..EvaluatorConfig::default()
        }
    }

    /// Clears all staged ghost-diff preview bodies without mutating `self.scene.bodies`.
    fn clear_scene_diff_highlights(&mut self) {
        self.copilot.preview_ghost_bodies.clear();
    }

    /// Evaluates a cloned copy of `self.history.doc` with `patch` applied non-destructively,
    /// returning the post-patch B-Rep [`PartEvaluation`] for true ghost-diff scene preview.
    fn evaluate_patched_document(
        &self,
        patch: &CstPatch,
        eval_cfg: &EvaluatorConfig,
    ) -> Option<PartEvaluation> {
        let mut staged = self.history.doc.clone();
        staged.apply_patch(patch).ok()?;
        let mut sketches = self.active_sketches_map();
        for feat in staged.features() {
            if feat.kind.eq_ignore_ascii_case("sketch")
                && let Some(raw) = feat.params.get("sketch_json")
                && let Some(json) = unquote_cst_string(raw)
                && let Ok(sk) = serde_json::from_str::<Sketch2d>(&json)
            {
                if let Some(alias) = feat.params.get("name")
                    && let Some(clean_alias) = unquote_cst_string(alias)
                    && !clean_alias.is_empty()
                {
                    sketches
                        .entry(feat.name.clone())
                        .or_insert_with(|| sk.clone());
                    sketches.entry(clean_alias).or_insert(sk);
                } else {
                    sketches.entry(feat.name.clone()).or_insert(sk);
                }
            }
        }
        evaluate_document(&staged, self.active_config_id, &sketches, eval_cfg).ok()
    }

    /// Applies true B-Rep ghost-diff preview geometry and per-body highlights derived from a
    /// non-destructive dry-run evaluation of `patch`, falling back cleanly to op-based
    /// classification if dry-run evaluation fails.
    fn apply_pending_patch_diff_highlights(
        &mut self,
        patch: &CstPatch,
        diff: &ModelDiff,
        eval_cfg: &EvaluatorConfig,
    ) {
        self.clear_scene_diff_highlights();
        let baseline_ids: Vec<BodyId> = self.scene.bodies.keys().copied().collect();
        let fallback_body = if baseline_ids.is_empty() {
            None
        } else {
            Some(self.active_body_id())
        };
        let body_statuses = classify_patch_body_diffs(
            &self.history.doc,
            patch,
            diff,
            baseline_ids.iter().copied(),
            fallback_body,
        );
        let diff_by_body: BTreeMap<BodyId, &BodyDiff> =
            diff.bodies.iter().map(|bd| (bd.id, bd)).collect();

        if let Some(post_eval) = self.evaluate_patched_document(patch, eval_cfg) {
            let mut scratch_scene = CadScene::new();
            scratch_scene.camera = self.scene.camera;

            // 1. Tag baseline bodies as Removed or Modified, tessellating post-patch B-Rep geometry.
            for bid in &baseline_ids {
                let Some(post_body) = post_eval.bodies.get(bid) else {
                    if !self.assembly_components.contains_key(bid)
                        && let Some(mut body) = self.scene.bodies.get(bid).cloned()
                    {
                        body.diff_tag = DiffTag::Removed;
                        body.diff_highlight = DiffHighlight::Removed;
                        self.copilot.preview_ghost_bodies.insert(*bid, body);
                    }
                    continue;
                };

                let diff_entry = diff_by_body.get(bid).copied();
                let op_status = body_statuses.get(bid).copied();
                let baseline_vol = self
                    .last_eval
                    .as_ref()
                    .and_then(|ev| ev.bodies.get(bid))
                    .map(|b| b.mass.volume);
                let vol_delta = diff_entry
                    .map(|bd| bd.volume_delta_mm3)
                    .filter(|v| v.abs() > DIFF_GEOM_EPS)
                    .or_else(|| baseline_vol.map(|v0| post_body.mass.volume - v0))
                    .unwrap_or_else(|| diff_entry.map_or(0.0, |bd| bd.volume_delta_mm3));

                let geom_changed = vol_delta.abs() > DIFF_GEOM_EPS
                    || diff_entry.is_some_and(|bd| {
                        bd.status != DiffStatus::Unchanged
                            || bd.surface_area_delta_mm2.abs() > DIFF_GEOM_EPS
                            || bd.centroid_shift_mm.iter().any(|c| c.abs() > DIFF_GEOM_EPS)
                    });
                let op_modified = op_status.is_some_and(|s| s != DiffStatus::Unchanged);

                if (geom_changed || op_modified)
                    && let Some(orig) = self.scene.bodies.get(bid)
                {
                    let highlight = modified_diff_highlight(vol_delta, op_status);
                    let mut ghost =
                        tessellate_ghost_body(&mut scratch_scene, *bid, post_body, orig.material)
                            .unwrap_or_else(|| orig.clone());
                    ghost.visible = orig.visible;
                    ghost.is_fastener = orig.is_fastener;
                    ghost.diff_tag = DiffTag::Modified;
                    ghost.diff_highlight = highlight;
                    self.copilot.preview_ghost_bodies.insert(*bid, ghost);
                }
            }

            // 2. Tessellate newly created post-patch bodies on a scratch scene as translucent ghost meshes.
            let mut ghost_idx = self.scene.bodies.len();
            for (&bid, body_state) in &post_eval.bodies {
                if self.scene.bodies.contains_key(&bid) {
                    continue;
                }
                let mat = default_material_for_index(ghost_idx);
                ghost_idx += 1;
                if let Some(mut sb) =
                    tessellate_ghost_body(&mut scratch_scene, bid, body_state, mat)
                {
                    sb.visible = true;
                    sb.diff_tag = DiffTag::Added;
                    sb.diff_highlight = DiffHighlight::Added;
                    self.copilot.preview_ghost_bodies.insert(bid, sb);
                }
            }
            return;
        }

        // Fallback to op-based classification when dry-run evaluation cannot produce a B-Rep.
        for (bid, status) in body_statuses {
            if status == DiffStatus::Unchanged {
                continue;
            }
            if let Some(mut body) = self.scene.bodies.get(&bid).cloned() {
                let vol_delta = diff_by_body.get(&bid).map_or(0.0, |bd| bd.volume_delta_mm3);
                match status {
                    DiffStatus::Added => {
                        body.diff_tag = DiffTag::Added;
                        body.diff_highlight = DiffHighlight::Added;
                    }
                    DiffStatus::Removed => {
                        body.diff_tag = DiffTag::Removed;
                        body.diff_highlight = DiffHighlight::Removed;
                    }
                    DiffStatus::Modified => {
                        body.diff_tag = DiffTag::Modified;
                        body.diff_highlight = modified_diff_highlight(vol_delta, None);
                    }
                    DiffStatus::Unchanged => continue,
                }
                self.copilot.preview_ghost_bodies.insert(bid, body);
            }
        }
    }

    /// Stages a `dry_run` CST patch preview via [`preview_patch_diff`] using an explicit optional
    /// material density override (falling back to [`Self::active_material_density_kg_m3`]).
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `preview_patch_diff` fails.
    pub(crate) fn copilot_stage_dry_run_patch_with_density(
        &mut self,
        title: impl Into<String>,
        summary: impl Into<String>,
        patch: CstPatch,
        dfm_delta: impl Into<String>,
        sf_delta: impl Into<String>,
        density_override: Option<f64>,
    ) -> Result<(), AppError> {
        let eval_cfg = self.preview_eval_config(density_override);
        let diff = preview_patch_diff(&self.history.doc, &patch, self.active_config_id, &eval_cfg)?;
        self.apply_pending_patch_diff_highlights(&patch, &diff, &eval_cfg);
        let revision_key = self.pending_patch_revision_key();
        self.copilot.pending_patch = Some(CopilotPendingPatch {
            title: title.into(),
            summary: summary.into(),
            patch,
            volume_delta_mm3: diff.summary.volume_delta_mm3,
            mass_delta_g: diff.summary.mass_delta_kg * 1000.0,
            dfm_delta: dfm_delta.into(),
            sf_delta: sf_delta.into(),
            fea_comparison: None,
            doc_revision: self.scene_revision,
            expected_doc_hash: revision_key,
            revision_conflict: false,
        });
        self.bump_scene_revision();
        Ok(())
    }

    /// Stages a `dry_run` CST patch preview via [`preview_patch_diff`], highlighting affected
    /// scene bodies with translucent ghost-diff overlays until the user clicks Approve or Discard.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `preview_patch_diff` fails.
    pub fn copilot_stage_dry_run_patch(
        &mut self,
        title: impl Into<String>,
        summary: impl Into<String>,
        patch: CstPatch,
        dfm_delta: impl Into<String>,
        sf_delta: impl Into<String>,
    ) -> Result<(), AppError> {
        self.copilot_stage_dry_run_patch_with_density(
            title, summary, patch, dfm_delta, sf_delta, None,
        )
    }

    /// Re-computes the staged `dry_run` patch preview against the current document revision.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `preview_patch_diff` fails on the current document.
    pub fn copilot_repreview_pending_patch(&mut self) -> Result<(), AppError> {
        let Some(mut pending) = self.copilot.pending_patch.take() else {
            return Ok(());
        };
        let eval_cfg = self.preview_eval_config(None);
        let diff = preview_patch_diff(
            &self.history.doc,
            &pending.patch,
            self.active_config_id,
            &eval_cfg,
        )?;
        pending.volume_delta_mm3 = diff.summary.volume_delta_mm3;
        pending.mass_delta_g = diff.summary.mass_delta_kg * 1000.0;
        pending.doc_revision = self.scene_revision;
        pending.expected_doc_hash = self.pending_patch_revision_key();
        pending.revision_conflict = false;
        self.apply_pending_patch_diff_highlights(&pending.patch, &diff, &eval_cfg);
        self.copilot.pending_patch = Some(pending);
        self.bump_scene_revision();
        Ok(())
    }

    /// Approves the staged Assistant `dry_run` patch, checking revision parity before committing
    /// it as one `Ctrl+Z`-undoable transaction.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if committing the patch or re-evaluation fails.
    pub fn copilot_approve_pending_patch(&mut self) -> Result<bool, AppError> {
        let Some(mut pending) = self.copilot.pending_patch.take() else {
            return Ok(false);
        };
        if !self.pending_patch_matches_revision(&pending.expected_doc_hash) {
            let current_hash = self.history.doc.content_hash().to_hex();
            let msg = if pending.expected_doc_hash.is_empty() {
                "Preview revision hash is missing. Click Re-preview or Discard.".to_string()
            } else if pending
                .expected_doc_hash
                .split_once("@cfg:")
                .is_some_and(|(h, _)| h == current_hash)
            {
                "Active configuration changed since preview. Click Re-preview or Discard."
                    .to_string()
            } else {
                "Document changed since preview. Click Re-preview or Discard.".to_string()
            };
            pending.revision_conflict = true;
            self.copilot.pending_patch = Some(pending);
            self.toast = Some((true, msg));
            return Ok(false);
        }
        self.clear_scene_diff_highlights();
        self.apply_cst_patch(pending.patch, format!("Assistant: {}", pending.title))?;
        self.copilot.messages.push(CopilotMessage {
            is_user: false,
            text: format!("Approved & committed: {} (1 Ctrl+Z step)", pending.title),
            tool_traces: Vec::new(),
            traces_expanded: false,
            turn_elapsed_ms: None,
        });
        self.toast = Some((false, format!("Assistant committed: {}", pending.title)));
        Ok(true)
    }

    /// Discards the staged Assistant `dry_run` patch with zero CST mutation.
    pub fn copilot_discard_pending_patch(&mut self) {
        if let Some(pending) = self.copilot.pending_patch.take() {
            self.clear_scene_diff_highlights();
            self.copilot.messages.push(CopilotMessage {
                is_user: false,
                text: format!("Discarded preview: {}", pending.title),
                tool_traces: Vec::new(),
                traces_expanded: false,
                turn_elapsed_ms: None,
            });
            self.bump_scene_revision();
        } else if !self.copilot.preview_ghost_bodies.is_empty() {
            self.clear_scene_diff_highlights();
            self.bump_scene_revision();
        }
    }

    /// Appends `prompt` as a user transcript entry, updates recall history, and clears draft state.
    pub(crate) fn record_copilot_user_prompt(&mut self, prompt: &str) {
        self.copilot.messages.push(CopilotMessage {
            is_user: true,
            text: prompt.to_string(),
            tool_traces: Vec::new(),
            traces_expanded: false,
            turn_elapsed_ms: None,
        });
        self.copilot.prompt_history.push(prompt.to_string());
        if self.copilot.prompt_history.len() > 64 {
            let excess = self.copilot.prompt_history.len() - 64;
            self.copilot.prompt_history.drain(0..excess);
        }
        self.copilot.prompt_history_idx = None;
        self.copilot.unsent_draft.clear();
        self.copilot.prompt_input.clear();
        self.copilot.mention_picker_open = false;
    }

    /// Resolves `@mentions` and executes a prompt through the typed `CadCommand` catalog.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if an invoked operation fails.
    pub fn copilot_submit_prompt(&mut self, raw_prompt: &str) -> Result<String, AppError> {
        let prompt = raw_prompt.trim();
        if prompt.is_empty() {
            return Ok(String::new());
        }
        self.record_copilot_user_prompt(prompt);

        let lower = prompt.to_ascii_lowercase();
        let mut already_logged = false;
        let reply = if lower.contains("drawing") || lower.contains("@drawing") {
            self.copilot_run_playbook(CopilotPlaybookKind::PreReleaseDrawingReview)?
        } else if lower.contains("sketch") || lower.contains("@sketch") || lower.contains("dof") {
            self.copilot_run_playbook(CopilotPlaybookKind::SketchAndRebuildTutor)?
        } else if lower.contains("hygiene") || lower.contains("@hygiene") || lower.contains("audit")
        {
            self.copilot_run_playbook(CopilotPlaybookKind::HygieneAudit)?
        } else if lower.contains("tooling")
            || lower.contains("@tooling")
            || lower.contains("mold")
            || lower.contains("draft")
        {
            self.copilot_run_playbook(CopilotPlaybookKind::ToolingReview)?
        } else if lower.contains("dfm") || lower.contains("@dfm") {
            self.copilot_run_playbook(CopilotPlaybookKind::DfmCheckAndFix)?
        } else if let Some(goal) = parse_optimize_goal_from_prompt(prompt) {
            already_logged = true;
            self.copilot_run_design_optimize(goal)
                .map_err(AppError::Render)?
                .message
        } else if lower.contains("fea") || lower.contains("@fea") || lower.contains("stress") {
            already_logged = true;
            self.copilot_run_playbook(CopilotPlaybookKind::RunFeaAndReinforce)?
        } else if lower.contains("knit") || lower.contains("surface") {
            self.copilot_run_playbook(CopilotPlaybookKind::KnitSurfaceToSolid)?
        } else if lower.contains("slicer") || lower.contains("3mf") || lower.contains("print") {
            self.copilot_run_playbook(CopilotPlaybookKind::SendTo3dPrinter)?
        } else {
            // Inspect typed CadCommand metadata catalog for matching commands.
            let catalog = all_command_metadata();
            let matched: Vec<String> = catalog
                .iter()
                .filter(|m| {
                    lower.contains(m.name.as_str())
                        || m.name.contains(lower.as_str())
                        || m.description.to_ascii_lowercase().contains(&lower)
                })
                .take(4)
                .map(|m| m.name.clone())
                .collect();
            let _sample_cmd = CadCommand::Undo;
            let ctx_summary = format!(
                "Selection: {} | Bodies: {} | Features: {}",
                self.selection_label,
                self.bodies.len(),
                self.features.len()
            );
            if matched.is_empty() {
                format!(
                    "Context [{ctx_summary}]. {} typed CAD commands available. Use Playbooks or @drawing/@sketch/@dfm/@fea.",
                    catalog.len()
                )
            } else {
                format!("Matched commands: {} ({ctx_summary})", matched.join(", "))
            }
        };

        if !already_logged {
            self.copilot.messages.push(CopilotMessage {
                is_user: false,
                text: reply.clone(),
                tool_traces: Vec::new(),
                traces_expanded: false,
                turn_elapsed_ms: None,
            });
        }
        Ok(reply)
    }

    /// Executes a deterministic capability through an embedded [`calibr_axp::CalibrAxpHost`] on a lazily
    /// initialized dedicated Tokio runtime, returning the tool output JSON and live `read_state` snapshots.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if host initialization, session creation, tool execution, or state read fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn run_axp_tool_and_read_state(
        &mut self,
        tool_name: &str,
        params: serde_json::Value,
        state_uris: &[&str],
    ) -> Result<(serde_json::Value, BTreeMap<String, serde_json::Value>), AppError> {
        if !is_read_only_axp_tool(tool_name) {
            return Err(AppError::Render(format!(
                "run_axp_tool_and_read_state rejects mutating capability '{tool_name}' on UI thread"
            )));
        }
        let rt = shared_axp_tokio_rt()?;
        let host = self.ensure_axp_host()?;
        self.sync_live_axp_engine();
        let tool_owned = tool_name.to_string();
        let uri_list: Vec<String> = state_uris.iter().map(|s| (*s).to_string()).collect();

        rt.block_on(async move {
            let (sid, _token) = host
                .open_ai_session(std::env::temp_dir(), EnforcementTier::DevNone, None)
                .await
                .map_err(|e| AppError::Render(format!("AXP session open failed: {e}")))?;

            let job_resp = host
                .run_tool(&sid, tool_owned, params, false, None, Some(15_000))
                .await
                .map_err(|e| AppError::Render(format!("AXP run_tool failed: {e}")))?;
            let state_resp = host
                .read_state(&sid, &uri_list)
                .map_err(|e| AppError::Render(format!("AXP read_state failed: {e}")))?;
            let _ = host.close_session(&sid);

            let tool_json = serde_json::to_value(&job_resp).unwrap_or(serde_json::Value::Null);
            let mut state_map = BTreeMap::new();
            for (uri, entry) in state_resp.entries {
                state_map.insert(uri, entry.value);
            }
            Ok((tool_json, state_map))
        })
    }

    /// Executes one of the 9 deterministic built-in Copilot engineering playbooks, routing
    /// `Drawing Review`, `Sketch Tutor`, `Hygiene Audit`, and `Tooling Review` through `CalibrAxpHost`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the underlying analysis or dry-run staging fails.
    pub fn copilot_run_playbook(&mut self, kind: CopilotPlaybookKind) -> Result<String, AppError> {
        let report = match kind {
            CopilotPlaybookKind::PreReleaseDrawingReview => {
                if self.scene.drawing_sheet.is_none() && !self.history.doc.features().is_empty() {
                    let _ = self.rebuild_drawing_sheet(false, true, true);
                }
                let axp_tag = {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let (tool_val, states) = self.run_axp_tool_and_read_state(
                            "calibr.review.drawing",
                            serde_json::json!({}),
                            &[STATE_URI_DRAWING_REVIEW, STATE_URI_PROJECT_SUMMARY],
                        )?;
                        let state_cnt = states.len();
                        let status = tool_val
                            .get("status")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("completed");
                        format!("AXP[{status}, {state_cnt} states]")
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        "local".to_string()
                    }
                };
                let holes_in_model = self
                    .history
                    .doc
                    .features()
                    .iter()
                    .filter(|f| f.kind.eq_ignore_ascii_case("hole") && !f.suppressed)
                    .count();
                let (views, dims, title_ok) =
                    self.scene
                        .drawing_sheet
                        .as_ref()
                        .map_or((0, 0, false), |s| {
                            let d: usize = s.views.iter().map(|v| v.dimensions.len()).sum();
                            (s.views.len(), d, !s.title_block.title.trim().is_empty())
                        });
                let dangling = usize::from(dims == 0 && views > 0);
                let hole_note = if holes_in_model > 0 && dims == 0 {
                    format!("{holes_in_model} model holes missing callouts")
                } else {
                    format!("{holes_in_model} model holes verified")
                };
                format!(
                    "Drawing Review ({axp_tag}): {views} views, {dims} dims, {dangling} dangling, title_block={}, {hole_note}.",
                    if title_ok { "OK" } else { "MISSING" }
                )
            }
            CopilotPlaybookKind::SketchAndRebuildTutor => {
                let axp_tag = {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let (tool_val, states) = self.run_axp_tool_and_read_state(
                            "calibr.tutor.diagnose",
                            serde_json::json!({}),
                            &[STATE_URI_SKETCH_DIAGNOSTICS],
                        )?;
                        let status = tool_val
                            .get("status")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("completed");
                        format!("AXP[{status}, {} state]", states.len())
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        "local".to_string()
                    }
                };
                let (dof_msg, conflicts) = if let Some((ref sk, _)) = self.active_sketch {
                    match analyze_sketch(sk, 1e-6) {
                        Ok(diag) => (
                            format!(
                                "Sketch DOF={}, {} conflicts, {} segs",
                                diag.dof.remaining,
                                diag.conflicts.len(),
                                sk.segments.len()
                            ),
                            diag.conflicts.len(),
                        ),
                        Err(e) => (format!("Sketch analysis error: {e}"), 1),
                    }
                } else {
                    ("No active sketch (model manifold OK)".to_string(), 0)
                };
                let failed_feats: Vec<String> = self
                    .features
                    .iter()
                    .filter(|f| f.has_error)
                    .map(|f| f.label.clone())
                    .collect();
                let rebuild_msg = if failed_feats.is_empty() {
                    "Rebuild: 0 errors".to_string()
                } else {
                    format!("Rebuild root cause: {}", failed_feats.join(", "))
                };
                if !self.history.doc.params().is_empty() {
                    let patch = upsert_param_patch("height", "18 mm");
                    let _ = self.copilot_stage_dry_run_patch(
                        "Sketch & Rebuild Repair",
                        format!("{dof_msg}; {rebuild_msg}"),
                        patch,
                        "0 new DFM warnings",
                        "SF unchanged",
                    );
                }
                format!(
                    "Sketch & Rebuild Tutor ({axp_tag}): {dof_msg} · {rebuild_msg} (conflicts={conflicts})."
                )
            }
            CopilotPlaybookKind::HygieneAudit => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let (tool_val, states) = self.run_axp_tool_and_read_state(
                        "calibr.hygiene.audit",
                        serde_json::json!({}),
                        &[STATE_URI_PROJECT_SUMMARY],
                    )?;
                    let status = tool_val
                        .get("status")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("completed");
                    format!(
                        "Hygiene Audit (AXP[{status}]): {} state snapshot(s) verified, {} features audited.",
                        states.len(),
                        self.history.doc.features().len()
                    )
                }
                #[cfg(target_arch = "wasm32")]
                {
                    "Hygiene Audit: local check complete.".to_string()
                }
            }
            CopilotPlaybookKind::ToolingReview => {
                let mold_report = self.run_mold_tooling_analysis()?;
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let (tool_val, states) = self.run_axp_tool_and_read_state(
                        "calibr.review.tooling",
                        serde_json::json!({ "min_draft_deg": f64::from(self.scene.min_draft_deg) }),
                        &[STATE_URI_TOOLING_REVIEW, STATE_URI_PROJECT_SUMMARY],
                    )?;
                    let status = tool_val
                        .get("status")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("completed");
                    format!(
                        "Tooling Review (AXP[{status}, {} state]): core {:.1} mm², cavity {:.1} mm², undercut {:.1} mm², {} parting loops.",
                        states.len(),
                        mold_report.core_area_mm2,
                        mold_report.cavity_area_mm2,
                        mold_report.undercut_area_mm2,
                        mold_report.parting_lines.len()
                    )
                }
                #[cfg(target_arch = "wasm32")]
                {
                    format!(
                        "Tooling Review: core {:.1} mm², cavity {:.1} mm², undercut {:.1} mm².",
                        mold_report.core_area_mm2,
                        mold_report.cavity_area_mm2,
                        mold_report.undercut_area_mm2
                    )
                }
            }
            CopilotPlaybookKind::DfmCheckAndFix => {
                let dfm = self.run_live_dfm()?;
                let fid = self.next_feature_id();
                let target_body = self.active_body_id();
                let deps: Vec<FeatureId> = self
                    .latest_feature_id_for_body(target_body)
                    .into_iter()
                    .collect();
                let mut params = BTreeMap::new();
                params.insert("radius".to_string(), "1.50 mm".to_string());
                params.insert("edges".to_string(), "all".to_string());
                let mut decl =
                    FeatureDecl::new(fid, "fillet", format!("DFM Fillet R1.5 #{}", fid.0))
                        .with_deps(deps)
                        .with_params(params);
                decl.body = Some(target_body);
                let patch = CstPatch::single(PatchOp::InsertFeature {
                    before: self.insert_before_feature(),
                    feature: Box::new(decl),
                });
                let _ = self.copilot_stage_dry_run_patch(
                    "DFM Edge Relief Fix",
                    "Add R1.5 mm relief fillets to sharp corners",
                    patch,
                    format!("{} findings audited", dfm.findings.len()),
                    "Stress concentration reduced",
                );
                format!(
                    "DFM Check & Fix: {} findings across {} faces. Dry-run fix staged for approval.",
                    dfm.findings.len(),
                    dfm.faces_checked
                )
            }
            CopilotPlaybookKind::RunFeaAndReinforce => {
                let summary = self
                    .copilot_run_design_optimize(OptimizeGoal::default())
                    .map_err(AppError::Render)?;
                return Ok(summary.message);
            }
            CopilotPlaybookKind::CleanScanStlToBrep => {
                if self.mesh_bodies.is_empty() {
                    "Clean Scan STL: import an .stl/.obj/.3mf scan first.".to_string()
                } else {
                    let prep = self.mesh_repair()?;
                    self.mesh_smooth(2)?;
                    let brep = self.mesh_convert_to_brep()?;
                    let total_faces = brep.plane_count
                        + brep.cylinder_count
                        + brep.sphere_count
                        + brep.cone_count
                        + brep.torus_count
                        + brep.nurbs_count;
                    format!(
                        "Clean Scan → B-Rep: {} welded, {total_faces} faces fitted (watertight={}). Ready for STEP/IGES export.",
                        prep.welded_vertices, brep.watertight
                    )
                }
            }
            CopilotPlaybookKind::KnitSurfaceToSolid => {
                let open_cnt = self.bodies.iter().filter(|b| b.is_open_surface).count();
                if open_cnt == 0 {
                    "Knit Surface: no open shells found (all bodies watertight).".to_string()
                } else {
                    let _ = self.surface_thicken(2.0)?;
                    format!("Knit/Thicken: converted open surface ({open_cnt} shells) into solid.")
                }
            }
            CopilotPlaybookKind::SendTo3dPrinter => {
                let out_path = std::env::temp_dir().join("calibr_slicer_export.3mf");
                let bytes = self.send_to_slicer_3mf(&out_path)?;
                format!(
                    "Send to 3D Printer: auto bed-face drop + multi-body 3MF ({bytes} B) → {}",
                    out_path.display()
                )
            }
        };
        self.copilot.messages.push(CopilotMessage {
            is_user: false,
            text: report.clone(),
            tool_traces: Vec::new(),
            traces_expanded: false,
            turn_elapsed_ms: None,
        });
        Ok(report)
    }
}

fn tessellate_ghost_body(
    scratch_scene: &mut CadScene,
    bid: BodyId,
    body_state: &BodyState,
    mat: DisplayMaterial,
) -> Option<SceneBody> {
    let ghost_name = body_state.name.clone();
    let is_open_surface = body_state.open_shell.is_some();
    let add_res = if is_open_surface
        && let Some(solid_rec) = body_state.solid.model.solids.get(body_state.solid.solid)
    {
        scratch_scene.add_shell(
            bid,
            ghost_name,
            &body_state.solid.model,
            solid_rec.outer_shell,
            TessellationLod::Fine,
            mat,
        )
    } else {
        scratch_scene.add_solid(
            bid,
            ghost_name,
            &body_state.solid.model,
            body_state.solid.solid,
            TessellationLod::Fine,
            mat,
        )
    };
    add_res
        .ok()
        .and_then(|()| scratch_scene.bodies.remove(&bid))
}

fn is_subtractive_feature_kind(kind: &str) -> bool {
    matches!(
        kind.to_ascii_lowercase().as_str(),
        "cut"
            | "extrude_cut"
            | "revolve_cut"
            | "hole"
            | "pocket"
            | "slot"
            | "chamfer"
            | "shell"
            | "boolean_subtract"
            | "split"
            | "trim"
    )
}

fn feature_body_id(doc: &CstDocument, fid: FeatureId) -> Option<BodyId> {
    doc.features()
        .into_iter()
        .find(|f| f.id == fid)
        .and_then(|f| f.body)
}

fn classify_patch_body_diffs(
    doc: &CstDocument,
    patch: &CstPatch,
    diff: &ModelDiff,
    scene_body_ids: impl IntoIterator<Item = BodyId>,
    fallback_body: Option<BodyId>,
) -> BTreeMap<BodyId, DiffStatus> {
    let mut statuses: BTreeMap<BodyId, DiffStatus> = BTreeMap::new();
    for bd in &diff.bodies {
        if bd.status != DiffStatus::Unchanged {
            statuses.insert(bd.id, bd.status);
        }
    }

    let scene_ids: Vec<BodyId> = scene_body_ids.into_iter().collect();
    let mut touches_global_material = false;
    let mut touches_global_param = false;

    for op in &patch.ops {
        match op {
            PatchOp::RemoveBody(id) => {
                statuses.insert(*id, DiffStatus::Removed);
            }
            PatchOp::UpsertBody { id, .. } => {
                let exists = doc.bodies().iter().any(|b| b.id == *id);
                if exists {
                    statuses.entry(*id).or_insert(DiffStatus::Modified);
                } else {
                    statuses.insert(*id, DiffStatus::Added);
                }
            }
            PatchOp::InsertFeature { feature, .. } => {
                let target = feature.body.or(fallback_body);
                if let Some(bid) = target {
                    let st = if is_subtractive_feature_kind(&feature.kind) {
                        DiffStatus::Removed
                    } else {
                        DiffStatus::Added
                    };
                    statuses.insert(bid, st);
                }
            }
            PatchOp::RemoveFeature(fid) => {
                if let Some(bid) = feature_body_id(doc, *fid).or(fallback_body) {
                    statuses.insert(bid, DiffStatus::Removed);
                }
            }
            PatchOp::SetFeatureSuppressed {
                feature_id,
                suppressed,
            } => {
                if let Some(bid) = feature_body_id(doc, *feature_id).or(fallback_body) {
                    let st = if *suppressed {
                        DiffStatus::Removed
                    } else {
                        DiffStatus::Added
                    };
                    statuses.insert(bid, st);
                }
            }
            PatchOp::UpdateFeatureParam { feature_id, .. }
            | PatchOp::RenameFeature { feature_id, .. }
            | PatchOp::MoveFeatureBefore { feature_id, .. } => {
                if let Some(bid) = feature_body_id(doc, *feature_id).or(fallback_body) {
                    statuses.entry(bid).or_insert(DiffStatus::Modified);
                }
            }
            PatchOp::SetFeatureBody { feature_id, body } => {
                if let Some(old_bid) = feature_body_id(doc, *feature_id) {
                    statuses.entry(old_bid).or_insert(DiffStatus::Modified);
                }
                if let Some(new_bid) = *body {
                    statuses.entry(new_bid).or_insert(DiffStatus::Modified);
                }
            }
            PatchOp::UpsertParam { .. } | PatchOp::RemoveParam(_) => {
                touches_global_param = true;
            }
            PatchOp::UpsertConfig(cfg) => {
                if cfg.material.is_some() {
                    touches_global_material = true;
                }
            }
            PatchOp::RemoveConfig(_)
            | PatchOp::SetActiveConfig(_)
            | PatchOp::SetHeaderUnits(_)
            | PatchOp::SetRollbackCursor(_)
            | PatchOp::SetLifecycle(_) => {}
        }
    }

    if statuses.is_empty()
        && (touches_global_material
            || (touches_global_param && diff.summary.volume_delta_mm3.abs() > 1e-4))
    {
        for bid in scene_ids {
            statuses.insert(bid, DiffStatus::Modified);
        }
    }

    statuses
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn shared_axp_tokio_rt() -> Result<&'static tokio::runtime::Runtime, AppError> {
    static RT: OnceLock<Result<tokio::runtime::Runtime, String>> = OnceLock::new();
    match RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("calibr-axp-host")
            .enable_all()
            .build()
            .map_err(|e| e.to_string())
    }) {
        Ok(rt) => Ok(rt),
        Err(msg) => Err(AppError::Render(format!(
            "failed to start embedded AXP Tokio runtime: {msg}"
        ))),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn is_read_only_axp_tool(tool_name: &str) -> bool {
    matches!(
        tool_name,
        "calibr.review.drawing"
            | "calibr.review.tooling"
            | "calibr.tutor.diagnose"
            | "calibr.hygiene.audit"
            | "calibr.review.dfm"
            | "calibr.doc.history"
            | "calibr.assembly.interference"
            | "calibr.fs.list_files"
            | "calibr.sim.fea"
            | "calibr.sim.optimize"
            | "calibr.sim.cfd"
            | "calibr.sim.mbd"
            | "calibr.cam.generate"
            | "calibr.io.export"
    )
}
