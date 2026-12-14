//! `StudioState` assistant (copilot) actions.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use calibr::model::{BodyId, CstDocument};
use calibr::sketch::analyze_sketch;
use calibr::view::{ProjectionMode, ShadingMode, StandardView};
#[cfg(not(target_arch = "wasm32"))]
use calibr_axp::{
    ActiveViewSnapshot, AssistantHarness, CalibrAxpHost, CameraCommand, ChatTurn, LiveEngineSync,
    SelectionSummary, validate_base_url,
};

use super::{
    ConnectionStatus, CopilotTab, InspectorPanel, SidebarDragItem, StudioState, WorkspaceMode,
    shared_axp_tokio_rt,
};
use crate::error::AppError;
use crate::settings::{MIN_CONTEXT_WINDOW_TOKENS, PopupGeometry, default_session_rkyv_path};

impl StudioState {
    // -------------------------------------------------------------------------
    // Built-In AI-Native Copilot & Slicer/Maker Ergonomics
    // -------------------------------------------------------------------------

    /// Toggles the floating AI-native Assistant popup without clearing chat history or active turns.
    pub fn toggle_copilot(&mut self) {
        self.copilot.open = !self.copilot.open;
        if self.copilot.open {
            self.copilot.detached = false;
            self.copilot
                .popup
                .clamp_to_viewport(self.viewport_size.0 as f32, self.viewport_size.1 as f32);
        }
        self.copilot.popup.open = self.copilot.open;
        self.copilot.settings.copilot_popup = self.copilot.popup;
    }

    /// Resets the floating Assistant popup geometry to its default bottom-right anchor.
    pub fn assistant_reset_popup_geometry(&mut self) {
        let mut geom = PopupGeometry {
            open: self.copilot.open,
            ..PopupGeometry::default()
        };
        geom.clamp_to_viewport(self.viewport_size.0 as f32, self.viewport_size.1 as f32);
        self.copilot.popup = geom;
        self.copilot.settings.copilot_popup = geom;
    }

    /// Persists the current Assistant popup geometry and prompt history to `settings.json`.
    pub fn assistant_save_popup_geometry(&mut self) {
        self.copilot.popup.open = self.copilot.open;
        self.copilot.settings.copilot_popup = self.copilot.popup;
        self.copilot.settings.studio.prompt_history = self.copilot.prompt_history.clone();
        let _ = self.copilot.settings.save_default();
    }

    /// Returns the workspace root directory for the Assistant (open project file's parent
    /// directory, falling back to the current working directory).
    #[must_use]
    pub fn assistant_workspace_root(&self) -> PathBuf {
        self.history
            .file_path
            .as_deref()
            .and_then(Path::parent)
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .or_else(|| std::env::current_dir().ok())
            .unwrap_or_else(std::env::temp_dir)
    }

    /// Attaches a pre-created [`SharedViewportBridge`](crate::viewport_bridge::SharedViewportBridge)
    /// to this [`StudioState`] so live UI sync and AXP screenshot capture share the same bridge.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn attach_viewport_bridge(&mut self, bridge: crate::viewport_bridge::SharedViewportBridge) {
        self.viewport_bridge = Some(bridge);
    }

    /// Returns the shared process-wide [`CalibrAxpHost`], lazily constructing it from live Studio
    /// state without re-evaluating B-Rep geometry if not yet initialized.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if AXP host initialization fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn ensure_axp_host(&mut self) -> Result<Arc<CalibrAxpHost>, AppError> {
        if let Some(host) = &self.axp_host {
            return Ok(Arc::clone(host));
        }
        let shared = self.viewport_bridge.clone().unwrap_or_else(|| {
            let bridge = crate::viewport_bridge::new_shared_bridge(self);
            self.viewport_bridge = Some(Arc::clone(&bridge));
            bridge
        });
        let viewport: Arc<dyn calibr::ai::ViewportHost> =
            Arc::new(crate::viewport_capture::LiveViewportHost::new(shared));
        let host = Arc::new(
            CalibrAxpHost::from_live_state(
                self.history.doc.clone(),
                self.last_eval.clone(),
                Some(viewport),
                self.live_controller.clone(),
            )
            .map_err(|err| AppError::Render(format!("AXP host init failed: {err}")))?,
        );
        host.attach_activity_bus(Arc::clone(&self.activity_bus));
        self.sync_live_axp_engine_on(&host);
        self.axp_host = Some(Arc::clone(&host));
        Ok(host)
    }

    /// Pushes an O(1) stamp-gated live Studio state sync into the shared [`CalibrAxpHost`] engine
    /// without triggering any B-Rep evaluation.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn sync_live_axp_engine(&self) {
        if let Some(host) = &self.axp_host {
            self.sync_live_axp_engine_on(host);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn sync_live_axp_engine_on(&self, host: &CalibrAxpHost) {
        if let Some(bridge) = &self.viewport_bridge {
            crate::viewport_bridge::sync_bridge(bridge, self);
            if let Ok(mut guard) = bridge.lock()
                && guard.studio_snapshot_provider.is_none()
            {
                guard.studio_state = Some(crate::viewport_bridge::snapshot_studio_state(self));
            }
        }
        let sim_study = serde_json::json!({
            "study_kind": self.sim_setup.study_kind.label(),
            "element_order": format!("{:?}", self.sim_setup.element_order),
            "material_id": self.sim_setup.material_id,
            "material_name": self.sim_setup.material_name,
            "youngs_modulus_mpa": self.sim_setup.youngs_modulus_mpa,
            "poissons_ratio": self.sim_setup.poissons_ratio,
            "yield_mpa": self.sim_setup.yield_mpa,
            "fixed_set": self.sim_setup.fixed_set,
            "load_set": self.sim_setup.load_set,
            "supports": self.sim_setup.supports,
            "loads": self.sim_setup.loads,
            "mesh_controls": self.sim_setup.mesh_controls,
            "active_support_idx": self.sim_setup.active_support_idx,
            "active_load_idx": self.sim_setup.active_load_idx,
            "min_fos": self.sim_setup.min_fos,
            "total_applied_load_n": self.sim_setup.total_applied_load_n,
            "total_reaction_n": self.sim_setup.total_reaction_n,
            "reaction_balance_residual_n": self.sim_setup.reaction_balance_residual_n,
            "net_applied_moment_nm": self.sim_setup.net_applied_moment_nm,
            "net_reaction_moment_nm": self.sim_setup.net_reaction_moment_nm,
            "moment_balance_residual_n_m": self.sim_setup.moment_balance_residual_n_m,
            "buckling_load_factor": self.sim_setup.buckling_load_factor,
            "modal_frequencies_hz": self.sim_setup.modal_frequencies_hz,
            "h_adaptive_steps": self.sim_setup.h_adaptive_steps,
            "possible_singularity": self.sim_setup.possible_singularity,
            "max_displacement_mm": self.sim_setup.last_fea_result.as_ref().map(|r| r.max_displacement_mm),
            "max_von_mises_mpa": self.sim_setup.last_fea_result.as_ref().map(|r| r.max_von_mises_mpa),
        });
        let sync = LiveEngineSync {
            doc: self.history.doc.clone(),
            evaluation: self.last_eval.clone(),
            sketches: self.active_sketches_map(),
            drawing_sheet: None,
            active_view: self.build_axp_active_view_snapshot(),
            selection_summary: self.build_axp_selection_summary(),
            undo_depth: self.history.undo_stack.undo_len(),
            redo_depth: self.history.undo_stack.redo_len(),
            doc_hash: self.history.doc.content_hash(),
            eval_revision: self.geometry_revision,
            scene_revision: self.scene_revision,
            sim_study: Some(sim_study),
        };
        let _ = host.engine().sync_from_live_state(sync);
    }

    /// Synchronizes `StudioState` from canonical `.calibr` CST text produced by the persistent
    /// Assistant `CalibrAxpHost`, re-parsing and rebuilding the 3D scene, feature tree, and
    /// parameter table when the CST differs from the active document.
    ///
    /// Returns `Ok(true)` when the document changed and was rebuilt, or `Ok(false)` if unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if parsing or parametric evaluation fails.
    pub fn sync_document_from_assistant_cst(&mut self, cst_source: &str) -> Result<bool, AppError> {
        if cst_source == self.history.doc.to_canonical_text() {
            return Ok(false);
        }
        let bbox_diag = |bbox: Option<([f64; 3], [f64; 3])>| -> Option<f64> {
            bbox.map(|(min, max)| {
                let dx = max[0] - min[0];
                let dy = max[1] - min[1];
                let dz = max[2] - min[2];
                (dx * dx + dy * dy + dz * dz).sqrt()
            })
        };
        let prev_diag = bbox_diag(self.scene.bounding_box());
        let prev_body_names: Vec<String> = self.bodies.iter().map(|b| b.label.clone()).collect();

        let parsed = CstDocument::parse(cst_source)?;
        let prev_history = self.history.clone();
        let prev_params = self.params.clone();
        let prev_last_eval = self.last_eval.clone();
        let prev_last_eval_digest = self.last_eval_digest;
        let prev_configs = self.configs.clone();
        let prev_active_config = self.active_config.clone();
        let prev_active_config_id = self.active_config_id;

        self.history
            .replace_document_undoable(parsed, "Assistant Edit");
        self.sync_configs_from_doc();
        self.last_eval = None;
        self.last_eval_digest = None;
        self.sync_params_from_history();
        if !self.history.doc.features().is_empty() {
            if let Err(err) = self.evaluate_and_sync_scene() {
                self.history = prev_history;
                self.params = prev_params;
                self.last_eval = prev_last_eval;
                self.last_eval_digest = prev_last_eval_digest;
                self.configs = prev_configs;
                self.active_config = prev_active_config;
                self.active_config_id = prev_active_config_id;
                return Err(err);
            }
            let new_diag = bbox_diag(self.scene.bounding_box());
            let new_body_names: Vec<String> = self.bodies.iter().map(|b| b.label.clone()).collect();
            let diag_shifted = match (prev_diag, new_diag) {
                (None, Some(_)) => true,
                (Some(prev), Some(next)) if prev <= 1e-6 => next > 1e-6,
                (Some(prev), Some(next)) => {
                    let ratio = next / prev;
                    !(0.7..=1.35).contains(&ratio)
                }
                _ => false,
            };
            if !self.scene.bodies.is_empty() && (diag_shifted || prev_body_names != new_body_names)
            {
                let _ = self.fit_all();
            }
        } else {
            self.features.clear();
            self.bodies.clear();
            self.scene.bodies.clear();
            self.bump_geometry_revision();
        }
        Ok(true)
    }

    /// Starts a fresh Assistant conversation thread without closing the popup,
    /// resetting the persistent harness session and removing `default.rkyv`.
    pub fn assistant_new_thread(&mut self) {
        self.copilot.messages.clear();
        self.copilot.active_tool_traces.clear();
        self.copilot.attached_mentions.clear();
        self.copilot.mention_picker_open = false;
        self.copilot.prompt_history_idx = None;
        self.copilot.unsent_draft.clear();
        self.copilot.context_note = None;
        self.copilot.live_status_label = None;
        self.copilot.turn_started_at = None;
        self.copilot
            .update_context_budget(0, self.copilot.context_limit_tokens, 0);
        self.copilot.sync_context_limit_from_settings();
        self.copilot_discard_pending_patch();

        #[cfg(not(target_arch = "wasm32"))]
        {
            let session_path = default_session_rkyv_path();
            let _ = std::fs::remove_file(&session_path);
            if let Ok(mut guard) = self.assistant_runtime.try_lock() {
                if let Some(rt_state) = guard.as_mut() {
                    rt_state.harness = AssistantHarness::new();
                    let _ = std::fs::remove_file(&rt_state.session_path);
                }
            } else if let Ok(rt) = shared_axp_tokio_rt() {
                let runtime_arc = Arc::clone(&self.assistant_runtime);
                rt.spawn(async move {
                    let mut guard = runtime_arc.lock().await;
                    if let Some(rt_state) = guard.as_mut() {
                        rt_state.harness = AssistantHarness::new();
                        let _ = std::fs::remove_file(&rt_state.session_path);
                    }
                });
            }
        }
    }

    /// Returns a concise label for the currently active Studio item shown in the Assistant context bar.
    #[must_use]
    pub fn assistant_active_item_label(&self) -> String {
        if let Some(feat) = self.features.iter().find(|f| f.is_selected) {
            return feat.label.clone();
        }
        if !self.selection_label.is_empty() && self.selection_label != "0 selected" {
            let trimmed = self
                .selection_label
                .strip_prefix("Feature: ")
                .or_else(|| self.selection_label.strip_prefix("Body: "))
                .unwrap_or(&self.selection_label);
            return trimmed.to_owned();
        }
        if let Some(&bid) = self.scene.selection.selected_bodies.iter().next() {
            if let Some(body) = self.bodies.iter().find(|b| b.id == bid.0) {
                return body.label.clone();
            }
            return format!("Body {}", bid.0);
        }
        if let Some(body) = self.bodies.first() {
            return body.label.clone();
        }
        self.doc_title.clone()
    }

    /// Builds a structured live context summary injected before every BYOK Assistant turn.
    #[must_use]
    pub fn assistant_active_context_summary(&self) -> String {
        use std::fmt::Write as _;

        let mut out = String::new();
        let _ = writeln!(out, "[Active Studio Context]");
        let file_path_str = self
            .history
            .file_path
            .as_ref()
            .map_or_else(|| "(unsaved)".to_owned(), |p| p.display().to_string());
        let _ = writeln!(out, "Document: {} | Path: {file_path_str}", self.doc_title);
        let _ = writeln!(
            out,
            "Workbench: {} | Units: {} | Active Config: {}",
            self.workspace.label(),
            self.unit_label,
            self.active_config
        );

        // Active selection details (features, bodies, faces, edges)
        let selected_features: Vec<String> = self
            .features
            .iter()
            .filter(|f| f.is_selected)
            .map(|f| format!("{} (#{})", f.label, f.id))
            .collect();
        let mut selected_bodies: Vec<String> = self
            .scene
            .selection
            .selected_bodies
            .iter()
            .map(|bid| {
                let name = self
                    .bodies
                    .iter()
                    .find(|b| b.id == bid.0)
                    .map_or("Body", |b| b.label.as_str());
                format!("{name} (#{})", bid.0)
            })
            .collect();
        if selected_bodies.is_empty() {
            let active_bid = self.active_body_id();
            if let Some(body) = self.bodies.iter().find(|b| b.id == active_bid.0) {
                selected_bodies.push(format!("{} (#{})", body.label, body.id));
            }
        }
        let selected_faces: Vec<String> = self
            .scene
            .selection
            .selected_faces
            .iter()
            .map(|(bid, fid)| format!("Face {} (Body {})", fid.index(), bid.0))
            .collect();
        let selected_edges: Vec<String> = self
            .scene
            .selection
            .selected_edges
            .iter()
            .map(|(bid, eid)| format!("Edge {} (Body {})", eid.index(), bid.0))
            .collect();

        let _ = writeln!(
            out,
            "Active Item: {} | Selection: {}",
            self.assistant_active_item_label(),
            self.selection_label
        );
        if !selected_features.is_empty() {
            let _ = writeln!(out, "Selected Features: {}", selected_features.join(", "));
        }
        if !selected_bodies.is_empty() {
            let _ = writeln!(out, "Active Bodies: {}", selected_bodies.join(", "));
        }
        if !selected_faces.is_empty() {
            let _ = writeln!(out, "Selected Faces: {}", selected_faces.join(", "));
        }
        if !selected_edges.is_empty() {
            let _ = writeln!(out, "Selected Edges: {}", selected_edges.join(", "));
        }

        // Full ordered feature tree history
        let doc_features = self.history.doc.features();
        let kind_by_id: BTreeMap<u64, &str> = doc_features
            .iter()
            .map(|f| (f.id.0, f.kind.as_str()))
            .collect();
        if !self.features.is_empty() {
            let _ = writeln!(out, "Feature History ({}):", self.features.len());
            for (idx, row) in self.features.iter().enumerate() {
                let kind = kind_by_id.get(&row.id).copied().unwrap_or("feature");
                let mut flags = Vec::new();
                if row.suppressed {
                    flags.push("suppressed");
                }
                if row.rolled_back {
                    flags.push("rolled-back");
                }
                if row.has_error {
                    flags.push("error");
                }
                if flags.is_empty() {
                    let _ = writeln!(out, "  {}. #{} [{}] {}", idx + 1, row.id, kind, row.label);
                } else {
                    let _ = writeln!(
                        out,
                        "  {}. #{} [{}] {} ({})",
                        idx + 1,
                        row.id,
                        kind,
                        row.label,
                        flags.join(", ")
                    );
                }
            }
        } else if !doc_features.is_empty() {
            let _ = writeln!(out, "Feature History ({}):", doc_features.len());
            for (idx, feat) in doc_features.iter().enumerate() {
                if feat.suppressed {
                    let _ = writeln!(
                        out,
                        "  {}. #{} [{}] {} (suppressed)",
                        idx + 1,
                        feat.id.0,
                        feat.kind,
                        feat.name
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "  {}. #{} [{}] {}",
                        idx + 1,
                        feat.id.0,
                        feat.kind,
                        feat.name
                    );
                }
            }
        } else {
            let _ = writeln!(out, "Feature History (0): none");
        }

        // Full parameter table
        if !self.params.is_empty() {
            let _ = writeln!(out, "Parameters ({}):", self.params.len());
            for param in &self.params {
                let expr = param.expr.trim();
                let val = param.value.trim();
                let display = if !expr.is_empty() { expr } else { val };
                let _ = writeln!(out, "  {} = {}", param.name, display);
            }
        } else {
            let doc_params = self.history.doc.params();
            if !doc_params.is_empty() {
                let _ = writeln!(out, "Parameters ({}):", doc_params.len());
                for param in doc_params {
                    let _ = writeln!(out, "  {} = {}", param.name, param.expr);
                }
            } else {
                let _ = writeln!(out, "Parameters (0): none");
            }
        }

        // Workspace sibling CAD files (up to 30 entries)
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(parent_dir) = self.history.file_path.as_deref().and_then(Path::parent)
            && let Ok(entries) = std::fs::read_dir(parent_dir)
        {
            let mut siblings: Vec<String> = Vec::new();
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_ascii_lowercase);
                if matches!(
                    ext.as_deref(),
                    Some("calibr" | "step" | "fcstd" | "3dm" | "f3d" | "stl")
                ) && let Some(fname) = path.file_name().and_then(|n| n.to_str())
                {
                    siblings.push(fname.to_owned());
                }
            }
            siblings.sort();
            siblings.truncate(30);
            if !siblings.is_empty() {
                let _ = writeln!(
                    out,
                    "Workspace CAD Files ({}): {}",
                    siblings.len(),
                    siblings.join(", ")
                );
            }
        }

        out.trim_end().to_owned()
    }

    /// Attaches a dragged or clicked sidebar entity as a `@mention` chip in Assistant chat,
    /// opening the Assistant on the `Chat` tab without duplicating existing mentions.
    pub fn assistant_attach_dragged_item(&mut self, item: SidebarDragItem) -> String {
        let mention = item.mention_token();
        self.sidebar_drag_item = None;
        self.copilot.open = true;
        self.copilot.detached = false;
        self.copilot.active_tab = CopilotTab::Chat;
        self.copilot
            .popup
            .clamp_to_viewport(self.viewport_size.0 as f32, self.viewport_size.1 as f32);
        self.copilot.popup.open = true;
        self.copilot.settings.copilot_popup = self.copilot.popup;

        if !self.copilot.attached_mentions.iter().any(|m| m == &mention) {
            self.copilot.attached_mentions.push(mention.clone());
        }
        let already_in_input = self
            .copilot
            .prompt_input
            .split_whitespace()
            .any(|tok| tok == mention);
        if !already_in_input {
            self.copilot_insert_mention(&mention);
        }
        mention
    }

    /// Removes a previously attached `@mention` chip from the Assistant chat context bar.
    pub fn assistant_remove_attached_mention(&mut self, mention: &str) {
        self.copilot.attached_mentions.retain(|m| m != mention);
    }

    /// Navigates submitted `prompt_history` on `Up` (`up = true`) or `Down` (`up = false`),
    /// preserving any unsent draft when entering history recall.
    pub fn assistant_recall_history(&mut self, up: bool) {
        let len = self.copilot.prompt_history.len();
        if len == 0 {
            return;
        }
        if up {
            match self.copilot.prompt_history_idx {
                None => {
                    self.copilot.unsent_draft = self.copilot.prompt_input.clone();
                    let idx = len - 1;
                    self.copilot.prompt_history_idx = Some(idx);
                    if let Some(entry) = self.copilot.prompt_history.get(idx) {
                        self.copilot.prompt_input = entry.clone();
                    }
                }
                Some(idx) => {
                    let next = idx.saturating_sub(1);
                    self.copilot.prompt_history_idx = Some(next);
                    if let Some(entry) = self.copilot.prompt_history.get(next) {
                        self.copilot.prompt_input = entry.clone();
                    }
                }
            }
        } else if let Some(idx) = self.copilot.prompt_history_idx {
            if idx + 1 < len {
                let next = idx + 1;
                self.copilot.prompt_history_idx = Some(next);
                if let Some(entry) = self.copilot.prompt_history.get(next) {
                    self.copilot.prompt_input = entry.clone();
                }
            } else {
                self.copilot.prompt_history_idx = None;
                self.copilot.prompt_input = self.copilot.unsent_draft.clone();
            }
        }
    }

    /// Switches the active BYOK provider profile in the Assistant Settings tab.
    pub fn assistant_select_profile(&mut self, profile_id: &str) {
        if self.copilot.settings.profiles.contains_key(profile_id) {
            self.copilot.settings.active_profile_id = profile_id.to_owned();
            self.copilot.api_key_editing = false;
            self.copilot.api_key_draft.clear();
            self.copilot.context_limit_draft.clear();
            self.copilot.connection_status = ConnectionStatus::Idle;
            self.copilot.settings_feedback = None;
            self.copilot.sync_context_limit_from_settings();
        }
    }

    /// Validates and atomically persists Assistant provider settings (`0600` on Unix).
    ///
    /// # Errors
    ///
    /// Returns a diagnostic string if `base_url` is invalid or disk persistence fails.
    pub fn assistant_save_settings(&mut self) -> Result<(), String> {
        let active_id = self.copilot.settings.active_profile_id.clone();
        if self.copilot.api_key_editing {
            let replacement = self.copilot.api_key_draft.trim().to_owned();
            if let Some(profile) = self.copilot.settings.profiles.get_mut(&active_id) {
                profile.api_key = replacement;
            }
            self.copilot.api_key_editing = false;
            self.copilot.api_key_draft.clear();
        }
        if let Some(profile) = self.copilot.settings.profiles.get_mut(&active_id) {
            let draft = self.copilot.context_limit_draft.trim();
            if !draft.is_empty() {
                let parsed = draft.parse::<usize>().map_err(|_| {
                    format!(
                        "invalid Context Limit `{draft}`: expected integer >= {MIN_CONTEXT_WINDOW_TOKENS}"
                    )
                })?;
                profile.context_window_tokens = parsed;
            }
            profile.context_window_tokens =
                profile.context_window_tokens.max(MIN_CONTEXT_WINDOW_TOKENS);
            self.copilot.context_limit_draft = profile.context_window_tokens.to_string();
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(profile) = self.copilot.settings.profiles.get(&active_id) {
            validate_base_url(&profile.base_url).map_err(|err| err.to_string())?;
        }
        self.copilot.sync_context_limit_from_settings();
        self.copilot.popup.open = self.copilot.open;
        self.copilot.settings.copilot_popup = self.copilot.popup;
        self.copilot.settings.studio.prompt_history = self.copilot.prompt_history.clone();
        self.copilot.settings.save_default()?;
        self.copilot.settings_feedback = Some((false, "Settings saved securely.".to_owned()));
        Ok(())
    }

    /// Builds a [`SelectionSummary`] snapshot from the active Studio selection for `CadSessionEngine`.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn build_axp_selection_summary(&self) -> SelectionSummary {
        let feature_ids: Vec<u64> = self
            .features
            .iter()
            .filter(|f| f.is_selected)
            .map(|f| f.id)
            .collect();
        let mut body_ids: Vec<u64> = self
            .scene
            .selection
            .selected_bodies
            .iter()
            .map(|b| b.0)
            .collect();
        if body_ids.is_empty() {
            for &(bid, _) in &self.scene.selection.selected_faces {
                if !body_ids.contains(&bid.0) {
                    body_ids.push(bid.0);
                }
            }
            for &(bid, _) in &self.scene.selection.selected_edges {
                if !body_ids.contains(&bid.0) {
                    body_ids.push(bid.0);
                }
            }
        }
        let mut entity_labels = Vec::new();
        if !self.selection_label.is_empty() && self.selection_label != "0 selected" {
            entity_labels.push(self.selection_label.clone());
        }
        let faces: Vec<[u64; 2]> = self
            .scene
            .selection
            .selected_faces
            .iter()
            .map(|&(bid, fid)| [bid.0, u64::from(fid.index())])
            .collect();
        let edges: Vec<[u64; 2]> = self
            .scene
            .selection
            .selected_edges
            .iter()
            .map(|&(bid, eid)| [bid.0, u64::from(eid.index())])
            .collect();
        SelectionSummary {
            feature_ids,
            body_ids,
            entity_labels,
            faces,
            edges,
        }
    }

    /// Builds an [`ActiveViewSnapshot`] from the live Studio workspace, viewport camera,
    /// shading mode, section planes, exploded view, open inspector panel, sketch DOF,
    /// simulation study, and drawing sheet.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn build_axp_active_view_snapshot(&self) -> ActiveViewSnapshot {
        let workspace = match self.workspace {
            WorkspaceMode::Part => "Modeling",
            WorkspaceMode::Surface => "Surface",
            WorkspaceMode::Sketch => "Sketch",
            WorkspaceMode::Assembly => "Assembly",
            WorkspaceMode::Drawing => "Drawing",
            WorkspaceMode::SheetMetal => "SheetMetal",
            WorkspaceMode::Sim => "Simulation",
            WorkspaceMode::Cam => "CAM",
            WorkspaceMode::Motion => "Motion",
            WorkspaceMode::Inspect => "Inspect",
            WorkspaceMode::Render => "Render",
        }
        .to_owned();

        let shading = match self.scene.shading {
            ShadingMode::ShadedWithEdges => "ShadedWithEdges",
            ShadingMode::Wireframe => "Wireframe",
            ShadingMode::HiddenLine => "HiddenLine",
            ShadingMode::Zebra => "Zebra",
            ShadingMode::Curvature => "Curvature",
            ShadingMode::DraftAngle => "DraftAngle",
            ShadingMode::RealisticPbr => "RealisticPbr",
        }
        .to_owned();

        let projection = match self.scene.camera.projection {
            ProjectionMode::Perspective => "Perspective",
            ProjectionMode::Orthographic => "Orthographic",
        }
        .to_owned();

        let eye = self.scene.camera.eye;
        let target = self.scene.camera.target;
        let dx = eye[0] - target[0];
        let dy = eye[1] - target[1];
        let dz = eye[2] - target[2];
        let len = (dx * dx + dy * dy + dz * dz).sqrt();
        let view_label = if len > 1e-6 {
            let dir = [dx / len, dy / len, dz / len];
            let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let inv_sqrt3 = 1.0 / 3.0_f64.sqrt();
            let iso = [inv_sqrt3, -inv_sqrt3, inv_sqrt3];
            if dot(dir, [0.0, -1.0, 0.0]) > 0.985 {
                "Front"
            } else if dot(dir, [0.0, 1.0, 0.0]) > 0.985 {
                "Back"
            } else if dot(dir, [-1.0, 0.0, 0.0]) > 0.985 {
                "Left"
            } else if dot(dir, [1.0, 0.0, 0.0]) > 0.985 {
                "Right"
            } else if dot(dir, [0.0, 0.0, 1.0]) > 0.985 {
                "Top"
            } else if dot(dir, [0.0, 0.0, -1.0]) > 0.985 {
                "Bottom"
            } else if dot(dir, iso) > 0.985 {
                "Isometric"
            } else {
                "Custom"
            }
        } else {
            "Isometric"
        }
        .to_owned();

        let section_plane = self
            .scene
            .section
            .planes
            .iter()
            .find(|p| p.enabled)
            .map(|p| {
                let (ax, ay, az) = (p.normal[0].abs(), p.normal[1].abs(), p.normal[2].abs());
                if ax > 0.9 {
                    format!("YZ @ {:.1} mm", p.origin[0])
                } else if ay > 0.9 {
                    format!("XZ @ {:.1} mm", p.origin[1])
                } else if az > 0.9 {
                    format!("XY @ {:.1} mm", p.origin[2])
                } else {
                    format!(
                        "Plane @ ({:.1}, {:.1}, {:.1}) mm",
                        p.origin[0], p.origin[1], p.origin[2]
                    )
                }
            });

        let exploded_pct = if self.exploded_view {
            (self.explode_factor.clamp(0.0, 1.0) * 100.0) as f32
        } else {
            0.0
        };

        let open_panel = match &self.inspector {
            InspectorPanel::Hidden => None,
            InspectorPanel::FeatureEdit { title, .. } => Some(format!("FeatureEdit:{title}")),
            InspectorPanel::FeatureBuilder(fb) => {
                Some(format!("FeatureBuilder:{}", fb.kind.title()))
            }
            InspectorPanel::DirectEdit { op_name, .. } => Some(format!("DirectEdit:{op_name}")),
            InspectorPanel::HealReport(_) => Some("HealReport".to_owned()),
            InspectorPanel::Measure(_) => Some("Measure".to_owned()),
            InspectorPanel::CstDiff { .. } => Some("CstDiff".to_owned()),
            InspectorPanel::ErrorDetail { .. } => Some("ErrorDetail".to_owned()),
            InspectorPanel::ModelStoreDrawer { .. } => Some("ModelStore".to_owned()),
            InspectorPanel::ExportModal { .. } => Some("ExportModal".to_owned()),
            InspectorPanel::SimSetup => Some("Simulation".to_owned()),
            InspectorPanel::DesignStudy => Some("DesignStudy".to_owned()),
            InspectorPanel::SurfaceKnit { .. } => Some("SurfaceKnit".to_owned()),
            InspectorPanel::MoldTooling(_) => Some("MoldTooling".to_owned()),
            InspectorPanel::ExplodedView => Some("ExplodedView".to_owned()),
            InspectorPanel::RenderStudio => Some("RenderStudio".to_owned()),
            InspectorPanel::Ergonomics => Some("Ergonomics".to_owned()),
            InspectorPanel::PrintPreflight => Some("PrintPreflight".to_owned()),
            InspectorPanel::CamSetup => Some("CamSetup".to_owned()),
            InspectorPanel::MotionSetup => Some("MotionSetup".to_owned()),
            InspectorPanel::AssemblyBom => Some("AssemblyBom".to_owned()),
            InspectorPanel::AssemblyInterference => Some("AssemblyInterference".to_owned()),
            InspectorPanel::DrawingSetup => Some("DrawingSetup".to_owned()),
            InspectorPanel::ToolSetup(ts) => Some(format!("ToolSetup:{}", ts.kind.title())),
        };

        let active_sketch_dof = if let Some((sk, _)) = self.active_sketch.as_ref() {
            let cached = self.cached_sketch_dof.lock().ok().and_then(|g| {
                g.and_then(|(rev, dof)| (rev == self.sketch_revision).then_some(dof))
            });
            if let Some(dof) = cached {
                dof
            } else {
                let computed = analyze_sketch(sk, 1e-6).ok().map(|diag| diag.dof.remaining);
                if let Ok(mut guard) = self.cached_sketch_dof.lock() {
                    *guard = Some((self.sketch_revision, computed));
                }
                computed
            }
        } else {
            None
        };

        let active_sim_study = if self.workspace == WorkspaceMode::Sim
            || matches!(self.inspector, InspectorPanel::SimSetup)
        {
            Some(format!(
                "{:?} ({})",
                self.sim_setup.study_kind, self.sim_setup.material_name
            ))
        } else {
            None
        };

        let active_drawing_sheet =
            if self.scene.drawing_sheet.is_some() || self.workspace == WorkspaceMode::Drawing {
                self.paper_sheets
                    .get(self.active_sheet_index)
                    .map(|s| s.name.clone())
                    .or_else(|| Some("Sheet 1".to_owned()))
            } else {
                None
            };

        let profile = self.active_profile.label().to_owned();
        let active_viewer =
            if self.workspace == WorkspaceMode::Drawing || self.scene.drawing_sheet.is_some() {
                "2D Drawing Sheet"
            } else if self.workspace == WorkspaceMode::Sketch || self.active_sketch.is_some() {
                "2D Sketch"
            } else if self.workspace == WorkspaceMode::SheetMetal
                && self
                    .last_eval
                    .as_ref()
                    .is_some_and(|ev| !ev.flat_patterns.is_empty())
            {
                "Sheet Metal Flat Pattern"
            } else if self.workspace == WorkspaceMode::Sim {
                "Simulation Contours"
            } else if self.workspace == WorkspaceMode::Inspect {
                "Inspection View"
            } else {
                "3D Viewport"
            }
            .to_owned();

        ActiveViewSnapshot {
            profile,
            workspace,
            active_viewer,
            shading,
            view_label,
            projection,
            section_plane,
            exploded_pct,
            open_panel,
            active_sketch_dof,
            active_sim_study,
            active_drawing_sheet,
            eye_mm: eye,
            target_mm: target,
            up: self.scene.camera.up,
        }
    }

    /// Applies a queued [`CameraCommand`] emitted by `calibr.view.camera` to the live 3D camera.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn apply_assistant_camera_command(&mut self, cmd: &CameraCommand) {
        let aspect =
            f64::from(self.viewport_size.0.max(1)) / f64::from(self.viewport_size.1.max(1));

        let focused_bbox = cmd.focus_body_id.and_then(|bid| {
            let body = self.scene.bodies.get(&BodyId(bid))?;
            let mut bmin = [f64::INFINITY; 3];
            let mut bmax = [f64::NEG_INFINITY; 3];
            let mut any = false;
            for &p in &body.mesh.welded_positions {
                any = true;
                for k in 0..3 {
                    bmin[k] = bmin[k].min(p[k]);
                    bmax[k] = bmax[k].max(p[k]);
                }
            }
            if any && bmin[0].is_finite() && bmax[0].is_finite() {
                Some((bmin, bmax))
            } else {
                None
            }
        });

        let target_bbox = focused_bbox.or_else(|| self.scene.bounding_box());
        let mut is_fit_preset = false;

        if let Some(ref preset) = cmd.preset {
            match preset.trim().to_ascii_lowercase().as_str() {
                "iso" => self
                    .scene
                    .camera
                    .snap_view(StandardView::Isometric, target_bbox),
                "front" => self
                    .scene
                    .camera
                    .snap_view(StandardView::Front, target_bbox),
                "back" => self.scene.camera.snap_view(StandardView::Back, target_bbox),
                "left" => self.scene.camera.snap_view(StandardView::Left, target_bbox),
                "right" => self
                    .scene
                    .camera
                    .snap_view(StandardView::Right, target_bbox),
                "top" => self.scene.camera.snap_view(StandardView::Top, target_bbox),
                "bottom" => self
                    .scene
                    .camera
                    .snap_view(StandardView::Bottom, target_bbox),
                "fit" => {
                    is_fit_preset = true;
                }
                _ => {}
            }
        }

        if (focused_bbox.is_some() || is_fit_preset)
            && let Some((bmin, bmax)) = target_bbox
        {
            self.scene.camera.fit_bounds(bmin, bmax, aspect);
        }

        if cmd.orbit_yaw_deg.is_some() || cmd.orbit_pitch_deg.is_some() {
            let yaw_rad = cmd.orbit_yaw_deg.unwrap_or(0.0).to_radians();
            let pitch_rad = cmd.orbit_pitch_deg.unwrap_or(0.0).to_radians();
            self.scene.camera.orbit(yaw_rad, pitch_rad);
        }

        if let Some(zf) = cmd.zoom_factor
            && zf.is_finite()
            && zf > 0.0
        {
            let clamped = zf.clamp(0.2, 5.0);
            self.scene
                .camera
                .zoom_toward_cursor(0.0, 0.0, 1.0 / clamped);
        }

        self.bump_scene_revision();
    }

    /// Converts the current Assistant transcript into OpenAI-compatible [`ChatTurn`] history.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn build_axp_chat_history(&self) -> Vec<ChatTurn> {
        self.copilot
            .messages
            .iter()
            .map(|m| ChatTurn {
                role: if m.is_user {
                    "user".to_owned()
                } else {
                    "assistant".to_owned()
                },
                content: m.text.clone(),
            })
            .collect()
    }
}
