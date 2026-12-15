//! `StudioState` document evaluation and caching.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use cadr::brep::TessellationLod;
use calibr::features::{BodyRole, EvaluatorConfig, RegenCacheStats, evaluate_document_with_store};
use calibr::model::BodyId;
use calibr::sketch::Sketch2d;

use super::palette::icon_for_feature_kind;
use super::{BodyTreeRow, FeatureTreeRow, StudioState};
use crate::document::default_material_for_index;
use crate::error::AppError;

impl StudioState {
    pub(crate) fn active_sketches_map(&self) -> BTreeMap<String, Sketch2d> {
        let mut map = BTreeMap::new();
        for feat in self.history.doc.features() {
            if feat.kind.eq_ignore_ascii_case("sketch")
                && let Some(raw) = feat.params.get("sketch_json")
                && let Some(json) = unquote_cst_string(raw)
                && let Ok(sk) = serde_json::from_str::<Sketch2d>(&json)
            {
                map.insert(feat.name.clone(), sk.clone());
                if let Some(alias) = feat.params.get("name")
                    && let Some(clean_alias) = unquote_cst_string(alias)
                    && !clean_alias.is_empty()
                {
                    map.insert(clean_alias, sk);
                }
            }
        }
        if let Some((ref sketch, _)) = self.active_sketch
            && !sketch.segments.is_empty()
        {
            map.insert("active_sketch".to_string(), sketch.clone());
            for feat in self.history.doc.features() {
                if feat.kind.eq_ignore_ascii_case("sketch") && !map.contains_key(&feat.name) {
                    map.insert(feat.name.clone(), sketch.clone());
                }
                if let Some(sk_name) = feat.params.get("sketch") {
                    let clean = sk_name.trim().trim_matches('"');
                    if !clean.is_empty() && !map.contains_key(clean) {
                        map.insert(clean.to_string(), sketch.clone());
                    }
                }
            }
        }
        map
    }

    /// Evaluates `self.history.doc` incrementally through `evaluate_document_with_store`,
    /// recording rebuild timing and cache hit/miss stats, and updates `self.scene` while
    /// preserving the active camera and rebuilding `SceneBvh` only when the geometry digest changes.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if parametric evaluation or tessellation fails.
    pub fn evaluate_and_sync_scene(&mut self) -> Result<RegenCacheStats, AppError> {
        let t0 = Instant::now();
        let active_sketches = self.active_sketches_map();
        let cfg = EvaluatorConfig::default();

        let (eval, stats) = if let Some(store) = self.ensure_cache_store() {
            evaluate_document_with_store(
                &self.history.doc,
                self.active_config_id,
                &active_sketches,
                &store,
                &cfg,
            )?
        } else {
            let eval = calibr::features::evaluate_document(
                &self.history.doc,
                self.active_config_id,
                &active_sketches,
                &cfg,
            )?;
            (eval, RegenCacheStats::default())
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_regen_ms = Some(elapsed_ms);
        self.last_cache_stats = Some(stats.clone());
        self.fps_label = format!("{elapsed_ms:.1} ms");

        // Skip mesh replacement and BVH invalidation when the evaluated content digest is unchanged.
        if self.last_eval_digest == Some(eval.digest)
            && !self.scene.bodies.is_empty()
            && self
                .assembly_components
                .keys()
                .all(|bid| self.scene.bodies.contains_key(bid))
        {
            self.last_eval = Some(Arc::new(eval));
            return Ok(stats);
        }

        let prev_materials: BTreeMap<BodyId, (calibr::view::DisplayMaterial, bool)> = self
            .scene
            .bodies
            .iter()
            .map(|(&bid, b)| (bid, (b.material, b.visible)))
            .collect();

        let prev_selected_feature = self.features.iter().find(|f| f.is_selected).map(|f| f.id);

        self.scene.bodies.clear();
        self.scene.scalar_legend = None;
        self.exploded_offsets.clear();
        self.exploded_base_positions.clear();
        self.kinematic_base_meshes.clear();
        self.motion.playing = false;
        self.motion.playback_step = 0;
        self.motion.result = None;
        self.motion.base_meshes.clear();
        self.cam.program = None;
        self.cam.dexel_grid = None;
        self.cam.gouge_report = None;
        self.cam.collision_report = None;
        if self.workspace == super::WorkspaceMode::Cam
            || self.inspector == super::InspectorPanel::CamSetup
        {
            self.overlay_3d_lines.clear();
            self.scene.overlay_meshes.clear();
        }
        self.bodies.clear();
        self.hole_bodies.clear();

        for (idx, (&bid, body_state)) in eval.bodies.iter().enumerate() {
            let (mat, visible) = prev_materials
                .get(&bid)
                .copied()
                .unwrap_or_else(|| (default_material_for_index(idx), true));
            let is_open_surface = body_state.open_shell.is_some();
            if is_open_surface
                && let Some(solid_rec) = body_state.solid.model.solids.get(body_state.solid.solid)
            {
                self.scene.add_shell(
                    bid,
                    body_state.name.clone(),
                    &body_state.solid.model,
                    solid_rec.outer_shell,
                    TessellationLod::Fine,
                    mat,
                )?;
            } else {
                self.scene.add_solid(
                    bid,
                    body_state.name.clone(),
                    &body_state.solid.model,
                    body_state.solid.solid,
                    TessellationLod::Fine,
                    mat,
                )?;
            }
            if let Some(sb) = self.scene.bodies.get_mut(&bid) {
                sb.visible = visible;
            }
            if body_state.role == BodyRole::Hole {
                self.hole_bodies.insert(bid.0);
            }
            self.bodies.push(BodyTreeRow {
                id: bid.0,
                label: body_state.name.clone(),
                is_open_surface,
                visible,
                color_hex: [
                    (mat.base_rgb[0] * 255.0) as u8,
                    (mat.base_rgb[1] * 255.0) as u8,
                    (mat.base_rgb[2] * 255.0) as u8,
                ],
            });
        }

        let comp_snapshot: Vec<(BodyId, super::AssemblyComponentRecord)> = self
            .assembly_components
            .iter()
            .map(|(&bid, rec)| (bid, rec.clone()))
            .collect();
        for (body_idx, (bid, rec)) in (eval.bodies.len()..).zip(comp_snapshot) {
            let (mat, visible) = prev_materials
                .get(&bid)
                .copied()
                .unwrap_or_else(|| (default_material_for_index(body_idx), true));
            self.scene.add_solid(
                bid,
                rec.name.clone(),
                &rec.solid.model,
                rec.solid.solid,
                TessellationLod::Fine,
                mat,
            )?;
            if let Some(sb) = self.scene.bodies.get_mut(&bid) {
                sb.visible = visible;
                sb.is_fastener = rec.is_fastener;
            }
            self.bodies.push(BodyTreeRow {
                id: bid.0,
                label: rec.name,
                is_open_surface: false,
                visible,
                color_hex: [
                    (mat.base_rgb[0] * 255.0) as u8,
                    (mat.base_rgb[1] * 255.0) as u8,
                    (mat.base_rgb[2] * 255.0) as u8,
                ],
            });
        }

        // Re-apply persisted SE(3) transforms so mated assembly poses survive document re-evaluation.
        let persisted_poses: Vec<(BodyId, calibr::assembly::Se3)> = self
            .assembly_instance_transforms
            .iter()
            .map(|(&bid, &pose)| (bid, pose))
            .collect();
        for (bid, pose) in persisted_poses {
            let is_identity = pose.trans.iter().all(|v| v.abs() <= 1e-9)
                && (pose.rot[0][0] - 1.0).abs() <= 1e-9
                && (pose.rot[1][1] - 1.0).abs() <= 1e-9
                && (pose.rot[2][2] - 1.0).abs() <= 1e-9;
            if !is_identity {
                let _ = self.transform_scene_body_se3(bid, pose);
            }
        }

        let doc_features = self.history.doc.features();
        let rollback_fid = self.history.doc.header().rollback;
        if !doc_features.is_empty() {
            let mut next_rollback_idx = None;
            let mut past_rollback = false;
            self.features = doc_features
                .into_iter()
                .enumerate()
                .map(|(idx, f)| {
                    let rolled_back =
                        past_rollback || (eval.skipped_features.contains(&f.id) && !f.suppressed);
                    if rollback_fid == Some(f.id) {
                        next_rollback_idx = Some(idx);
                        past_rollback = true;
                    }
                    FeatureTreeRow {
                        id: f.id.0,
                        body_id: f.body.map(|b| b.0),
                        icon: icon_for_feature_kind(&f.kind),
                        label: f.name.clone(),
                        suppressed: f.suppressed,
                        rolled_back,
                        has_error: false,
                        is_selected: prev_selected_feature == Some(f.id.0),
                    }
                })
                .collect();
            self.rollback_index = next_rollback_idx;
        } else {
            self.features.clear();
            self.rollback_index = None;
        }

        self.last_eval_digest = Some(eval.digest);
        self.last_eval = Some(Arc::new(eval));
        self.mesh_rebuild_count = self.mesh_rebuild_count.saturating_add(1);
        self.sketch_dof_label = if stats.cache_hits > 0 {
            format!("Regen {elapsed_ms:.1} ms · {} cached", stats.cache_hits)
        } else {
            format!("Regen {elapsed_ms:.1} ms · Manifold OK")
        };
        if self.exploded_view && self.explode_factor > 1e-6 {
            self.apply_explode_state();
        } else {
            self.bump_geometry_revision();
        }
        #[cfg(not(target_arch = "wasm32"))]
        self.sync_live_axp_engine();
        Ok(stats)
    }
}

pub(crate) fn quote_cst_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

pub(crate) fn unquote_cst_string(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if !trimmed.starts_with('"') || !trimmed.ends_with('"') || trimmed.len() < 2 {
        return Some(trimmed.to_owned());
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut escaped = false;
    for ch in inner.chars() {
        if escaped {
            match ch {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '\\' => out.push('\\'),
                '"' => out.push('"'),
                other => {
                    out.push('\\');
                    out.push(other);
                }
            }
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else {
            out.push(ch);
        }
    }
    Some(out)
}
