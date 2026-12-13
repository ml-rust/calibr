//! Lazy AXP [`StateProvider`] and URI revision tracking for [`CadSessionEngine`].

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, PoisonError, RwLock, Weak};

use axp_core::StateProvider;
use axp_proto::{StateEntry, StateSummary};
use cadr::brep::{
    CurveKind, EdgeSignature, EntityKind, FaceSignature, LocalRole, PersistentRef, SurfaceKind,
};
use calibr::draw::DrawingSheet;
use calibr::features::PartEvaluation;
use calibr::model::CstDocument;
use calibr::sketch::{Sketch2d, analyze_sketch};
use serde_json::{Value, json};

use crate::engine::{
    ActiveViewSnapshot, CAD_FILE_EXTENSIONS, CadSessionEngine, MAX_WORKSPACE_FILES,
    STATE_URI_DOCUMENT_CST, STATE_URI_DOCUMENT_HISTORY, STATE_URI_DRAWING_REVIEW,
    STATE_URI_FEATURES_TIMELINE, STATE_URI_MODEL_TOPOLOGY, STATE_URI_PROJECT_SUMMARY,
    STATE_URI_SELECTION_ACTIVE, STATE_URI_SIM_STUDY, STATE_URI_SKETCH_DIAGNOSTICS,
    STATE_URI_SOLVER_STATUS, STATE_URI_VIEWPORT_CAMERA, STATE_URI_WORKSPACE_FILES,
    SelectionSummary, SessionInner, SolverStatus,
};
use crate::review::review_drawing;

const MAX_TOPOLOGY_BODIES: usize = 32;
const MAX_TOPOLOGY_FACES_PER_BODY: usize = 128;
const MAX_TOPOLOGY_EDGES_PER_BODY: usize = 256;
pub(crate) const ENGINE_STATE_PROVIDER_ID: &str = "calibr-engine";

const JSON_CONTENT_TYPE: &str = "application/json";
const TEXT_CONTENT_TYPE: &str = "text/plain";

pub(crate) const DOC_MUTATION_URIS: &[&str] = &[
    STATE_URI_PROJECT_SUMMARY,
    STATE_URI_FEATURES_TIMELINE,
    STATE_URI_SKETCH_DIAGNOSTICS,
    STATE_URI_DRAWING_REVIEW,
    STATE_URI_SOLVER_STATUS,
    STATE_URI_DOCUMENT_HISTORY,
    STATE_URI_DOCUMENT_CST,
    STATE_URI_MODEL_TOPOLOGY,
    STATE_URI_SIM_STUDY,
];

pub(crate) const RESET_MUTATION_URIS: &[&str] = &[
    STATE_URI_PROJECT_SUMMARY,
    STATE_URI_SELECTION_ACTIVE,
    STATE_URI_FEATURES_TIMELINE,
    STATE_URI_SKETCH_DIAGNOSTICS,
    STATE_URI_DRAWING_REVIEW,
    STATE_URI_SOLVER_STATUS,
    STATE_URI_DOCUMENT_HISTORY,
    STATE_URI_DOCUMENT_CST,
    STATE_URI_MODEL_TOPOLOGY,
    STATE_URI_SIM_STUDY,
];

/// Monotonic per-URI revision counters starting at `1` for each lazy engine state URI.
#[derive(Debug, Clone, Copy)]
pub(crate) struct UriRevisions {
    pub(crate) project_summary: u64,
    pub(crate) selection_active: u64,
    pub(crate) features_timeline: u64,
    pub(crate) sketch_diagnostics: u64,
    pub(crate) drawing_review: u64,
    pub(crate) solver_status: u64,
    pub(crate) viewport_camera: u64,
    pub(crate) document_history: u64,
    pub(crate) workspace_files: u64,
    pub(crate) document_cst: u64,
    pub(crate) model_topology: u64,
    pub(crate) sim_study: u64,
}

impl Default for UriRevisions {
    fn default() -> Self {
        Self {
            project_summary: 1,
            selection_active: 1,
            features_timeline: 1,
            sketch_diagnostics: 1,
            drawing_review: 1,
            solver_status: 1,
            viewport_camera: 1,
            document_history: 1,
            workspace_files: 1,
            document_cst: 1,
            model_topology: 1,
            sim_study: 1,
        }
    }
}

impl UriRevisions {
    pub(crate) fn bump(&mut self, uri: &str) -> Option<(&'static str, &'static str, u64)> {
        let (canonical_uri, ct, slot) = match uri {
            STATE_URI_PROJECT_SUMMARY => (
                STATE_URI_PROJECT_SUMMARY,
                JSON_CONTENT_TYPE,
                &mut self.project_summary,
            ),
            STATE_URI_SELECTION_ACTIVE => (
                STATE_URI_SELECTION_ACTIVE,
                JSON_CONTENT_TYPE,
                &mut self.selection_active,
            ),
            STATE_URI_FEATURES_TIMELINE => (
                STATE_URI_FEATURES_TIMELINE,
                JSON_CONTENT_TYPE,
                &mut self.features_timeline,
            ),
            STATE_URI_SKETCH_DIAGNOSTICS => (
                STATE_URI_SKETCH_DIAGNOSTICS,
                JSON_CONTENT_TYPE,
                &mut self.sketch_diagnostics,
            ),
            STATE_URI_DRAWING_REVIEW => (
                STATE_URI_DRAWING_REVIEW,
                JSON_CONTENT_TYPE,
                &mut self.drawing_review,
            ),
            STATE_URI_SOLVER_STATUS => (
                STATE_URI_SOLVER_STATUS,
                JSON_CONTENT_TYPE,
                &mut self.solver_status,
            ),
            STATE_URI_VIEWPORT_CAMERA => (
                STATE_URI_VIEWPORT_CAMERA,
                JSON_CONTENT_TYPE,
                &mut self.viewport_camera,
            ),
            STATE_URI_DOCUMENT_HISTORY => (
                STATE_URI_DOCUMENT_HISTORY,
                JSON_CONTENT_TYPE,
                &mut self.document_history,
            ),
            STATE_URI_WORKSPACE_FILES => (
                STATE_URI_WORKSPACE_FILES,
                JSON_CONTENT_TYPE,
                &mut self.workspace_files,
            ),
            STATE_URI_DOCUMENT_CST => (
                STATE_URI_DOCUMENT_CST,
                TEXT_CONTENT_TYPE,
                &mut self.document_cst,
            ),
            STATE_URI_MODEL_TOPOLOGY => (
                STATE_URI_MODEL_TOPOLOGY,
                JSON_CONTENT_TYPE,
                &mut self.model_topology,
            ),
            STATE_URI_SIM_STUDY => (STATE_URI_SIM_STUDY, JSON_CONTENT_TYPE, &mut self.sim_study),
            _ => return None,
        };
        *slot = slot.saturating_add(1);
        Some((canonical_uri, ct, *slot))
    }

    pub(crate) fn bump_many(&mut self, uris: &[&str]) -> Vec<(&'static str, &'static str, u64)> {
        let mut out = Vec::with_capacity(uris.len());
        for &uri in uris {
            if let Some(entry) = self.bump(uri) {
                out.push(entry);
            }
        }
        out
    }

    fn summaries(self, prefix: Option<&str>) -> Vec<StateSummary> {
        let all = [
            (
                STATE_URI_PROJECT_SUMMARY,
                JSON_CONTENT_TYPE,
                self.project_summary,
            ),
            (
                STATE_URI_SELECTION_ACTIVE,
                JSON_CONTENT_TYPE,
                self.selection_active,
            ),
            (
                STATE_URI_FEATURES_TIMELINE,
                JSON_CONTENT_TYPE,
                self.features_timeline,
            ),
            (
                STATE_URI_SKETCH_DIAGNOSTICS,
                JSON_CONTENT_TYPE,
                self.sketch_diagnostics,
            ),
            (
                STATE_URI_DRAWING_REVIEW,
                JSON_CONTENT_TYPE,
                self.drawing_review,
            ),
            (
                STATE_URI_SOLVER_STATUS,
                JSON_CONTENT_TYPE,
                self.solver_status,
            ),
            (
                STATE_URI_VIEWPORT_CAMERA,
                JSON_CONTENT_TYPE,
                self.viewport_camera,
            ),
            (
                STATE_URI_DOCUMENT_HISTORY,
                JSON_CONTENT_TYPE,
                self.document_history,
            ),
            (
                STATE_URI_WORKSPACE_FILES,
                JSON_CONTENT_TYPE,
                self.workspace_files,
            ),
            (STATE_URI_DOCUMENT_CST, TEXT_CONTENT_TYPE, self.document_cst),
            (
                STATE_URI_MODEL_TOPOLOGY,
                JSON_CONTENT_TYPE,
                self.model_topology,
            ),
            (STATE_URI_SIM_STUDY, JSON_CONTENT_TYPE, self.sim_study),
        ];
        all.into_iter()
            .filter(|(uri, _, _)| prefix.is_none_or(|p| uri.starts_with(p)))
            .map(|(uri, content_type, revision)| StateSummary {
                uri: uri.to_owned(),
                content_type: content_type.to_owned(),
                revision,
            })
            .collect()
    }
}

/// Lazy [`StateProvider`] backed by a [`Weak`] handle to [`SessionInner`].
///
/// Acquires short read locks to clone only the minimal fields required for the requested URI,
/// releases the lock immediately, and materializes JSON/text payloads on demand.
pub(crate) struct CadEngineStateProvider {
    inner: Weak<RwLock<SessionInner>>,
}

impl CadEngineStateProvider {
    pub(crate) fn new(inner: Weak<RwLock<SessionInner>>) -> Self {
        Self { inner }
    }
}

impl StateProvider for CadEngineStateProvider {
    fn list(&self, prefix: Option<&str>) -> Vec<StateSummary> {
        let Some(inner) = self.inner.upgrade() else {
            return Vec::new();
        };
        let revs = {
            let guard = inner.read().unwrap_or_else(PoisonError::into_inner);
            guard.uri_revs
        };
        revs.summaries(prefix)
    }

    fn read(&self, uri: &str) -> Option<StateEntry> {
        let inner = self.inner.upgrade()?;
        let (content_type, revision, value) = match uri {
            STATE_URI_PROJECT_SUMMARY => {
                let (
                    rev,
                    doc_rev,
                    doc_hash,
                    units,
                    lifecycle,
                    param_count,
                    feature_count,
                    eval,
                    undo_depth,
                    redo_depth,
                ) = {
                    let guard = inner.read().unwrap_or_else(PoisonError::into_inner);
                    (
                        guard.uri_revs.project_summary,
                        guard.revision,
                        guard.doc.content_hash().to_hex(),
                        format!("{:?}", guard.doc.header().units),
                        format!("{:?}", guard.doc.header().lifecycle),
                        guard.doc.params().len(),
                        guard.doc.features().len(),
                        guard.evaluation.clone(),
                        guard.effective_undo_depth(),
                        guard.effective_redo_depth(),
                    )
                };
                let total_mass_kg = eval
                    .as_ref()
                    .and_then(|e| e.combined_mass.as_ref())
                    .map_or(0.0, |m| m.mass);
                let total_volume_mm3 = eval
                    .as_ref()
                    .and_then(|e| e.combined_mass.as_ref())
                    .map_or(0.0, |m| m.volume);
                let val = json!({
                    "revision": doc_rev,
                    "revision_tag": CadSessionEngine::format_revision(doc_rev),
                    "doc_hash": doc_hash,
                    "units": units,
                    "lifecycle": lifecycle,
                    "param_count": param_count,
                    "feature_count": feature_count,
                    "body_count": eval.as_ref().map_or(0, |e| e.bodies.len()),
                    "total_volume_mm3": total_volume_mm3,
                    "total_mass_kg": total_mass_kg,
                    "undo_depth": undo_depth,
                    "redo_depth": redo_depth,
                });
                (JSON_CONTENT_TYPE, rev, val)
            }
            STATE_URI_SELECTION_ACTIVE => {
                let (rev, selection): (u64, SelectionSummary) = {
                    let guard = inner.read().unwrap_or_else(PoisonError::into_inner);
                    (
                        guard.uri_revs.selection_active,
                        guard.selection_summary.clone(),
                    )
                };
                let val = serde_json::to_value(&selection).unwrap_or_else(|_| json!({}));
                (JSON_CONTENT_TYPE, rev, val)
            }
            STATE_URI_FEATURES_TIMELINE => {
                let (rev, doc_rev, doc): (u64, u64, CstDocument) = {
                    let guard = inner.read().unwrap_or_else(PoisonError::into_inner);
                    (
                        guard.uri_revs.features_timeline,
                        guard.revision,
                        guard.doc.clone(),
                    )
                };
                let timeline_entries: Vec<Value> = doc
                    .features()
                    .into_iter()
                    .map(|f| {
                        json!({
                            "id": f.id.0,
                            "kind": f.kind,
                            "name": f.name,
                            "suppressed": f.suppressed,
                            "body": f.body.map(|b| b.0),
                        })
                    })
                    .collect();
                let val = json!({
                    "revision": doc_rev,
                    "features": timeline_entries,
                });
                (JSON_CONTENT_TYPE, rev, val)
            }
            STATE_URI_SKETCH_DIAGNOSTICS => {
                let (rev, doc_rev, sketches): (u64, u64, BTreeMap<String, Sketch2d>) = {
                    let guard = inner.read().unwrap_or_else(PoisonError::into_inner);
                    (
                        guard.uri_revs.sketch_diagnostics,
                        guard.revision,
                        guard.sketches.clone(),
                    )
                };
                let mut sketch_entries = BTreeMap::new();
                for (name, sk) in &sketches {
                    match analyze_sketch(sk, 1e-6) {
                        Ok(diag) => {
                            sketch_entries.insert(
                                name.clone(),
                                json!({
                                    "remaining_dof": diag.dof.remaining,
                                    "over_constrained": diag.dof.over_constrained,
                                    "conflict_count": diag.conflicts.len(),
                                    "under_constrained_count": diag.under_constrained_entities.len(),
                                }),
                            );
                        }
                        Err(err) => {
                            sketch_entries
                                .insert(name.clone(), json!({ "error": err.to_string() }));
                        }
                    }
                }
                let val = json!({
                    "revision": doc_rev,
                    "sketches": sketch_entries,
                });
                (JSON_CONTENT_TYPE, rev, val)
            }
            STATE_URI_DRAWING_REVIEW => {
                let (rev, doc, eval, sheet): (
                    u64,
                    CstDocument,
                    Option<Arc<PartEvaluation>>,
                    Option<DrawingSheet>,
                ) = {
                    let guard = inner.read().unwrap_or_else(PoisonError::into_inner);
                    (
                        guard.uri_revs.drawing_review,
                        guard.doc.clone(),
                        guard.evaluation.clone(),
                        guard.drawing_sheet.clone(),
                    )
                };
                let report = review_drawing(&doc, eval.as_deref(), sheet.as_ref());
                let val = serde_json::to_value(&report).unwrap_or_else(|_| json!({}));
                (JSON_CONTENT_TYPE, rev, val)
            }
            STATE_URI_SOLVER_STATUS => {
                let (rev, status): (u64, SolverStatus) = {
                    let guard = inner.read().unwrap_or_else(PoisonError::into_inner);
                    (guard.uri_revs.solver_status, guard.solver_status.clone())
                };
                let val = serde_json::to_value(&status).unwrap_or_else(|_| json!({}));
                (JSON_CONTENT_TYPE, rev, val)
            }
            STATE_URI_VIEWPORT_CAMERA => {
                let (rev, view): (u64, ActiveViewSnapshot) = {
                    let guard = inner.read().unwrap_or_else(PoisonError::into_inner);
                    (guard.uri_revs.viewport_camera, guard.active_view.clone())
                };
                let val = serde_json::to_value(&view).unwrap_or_else(|_| json!({}));
                (JSON_CONTENT_TYPE, rev, val)
            }
            STATE_URI_DOCUMENT_HISTORY => {
                let (
                    rev,
                    doc,
                    eval,
                    body_materials,
                    selection_summary,
                    doc_rev,
                    undo_depth,
                    redo_depth,
                ) = {
                    let guard = inner.read().unwrap_or_else(PoisonError::into_inner);
                    (
                        guard.uri_revs.document_history,
                        guard.doc.clone(),
                        guard.evaluation.clone(),
                        guard.body_materials.clone(),
                        guard.selection_summary.clone(),
                        guard.revision,
                        guard.effective_undo_depth(),
                        guard.effective_redo_depth(),
                    )
                };
                let val = build_document_history_from_parts(
                    &doc,
                    eval.as_deref(),
                    &body_materials,
                    &selection_summary,
                    doc_rev,
                    undo_depth,
                    redo_depth,
                );
                (JSON_CONTENT_TYPE, rev, val)
            }
            STATE_URI_WORKSPACE_FILES => {
                let (rev, root): (u64, Option<PathBuf>) = {
                    let guard = inner.read().unwrap_or_else(PoisonError::into_inner);
                    (guard.uri_revs.workspace_files, guard.workspace_root.clone())
                };
                let val = match root {
                    Some(root_dir) => scan_workspace_cad_files(&root_dir, &root_dir),
                    None => json!({
                        "root": null,
                        "count": 0,
                        "truncated": false,
                        "max_entries": MAX_WORKSPACE_FILES,
                        "files": [],
                    }),
                };
                (JSON_CONTENT_TYPE, rev, val)
            }
            STATE_URI_DOCUMENT_CST => {
                let (rev, doc): (u64, CstDocument) = {
                    let guard = inner.read().unwrap_or_else(PoisonError::into_inner);
                    (guard.uri_revs.document_cst, guard.doc.clone())
                };
                let val = Value::String(doc.to_canonical_text());
                (TEXT_CONTENT_TYPE, rev, val)
            }
            STATE_URI_MODEL_TOPOLOGY => {
                let (rev, doc_rev, eval): (u64, u64, Option<Arc<PartEvaluation>>) = {
                    let guard = inner.read().unwrap_or_else(PoisonError::into_inner);
                    (
                        guard.uri_revs.model_topology,
                        guard.revision,
                        guard.evaluation.clone(),
                    )
                };
                let val = build_model_topology_from_eval(doc_rev, eval.as_deref());
                (JSON_CONTENT_TYPE, rev, val)
            }
            STATE_URI_SIM_STUDY => {
                let (rev, sim_study, status): (u64, Option<Value>, SolverStatus) = {
                    let guard = inner.read().unwrap_or_else(PoisonError::into_inner);
                    (
                        guard.uri_revs.sim_study,
                        guard.sim_study.clone(),
                        guard.solver_status.clone(),
                    )
                };
                let val = sim_study.unwrap_or_else(|| {
                    json!({
                        "study_kind": "Static",
                        "element_order": "Tet4",
                        "material_id": null,
                        "supports": [],
                        "loads": [],
                        "mesh_controls": [],
                        "active_support_idx": 0,
                        "active_load_idx": 0,
                        "last_fea": status.last_fea,
                    })
                });
                (JSON_CONTENT_TYPE, rev, val)
            }
            _ => return None,
        };

        Some(StateEntry {
            uri: uri.to_owned(),
            content_type: content_type.to_owned(),
            revision,
            value,
        })
    }
}

pub(crate) fn build_document_history_from_parts(
    doc: &CstDocument,
    evaluation: Option<&PartEvaluation>,
    body_materials: &BTreeMap<u64, String>,
    selection_summary: &SelectionSummary,
    revision: u64,
    undo_depth: usize,
    redo_depth: usize,
) -> Value {
    let default_unit = format!("{:?}", doc.header().units).to_ascii_lowercase();
    let features: Vec<Value> = doc
        .features()
        .into_iter()
        .map(|f| {
            let deps: Vec<u64> = f.deps.iter().map(|d| d.0).collect();
            json!({
                "id": f.id.0,
                "name": f.name,
                "kind": f.kind,
                "suppressed": f.suppressed,
                "body": f.body.map(|b| b.0),
                "dependencies": deps,
            })
        })
        .collect();

    let parameters: Vec<Value> = doc
        .params()
        .into_iter()
        .map(|p| {
            let trimmed = p.expr.trim();
            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            let (value, unit) = if parts.len() >= 2 {
                let last = parts[parts.len() - 1];
                if last.chars().all(|c| c.is_ascii_alphabetic()) {
                    (parts[..parts.len() - 1].join(" "), last.to_owned())
                } else {
                    (trimmed.to_owned(), default_unit.clone())
                }
            } else {
                (trimmed.to_owned(), default_unit.clone())
            };
            json!({
                "name": p.name,
                "value": value,
                "unit": unit,
            })
        })
        .collect();

    let bodies: Vec<Value> = doc
        .bodies()
        .into_iter()
        .map(|b| {
            let mat = body_materials.get(&b.id.0).cloned();
            let mass_kg = evaluation
                .and_then(|e| e.bodies.get(&b.id))
                .map(|bs| bs.mass.mass);
            json!({
                "id": b.id.0,
                "name": b.name,
                "material": mat,
                "mass_kg": mass_kg,
            })
        })
        .collect();

    let active_feature = selection_summary
        .feature_ids
        .first()
        .copied()
        .or_else(|| doc.features().last().map(|f| f.id.0));
    let active_body = selection_summary
        .body_ids
        .first()
        .copied()
        .or_else(|| doc.bodies().first().map(|b| b.id.0));

    json!({
        "revision": revision,
        "revision_tag": CadSessionEngine::format_revision(revision),
        "features": features,
        "parameters": parameters,
        "bodies": bodies,
        "active_feature_id": active_feature,
        "active_body_id": active_body,
        "selection": selection_summary,
        "undo_depth": undo_depth,
        "redo_depth": redo_depth,
    })
}

pub(crate) fn scan_workspace_cad_files(root: &Path, scan_dir: &Path) -> Value {
    let mut entries: Vec<(String, u64, String)> = Vec::new();
    let mut stack = vec![scan_dir.to_path_buf()];
    let mut truncated = false;

    while let Some(dir) = stack.pop() {
        let Ok(read_dir) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut children: Vec<PathBuf> =
            read_dir.filter_map(Result::ok).map(|e| e.path()).collect();
        children.sort();

        for path in children {
            let Ok(meta) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                if let Some(name) = path.file_name().and_then(|n| n.to_str())
                    && (name.starts_with('.') || name == "target")
                {
                    continue;
                }
                stack.push(path);
            } else if meta.is_file() {
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_ascii_lowercase)
                    .unwrap_or_default();
                if CAD_FILE_EXTENSIONS.contains(&ext.as_str()) {
                    let rel = path
                        .strip_prefix(root)
                        .unwrap_or(&path)
                        .to_string_lossy()
                        .replace('\\', "/");
                    entries.push((rel, meta.len(), ext));
                }
            }
        }
    }

    entries.sort_by(|a, b| a.0.cmp(&b.0));
    if entries.len() > MAX_WORKSPACE_FILES {
        entries.truncate(MAX_WORKSPACE_FILES);
        truncated = true;
    }

    let files: Vec<Value> = entries
        .into_iter()
        .map(|(path, byte_len, ext)| {
            json!({
                "path": path,
                "byte_len": byte_len,
                "extension": ext,
            })
        })
        .collect();

    json!({
        "root": root.display().to_string(),
        "count": files.len(),
        "truncated": truncated,
        "max_entries": MAX_WORKSPACE_FILES,
        "files": files,
    })
}

fn surface_kind_str(kind: SurfaceKind) -> &'static str {
    match kind {
        SurfaceKind::Plane => "Plane",
        SurfaceKind::Cylinder => "Cylinder",
        SurfaceKind::Cone => "Cone",
        SurfaceKind::Sphere => "Sphere",
        SurfaceKind::Torus => "Torus",
        SurfaceKind::Nurbs => "Nurbs",
    }
}

fn curve_kind_str(kind: CurveKind) -> &'static str {
    match kind {
        CurveKind::Line => "Line",
        CurveKind::Circle => "Circle",
        CurveKind::Ellipse => "Ellipse",
        CurveKind::Nurbs => "Nurbs",
    }
}

fn format_compact_ptn(pref: &PersistentRef) -> String {
    let kind = match pref.kind {
        EntityKind::Face => "face",
        EntityKind::Edge => "edge",
        EntityKind::Vertex => "vertex",
    };
    let role = match pref.role {
        LocalRole::CapStart { .. } => "cap_start".to_owned(),
        LocalRole::CapEnd { .. } => "cap_end".to_owned(),
        LocalRole::Side { index } => format!("side_{index}"),
        LocalRole::Body { index } => format!("body_{index}"),
        LocalRole::Seam { index } => format!("seam_{index}"),
        LocalRole::Apex { index } => format!("apex_{index}"),
        LocalRole::Blend { index } => format!("blend_{index}"),
        LocalRole::Corner { index } => format!("corner_{index}"),
        LocalRole::Intersection {
            a_slot,
            b_slot,
            branch,
        } => format!("ix_{a_slot}_{b_slot}_{branch}"),
        LocalRole::Semantic { namespace, code } => format!("sem_{namespace}_{code}"),
    };
    format!(
        "{kind}:{}:{}:{role}:{}",
        pref.origin.feature_id, pref.origin.step, pref.split_index
    )
}

fn build_model_topology_from_eval(revision: u64, evaluation: Option<&PartEvaluation>) -> Value {
    let Some(eval) = evaluation else {
        return json!({
            "revision": revision,
            "revision_tag": CadSessionEngine::format_revision(revision),
            "body_count": 0,
            "bodies_truncated": false,
            "bodies": [],
        });
    };

    let total_bodies = eval.bodies.len();
    let bodies_truncated = total_bodies > MAX_TOPOLOGY_BODIES;
    let mut bodies = Vec::with_capacity(total_bodies.min(MAX_TOPOLOGY_BODIES));

    for body in eval.bodies.values().take(MAX_TOPOLOGY_BODIES) {
        let (v_count, e_count, f_count) = body.solid.topology_counts();
        let bbox = body.solid.bounding_box().unwrap_or(body.mass.bounding_box);
        let last_hist = body.history.last();

        let mut face_ids = body.solid.face_ids();
        face_ids.sort_by_key(|fid| (fid.index(), fid.generation()));
        let faces_truncated = face_ids.len() > MAX_TOPOLOGY_FACES_PER_BODY;
        let faces: Vec<Value> = face_ids
            .into_iter()
            .take(MAX_TOPOLOGY_FACES_PER_BODY)
            .map(|fid| {
                let sig = FaceSignature::from_model(&body.solid.model, fid).ok();
                let edge_indices: Vec<u32> = body
                    .solid
                    .face_edge_ids(fid)
                    .unwrap_or_default()
                    .into_iter()
                    .map(|eid| eid.index())
                    .collect();
                let ptn = last_hist
                    .and_then(|h| h.face_result_ref(fid))
                    .map(|pref| format_compact_ptn(&pref));
                json!({
                    "face_index": fid.index(),
                    "generation": fid.generation(),
                    "surface_kind": sig.as_ref().map(|s| surface_kind_str(s.kind)),
                    "normal": sig.as_ref().map(|s| s.normal),
                    "centroid_mm": sig.as_ref().map(|s| s.centroid),
                    "area_mm2": sig.as_ref().map(|s| s.area),
                    "edge_indices": edge_indices,
                    "ptn": ptn,
                })
            })
            .collect();

        let mut edge_ids = body.solid.edge_ids();
        edge_ids.sort_by_key(|eid| (eid.index(), eid.generation()));
        let edges_truncated = edge_ids.len() > MAX_TOPOLOGY_EDGES_PER_BODY;
        let edges: Vec<Value> = edge_ids
            .into_iter()
            .take(MAX_TOPOLOGY_EDGES_PER_BODY)
            .map(|eid| {
                let sig = EdgeSignature::from_model(&body.solid.model, 0, eid).ok();
                let adjacent_face_indices: Vec<u32> = sig.as_ref().map_or_else(Vec::new, |s| {
                    s.adjacent_faces.iter().map(|t| t.index).collect()
                });
                let ptn = last_hist
                    .and_then(|h| h.edge_result_ref(eid))
                    .map(|pref| format_compact_ptn(&pref));
                json!({
                    "edge_index": eid.index(),
                    "generation": eid.generation(),
                    "curve_kind": sig.as_ref().map(|s| curve_kind_str(s.kind)),
                    "midpoint_mm": sig.as_ref().map(|s| s.midpoint),
                    "endpoints_mm": sig.as_ref().map(|s| s.endpoints),
                    "length_mm": sig.as_ref().map(|s| s.length),
                    "adjacent_face_indices": adjacent_face_indices,
                    "ptn": ptn,
                })
            })
            .collect();

        bodies.push(json!({
            "body_id": body.id.0,
            "name": body.name,
            "role": format!("{:?}", body.role),
            "counts": {
                "vertices": v_count,
                "edges": e_count,
                "faces": f_count,
            },
            "bbox_mm": {
                "min": bbox.0,
                "max": bbox.1,
            },
            "faces_truncated": faces_truncated,
            "edges_truncated": edges_truncated,
            "faces": faces,
            "edges": edges,
        }));
    }

    json!({
        "revision": revision,
        "revision_tag": CadSessionEngine::format_revision(revision),
        "body_count": total_bodies,
        "bodies_truncated": bodies_truncated,
        "bodies": bodies,
    })
}
