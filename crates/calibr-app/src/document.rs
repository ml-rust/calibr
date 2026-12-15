//! Parametric `CstDocument` command history, WAL crash recovery, and real disk I/O / export helpers.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::TAU;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cadr::brep::{
    BrepModel, EdgeId, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, ProfileSegment2d,
    ShellId, SolidId, TessellatedMesh, TessellationLod, Vertex, VertexId, extrude_profile,
};
use cadr::hlr::{HlrConfig, SectionPlane as HlrSectionPlane};
use cadr::mesh::{FitConfig, HalfEdgeMesh, mesh_to_brep_analytic};
use calibr::assembly::Se3;
use calibr::draw::{
    BomTable as DrawBomTable, BomTableRow as DrawBomTableRow, DrawingLayer, DrawingSheet,
    HlrFilter, OrthoDirection, ProjectedView, ProjectionStandard, ViewCurve2d, ViewSpec,
    export_sheet_dxf, export_sheet_pdfa2b, export_sheet_svg, export_sheets_pdfa2b, project_view,
    recommended_ortho_origin_mm,
};
use calibr::features::{
    EvaluatorConfig, KernelSolid, PartEvaluation, evaluate_document, transform_solid,
};
use calibr::io::{
    DxfExportConfig, IgesConfig, IoColorRgba, IoMesh, IoUnit, SvgExportConfig, ThreeMfConfig,
    export_3mf, export_dxf_profiles, export_glb, export_iges, export_obj, export_stl_binary,
    export_svg_profiles, f3d_to_brep, fcstd_to_brep, import_3dm_bytes, import_3mf,
    import_dxf_profiles, import_dxf_sketch, import_f3d_bytes, import_fcstd_bytes, import_glb,
    import_iges, import_kicad_pcb, import_obj, import_stl, import_svg_profiles,
    kicad_board_to_brep,
};
use calibr::model::{
    BodyId, ConfigId, Configuration, CstDocument, CstItem, CstPatch, Dimension, Expr, ModelError,
    ModelStore, ParameterTable, PatchOp, Quantity, UndoEntry, UndoStack, Unit, to_unit,
};
use calibr::step::{
    StepBody, StepBodyKind, StepExportConfig, StepImportConfig, StepImportReport, StepPlacement,
    StepRgb, export_step, import_step,
};
use calibr::view::{
    CadScene, DiffHighlight, DiffTag, DisplayMaterial, DrawingBalloon, DrawingBomTable,
    DrawingDim2d, DrawingSectionMarker, DrawingSheetRender, DrawingTitleBlock, DrawingViewRender,
};

use crate::error::AppError;
use crate::state::{AssemblyComponentRecord, DrawingSheetConfig, ParamRow, is_identity_se3};

/// Default maximum number of undo entries retained in [`CommandHistory`].
pub const DEFAULT_UNDO_CAPACITY: usize = 128;

/// Default maximum total byte budget for full-document undo/redo snapshots (`64 MiB`).
pub const DEFAULT_UNDO_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Prefix applied to temporary B-Rep ghost preview bodies inserted into `CadScene::bodies`
/// during staged Assistant `dry_run` patch previews.
pub const PREVIEW_GHOST_BODY_PREFIX: &str = "[Preview] ";

/// Returns `true` when `name` identifies a temporary Assistant `[Preview] ` ghost body.
#[must_use]
pub fn is_preview_ghost_body(name: &str) -> bool {
    name.starts_with(PREVIEW_GHOST_BODY_PREFIX)
}

/// Removes temporary Assistant `[Preview] ` ghost bodies and resets ghost-diff highlights
/// across `scene.bodies`.
pub fn strip_preview_ghost_bodies(scene: &mut CadScene) {
    scene
        .bodies
        .retain(|_, body| !is_preview_ghost_body(&body.name));
    for body in scene.bodies.values_mut() {
        body.diff_highlight = DiffHighlight::None;
        body.diff_tag = DiffTag::Unchanged;
    }
}

#[derive(Debug, Clone)]
struct DocumentSnapshot {
    before: CstDocument,
    after: CstDocument,
    estimated_bytes: usize,
}

fn estimate_document_bytes(doc: &CstDocument) -> usize {
    doc.items().iter().map(|item| item.raw_text().len()).sum()
}

/// Real `CstDocument` undo/redo patch stack, dirty state, file path, and WAL crash recovery buffer.
#[derive(Debug, Clone)]
pub struct CommandHistory {
    /// Live canonical parametric CST document.
    pub doc: CstDocument,
    /// Bounded invertible patch undo/redo stack.
    pub undo_stack: UndoStack,
    /// Human-readable labels aligned with `undo_stack` undo entries.
    pub undo_labels: VecDeque<String>,
    /// Human-readable labels aligned with `undo_stack` redo entries.
    pub redo_labels: VecDeque<String>,
    /// Optional full-document `(before, after)` snapshots aligned with `undo_stack` undo entries
    /// for whole-document replacements (e.g. Assistant CST sync) that revert in a single undo step.
    undo_snapshots: VecDeque<Option<DocumentSnapshot>>,
    /// Optional full-document `(before, after)` snapshots aligned with `undo_stack` redo entries.
    redo_snapshots: VecDeque<Option<DocumentSnapshot>>,
    /// Maximum total estimated byte budget across retained full-document snapshots.
    max_snapshot_bytes: usize,
    /// Current total estimated bytes across retained full-document snapshots.
    total_snapshot_bytes: usize,
    /// Whether uncommitted edits exist since the last save.
    pub dirty: bool,
    /// Associated on-disk `.calibr` document path, if opened or saved.
    pub file_path: Option<PathBuf>,
    /// Uncommitted WAL patches discovered from `ModelStore` awaiting user recovery or discard.
    pub wal_recovery_patches: Vec<CstPatch>,
}

impl Default for CommandHistory {
    fn default() -> Self {
        Self::new(default_cst_document(), DEFAULT_UNDO_CAPACITY)
    }
}

impl CommandHistory {
    /// Creates a new [`CommandHistory`] wrapping `doc` with bounded `capacity` and the default
    /// [`DEFAULT_UNDO_MAX_BYTES`] snapshot byte budget.
    #[must_use]
    pub fn new(doc: CstDocument, capacity: usize) -> Self {
        Self::with_capacity_and_budget(doc, capacity, DEFAULT_UNDO_MAX_BYTES)
    }

    /// Creates a new [`CommandHistory`] wrapping `doc` bounded by both `max_entries` and
    /// `max_snapshot_bytes`.
    #[must_use]
    pub fn with_capacity_and_budget(
        doc: CstDocument,
        max_entries: usize,
        max_snapshot_bytes: usize,
    ) -> Self {
        Self {
            doc,
            undo_stack: UndoStack::new(max_entries),
            undo_labels: VecDeque::new(),
            redo_labels: VecDeque::new(),
            undo_snapshots: VecDeque::new(),
            redo_snapshots: VecDeque::new(),
            max_snapshot_bytes,
            total_snapshot_bytes: 0,
            dirty: false,
            file_path: None,
            wal_recovery_patches: Vec::new(),
        }
    }

    /// Returns the configured maximum snapshot byte budget.
    #[must_use]
    pub const fn max_snapshot_bytes(&self) -> usize {
        self.max_snapshot_bytes
    }

    /// Returns the current estimated total bytes held by full-document undo/redo snapshots.
    #[must_use]
    pub const fn total_snapshot_bytes(&self) -> usize {
        self.total_snapshot_bytes
    }

    fn clear_redo_history(&mut self) {
        self.redo_labels.clear();
        for s in self.redo_snapshots.drain(..).flatten() {
            self.total_snapshot_bytes = self.total_snapshot_bytes.saturating_sub(s.estimated_bytes);
        }
    }

    fn evict_oldest_undo(&mut self) {
        let _ = self.undo_stack.pop_oldest_undo();
        let _ = self.undo_labels.pop_front();
        if let Some(Some(s)) = self.undo_snapshots.pop_front() {
            self.total_snapshot_bytes = self.total_snapshot_bytes.saturating_sub(s.estimated_bytes);
        }
    }

    fn evict_for_byte_budget(&mut self) {
        while self.total_snapshot_bytes > self.max_snapshot_bytes && self.undo_stack.undo_len() > 1
        {
            self.evict_oldest_undo();
        }
    }

    /// Builds a [`CommandHistory`] seeded from UI `params` rows when no `.calibr` file is loaded.
    #[must_use]
    pub fn from_params(params: &[ParamRow]) -> Self {
        let mut src = String::from("calibr 1\nunits mm\nlifecycle in_work\n");
        for p in params {
            if !p.name.is_empty() && !p.expr.is_empty() {
                src.push_str("param ");
                src.push_str(&p.name);
                src.push_str(" = ");
                src.push_str(&p.expr);
                src.push('\n');
            }
        }
        let doc = CstDocument::parse(&src).unwrap_or_else(|_| default_cst_document());
        Self::new(doc, DEFAULT_UNDO_CAPACITY)
    }

    /// Applies `patch` atomically to `self.doc` and pushes its inverse onto the undo stack.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Model`] if `patch` fails validation or lifecycle checks.
    pub fn apply_patch(
        &mut self,
        patch: CstPatch,
        label: impl Into<String>,
    ) -> Result<(), AppError> {
        if patch.is_empty() {
            return Ok(());
        }
        let inverse = self.doc.apply_patch(&patch)?;
        self.clear_redo_history();
        if self.undo_stack.capacity() > 0 {
            while self.undo_stack.undo_len() >= self.undo_stack.capacity() {
                self.evict_oldest_undo();
            }
        }
        self.undo_stack.push_undo(UndoEntry::new(inverse, patch));
        if self.undo_stack.capacity() > 0 {
            self.undo_labels.push_back(label.into());
            self.undo_snapshots.push_back(None);
            self.evict_for_byte_budget();
        }
        self.dirty = true;
        Ok(())
    }

    /// Replaces `self.doc` with `next_doc` as a single undoable/redoable history entry.
    pub fn replace_document_undoable(&mut self, next_doc: CstDocument, label: impl Into<String>) {
        let prev_doc = std::mem::replace(&mut self.doc, next_doc.clone());
        self.clear_redo_history();
        if self.undo_stack.capacity() > 0 {
            while self.undo_stack.undo_len() >= self.undo_stack.capacity() {
                self.evict_oldest_undo();
            }
        }
        self.undo_stack
            .push_undo(UndoEntry::new(CstPatch::default(), CstPatch::default()));
        if self.undo_stack.capacity() > 0 {
            let estimated_bytes = estimate_document_bytes(&prev_doc)
                .saturating_add(estimate_document_bytes(&next_doc));
            self.total_snapshot_bytes = self.total_snapshot_bytes.saturating_add(estimated_bytes);
            self.undo_labels.push_back(label.into());
            self.undo_snapshots.push_back(Some(DocumentSnapshot {
                before: prev_doc,
                after: next_doc,
                estimated_bytes,
            }));
            self.evict_for_byte_budget();
        }
        self.dirty = true;
    }

    /// Reverts the most recent patch on `self.doc` and returns its label if an entry was undone.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Model`] if applying the inverse patch fails.
    pub fn undo(&mut self) -> Result<Option<String>, AppError> {
        let Some(entry) = self.undo_stack.undo() else {
            return Ok(None);
        };
        let popped_snap = self.undo_snapshots.pop_back();
        if let Some(Some(snap)) = popped_snap {
            self.doc = snap.before.clone();
            self.redo_snapshots.push_back(Some(snap));
        } else {
            if let Err(err) = self.doc.apply_patch(&entry.undo) {
                let _ = self.undo_stack.redo();
                if let Some(snap_entry) = popped_snap {
                    self.undo_snapshots.push_back(snap_entry);
                }
                return Err(err.into());
            }
            self.redo_snapshots.push_back(None);
        }
        while self.redo_snapshots.len() > self.undo_stack.redo_len() {
            if let Some(Some(s)) = self.redo_snapshots.pop_front() {
                self.total_snapshot_bytes =
                    self.total_snapshot_bytes.saturating_sub(s.estimated_bytes);
            }
        }
        let label = self
            .undo_labels
            .pop_back()
            .unwrap_or_else(|| "Edit".to_string());
        self.redo_labels.push_back(label.clone());
        while self.redo_labels.len() > self.undo_stack.redo_len() {
            let _ = self.redo_labels.pop_front();
        }
        self.dirty = true;
        Ok(Some(label))
    }

    /// Re-applies the most recently undone patch on `self.doc` and returns its label.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Model`] if applying the forward patch fails.
    pub fn redo(&mut self) -> Result<Option<String>, AppError> {
        let Some(entry) = self.undo_stack.redo() else {
            return Ok(None);
        };
        let popped_snap = self.redo_snapshots.pop_back();
        if let Some(Some(snap)) = popped_snap {
            self.doc = snap.after.clone();
            self.undo_snapshots.push_back(Some(snap));
        } else {
            if let Err(err) = self.doc.apply_patch(&entry.redo) {
                let _ = self.undo_stack.undo();
                if let Some(snap_entry) = popped_snap {
                    self.redo_snapshots.push_back(snap_entry);
                }
                return Err(err.into());
            }
            self.undo_snapshots.push_back(None);
        }
        while self.undo_snapshots.len() > self.undo_stack.undo_len() {
            if let Some(Some(s)) = self.undo_snapshots.pop_front() {
                self.total_snapshot_bytes =
                    self.total_snapshot_bytes.saturating_sub(s.estimated_bytes);
            }
        }
        let label = self
            .redo_labels
            .pop_back()
            .unwrap_or_else(|| "Edit".to_string());
        self.undo_labels.push_back(label.clone());
        while self.undo_labels.len() > self.undo_stack.undo_len() {
            let _ = self.undo_labels.pop_front();
        }
        self.dirty = true;
        Ok(Some(label))
    }

    /// Returns `true` when at least one undo entry is available.
    #[must_use]
    pub fn can_undo(&self) -> bool {
        self.undo_stack.undo_len() > 0
    }

    /// Returns `true` when at least one redo entry is available.
    #[must_use]
    pub fn can_redo(&self) -> bool {
        self.undo_stack.redo_len() > 0
    }

    /// Marks the document clean after saving to `path`.
    pub fn mark_saved(&mut self, path: Option<PathBuf>) {
        if let Some(p) = path {
            self.file_path = Some(p);
        }
        self.dirty = false;
    }

    /// Inspects `store` for uncommitted WAL patches matching `self.doc.content_hash()`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Model`] if reading the WAL fails.
    pub fn check_wal_recovery(&mut self, store: &ModelStore) -> Result<usize, AppError> {
        let base_hash = self.doc.content_hash();
        let patches = store.wal_load(base_hash)?;
        let count = patches.len();
        self.wal_recovery_patches = patches;
        Ok(count)
    }

    /// Replays all pending WAL crash-recovery patches onto `self.doc`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Model`] if any recovered patch fails to apply.
    pub fn apply_wal_recovery(&mut self) -> Result<usize, AppError> {
        let patches = std::mem::take(&mut self.wal_recovery_patches);
        let count = patches.len();
        for (idx, patch) in patches.into_iter().enumerate() {
            self.apply_patch(patch, format!("Recovered WAL #{}", idx + 1))?;
        }
        Ok(count)
    }

    /// Discards pending WAL recovery patches without applying them.
    pub fn discard_wal_recovery(&mut self) {
        self.wal_recovery_patches.clear();
    }

    /// Extracts evaluated [`ParamRow`] entries from `self.doc` using the document's active configuration.
    #[must_use]
    pub fn extract_param_rows(&self) -> Vec<ParamRow> {
        self.extract_param_rows_for_config(self.doc.header().active_config)
    }

    /// Extracts evaluated [`ParamRow`] entries from `self.doc`, applying parameter overrides
    /// from `active_config_id` (falling back to `self.doc.header().active_config` when `None`).
    #[must_use]
    pub fn extract_param_rows_for_config(
        &self,
        active_config_id: Option<ConfigId>,
    ) -> Vec<ParamRow> {
        let doc_units = self.doc.header().units;
        let target_cid = active_config_id.or_else(|| self.doc.header().active_config);
        let active_cfg =
            target_cid.and_then(|cid| self.doc.configs().into_iter().find(|cfg| cfg.id == cid));

        let mut raw_map = BTreeMap::new();
        let mut raw_params = Vec::new();
        for item in self.doc.items() {
            if let CstItem::Param(p) = item {
                let effective_expr = active_cfg
                    .as_ref()
                    .and_then(|cfg| cfg.param_overrides.get(&p.name))
                    .cloned()
                    .unwrap_or_else(|| p.expr.clone());
                raw_params.push((p.name.clone(), effective_expr.clone()));
                raw_map.insert(p.name.clone(), effective_expr);
            }
        }
        let table = ParameterTable::from_exprs_with_unit(&raw_map, doc_units).ok();
        raw_params
            .into_iter()
            .map(|(name, expr)| {
                let (value, error) = if let Some(ref tbl) = table {
                    if let Some(qty) = tbl.get(&name) {
                        (format_param_quantity(&expr, qty, doc_units), None)
                    } else {
                        (expr.clone(), None)
                    }
                } else {
                    match Expr::parse(&expr) {
                        Ok(_) => (expr.clone(), None),
                        Err(e) => ("ERR".to_string(), Some(e.to_string())),
                    }
                };
                ParamRow {
                    name,
                    expr,
                    value,
                    error,
                }
            })
            .collect()
    }
}

static SESSION_STORE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Removes the backing session cache `.redb` file when all [`crate::StudioState`] clones drop.
#[derive(Debug)]
pub struct SessionCacheFileGuard {
    path: PathBuf,
}

impl SessionCacheFileGuard {
    /// Returns the filesystem path of the managed temporary cache file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for SessionCacheFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Opens a fresh session-scoped `redb`-backed [`ModelStore`] in the OS temp directory
/// for incremental DAG wave checkpoint caching during parametric evaluation and undo/redo.
#[must_use]
pub fn open_session_model_store() -> Option<Arc<ModelStore>> {
    open_session_model_store_guarded().map(|(store, _guard)| {
        std::mem::forget(_guard);
        store
    })
}

/// Opens a fresh session-scoped [`ModelStore`] paired with a [`SessionCacheFileGuard`] that
/// removes the temporary `.redb` file on drop.
#[must_use]
pub fn open_session_model_store_guarded() -> Option<(Arc<ModelStore>, Arc<SessionCacheFileGuard>)> {
    let seq = SESSION_STORE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let path = std::env::temp_dir().join(format!("calibr-studio-cache-{pid}-{seq}.redb"));
    let store = ModelStore::open(&path).ok().map(Arc::new)?;
    Some((store, Arc::new(SessionCacheFileGuard { path })))
}

/// Constructs a valid empty `.calibr` [`CstDocument`] in millimetres with no features, bodies,
/// or parameters.
#[must_use]
pub fn blank_cst_document() -> CstDocument {
    let src = "calibr 1\nunits mm\nlifecycle in_work\n";
    CstDocument::parse(src).unwrap_or_else(|_| CstDocument::new(Unit::Mm))
}

/// Constructs a minimal valid editable `.calibr` [`CstDocument`] with a live parametric box body
/// and a real 3-entry `FamilyTable` (`Standard`, `Heavy-Duty`, `Lightweight`).
#[must_use]
pub fn default_cst_document() -> CstDocument {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param width = 80 mm\n",
        "param depth = 40 mm\n",
        "param height = 16 mm\n",
        "body 1 \"Main Body\"\n",
        "feature 1 box \"Base Block\" body=1 {\n",
        "    origin = [0 mm, 0 mm, 0 mm]\n",
        "    width = width\n",
        "    depth = depth\n",
        "    height = height\n",
        "}\n",
    );
    let mut doc = CstDocument::parse(src).unwrap_or_else(|_| CstDocument::new(Unit::Mm));
    let std_cfg = Configuration::new(ConfigId(1), "Standard");
    let mut heavy_cfg = Configuration::new(ConfigId(2), "Heavy-Duty");
    heavy_cfg
        .param_overrides
        .insert("height".to_string(), "24 mm".to_string());
    let mut light_cfg = Configuration::new(ConfigId(3), "Lightweight");
    light_cfg
        .param_overrides
        .insert("height".to_string(), "10 mm".to_string());
    let patch = CstPatch::new(vec![
        PatchOp::UpsertConfig(Box::new(std_cfg)),
        PatchOp::UpsertConfig(Box::new(heavy_cfg)),
        PatchOp::UpsertConfig(Box::new(light_cfg)),
        PatchOp::SetActiveConfig(Some(ConfigId(1))),
    ]);
    let _ = doc.apply_patch(&patch);
    doc
}

/// Computes combined volume (`cm³`), surface area (`cm²`), and aluminum mass (`g`) across visible scene bodies.
#[must_use]
pub fn compute_scene_mass_props(scene: &CadScene) -> (f64, f64, f64) {
    let mut vol_mm3 = 0.0_f64;
    let mut area_mm2 = 0.0_f64;

    for body in scene.bodies.values() {
        if !body.visible || is_preview_ghost_body(&body.name) {
            continue;
        }
        let pts = &body.mesh.welded_positions;
        for &[a, b, c] in &body.mesh.welded_triangles {
            let (Some(&pa), Some(&pb), Some(&pc)) = (pts.get(a), pts.get(b), pts.get(c)) else {
                continue;
            };
            let ab = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let ac = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
            let cross = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            area_mm2 +=
                0.5 * (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
            // Signed tetrahedron volume relative to origin.
            let bc = [
                pb[1] * pc[2] - pb[2] * pc[1],
                pb[2] * pc[0] - pb[0] * pc[2],
                pb[0] * pc[1] - pb[1] * pc[0],
            ];
            vol_mm3 += (pa[0] * bc[0] + pa[1] * bc[1] + pa[2] * bc[2]) / 6.0;
        }
    }

    let vol_cm3 = vol_mm3.abs() / 1000.0;
    let area_cm2 = area_mm2 / 100.0;
    // Standard 6061 aluminum density: 2.70 g/cm³.
    let mass_g = vol_cm3 * 2.70;
    (vol_cm3, area_cm2, mass_g)
}

/// Converts visible [`CadScene`] bodies into [`IoMesh`] records for disk export.
#[must_use]
pub fn scene_to_io_meshes(scene: &CadScene) -> Vec<IoMesh> {
    scene
        .bodies
        .values()
        .filter(|b| b.visible && !is_preview_ghost_body(&b.name))
        .map(|b| {
            let col = IoColorRgba::new(
                b.material.base_rgb[0],
                b.material.base_rgb[1],
                b.material.base_rgb[2],
                b.material.opacity,
            );
            IoMesh::from_tessellated(b.name.clone(), &b.mesh, Some(col))
        })
        .collect()
}

/// Exports `scene` to `path` in `format` (`STEP AP242`, `STL`, `3MF`, `OBJ`, `GLB`, `DXF`, `SVG`),
/// returning the exact byte count written to disk.
///
/// # Errors
///
/// Returns [`AppError`] if serialization or filesystem writing fails.
pub fn export_scene_to_disk(
    scene: &CadScene,
    format: &str,
    unit_str: &str,
    path: &Path,
) -> Result<usize, AppError> {
    export_scene_with_eval(scene, None, format, unit_str, path)
}

/// Exports `scene` (and live evaluated B-Rep solids when `eval` is `Some`) to `path` in `format`
/// (`STEP AP242`, `IGES 5.3`, `STL`, `3MF`, `OBJ`, `GLB`/`GLTF`, `DXF`, `SVG`), returning bytes written.
///
/// # Errors
///
/// Returns [`AppError`] if serialization or filesystem writing fails.
pub fn export_scene_with_eval(
    scene: &CadScene,
    eval: Option<&PartEvaluation>,
    format: &str,
    unit_str: &str,
    path: &Path,
) -> Result<usize, AppError> {
    let empty_meshes = BTreeMap::new();
    let empty_breps = BTreeMap::new();
    export_scene_with_eval_and_meshes(
        scene,
        eval,
        &empty_meshes,
        &empty_breps,
        format,
        unit_str,
        path,
    )
}

/// Exports `scene` together with evaluated B-Rep bodies, editable [`HalfEdgeMesh`] bodies, and
/// converted B-Rep solids to `path` in `format` (`STEP AP242`, `IGES 5.3`, `STL`, `3MF`, `OBJ`,
/// `GLB`/`GLTF`, `DXF`, `SVG`), returning bytes written.
///
/// # Errors
///
/// Returns [`AppError`] if serialization, mesh-to-B-Rep conversion, or filesystem writing fails.
pub fn export_scene_with_eval_and_meshes(
    scene: &CadScene,
    eval: Option<&PartEvaluation>,
    mesh_bodies: &BTreeMap<BodyId, HalfEdgeMesh>,
    converted_breps: &BTreeMap<BodyId, (BrepModel, Option<SolidId>)>,
    format: &str,
    unit_str: &str,
    path: &Path,
) -> Result<usize, AppError> {
    let unit = match unit_str {
        "m" => IoUnit::Metre,
        "in" => IoUnit::Inch,
        _ => IoUnit::Millimetre,
    };
    let ext_hint = path
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let fmt_upper = format.trim().to_ascii_uppercase();
    let meshes = scene_to_io_meshes(scene);
    let bytes: Vec<u8> = match fmt_upper.as_str() {
        "STL" => {
            let merged = merge_io_meshes(&meshes);
            export_stl_binary(&merged)?
        }
        "3MF" => export_3mf(
            &meshes,
            &ThreeMfConfig {
                unit,
                ..ThreeMfConfig::default()
            },
        )?,
        "OBJ" => export_obj(&meshes)?.into_bytes(),
        "GLB" | "GLTF" => export_glb(&meshes)?,
        "DXF" => {
            if let Some(ev) = eval
                && let Some(flat) = ev.flat_patterns.values().next()
                && let Ok(dxf) = crate::state::build_flat_pattern_dxf_string(flat, "Calibr Sheet")
            {
                dxf.into_bytes()
            } else if let Some(ev) = eval
                && let Ok(sheet) = build_hlr_drawing_sheet_from_eval(ev, "Calibr Part")
                && let Ok(dxf) = export_sheet_dxf(&sheet)
            {
                dxf.into_bytes()
            } else {
                let profiles = scene_bounding_profiles(scene)?;
                export_dxf_profiles(
                    &profiles,
                    &DxfExportConfig {
                        unit,
                        ..DxfExportConfig::default()
                    },
                )?
                .into_bytes()
            }
        }
        "SVG" => {
            if let Some(ev) = eval
                && let Ok(sheet) = build_hlr_drawing_sheet_from_eval(ev, "Calibr Part")
                && let Ok(svg) = export_sheet_svg(&sheet)
            {
                svg.into_bytes()
            } else {
                let profiles = scene_bounding_profiles(scene)?;
                export_svg_profiles(&profiles, &SvgExportConfig::default())?.into_bytes()
            }
        }
        "PDF/A-2B" | "PDF" | "PDFA" | "PDFA2B" => {
            let ev = eval.ok_or_else(|| {
                AppError::Render("no evaluated solid for PDF/A-2b drawing export".to_string())
            })?;
            let sheet = build_hlr_drawing_sheet_from_eval(ev, "Calibr Part")?;
            export_sheet_pdfa2b(&sheet).map_err(|e| AppError::Render(e.to_string()))?
        }
        "IGES" | "IGES 5.3" | "IGS" => {
            let (merged_model, _) =
                build_combined_brep_for_export(scene, eval, mesh_bodies, converted_breps)?;
            let iges_str = export_iges(
                &merged_model,
                &IgesConfig {
                    unit,
                    ..IgesConfig::default()
                },
            )?;
            iges_str.into_bytes()
        }
        _ if ext_hint == "igs" || ext_hint == "iges" => {
            let (merged_model, _) =
                build_combined_brep_for_export(scene, eval, mesh_bodies, converted_breps)?;
            let iges_str = export_iges(
                &merged_model,
                &IgesConfig {
                    unit,
                    ..IgesConfig::default()
                },
            )?;
            iges_str.into_bytes()
        }
        _ => {
            // STEP AP242: export ALL evaluated closed solids + open surface shells, or converted
            // analytic/NURBS B-Rep models from imported STL/OBJ/3MF meshes (never a dummy AABB box).
            let (merged_model, step_bodies) =
                build_combined_brep_for_export(scene, eval, mesh_bodies, converted_breps)?;
            let step_str = export_step(&merged_model, &step_bodies, &StepExportConfig::default())?;
            step_str.into_bytes()
        }
    };

    std::fs::write(path, &bytes)?;
    Ok(bytes.len())
}

fn build_combined_brep_for_export(
    scene: &CadScene,
    eval: Option<&PartEvaluation>,
    mesh_bodies: &BTreeMap<BodyId, HalfEdgeMesh>,
    converted_breps: &BTreeMap<BodyId, (BrepModel, Option<SolidId>)>,
) -> Result<(BrepModel, Vec<StepBody>), AppError> {
    let mut merged = BrepModel::new();
    let mut step_bodies = Vec::new();

    if let Some(ev) = eval {
        for (&bid, body_state) in &ev.bodies {
            if is_preview_ghost_body(&body_state.name) {
                continue;
            }
            let color = scene.bodies.get(&bid).map(|sb| {
                StepRgb::new(
                    f64::from(sb.material.base_rgb[0]),
                    f64::from(sb.material.base_rgb[1]),
                    f64::from(sb.material.base_rgb[2]),
                )
            });
            let is_open = body_state.open_shell.is_some();
            append_brep_into_model(
                &mut merged,
                &body_state.solid.model,
                Some(body_state.solid.solid),
                is_open,
                &body_state.name,
                color,
                &mut step_bodies,
            )?;
        }
    }

    if step_bodies.is_empty() && !converted_breps.is_empty() {
        for (&bid, (brep_model, solid_opt)) in converted_breps {
            let name = scene
                .bodies
                .get(&bid)
                .map_or_else(|| format!("Body_{}", bid.0), |sb| sb.name.clone());
            let color = scene.bodies.get(&bid).map(|sb| {
                StepRgb::new(
                    f64::from(sb.material.base_rgb[0]),
                    f64::from(sb.material.base_rgb[1]),
                    f64::from(sb.material.base_rgb[2]),
                )
            });
            append_brep_into_model(
                &mut merged,
                brep_model,
                *solid_opt,
                solid_opt.is_none(),
                &name,
                color,
                &mut step_bodies,
            )?;
        }
    }

    if step_bodies.is_empty() && !mesh_bodies.is_empty() {
        let fit_cfg = FitConfig::default();
        for (&bid, he_mesh) in mesh_bodies {
            let name = scene
                .bodies
                .get(&bid)
                .map_or_else(|| format!("MeshBody_{}", bid.0), |sb| sb.name.clone());
            let color = scene.bodies.get(&bid).map(|sb| {
                StepRgb::new(
                    f64::from(sb.material.base_rgb[0]),
                    f64::from(sb.material.base_rgb[1]),
                    f64::from(sb.material.base_rgb[2]),
                )
            });
            let (brep_model, solid_opt, _report) = mesh_to_brep_analytic(he_mesh, &fit_cfg)?;
            append_brep_into_model(
                &mut merged,
                &brep_model,
                solid_opt,
                solid_opt.is_none(),
                &name,
                color,
                &mut step_bodies,
            )?;
        }
    }

    if step_bodies.is_empty() {
        let fit_cfg = FitConfig::default();
        for (&bid, sb) in &scene.bodies {
            if !sb.visible || is_preview_ghost_body(&sb.name) || sb.mesh.welded_triangles.is_empty()
            {
                continue;
            }
            let he_mesh = tessellated_to_half_edge(&sb.mesh)?;
            let color = Some(StepRgb::new(
                f64::from(sb.material.base_rgb[0]),
                f64::from(sb.material.base_rgb[1]),
                f64::from(sb.material.base_rgb[2]),
            ));
            let (brep_model, solid_opt, _report) = mesh_to_brep_analytic(&he_mesh, &fit_cfg)?;
            append_brep_into_model(
                &mut merged,
                &brep_model,
                solid_opt,
                solid_opt.is_none(),
                &sb.name,
                color,
                &mut step_bodies,
            )?;
            let _ = bid;
        }
    }

    if step_bodies.is_empty() {
        return Err(AppError::Render(
            "no B-Rep solids, open shells, or convertible meshes available to export".to_string(),
        ));
    }

    Ok((merged, step_bodies))
}

fn append_brep_into_model(
    dst: &mut BrepModel,
    src: &BrepModel,
    primary_solid: Option<SolidId>,
    treat_as_open_shell: bool,
    body_name: &str,
    color: Option<StepRgb>,
    step_bodies: &mut Vec<StepBody>,
) -> Result<(), AppError> {
    let mut v_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();
    for (old_vid, v) in src.vertices.iter() {
        let new_vid = dst.vertices.insert(Vertex {
            point: v.point,
            exact: v.exact.clone(),
        });
        v_map.insert(old_vid, new_vid);
    }

    let mut e_map: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();
    for (old_eid, e) in src.edges.iter() {
        let (Some(&ns), Some(&ne)) = (v_map.get(&e.start), v_map.get(&e.end)) else {
            continue;
        };
        let new_eid = dst.add_edge(ns, ne, e.curve.clone(), e.t_range);
        e_map.insert(old_eid, new_eid);
    }

    let mut sh_map: BTreeMap<ShellId, ShellId> = BTreeMap::new();
    let mut created_solids: BTreeMap<SolidId, SolidId> = BTreeMap::new();
    let mut solid_shells: BTreeSet<ShellId> = BTreeSet::new();

    // First create solids + their outer and inner void shells cleanly via `create_solid_shell`.
    for (old_sid, old_solid) in src.solids.iter() {
        let (new_sid, new_outer) = dst.create_solid_shell();
        created_solids.insert(old_sid, new_sid);
        sh_map.insert(old_solid.outer_shell, new_outer);
        solid_shells.insert(old_solid.outer_shell);
        for &old_inner in &old_solid.inner_shells {
            let new_inner = dst.add_void_shell(new_sid)?;
            sh_map.insert(old_inner, new_inner);
            solid_shells.insert(old_inner);
        }
    }

    // Create standalone shells (if any open shells aren't owned by a solid).
    let mut standalone_shells: Vec<ShellId> = Vec::new();
    for (old_sh, _) in src.shells.iter() {
        if let std::collections::btree_map::Entry::Vacant(e) = sh_map.entry(old_sh) {
            let (_, new_sh) = dst.create_solid_shell();
            e.insert(new_sh);
            standalone_shells.push(new_sh);
        }
    }

    for (_, face) in src.faces.iter() {
        let Some(&new_sh) = sh_map.get(&face.shell) else {
            continue;
        };
        let outer_ces = src.loop_coedges(face.outer_loop)?;
        let mut mapped_outer = Vec::with_capacity(outer_ces.len());
        for old_ce_id in outer_ces {
            if let Some(ce) = src.coedges.get(old_ce_id)
                && let Some(&new_eid) = e_map.get(&ce.edge)
            {
                mapped_outer.push((new_eid, ce.sense, ce.pcurve.clone()));
            }
        }
        let mut mapped_inners = Vec::with_capacity(face.inner_loops.len());
        for &in_lid in &face.inner_loops {
            let ces = src.loop_coedges(in_lid)?;
            let mut inner_vec = Vec::with_capacity(ces.len());
            for old_ce_id in ces {
                if let Some(ce) = src.coedges.get(old_ce_id)
                    && let Some(&new_eid) = e_map.get(&ce.edge)
                {
                    inner_vec.push((new_eid, ce.sense, ce.pcurve.clone()));
                }
            }
            if !inner_vec.is_empty() {
                mapped_inners.push(inner_vec);
            }
        }
        if !mapped_outer.is_empty() {
            let new_fid = dst.add_face_with_loops(
                new_sh,
                face.surface.clone(),
                face.sense,
                &mapped_outer,
                &mapped_inners,
            )?;
            if let Some(nf) = dst.faces.get_mut(new_fid) {
                nf.exact_plane = face.exact_plane.clone();
            }
        }
    }

    if treat_as_open_shell {
        let target_shell = primary_solid
            .and_then(|sid| src.solids.get(sid))
            .map(|s| s.outer_shell)
            .and_then(|old_sh| sh_map.get(&old_sh).copied())
            .or_else(|| sh_map.values().next().copied());
        if let Some(new_sh) = target_shell {
            step_bodies.push(StepBody {
                name: body_name.to_string(),
                kind: StepBodyKind::OpenSurface(new_sh),
                color,
                face_colors: BTreeMap::new(),
                placement: StepPlacement::identity(),
            });
        }
        return Ok(());
    }

    if let Some(old_sid) = primary_solid
        && let Some(&new_sid) = created_solids.get(&old_sid)
    {
        step_bodies.push(StepBody {
            name: body_name.to_string(),
            kind: StepBodyKind::ClosedSolid(new_sid),
            color,
            face_colors: BTreeMap::new(),
            placement: StepPlacement::identity(),
        });
        return Ok(());
    }

    for (idx, (_, &new_sid)) in created_solids.iter().enumerate() {
        step_bodies.push(StepBody {
            name: if idx == 0 {
                body_name.to_string()
            } else {
                format!("{body_name}_{}", idx + 1)
            },
            kind: StepBodyKind::ClosedSolid(new_sid),
            color,
            face_colors: BTreeMap::new(),
            placement: StepPlacement::identity(),
        });
    }

    for new_sh in standalone_shells {
        step_bodies.push(StepBody {
            name: format!("{body_name}_Shell"),
            kind: StepBodyKind::OpenSurface(new_sh),
            color,
            face_colors: BTreeMap::new(),
            placement: StepPlacement::identity(),
        });
    }

    let _ = solid_shells;
    Ok(())
}

/// Converts a `cadr` [`TessellatedMesh`] into an editable [`HalfEdgeMesh`].
///
/// # Errors
///
/// Returns [`AppError::Mesh`] if the triangle mesh is empty or invalid.
pub fn tessellated_to_half_edge(mesh: &TessellatedMesh) -> Result<HalfEdgeMesh, AppError> {
    let mut he =
        HalfEdgeMesh::from_indexed_triangles(&mesh.welded_positions, &mesh.welded_triangles)?;
    if he.stats().boundary_edges > 0 || !he.stats().is_manifold {
        let _ = he.prepare_scan_mesh(1e-4);
    }
    Ok(he)
}

/// Converts an editable [`HalfEdgeMesh`] back into a viewport [`TessellatedMesh`].
#[must_use]
pub fn half_edge_to_tessellated(mesh: &HalfEdgeMesh) -> TessellatedMesh {
    let (positions, triangles) = mesh.to_indexed_triangles();
    let io_mesh = IoMesh {
        name: "mesh".to_string(),
        positions,
        normals: None,
        uvs: Vec::new(),
        triangles,
        triangle_faces: Vec::new(),
        color: None,
        material: None,
        foreign_metadata: None,
    };
    io_mesh_to_tessellated(&io_mesh)
}

fn merge_io_meshes(meshes: &[IoMesh]) -> IoMesh {
    let mut positions = Vec::new();
    let mut triangles = Vec::new();
    for m in meshes {
        let base = positions.len();
        positions.extend_from_slice(&m.positions);
        for &[a, b, c] in &m.triangles {
            triangles.push([a + base, b + base, c + base]);
        }
    }
    IoMesh {
        name: "calibr_export".to_string(),
        positions,
        normals: None,
        uvs: Vec::new(),
        triangles,
        triangle_faces: Vec::new(),
        color: None,
        material: None,
        foreign_metadata: None,
    }
}

fn scene_bounding_profiles(scene: &CadScene) -> Result<Vec<Profile2d>, AppError> {
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for body in scene.bodies.values() {
        if !body.visible || is_preview_ghost_body(&body.name) {
            continue;
        }
        for p in &body.mesh.welded_positions {
            for i in 0..3 {
                bmin[i] = bmin[i].min(p[i]);
                bmax[i] = bmax[i].max(p[i]);
            }
        }
    }
    let (bmin, bmax) = if bmin[0].is_finite() && bmax[0].is_finite() {
        (bmin, bmax)
    } else {
        ([0.0, 0.0, 0.0], [40.0, 30.0, 10.0])
    };
    let dx = (bmax[0] - bmin[0]).max(1.0);
    let dy = (bmax[1] - bmin[1]).max(1.0);
    let outer = ProfileLoop2d::from_segments(vec![
        ProfileSegment2d::Line {
            start: [bmin[0], bmin[1]],
            end: [bmin[0] + dx, bmin[1]],
        },
        ProfileSegment2d::Line {
            start: [bmin[0] + dx, bmin[1]],
            end: [bmin[0] + dx, bmin[1] + dy],
        },
        ProfileSegment2d::Line {
            start: [bmin[0] + dx, bmin[1] + dy],
            end: [bmin[0], bmin[1] + dy],
        },
        ProfileSegment2d::Line {
            start: [bmin[0], bmin[1] + dy],
            end: [bmin[0], bmin[1]],
        },
    ])?;
    Ok(vec![Profile2d::xy(outer, Vec::new())?])
}

/// Converts an imported [`IoMesh`] into a `cadr` [`TessellatedMesh`] for viewport display.
#[must_use]
pub fn io_mesh_to_tessellated(mesh: &IoMesh) -> TessellatedMesh {
    let mut face_normals = Vec::with_capacity(mesh.triangles.len());
    for &[a, b, c] in &mesh.triangles {
        let n = if let (Some(&pa), Some(&pb), Some(&pc)) = (
            mesh.positions.get(a),
            mesh.positions.get(b),
            mesh.positions.get(c),
        ) {
            let ab = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let ac = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
            let cr = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            let len = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
            if len > 1e-12 {
                [cr[0] / len, cr[1] / len, cr[2] / len]
            } else {
                [0.0, 0.0, 1.0]
            }
        } else {
            [0.0, 0.0, 1.0]
        };
        face_normals.push([n, n, n]);
    }

    TessellatedMesh {
        welded_positions: mesh.positions.clone(),
        welded_triangles: mesh.triangles.clone(),
        triangle_faces: mesh.triangle_faces.clone(),
        face_normals,
        edges: Vec::new(),
        vertices: BTreeMap::new(),
    }
}

/// Outcome of importing a CAD, mesh, or 2D profile file from disk.
#[derive(Debug)]
pub enum ImportedFileResult {
    /// Loaded `.calibr` CST document and optional evaluated bodies.
    CalibrDoc {
        /// Parsed canonical CST document.
        doc: CstDocument,
        /// Evaluated meshes keyed by body ID.
        bodies: Vec<(BodyId, String, TessellatedMesh)>,
    },
    /// Loaded STEP file with healing report and tessellated bodies.
    Step {
        /// STEP import and healing report.
        report: StepImportReport,
        /// Tessellated bodies extracted from the STEP model.
        bodies: Vec<(BodyId, String, TessellatedMesh)>,
    },
    /// Loaded SVG 2D profiles and extruded B-Rep bodies for live sketch/document import.
    Svg {
        /// Imported 2D closed vector profiles.
        profiles: Vec<Profile2d>,
        /// Extruded solid bodies built from the imported profiles.
        bodies: Vec<(BodyId, String, TessellatedMesh)>,
    },
    /// Loaded mesh or extruded 2D profile bodies.
    Meshes(Vec<(BodyId, String, TessellatedMesh)>),
}

/// Imports a `.calibr`, `.step`/`.stp`, `.igs`/`.iges`, `.fcstd`, `.3dm`, `.f3d`/`.f3z`, `.stl`, `.3mf`, `.obj`, `.glb`, `.dxf`, `.svg`, or `.kicad_pcb` file from disk.
///
/// # Errors
///
/// Returns [`AppError`] if the file extension is unsupported or parsing fails.
pub fn import_file_from_disk(path: &Path) -> Result<ImportedFileResult, AppError> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    match ext.as_str() {
        "calibr" => {
            let src = std::fs::read_to_string(path)?;
            let doc = CstDocument::parse(&src)?;
            let mut bodies = Vec::new();
            let empty_sketches = BTreeMap::new();
            if let Ok(eval) =
                evaluate_document(&doc, None, &empty_sketches, &EvaluatorConfig::default())
            {
                for (&bid, body_state) in &eval.bodies {
                    if let Ok(mesh) = body_state
                        .solid
                        .model
                        .tessellate_solid(body_state.solid.solid, TessellationLod::Fine)
                    {
                        bodies.push((bid, body_state.name.clone(), mesh));
                    }
                }
            }
            Ok(ImportedFileResult::CalibrDoc { doc, bodies })
        }
        "step" | "stp" => {
            let src = std::fs::read_to_string(path)?;
            let imported = import_step(&src, &StepImportConfig::default())?;
            let mut bodies = Vec::new();
            for (idx, body) in imported.bodies.iter().enumerate() {
                if let calibr::step::StepBodyKind::ClosedSolid(solid_id) = body.kind
                    && let Ok(mesh) = imported
                        .model
                        .tessellate_solid(solid_id, TessellationLod::Fine)
                {
                    bodies.push((BodyId((idx + 1) as u64), body.name.clone(), mesh));
                }
            }
            Ok(ImportedFileResult::Step {
                report: imported.report,
                bodies,
            })
        }
        "igs" | "iges" => {
            let src = std::fs::read_to_string(path)?;
            let report = import_iges(&src)?;
            let mut bodies = Vec::new();
            let mut next_id = 1_u64;
            for &solid_id in &report.solids {
                if let Ok(mesh) = report
                    .model
                    .tessellate_solid(solid_id, TessellationLod::Fine)
                {
                    bodies.push((BodyId(next_id), format!("IGES Solid {next_id}"), mesh));
                    next_id += 1;
                }
            }
            Ok(ImportedFileResult::Meshes(bodies))
        }
        "stl" => {
            let bytes = std::fs::read(path)?;
            let mesh = import_stl(&bytes)?;
            let tess = io_mesh_to_tessellated(&mesh);
            Ok(ImportedFileResult::Meshes(vec![(
                BodyId(1),
                mesh.name,
                tess,
            )]))
        }
        "3mf" => {
            let bytes = std::fs::read(path)?;
            let (_unit, meshes) = import_3mf(&bytes)?;
            let out = meshes
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    (
                        BodyId((i + 1) as u64),
                        m.name.clone(),
                        io_mesh_to_tessellated(m),
                    )
                })
                .collect();
            Ok(ImportedFileResult::Meshes(out))
        }
        "obj" => {
            let src = std::fs::read_to_string(path)?;
            let meshes = import_obj(&src)?;
            let out = meshes
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    (
                        BodyId((i + 1) as u64),
                        m.name.clone(),
                        io_mesh_to_tessellated(m),
                    )
                })
                .collect();
            Ok(ImportedFileResult::Meshes(out))
        }
        "glb" => {
            let bytes = std::fs::read(path)?;
            let meshes = import_glb(&bytes)?;
            let out = meshes
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    (
                        BodyId((i + 1) as u64),
                        m.name.clone(),
                        io_mesh_to_tessellated(m),
                    )
                })
                .collect();
            Ok(ImportedFileResult::Meshes(out))
        }
        "dxf" => {
            let src = std::fs::read_to_string(path)?;
            let mut bodies = Vec::new();
            if let Ok(profiles) = import_dxf_profiles(&src) {
                for (idx, prof) in profiles.iter().enumerate() {
                    let mut model = BrepModel::new();
                    if let Ok((solid, _)) = extrude_profile(
                        &mut model,
                        prof,
                        ExtrudeConfig::new(5.0, false, OriginFeature::new((idx + 1) as u64, 0)),
                    ) && let Ok(mesh) = model.tessellate_solid(solid, TessellationLod::Fine)
                    {
                        bodies.push((
                            BodyId((idx + 1) as u64),
                            format!("DXF Profile {}", idx + 1),
                            mesh,
                        ));
                    }
                }
            }
            if bodies.is_empty() {
                let imported = import_dxf_sketch(&src)?;
                let mut model = BrepModel::new();
                let mut min_x = f64::INFINITY;
                let mut min_y = f64::INFINITY;
                let mut max_x = f64::NEG_INFINITY;
                let mut max_y = f64::NEG_INFINITY;
                for ent in &imported.entities {
                    match ent {
                        calibr::io::SketchImportEntity::Line { start, end, .. } => {
                            for p in [start, end] {
                                min_x = min_x.min(p[0]);
                                min_y = min_y.min(p[1]);
                                max_x = max_x.max(p[0]);
                                max_y = max_y.max(p[1]);
                            }
                        }
                        calibr::io::SketchImportEntity::Circle { center, radius, .. }
                        | calibr::io::SketchImportEntity::Arc { center, radius, .. } => {
                            min_x = min_x.min(center[0] - radius);
                            min_y = min_y.min(center[1] - radius);
                            max_x = max_x.max(center[0] + radius);
                            max_y = max_y.max(center[1] + radius);
                        }
                        calibr::io::SketchImportEntity::LwPolyline { vertices, .. } => {
                            for v in vertices {
                                min_x = min_x.min(v.point[0]);
                                min_y = min_y.min(v.point[1]);
                                max_x = max_x.max(v.point[0]);
                                max_y = max_y.max(v.point[1]);
                            }
                        }
                        calibr::io::SketchImportEntity::Spline { control_points, .. } => {
                            for p in control_points {
                                min_x = min_x.min(p[0]);
                                min_y = min_y.min(p[1]);
                                max_x = max_x.max(p[0]);
                                max_y = max_y.max(p[1]);
                            }
                        }
                    }
                }
                if min_x.is_finite()
                    && max_x > min_x + 1e-6
                    && min_y.is_finite()
                    && max_y > min_y + 1e-6
                {
                    let rect = ProfileLoop2d::from_segments(vec![
                        ProfileSegment2d::Line {
                            start: [min_x, min_y],
                            end: [max_x, min_y],
                        },
                        ProfileSegment2d::Line {
                            start: [max_x, min_y],
                            end: [max_x, max_y],
                        },
                        ProfileSegment2d::Line {
                            start: [max_x, max_y],
                            end: [min_x, max_y],
                        },
                        ProfileSegment2d::Line {
                            start: [min_x, max_y],
                            end: [min_x, min_y],
                        },
                    ])?;
                    let prof = Profile2d::xy(rect, Vec::new())?;
                    if let Ok((solid, _)) = extrude_profile(
                        &mut model,
                        &prof,
                        ExtrudeConfig::new(5.0, false, OriginFeature::new(1, 0)),
                    ) && let Ok(mesh) = model.tessellate_solid(solid, TessellationLod::Fine)
                    {
                        bodies.push((BodyId(1), "DXF Sketch Bounds".to_string(), mesh));
                    }
                }
            }
            Ok(ImportedFileResult::Meshes(bodies))
        }
        "kicad_pcb" => {
            let src = std::fs::read_to_string(path)?;
            let board = import_kicad_pcb(&src)?;
            let thickness_mm = board.thickness_mm.unwrap_or(1.6).max(0.2);
            let (model, solid) = kicad_board_to_brep(&board, thickness_mm)?;
            let mesh = model.tessellate_solid(solid, TessellationLod::Fine)?;
            let label = path
                .file_stem()
                .and_then(|s| s.to_str())
                .map_or_else(|| "KiCad PCB".to_string(), |s| format!("PCB {s}"));
            Ok(ImportedFileResult::Meshes(vec![(BodyId(1), label, mesh)]))
        }
        "svg" => {
            let src = std::fs::read_to_string(path)?;
            let profiles = import_svg_profiles(&src)?;
            let mut bodies = Vec::new();
            for (idx, prof) in profiles.iter().enumerate() {
                let mut model = BrepModel::new();
                if let Ok((solid, _)) = extrude_profile(
                    &mut model,
                    prof,
                    ExtrudeConfig::new(5.0, false, OriginFeature::new((idx + 1) as u64, 0)),
                ) && let Ok(mesh) = model.tessellate_solid(solid, TessellationLod::Fine)
                {
                    bodies.push((
                        BodyId((idx + 1) as u64),
                        format!("SVG Profile {}", idx + 1),
                        mesh,
                    ));
                }
            }
            Ok(ImportedFileResult::Svg { profiles, bodies })
        }
        "fcstd" => {
            let bytes = std::fs::read(path)?;
            let doc = import_fcstd_bytes(&bytes)?;
            let (model, solids) = fcstd_to_brep(&doc)?;
            let mut bodies = Vec::new();
            for (idx, &solid_id) in solids.iter().enumerate() {
                if let Ok(mesh) = model.tessellate_solid(solid_id, TessellationLod::Fine) {
                    bodies.push((
                        BodyId((idx + 1) as u64),
                        format!("FCStd Solid {}", idx + 1),
                        mesh,
                    ));
                }
            }
            Ok(ImportedFileResult::Meshes(bodies))
        }
        "3dm" => {
            let bytes = std::fs::read(path)?;
            let doc = import_3dm_bytes(&bytes)?;
            let mut bodies = Vec::new();
            for (idx, mesh) in doc.meshes.into_iter().enumerate() {
                bodies.push((
                    BodyId((idx + 1) as u64),
                    format!("3DM Mesh {}", idx + 1),
                    mesh,
                ));
            }
            Ok(ImportedFileResult::Meshes(bodies))
        }
        "f3d" | "f3z" => {
            let bytes = std::fs::read(path)?;
            let doc = import_f3d_bytes(&bytes)?;
            let (model, solids) = f3d_to_brep(&doc, Some(&bytes))?;
            let mut bodies = Vec::new();
            for (idx, &solid_id) in solids.iter().enumerate() {
                if let Ok(mesh) = model.tessellate_solid(solid_id, TessellationLod::Fine) {
                    bodies.push((
                        BodyId((idx + 1) as u64),
                        format!("F3D Solid {}", idx + 1),
                        mesh,
                    ));
                }
            }
            Ok(ImportedFileResult::Meshes(bodies))
        }
        _ => Err(AppError::Cli(format!(
            "unsupported file extension '.{ext}' (expected .calibr, .step, .igs, .iges, .fcstd, .3dm, .f3d, .f3z, .stl, .3mf, .obj, .glb, .dxf, .svg, .kicad_pcb)"
        ))),
    }
}

/// Counts distinct B-Rep faces across all visible bodies in `scene`.
#[must_use]
pub fn count_scene_faces(scene: &CadScene) -> usize {
    scene
        .bodies
        .values()
        .filter(|b| b.visible && !is_preview_ghost_body(&b.name))
        .map(|b| {
            b.mesh
                .triangle_faces
                .iter()
                .copied()
                .collect::<BTreeSet<_>>()
                .len()
        })
        .sum()
}

/// Builds a deterministic parameter upsert [`CstPatch`].
#[must_use]
pub fn upsert_param_patch(name: impl Into<String>, expr: impl Into<String>) -> CstPatch {
    CstPatch::single(PatchOp::UpsertParam {
        name: name.into(),
        expr: expr.into(),
    })
}

/// Formats a resolved [`Quantity`] in its preferred unit (preserving explicit expression units
/// or falling back to `doc_length_unit` / canonical dimension units).
#[must_use]
pub(crate) fn format_param_quantity(
    expr_text: &str,
    qty: Quantity,
    doc_length_unit: Unit,
) -> String {
    if qty.dim == Dimension::DIMENSIONLESS {
        return format!("{:.3}", qty.value);
    }
    let preferred_unit = Expr::parse(expr_text)
        .ok()
        .and_then(|ast| first_expr_unit(&ast).filter(|u| u.dimension() == qty.dim))
        .or_else(|| {
            if qty.dim == Dimension::LENGTH {
                Some(doc_length_unit)
            } else if qty.dim == Dimension::ANGLE {
                Some(Unit::Deg)
            } else if qty.dim == Dimension::MASS {
                Some(Unit::Kg)
            } else if qty.dim == Dimension::TIME {
                Some(Unit::Second)
            } else if qty.dim == Dimension::TEMPERATURE {
                Some(Unit::Kelvin)
            } else if qty.dim == Dimension::FORCE {
                Some(Unit::Newton)
            } else if qty.dim == Dimension::PRESSURE {
                Some(Unit::Pascal)
            } else {
                None
            }
        });
    if let Some(unit) = preferred_unit
        && let Ok(converted) = to_unit(qty, unit)
    {
        return format!("{converted:.3} {}", unit.as_str());
    }
    format!("{:.3} {}", qty.value, qty.dim)
}

fn first_expr_unit(expr: &Expr) -> Option<Unit> {
    match expr {
        Expr::QuantityLiteral { unit, .. } => Some(*unit),
        Expr::Unary { expr, .. } => first_expr_unit(expr),
        Expr::Binary { lhs, rhs, .. } => first_expr_unit(lhs).or_else(|| first_expr_unit(rhs)),
        Expr::Call { args, .. } => args.iter().find_map(first_expr_unit),
        Expr::Number(_) | Expr::Constant(_) | Expr::Param(_) => None,
    }
}

fn default_unit_symbol_for_dim(dim: Dimension, doc_length_unit: Unit) -> Option<&'static str> {
    if dim == Dimension::LENGTH {
        Some(doc_length_unit.as_str())
    } else if dim == Dimension::ANGLE {
        Some(Unit::Deg.as_str())
    } else if dim == Dimension::MASS {
        Some(Unit::Kg.as_str())
    } else if dim == Dimension::TIME {
        Some(Unit::Second.as_str())
    } else if dim == Dimension::TEMPERATURE {
        Some(Unit::Kelvin.as_str())
    } else if dim == Dimension::FORCE {
        Some(Unit::Newton.as_str())
    } else if dim == Dimension::PRESSURE {
        Some(Unit::Pascal.as_str())
    } else {
        None
    }
}

/// Resolves an edited parameter expression while preserving the existing parameter's physical unit/dimension.
///
/// Bare numbers or dimensionless expressions targeting an existing dimensional parameter automatically
/// retain the parameter's existing unit (`"100"` for `"80 mm"` becomes `"100 mm"`).
///
/// # Errors
///
/// Returns [`AppError::Model`] when parsing fails, a cycle is introduced, or an explicit unit has
/// an incompatible physical dimension.
pub fn resolve_param_expr_with_unit(
    doc: &CstDocument,
    name: &str,
    raw_expr: &str,
) -> Result<String, AppError> {
    let trimmed = raw_expr.trim();
    let new_ast = Expr::parse(trimmed)?;

    let mut raw_map = BTreeMap::new();
    let mut old_raw_expr: Option<String> = None;
    for item in doc.items() {
        if let CstItem::Param(p) = item {
            if p.name == name {
                old_raw_expr = Some(p.expr.clone());
            }
            raw_map.insert(p.name.clone(), p.expr.clone());
        }
    }

    let Some(old_expr_str) = old_raw_expr else {
        raw_map.insert(name.to_string(), trimmed.to_string());
        let _ = ParameterTable::from_exprs(&raw_map)?;
        return Ok(trimmed.to_string());
    };

    let old_table = ParameterTable::from_exprs(&raw_map).ok();
    let env: BTreeMap<String, Quantity> = old_table
        .as_ref()
        .map(|tbl| tbl.values().clone())
        .unwrap_or_default();
    let new_qty = new_ast.eval(&env)?;

    let Some(old_qty) = old_table.as_ref().and_then(|tbl| tbl.get(name)) else {
        raw_map.insert(name.to_string(), trimmed.to_string());
        let _ = ParameterTable::from_exprs(&raw_map)?;
        return Ok(trimmed.to_string());
    };

    let resolved = if new_qty.dim == old_qty.dim {
        trimmed.to_string()
    } else if new_qty.dim == Dimension::DIMENSIONLESS && old_qty.dim != Dimension::DIMENSIONLESS {
        let doc_len = doc.header().units;
        let preferred_unit = Expr::parse(&old_expr_str)
            .ok()
            .and_then(|ast| {
                first_expr_unit(&ast)
                    .filter(|u| u.dimension() == old_qty.dim)
                    .map(Unit::as_str)
            })
            .or_else(|| default_unit_symbol_for_dim(old_qty.dim, doc_len))
            .ok_or_else(|| ModelError::DimensionMismatch {
                expected: old_qty.dim.to_string(),
                actual: new_qty.dim.to_string(),
            })?;
        if matches!(new_ast, Expr::Number(_) | Expr::Constant(_)) {
            format!("{trimmed} {preferred_unit}")
        } else {
            format!("({trimmed}) * 1 {preferred_unit}")
        }
    } else if old_qty.dim != Dimension::DIMENSIONLESS {
        return Err(AppError::Model(ModelError::DimensionMismatch {
            expected: old_qty.dim.to_string(),
            actual: new_qty.dim.to_string(),
        }));
    } else {
        trimmed.to_string()
    };

    raw_map.insert(name.to_string(), resolved.clone());
    let _ = ParameterTable::from_exprs(&raw_map)?;
    Ok(resolved)
}

/// Builds a parameter upsert [`CstPatch`] preserving existing unit metadata on `doc`.
///
/// # Errors
///
/// Returns [`AppError`] if the expression cannot be parsed or mismatches the parameter's dimension.
pub fn upsert_param_patch_with_unit(
    doc: &CstDocument,
    name: &str,
    raw_expr: &str,
) -> Result<(String, CstPatch), AppError> {
    let resolved = resolve_param_expr_with_unit(doc, name, raw_expr)?;
    Ok((resolved.clone(), upsert_param_patch(name, resolved)))
}

/// Returns a display material cycling deterministically by body index.
#[must_use]
pub fn default_material_for_index(idx: usize) -> DisplayMaterial {
    match idx % 4 {
        0 => DisplayMaterial::aluminum(),
        1 => DisplayMaterial::anodized_blue(),
        2 => DisplayMaterial::brass(),
        _ => DisplayMaterial::steel(),
    }
}

/// Returns `true` when an interactive desktop display session is present for native OS file dialogs.
#[must_use]
pub fn has_native_file_dialog() -> bool {
    #[cfg(target_os = "linux")]
    {
        std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some()
    }
    #[cfg(not(target_os = "linux"))]
    {
        true
    }
}

/// Opens a native OS file picker for supported CAD, mesh, and 2D vector formats.
///
/// Returns `None` if canceled or if no desktop display session is active (headless mode).
#[must_use]
pub fn open_file_dialog(default_dir: Option<&Path>) -> Option<PathBuf> {
    if !has_native_file_dialog() {
        return None;
    }
    let mut dialog = rfd::FileDialog::new()
        .set_title("Open / Import CAD File")
        .add_filter(
            "All Supported CAD Files",
            &[
                "calibr",
                "step",
                "stp",
                "igs",
                "iges",
                "fcstd",
                "3dm",
                "f3d",
                "f3z",
                "stl",
                "3mf",
                "obj",
                "glb",
                "dxf",
                "svg",
                "kicad_pcb",
            ],
        )
        .add_filter("Calibr Document", &["calibr"])
        .add_filter("STEP AP214 / AP242", &["step", "stp"])
        .add_filter("IGES 5.3", &["igs", "iges"])
        .add_filter("FreeCAD", &["fcstd"])
        .add_filter("Rhino 3DM", &["3dm"])
        .add_filter("Fusion 360", &["f3d", "f3z"])
        .add_filter("3D Mesh", &["stl", "3mf", "obj", "glb"])
        .add_filter("2D Vector", &["dxf", "svg"])
        .add_filter("ECAD PCB", &["kicad_pcb"]);
    if let Some(dir) = default_dir
        && dir.is_dir()
    {
        dialog = dialog.set_directory(dir);
    }
    dialog.pick_file()
}

/// Opens a native OS save dialog for `.calibr` CST documents.
///
/// Returns `None` if canceled or if no desktop display session is active (headless mode).
#[must_use]
pub fn save_file_dialog(default_name: &str, default_dir: Option<&Path>) -> Option<PathBuf> {
    if !has_native_file_dialog() {
        return None;
    }
    let mut dialog = rfd::FileDialog::new()
        .set_title("Save Calibr Document")
        .add_filter("Calibr Document", &["calibr"]);
    if !default_name.is_empty() {
        dialog = dialog.set_file_name(default_name);
    }
    if let Some(dir) = default_dir
        && dir.is_dir()
    {
        dialog = dialog.set_directory(dir);
    }
    dialog.save_file()
}

/// Opens a native OS save dialog filtered for the selected export `format`.
///
/// Returns `None` if canceled or if no desktop display session is active (headless mode).
#[must_use]
pub fn export_file_dialog(
    format: &str,
    default_name: &str,
    default_dir: Option<&Path>,
) -> Option<PathBuf> {
    if !has_native_file_dialog() {
        return None;
    }
    let (filter_name, exts): (&str, &[&str]) = match format {
        "IGES" | "IGES 5.3" | "IGS" => ("IGES 5.3", &["igs", "iges"]),
        "STL" => ("STL Mesh", &["stl"]),
        "3MF" => ("3MF Package", &["3mf"]),
        "OBJ" => ("Wavefront OBJ", &["obj"]),
        "GLB" => ("glTF Binary", &["glb"]),
        "DXF" => ("AutoCAD DXF", &["dxf"]),
        "SVG" => ("Scalable Vector Graphics", &["svg"]),
        "PDF/A-2b" | "PDF" => ("PDF/A-2b Vector Drawing", &["pdf"]),
        _ => ("STEP AP242", &["step", "stp"]),
    };
    let mut dialog = rfd::FileDialog::new()
        .set_title("Export CAD / Mesh / Vector")
        .add_filter(filter_name, exts);
    if !default_name.is_empty() {
        dialog = dialog.set_file_name(default_name);
    }
    if let Some(dir) = default_dir
        && dir.is_dir()
    {
        dialog = dialog.set_directory(dir);
    }
    dialog.save_file()
}

struct CombinedDrawingModel {
    model: BrepModel,
    solids: Vec<SolidId>,
    filter: HlrFilter,
    bbox: ([f64; 3], [f64; 3]),
    bom_items: Vec<(String, String, String, u32, [f64; 3])>,
}

fn collect_combined_drawing_model(
    eval: Option<&PartEvaluation>,
    assembly_components: &BTreeMap<BodyId, AssemblyComponentRecord>,
    assembly_transforms: &BTreeMap<BodyId, Se3>,
) -> Result<CombinedDrawingModel, AppError> {
    let mut merged = BrepModel::new();
    let mut solid_ids = Vec::new();
    let mut filter = HlrFilter::default();
    let mut seen_bids = BTreeSet::new();
    let mut tmp_step = Vec::new();
    let mut min_pt = [f64::INFINITY; 3];
    let mut max_pt = [f64::NEG_INFINITY; 3];
    let mut bom_accum: BTreeMap<String, (String, String, u32, [f64; 3])> = BTreeMap::new();

    let mut add_solid_entry = |bid: BodyId,
                               name: &str,
                               part_number: &str,
                               material: &str,
                               solid: &KernelSolid,
                               is_fastener: bool|
     -> Result<(), AppError> {
        let transformed = if let Some(&pose) = assembly_transforms.get(&bid)
            && !is_identity_se3(pose)
        {
            let kt = pose
                .to_kernel_transform()
                .map_err(|e| AppError::Render(format!("drawing SE(3) transform failed: {e}")))?;
            transform_solid(solid, &kt, OriginFeature::new(bid.0, 0))?.0
        } else {
            solid.clone()
        };
        if let Ok((bmin, bmax)) = transformed.bounding_box() {
            for i in 0..3 {
                min_pt[i] = min_pt[i].min(bmin[i]);
                max_pt[i] = max_pt[i].max(bmax[i]);
            }
            let center = [
                0.5 * (bmin[0] + bmax[0]),
                0.5 * (bmin[1] + bmax[1]),
                0.5 * (bmin[2] + bmax[2]),
            ];
            let entry = bom_accum
                .entry(part_number.to_string())
                .or_insert_with(|| (name.to_string(), material.to_string(), 0, center));
            entry.2 += 1;
        }
        let prev_len = tmp_step.len();
        append_brep_into_model(
            &mut merged,
            &transformed.model,
            Some(transformed.solid),
            false,
            name,
            None,
            &mut tmp_step,
        )?;
        if let Some(sb) = tmp_step.get(prev_len)
            && let StepBodyKind::ClosedSolid(new_sid) = sb.kind
        {
            solid_ids.push(new_sid);
            if is_fastener {
                filter.unsectioned_solids.insert(new_sid);
            }
        }
        Ok(())
    };

    if let Some(ev) = eval {
        for (&bid, body_state) in &ev.bodies {
            if is_preview_ghost_body(&body_state.name) {
                continue;
            }
            seen_bids.insert(bid);
            let pn = format!("PN-{:03}", bid.0);
            add_solid_entry(
                bid,
                &body_state.name,
                &pn,
                "AL 6061-T6",
                &body_state.solid,
                false,
            )?;
        }
    }
    for (&bid, rec) in assembly_components {
        if !seen_bids.insert(bid) {
            continue;
        }
        add_solid_entry(
            bid,
            &rec.name,
            &rec.part_number,
            &rec.material,
            &rec.solid,
            rec.is_fastener,
        )?;
    }

    if solid_ids.is_empty() {
        return Err(AppError::Render(
            "no evaluated solid bodies for HLR drawing".to_string(),
        ));
    }
    let bbox = if min_pt[0].is_finite() && max_pt[0].is_finite() {
        (min_pt, max_pt)
    } else {
        ([0.0, 0.0, 0.0], [80.0, 40.0, 16.0])
    };
    let bom_items = bom_accum
        .into_iter()
        .map(|(pn, (desc, mat, qty, center))| (pn, desc, mat, qty, center))
        .collect();
    Ok(CombinedDrawingModel {
        model: merged,
        solids: solid_ids,
        filter,
        bbox,
        bom_items,
    })
}

/// Builds a multi-view, multi-body HLR [`DrawingSheet`] honoring `sheet_cfg` (`SheetSize`,
/// `ProjectionStandard`, scale, section view, BOM table, and editable `TitleBlock`).
///
/// # Errors
///
/// Returns [`AppError::Render`] if no solids exist or HLR projection fails.
pub fn build_hlr_drawing_sheet_configured(
    eval: Option<&PartEvaluation>,
    assembly_components: &BTreeMap<BodyId, AssemblyComponentRecord>,
    assembly_transforms: &BTreeMap<BodyId, Se3>,
    sheet_cfg: &DrawingSheetConfig,
    doc_title: &str,
) -> Result<DrawingSheet, AppError> {
    let combined = collect_combined_drawing_model(eval, assembly_components, assembly_transforms)?;
    let hlr_cfg = HlrConfig::default();
    let standard = sheet_cfg.projection_standard;
    let scale = if sheet_cfg.scale.is_finite() && sheet_cfg.scale > 0.0 {
        sheet_cfg.scale
    } else {
        1.0
    };
    let [sheet_w, sheet_h] = sheet_cfg.size.dimensions_mm();
    let front_origin = [sheet_w * 0.28, sheet_h * 0.38];
    let pv_front = project_view(
        1,
        "FRONT",
        &combined.model,
        &combined.solids,
        ViewSpec::Orthographic {
            dir: OrthoDirection::Front,
            standard,
        },
        &combined.filter,
        front_origin,
        scale,
        &hlr_cfg,
    )
    .map_err(|e| AppError::Render(format!("front HLR projection failed: {e}")))?;

    let top_origin = recommended_ortho_origin_mm(
        &pv_front,
        pv_front.bounds_2d,
        OrthoDirection::Top,
        standard,
        30.0,
    );
    let pv_top = project_view(
        2,
        "TOP",
        &combined.model,
        &combined.solids,
        ViewSpec::Orthographic {
            dir: OrthoDirection::Top,
            standard,
        },
        &combined.filter,
        top_origin,
        scale,
        &hlr_cfg,
    )
    .map_err(|e| AppError::Render(format!("top HLR projection failed: {e}")))?;

    let right_origin = recommended_ortho_origin_mm(
        &pv_front,
        pv_front.bounds_2d,
        OrthoDirection::Right,
        standard,
        30.0,
    );
    let pv_right = if sheet_cfg.include_section {
        let mid = [
            0.5 * (combined.bbox.0[0] + combined.bbox.1[0]),
            0.5 * (combined.bbox.0[1] + combined.bbox.1[1]),
            0.5 * (combined.bbox.0[2] + combined.bbox.1[2]),
        ];
        if let Ok(plane) = HlrSectionPlane::vertical(mid, [0.0, 1.0, 0.0])
            && let Ok(sec_view) = project_view(
                3,
                "SECTION A-A",
                &combined.model,
                &combined.solids,
                ViewSpec::FullSection { plane },
                &combined.filter,
                right_origin,
                scale,
                &hlr_cfg,
            )
        {
            sec_view
        } else {
            project_view(
                3,
                "RIGHT",
                &combined.model,
                &combined.solids,
                ViewSpec::Orthographic {
                    dir: OrthoDirection::Right,
                    standard,
                },
                &combined.filter,
                right_origin,
                scale,
                &hlr_cfg,
            )
            .map_err(|e| AppError::Render(format!("right HLR projection failed: {e}")))?
        }
    } else {
        project_view(
            3,
            "RIGHT",
            &combined.model,
            &combined.solids,
            ViewSpec::Orthographic {
                dir: OrthoDirection::Right,
                standard,
            },
            &combined.filter,
            right_origin,
            scale,
            &hlr_cfg,
        )
        .map_err(|e| AppError::Render(format!("right HLR projection failed: {e}")))?
    };

    let mut meta = sheet_cfg.title_block.clone();
    if meta.title.trim().is_empty() {
        meta.title = doc_title.to_string();
    }
    meta.scale_label = DrawingSheetConfig::format_scale_label(scale);
    let mut sheet = DrawingSheet::new(sheet_cfg.size, standard, meta);
    sheet.add_view(pv_front);
    sheet.add_view(pv_top);
    sheet.add_view(pv_right);
    if combined.bom_items.len() > 1 {
        let rows: Vec<DrawBomTableRow> = combined
            .bom_items
            .iter()
            .enumerate()
            .map(|(i, (pn, desc, mat, qty, _))| DrawBomTableRow {
                item_no: (i + 1) as u32,
                part_number: pn.clone(),
                description: desc.clone(),
                material: mat.clone(),
                qty: *qty,
            })
            .collect();
        sheet.bom_tables.push(DrawBomTable {
            origin_mm: [sheet_w - 175.0, sheet_h - 20.0],
            rows,
        });
    }
    Ok(sheet)
}

/// Builds a multi-view HLR [`DrawingSheet`] (`Front`, `Top`, `Right`) from all active evaluated
/// B-Rep solids in `eval` for true-arc DXF, SVG, and PDF/A-2b export.
///
/// # Errors
///
/// Returns [`AppError::Render`] if `eval` contains no solids or HLR projection fails.
pub fn build_hlr_drawing_sheet_from_eval(
    eval: &PartEvaluation,
    doc_title: &str,
) -> Result<DrawingSheet, AppError> {
    let mut cfg = DrawingSheetConfig::with_name("Sheet 1");
    cfg.title_block.title = doc_title.to_string();
    build_hlr_drawing_sheet_configured(
        Some(eval),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &cfg,
        doc_title,
    )
}

/// Exports one or more configured drawing sheets as a multi-page ISO 19005-2 (`PDF/A-2b`) file.
///
/// # Errors
///
/// Returns [`AppError`] if sheet projection, PDF generation, or disk write fails.
pub fn export_drawing_sheets_pdfa2b_to_path(
    eval: Option<&PartEvaluation>,
    assembly_components: &BTreeMap<BodyId, AssemblyComponentRecord>,
    assembly_transforms: &BTreeMap<BodyId, Se3>,
    sheets: &[DrawingSheetConfig],
    doc_title: &str,
    path: &Path,
) -> Result<usize, AppError> {
    let mut built_sheets = Vec::with_capacity(sheets.len().max(1));
    if sheets.is_empty() {
        let default_cfg = DrawingSheetConfig::with_name("Sheet 1");
        built_sheets.push(build_hlr_drawing_sheet_configured(
            eval,
            assembly_components,
            assembly_transforms,
            &default_cfg,
            doc_title,
        )?);
    } else {
        for cfg in sheets {
            if let Some(ref resolved) = cfg.resolved_sheet {
                built_sheets.push(resolved.clone());
            } else {
                built_sheets.push(build_hlr_drawing_sheet_configured(
                    eval,
                    assembly_components,
                    assembly_transforms,
                    cfg,
                    doc_title,
                )?);
            }
        }
    }
    let bytes = export_sheets_pdfa2b(&built_sheets).map_err(|e| AppError::Render(e.to_string()))?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, &bytes)?;
    Ok(bytes.len())
}

fn tessellate_projected_view(
    pv: &ProjectedView,
    label: &str,
    rect_norm: [f32; 4],
    dimensions: Vec<DrawingDim2d>,
    use_shared_scale: bool,
) -> DrawingViewRender {
    let mut visible_segments = Vec::new();
    let mut hidden_segments = Vec::new();
    let mut center_segments = Vec::new();
    let mut hatch_segments = Vec::new();

    let mut push_seg = |layer: DrawingLayer, a: [f64; 2], b: [f64; 2]| match layer {
        DrawingLayer::Hidden => hidden_segments.push((a, b)),
        DrawingLayer::Center => center_segments.push((a, b)),
        DrawingLayer::Hatch => hatch_segments.push((a, b)),
        DrawingLayer::Visible | DrawingLayer::Border => {
            visible_segments.push((a, b));
        }
        _ => {}
    };

    for dc in &pv.curves {
        match &dc.curve {
            ViewCurve2d::Line { a, b } => push_seg(dc.layer, *a, *b),
            ViewCurve2d::Circle { center, radius } => {
                let n = 48_usize;
                for i in 0..n {
                    let t0 = (i as f64) * TAU / (n as f64);
                    let t1 = ((i + 1) as f64) * TAU / (n as f64);
                    let p0 = [center[0] + radius * t0.cos(), center[1] + radius * t0.sin()];
                    let p1 = [center[0] + radius * t1.cos(), center[1] + radius * t1.sin()];
                    push_seg(dc.layer, p0, p1);
                }
            }
            ViewCurve2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                let n = ((sweep.abs() / TAU) * 48.0).ceil().clamp(6.0, 48.0) as usize;
                for i in 0..n {
                    let t0 = start_angle + (*sweep) * (i as f64) / (n as f64);
                    let t1 = start_angle + (*sweep) * ((i + 1) as f64) / (n as f64);
                    let p0 = [center[0] + radius * t0.cos(), center[1] + radius * t0.sin()];
                    let p1 = [center[0] + radius * t1.cos(), center[1] + radius * t1.sin()];
                    push_seg(dc.layer, p0, p1);
                }
            }
            ViewCurve2d::Nurbs(curve) => {
                let (u0, u1) = curve.domain();
                let n = 24_usize;
                for i in 0..n {
                    let a = u0 + (u1 - u0) * (i as f64) / (n as f64);
                    let b = u0 + (u1 - u0) * ((i + 1) as f64) / (n as f64);
                    if let (Ok(p0), Ok(p1)) = (curve.eval(a), curve.eval(b)) {
                        push_seg(dc.layer, p0, p1);
                    }
                }
            }
        }
    }

    DrawingViewRender {
        label: label.to_string(),
        rect_norm,
        bounds_mm: pv.bounds_2d,
        visible_segments,
        hidden_segments,
        center_segments,
        hatch_segments,
        dimensions,
        section_markers: Vec::new(),
        detail_markers: Vec::new(),
        gdt_frames: Vec::new(),
        datum_tags: Vec::new(),
        balloons: Vec::new(),
        use_shared_scale,
    }
}

/// Builds a live multi-body [`DrawingSheetRender`] honoring `sheet_cfg` (`SheetSize`,
/// `ProjectionStandard`, scale, section cut, BOM table, balloons, and editable `TitleBlock`).
///
/// # Errors
///
/// Returns [`AppError::Render`] if no solids exist or HLR projection fails.
#[allow(clippy::too_many_arguments)]
pub fn build_drawing_sheet_render_configured(
    eval: Option<&PartEvaluation>,
    assembly_components: &BTreeMap<BodyId, AssemblyComponentRecord>,
    assembly_transforms: &BTreeMap<BodyId, Se3>,
    sheet_cfg: &DrawingSheetConfig,
    sheet_index: usize,
    total_sheets: usize,
    doc_title: &str,
    active_config: &str,
    unit_label: &str,
) -> Result<DrawingSheetRender, AppError> {
    let combined = collect_combined_drawing_model(eval, assembly_components, assembly_transforms)?;
    let hlr_cfg = HlrConfig::default();
    let standard = sheet_cfg.projection_standard;
    let scale = if sheet_cfg.scale.is_finite() && sheet_cfg.scale > 0.0 {
        sheet_cfg.scale
    } else {
        1.0
    };

    let pv_front = project_view(
        1,
        "FRONT",
        &combined.model,
        &combined.solids,
        ViewSpec::Orthographic {
            dir: OrthoDirection::Front,
            standard,
        },
        &combined.filter,
        [0.0, 0.0],
        scale,
        &hlr_cfg,
    )
    .map_err(|e| AppError::Render(format!("front view projection failed: {e}")))?;

    let pv_top = project_view(
        2,
        "TOP",
        &combined.model,
        &combined.solids,
        ViewSpec::Orthographic {
            dir: OrthoDirection::Top,
            standard,
        },
        &combined.filter,
        [0.0, 0.0],
        scale,
        &hlr_cfg,
    )
    .map_err(|e| AppError::Render(format!("top view projection failed: {e}")))?;

    let pv_right = if sheet_cfg.include_section {
        let mid = [
            0.5 * (combined.bbox.0[0] + combined.bbox.1[0]),
            0.5 * (combined.bbox.0[1] + combined.bbox.1[1]),
            0.5 * (combined.bbox.0[2] + combined.bbox.1[2]),
        ];
        if let Ok(plane) = HlrSectionPlane::vertical(mid, [0.0, 1.0, 0.0])
            && let Ok(sec_view) = project_view(
                3,
                "SECTION A-A",
                &combined.model,
                &combined.solids,
                ViewSpec::FullSection { plane },
                &combined.filter,
                [0.0, 0.0],
                scale,
                &hlr_cfg,
            )
        {
            sec_view
        } else {
            project_view(
                3,
                "RIGHT",
                &combined.model,
                &combined.solids,
                ViewSpec::Orthographic {
                    dir: OrthoDirection::Right,
                    standard,
                },
                &combined.filter,
                [0.0, 0.0],
                scale,
                &hlr_cfg,
            )
            .map_err(|e| AppError::Render(format!("right view projection failed: {e}")))?
        }
    } else {
        project_view(
            3,
            "RIGHT",
            &combined.model,
            &combined.solids,
            ViewSpec::Orthographic {
                dir: OrthoDirection::Right,
                standard,
            },
            &combined.filter,
            [0.0, 0.0],
            scale,
            &hlr_cfg,
        )
        .map_err(|e| AppError::Render(format!("right view projection failed: {e}")))?
    };

    let pv_iso = project_view(
        4,
        "ISOMETRIC",
        &combined.model,
        &combined.solids,
        ViewSpec::Isometric,
        &combined.filter,
        [0.0, 0.0],
        scale,
        &hlr_cfg,
    )
    .map_err(|e| AppError::Render(format!("isometric view projection failed: {e}")))?;

    let (f_min, f_max) = pv_front.bounds_2d;
    let (t_min, t_max) = pv_top.bounds_2d;
    let front_dims = if sheet_cfg.include_dims {
        let w = (f_max[0] - f_min[0]).abs() / scale;
        let h = (f_max[1] - f_min[1]).abs() / scale;
        vec![
            DrawingDim2d {
                a_mm: [f_min[0], f_min[1]],
                b_mm: [f_max[0], f_min[1]],
                dim_pt_mm: [0.5 * (f_min[0] + f_max[0]), f_min[1] - 10.0],
                label: format!("{w:.1}"),
                is_leader: false,
            },
            DrawingDim2d {
                a_mm: [f_min[0], f_min[1]],
                b_mm: [f_min[0], f_max[1]],
                dim_pt_mm: [f_min[0] - 12.0, 0.5 * (f_min[1] + f_max[1])],
                label: format!("{h:.1}"),
                is_leader: false,
            },
        ]
    } else {
        Vec::new()
    };
    let top_dims = if sheet_cfg.include_dims {
        let d = (t_max[1] - t_min[1]).abs() / scale;
        vec![DrawingDim2d {
            a_mm: [t_min[0], t_min[1]],
            b_mm: [t_min[0], t_max[1]],
            dim_pt_mm: [t_min[0] - 12.0, 0.5 * (t_min[1] + t_max[1])],
            label: format!("{d:.1}"),
            is_leader: false,
        }]
    } else {
        Vec::new()
    };

    let right_label = if sheet_cfg.include_section {
        "SECTION A-A"
    } else {
        "RIGHT"
    };

    let title_block = if sheet_cfg.show_title_block {
        let title = if sheet_cfg.title_block.title.trim().is_empty()
            || sheet_cfg.title_block.title == "UNTITLED PART"
        {
            format!("{doc_title} ({active_config})")
        } else {
            sheet_cfg.title_block.title.clone()
        };
        DrawingTitleBlock {
            title,
            material: sheet_cfg.title_block.material.clone(),
            scale: DrawingSheetConfig::format_scale_label(scale),
            units: unit_label.to_ascii_uppercase(),
            rev: sheet_cfg.revision.clone(),
            sheet: format!("{}/{}", sheet_index + 1, total_sheets.max(1)),
            third_angle: standard == ProjectionStandard::AsmeThirdAngle,
        }
    } else {
        DrawingTitleBlock {
            title: String::new(),
            material: String::new(),
            scale: DrawingSheetConfig::format_scale_label(scale),
            units: unit_label.to_ascii_uppercase(),
            rev: String::new(),
            sheet: String::new(),
            third_angle: standard == ProjectionStandard::AsmeThirdAngle,
        }
    };

    let (top_rect, front_rect, right_rect, iso_rect) = match standard {
        ProjectionStandard::AsmeThirdAngle => (
            [0.04, 0.05, 0.48, 0.47],
            [0.04, 0.51, 0.48, 0.93],
            [0.48, 0.51, 0.72, 0.93],
            [0.52, 0.05, 0.80, 0.47],
        ),
        ProjectionStandard::IsoFirstAngle => (
            [0.30, 0.51, 0.70, 0.93],
            [0.30, 0.05, 0.70, 0.47],
            [0.04, 0.05, 0.28, 0.47],
            [0.04, 0.51, 0.28, 0.93],
        ),
    };

    let mut top_view = tessellate_projected_view(&pv_top, "TOP", top_rect, top_dims, true);
    let mut front_view =
        tessellate_projected_view(&pv_front, "FRONT", front_rect, front_dims, true);
    let right_view =
        tessellate_projected_view(&pv_right, right_label, right_rect, Vec::new(), true);
    let iso_view = tessellate_projected_view(&pv_iso, "ISOMETRIC", iso_rect, Vec::new(), false);

    if sheet_cfg.include_section {
        let mid_y = 0.5 * (t_min[1] + t_max[1]);
        top_view.section_markers.push(DrawingSectionMarker {
            a_mm: [t_min[0] - 6.0, mid_y],
            b_mm: [t_max[0] + 6.0, mid_y],
            view_dir_2d: [0.0, 1.0],
            label: "A".to_string(),
        });
    }

    let bom_table = if combined.bom_items.len() > 1 {
        let rows: Vec<Vec<String>> = combined
            .bom_items
            .iter()
            .enumerate()
            .map(|(i, (pn, desc, _, qty, _))| {
                vec![
                    (i + 1).to_string(),
                    pn.clone(),
                    desc.chars().take(16).collect(),
                    qty.to_string(),
                ]
            })
            .collect();
        for (i, (_, _, _, _, center_3d)) in combined.bom_items.iter().enumerate() {
            if let Ok((p2d, _)) = pv_front.projection.project_point(*center_3d) {
                let target_mm = [p2d[0] * scale, p2d[1] * scale];
                let dy = 14.0 + (i as f64) * 8.0;
                front_view.balloons.push(DrawingBalloon {
                    target_mm,
                    center_mm: [f_max[0] + 10.0, f_max[1] + dy - 14.0],
                    item_no: (i + 1) as u32,
                });
            }
        }
        Some(DrawingBomTable {
            title: "BILL OF MATERIALS".to_string(),
            headers: vec![
                "ITEM".to_string(),
                "PART NO".to_string(),
                "DESC".to_string(),
                "QTY".to_string(),
            ],
            rows,
        })
    } else {
        None
    };

    Ok(DrawingSheetRender {
        views: vec![top_view, front_view, right_view, iso_view],
        title_block,
        bottom_inset_px: 34.0,
        bom_table,
        sheet_size_label: sheet_cfg.size_label().to_string(),
    })
}

/// Builds a live interactive [`DrawingSheetRender`] projected from `eval` via `calibr::draw::project_view`.
///
/// # Errors
///
/// Returns [`AppError::Render`] if `eval` contains no evaluated solids or HLR projection fails.
pub fn build_drawing_sheet_render_from_eval(
    eval: &PartEvaluation,
    doc_title: &str,
    active_config: &str,
    unit_label: &str,
    include_section: bool,
    include_dims: bool,
    show_title_block: bool,
) -> Result<DrawingSheetRender, AppError> {
    let mut cfg = DrawingSheetConfig::with_name("Sheet 1");
    cfg.include_section = include_section;
    cfg.include_dims = include_dims;
    cfg.show_title_block = show_title_block;
    build_drawing_sheet_render_configured(
        Some(eval),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &cfg,
        0,
        1,
        doc_title,
        active_config,
        unit_label,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::StudioState;

    #[test]
    fn export_scene_with_eval_dxf_and_svg_emit_multi_view_hlr_geometry() -> Result<(), AppError> {
        let mut state = StudioState::default();
        let _ = state.evaluate_and_sync_scene()?;
        let eval = state
            .last_eval
            .as_deref()
            .ok_or_else(|| AppError::Render("missing evaluation".to_string()))?;

        let dir =
            std::env::temp_dir().join(format!("calibr-app-hlr-export-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;

        let dxf_path = dir.join("hlr_part.dxf");
        let dxf_bytes = export_scene_with_eval(&state.scene, Some(eval), "DXF", "mm", &dxf_path)?;
        assert!(dxf_bytes > 500);
        let dxf_text = std::fs::read_to_string(&dxf_path)?;
        assert!(dxf_text.contains("AC1015"));
        let line_count = dxf_text.matches("\nLINE\n").count();
        assert!(
            line_count >= 12,
            "expected multi-view HLR DXF lines (>= 12), got {line_count}"
        );

        let svg_path = dir.join("hlr_part.svg");
        let svg_bytes = export_scene_with_eval(&state.scene, Some(eval), "SVG", "mm", &svg_path)?;
        assert!(svg_bytes > 500);
        let svg_text = std::fs::read_to_string(&svg_path)?;
        assert!(svg_text.contains("<svg"));
        let svg_lines = svg_text.matches("<line ").count();
        assert!(
            svg_lines >= 12,
            "expected multi-view HLR SVG lines (>= 12), got {svg_lines}"
        );

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn command_history_byte_budget_evicts_oldest_and_preserves_latest_undo_redo()
    -> Result<(), AppError> {
        let make_doc = |w: u32, pad_len: usize| -> Result<CstDocument, AppError> {
            let pad = "x".repeat(pad_len);
            let src =
                format!("calibr 1\nunits mm\nlifecycle in_work\n# {pad}\nparam width = {w} mm\n");
            Ok(CstDocument::parse(&src)?)
        };

        let doc0 = make_doc(10, 120)?;
        let doc1 = make_doc(20, 120)?;
        let doc2 = make_doc(30, 120)?;
        let doc3 = make_doc(40, 120)?;

        // Each snapshot pair (before + after) is ~360 bytes.
        // Budget of 500 bytes fits 1 snapshot pair but not 2, so oldest entries must evict
        // while always retaining at least the most recent undo step.
        let mut history = CommandHistory::with_capacity_and_budget(doc0, 16, 500);
        assert_eq!(history.max_snapshot_bytes(), 500);
        assert_eq!(history.total_snapshot_bytes(), 0);

        history.replace_document_undoable(doc1.clone(), "Replace #1");
        assert_eq!(history.undo_stack.undo_len(), 1);
        assert_eq!(history.undo_labels.len(), 1);
        let single_bytes = history.total_snapshot_bytes();
        assert!(single_bytes > 200);

        history.replace_document_undoable(doc2.clone(), "Replace #2");
        assert_eq!(history.undo_stack.undo_len(), 1);
        assert_eq!(history.undo_labels.len(), 1);
        assert_eq!(
            history.undo_labels.back().map(String::as_str),
            Some("Replace #2")
        );
        assert!(history.total_snapshot_bytes() <= 500);

        history.replace_document_undoable(doc3.clone(), "Replace #3");
        assert_eq!(history.undo_stack.undo_len(), 1);
        assert_eq!(history.undo_labels.len(), 1);
        assert_eq!(
            history.undo_labels.back().map(String::as_str),
            Some("Replace #3")
        );
        assert_eq!(history.doc.content_hash(), doc3.content_hash());

        // Undo restores doc2 and exhausts the undo stack (oldest entries were evicted).
        assert_eq!(history.undo()?.as_deref(), Some("Replace #3"));
        assert_eq!(history.doc.content_hash(), doc2.content_hash());
        assert!(!history.can_undo());
        assert!(history.can_redo());
        assert_eq!(history.undo()?, None);

        // Redo restores doc3 cleanly.
        assert_eq!(history.redo()?.as_deref(), Some("Replace #3"));
        assert_eq!(history.doc.content_hash(), doc3.content_hash());
        assert!(history.can_undo());
        assert!(!history.can_redo());

        // Even with a tiny budget smaller than a single snapshot, the latest undo step survives.
        let mut tiny = CommandHistory::with_capacity_and_budget(doc1, 16, 16);
        tiny.replace_document_undoable(doc2.clone(), "Oversize #1");
        tiny.replace_document_undoable(doc3.clone(), "Oversize #2");
        assert_eq!(tiny.undo_stack.undo_len(), 1);
        assert_eq!(tiny.undo()?.as_deref(), Some("Oversize #2"));
        assert_eq!(tiny.doc.content_hash(), doc2.content_hash());
        assert!(!tiny.can_undo());
        Ok(())
    }

    #[test]
    fn session_cache_file_guard_deletes_temp_redb_on_drop() -> Result<(), AppError> {
        let mut state = crate::state::StudioState::blank();
        state.open_sample("mounting-bracket")?;
        let _ = state.evaluate_and_sync_scene()?;
        let guard = state
            .cache_store_guard
            .as_ref()
            .ok_or_else(|| AppError::Render("missing session cache guard".to_owned()))?;
        let cache_path = guard.path().to_path_buf();
        assert!(
            cache_path.exists(),
            "expected active cache file at {cache_path:?}"
        );
        drop(state);
        assert!(
            !cache_path.exists(),
            "temporary cache file {cache_path:?} leaked after StudioState drop"
        );
        Ok(())
    }
}
