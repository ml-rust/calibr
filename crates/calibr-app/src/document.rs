//! Parametric `CstDocument` command history, WAL crash recovery, and real disk I/O / export helpers.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cadr::brep::{
    BrepModel, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, ProfileSegment2d,
    TessellatedMesh, TessellationLod, extrude_profile,
};
use calibr::features::{EvaluatorConfig, PartEvaluation, evaluate_document};
use calibr::io::{
    DxfExportConfig, IoColorRgba, IoMesh, IoUnit, SvgExportConfig, ThreeMfConfig, export_3mf,
    export_dxf_profiles, export_glb, export_obj, export_stl_binary, export_svg_profiles,
    import_3mf, import_dxf_profiles, import_glb, import_obj, import_stl, import_svg_profiles,
};
use calibr::model::{
    BodyId, CstDocument, CstItem, CstPatch, Expr, ModelStore, ParameterTable, PatchOp, UndoEntry,
    UndoStack, Unit,
};
use calibr::step::{StepImportConfig, StepImportReport, import_step};
use calibr::view::{CadScene, DisplayMaterial};

use crate::error::AppError;
use crate::state::ParamRow;

const DEFAULT_UNDO_CAPACITY: usize = 128;

/// Real `CstDocument` undo/redo patch stack, dirty state, file path, and WAL crash recovery buffer.
#[derive(Debug, Clone)]
pub struct CommandHistory {
    /// Live canonical parametric CST document.
    pub doc: CstDocument,
    /// Bounded invertible patch undo/redo stack.
    pub undo_stack: UndoStack,
    /// Human-readable labels aligned with `undo_stack` undo entries.
    pub undo_labels: Vec<String>,
    /// Human-readable labels aligned with `undo_stack` redo entries.
    pub redo_labels: Vec<String>,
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
    /// Creates a new [`CommandHistory`] wrapping `doc` with bounded `capacity`.
    #[must_use]
    pub fn new(doc: CstDocument, capacity: usize) -> Self {
        Self {
            doc,
            undo_stack: UndoStack::new(capacity),
            undo_labels: Vec::new(),
            redo_labels: Vec::new(),
            dirty: false,
            file_path: None,
            wal_recovery_patches: Vec::new(),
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
        self.undo_stack.push_undo(UndoEntry::new(inverse, patch));
        self.redo_labels.clear();
        if self.undo_stack.capacity() > 0 {
            while self.undo_labels.len() >= self.undo_stack.capacity() {
                self.undo_labels.remove(0);
            }
            self.undo_labels.push(label.into());
        }
        self.dirty = true;
        Ok(())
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
        let _ = self.doc.apply_patch(&entry.undo)?;
        let label = self.undo_labels.pop().unwrap_or_else(|| "Edit".to_string());
        self.redo_labels.push(label.clone());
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
        let _ = self.doc.apply_patch(&entry.redo)?;
        let label = self.redo_labels.pop().unwrap_or_else(|| "Edit".to_string());
        self.undo_labels.push(label.clone());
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

    /// Extracts evaluated [`ParamRow`] entries from `self.doc`.
    #[must_use]
    pub fn extract_param_rows(&self) -> Vec<ParamRow> {
        let mut raw_map = BTreeMap::new();
        let mut raw_params = Vec::new();
        for item in self.doc.items() {
            if let CstItem::Param(p) = item {
                raw_params.push((p.name.clone(), p.expr.clone()));
                raw_map.insert(p.name.clone(), p.expr.clone());
            }
        }
        let table = ParameterTable::from_exprs(&raw_map).ok();
        raw_params
            .into_iter()
            .map(|(name, expr)| {
                let (value, error) = if let Some(ref tbl) = table {
                    if let Some(qty) = tbl.get(&name) {
                        (format!("{:.3}", qty.value), None)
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

/// Opens a fresh session-scoped `redb`-backed [`ModelStore`] in the OS temp directory
/// for incremental DAG wave checkpoint caching during parametric evaluation and undo/redo.
#[must_use]
pub fn open_session_model_store() -> Option<Arc<ModelStore>> {
    let seq = SESSION_STORE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let path = std::env::temp_dir().join(format!("calibr-studio-cache-{pid}-{seq}.redb"));
    ModelStore::open(&path).ok().map(Arc::new)
}

/// Constructs a minimal valid editable `.calibr` [`CstDocument`] with a live parametric box body.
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
    CstDocument::parse(src).unwrap_or_else(|_| CstDocument::new(Unit::Mm))
}

/// Computes combined volume (`cm³`), surface area (`cm²`), and aluminum mass (`g`) across visible scene bodies.
#[must_use]
pub fn compute_scene_mass_props(scene: &CadScene) -> (f64, f64, f64) {
    let mut vol_mm3 = 0.0_f64;
    let mut area_mm2 = 0.0_f64;

    for body in scene.bodies.values() {
        if !body.visible {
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
        .filter(|b| b.visible)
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
/// (`STEP AP242`, `STL`, `3MF`, `OBJ`, `GLB`/`GLTF`, `DXF`, `SVG`), returning bytes written.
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
    let unit = match unit_str {
        "m" => IoUnit::Metre,
        "in" => IoUnit::Inch,
        _ => IoUnit::Millimetre,
    };
    let meshes = scene_to_io_meshes(scene);
    let bytes: Vec<u8> = match format {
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
        "GLB" | "GLTF" | "glTF" => export_glb(&meshes)?,
        "DXF" => {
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
        "SVG" => {
            let profiles = scene_bounding_profiles(scene)?;
            export_svg_profiles(&profiles, &SvgExportConfig::default())?.into_bytes()
        }
        _ => {
            // STEP AP242: export the live evaluated B-Rep solid directly when available,
            // falling back to a manifold B-Rep block matching the active scene bounds.
            if let Some(body) = eval.and_then(|ev| ev.bodies.values().next()) {
                let step_str = calibr::step::export_solid_step(
                    &body.solid.model,
                    body.solid.solid,
                    &calibr::step::StepExportConfig::default(),
                )?;
                step_str.into_bytes()
            } else {
                let (bmin, bmax) = scene
                    .bounding_box()
                    .unwrap_or(([0.0, 0.0, 0.0], [40.0, 30.0, 10.0]));
                let dx = (bmax[0] - bmin[0]).max(1.0);
                let dy = (bmax[1] - bmin[1]).max(1.0);
                let dz = (bmax[2] - bmin[2]).max(1.0);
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
                let profile = Profile2d::xy(outer, Vec::new())?;
                let mut model = BrepModel::new();
                let (solid, _) = extrude_profile(
                    &mut model,
                    &profile,
                    ExtrudeConfig::new(dz, false, OriginFeature::new(1, 0)),
                )?;
                let step_str = calibr::step::export_solid_step(
                    &model,
                    solid,
                    &calibr::step::StepExportConfig::default(),
                )?;
                step_str.into_bytes()
            }
        }
    };

    std::fs::write(path, &bytes)?;
    Ok(bytes.len())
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
    }
}

fn scene_bounding_profiles(scene: &CadScene) -> Result<Vec<Profile2d>, AppError> {
    let (bmin, bmax) = scene
        .bounding_box()
        .unwrap_or(([0.0, 0.0, 0.0], [40.0, 30.0, 10.0]));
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

/// Imports a `.calibr`, `.step`/`.stp`, `.stl`, `.3mf`, `.obj`, `.glb`, `.dxf`, or `.svg` file from disk.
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
            let profiles = import_dxf_profiles(&src)?;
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
                        format!("DXF Profile {}", idx + 1),
                        mesh,
                    ));
                }
            }
            Ok(ImportedFileResult::Meshes(bodies))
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
        _ => Err(AppError::Cli(format!(
            "unsupported file extension '.{ext}' (expected .calibr, .step, .stl, .3mf, .obj, .glb, .dxf, .svg)"
        ))),
    }
}

/// Counts distinct B-Rep faces across all visible bodies in `scene`.
#[must_use]
pub fn count_scene_faces(scene: &CadScene) -> usize {
    scene
        .bodies
        .values()
        .filter(|b| b.visible)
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
                "calibr", "step", "stp", "stl", "3mf", "obj", "glb", "dxf", "svg",
            ],
        )
        .add_filter("Calibr Document", &["calibr"])
        .add_filter("STEP AP214 / AP242", &["step", "stp"])
        .add_filter("3D Mesh", &["stl", "3mf", "obj", "glb"])
        .add_filter("2D Vector", &["dxf", "svg"]);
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
        "STL" => ("STL Mesh", &["stl"]),
        "3MF" => ("3MF Package", &["3mf"]),
        "OBJ" => ("Wavefront OBJ", &["obj"]),
        "GLB" => ("glTF Binary", &["glb"]),
        "DXF" => ("AutoCAD DXF", &["dxf"]),
        "SVG" => ("Scalable Vector Graphics", &["svg"]),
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
