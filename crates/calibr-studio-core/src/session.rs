//! Host-agnostic parametric CAD session holding CST document, evaluation, undo/redo, scene, and camera.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{BrepModel, EdgeId, ShellId, SolidId, TessellationLod, Vertex, VertexId};
use calibr_features::{EvaluatorConfig, PartEvaluation, evaluate_document};
use calibr_io::{IgesConfig, IoColorRgba, IoMesh, export_iges, export_stl_binary};
use calibr_model::{CstDocument, CstItem, CstPatch, ParameterTable, PatchOp};
use calibr_step::{StepBody, StepBodyKind, StepExportConfig, StepPlacement, StepRgb, export_step};
use calibr_view::{
    CadScene, DisplayMaterial, OrbitCamera, RenderConfig, ShadingMode, render_scene,
};
use serde_json::{Value, json};

use crate::error::StudioCoreError;
use crate::history::CommandHistory;

/// Default parametric mounting bracket `.calibr` CST document.
const DEFAULT_BRACKET_CST: &str = concat!(
    "calibr 1\n",
    "units mm\n",
    "lifecycle in_work\n",
    "param width = 80 mm\n",
    "param depth = 40 mm\n",
    "param height = 16 mm\n",
    "body 1 \"Bracket Body\"\n",
    "feature 1 box \"Base Plate\" body=1 {\n",
    "    origin = [0 mm, 0 mm, 0 mm]\n",
    "    width = width\n",
    "    depth = depth\n",
    "    height = height\n",
    "}\n",
);

/// Host-agnostic, `wasm32`-clean parametric CAD studio session.
#[derive(Debug, Clone)]
pub struct StudioCoreSession {
    history: CommandHistory,
    eval: PartEvaluation,
    scene: CadScene,
    camera: OrbitCamera,
    shading_mode: ShadingMode,
    revision: u64,
}

impl StudioCoreSession {
    /// Creates a new session seeded with the default parametric mounting bracket document.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError`] if parsing, evaluating, or tessellating the default part fails.
    pub fn new_bracket() -> Result<Self, StudioCoreError> {
        Self::from_cst(DEFAULT_BRACKET_CST)
    }

    /// Creates a new session by parsing and evaluating a `.calibr` CST document string.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError`] if parsing, parametric evaluation, or tessellation fails.
    pub fn from_cst(src: &str) -> Result<Self, StudioCoreError> {
        let doc = CstDocument::parse(src)?;
        let eval = evaluate_doc(&doc)?;
        let mut scene = CadScene::new();
        sync_scene_bodies(&mut scene, &eval)?;
        if scene.bounding_box().is_some() {
            let _ = scene.fit_all(4.0 / 3.0);
        }
        let camera = scene.camera;
        let shading_mode = scene.shading;
        Ok(Self {
            history: CommandHistory::new(doc),
            eval,
            scene,
            camera,
            shading_mode,
            revision: 1,
        })
    }

    /// Returns the live canonical [`CstDocument`].
    #[must_use]
    pub fn doc(&self) -> &CstDocument {
        self.history.doc()
    }

    /// Returns the live [`CommandHistory`] undo/redo stack.
    #[must_use]
    pub fn history(&self) -> &CommandHistory {
        &self.history
    }

    /// Returns the latest evaluated [`PartEvaluation`].
    #[must_use]
    pub fn eval(&self) -> &PartEvaluation {
        &self.eval
    }

    /// Returns the live 3D [`CadScene`].
    #[must_use]
    pub fn scene(&self) -> &CadScene {
        &self.scene
    }

    /// Returns the active [`OrbitCamera`].
    #[must_use]
    pub fn camera(&self) -> &OrbitCamera {
        &self.camera
    }

    /// Returns the active [`ShadingMode`].
    #[must_use]
    pub fn shading_mode(&self) -> ShadingMode {
        self.shading_mode
    }

    /// Returns the monotonically increasing session revision counter.
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Updates or inserts a named parameter expression, re-evaluates the part, and syncs the scene.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError`] if `name` or `value` is empty, the patch is invalid,
    /// or re-evaluation fails.
    pub fn set_parameter(&mut self, name: &str, value: &str) -> Result<(), StudioCoreError> {
        let clean_name = name.trim();
        let clean_value = value.trim();
        if clean_name.is_empty() || clean_value.is_empty() {
            return Err(StudioCoreError::InvalidInput(
                "parameter name and value must be non-empty".to_string(),
            ));
        }
        let patch = CstPatch::single(PatchOp::UpsertParam {
            name: clean_name.to_string(),
            expr: clean_value.to_string(),
        });
        let applied = self
            .history
            .apply_patch(patch, format!("Set {clean_name} = {clean_value}"))?;
        if applied {
            self.rebuild_from_doc()?;
        }
        Ok(())
    }

    /// Reverts the most recent document edit and rebuilds the scene.
    ///
    /// Returns `Ok(true)` when an edit was undone, or `Ok(false)` when the undo stack is empty.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError`] if applying the inverse patch or re-evaluating fails.
    pub fn undo(&mut self) -> Result<bool, StudioCoreError> {
        if self.history.undo()?.is_some() {
            self.rebuild_from_doc()?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Re-applies the most recently undone edit and rebuilds the scene.
    ///
    /// Returns `Ok(true)` when an edit was redone, or `Ok(false)` when the redo stack is empty.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError`] if applying the forward patch or re-evaluating fails.
    pub fn redo(&mut self) -> Result<bool, StudioCoreError> {
        if self.history.redo()?.is_some() {
            self.rebuild_from_doc()?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Orbits the camera around its target by yaw `dx` and pitch `dy` in radians.
    pub fn orbit(&mut self, dx: f64, dy: f64) {
        self.camera.orbit(dx, dy);
        self.scene.camera = self.camera;
    }

    /// Pans the camera in the image plane by normalized viewport fractions `(dx, dy)`.
    pub fn pan(&mut self, dx: f64, dy: f64) {
        self.camera.pan(dx, dy);
        self.scene.camera = self.camera;
    }

    /// Zooms the camera by multiplicative `factor` (`< 1.0` zooms in, `> 1.0` zooms out).
    pub fn zoom(&mut self, factor: f64) {
        self.camera.zoom_toward_cursor(0.0, 0.0, factor);
        self.scene.camera = self.camera;
    }

    /// Updates the viewport [`ShadingMode`].
    pub fn set_shading_mode(&mut self, mode: ShadingMode) {
        self.shading_mode = mode;
        self.scene.shading = mode;
    }

    /// Rasterizes the live [`CadScene`] on CPU into a tightly packed row-major RGBA8 pixel buffer
    /// of length `4 * width.max(1) * height.max(1)`.
    #[must_use]
    pub fn render_rgba8(&self, width: u32, height: u32) -> Vec<u8> {
        let w = width.max(1);
        let h = height.max(1);
        let cfg = RenderConfig {
            width: w,
            height: h,
            supersample: 1,
            dpi_scale: 1.0,
        };
        match render_scene(&self.scene, None, &cfg) {
            Ok(frame) => frame.rgba,
            Err(_) => {
                let pixel_count = (w as usize).saturating_mul(h as usize);
                let mut fallback = Vec::with_capacity(pixel_count.saturating_mul(4));
                for _ in 0..pixel_count {
                    fallback.extend_from_slice(&[24, 27, 33, 255]);
                }
                fallback
            }
        }
    }

    /// Exports all evaluated B-Rep solids and open shells as an ISO 10303-21 STEP AP242 string.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError`] if no bodies exist or STEP serialization fails.
    pub fn export_step(&self) -> Result<String, StudioCoreError> {
        let (merged, step_bodies) = build_combined_brep(&self.eval, &self.scene)?;
        Ok(export_step(
            &merged,
            &step_bodies,
            &StepExportConfig::default(),
        )?)
    }

    /// Exports all evaluated B-Rep solids and open shells as an IGES 5.3 string.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError`] if no bodies exist or IGES serialization fails.
    pub fn export_iges(&self) -> Result<String, StudioCoreError> {
        let (merged, _) = build_combined_brep(&self.eval, &self.scene)?;
        Ok(export_iges(&merged, &IgesConfig::default())?)
    }

    /// Exports all visible tessellated scene bodies as a little-endian binary STL byte buffer.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError`] if no visible triangles exist or STL serialization fails.
    pub fn export_stl_binary(&self) -> Result<Vec<u8>, StudioCoreError> {
        let merged = merge_scene_io_meshes(&self.scene)?;
        Ok(export_stl_binary(&merged)?)
    }

    /// Returns a deterministic JSON summary of the current session state, mass properties, and parameters.
    #[must_use]
    pub fn summary_json(&self) -> Value {
        let mut raw_params: BTreeMap<String, String> = BTreeMap::new();
        for item in self.history.doc().items() {
            if let CstItem::Param(p) = item {
                raw_params.insert(p.name.clone(), p.expr.clone());
            }
        }
        let table = ParameterTable::from_exprs(&raw_params).ok();
        let mut params_json: BTreeMap<String, Value> = BTreeMap::new();
        for (name, expr) in &raw_params {
            let evaluated = table
                .as_ref()
                .and_then(|tbl| tbl.get(name))
                .map(|qty| qty.value);
            params_json.insert(
                name.clone(),
                json!({
                    "expr": expr,
                    "value": evaluated,
                }),
            );
        }

        let (volume_mm3, surface_area_mm2, mass_kg) = self
            .eval
            .combined_mass
            .as_ref()
            .map_or((0.0, 0.0, 0.0), |m| (m.volume, m.surface_area, m.mass));

        let shading_label = shading_mode_name(self.shading_mode);

        json!({
            "revision": self.revision,
            "body_count": self.eval.bodies.len(),
            "volume_mm3": volume_mm3,
            "surface_area_mm2": surface_area_mm2,
            "mass_kg": mass_kg,
            "can_undo": self.history.can_undo(),
            "can_redo": self.history.can_redo(),
            "undo_len": self.history.undo_len(),
            "redo_len": self.history.redo_len(),
            "shading_mode": shading_label,
            "doc_hash": self.eval.doc_hash.to_hex(),
            "parameters": params_json,
        })
    }

    fn rebuild_from_doc(&mut self) -> Result<(), StudioCoreError> {
        let eval = evaluate_doc(self.history.doc())?;
        self.eval = eval;
        sync_scene_bodies(&mut self.scene, &self.eval)?;
        self.scene.camera = self.camera;
        self.scene.shading = self.shading_mode;
        self.revision = self.revision.saturating_add(1);
        Ok(())
    }
}

fn evaluate_doc(doc: &CstDocument) -> Result<PartEvaluation, StudioCoreError> {
    let cfg = EvaluatorConfig {
        parallel: false,
        ..EvaluatorConfig::default()
    };
    let sketches = BTreeMap::new();
    Ok(evaluate_document(
        doc,
        doc.header().active_config,
        &sketches,
        &cfg,
    )?)
}

fn sync_scene_bodies(scene: &mut CadScene, eval: &PartEvaluation) -> Result<(), StudioCoreError> {
    let existing_ids: Vec<_> = scene.bodies.keys().copied().collect();
    for bid in existing_ids {
        let _ = scene.remove_body(bid);
    }

    let palette = [
        DisplayMaterial::aluminum(),
        DisplayMaterial::anodized_blue(),
        DisplayMaterial::brass(),
        DisplayMaterial::steel(),
        DisplayMaterial::anodized_slate(),
    ];

    for (idx, (&bid, body_state)) in eval.bodies.iter().enumerate() {
        let material = palette[idx % palette.len()];
        if body_state.open_shell.is_some() {
            let shell_id = body_state
                .solid
                .model
                .solids
                .get(body_state.solid.solid)
                .map(|s| s.outer_shell)
                .or_else(|| {
                    body_state
                        .solid
                        .model
                        .shells
                        .iter()
                        .next()
                        .map(|(id, _)| id)
                });
            if let Some(sh) = shell_id {
                scene.add_shell(
                    bid,
                    body_state.name.clone(),
                    &body_state.solid.model,
                    sh,
                    TessellationLod::Fine,
                    material,
                )?;
            }
        } else {
            scene.add_solid(
                bid,
                body_state.name.clone(),
                &body_state.solid.model,
                body_state.solid.solid,
                TessellationLod::Fine,
                material,
            )?;
        }
    }
    Ok(())
}

fn build_combined_brep(
    eval: &PartEvaluation,
    scene: &CadScene,
) -> Result<(BrepModel, Vec<StepBody>), StudioCoreError> {
    let mut merged = BrepModel::new();
    let mut step_bodies = Vec::new();

    for (&bid, body_state) in &eval.bodies {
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

    if step_bodies.is_empty() {
        return Err(StudioCoreError::EmptyScene);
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
) -> Result<(), StudioCoreError> {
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

    let mut standalone_shells: Vec<ShellId> = Vec::new();
    for (old_sh, _) in src.shells.iter() {
        if !solid_shells.contains(&old_sh)
            && let std::collections::btree_map::Entry::Vacant(e) = sh_map.entry(old_sh)
        {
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

    Ok(())
}

fn merge_scene_io_meshes(scene: &CadScene) -> Result<IoMesh, StudioCoreError> {
    let mut positions: Vec<[f64; 3]> = Vec::new();
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    let mut color: Option<IoColorRgba> = None;

    for body in scene.bodies.values() {
        if !body.visible || body.mesh.welded_triangles.is_empty() {
            continue;
        }
        let io_mesh = IoMesh::from_tessellated(
            body.name.clone(),
            &body.mesh,
            Some(IoColorRgba::new(
                body.material.base_rgb[0],
                body.material.base_rgb[1],
                body.material.base_rgb[2],
                body.material.opacity,
            )),
        );
        if color.is_none() {
            color = io_mesh.color;
        }
        let base = positions.len();
        positions.extend_from_slice(&io_mesh.positions);
        for &[a, b, c] in &io_mesh.triangles {
            triangles.push([base + a, base + b, base + c]);
        }
    }

    if triangles.is_empty() {
        return Err(StudioCoreError::EmptyScene);
    }

    Ok(IoMesh {
        name: "CalibrStudio".to_string(),
        positions,
        normals: None,
        triangles,
        triangle_faces: Vec::new(),
        color,
        uvs: Vec::new(),
        material: None,
        foreign_metadata: None,
    })
}

const fn shading_mode_name(mode: ShadingMode) -> &'static str {
    match mode {
        ShadingMode::ShadedWithEdges => "shaded_with_edges",
        ShadingMode::Wireframe => "wireframe",
        ShadingMode::HiddenLine => "hidden_line",
        ShadingMode::Zebra => "zebra",
        ShadingMode::Curvature => "curvature",
        ShadingMode::DraftAngle => "draft_angle",
        ShadingMode::RealisticPbr => "realistic_pbr",
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use calibr_view::ShadingMode;

    use super::*;

    #[test]
    fn studio_core_param_edit_undo_redo_render_and_export_bytes() -> Result<(), StudioCoreError> {
        let mut session = StudioCoreSession::new_bracket()?;
        assert_eq!(session.revision(), 1);
        let initial_vol = session
            .eval()
            .combined_mass
            .as_ref()
            .ok_or(StudioCoreError::EmptyScene)?
            .volume;
        assert!(
            (initial_vol - 51_200.0).abs() < 1e-3,
            "expected initial volume 51200 mm^3, got {initial_vol}"
        );

        session.set_parameter("width", "120 mm")?;
        assert_eq!(session.revision(), 2);
        let edited_vol = session
            .eval()
            .combined_mass
            .as_ref()
            .ok_or(StudioCoreError::EmptyScene)?
            .volume;
        assert!(
            (edited_vol - 76_800.0).abs() < 1e-3,
            "expected edited volume 76800 mm^3, got {edited_vol}"
        );
        assert!(edited_vol > initial_vol);

        assert!(session.undo()?);
        assert_eq!(session.revision(), 3);
        let restored_vol = session
            .eval()
            .combined_mass
            .as_ref()
            .ok_or(StudioCoreError::EmptyScene)?
            .volume;
        assert!(
            (restored_vol - initial_vol).abs() < 1e-6,
            "undo must restore exact volume: expected {initial_vol}, got {restored_vol}"
        );

        assert!(session.redo()?);
        assert_eq!(session.revision(), 4);
        let redone_vol = session
            .eval()
            .combined_mass
            .as_ref()
            .ok_or(StudioCoreError::EmptyScene)?
            .volume;
        assert!(
            (redone_vol - edited_vol).abs() < 1e-6,
            "redo must restore edited volume: expected {edited_vol}, got {redone_vol}"
        );

        session.orbit(0.25, 0.15);
        session.pan(0.02, -0.01);
        session.zoom(0.92);
        session.set_shading_mode(ShadingMode::ShadedWithEdges);

        let rgba = session.render_rgba8(160, 120);
        assert_eq!(rgba.len(), 160 * 120 * 4);
        let mut unique_rgb: BTreeSet<[u8; 3]> = BTreeSet::new();
        for &[r, g, b, _] in rgba.as_chunks::<4>().0 {
            unique_rgb.insert([r, g, b]);
        }
        assert!(
            unique_rgb.len() > 8,
            "expected non-blank shaded frame, found {} distinct RGB colors",
            unique_rgb.len()
        );

        let step = session.export_step()?;
        assert!(step.contains("ISO-10303-21;"));
        assert!(step.contains("END-ISO-10303-21;"));

        let iges = session.export_iges()?;
        assert!(iges.contains("S      1"));
        assert!(iges.contains("T      1"));

        let stl = session.export_stl_binary()?;
        assert!(stl.len() >= 84);
        let tri_count = u32::from_le_bytes([stl[80], stl[81], stl[82], stl[83]]);
        assert!(
            tri_count >= 12,
            "expected >= 12 STL triangles, got {tri_count}"
        );

        let summary = session.summary_json();
        assert_eq!(summary["revision"], 4);
        assert_eq!(summary["body_count"], 1);
        assert_eq!(summary["can_undo"], true);
        assert_eq!(summary["can_redo"], false);
        Ok(())
    }
}
