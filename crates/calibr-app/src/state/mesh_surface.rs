//! `StudioState` mesh and surface workspace actions.

use std::collections::BTreeMap;

use cadr::brep::TessellationLod;
use cadr::mesh::{FitConfig, mesh_to_brep_analytic, qem_decimate};
use calibr::model::{BodyId, CstPatch, FeatureDecl, FeatureId, PatchOp};
use calibr::view::DisplayMaterial;

use super::{BodyTreeRow, InspectorPanel, StudioState};
use crate::document::{default_material_for_index, half_edge_to_tessellated};
use crate::error::AppError;

impl StudioState {
    // -------------------------------------------------------------------------
    // Mesh / Scan-to-CAD Toolbar Actions
    // -------------------------------------------------------------------------

    fn sync_mesh_body_to_scene(
        &mut self,
        bid: BodyId,
        name: Option<String>,
    ) -> Result<(), AppError> {
        let Some(he) = self.mesh_bodies.get(&bid) else {
            return Err(AppError::Render(format!(
                "no editable mesh for Body {}",
                bid.0
            )));
        };
        let tess = half_edge_to_tessellated(he);
        let mat = self.scene.bodies.get(&bid).map_or_else(
            || default_material_for_index(bid.0 as usize),
            |b| b.material,
        );
        let label = name.unwrap_or_else(|| {
            self.scene
                .bodies
                .get(&bid)
                .map_or_else(|| format!("Mesh {}", bid.0), |b| b.name.clone())
        });
        self.scene.add_mesh(bid, label.clone(), tess, mat, false)?;
        if !self.bodies.iter().any(|b| b.id == bid.0) {
            self.bodies.push(BodyTreeRow {
                id: bid.0,
                label,
                is_open_surface: he.stats().boundary_edges > 0,
                visible: true,
                color_hex: [
                    (mat.base_rgb[0] * 255.0) as u8,
                    (mat.base_rgb[1] * 255.0) as u8,
                    (mat.base_rgb[2] * 255.0) as u8,
                ],
            });
        }
        self.converted_brep_bodies.remove(&bid);
        self.bump_geometry_revision();
        Ok(())
    }

    fn active_mesh_body_id(&self) -> Result<BodyId, AppError> {
        let active = self.active_body_id();
        if self.mesh_bodies.contains_key(&active) {
            return Ok(active);
        }
        self.mesh_bodies
            .keys()
            .next()
            .copied()
            .ok_or_else(|| AppError::Render("no imported mesh body available".to_string()))
    }

    /// Translates the active [`HalfEdgeMesh`](cadr::mesh::HalfEdgeMesh) body by `delta` mm.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no editable mesh body is loaded.
    pub fn mesh_move(&mut self, delta: [f64; 3]) -> Result<(), AppError> {
        let bid = self.active_mesh_body_id()?;
        if let Some(he) = self.mesh_bodies.get_mut(&bid) {
            he.translate(delta);
        }
        self.sync_mesh_body_to_scene(bid, None)?;
        self.toast = Some((
            false,
            format!(
                "Moved mesh by [{:.1}, {:.1}, {:.1}] mm",
                delta[0], delta[1], delta[2]
            ),
        ));
        Ok(())
    }

    /// Duplicates the active [`HalfEdgeMesh`](cadr::mesh::HalfEdgeMesh) body into a new offset [`BodyId`].
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no editable mesh body is loaded.
    pub fn mesh_copy(&mut self) -> Result<BodyId, AppError> {
        let bid = self.active_mesh_body_id()?;
        let mut copy = self
            .mesh_bodies
            .get(&bid)
            .ok_or_else(|| AppError::Render("missing mesh body".to_string()))?
            .duplicate();
        copy.translate([20.0, 0.0, 0.0]);
        let new_bid = self.next_body_id();
        self.mesh_bodies.insert(new_bid, copy);
        self.sync_mesh_body_to_scene(new_bid, Some(format!("Mesh Copy {}", new_bid.0)))?;
        self.toast = Some((false, format!("Duplicated mesh → Body {}", new_bid.0)));
        Ok(new_bid)
    }

    /// Scales the active [`HalfEdgeMesh`](cadr::mesh::HalfEdgeMesh) body non-uniformly by `factors = [sx, sy, sz]` around its centroid.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no editable mesh body is loaded.
    pub fn mesh_scale(&mut self, factors: [f64; 3]) -> Result<(), AppError> {
        let bid = self.active_mesh_body_id()?;
        if let Some(he) = self.mesh_bodies.get_mut(&bid) {
            let verts = he.vertices();
            let n = verts.len().max(1) as f64;
            let mut centroid = [0.0; 3];
            for v in verts {
                centroid[0] += v.position[0];
                centroid[1] += v.position[1];
                centroid[2] += v.position[2];
            }
            centroid = [centroid[0] / n, centroid[1] / n, centroid[2] / n];
            he.scale_xyz(centroid, factors);
        }
        self.sync_mesh_body_to_scene(bid, None)?;
        self.toast = Some((
            false,
            format!(
                "Scaled mesh [{:.2}, {:.2}, {:.2}]",
                factors[0], factors[1], factors[2]
            ),
        ));
        Ok(())
    }

    /// Cuts the active [`HalfEdgeMesh`](cadr::mesh::HalfEdgeMesh) body with a capped plane cut.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no editable mesh body is loaded.
    pub fn mesh_plane_cut(&mut self, origin: [f64; 3], normal: [f64; 3]) -> Result<(), AppError> {
        let bid = self.active_mesh_body_id()?;
        let cut_mesh = self
            .mesh_bodies
            .get(&bid)
            .ok_or_else(|| AppError::Render("missing mesh body".to_string()))?
            .plane_cut(origin, normal, true);
        self.mesh_bodies.insert(bid, cut_mesh);
        self.sync_mesh_body_to_scene(bid, None)?;
        self.toast = Some((false, "Applied capped plane cut to mesh".to_string()));
        Ok(())
    }

    /// Applies volume-preserving Taubin Laplacian smoothing to the active [`HalfEdgeMesh`](cadr::mesh::HalfEdgeMesh).
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no editable mesh body is loaded.
    pub fn mesh_smooth(&mut self, iterations: usize) -> Result<(), AppError> {
        let bid = self.active_mesh_body_id()?;
        if let Some(he) = self.mesh_bodies.get_mut(&bid) {
            he.taubin_smooth(iterations.max(1), 0.5, -0.53);
        }
        self.sync_mesh_body_to_scene(bid, None)?;
        self.toast = Some((false, format!("Taubin smoothed mesh ({iterations} iters)")));
        Ok(())
    }

    /// Runs scan mesh cleanup (`prepare_scan_mesh`) on the active [`HalfEdgeMesh`](cadr::mesh::HalfEdgeMesh).
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no editable mesh body is loaded.
    pub fn mesh_repair(&mut self) -> Result<cadr::mesh::ScanPrepReport, AppError> {
        let bid = self.active_mesh_body_id()?;
        let report = self
            .mesh_bodies
            .get_mut(&bid)
            .ok_or_else(|| AppError::Render("missing mesh body".to_string()))?
            .prepare_scan_mesh(1e-4);
        self.sync_mesh_body_to_scene(bid, None)?;
        self.toast = Some((
            false,
            format!(
                "Repaired mesh: {} welded, {} fins removed, {} flipped",
                report.welded_vertices, report.removed_non_manifold_fins, report.flipped_faces
            ),
        ));
        Ok(report)
    }

    /// Decimates the active [`HalfEdgeMesh`](cadr::mesh::HalfEdgeMesh) via Garland-Heckbert QEM (`qem_decimate`).
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no editable mesh body is loaded or decimation fails.
    pub fn mesh_decimate(&mut self, keep_ratio: f64) -> Result<usize, AppError> {
        let bid = self.active_mesh_body_id()?;
        let he = self
            .mesh_bodies
            .get(&bid)
            .ok_or_else(|| AppError::Render("missing mesh body".to_string()))?;
        let target = ((he.face_count() as f64) * keep_ratio.clamp(0.1, 0.95))
            .round()
            .max(4.0) as usize;
        let decimated = qem_decimate(he, target)?;
        let out_tris = decimated.face_count();
        self.mesh_bodies.insert(bid, decimated);
        self.sync_mesh_body_to_scene(bid, None)?;
        self.toast = Some((false, format!("QEM decimated mesh → {out_tris} tris")));
        Ok(out_tris)
    }

    /// Converts the active [`HalfEdgeMesh`](cadr::mesh::HalfEdgeMesh) into an analytic/NURBS B-Rep solid via
    /// [`mesh_to_brep_analytic`] and caches it for clean STEP AP242 / IGES 5.3 export.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no editable mesh body is loaded or B-Rep fitting fails.
    pub fn mesh_convert_to_brep(&mut self) -> Result<cadr::mesh::MeshToBRepReport, AppError> {
        let bid = self.active_mesh_body_id()?;
        let he = self
            .mesh_bodies
            .get(&bid)
            .ok_or_else(|| AppError::Render("missing mesh body".to_string()))?;
        let (model, solid_opt, report) = mesh_to_brep_analytic(he, &FitConfig::default())?;
        if let Some(sid) = solid_opt {
            let mat = self
                .scene
                .bodies
                .get(&bid)
                .map_or(DisplayMaterial::aluminum(), |b| b.material);
            let name = self
                .scene
                .bodies
                .get(&bid)
                .map_or_else(|| format!("Converted B-Rep {}", bid.0), |b| b.name.clone());
            self.scene
                .add_solid(bid, name, &model, sid, TessellationLod::Fine, mat)?;
        }
        self.converted_brep_bodies.insert(bid, (model, solid_opt));
        self.bump_geometry_revision();
        let total_faces = report.plane_count
            + report.cylinder_count
            + report.sphere_count
            + report.cone_count
            + report.torus_count
            + report.nurbs_count;
        self.toast = Some((
            false,
            format!(
                "Converted mesh → B-Rep ({total_faces} faces, watertight={})",
                report.watertight
            ),
        ));
        Ok(report)
    }

    // -------------------------------------------------------------------------
    // Surface Workspace & Knit-to-Solid Inspector
    // -------------------------------------------------------------------------

    /// Appends a parametric `loft_surface` open NURBS surface sheet feature from real picked
    /// B-Rep edges or named 2D sketches with explicit `continuity` (`"G0"`, `"G1"`, `"G2"`).
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if fewer than 2 section curves are provided or evaluation fails.
    pub fn surface_loft_from_refs(
        &mut self,
        section_edges: &[(u64, String)],
        section_sketches: &[String],
        continuity: &str,
    ) -> Result<FeatureId, AppError> {
        if section_edges.len() + section_sketches.len() < 2 {
            return Err(AppError::Cli(
                "Loft Surface requires at least 2 picked B-Rep edges or 2D sketches".to_string(),
            ));
        }
        let fid = self.next_feature_id();
        let bid = self.next_body_id();
        let label = format!("Loft Surface {}", fid.0);
        let mut deps = Vec::new();
        let mut edge_specs = Vec::with_capacity(section_edges.len());
        for (ebid, anchor) in section_edges {
            if let Some(d) = self.latest_feature_id_for_body(BodyId(*ebid))
                && !deps.contains(&d)
            {
                deps.push(d);
            }
            edge_specs.push(format!("{ebid}:{anchor}"));
        }
        let mut params = BTreeMap::new();
        if !edge_specs.is_empty() {
            params.insert("section_edges".to_string(), edge_specs.join(" | "));
        }
        if !section_sketches.is_empty() {
            params.insert(
                "section_sketches".to_string(),
                format!("[{}]", section_sketches.join(", ")),
            );
        }
        let cont = match continuity.trim().to_ascii_lowercase().as_str() {
            "g0" | "position" => "g0",
            "g1" | "tangent" => "g1",
            _ => "g2",
        };
        params.insert("continuity".to_string(), cont.to_string());
        let mut decl = FeatureDecl::new(fid, "loft_surface", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(bid);
        let patch = CstPatch::new(vec![
            PatchOp::UpsertBody {
                id: bid,
                name: label.clone(),
            },
            PatchOp::InsertFeature {
                before: self.insert_before_feature(),
                feature: Box::new(decl),
            },
        ]);
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Created open surface: {label}")));
        Ok(fid)
    }

    /// Appends a parametric `loft_surface` from currently selected B-Rep edges or document sketches.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if fewer than 2 section edges or sketches exist, or evaluation fails.
    pub fn surface_loft(&mut self) -> Result<FeatureId, AppError> {
        let mut section_edges = Vec::new();
        let selected_edges: Vec<(BodyId, cadr::brep::EdgeId)> = self
            .scene
            .selection
            .selected_edges
            .iter()
            .copied()
            .collect();
        for (bid, eid) in selected_edges {
            let fallback_pt = self
                .body_solid_and_history(bid)
                .and_then(|(s, _)| {
                    let e = s.model.edges.get(eid)?;
                    e.curve.try_eval(0.5 * (e.t_range.0 + e.t_range.1)).ok()
                })
                .unwrap_or([0.0, 0.0, 0.0]);
            let anchor = self.resolve_edge_ptn_anchor(bid, eid, fallback_pt);
            section_edges.push((bid.0, anchor));
        }
        if section_edges.len() >= 2 {
            return self.surface_loft_from_refs(&section_edges, &[], "g2");
        }
        let sketches: Vec<String> = self
            .active_sketches_map()
            .keys()
            .filter(|k| *k != "active_sketch")
            .cloned()
            .collect();
        if sketches.len() >= 2 {
            return self.surface_loft_from_refs(&[], &sketches[..2], "g2");
        }
        Err(AppError::Cli(
            "Loft Surface requires at least 2 selected B-Rep edges or 2 named sketches".to_string(),
        ))
    }

    /// Appends a parametric `sweep_surface` open NURBS surface sheet feature from real picked
    /// B-Rep edges or named 2D sketches.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if profile or rail is missing, or evaluation fails.
    pub fn surface_sweep_from_refs(
        &mut self,
        profile_edge: Option<(u64, &str)>,
        profile_sketch: Option<&str>,
        rail_edge: Option<(u64, &str)>,
        rail_sketch: Option<&str>,
        rail2_edge: Option<(u64, &str)>,
        continuity: &str,
    ) -> Result<FeatureId, AppError> {
        if profile_edge.is_none() && profile_sketch.is_none() {
            return Err(AppError::Cli(
                "Sweep Surface requires a picked profile edge or 2D sketch".to_string(),
            ));
        }
        if rail_edge.is_none() && rail_sketch.is_none() {
            return Err(AppError::Cli(
                "Sweep Surface requires a picked guide rail edge or 2D sketch".to_string(),
            ));
        }
        let fid = self.next_feature_id();
        let bid = self.next_body_id();
        let label = format!("Sweep Surface {}", fid.0);
        let mut deps = Vec::new();
        let mut push_dep = |ebid: u64| {
            if let Some(d) = self.latest_feature_id_for_body(BodyId(ebid))
                && !deps.contains(&d)
            {
                deps.push(d);
            }
        };
        let mut params = BTreeMap::new();
        if let Some((ebid, anchor)) = profile_edge {
            push_dep(ebid);
            params.insert("profile_edge".to_string(), format!("{ebid}:{anchor}"));
        }
        if let Some(sk) = profile_sketch {
            params.insert("profile_sketch".to_string(), sk.to_string());
        }
        if let Some((ebid, anchor)) = rail_edge {
            push_dep(ebid);
            params.insert("rail_edge".to_string(), format!("{ebid}:{anchor}"));
        }
        if let Some(sk) = rail_sketch {
            params.insert("rail_sketch".to_string(), sk.to_string());
        }
        if let Some((ebid, anchor)) = rail2_edge {
            push_dep(ebid);
            params.insert("rail2_edge".to_string(), format!("{ebid}:{anchor}"));
        }
        let cont = match continuity.trim().to_ascii_lowercase().as_str() {
            "g0" | "position" => "g0",
            "g1" | "tangent" => "g1",
            _ => "g2",
        };
        params.insert("continuity".to_string(), cont.to_string());
        let mut decl = FeatureDecl::new(fid, "sweep_surface", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(bid);
        let patch = CstPatch::new(vec![
            PatchOp::UpsertBody {
                id: bid,
                name: label.clone(),
            },
            PatchOp::InsertFeature {
                before: self.insert_before_feature(),
                feature: Box::new(decl),
            },
        ]);
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Created open surface: {label}")));
        Ok(fid)
    }

    /// Appends a parametric `sweep_surface` from currently selected B-Rep edges or document sketches.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if fewer than 2 edges or sketches are available.
    pub fn surface_sweep(&mut self) -> Result<FeatureId, AppError> {
        let selected_edges: Vec<(BodyId, cadr::brep::EdgeId)> = self
            .scene
            .selection
            .selected_edges
            .iter()
            .copied()
            .collect();
        if selected_edges.len() >= 2 {
            let resolve = |bid: BodyId, eid: cadr::brep::EdgeId| -> (u64, String) {
                let pt = self
                    .body_solid_and_history(bid)
                    .and_then(|(s, _)| {
                        let e = s.model.edges.get(eid)?;
                        e.curve.try_eval(0.5 * (e.t_range.0 + e.t_range.1)).ok()
                    })
                    .unwrap_or([0.0, 0.0, 0.0]);
                (bid.0, self.resolve_edge_ptn_anchor(bid, eid, pt))
            };
            let p = resolve(selected_edges[0].0, selected_edges[0].1);
            let r = resolve(selected_edges[1].0, selected_edges[1].1);
            let r2 = selected_edges.get(2).map(|&(b, e)| resolve(b, e));
            return self.surface_sweep_from_refs(
                Some((p.0, &p.1)),
                None,
                Some((r.0, &r.1)),
                None,
                r2.as_ref().map(|(b, a)| (*b, a.as_str())),
                "g2",
            );
        }
        let sketches: Vec<String> = self
            .active_sketches_map()
            .keys()
            .filter(|k| *k != "active_sketch")
            .cloned()
            .collect();
        if sketches.len() >= 2 {
            return self.surface_sweep_from_refs(
                None,
                Some(&sketches[0]),
                None,
                Some(&sketches[1]),
                None,
                "g2",
            );
        }
        Err(AppError::Cli(
            "Sweep Surface requires 2 selected B-Rep edges (profile + rail) or 2 named sketches"
                .to_string(),
        ))
    }

    /// Appends a parametric `boundary_surface` (Coons/Gordon fill) open surface feature from
    /// picked B-Rep edges or named 2D sketches.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if fewer than 2 boundary curves are provided or evaluation fails.
    pub fn surface_boundary_fill_from_refs(
        &mut self,
        target_body: Option<BodyId>,
        boundary_edges: &[(u64, String)],
        boundary_sketches: &[String],
        continuity: &str,
        tolerance_mm: f64,
    ) -> Result<FeatureId, AppError> {
        if boundary_edges.len() + boundary_sketches.len() < 2 {
            return Err(AppError::Cli(
                "Boundary Fill requires at least 2 picked B-Rep edges or 2D sketches".to_string(),
            ));
        }
        let fid = self.next_feature_id();
        let (bid, create_body) = match target_body {
            Some(existing) if self.bodies.iter().any(|b| b.id == existing.0) => (existing, false),
            _ => (self.next_body_id(), true),
        };
        let label = format!("Boundary Fill {}", fid.0);
        let mut deps = Vec::new();
        if !create_body && let Some(d) = self.latest_feature_id_for_body(bid) {
            deps.push(d);
        }
        let mut edge_specs = Vec::with_capacity(boundary_edges.len());
        for (ebid, anchor) in boundary_edges {
            if let Some(d) = self.latest_feature_id_for_body(BodyId(*ebid))
                && !deps.contains(&d)
            {
                deps.push(d);
            }
            edge_specs.push(format!("{ebid}:{anchor}"));
        }
        let cont = match continuity.trim().to_ascii_lowercase().as_str() {
            "g0" | "position" => "g0",
            "g1" | "tangent" => "g1",
            _ => "g2",
        };
        let mut params = BTreeMap::new();
        if !edge_specs.is_empty() {
            params.insert("boundary_edges".to_string(), edge_specs.join(" | "));
        }
        if !boundary_sketches.is_empty() {
            params.insert(
                "boundary_sketches".to_string(),
                format!("[{}]", boundary_sketches.join(", ")),
            );
        }
        params.insert("continuity".to_string(), cont.to_string());
        params.insert("tolerance".to_string(), format!("{tolerance_mm:.4} mm"));
        let mut decl = FeatureDecl::new(fid, "boundary_surface", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(bid);
        let mut ops = Vec::new();
        if create_body {
            ops.push(PatchOp::UpsertBody {
                id: bid,
                name: label.clone(),
            });
        }
        ops.push(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        let patch = CstPatch::new(ops);
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Created boundary surface: {label}")));
        Ok(fid)
    }

    /// Appends a parametric `boundary_surface` from selected B-Rep edges or document sketches.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if fewer than 2 edges or sketches exist, or evaluation fails.
    pub fn surface_boundary_fill(&mut self) -> Result<FeatureId, AppError> {
        let mut boundary_edges = Vec::new();
        let selected_edges: Vec<(BodyId, cadr::brep::EdgeId)> = self
            .scene
            .selection
            .selected_edges
            .iter()
            .copied()
            .collect();
        for (bid, eid) in selected_edges {
            let pt = self
                .body_solid_and_history(bid)
                .and_then(|(s, _)| {
                    let e = s.model.edges.get(eid)?;
                    e.curve.try_eval(0.5 * (e.t_range.0 + e.t_range.1)).ok()
                })
                .unwrap_or([0.0, 0.0, 0.0]);
            boundary_edges.push((bid.0, self.resolve_edge_ptn_anchor(bid, eid, pt)));
        }
        if boundary_edges.len() >= 2 {
            return self.surface_boundary_fill_from_refs(None, &boundary_edges, &[], "g2", 1e-2);
        }
        let sketches: Vec<String> = self
            .active_sketches_map()
            .keys()
            .filter(|k| *k != "active_sketch")
            .cloned()
            .collect();
        if sketches.len() >= 2 {
            return self.surface_boundary_fill_from_refs(None, &[], &sketches, "g2", 1e-2);
        }
        Err(AppError::Cli(
            "Boundary Fill requires at least 2 selected B-Rep edges or 2 named sketches"
                .to_string(),
        ))
    }

    /// Appends a `surface_extend` feature extending an open surface along `side` by `distance_mm`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no open surface exists or evaluation fails.
    pub fn surface_extend(&mut self, distance_mm: f64) -> Result<FeatureId, AppError> {
        self.surface_extend_with(None, None, "u_max", distance_mm)
    }

    /// Appends a `surface_extend` feature extending `target_body` (and optional `face_anchor`)
    /// along `side` (`"u_min"`, `"u_max"`, `"v_min"`, `"v_max"`) by `distance_mm`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no open surface exists or evaluation fails.
    pub fn surface_extend_with(
        &mut self,
        target_body: Option<BodyId>,
        face_anchor: Option<&str>,
        side: &str,
        distance_mm: f64,
    ) -> Result<FeatureId, AppError> {
        let target_body = target_body.unwrap_or_else(|| {
            self.bodies
                .iter()
                .find(|b| b.is_open_surface)
                .map(|b| BodyId(b.id))
                .unwrap_or_else(|| self.active_body_id())
        });
        let fid = self.next_feature_id();
        let label = format!("Extend Surface {}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        if let Some(anchor) = face_anchor {
            params.insert("face".to_string(), anchor.to_string());
        }
        let norm_side = match side.trim().to_ascii_lowercase().as_str() {
            "u_min" | "umin" | "-u" => "u_min",
            "v_min" | "vmin" | "-v" => "v_min",
            "v_max" | "vmax" | "+v" => "v_max",
            _ => "u_max",
        };
        params.insert("side".to_string(), norm_side.to_string());
        params.insert("distance".to_string(), format!("{distance_mm:.2} mm"));
        let mut decl = FeatureDecl::new(fid, "surface_extend", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Extended surface +{distance_mm:.1} mm")));
        Ok(fid)
    }

    /// Appends a `surface_knit` feature sewing open surfaces within `tolerance_mm`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if fewer than one open surface exists or knitting fails.
    pub fn surface_knit(&mut self, tolerance_mm: f64) -> Result<FeatureId, AppError> {
        let open_ids: Vec<BodyId> = self
            .bodies
            .iter()
            .filter(|b| b.is_open_surface)
            .map(|b| BodyId(b.id))
            .collect();
        if open_ids.is_empty() {
            return Err(AppError::Render(
                "no open surface bodies available to knit".to_string(),
            ));
        }
        let fid = self.next_feature_id();
        let out_bid = open_ids[0];
        let label = format!("Knit Surface {}", fid.0);
        let list = format!(
            "[{}]",
            open_ids
                .iter()
                .map(|b| b.0.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
        let deps: Vec<FeatureId> = open_ids
            .iter()
            .filter_map(|&b| self.latest_feature_id_for_body(b))
            .collect();
        let mut params = BTreeMap::new();
        params.insert("source_bodies".to_string(), list);
        params.insert("tolerance".to_string(), format!("{tolerance_mm:.4} mm"));
        let mut decl = FeatureDecl::new(fid, "surface_knit", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(out_bid);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.open_surface_knit_inspector(tolerance_mm);
        self.toast = Some((
            false,
            format!(
                "Knitted {} surfaces (tol {tolerance_mm:.3} mm)",
                open_ids.len()
            ),
        ));
        Ok(fid)
    }

    /// Appends a `thicken` feature converting an open surface shell into a watertight solid.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no open surface body exists or thickening fails.
    pub fn surface_thicken(&mut self, thickness_mm: f64) -> Result<FeatureId, AppError> {
        self.surface_thicken_with(None, thickness_mm, false)
    }

    /// Appends a `thicken` feature on `target_body` with `thickness_mm` and `symmetric` flag.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no open surface body exists or thickening fails.
    pub fn surface_thicken_with(
        &mut self,
        target_body: Option<BodyId>,
        thickness_mm: f64,
        symmetric: bool,
    ) -> Result<FeatureId, AppError> {
        let target_body = target_body.unwrap_or_else(|| {
            self.bodies
                .iter()
                .find(|b| b.is_open_surface)
                .map(|b| BodyId(b.id))
                .unwrap_or_else(|| self.active_body_id())
        });
        let fid = self.next_feature_id();
        let label = format!("Thicken {thickness_mm:.1}mm #{}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("thickness".to_string(), format!("{thickness_mm:.2} mm"));
        params.insert("symmetric".to_string(), symmetric.to_string());
        let mut decl = FeatureDecl::new(fid, "thicken", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((
            false,
            format!("Thickened open surface → solid ({thickness_mm:.1} mm)"),
        ));
        Ok(fid)
    }

    /// Appends an `offset_face` (when `face_anchor` is `Some`) or `offset_solid` feature.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no target body exists or evaluation fails.
    pub fn surface_offset_with(
        &mut self,
        target_body: Option<BodyId>,
        face_anchor: Option<&str>,
        offset_mm: f64,
    ) -> Result<FeatureId, AppError> {
        let target_body = target_body.unwrap_or_else(|| self.active_body_id());
        let fid = self.next_feature_id();
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let (kind, label, params) = if let Some(anchor) = face_anchor {
            let mut p = BTreeMap::new();
            p.insert("target".to_string(), anchor.to_string());
            p.insert("distance".to_string(), format!("{offset_mm:.3} mm"));
            (
                "offset_face",
                format!("Offset Face {offset_mm:.1}mm #{}", fid.0),
                p,
            )
        } else {
            let mut p = BTreeMap::new();
            p.insert("distance".to_string(), format!("{offset_mm:.3} mm"));
            (
                "offset_solid",
                format!("Offset Body {offset_mm:.1}mm #{}", fid.0),
                p,
            )
        };
        let mut decl = FeatureDecl::new(fid, kind, label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Offset surface/body by {offset_mm:.2} mm")));
        Ok(fid)
    }

    /// Opens `InspectorPanel::SurfaceKnit` displaying live free boundary edge counts across open shells.
    pub fn open_surface_knit_inspector(&mut self, tolerance_mm: f64) {
        let open_body_count = self.bodies.iter().filter(|b| b.is_open_surface).count();
        let free_edges: usize = self
            .scene
            .bodies
            .values()
            .filter(|b| b.is_open_surface)
            .map(|b| b.open_boundary_edges.len())
            .sum();
        let prev_thicken = match self.inspector {
            InspectorPanel::SurfaceKnit { thicken_mm, .. } if thicken_mm > 0.0 => thicken_mm,
            _ => 2.0,
        };
        self.inspector = InspectorPanel::SurfaceKnit {
            free_edges,
            tolerance_mm: tolerance_mm.max(1e-5),
            thicken_mm: prev_thicken,
            open_body_count,
        };
    }

    /// Appends a real `surface_trim` CST feature trimming `target_body` against `tool_body`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `target_body == tool_body` or B-Rep trimming fails.
    #[allow(clippy::too_many_arguments)]
    pub fn surface_trim_bodies(
        &mut self,
        target_body: BodyId,
        tool_body: BodyId,
        keep_target_positive: bool,
        keep_tool_positive: bool,
        keep_tool: bool,
        consume_tool: bool,
        tolerance_mm: f64,
    ) -> Result<FeatureId, AppError> {
        if target_body == tool_body {
            return Err(AppError::Cli(
                "Surface Trim requires distinct Target and Tool surface bodies".to_string(),
            ));
        }
        let fid = self.next_feature_id();
        let label = format!("Surface Trim {}", fid.0);
        let mut deps = Vec::new();
        if let Some(d) = self.latest_feature_id_for_body(target_body) {
            deps.push(d);
        }
        if let Some(d) = self.latest_feature_id_for_body(tool_body)
            && !deps.contains(&d)
        {
            deps.push(d);
        }
        let mut params = BTreeMap::new();
        params.insert("target_body".to_string(), target_body.0.to_string());
        params.insert("tool_body".to_string(), tool_body.0.to_string());
        params.insert(
            "keep_target_positive".to_string(),
            keep_target_positive.to_string(),
        );
        params.insert(
            "keep_tool_positive".to_string(),
            keep_tool_positive.to_string(),
        );
        params.insert("keep_tool".to_string(), keep_tool.to_string());
        params.insert("consume_tool".to_string(), consume_tool.to_string());
        params.insert("tolerance".to_string(), format!("{tolerance_mm:.4} mm"));
        let mut decl = FeatureDecl::new(fid, "surface_trim", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((
            false,
            format!(
                "Trimmed surface Body {} with Body {}",
                target_body.0, tool_body.0
            ),
        ));
        Ok(fid)
    }

    /// Trims two selected or active open surface bodies against each other without creating
    /// synthetic helper surfaces.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if fewer than two open surface bodies exist or B-Rep trimming fails.
    pub fn surface_trim(&mut self) -> Result<FeatureId, AppError> {
        let selected_open: Vec<BodyId> = self
            .scene
            .selection
            .selected_bodies
            .iter()
            .copied()
            .filter(|bid| {
                self.bodies
                    .iter()
                    .any(|b| b.id == bid.0 && b.is_open_surface)
            })
            .collect();
        let open_ids: Vec<BodyId> = if selected_open.len() >= 2 {
            selected_open
        } else {
            self.bodies
                .iter()
                .filter(|b| b.is_open_surface)
                .map(|b| BodyId(b.id))
                .collect()
        };
        if open_ids.len() < 2 {
            return Err(AppError::Render(
                "Surface Trim requires at least 2 open surface bodies (target and tool)"
                    .to_string(),
            ));
        }
        self.surface_trim_bodies(open_ids[0], open_ids[1], true, true, false, true, 0.01)
    }
}
