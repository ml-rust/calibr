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

    /// Appends a parametric `loft_surface` open NURBS surface sheet feature and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if patching or evaluation fails.
    pub fn surface_loft(&mut self) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let bid = self.next_body_id();
        let label = format!("Loft Surface {}", fid.0);
        let mut params = BTreeMap::new();
        params.insert(
            "sections".to_string(),
            "[[0 mm, 0 mm, 0 mm], [40 mm, 0 mm, 0 mm]] | [[0 mm, 30 mm, 0 mm], [40 mm, 30 mm, 0 mm]]".to_string(),
        );
        let mut decl = FeatureDecl::new(fid, "loft_surface", label.clone()).with_params(params);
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

    /// Appends a parametric `sweep_surface` open NURBS surface sheet feature and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if patching or evaluation fails.
    pub fn surface_sweep(&mut self) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let bid = self.next_body_id();
        let label = format!("Sweep Surface {}", fid.0);
        let mut params = BTreeMap::new();
        params.insert(
            "profile_points".to_string(),
            "[[0 mm, 0 mm, 0 mm], [15 mm, 0 mm, 5 mm], [30 mm, 0 mm, 0 mm]]".to_string(),
        );
        params.insert(
            "rail_points".to_string(),
            "[[0 mm, 0 mm, 0 mm], [0 mm, 20 mm, 3 mm], [0 mm, 40 mm, 0 mm]]".to_string(),
        );
        let mut decl = FeatureDecl::new(fid, "sweep_surface", label.clone()).with_params(params);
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

    /// Appends a parametric `boundary_surface` (Coons/Gordon fill) open surface feature.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if patching or evaluation fails.
    pub fn surface_boundary_fill(&mut self) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let bid = self.next_body_id();
        let label = format!("Boundary Fill {}", fid.0);
        let mut params = BTreeMap::new();
        params.insert(
            "boundary_curves".to_string(),
            "[[0 mm, 0 mm, 0 mm], [30 mm, 0 mm, 0 mm]] | [[30 mm, 0 mm, 0 mm], [30 mm, 30 mm, 0 mm]] | [[30 mm, 30 mm, 0 mm], [0 mm, 30 mm, 0 mm]] | [[0 mm, 30 mm, 0 mm], [0 mm, 0 mm, 0 mm]]".to_string(),
        );
        let mut decl = FeatureDecl::new(fid, "boundary_surface", label.clone()).with_params(params);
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
        self.toast = Some((false, format!("Created boundary surface: {label}")));
        Ok(fid)
    }

    /// Appends a `surface_extend` feature extending an open surface along `+U` by `distance_mm`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no open surface exists or evaluation fails.
    pub fn surface_extend(&mut self, distance_mm: f64) -> Result<FeatureId, AppError> {
        let target_body = self
            .bodies
            .iter()
            .find(|b| b.is_open_surface)
            .map(|b| BodyId(b.id))
            .unwrap_or_else(|| self.active_body_id());
        let fid = self.next_feature_id();
        let label = format!("Extend Surface {}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("side".to_string(), "u_max".to_string());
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
        let target_body = self
            .bodies
            .iter()
            .find(|b| b.is_open_surface)
            .map(|b| BodyId(b.id))
            .unwrap_or_else(|| self.active_body_id());
        let fid = self.next_feature_id();
        let label = format!("Thicken {thickness_mm:.1}mm #{}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("thickness".to_string(), format!("{thickness_mm:.2} mm"));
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
        self.inspector = InspectorPanel::SurfaceKnit {
            free_edges,
            tolerance_mm: tolerance_mm.max(1e-5),
            open_body_count,
        };
    }

    /// Appends a real `surface_trim` CST feature trimming the active open surface against a second
    /// open surface (auto-creating a crossing tool surface when fewer than two open surfaces exist).
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if patching or B-Rep evaluation fails.
    pub fn surface_trim(&mut self) -> Result<FeatureId, AppError> {
        let mut open_ids: Vec<BodyId> = self
            .bodies
            .iter()
            .filter(|b| b.is_open_surface)
            .map(|b| BodyId(b.id))
            .collect();
        if open_ids.is_empty() {
            let _ = self.surface_loft()?;
            open_ids = self
                .bodies
                .iter()
                .filter(|b| b.is_open_surface)
                .map(|b| BodyId(b.id))
                .collect();
        }
        let target_body = open_ids
            .first()
            .copied()
            .unwrap_or_else(|| self.active_body_id());
        let target_bbox = self.body_bounding_box(target_body);
        let existing_tool = self.last_eval.as_ref().and_then(|eval| {
            let target_solid = &eval.bodies.get(&target_body)?.solid;
            open_ids.iter().skip(1).copied().find(|&cand| {
                let Some(tool_body) = eval.bodies.get(&cand) else {
                    return false;
                };
                let probe_spec = calibr::features::SurfaceTrimSpec {
                    target_body,
                    tool_body: cand,
                    keep_target_positive: true,
                    keep_tool_positive: true,
                    keep_tool: false,
                    consume_tool: true,
                    tolerance_mm: 0.01,
                };
                calibr::features::kernel_surface_trim(
                    target_solid,
                    &tool_body.solid,
                    &probe_spec,
                    cadr::brep::OriginFeature::new(0, 0),
                )
                .is_ok()
            })
        });
        let tool_body = if let Some(cand) = existing_tool {
            cand
        } else {
            let tool_fid = self.next_feature_id();
            let tool_bid = self.next_body_id();
            let tool_label = format!("Trim Tool Surface {}", tool_fid.0);
            let (bmin, bmax) = target_bbox.unwrap_or(([0.0, 0.0, 0.0], [40.0, 30.0, 0.0]));
            let mx = 0.5 * (bmin[0] + bmax[0]);
            let y0 = bmin[1] - 10.0;
            let y1 = bmax[1] + 10.0;
            let z0 = bmin[2] - 15.0;
            let z1 = bmax[2] + 15.0;
            let mut tool_params = BTreeMap::new();
            tool_params.insert(
                "sections".to_string(),
                format!(
                    "[[{mx:.2} mm, {y0:.2} mm, {z0:.2} mm], [{mx:.2} mm, {y1:.2} mm, {z0:.2} mm]] | [[{mx:.2} mm, {y0:.2} mm, {z1:.2} mm], [{mx:.2} mm, {y1:.2} mm, {z1:.2} mm]]"
                ),
            );
            let mut tool_decl = FeatureDecl::new(tool_fid, "loft_surface", tool_label.clone())
                .with_params(tool_params);
            tool_decl.body = Some(tool_bid);
            let tool_patch = CstPatch::new(vec![
                PatchOp::UpsertBody {
                    id: tool_bid,
                    name: tool_label,
                },
                PatchOp::InsertFeature {
                    before: self.insert_before_feature(),
                    feature: Box::new(tool_decl),
                },
            ]);
            self.apply_cst_patch(tool_patch, "Add Trim Tool Surface")?;
            tool_bid
        };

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
        params.insert("keep_target_positive".to_string(), "true".to_string());
        params.insert("consume_tool".to_string(), "true".to_string());
        params.insert("tolerance".to_string(), "0.01 mm".to_string());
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
}
