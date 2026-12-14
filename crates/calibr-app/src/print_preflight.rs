//! Interactive 3D Print Pre-Flight state, scene analysis runner, color-coded 3D viewport
//! highlight overlays, and 1-click Drop to Build Plate actions.

use std::collections::BTreeMap;

use calibr::model::{BodyId, CstPatch, FeatureDecl, FeatureId, PatchOp};
use calibr::sim::{
    PrintBodyInput, PrintPreflightConfig, PrintPreflightReport, analyze_print_preflight,
};
use calibr::view::{OverlayLine3d, SceneBody};
use serde::{Deserialize, Serialize};

use crate::state::{InspectorPanel, StudioState};

/// Vivid red overlay color for floating bodies and disconnected print islands.
const COLOR_FLOATING_OR_ISLAND: [f32; 4] = [0.95, 0.22, 0.22, 1.0];
/// Warm amber overlay color for downward overhang triangle centroid markers.
const COLOR_OVERHANG: [f32; 4] = [0.98, 0.72, 0.14, 1.0];
/// Magenta overlay color for unmatched open-surface free boundary edges.
const COLOR_OPEN_EDGE: [f32; 4] = [0.92, 0.20, 0.85, 1.0];
/// Cyan overlay color for thin-wall region centroid markers.
const COLOR_THIN_WALL: [f32; 4] = [0.16, 0.80, 0.96, 1.0];

/// Interactive state for the 3D Print Pre-Flight inspector panel and viewport overlays.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PrintPreflightState {
    /// Configurable print pre-flight thresholds (overhang angle, build plate Z, tolerances, build volume, min wall).
    pub config: PrintPreflightConfig,
    /// Most recent evaluated print pre-flight report, if computed.
    pub report: Option<PrintPreflightReport>,
    /// Overlay line segments emitted by the most recent print pre-flight pass so non-preflight
    /// overlays in `scene.overlays` are preserved across recomputes and clears.
    #[serde(skip)]
    pub(crate) emitted_overlays: Vec<OverlayLine3d>,
}

impl PartialEq for PrintPreflightState {
    fn eq(&self, other: &Self) -> bool {
        self.config == other.config && self.report == other.report
    }
}

impl PrintPreflightState {
    fn sanitize_config(&mut self) {
        if !self.config.max_overhang_deg.is_finite() {
            self.config.max_overhang_deg = 45.0;
        } else {
            self.config.max_overhang_deg = self.config.max_overhang_deg.clamp(0.0, 90.0);
        }
        if !self.config.build_plate_z_mm.is_finite() {
            self.config.build_plate_z_mm = 0.0;
        }
        if !self.config.bed_contact_tol_mm.is_finite() || self.config.bed_contact_tol_mm < 0.0 {
            self.config.bed_contact_tol_mm = 0.1;
        }
        if !self.config.island_contact_tol_mm.is_finite() || self.config.island_contact_tol_mm < 0.0
        {
            self.config.island_contact_tol_mm = 0.1;
        }
        if !self.config.bed_size_xy_mm[0].is_finite() || self.config.bed_size_xy_mm[0] <= 0.0 {
            self.config.bed_size_xy_mm[0] = 250.0;
        }
        if !self.config.bed_size_xy_mm[1].is_finite() || self.config.bed_size_xy_mm[1] <= 0.0 {
            self.config.bed_size_xy_mm[1] = 250.0;
        }
        if !self.config.max_z_mm.is_finite() || self.config.max_z_mm <= 0.0 {
            self.config.max_z_mm = 250.0;
        }
        if !self.config.min_wall_thickness_mm.is_finite() || self.config.min_wall_thickness_mm < 0.0
        {
            self.config.min_wall_thickness_mm = 0.8;
        }
    }
}

impl StudioState {
    /// Opens the 3D Print Pre-Flight inspector panel and runs [`Self::recompute_print_preflight`].
    pub fn open_print_preflight(&mut self) {
        if self.exploded_view || self.inspector == InspectorPanel::ExplodedView {
            self.close_explode_panel();
        }
        self.inspector = InspectorPanel::PrintPreflight;
        self.recompute_print_preflight();
    }

    /// Evaluates 3D print pre-flight checks across all visible scene bodies, stores the report,
    /// and emits color-coded 3D viewport overlays into `self.scene.overlays`.
    pub fn recompute_print_preflight(&mut self) {
        self.print_preflight.sanitize_config();

        let visible_bodies: Vec<&SceneBody> =
            self.scene.bodies.values().filter(|b| b.visible).collect();

        let converted_indices: Vec<Vec<[u32; 3]>> = visible_bodies
            .iter()
            .map(|b| {
                let mut indices = Vec::with_capacity(b.mesh.welded_triangles.len());
                for &[i0, i1, i2] in &b.mesh.welded_triangles {
                    if let (Ok(u0), Ok(u1), Ok(u2)) =
                        (u32::try_from(i0), u32::try_from(i1), u32::try_from(i2))
                    {
                        indices.push([u0, u1, u2]);
                    }
                }
                indices
            })
            .collect();

        let inputs: Vec<PrintBodyInput<'_>> = visible_bodies
            .iter()
            .zip(converted_indices.iter())
            .map(|(b, indices)| PrintBodyInput {
                body_id: b.id,
                name: b.name.as_str(),
                positions: b.mesh.welded_positions.as_slice(),
                indices: indices.as_slice(),
                is_open_surface: b.is_open_surface,
                open_boundary_edge_count: b.open_boundary_edges.len(),
            })
            .collect();

        let report = analyze_print_preflight(&inputs, &self.print_preflight.config);

        let mut overlays: Vec<OverlayLine3d> = Vec::new();
        for (finding, body_src) in report.bodies.iter().zip(visible_bodies.iter()) {
            if finding.floating_above_bed
                || finding.disconnected_island
                || finding.exceeds_build_volume
            {
                push_aabb_wireframe(
                    &mut overlays,
                    finding.bbox_min_mm,
                    finding.bbox_max_mm,
                    COLOR_FLOATING_OR_ISLAND,
                );
            }

            let extent = (finding.bbox_max_mm[0] - finding.bbox_min_mm[0])
                .max(finding.bbox_max_mm[1] - finding.bbox_min_mm[1])
                .max(finding.bbox_max_mm[2] - finding.bbox_min_mm[2]);
            let half = (extent * 0.03).clamp(0.6, 3.0);

            if !finding.overhang_centroids_mm.is_empty() {
                for &c in &finding.overhang_centroids_mm {
                    push_cross_marker(&mut overlays, c, half, COLOR_OVERHANG);
                }
            }

            if !finding.thin_wall_centroids_mm.is_empty() {
                for &c in &finding.thin_wall_centroids_mm {
                    push_cross_marker(&mut overlays, c, half, COLOR_THIN_WALL);
                }
            }

            if finding.is_open_surface {
                for &(a, b) in &body_src.open_boundary_edges {
                    overlays.push(OverlayLine3d {
                        start: a,
                        end: b,
                        color: COLOR_OPEN_EDGE,
                    });
                }
            }
        }

        strip_emitted_overlays(
            &mut self.scene.overlays,
            &self.print_preflight.emitted_overlays,
        );
        self.print_preflight.emitted_overlays = overlays.clone();
        self.scene.overlays.extend(overlays);
        self.print_preflight.report = Some(report);
        self.bump_scene_revision();
    }

    /// Clears only 3D print pre-flight highlight overlays while preserving unrelated overlays.
    pub fn clear_print_preflight_highlights(&mut self) {
        strip_emitted_overlays(
            &mut self.scene.overlays,
            &self.print_preflight.emitted_overlays,
        );
        self.print_preflight.emitted_overlays.clear();
        self.bump_scene_revision();
    }

    /// Drops a single body onto `self.print_preflight.config.build_plate_z_mm` along world `Z`,
    /// recording an undoable `drop_to_workplane` CST feature for CST-backed bodies or updating
    /// scene geometry directly for standalone imported meshes, then recomputes print pre-flight.
    pub fn drop_body_to_build_plate(&mut self, body_id: BodyId) -> bool {
        let bed_z = finite_or(self.print_preflight.config.build_plate_z_mm, 0.0);
        let Some((name, min_z)) = self.scene.bodies.get(&body_id).and_then(|body| {
            let min_z = scene_body_min_z(body)?;
            Some((body.name.clone(), min_z))
        }) else {
            return false;
        };
        let dz = bed_z - min_z;
        if !dz.is_finite() || dz.abs() <= 1e-9 {
            return false;
        }

        let doc_owns_body = self.history.doc.bodies().iter().any(|b| b.id == body_id);
        if doc_owns_body {
            let fid = self.next_feature_id();
            let before = self.insert_before_feature();
            let deps: Vec<FeatureId> = self
                .latest_feature_id_for_body(body_id)
                .into_iter()
                .collect();
            let mut params = BTreeMap::new();
            params.insert("body".to_string(), body_id.0.to_string());
            params.insert("plane_z".to_string(), format!("{bed_z:.4} mm"));
            let decl = FeatureDecl::new(fid, "drop_to_workplane", format!("Drop to Bed {}", fid.0))
                .with_body(Some(body_id))
                .with_deps(deps)
                .with_params(params);
            let patch = CstPatch::single(PatchOp::InsertFeature {
                before,
                feature: Box::new(decl),
            });
            if let Err(err) = self.apply_cst_patch(patch, format!("Drop '{name}' to build plate")) {
                self.toast = Some((true, format!("Drop to build plate failed: {err}")));
                return false;
            }
            self.recompute_print_preflight();
            self.toast = Some((
                false,
                format!("Dropped '{name}' to build plate (dZ = {dz:+.2} mm)"),
            ));
            return true;
        }

        let eye = self.scene.camera.eye;
        let shifted = self
            .scene
            .bodies
            .get_mut(&body_id)
            .and_then(|body| drop_scene_body_to_z(body, bed_z, eye));
        if shifted.is_some() {
            self.bump_geometry_revision();
            self.recompute_print_preflight();
            self.toast = Some((
                false,
                format!("Dropped '{name}' to build plate (dZ = {dz:+.2} mm)"),
            ));
            true
        } else {
            false
        }
    }

    /// Drops all floating bodies identified by the current print pre-flight check onto the build plate.
    pub fn drop_all_floating_to_build_plate(&mut self) -> usize {
        let floating_ids: Vec<BodyId> = self
            .print_preflight
            .report
            .as_ref()
            .map(|r| {
                r.bodies
                    .iter()
                    .filter(|b| b.floating_above_bed)
                    .map(|b| b.body_id)
                    .collect()
            })
            .unwrap_or_default();

        let bed_z = finite_or(self.print_preflight.config.build_plate_z_mm, 0.0);
        let eye = self.scene.camera.eye;
        let mut cst_ops = Vec::new();
        let mut next_fid = self.next_feature_id().0;
        let before = self.insert_before_feature();
        let mut scene_only_ids = Vec::new();
        let mut count = 0_usize;

        for body_id in floating_ids {
            let Some(min_z) = self.scene.bodies.get(&body_id).and_then(scene_body_min_z) else {
                continue;
            };
            let dz = bed_z - min_z;
            if !dz.is_finite() || dz.abs() <= 1e-9 {
                continue;
            }
            if self.history.doc.bodies().iter().any(|b| b.id == body_id) {
                let fid = FeatureId(next_fid);
                next_fid = next_fid.saturating_add(1);
                let deps: Vec<FeatureId> = self
                    .latest_feature_id_for_body(body_id)
                    .into_iter()
                    .collect();
                let mut params = BTreeMap::new();
                params.insert("body".to_string(), body_id.0.to_string());
                params.insert("plane_z".to_string(), format!("{bed_z:.4} mm"));
                let decl =
                    FeatureDecl::new(fid, "drop_to_workplane", format!("Drop to Bed {}", fid.0))
                        .with_body(Some(body_id))
                        .with_deps(deps)
                        .with_params(params);
                cst_ops.push(PatchOp::InsertFeature {
                    before,
                    feature: Box::new(decl),
                });
                count += 1;
            } else {
                scene_only_ids.push(body_id);
            }
        }

        if !cst_ops.is_empty()
            && let Err(err) = self.apply_cst_patch(
                CstPatch::new(cst_ops),
                format!("Drop {count} floating body(s) to build plate"),
            )
        {
            self.toast = Some((true, format!("Drop to build plate failed: {err}")));
            return 0;
        }

        let mut scene_shifted = false;
        for body_id in scene_only_ids {
            if let Some(body) = self.scene.bodies.get_mut(&body_id)
                && drop_scene_body_to_z(body, bed_z, eye).is_some()
            {
                count += 1;
                scene_shifted = true;
            }
        }

        if count > 0 {
            if scene_shifted {
                self.bump_geometry_revision();
            }
            self.recompute_print_preflight();
            self.toast = Some((
                false,
                format!("Dropped {count} floating body(s) to build plate"),
            ));
        }
        count
    }
}

#[inline]
fn finite_or(value: f64, fallback: f64) -> f64 {
    if value.is_finite() { value } else { fallback }
}

fn strip_emitted_overlays(scene_overlays: &mut Vec<OverlayLine3d>, emitted: &[OverlayLine3d]) {
    if emitted.is_empty() || scene_overlays.is_empty() {
        return;
    }
    let mut cursor = 0_usize;
    scene_overlays.retain(|seg| {
        if let Some(rel) = emitted[cursor..].iter().position(|e| e == seg) {
            cursor += rel + 1;
            false
        } else {
            true
        }
    });
}

fn scene_body_min_z(body: &SceneBody) -> Option<f64> {
    let min_z = body
        .mesh
        .welded_positions
        .iter()
        .filter_map(|p| p[2].is_finite().then_some(p[2]))
        .fold(f64::INFINITY, f64::min);
    min_z.is_finite().then_some(min_z)
}

fn drop_scene_body_to_z(body: &mut SceneBody, bed_z: f64, eye: [f64; 3]) -> Option<f64> {
    let min_z = scene_body_min_z(body)?;
    let dz = bed_z - min_z;
    if !dz.is_finite() || dz.abs() <= 1e-9 {
        return None;
    }
    for p in &mut body.mesh.welded_positions {
        p[2] += dz;
    }
    for (a, b) in &mut body.open_boundary_edges {
        a[2] += dz;
        b[2] += dz;
    }
    let new_render = body.mesh.to_render_buffers(eye);
    body.replace_render_mesh(new_render);
    body.mark_geometry_dirty();
    Some(dz)
}

fn push_aabb_wireframe(
    out: &mut Vec<OverlayLine3d>,
    bmin: [f64; 3],
    bmax: [f64; 3],
    color: [f32; 4],
) {
    let [x0, y0, z0] = bmin;
    let [x1, y1, z1] = bmax;
    let corners = [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ];
    let edges: [(usize, usize); 12] = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    for (a, b) in edges {
        out.push(OverlayLine3d {
            start: corners[a],
            end: corners[b],
            color,
        });
    }
}

fn push_cross_marker(out: &mut Vec<OverlayLine3d>, c: [f64; 3], half: f64, color: [f32; 4]) {
    out.push(OverlayLine3d {
        start: [c[0] - half, c[1], c[2]],
        end: [c[0] + half, c[1], c[2]],
        color,
    });
    out.push(OverlayLine3d {
        start: [c[0], c[1] - half, c[2]],
        end: [c[0], c[1] + half, c[2]],
        color,
    });
    out.push(OverlayLine3d {
        start: [c[0], c[1], c[2] - half],
        end: [c[0], c[1], c[2] + half],
        color,
    });
}

#[cfg(test)]
mod tests {
    use cadr::brep::{BrepModel, TessellationLod};
    use calibr::model::BodyId;
    use calibr::view::DisplayMaterial;

    use crate::state::{InspectorPanel, StudioState};

    #[test]
    fn open_print_preflight_flags_floating_body_emits_red_overlays_and_drops_to_bed()
    -> Result<(), String> {
        let mut app = StudioState::default();
        let mut model = BrepModel::new();
        let base_solid = model
            .make_box([0.0, 0.0, 0.0], [20.0, 20.0, 10.0])
            .map_err(|e| format!("{e}"))?;
        let float_solid = model
            .make_box([0.0, 0.0, 25.0], [20.0, 20.0, 35.0])
            .map_err(|e| format!("{e}"))?;

        app.scene
            .add_solid(
                BodyId(1),
                "Base Plate",
                &model,
                base_solid,
                TessellationLod::Drag,
                DisplayMaterial::aluminum(),
            )
            .map_err(|e| format!("{e}"))?;
        app.scene
            .add_solid(
                BodyId(2),
                "Floating Cap",
                &model,
                float_solid,
                TessellationLod::Drag,
                DisplayMaterial::anodized_blue(),
            )
            .map_err(|e| format!("{e}"))?;

        app.open_print_preflight();

        assert_eq!(app.inspector, InspectorPanel::PrintPreflight);
        let report = app
            .print_preflight
            .report
            .as_ref()
            .ok_or_else(|| "print_preflight report must be populated".to_string())?;
        assert!(report.floating_body_count >= 1);
        assert!(!report.ready_to_print);

        let has_red_overlay = app
            .scene
            .overlays
            .iter()
            .any(|line| line.color[0] > 0.8 && line.color[1] < 0.3 && line.color[2] < 0.3);
        assert!(
            has_red_overlay,
            "floating body must emit red 3D wireframe overlay lines"
        );

        assert!(app.drop_body_to_build_plate(BodyId(2)));
        let updated = app
            .print_preflight
            .report
            .as_ref()
            .ok_or_else(|| "updated print_preflight report".to_string())?;
        assert_eq!(updated.floating_body_count, 0);

        app.clear_print_preflight_highlights();
        assert!(app.scene.overlays.is_empty());
        Ok(())
    }

    #[test]
    fn recompute_print_preflight_preserves_non_preflight_overlays_across_updates_and_clear()
    -> Result<(), String> {
        use calibr::view::OverlayLine3d;

        let mut app = StudioState::default();
        let mut model = BrepModel::new();
        let float_solid = model
            .make_box([0.0, 0.0, 20.0], [20.0, 20.0, 30.0])
            .map_err(|e| format!("{e}"))?;
        app.scene
            .add_solid(
                BodyId(1),
                "FloatingPart",
                &model,
                float_solid,
                TessellationLod::Drag,
                DisplayMaterial::aluminum(),
            )
            .map_err(|e| format!("{e}"))?;

        let custom_line = OverlayLine3d {
            start: [100.0, 200.0, 300.0],
            end: [110.0, 210.0, 310.0],
            color: [0.1, 0.9, 0.2, 1.0],
        };
        app.scene.overlays.push(custom_line);

        app.open_print_preflight();
        assert!(
            app.scene.overlays.contains(&custom_line),
            "non-preflight overlay must be preserved after open_print_preflight"
        );
        assert!(
            app.scene.overlays.len() > 1,
            "preflight overlays must be layered on top of non-preflight overlays"
        );

        let count_first = app.scene.overlays.len();
        app.print_preflight.config.max_overhang_deg = 30.0;
        app.recompute_print_preflight();
        assert!(app.scene.overlays.contains(&custom_line));
        assert_eq!(
            app.scene.overlays.len(),
            count_first,
            "recomputing must replace old preflight overlays without duplicating them"
        );

        app.clear_print_preflight_highlights();
        assert_eq!(
            app.scene.overlays,
            vec![custom_line],
            "clear_print_preflight_highlights must only remove preflight overlays"
        );
        Ok(())
    }
}
