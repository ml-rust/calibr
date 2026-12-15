//! 3D FEA glyph overlay meshes, boundary face tints, and adaptive face sampling.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::FaceId;
use calibr::model::BodyId;
use calibr::sim::{ContactStatus, ForceDistribution, LoadCsys, TetMesh};
use calibr::view::{CadScene, OrbitCamera, OverlayMesh3d, ThemeMode};

use super::super::fea_solve::{FaceLoadGeometry, face_geometry_metrics};
use super::super::{
    SimLoadDirection, SimLoadItem, SimLoadKind, SimStudyKind, SimSupportItem, SimSupportKind,
    SimTargetRegion, SimThermalBcKind, StudioState,
};

const LOAD_FACE_OUTLINE_TEAL: [f32; 4] = [0.027, 0.427, 0.404, 1.0];
const LOAD_FACE_RED_TINT: [f32; 4] = [220.0 / 255.0, 38.0 / 255.0, 38.0 / 255.0, 0.22];
const LOAD_FACE_RED_SOLID: [f32; 4] = [0.82, 0.14, 0.12, 1.0];
const FIXED_SUPPORT_BLUE_TINT: [f32; 4] = [0.145, 0.388, 0.922, 0.20];
const FIXED_SUPPORT_BLUE_SOLID: [f32; 4] = [0.145, 0.388, 0.922, 1.0];
const TANGENTIAL_FACE_Z_OFFSET_MM: f64 = 0.65;
const FACE_TINT_OFFSET_MM: f64 = 0.04;
const FACE_OUTLINE_OFFSET_MM: f64 = 0.08;

/// Collects all coplanar planar B-Rep faces on `body_id` sharing the same unit outward normal
/// and plane distance as `(body_id, face_id)` (including sloped, rotated, stepped interior,
/// and axis-aligned extremal faces split by seams).
///
/// Returns an empty set when `(body_id, face_id)` is curved or non-planar.
pub(crate) fn collect_coplanar_extremal_faces(
    scene: &CadScene,
    body_id: BodyId,
    face_id: FaceId,
) -> BTreeSet<(BodyId, FaceId)> {
    let Some(body) = scene.bodies.get(&body_id) else {
        return BTreeSet::new();
    };
    if !body.visible {
        return BTreeSet::new();
    }

    struct FacePlaneStats {
        area2: f64,
        weighted_n: [f64; 3],
        weighted_centroid: [f64; 3],
    }

    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut body_min = [f64::INFINITY; 3];
    let mut body_max = [f64::NEG_INFINITY; 3];
    let mut stats: BTreeMap<FaceId, FacePlaneStats> = BTreeMap::new();
    for (tri, &fid) in body
        .mesh
        .welded_triangles
        .iter()
        .zip(body.mesh.triangle_faces.iter())
    {
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            body.mesh.welded_positions.get(tri[0]),
            body.mesh.welded_positions.get(tri[1]),
            body.mesh.welded_positions.get(tri[2]),
        ) else {
            continue;
        };
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cross = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let area2 = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        let entry = stats.entry(fid).or_insert(FacePlaneStats {
            area2: 0.0,
            weighted_n: [0.0; 3],
            weighted_centroid: [0.0; 3],
        });
        entry.area2 += area2;
        for k in 0..3 {
            entry.weighted_n[k] += cross[k];
            entry.weighted_centroid[k] += area2 * ((p0[k] + p1[k] + p2[k]) / 3.0);
        }
        for p in [p0, p1, p2] {
            for k in 0..3 {
                body_min[k] = body_min[k].min(p[k]);
                body_max[k] = body_max[k].max(p[k]);
            }
        }
    }

    let Some(target) = stats.get(&face_id) else {
        return BTreeSet::new();
    };
    if target.area2 <= 1e-12 {
        return BTreeSet::new();
    }
    let tn = normalized_or_fallback(target.weighted_n, [0.0; 3]);
    if dot(tn, tn) < 0.5 {
        return BTreeSet::new();
    }
    let target_centroid = [
        target.weighted_centroid[0] / target.area2,
        target.weighted_centroid[1] / target.area2,
        target.weighted_centroid[2] / target.area2,
    ];
    let d_target = dot(tn, target_centroid);
    let span = (body_max[0] - body_min[0])
        .max(body_max[1] - body_min[1])
        .max(body_max[2] - body_min[2])
        .max(1.0);
    let tol = (span * 1e-3).max(1e-2);

    let mut candidates = BTreeSet::new();
    for (&fid, st) in &stats {
        if st.area2 <= 1e-12 {
            continue;
        }
        let fn_unit = normalized_or_fallback(st.weighted_n, [0.0; 3]);
        if dot(fn_unit, tn) < 0.995 {
            continue;
        }
        let c_i = [
            st.weighted_centroid[0] / st.area2,
            st.weighted_centroid[1] / st.area2,
            st.weighted_centroid[2] / st.area2,
        ];
        let d_i = dot(tn, c_i);
        if (d_i - d_target).abs() <= tol {
            candidates.insert(fid);
        }
    }
    if !candidates.contains(&face_id) {
        return BTreeSet::new();
    }

    // Verify planarity and coplanarity of every candidate face (including target) against the plane.
    for (tri, &fid) in body
        .mesh
        .welded_triangles
        .iter()
        .zip(body.mesh.triangle_faces.iter())
    {
        if !candidates.contains(&fid) {
            continue;
        }
        let mut on_plane = true;
        for &vi in tri {
            if let Some(&p) = body.mesh.welded_positions.get(vi)
                && (dot(tn, p) - d_target).abs() > tol
            {
                on_plane = false;
                break;
            }
        }
        if !on_plane {
            candidates.remove(&fid);
            if fid == face_id {
                return BTreeSet::new();
            }
        }
    }

    candidates.into_iter().map(|fid| (body_id, fid)).collect()
}

impl StudioState {
    /// Rebuilds solid-shaded 3D FEA glyph meshes and translucent boundary face tints on
    /// `self.scene.overlay_meshes`, plus unobstructed load magnitude callouts across all
    /// enabled supports and loads.
    pub fn rebuild_fea_overlay_glyphs(&mut self) {
        self.sim_setup.reconcile_legacy_sync();
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let max_span = (bmax[0] - bmin[0])
            .max(bmax[1] - bmin[1])
            .max(bmax[2] - bmin[2])
            .max(10.0);
        let arrow_len = max_span * 0.16;

        self.overlay_3d_lines.clear();
        self.scene.overlay_meshes.clear();
        self.colored_callouts.clear();

        let callout_col = match self.theme {
            ThemeMode::Light => [0.73, 0.11, 0.11, 1.0],
            ThemeMode::Dark => [0.97, 0.44, 0.44, 1.0],
        };

        let view_dir = camera_view_dir(&self.scene.camera);

        let supports = self.sim_setup.supports.clone();
        for sup in &supports {
            if !sup.enabled || sup.target.is_empty() {
                continue;
            }
            for target in resolve_glyph_targets(&self.scene, &sup.target, (bmin, bmax), true) {
                emit_support_glyphs(
                    &mut self.scene.overlay_meshes,
                    sup,
                    &target,
                    view_dir,
                    arrow_len,
                    max_span,
                );
            }
        }

        if self.sim_setup.load_glyphs_visible {
            let loads = self.sim_setup.loads.clone();
            for load in &loads {
                if !load.enabled {
                    continue;
                }
                let is_body = matches!(load.kind, SimLoadKind::Gravity | SimLoadKind::Centrifugal);
                if !is_body && load.target.is_empty() {
                    continue;
                }
                let targets = resolve_glyph_targets(&self.scene, &load.target, (bmin, bmax), false);
                let mut primary_callout: Option<CalloutAnchor> = None;
                for target in &targets {
                    let callout = emit_load_glyphs(
                        &mut self.scene.overlay_meshes,
                        load,
                        target,
                        (bmin, bmax),
                        arrow_len,
                        max_span,
                    );
                    if primary_callout.is_none() {
                        primary_callout = callout;
                    }
                }
                if let Some((wa, wb, wt, label)) = primary_callout {
                    let clamped_wt =
                        clamp_callout_world_pos(&self.scene.camera, self.viewport_size, wt, &label);
                    self.colored_callouts
                        .push(((wa, wb, clamped_wt, label), callout_col));
                }
            }
        }

        if matches!(
            self.sim_setup.study_kind,
            SimStudyKind::Thermal | SimStudyKind::ThermoMech
        ) {
            let thermal_bcs = self.sim_setup.thermal_bcs.clone();
            for tbc in &thermal_bcs {
                if !tbc.enabled || tbc.target.is_empty() {
                    continue;
                }
                let (tint, frame) = match tbc.kind {
                    SimThermalBcKind::FixedTemp => {
                        if tbc.temperature_c >= 30.0 {
                            ([0.96, 0.28, 0.16, 0.34], [0.98, 0.34, 0.18, 0.96])
                        } else {
                            ([0.16, 0.56, 0.96, 0.34], [0.22, 0.64, 0.98, 0.96])
                        }
                    }
                    SimThermalBcKind::HeatFlux => {
                        ([0.98, 0.54, 0.12, 0.34], [0.98, 0.62, 0.16, 0.96])
                    }
                    SimThermalBcKind::Convection => {
                        ([0.16, 0.80, 0.84, 0.34], [0.20, 0.86, 0.90, 0.96])
                    }
                };
                for target in resolve_glyph_targets(&self.scene, &tbc.target, (bmin, bmax), false) {
                    emit_target_tint_and_frame(
                        &mut self.scene.overlay_meshes,
                        &target,
                        tint,
                        frame,
                        None,
                        arrow_len,
                    );
                }
            }
        }

        if self.sim_setup.study_kind == SimStudyKind::Simp
            && let Some(ref mesh) = self.sim_setup.last_fea_mesh
            && self.sim_setup.simp_densities.len() == mesh.elements.len()
            && let Some(simp_mesh) = build_simp_threshold_overlay_mesh(
                mesh,
                &self.sim_setup.simp_densities,
                self.sim_setup.simp_config.density_threshold,
            )
        {
            self.scene.overlay_meshes.push(simp_mesh);
        }

        if self.sim_setup.study_kind == SimStudyKind::Contact {
            let contacts = self.sim_setup.contacts.clone();
            for contact in &contacts {
                if !contact.enabled {
                    continue;
                }
                if !contact.master_target.is_empty() {
                    for tgt in resolve_glyph_targets(
                        &self.scene,
                        &contact.master_target,
                        (bmin, bmax),
                        false,
                    ) {
                        emit_target_tint_and_frame(
                            &mut self.scene.overlay_meshes,
                            &tgt,
                            [0.16, 0.68, 0.96, 0.30],
                            [0.20, 0.74, 0.98, 0.94],
                            None,
                            arrow_len,
                        );
                    }
                }
                if !contact.slave_target.is_empty() {
                    let (tint, frame) = if !self.sim_setup.contact_pair_results.is_empty() {
                        let any_stick = self
                            .sim_setup
                            .contact_pair_results
                            .iter()
                            .any(|r| r.status == ContactStatus::Stick);
                        let any_slip = self
                            .sim_setup
                            .contact_pair_results
                            .iter()
                            .any(|r| r.status == ContactStatus::Slip);
                        if any_stick {
                            ([0.16, 0.80, 0.42, 0.34], [0.18, 0.86, 0.46, 0.96])
                        } else if any_slip {
                            ([0.96, 0.68, 0.16, 0.34], [0.98, 0.74, 0.18, 0.96])
                        } else {
                            ([0.92, 0.22, 0.22, 0.34], [0.96, 0.26, 0.26, 0.96])
                        }
                    } else {
                        ([0.86, 0.30, 0.90, 0.30], [0.90, 0.36, 0.94, 0.94])
                    };
                    for tgt in resolve_glyph_targets(
                        &self.scene,
                        &contact.slave_target,
                        (bmin, bmax),
                        false,
                    ) {
                        emit_target_tint_and_frame(
                            &mut self.scene.overlay_meshes,
                            &tgt,
                            tint,
                            frame,
                            None,
                            arrow_len,
                        );
                    }
                }
            }
        }

        if self.sim_setup.study_kind == SimStudyKind::BoltPreload {
            let bolts = self.sim_setup.bolt_preloads.clone();
            for bolt in &bolts {
                if !bolt.enabled || bolt.target.is_empty() {
                    continue;
                }
                let bolt_col = if self.sim_setup.flange_separated == Some(true) {
                    [0.94, 0.24, 0.22, 0.96]
                } else {
                    [0.98, 0.64, 0.14, 0.96]
                };
                for tgt in resolve_glyph_targets(&self.scene, &bolt.target, (bmin, bmax), false) {
                    emit_target_tint_and_frame(
                        &mut self.scene.overlay_meshes,
                        &tgt,
                        [bolt_col[0], bolt_col[1], bolt_col[2], 0.28],
                        bolt_col,
                        None,
                        arrow_len,
                    );
                    let ax = bolt.bolt_axis.unwrap_or(tgt.normal);
                    let len = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2])
                        .sqrt()
                        .max(1e-9);
                    let u = [ax[0] / len, ax[1] / len, ax[2] / len];
                    let mut builder = OverlayMeshBuilder::default();
                    let a_len = arrow_len * 0.75;
                    let tip_a = tgt.centroid;
                    let tail_a = [
                        tip_a[0] + u[0] * a_len,
                        tip_a[1] + u[1] * a_len,
                        tip_a[2] + u[2] * a_len,
                    ];
                    let neg_u = [-u[0], -u[1], -u[2]];
                    builder.push_arrow(tail_a, tip_a, neg_u, a_len, true);
                    let tail_b = [
                        tip_a[0] - u[0] * a_len,
                        tip_a[1] - u[1] * a_len,
                        tip_a[2] - u[2] * a_len,
                    ];
                    builder.push_arrow(tail_b, tip_a, u, a_len, true);
                    if !builder.indices.is_empty() {
                        self.scene.overlay_meshes.push(builder.into_mesh(bolt_col));
                    }
                }
            }
        }

        self.bump_scene_revision();
    }

    /// Returns `(label, world_anchor)` pairs for enabled FEA supports so the viewport can render
    /// unobstructed support callout pills (for example `Fixed · X-min`) adjacent to their boundary
    /// glyphs without mutating `colored_callouts`.
    #[must_use]
    pub fn sim_support_callout_anchors(&self) -> Vec<(String, [f64; 3])> {
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let view_dir = camera_view_dir(&self.scene.camera);
        let mut out = Vec::new();
        for sup in &self.sim_setup.supports {
            if !sup.enabled || sup.target.is_empty() {
                continue;
            }
            let Some(target) = resolve_glyph_targets(&self.scene, &sup.target, (bmin, bmax), true)
                .into_iter()
                .next()
            else {
                continue;
            };
            let n = sup.normal.map_or(target.normal, |ov| {
                normalized_or_fallback(ov, target.normal)
            });
            let (tu, tv) = orthonormal_tangent_basis(n);
            let anchor = if let Some((_, edge_len, edge_mid, _)) =
                sample_visible_support_edge(&target, tu, tv, view_dir, 7)
            {
                let tri_len = (edge_len / 7.0 * 0.36).clamp(2.4, 3.8);
                [
                    edge_mid[0] + n[0] * (tri_len + 1.0),
                    edge_mid[1] + n[1] * (tri_len + 1.0),
                    edge_mid[2] + n[2] * (tri_len + 1.0),
                ]
            } else {
                [
                    target.centroid[0] + n[0] * 6.0,
                    target.centroid[1] + n[1] * 6.0,
                    target.centroid[2] + n[2] * 6.0,
                ]
            };
            let tgt_lbl = sup.target.primary_label();
            let label = if tgt_lbl.is_empty() {
                sup.kind.label().to_owned()
            } else {
                format!("{} · {tgt_lbl}", sup.kind.label())
            };
            out.push((label, anchor));
        }
        out
    }
}

pub(super) fn average_elem_density_to_nodes(
    n_nodes: usize,
    elements: &[Vec<usize>],
    densities: &[f64],
) -> Vec<f64> {
    let mut sums = vec![0.0_f64; n_nodes];
    let mut counts = vec![0_usize; n_nodes];
    for (elem, &rho) in elements.iter().zip(densities.iter()) {
        for &ni in elem {
            if ni < n_nodes {
                sums[ni] += rho;
                counts[ni] += 1;
            }
        }
    }
    for ni in 0..n_nodes {
        if counts[ni] > 0 {
            sums[ni] /= counts[ni] as f64;
        }
    }
    sums
}

fn build_simp_threshold_overlay_mesh(
    mesh: &TetMesh,
    densities: &[f64],
    threshold: f64,
) -> Option<OverlayMesh3d> {
    let thresh = if threshold.is_finite() {
        threshold.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let mut face_map: BTreeMap<[usize; 3], ([usize; 3], usize)> = BTreeMap::new();
    for (ei, elem) in mesh.elements.iter().enumerate() {
        if elem.len() < 4 {
            continue;
        }
        let rho = densities.get(ei).copied().unwrap_or(0.0);
        if rho < thresh {
            continue;
        }
        let c = [elem[0], elem[1], elem[2], elem[3]];
        let tris = [
            [c[0], c[2], c[1]],
            [c[0], c[1], c[3]],
            [c[0], c[3], c[2]],
            [c[1], c[2], c[3]],
        ];
        for tri in tris {
            let mut key = tri;
            key.sort_unstable();
            face_map
                .entry(key)
                .and_modify(|(_, count)| *count += 1)
                .or_insert((tri, 1));
        }
    }

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();
    for (_, (tri, count)) in face_map {
        if count != 1 {
            continue;
        }
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            mesh.nodes.get(tri[0]),
            mesh.nodes.get(tri[1]),
            mesh.nodes.get(tri[2]),
        ) else {
            continue;
        };
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cross = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let len = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        if len <= 1e-12 {
            continue;
        }
        let n = [
            (cross[0] / len) as f32,
            (cross[1] / len) as f32,
            (cross[2] / len) as f32,
        ];
        let Ok(base) = u32::try_from(positions.len()) else {
            break;
        };
        positions.push(p0);
        positions.push(p1);
        positions.push(p2);
        normals.push(n);
        normals.push(n);
        normals.push(n);
        indices.push([base, base + 1, base + 2]);
    }
    (!indices.is_empty()).then_some(OverlayMesh3d {
        positions,
        normals,
        indices,
        color: [0.14, 0.78, 0.68, 0.78],
    })
}

enum GlyphPatch {
    Circular {
        center_mm: [f64; 3],
        diameter_mm: f64,
    },
    Rect {
        center_mm: [f64; 3],
        width_mm: f64,
        height_mm: f64,
        tangent_u: [f64; 3],
    },
    Point {
        pos_mm: [f64; 3],
    },
    AllBodies,
}

struct GlyphTargetInfo {
    centroid: [f64; 3],
    normal: [f64; 3],
    bounds: ([f64; 3], [f64; 3]),
    face_geom: Option<FaceLoadGeometry>,
    patch: Option<GlyphPatch>,
}

fn fallback_face_anchor_normal(
    label: &str,
    bbox: ([f64; 3], [f64; 3]),
    is_support: bool,
) -> ([f64; 3], [f64; 3]) {
    let (bmin, bmax) = bbox;
    let mid = [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        0.5 * (bmin[2] + bmax[2]),
    ];
    let lower = label.trim().to_ascii_lowercase();
    if lower.contains("y-min") {
        ([mid[0], bmin[1], mid[2]], [0.0, -1.0, 0.0])
    } else if lower.contains("y-max") {
        ([mid[0], bmax[1], mid[2]], [0.0, 1.0, 0.0])
    } else if lower.contains("z-min") {
        ([mid[0], mid[1], bmin[2]], [0.0, 0.0, -1.0])
    } else if lower.contains("z-max") {
        ([mid[0], mid[1], bmax[2]], [0.0, 0.0, 1.0])
    } else if lower.contains("x-min") {
        ([bmin[0], mid[1], mid[2]], [-1.0, 0.0, 0.0])
    } else if lower.contains("x-max") {
        ([bmax[0], mid[1], mid[2]], [1.0, 0.0, 0.0])
    } else if is_support {
        ([bmin[0], mid[1], mid[2]], [-1.0, 0.0, 0.0])
    } else {
        ([bmax[0], mid[1], mid[2]], [1.0, 0.0, 0.0])
    }
}

fn resolve_single_face_target(
    scene: &CadScene,
    label: &str,
    bbox: ([f64; 3], [f64; 3]),
    is_support: bool,
) -> GlyphTargetInfo {
    let geom = face_geometry_metrics(scene, label);
    let (centroid, normal, bounds) = geom.as_ref().map_or_else(
        || {
            let (pt, n) = fallback_face_anchor_normal(label, bbox, is_support);
            (pt, n, bbox)
        },
        |g| (g.centroid, g.normal, g.bounds),
    );
    GlyphTargetInfo {
        centroid,
        normal,
        bounds,
        face_geom: geom,
        patch: None,
    }
}

fn resolve_glyph_targets(
    scene: &CadScene,
    region: &SimTargetRegion,
    bbox: ([f64; 3], [f64; 3]),
    is_support: bool,
) -> Vec<GlyphTargetInfo> {
    match region {
        SimTargetRegion::Faces(labels) => {
            let non_empty: Vec<&str> = labels
                .iter()
                .map(String::as_str)
                .filter(|l| !l.trim().is_empty())
                .collect();
            if non_empty.is_empty() {
                return vec![resolve_single_face_target(scene, "", bbox, is_support)];
            }
            non_empty
                .into_iter()
                .map(|lbl| resolve_single_face_target(scene, lbl, bbox, is_support))
                .collect()
        }
        SimTargetRegion::CircularPatch {
            face,
            center_mm,
            diameter_mm,
        } => {
            let geom = face_geometry_metrics(scene, face);
            let (normal, bounds) = geom.as_ref().map_or_else(
                || (fallback_face_anchor_normal(face, bbox, is_support).1, bbox),
                |g| (g.normal, g.bounds),
            );
            let center = snap_point_to_geom(*center_mm, geom.as_ref());
            vec![GlyphTargetInfo {
                centroid: center,
                normal,
                bounds,
                face_geom: geom,
                patch: Some(GlyphPatch::Circular {
                    center_mm: center,
                    diameter_mm: *diameter_mm,
                }),
            }]
        }
        SimTargetRegion::RectPatch {
            face,
            center_mm,
            width_mm,
            height_mm,
            tangent_u,
        } => {
            let geom = face_geometry_metrics(scene, face);
            let (normal, bounds) = geom.as_ref().map_or_else(
                || (fallback_face_anchor_normal(face, bbox, is_support).1, bbox),
                |g| (g.normal, g.bounds),
            );
            let center = snap_point_to_geom(*center_mm, geom.as_ref());
            vec![GlyphTargetInfo {
                centroid: center,
                normal,
                bounds,
                face_geom: geom,
                patch: Some(GlyphPatch::Rect {
                    center_mm: center,
                    width_mm: *width_mm,
                    height_mm: *height_mm,
                    tangent_u: *tangent_u,
                }),
            }]
        }
        SimTargetRegion::Point { pos_mm } => vec![GlyphTargetInfo {
            centroid: *pos_mm,
            normal: [0.0, 0.0, 1.0],
            bounds: bbox,
            face_geom: None,
            patch: Some(GlyphPatch::Point { pos_mm: *pos_mm }),
        }],
        SimTargetRegion::AllBodies => {
            let mid = [
                0.5 * (bbox.0[0] + bbox.1[0]),
                0.5 * (bbox.0[1] + bbox.1[1]),
                0.5 * (bbox.0[2] + bbox.1[2]),
            ];
            vec![GlyphTargetInfo {
                centroid: mid,
                normal: [0.0, 0.0, 1.0],
                bounds: bbox,
                face_geom: None,
                patch: Some(GlyphPatch::AllBodies),
            }]
        }
    }
}

fn snap_point_to_geom(p: [f64; 3], geom: Option<&FaceLoadGeometry>) -> [f64; 3] {
    let Some(fg) = geom else {
        return p;
    };
    if fg.triangles.is_empty() {
        return p;
    }
    let mut best_pt = p;
    let mut best_d2 = f64::INFINITY;
    for &[a, b, c] in &fg.triangles {
        let cand = closest_point_on_triangle_3d(p, a, b, c);
        let d2 = (cand[0] - p[0]).powi(2) + (cand[1] - p[1]).powi(2) + (cand[2] - p[2]).powi(2);
        if d2 < best_d2 {
            best_d2 = d2;
            best_pt = cand;
        }
    }
    best_pt
}

fn in_plane_tangent_basis(normal: [f64; 3], preferred_u: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let dot_un =
        preferred_u[0] * normal[0] + preferred_u[1] * normal[1] + preferred_u[2] * normal[2];
    let proj = [
        preferred_u[0] - dot_un * normal[0],
        preferred_u[1] - dot_un * normal[1],
        preferred_u[2] - dot_un * normal[2],
    ];
    let len = (proj[0] * proj[0] + proj[1] * proj[1] + proj[2] * proj[2]).sqrt();
    if len <= 1e-9 {
        return orthonormal_tangent_basis(normal);
    }
    let u = [proj[0] / len, proj[1] / len, proj[2] / len];
    let v = [
        normal[1] * u[2] - normal[2] * u[1],
        normal[2] * u[0] - normal[0] * u[2],
        normal[0] * u[1] - normal[1] * u[0],
    ];
    (u, v)
}

fn sample_target_points(
    info: &GlyphTargetInfo,
    tu: [f64; 3],
    tv: [f64; 3],
    pad: f64,
    arrow_len: f64,
) -> Vec<[f64; 3]> {
    let n = info.normal;
    let lift = |p: [f64; 3]| [p[0] + n[0] * pad, p[1] + n[1] * pad, p[2] + n[2] * pad];
    match &info.patch {
        Some(GlyphPatch::Circular {
            center_mm,
            diameter_mm,
        }) => {
            let r = 0.5 * diameter_mm.max(0.5);
            let c = lift(*center_mm);
            if r < 2.0 {
                return vec![c];
            }
            let d = r * 0.48;
            vec![
                c,
                offset2(c, tu, d, tv, 0.0),
                offset2(c, tu, -d, tv, 0.0),
                offset2(c, tu, 0.0, tv, d),
                offset2(c, tu, 0.0, tv, -d),
            ]
        }
        Some(GlyphPatch::Rect {
            center_mm,
            width_mm,
            height_mm,
            tangent_u,
        }) => {
            let (ru, rv) = in_plane_tangent_basis(n, *tangent_u);
            let hw = 0.30 * width_mm.max(0.5);
            let hh = 0.30 * height_mm.max(0.5);
            let c = lift(*center_mm);
            if hw < 1.0 || hh < 1.0 {
                return vec![c];
            }
            vec![
                offset2(c, ru, -hw, rv, -hh),
                offset2(c, ru, hw, rv, -hh),
                offset2(c, ru, -hw, rv, hh),
                offset2(c, ru, hw, rv, hh),
            ]
        }
        Some(GlyphPatch::Point { pos_mm }) => vec![lift(*pos_mm)],
        Some(GlyphPatch::AllBodies) => vec![lift(info.centroid)],
        None => info.face_geom.as_ref().map_or_else(
            || {
                distributed_face_anchors_adaptive(
                    lift(info.centroid),
                    info.bounds,
                    tu,
                    tv,
                    arrow_len * 0.45,
                )
            },
            |fg| sample_face_grid_adaptive(fg, tu, tv, n, pad),
        ),
    }
}

fn build_face_outline_mesh(
    fg: &FaceLoadGeometry,
    n: [f64; 3],
    arrow_len: f64,
    color: [f32; 4],
) -> Option<OverlayMesh3d> {
    if fg.perimeter_edges.is_empty() {
        return None;
    }
    let half_w = (arrow_len * 0.020).clamp(0.32, 0.42);
    let lift_d = FACE_OUTLINE_OFFSET_MM;
    let (tu, tv) = orthonormal_tangent_basis(n);
    let lift_pt = |p: [f64; 3]| {
        [
            p[0] + n[0] * lift_d,
            p[1] + n[1] * lift_d,
            p[2] + n[2] * lift_d,
        ]
    };
    let q_key = |p: [f64; 3]| {
        [
            (p[0] * 10_000.0).round() as i64,
            (p[1] * 10_000.0).round() as i64,
            (p[2] * 10_000.0).round() as i64,
        ]
    };

    let mut seen_corners: BTreeSet<[i64; 3]> = BTreeSet::new();
    let mut outline = OverlayMeshBuilder::default();
    for &(a, b) in &fg.perimeter_edges {
        let la = lift_pt(a);
        let lb = lift_pt(b);
        let dx = lb[0] - la[0];
        let dy = lb[1] - la[1];
        let dz = lb[2] - la[2];
        let len = (dx * dx + dy * dy + dz * dz).sqrt();
        if len <= 1e-6 {
            continue;
        }
        let dir = [dx / len, dy / len, dz / len];
        let perp_raw = [
            n[1] * dir[2] - n[2] * dir[1],
            n[2] * dir[0] - n[0] * dir[2],
            n[0] * dir[1] - n[1] * dir[0],
        ];
        let perp = normalized_or_fallback(perp_raw, tu);
        let p0 = [
            la[0] - perp[0] * half_w,
            la[1] - perp[1] * half_w,
            la[2] - perp[2] * half_w,
        ];
        let p1 = [
            lb[0] - perp[0] * half_w,
            lb[1] - perp[1] * half_w,
            lb[2] - perp[2] * half_w,
        ];
        let p2 = [
            lb[0] + perp[0] * half_w,
            lb[1] + perp[1] * half_w,
            lb[2] + perp[2] * half_w,
        ];
        let p3 = [
            la[0] + perp[0] * half_w,
            la[1] + perp[1] * half_w,
            la[2] + perp[2] * half_w,
        ];
        outline.push_quad(p0, p1, p2, p3, n);
        if seen_corners.insert(q_key(la)) {
            outline.push_disc(la, tu, tv, half_w, n, 8);
        }
        if seen_corners.insert(q_key(lb)) {
            outline.push_disc(lb, tu, tv, half_w, n, 8);
        }
    }
    (!outline.indices.is_empty()).then(|| outline.into_mesh(color))
}

fn emit_target_tint_and_frame(
    overlays: &mut Vec<OverlayMesh3d>,
    info: &GlyphTargetInfo,
    tint_color: [f32; 4],
    frame_color: [f32; 4],
    face_outline_color: Option<[f32; 4]>,
    arrow_len: f64,
) {
    let n = info.normal;
    let (tu, tv) = orthonormal_tangent_basis(n);
    match &info.patch {
        Some(GlyphPatch::Circular {
            center_mm,
            diameter_mm,
        }) => {
            let r = (0.5 * diameter_mm).max(0.5);
            let c = [
                center_mm[0] + n[0] * 0.10,
                center_mm[1] + n[1] * 0.10,
                center_mm[2] + n[2] * 0.10,
            ];
            let mut tint = OverlayMeshBuilder::default();
            tint.push_disc(c, tu, tv, r, n, 24);
            if !tint.indices.is_empty() {
                overlays.push(tint.into_mesh(tint_color));
            }
            let tube_r = (r * 0.08).clamp(0.25, (arrow_len * 0.04).max(0.25));
            let mut ring = OverlayMeshBuilder::default();
            let ring_c = [
                c[0] + n[0] * (tube_r * 0.6),
                c[1] + n[1] * (tube_r * 0.6),
                c[2] + n[2] * (tube_r * 0.6),
            ];
            let _ = ring.push_torus_arc(ring_c, tu, tv, n, r, tube_r, std::f64::consts::TAU, 28, 8);
            if !ring.indices.is_empty() {
                overlays.push(ring.into_mesh(frame_color));
            }
        }
        Some(GlyphPatch::Rect {
            center_mm,
            width_mm,
            height_mm,
            tangent_u,
        }) => {
            let (ru, rv) = in_plane_tangent_basis(n, *tangent_u);
            let hw = (0.5 * width_mm).max(0.5);
            let hh = (0.5 * height_mm).max(0.5);
            let c = [
                center_mm[0] + n[0] * 0.10,
                center_mm[1] + n[1] * 0.10,
                center_mm[2] + n[2] * 0.10,
            ];
            let p00 = offset2(c, ru, -hw, rv, -hh);
            let p10 = offset2(c, ru, hw, rv, -hh);
            let p11 = offset2(c, ru, hw, rv, hh);
            let p01 = offset2(c, ru, -hw, rv, hh);
            let mut tint = OverlayMeshBuilder::default();
            tint.push_quad(p00, p10, p11, p01, n);
            if !tint.indices.is_empty() {
                overlays.push(tint.into_mesh(tint_color));
            }
            let tube_r =
                (width_mm.min(*height_mm) * 0.035).clamp(0.25, (arrow_len * 0.04).max(0.25));
            let lift = [
                n[0] * tube_r * 0.6,
                n[1] * tube_r * 0.6,
                n[2] * tube_r * 0.6,
            ];
            let q = [
                [p00[0] + lift[0], p00[1] + lift[1], p00[2] + lift[2]],
                [p10[0] + lift[0], p10[1] + lift[1], p10[2] + lift[2]],
                [p11[0] + lift[0], p11[1] + lift[1], p11[2] + lift[2]],
                [p01[0] + lift[0], p01[1] + lift[1], p01[2] + lift[2]],
            ];
            let mut frame = OverlayMeshBuilder::default();
            for i in 0..4 {
                let next = (i + 1) % 4;
                frame.push_cylinder(q[i], q[next], tube_r, 8);
                frame.push_sphere(q[i], tube_r * 1.15, 8, 5);
            }
            if !frame.indices.is_empty() {
                overlays.push(frame.into_mesh(frame_color));
            }
        }
        Some(GlyphPatch::Point { .. } | GlyphPatch::AllBodies) => {}
        None => {
            if let Some(fg) = &info.face_geom {
                if let Some(tint_mesh) =
                    build_face_tint_mesh(fg, n, FACE_TINT_OFFSET_MM, tint_color)
                {
                    overlays.push(tint_mesh);
                }
                if let Some(outline_col) = face_outline_color
                    && let Some(outline_mesh) =
                        build_face_outline_mesh(fg, n, arrow_len, outline_col)
                {
                    overlays.push(outline_mesh);
                }
            }
        }
    }
}

fn normalized_or_fallback(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-9 && len.is_finite() {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        fallback
    }
}

fn camera_view_dir(camera: &OrbitCamera) -> [f64; 3] {
    let inv_sqrt3 = 1.0 / 3.0_f64.sqrt();
    normalized_or_fallback(
        [
            camera.eye[0] - camera.target[0],
            camera.eye[1] - camera.target[1],
            camera.eye[2] - camera.target[2],
        ],
        [inv_sqrt3, -inv_sqrt3, inv_sqrt3],
    )
}

fn emit_support_glyphs(
    overlays: &mut Vec<OverlayMesh3d>,
    sup: &SimSupportItem,
    info: &GlyphTargetInfo,
    view_dir: [f64; 3],
    arrow_len: f64,
    max_span: f64,
) {
    let n = sup
        .normal
        .map_or(info.normal, |ov| normalized_or_fallback(ov, info.normal));
    let (tu, tv) = orthonormal_tangent_basis(n);
    let (u_span, v_span) = info
        .face_geom
        .as_ref()
        .and_then(|fg| face_uv_spans(fg, tu, tv).map(|(u0, u1, v0, v1)| (u1 - u0, v1 - v0)))
        .unwrap_or((arrow_len, arrow_len));
    let min_face_dim = u_span.min(v_span).max(4.0);
    let glyph_r = (min_face_dim * 0.16).clamp(1.0, (arrow_len * 0.14).max(1.0));

    let (tint_color, solid_color) = match sup.kind {
        SimSupportKind::Fixed => (FIXED_SUPPORT_BLUE_TINT, FIXED_SUPPORT_BLUE_SOLID),
        SimSupportKind::Roller => ([0.12, 0.56, 0.85, 0.20], [0.12, 0.56, 0.85, 1.0]),
        SimSupportKind::Pin => ([0.08, 0.68, 0.76, 0.20], [0.08, 0.68, 0.76, 1.0]),
        SimSupportKind::PrescribedDisplacement => {
            ([0.90, 0.58, 0.10, 0.18], [0.90, 0.58, 0.10, 1.0])
        }
        SimSupportKind::Symmetry => ([0.45, 0.42, 0.92, 0.22], [0.45, 0.42, 0.92, 1.0]),
        SimSupportKind::ElasticWinkler => ([0.52, 0.72, 0.16, 0.20], [0.52, 0.72, 0.16, 1.0]),
    };
    emit_target_tint_and_frame(overlays, info, tint_color, solid_color, None, arrow_len);

    let pts = if info.patch.is_some() {
        sample_target_points(info, tu, tv, 0.12, arrow_len)
    } else {
        info.face_geom.as_ref().map_or_else(
            || vec![info.centroid],
            |fg| sample_face_grid_adaptive(fg, tu, tv, info.normal, 0.10),
        )
    };

    let mut builder = OverlayMeshBuilder::default();
    match sup.kind {
        SimSupportKind::Fixed => {
            if let Some((edge_pts, edge_len, _, edge_dir)) =
                sample_visible_support_edge(info, tu, tv, view_dir, 7)
            {
                let tri_len = (edge_len / 7.0 * 0.36).clamp(2.4, 3.8);
                let half_h = (tri_len * 0.52).clamp(1.25, 1.95);
                let thickness = (tri_len * 0.15).clamp(0.35, 0.55);
                for pt in edge_pts {
                    let apex = [
                        pt[0] + n[0] * 0.15,
                        pt[1] + n[1] * 0.15,
                        pt[2] + n[2] * 0.15,
                    ];
                    builder.push_triangular_wedge(apex, n, edge_dir, tri_len, half_h, thickness);
                }
                let view_dot = n[0] * view_dir[0] + n[1] * view_dir[1] + n[2] * view_dir[2];
                if view_dot > 0.15 {
                    let cone_h = glyph_r * 1.45;
                    for pt in pts {
                        let apex = [
                            pt[0] + n[0] * 0.15,
                            pt[1] + n[1] * 0.15,
                            pt[2] + n[2] * 0.15,
                        ];
                        let base_c = [
                            apex[0] + n[0] * cone_h,
                            apex[1] + n[1] * cone_h,
                            apex[2] + n[2] * cone_h,
                        ];
                        builder.push_cone(base_c, apex, glyph_r, 12);
                    }
                }
            } else {
                let cone_h = glyph_r * 1.45;
                for pt in pts {
                    let apex = [
                        pt[0] + n[0] * 0.15,
                        pt[1] + n[1] * 0.15,
                        pt[2] + n[2] * 0.15,
                    ];
                    let base_c = [
                        apex[0] + n[0] * cone_h,
                        apex[1] + n[1] * cone_h,
                        apex[2] + n[2] * cone_h,
                    ];
                    builder.push_cone(base_c, apex, glyph_r, 12);
                }
            }
        }
        SimSupportKind::Roller => {
            let sphere_r = glyph_r * 0.72;
            let plate_t = sphere_r * 0.38;
            for pt in &pts {
                let c = [
                    pt[0] + n[0] * (sphere_r + 0.12),
                    pt[1] + n[1] * (sphere_r + 0.12),
                    pt[2] + n[2] * (sphere_r + 0.12),
                ];
                builder.push_sphere(c, sphere_r, 10, 6);
                let p0 = [
                    pt[0] + n[0] * (2.0 * sphere_r + 0.15),
                    pt[1] + n[1] * (2.0 * sphere_r + 0.15),
                    pt[2] + n[2] * (2.0 * sphere_r + 0.15),
                ];
                let p1 = [
                    p0[0] + n[0] * plate_t,
                    p0[1] + n[1] * plate_t,
                    p0[2] + n[2] * plate_t,
                ];
                builder.push_cylinder(p0, p1, sphere_r * 1.55, 12);
            }
        }
        SimSupportKind::Pin => {
            let ax = normalized_or_fallback(sup.axis_dir, n);
            let (pu, pv) = orthonormal_tangent_basis(ax);
            let ring_r =
                (min_face_dim * 0.32).clamp(glyph_r * 1.3, (arrow_len * 0.45).max(glyph_r * 1.3));
            let tube_r = (ring_r * 0.14).clamp(0.35, (arrow_len * 0.04).max(0.35));
            let half_off = ring_r * 0.32;
            for sgn in [-1.0_f64, 1.0_f64] {
                let c = [
                    info.centroid[0] + ax[0] * (sgn * half_off),
                    info.centroid[1] + ax[1] * (sgn * half_off),
                    info.centroid[2] + ax[2] * (sgn * half_off),
                ];
                let _ = builder.push_torus_arc(
                    c,
                    pu,
                    pv,
                    ax,
                    ring_r,
                    tube_r,
                    std::f64::consts::TAU,
                    24,
                    8,
                );
            }
            let p0 = [
                info.centroid[0] - ax[0] * (half_off * 1.3),
                info.centroid[1] - ax[1] * (half_off * 1.3),
                info.centroid[2] - ax[2] * (half_off * 1.3),
            ];
            let p1 = [
                info.centroid[0] + ax[0] * (half_off * 1.3),
                info.centroid[1] + ax[1] * (half_off * 1.3),
                info.centroid[2] + ax[2] * (half_off * 1.3),
            ];
            builder.push_cylinder(p0, p1, tube_r * 0.85, 10);
        }
        SimSupportKind::PrescribedDisplacement => {
            let disp_len = arrow_len * 0.65;
            let basis = match sup.csys {
                LoadCsys::LocalCartesian { x_axis, z_axis, .. } => {
                    let z = normalized_or_fallback(z_axis, [0.0, 0.0, 1.0]);
                    let (x, y) = in_plane_tangent_basis(z, x_axis);
                    [x, y, z]
                }
                _ => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            };
            for pt in pts.into_iter().take(4) {
                builder.push_sphere(pt, glyph_r * 0.45, 8, 5);
                for (axis_idx, &fixed) in sup.fix_xyz.iter().enumerate() {
                    if !fixed {
                        continue;
                    }
                    let sign = if sup.disp_mm[axis_idx] < 0.0 {
                        -1.0
                    } else {
                        1.0
                    };
                    let d = [
                        basis[axis_idx][0] * sign,
                        basis[axis_idx][1] * sign,
                        basis[axis_idx][2] * sign,
                    ];
                    let (tail, tip) = oriented_arrow_endpoints(pt, d, n, disp_len);
                    builder.push_arrow(tail, tip, d, disp_len, false);
                }
            }
        }
        SimSupportKind::Symmetry => {
            let hw = (0.58 * u_span).max(max_span * 0.14);
            let hh = (0.58 * v_span).max(max_span * 0.14);
            let c = [
                info.centroid[0] + n[0] * 0.14,
                info.centroid[1] + n[1] * 0.14,
                info.centroid[2] + n[2] * 0.14,
            ];
            let p00 = offset2(c, tu, -hw, tv, -hh);
            let p10 = offset2(c, tu, hw, tv, -hh);
            let p11 = offset2(c, tu, hw, tv, hh);
            let p01 = offset2(c, tu, -hw, tv, hh);
            let tube_r = (arrow_len * 0.032).clamp(0.3, 1.5);
            let corners = [p00, p10, p11, p01];
            for i in 0..4 {
                let next = (i + 1) % 4;
                builder.push_cylinder(corners[i], corners[next], tube_r, 8);
            }
            let tip_out = [
                c[0] + n[0] * (arrow_len * 0.45),
                c[1] + n[1] * (arrow_len * 0.45),
                c[2] + n[2] * (arrow_len * 0.45),
            ];
            builder.push_arrow(c, tip_out, n, arrow_len * 0.45, false);
        }
        SimSupportKind::ElasticWinkler => {
            let coil_h = arrow_len * 0.52;
            let coil_r = glyph_r * 0.65;
            let wire_r = (coil_r * 0.22).clamp(0.22, (arrow_len * 0.028).max(0.22));
            let steps = 8_usize;
            for pt in pts {
                let mut prev = [
                    pt[0] + n[0] * 0.15,
                    pt[1] + n[1] * 0.15,
                    pt[2] + n[2] * 0.15,
                ];
                for s in 1..=steps {
                    let t = (s as f64) / (steps as f64);
                    let ang = std::f64::consts::TAU * 2.0 * t;
                    let (sin_a, cos_a) = ang.sin_cos();
                    let next = [
                        pt[0]
                            + n[0] * (0.15 + coil_h * t)
                            + tu[0] * (coil_r * cos_a)
                            + tv[0] * (coil_r * sin_a),
                        pt[1]
                            + n[1] * (0.15 + coil_h * t)
                            + tu[1] * (coil_r * cos_a)
                            + tv[1] * (coil_r * sin_a),
                        pt[2]
                            + n[2] * (0.15 + coil_h * t)
                            + tu[2] * (coil_r * cos_a)
                            + tv[2] * (coil_r * sin_a),
                    ];
                    builder.push_cylinder(prev, next, wire_r, 8);
                    prev = next;
                }
                let pad_top = [
                    pt[0] + n[0] * (0.15 + coil_h + wire_r * 1.8),
                    pt[1] + n[1] * (0.15 + coil_h + wire_r * 1.8),
                    pt[2] + n[2] * (0.15 + coil_h + wire_r * 1.8),
                ];
                builder.push_cylinder(prev, pad_top, coil_r * 1.15, 10);
            }
        }
    }
    if !builder.indices.is_empty() {
        overlays.push(builder.into_mesh(solid_color));
    }
}

type CalloutAnchor = ([f64; 3], [f64; 3], [f64; 3], String);

fn emit_load_glyphs(
    overlays: &mut Vec<OverlayMesh3d>,
    load: &SimLoadItem,
    info: &GlyphTargetInfo,
    bbox: ([f64; 3], [f64; 3]),
    arrow_len: f64,
    max_span: f64,
) -> Option<CalloutAnchor> {
    let load_pt = info.centroid;
    let load_normal = info.normal;
    let (tu, tv) = orthonormal_tangent_basis(load_normal);
    let surface_pad = 0.12;
    let anchor_out = [
        load_pt[0] + load_normal[0] * surface_pad,
        load_pt[1] + load_normal[1] * surface_pad,
        load_pt[2] + load_normal[2] * surface_pad,
    ];
    let f = load.force_n;
    let raw_f_mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
    let f_mag = raw_f_mag.max(1e-6);
    let dir = match load.kind {
        SimLoadKind::Pressure | SimLoadKind::Hydrostatic => {
            let sign = if load.pressure_mpa >= 0.0 { -1.0 } else { 1.0 };
            [
                load_normal[0] * sign,
                load_normal[1] * sign,
                load_normal[2] * sign,
            ]
        }
        _ => match load.direction {
            SimLoadDirection::NormalToFace => [-load_normal[0], -load_normal[1], -load_normal[2]],
            _ => [f[0] / f_mag, f[1] / f_mag, f[2] / f_mag],
        },
    };
    let mag_lbl = format_force_magnitude_label(raw_f_mag, load.distribution);
    let frame_tag = load_frame_tag(load.csys);
    let axis_tag = load_axis_tag(load.direction, dir);
    let basis_tag = match load.distribution {
        ForceDistribution::Total => "Total",
        ForceDistribution::TractionMpa => "Traction",
    };
    let normal_dot = dir[0] * load_normal[0] + dir[1] * load_normal[1] + dir[2] * load_normal[2];
    let is_tangential_force = normal_dot.abs() < 0.7
        && matches!(
            load.kind,
            SimLoadKind::DistributedForce | SimLoadKind::PointForce
        );
    let (slender_shaft_r, slender_head_r, slender_head_len) = arrow_dimensions(arrow_len, false);
    let (bold_shaft_r, bold_head_r, bold_head_len) = arrow_dimensions(arrow_len, true);

    let (tint_color, solid_color) = match load.kind {
        SimLoadKind::Hydrostatic => ([0.14, 0.48, 0.88, 0.22], [0.14, 0.48, 0.88, 1.0]),
        SimLoadKind::Bearing => ([0.92, 0.36, 0.14, 0.22], [0.92, 0.36, 0.14, 1.0]),
        SimLoadKind::Torque => (LOAD_FACE_RED_TINT, [0.88, 0.35, 0.12, 1.0]),
        SimLoadKind::RemoteForce => ([0.82, 0.22, 0.56, 0.20], [0.82, 0.22, 0.56, 1.0]),
        SimLoadKind::Gravity => ([0.65, 0.35, 0.85, 0.15], [0.65, 0.35, 0.85, 1.0]),
        SimLoadKind::Centrifugal => ([0.85, 0.45, 0.12, 0.15], [0.85, 0.45, 0.12, 1.0]),
        _ => (LOAD_FACE_RED_TINT, LOAD_FACE_RED_SOLID),
    };

    if !matches!(load.kind, SimLoadKind::Gravity | SimLoadKind::Centrifugal) {
        emit_target_tint_and_frame(
            overlays,
            info,
            tint_color,
            solid_color,
            Some(LOAD_FACE_OUTLINE_TEAL),
            arrow_len,
        );
    }

    let mut builder = OverlayMeshBuilder::default();
    let callout = match load.kind {
        SimLoadKind::DistributedForce | SimLoadKind::Pressure => {
            let tangential_offset = TANGENTIAL_FACE_Z_OFFSET_MM.max(slender_shaft_r + 0.25);
            let tangential_face_anchored = is_tangential_force && normal_dot >= -0.15;
            let sample_pad = if tangential_face_anchored {
                tangential_offset
            } else if is_tangential_force {
                let perp_sin = (1.0 - normal_dot * normal_dot).clamp(0.0, 1.0).sqrt();
                (slender_head_r * perp_sin - (-normal_dot) * slender_head_len + tangential_offset)
                    .max(tangential_offset)
            } else {
                surface_pad
            };
            let grid_pts = sample_target_points(info, tu, tv, sample_pad, arrow_len);
            let dot_r = (slender_shaft_r * 3.8).clamp(0.88, 1.05);
            let mut center_tail = anchor_out;
            let mid_idx = grid_pts.len() / 2;
            for (idx, pt) in grid_pts.iter().enumerate() {
                let (tail, tip) = if tangential_face_anchored {
                    builder.push_anchor_dot(*pt, load_normal, dot_r, slender_shaft_r);
                    (
                        *pt,
                        [
                            pt[0] + dir[0] * arrow_len,
                            pt[1] + dir[1] * arrow_len,
                            pt[2] + dir[2] * arrow_len,
                        ],
                    )
                } else {
                    oriented_arrow_endpoints(*pt, dir, load_normal, arrow_len)
                };
                if idx == mid_idx {
                    center_tail = tail;
                }
                builder.push_arrow(tail, tip, dir, arrow_len, false);
            }
            let label = match load.kind {
                SimLoadKind::Pressure => {
                    format!("{:.2} MPa · Normal (Pressure)", load.pressure_mpa)
                }
                _ => format!("{mag_lbl} · {frame_tag} {axis_tag} · {basis_tag}"),
            };
            let lbl_pos = unobstructed_load_callout_pos(load_pt, dir, load_normal, arrow_len);
            (center_tail, center_tail, lbl_pos, label)
        }
        SimLoadKind::Hydrostatic => {
            let grid_pts = sample_target_points(info, tu, tv, surface_pad, arrow_len);
            let g_vec = load.gravity_m_s2;
            let p_at = |pt: [f64; 3]| -> f64 {
                let dx_m = (pt[0] - load.ref_point_mm[0]) * 1e-3;
                let dy_m = (pt[1] - load.ref_point_mm[1]) * 1e-3;
                let dz_m = (pt[2] - load.ref_point_mm[2]) * 1e-3;
                let p_mpa = load.pressure_mpa
                    + (load.fluid_density_kg_m3
                        * (g_vec[0] * dx_m + g_vec[1] * dy_m + g_vec[2] * dz_m))
                        * 1e-6;
                if load.compressive_only {
                    p_mpa.max(0.0)
                } else {
                    p_mpa
                }
            };
            let p_max = grid_pts
                .iter()
                .map(|pt| p_at(*pt).abs())
                .fold(1e-6_f64, f64::max);
            let mut center_tail = anchor_out;
            let mid_idx = grid_pts.len() / 2;
            for (idx, pt) in grid_pts.iter().enumerate() {
                let p_val = p_at(*pt);
                let scale = (0.35 + 0.75 * (p_val.abs() / p_max)).clamp(0.35, 1.15);
                let d_pt = if p_val >= 0.0 {
                    [-load_normal[0], -load_normal[1], -load_normal[2]]
                } else {
                    load_normal
                };
                let (tail, tip) =
                    oriented_arrow_endpoints(*pt, d_pt, load_normal, arrow_len * scale);
                if idx == mid_idx {
                    center_tail = tail;
                }
                builder.push_arrow(tail, tip, d_pt, arrow_len * scale, false);
            }
            let lbl_pos = unobstructed_load_callout_pos(load_pt, dir, load_normal, arrow_len);
            (
                center_tail,
                center_tail,
                lbl_pos,
                format!("{:.2} MPa (Hydrostatic)", load.pressure_mpa),
            )
        }
        SimLoadKind::PointForce => {
            let pt_dot_r = (bold_shaft_r * 3.0).clamp(0.95, 1.25);
            let tangential_offset = TANGENTIAL_FACE_Z_OFFSET_MM.max(bold_shaft_r + 0.25);
            let tangential_face_anchored = is_tangential_force && normal_dot >= -0.15;
            let pt_anchor = if tangential_face_anchored {
                [
                    load_pt[0] + load_normal[0] * tangential_offset,
                    load_pt[1] + load_normal[1] * tangential_offset,
                    load_pt[2] + load_normal[2] * tangential_offset,
                ]
            } else if is_tangential_force {
                let perp_sin = (1.0 - normal_dot * normal_dot).clamp(0.0, 1.0).sqrt();
                let pad = (bold_head_r * perp_sin - (-normal_dot) * bold_head_len
                    + tangential_offset)
                    .max(bold_shaft_r * 0.55 + tangential_offset);
                [
                    load_pt[0] + load_normal[0] * pad,
                    load_pt[1] + load_normal[1] * pad,
                    load_pt[2] + load_normal[2] * pad,
                ]
            } else {
                anchor_out
            };
            let (tail, tip) = if tangential_face_anchored {
                (
                    pt_anchor,
                    [
                        pt_anchor[0] + dir[0] * arrow_len,
                        pt_anchor[1] + dir[1] * arrow_len,
                        pt_anchor[2] + dir[2] * arrow_len,
                    ],
                )
            } else {
                oriented_arrow_endpoints(pt_anchor, dir, load_normal, arrow_len)
            };
            builder.push_arrow(tail, tip, dir, arrow_len, true);
            if is_tangential_force {
                builder.push_anchor_dot(pt_anchor, load_normal, pt_dot_r, bold_shaft_r);
            } else {
                builder.push_sphere(pt_anchor, pt_dot_r, 10, 6);
            }
            let lbl_pos = unobstructed_load_callout_pos(load_pt, dir, load_normal, arrow_len);
            (
                tail,
                tail,
                lbl_pos,
                format!("{mag_lbl} · {frame_tag} {axis_tag} · Point"),
            )
        }
        SimLoadKind::Bearing => {
            let ax = normalized_or_fallback(load.axis_dir, [0.0, 0.0, 1.0]);
            let load_d = normalized_or_fallback(load.bearing_load_dir, [0.0, 0.0, -1.0]);
            let dot_la = load_d[0] * ax[0] + load_d[1] * ax[1] + load_d[2] * ax[2];
            let perp = normalized_or_fallback(
                [
                    load_d[0] - dot_la * ax[0],
                    load_d[1] - dot_la * ax[1],
                    load_d[2] - dot_la * ax[2],
                ],
                tu,
            );
            let ortho = [
                ax[1] * perp[2] - ax[2] * perp[1],
                ax[2] * perp[0] - ax[0] * perp[2],
                ax[0] * perp[1] - ax[1] * perp[0],
            ];
            let r_fan = (arrow_len * 0.45).max(4.0);
            let center = load.axis_origin_mm.unwrap_or(load_pt);
            for k in -2_i32..=2_i32 {
                let theta = (f64::from(k) / 2.5) * (std::f64::consts::FRAC_PI_2 * 0.85);
                let (sin_t, cos_t) = theta.sin_cos();
                let rad = [
                    perp[0] * cos_t + ortho[0] * sin_t,
                    perp[1] * cos_t + ortho[1] * sin_t,
                    perp[2] * cos_t + ortho[2] * sin_t,
                ];
                let len = arrow_len * 0.72 * cos_t.max(0.35);
                let tip = [
                    center[0] + rad[0] * r_fan,
                    center[1] + rad[1] * r_fan,
                    center[2] + rad[2] * r_fan,
                ];
                let tail = [
                    tip[0] - rad[0] * len,
                    tip[1] - rad[1] * len,
                    tip[2] - rad[2] * len,
                ];
                builder.push_arrow(tail, tip, rad, len, false);
            }
            let lbl_pos = unobstructed_load_callout_pos(center, perp, load_normal, arrow_len);
            (
                center,
                center,
                lbl_pos,
                format!("{:.0} N (Bearing)", load.bearing_total_force_n),
            )
        }
        SimLoadKind::Torque => {
            let ax = load
                .torque_axis_dir
                .map_or(load_normal, |v| normalized_or_fallback(v, load_normal));
            let (atu, atv) = orthonormal_tangent_basis(ax);
            let origin = load.axis_origin_mm.unwrap_or(load_pt);
            let r = arrow_len * 0.40;
            let tube_r = arrow_len * 0.036;
            let ccw = load.torque_nm >= 0.0;
            let sweep = if ccw {
                1.5 * std::f64::consts::PI
            } else {
                -1.5 * std::f64::consts::PI
            };
            let arc_center = [
                origin[0] + ax[0] * (tube_r * 1.4 + surface_pad),
                origin[1] + ax[1] * (tube_r * 1.4 + surface_pad),
                origin[2] + ax[2] * (tube_r * 1.4 + surface_pad),
            ];
            let (end_pt, end_tangent) =
                builder.push_torus_arc(arc_center, atu, atv, ax, r, tube_r, sweep, 24, 10);
            let head_len = arrow_len * 0.22;
            let head_r = arrow_len * 0.10;
            let apex = [
                end_pt[0] + end_tangent[0] * head_len,
                end_pt[1] + end_tangent[1] * head_len,
                end_pt[2] + end_tangent[2] * head_len,
            ];
            builder.push_cone(end_pt, apex, head_r, 12);
            let lbl_pos = [
                end_pt[0] + ax[0] * (arrow_len * 0.35),
                end_pt[1] + ax[1] * (arrow_len * 0.35),
                end_pt[2] + ax[2] * (arrow_len * 0.35),
            ];
            (
                end_pt,
                end_pt,
                lbl_pos,
                format!("{:.1} N·m (Torque)", load.torque_nm),
            )
        }
        SimLoadKind::RemoteForce => {
            let pilot = load.ref_point_mm;
            let grid_pts = sample_target_points(info, tu, tv, surface_pad, arrow_len);
            let leader_r = (arrow_len * 0.018).clamp(0.22, 1.0);
            for pt in grid_pts.iter().take(4) {
                builder.push_cylinder(pilot, *pt, leader_r, 8);
            }
            builder.push_sphere(pilot, arrow_len * 0.09, 10, 6);
            let f_dir = normalized_or_fallback(f, [0.0, 0.0, -1.0]);
            let tip = [
                pilot[0] + f_dir[0] * arrow_len,
                pilot[1] + f_dir[1] * arrow_len,
                pilot[2] + f_dir[2] * arrow_len,
            ];
            builder.push_arrow(pilot, tip, f_dir, arrow_len, true);
            let lbl_pos = [
                tip[0] + f_dir[0] * (arrow_len * 0.25),
                tip[1] + f_dir[1] * (arrow_len * 0.25),
                tip[2] + f_dir[2] * (arrow_len * 0.25),
            ];
            (
                pilot,
                pilot,
                lbl_pos,
                format!("{mag_lbl} · {frame_tag} {axis_tag} · Remote"),
            )
        }
        SimLoadKind::Gravity => {
            let g = load.gravity_m_s2;
            let g_mag = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            let g_dir = normalized_or_fallback(g, [0.0, 0.0, -1.0]);
            let corner = [
                bbox.1[0] + max_span * 0.14,
                bbox.1[1] + max_span * 0.14,
                bbox.1[2] + max_span * 0.14,
            ];
            let g_len = arrow_len * 0.85;
            let tip = [
                corner[0] + g_dir[0] * g_len,
                corner[1] + g_dir[1] * g_len,
                corner[2] + g_dir[2] * g_len,
            ];
            builder.push_sphere(corner, arrow_len * 0.075, 10, 6);
            builder.push_arrow(corner, tip, g_dir, g_len, true);
            let lbl_pos = [
                tip[0] + g_dir[0] * (arrow_len * 0.25),
                tip[1] + g_dir[1] * (arrow_len * 0.25),
                tip[2] + g_dir[2] * (arrow_len * 0.25),
            ];
            (
                corner,
                corner,
                lbl_pos,
                format!("{g_mag:.2} m/s² (Gravity)"),
            )
        }
        SimLoadKind::Centrifugal => {
            let ax = normalized_or_fallback(load.axis_dir, [0.0, 0.0, 1.0]);
            let origin = load.axis_origin_mm.unwrap_or(load.ref_point_mm);
            let half_ax = max_span * 0.65;
            let p0 = [
                origin[0] - ax[0] * half_ax,
                origin[1] - ax[1] * half_ax,
                origin[2] - ax[2] * half_ax,
            ];
            let p1 = [
                origin[0] + ax[0] * half_ax,
                origin[1] + ax[1] * half_ax,
                origin[2] + ax[2] * half_ax,
            ];
            let shaft_r = (arrow_len * 0.028).clamp(0.3, 1.5);
            builder.push_cylinder(p0, p1, shaft_r, 10);
            let (au, av) = orthonormal_tangent_basis(ax);
            let arc_r = arrow_len * 0.35;
            let (end_pt, end_tan) = builder.push_torus_arc(
                p1,
                au,
                av,
                ax,
                arc_r,
                shaft_r,
                1.5 * std::f64::consts::PI,
                20,
                8,
            );
            let cone_apex = [
                end_pt[0] + end_tan[0] * (arrow_len * 0.18),
                end_pt[1] + end_tan[1] * (arrow_len * 0.18),
                end_pt[2] + end_tan[2] * (arrow_len * 0.18),
            ];
            builder.push_cone(end_pt, cone_apex, arrow_len * 0.08, 10);
            let rad_len = arrow_len * 0.55;
            for dir_r in [au, [-au[0], -au[1], -au[2]], av, [-av[0], -av[1], -av[2]]] {
                let tail = [
                    origin[0] + dir_r[0] * (arc_r * 0.4),
                    origin[1] + dir_r[1] * (arc_r * 0.4),
                    origin[2] + dir_r[2] * (arc_r * 0.4),
                ];
                let tip = [
                    tail[0] + dir_r[0] * rad_len,
                    tail[1] + dir_r[1] * rad_len,
                    tail[2] + dir_r[2] * rad_len,
                ];
                builder.push_arrow(tail, tip, dir_r, rad_len, false);
            }
            let lbl_pos = [
                p1[0] + ax[0] * (arrow_len * 0.25),
                p1[1] + ax[1] * (arrow_len * 0.25),
                p1[2] + ax[2] * (arrow_len * 0.25),
            ];
            (
                p1,
                p1,
                lbl_pos,
                format!("{:.1} rad/s (Centrifugal)", load.omega_rad_s),
            )
        }
    };

    if !builder.indices.is_empty() {
        overlays.push(builder.into_mesh(solid_color));
    }
    Some(callout)
}

fn unobstructed_load_callout_pos(
    centroid: [f64; 3],
    load_dir: [f64; 3],
    face_normal: [f64; 3],
    arrow_len: f64,
) -> [f64; 3] {
    let outward_dot =
        load_dir[0] * face_normal[0] + load_dir[1] * face_normal[1] + load_dir[2] * face_normal[2];
    let dir_scale = if outward_dot.abs() < 0.7 {
        -1.15 * arrow_len
    } else if outward_dot > 0.2 {
        1.35 * arrow_len
    } else {
        -1.35 * arrow_len
    };
    let normal_lift = 0.25 * arrow_len;
    [
        centroid[0] + load_dir[0] * dir_scale + face_normal[0] * normal_lift,
        centroid[1] + load_dir[1] * dir_scale + face_normal[1] * normal_lift,
        centroid[2] + load_dir[2] * dir_scale + face_normal[2] * normal_lift,
    ]
}

fn clamp_callout_world_pos(
    camera: &OrbitCamera,
    viewport_size: (u32, u32),
    wt: [f64; 3],
    label: &str,
) -> [f64; 3] {
    let (vp_w, vp_h) = (viewport_size.0.max(1), viewport_size.1.max(1));
    let Some(pt) = camera.project_point(wt, vp_w, vp_h) else {
        return wt;
    };
    if !pt[0].is_finite() || !pt[1].is_finite() {
        return wt;
    }
    let fwd = normalized_or_fallback(
        [
            camera.target[0] - camera.eye[0],
            camera.target[1] - camera.eye[1],
            camera.target[2] - camera.eye[2],
        ],
        [-1.0, 1.0, -1.0],
    );
    let right = normalized_or_fallback(
        [
            fwd[1] * camera.up[2] - fwd[2] * camera.up[1],
            fwd[2] * camera.up[0] - fwd[0] * camera.up[2],
            fwd[0] * camera.up[1] - fwd[1] * camera.up[0],
        ],
        [1.0, 0.0, 0.0],
    );
    let cam_up = normalized_or_fallback(
        [
            right[1] * fwd[2] - right[2] * fwd[1],
            right[2] * fwd[0] - right[0] * fwd[2],
            right[0] * fwd[1] - right[1] * fwd[0],
        ],
        [0.0, 0.0, 1.0],
    );

    let mut pos = wt;
    let dpi_scale: f32 = if vp_w >= 1400 { 2.0 } else { 1.0 };
    let est_pill_w = (label.chars().count() as f32 * 8.4 + 28.0).max(96.0) * dpi_scale;
    let min_x = 14.0_f32;
    let max_x = (vp_w as f32 - est_pill_w - 14.0).max(min_x);
    let target_x = pt[0].clamp(min_x, max_x);
    if (target_x - pt[0]).abs() > 1e-3
        && let Some(p_r) = camera.project_point(
            [pos[0] + right[0], pos[1] + right[1], pos[2] + right[2]],
            vp_w,
            vp_h,
        )
    {
        let dx_per_mm = p_r[0] - pt[0];
        if dx_per_mm.abs() > 1e-3 {
            let shift_mm = f64::from((target_x - pt[0]) / dx_per_mm);
            pos = [
                pos[0] + right[0] * shift_mm,
                pos[1] + right[1] * shift_mm,
                pos[2] + right[2] * shift_mm,
            ];
        }
    }
    if let Some(pt2) = camera.project_point(pos, vp_w, vp_h) {
        let min_y = 56.0_f32;
        let max_y = (vp_h as f32 - 14.0).max(min_y);
        let target_y = pt2[1].clamp(min_y, max_y);
        if (target_y - pt2[1]).abs() > 1e-3
            && let Some(p_u) = camera.project_point(
                [pos[0] + cam_up[0], pos[1] + cam_up[1], pos[2] + cam_up[2]],
                vp_w,
                vp_h,
            )
        {
            let dy_per_mm = p_u[1] - pt2[1];
            if dy_per_mm.abs() > 1e-3 {
                let shift_mm = f64::from((target_y - pt2[1]) / dy_per_mm);
                pos = [
                    pos[0] + cam_up[0] * shift_mm,
                    pos[1] + cam_up[1] * shift_mm,
                    pos[2] + cam_up[2] * shift_mm,
                ];
            }
        }
    }
    pos
}

type VisibleSupportEdge = (Vec<[f64; 3]>, f64, [f64; 3], [f64; 3]);

fn sample_visible_support_edge(
    info: &GlyphTargetInfo,
    tu: [f64; 3],
    tv: [f64; 3],
    view_dir: [f64; 3],
    count: usize,
) -> Option<VisibleSupportEdge> {
    if info.patch.is_some() || count == 0 {
        return None;
    }
    let (u_min, u_max, v_min, v_max) = if let Some(fg) = &info.face_geom {
        face_uv_spans(fg, tu, tv)?
    } else {
        let (bmin, bmax) = info.bounds;
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let (mut u0, mut u1) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut v0, mut v1) = (f64::INFINITY, f64::NEG_INFINITY);
        for &x in &[bmin[0], bmax[0]] {
            for &y in &[bmin[1], bmax[1]] {
                for &z in &[bmin[2], bmax[2]] {
                    let rel = [
                        x - info.centroid[0],
                        y - info.centroid[1],
                        z - info.centroid[2],
                    ];
                    let u = dot(rel, tu);
                    let v = dot(rel, tv);
                    u0 = u0.min(u);
                    u1 = u1.max(u);
                    v0 = v0.min(v);
                    v1 = v1.max(v);
                }
            }
        }
        (u0, u1, v0, v1)
    };
    let u_span = (u_max - u_min).max(0.0);
    let v_span = (v_max - v_min).max(0.0);
    if u_span <= 1e-3 && v_span <= 1e-3 {
        return None;
    }
    let c = info.centroid;
    let (cand_a, cand_b, edge_len) = if v_span >= u_span {
        (
            (
                offset2(c, tu, u_min, tv, v_min),
                offset2(c, tu, u_min, tv, v_max),
            ),
            (
                offset2(c, tu, u_max, tv, v_min),
                offset2(c, tu, u_max, tv, v_max),
            ),
            v_span,
        )
    } else {
        (
            (
                offset2(c, tu, u_min, tv, v_min),
                offset2(c, tu, u_max, tv, v_min),
            ),
            (
                offset2(c, tu, u_min, tv, v_max),
                offset2(c, tu, u_max, tv, v_max),
            ),
            u_span,
        )
    };
    let view_score = |(a, b): ([f64; 3], [f64; 3])| {
        let mid = [
            0.5 * (a[0] + b[0]) - c[0],
            0.5 * (a[1] + b[1]) - c[1],
            0.5 * (a[2] + b[2]) - c[2],
        ];
        mid[0] * view_dir[0] + mid[1] * view_dir[1] + mid[2] * view_dir[2]
    };
    let (e0, e1) = if view_score(cand_a) >= view_score(cand_b) {
        cand_a
    } else {
        cand_b
    };
    let mut pts = Vec::with_capacity(count);
    for i in 0..count {
        let frac = if count <= 1 {
            0.5
        } else {
            0.08 + 0.84 * (i as f64) / ((count - 1) as f64)
        };
        let raw = [
            e0[0] + (e1[0] - e0[0]) * frac,
            e0[1] + (e1[1] - e0[1]) * frac,
            e0[2] + (e1[2] - e0[2]) * frac,
        ];
        pts.push(snap_point_to_geom(raw, info.face_geom.as_ref()));
    }
    let mid = snap_point_to_geom(
        [
            0.5 * (e0[0] + e1[0]),
            0.5 * (e0[1] + e1[1]),
            0.5 * (e0[2] + e1[2]),
        ],
        info.face_geom.as_ref(),
    );
    let edge_dir = normalized_or_fallback([e1[0] - e0[0], e1[1] - e0[1], e1[2] - e0[2]], tv);
    Some((pts, edge_len, mid, edge_dir))
}

fn quantize_tint_vertex(p: [f64; 3]) -> [i64; 3] {
    [
        (p[0] * 10_000.0).round() as i64,
        (p[1] * 10_000.0).round() as i64,
        (p[2] * 10_000.0).round() as i64,
    ]
}

fn build_face_tint_mesh(
    geom: &FaceLoadGeometry,
    fallback_normal: [f64; 3],
    offset: f64,
    color: [f32; 4],
) -> Option<OverlayMesh3d> {
    if geom.triangles.is_empty() {
        return None;
    }
    let mut vertex_normals: BTreeMap<[i64; 3], [f64; 3]> = BTreeMap::new();
    for &[p0, p1, p2] in &geom.triangles {
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cross = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        for p in [p0, p1, p2] {
            let acc = vertex_normals
                .entry(quantize_tint_vertex(p))
                .or_insert([0.0; 3]);
            acc[0] += cross[0];
            acc[1] += cross[1];
            acc[2] += cross[2];
        }
    }

    let mut positions = Vec::with_capacity(geom.triangles.len() * 3);
    let mut normals = Vec::with_capacity(geom.triangles.len() * 3);
    let mut indices = Vec::with_capacity(geom.triangles.len());
    for tri in &geom.triangles {
        let Ok(base) = u32::try_from(positions.len()) else {
            break;
        };
        for &p in tri {
            let acc = vertex_normals
                .get(&quantize_tint_vertex(p))
                .copied()
                .unwrap_or([0.0; 3]);
            let vn = normalized_or_fallback(acc, fallback_normal);
            positions.push([
                p[0] + vn[0] * offset,
                p[1] + vn[1] * offset,
                p[2] + vn[2] * offset,
            ]);
            normals.push([vn[0] as f32, vn[1] as f32, vn[2] as f32]);
        }
        indices.push([base, base + 1, base + 2]);
    }
    (!indices.is_empty()).then_some(OverlayMesh3d {
        positions,
        normals,
        indices,
        color,
    })
}

#[derive(Default)]
struct OverlayMeshBuilder {
    positions: Vec<[f64; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<[u32; 3]>,
}

impl OverlayMeshBuilder {
    fn into_mesh(self, color: [f32; 4]) -> OverlayMesh3d {
        OverlayMesh3d {
            positions: self.positions,
            normals: self.normals,
            indices: self.indices,
            color,
        }
    }

    fn push_vertex(&mut self, pos: [f64; 3], normal: [f64; 3]) -> u32 {
        let idx = u32::try_from(self.positions.len()).unwrap_or(u32::MAX);
        self.positions.push(pos);
        self.normals
            .push([normal[0] as f32, normal[1] as f32, normal[2] as f32]);
        idx
    }

    fn push_quad(
        &mut self,
        p0: [f64; 3],
        p1: [f64; 3],
        p2: [f64; 3],
        p3: [f64; 3],
        normal: [f64; 3],
    ) {
        let a = self.push_vertex(p0, normal);
        let b = self.push_vertex(p1, normal);
        let c = self.push_vertex(p2, normal);
        let d = self.push_vertex(p3, normal);
        self.indices.push([a, b, c]);
        self.indices.push([a, c, d]);
    }

    fn push_disc(
        &mut self,
        center: [f64; 3],
        u: [f64; 3],
        v: [f64; 3],
        radius: f64,
        normal: [f64; 3],
        segs: usize,
    ) {
        let c_idx = self.push_vertex(center, normal);
        let mut ring = Vec::with_capacity(segs);
        for i in 0..segs {
            let ang = std::f64::consts::TAU * (i as f64) / (segs as f64);
            let (s, c) = ang.sin_cos();
            let p = offset2(center, u, radius * c, v, radius * s);
            ring.push(self.push_vertex(p, normal));
        }
        for i in 0..segs {
            let next = (i + 1) % segs;
            self.indices.push([c_idx, ring[i], ring[next]]);
        }
    }

    fn push_cylinder(&mut self, p0: [f64; 3], p1: [f64; 3], radius: f64, segs: usize) {
        let axis_raw = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let len =
            (axis_raw[0] * axis_raw[0] + axis_raw[1] * axis_raw[1] + axis_raw[2] * axis_raw[2])
                .sqrt();
        if len <= 1e-9 {
            return;
        }
        let axis = [axis_raw[0] / len, axis_raw[1] / len, axis_raw[2] / len];
        let (u, v) = orthonormal_tangent_basis(axis);
        let mut r0 = Vec::with_capacity(segs);
        let mut r1 = Vec::with_capacity(segs);
        for i in 0..segs {
            let ang = std::f64::consts::TAU * (i as f64) / (segs as f64);
            let (s, c) = ang.sin_cos();
            let radial = [
                u[0] * c + v[0] * s,
                u[1] * c + v[1] * s,
                u[2] * c + v[2] * s,
            ];
            r0.push(self.push_vertex(offset2(p0, u, radius * c, v, radius * s), radial));
            r1.push(self.push_vertex(offset2(p1, u, radius * c, v, radius * s), radial));
        }
        for i in 0..segs {
            let next = (i + 1) % segs;
            self.indices.push([r0[i], r0[next], r1[next]]);
            self.indices.push([r0[i], r1[next], r1[i]]);
        }
        self.push_disc(p0, u, v, radius, [-axis[0], -axis[1], -axis[2]], segs);
        self.push_disc(p1, u, v, radius, axis, segs);
    }

    fn push_cone(&mut self, base_c: [f64; 3], apex: [f64; 3], radius: f64, segs: usize) {
        let axis_raw = [
            apex[0] - base_c[0],
            apex[1] - base_c[1],
            apex[2] - base_c[2],
        ];
        let len =
            (axis_raw[0] * axis_raw[0] + axis_raw[1] * axis_raw[1] + axis_raw[2] * axis_raw[2])
                .sqrt();
        if len <= 1e-9 {
            return;
        }
        let axis = [axis_raw[0] / len, axis_raw[1] / len, axis_raw[2] / len];
        let (u, v) = orthonormal_tangent_basis(axis);
        let n_len = (len * len + radius * radius).sqrt().max(1e-9);
        let k_rad = len / n_len;
        let k_ax = radius / n_len;

        let mut ring = Vec::with_capacity(segs);
        for i in 0..segs {
            let ang = std::f64::consts::TAU * (i as f64) / (segs as f64);
            let (s, c) = ang.sin_cos();
            let radial = [
                u[0] * c + v[0] * s,
                u[1] * c + v[1] * s,
                u[2] * c + v[2] * s,
            ];
            let side_n = [
                radial[0] * k_rad + axis[0] * k_ax,
                radial[1] * k_rad + axis[1] * k_ax,
                radial[2] * k_rad + axis[2] * k_ax,
            ];
            let p = offset2(base_c, u, radius * c, v, radius * s);
            ring.push(self.push_vertex(p, side_n));
        }
        for i in 0..segs {
            let next = (i + 1) % segs;
            let mid_ang = std::f64::consts::TAU * ((i as f64) + 0.5) / (segs as f64);
            let (s, c) = mid_ang.sin_cos();
            let mid_n = [
                (u[0] * c + v[0] * s) * k_rad + axis[0] * k_ax,
                (u[1] * c + v[1] * s) * k_rad + axis[1] * k_ax,
                (u[2] * c + v[2] * s) * k_rad + axis[2] * k_ax,
            ];
            let apex_v = self.push_vertex(apex, mid_n);
            self.indices.push([ring[i], ring[next], apex_v]);
        }
        self.push_disc(base_c, u, v, radius, [-axis[0], -axis[1], -axis[2]], segs);
    }

    fn push_triangular_wedge(
        &mut self,
        apex: [f64; 3],
        out_dir: [f64; 3],
        edge_dir: [f64; 3],
        length: f64,
        half_height: f64,
        thickness: f64,
    ) {
        let u = normalized_or_fallback(out_dir, [-1.0, 0.0, 0.0]);
        let dot_eu = edge_dir[0] * u[0] + edge_dir[1] * u[1] + edge_dir[2] * u[2];
        let v_raw = [
            edge_dir[0] - dot_eu * u[0],
            edge_dir[1] - dot_eu * u[1],
            edge_dir[2] - dot_eu * u[2],
        ];
        let (fb_v, _) = orthonormal_tangent_basis(u);
        let v = normalized_or_fallback(v_raw, fb_v);
        let w = normalized_or_fallback(
            [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ],
            [0.0, 1.0, 0.0],
        );

        let b0 = offset2(apex, u, length, v, -half_height);
        let b1 = offset2(apex, u, length, v, half_height);
        let ht = 0.5 * thickness;
        let shift = |p: [f64; 3], s: f64| [p[0] + w[0] * s, p[1] + w[1] * s, p[2] + w[2] * s];

        let af = shift(apex, ht);
        let b0f = shift(b0, ht);
        let b1f = shift(b1, ht);
        let ab = shift(apex, -ht);
        let b0b = shift(b0, -ht);
        let b1b = shift(b1, -ht);

        // Front flat triangle (+w)
        let f0 = self.push_vertex(af, w);
        let f1 = self.push_vertex(b0f, w);
        let f2 = self.push_vertex(b1f, w);
        self.indices.push([f0, f1, f2]);

        // Back flat triangle (-w)
        let neg_w = [-w[0], -w[1], -w[2]];
        let r0 = self.push_vertex(ab, neg_w);
        let r1 = self.push_vertex(b1b, neg_w);
        let r2 = self.push_vertex(b0b, neg_w);
        self.indices.push([r0, r1, r2]);

        // Outer base face (+u)
        self.push_quad(b0f, b0b, b1b, b1f, u);

        // Slanted face along apex -> b0
        let n_s1 = normalized_or_fallback(
            [
                -half_height * u[0] - length * v[0],
                -half_height * u[1] - length * v[1],
                -half_height * u[2] - length * v[2],
            ],
            [-v[0], -v[1], -v[2]],
        );
        self.push_quad(af, ab, b0b, b0f, n_s1);

        // Slanted face along b1 -> apex
        let n_s2 = normalized_or_fallback(
            [
                -half_height * u[0] + length * v[0],
                -half_height * u[1] + length * v[1],
                -half_height * u[2] + length * v[2],
            ],
            v,
        );
        self.push_quad(b1f, b1b, ab, af, n_s2);
    }

    fn push_arrow(
        &mut self,
        tail: [f64; 3],
        tip: [f64; 3],
        dir: [f64; 3],
        arrow_len: f64,
        bold: bool,
    ) {
        let seg_len =
            ((tip[0] - tail[0]).powi(2) + (tip[1] - tail[1]).powi(2) + (tip[2] - tail[2]).powi(2))
                .sqrt();
        let (shaft_r, head_r, base_head_len) = arrow_dimensions(arrow_len, bold);
        let head_len = base_head_len.min(seg_len * 0.55);
        let head_base = [
            tip[0] - dir[0] * head_len,
            tip[1] - dir[1] * head_len,
            tip[2] - dir[2] * head_len,
        ];
        self.push_cylinder(tail, head_base, shaft_r, 16);
        self.push_cone(head_base, tip, head_r, 16);
    }

    fn push_anchor_dot(&mut self, center: [f64; 3], normal: [f64; 3], radius: f64, shaft_r: f64) {
        let p0 = [
            center[0] - normal[0] * (shaft_r * 0.45),
            center[1] - normal[1] * (shaft_r * 0.45),
            center[2] - normal[2] * (shaft_r * 0.45),
        ];
        let p1 = [
            center[0] + normal[0] * (shaft_r + 0.08),
            center[1] + normal[1] * (shaft_r + 0.08),
            center[2] + normal[2] * (shaft_r + 0.08),
        ];
        self.push_cylinder(p0, p1, radius, 20);
    }

    fn push_sphere(&mut self, center: [f64; 3], radius: f64, u_segs: usize, v_segs: usize) {
        let mut rings: Vec<Vec<u32>> = Vec::with_capacity(v_segs + 1);
        for iv in 0..=v_segs {
            let phi = std::f64::consts::PI * (iv as f64) / (v_segs as f64);
            let (sin_p, cos_p) = phi.sin_cos();
            let mut row = Vec::with_capacity(u_segs);
            for iu in 0..u_segs {
                let theta = std::f64::consts::TAU * (iu as f64) / (u_segs as f64);
                let (sin_t, cos_t) = theta.sin_cos();
                let n = [sin_p * cos_t, sin_p * sin_t, cos_p];
                let p = [
                    center[0] + radius * n[0],
                    center[1] + radius * n[1],
                    center[2] + radius * n[2],
                ];
                row.push(self.push_vertex(p, n));
            }
            rings.push(row);
        }
        for iv in 0..v_segs {
            for iu in 0..u_segs {
                let next_u = (iu + 1) % u_segs;
                let a = rings[iv][iu];
                let b = rings[iv + 1][iu];
                let c = rings[iv + 1][next_u];
                let d = rings[iv][next_u];
                self.indices.push([a, b, c]);
                self.indices.push([a, c, d]);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_torus_arc(
        &mut self,
        center: [f64; 3],
        tu: [f64; 3],
        tv: [f64; 3],
        normal: [f64; 3],
        major_r: f64,
        tube_r: f64,
        sweep: f64,
        arc_segs: usize,
        tube_segs: usize,
    ) -> ([f64; 3], [f64; 3]) {
        let sign = if sweep >= 0.0 { 1.0 } else { -1.0 };
        let mut rings: Vec<Vec<u32>> = Vec::with_capacity(arc_segs + 1);
        let mut end_center = center;
        let mut end_tangent = tv;

        for ia in 0..=arc_segs {
            let theta = sweep * (ia as f64) / (arc_segs as f64);
            let (sin_t, cos_t) = theta.sin_cos();
            let radial = [
                tu[0] * cos_t + tv[0] * sin_t,
                tu[1] * cos_t + tv[1] * sin_t,
                tu[2] * cos_t + tv[2] * sin_t,
            ];
            let spine = offset2(center, radial, major_r, normal, 0.0);
            if ia == arc_segs {
                end_center = spine;
                end_tangent = [
                    (-sin_t * tu[0] + cos_t * tv[0]) * sign,
                    (-sin_t * tu[1] + cos_t * tv[1]) * sign,
                    (-sin_t * tu[2] + cos_t * tv[2]) * sign,
                ];
            }
            let mut ring = Vec::with_capacity(tube_segs);
            for it in 0..tube_segs {
                let phi = std::f64::consts::TAU * (it as f64) / (tube_segs as f64);
                let (sin_p, cos_p) = phi.sin_cos();
                let n = [
                    radial[0] * cos_p + normal[0] * sin_p,
                    radial[1] * cos_p + normal[1] * sin_p,
                    radial[2] * cos_p + normal[2] * sin_p,
                ];
                let p = [
                    spine[0] + tube_r * n[0],
                    spine[1] + tube_r * n[1],
                    spine[2] + tube_r * n[2],
                ];
                ring.push(self.push_vertex(p, n));
            }
            rings.push(ring);
        }
        for ia in 0..arc_segs {
            for it in 0..tube_segs {
                let next_t = (it + 1) % tube_segs;
                let a = rings[ia][it];
                let b = rings[ia + 1][it];
                let c = rings[ia + 1][next_t];
                let d = rings[ia][next_t];
                self.indices.push([a, b, c]);
                self.indices.push([a, c, d]);
            }
        }
        if (sweep.abs() - std::f64::consts::TAU).abs() > 1e-4 {
            let start_tangent = [tv[0] * sign, tv[1] * sign, tv[2] * sign];
            let start_center = offset2(center, tu, major_r, normal, 0.0);
            self.push_disc(
                start_center,
                tu,
                normal,
                tube_r,
                [-start_tangent[0], -start_tangent[1], -start_tangent[2]],
                tube_segs,
            );
        }
        (end_center, end_tangent)
    }
}

fn arrow_dimensions(arrow_len: f64, bold: bool) -> (f64, f64, f64) {
    if bold {
        (
            (arrow_len * 0.019).clamp(0.30, 0.75),
            (arrow_len * 0.068).clamp(1.10, 2.50),
            (arrow_len * 0.175).clamp(2.80, 6.00),
        )
    } else {
        (
            (arrow_len * 0.01357).clamp(0.22, 0.55),
            (arrow_len * 0.0513).clamp(0.85, 2.00),
            (arrow_len * 0.143).clamp(2.40, 5.20),
        )
    }
}

fn oriented_arrow_endpoints(
    anchor_out: [f64; 3],
    dir: [f64; 3],
    load_normal: [f64; 3],
    arrow_len: f64,
) -> ([f64; 3], [f64; 3]) {
    let outward_dot = dir[0] * load_normal[0] + dir[1] * load_normal[1] + dir[2] * load_normal[2];
    if outward_dot > 0.2 {
        (
            anchor_out,
            [
                anchor_out[0] + dir[0] * arrow_len,
                anchor_out[1] + dir[1] * arrow_len,
                anchor_out[2] + dir[2] * arrow_len,
            ],
        )
    } else {
        (
            [
                anchor_out[0] - dir[0] * arrow_len,
                anchor_out[1] - dir[1] * arrow_len,
                anchor_out[2] - dir[2] * arrow_len,
            ],
            anchor_out,
        )
    }
}

fn closest_point_on_triangle_3d(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = [p[0] - b[0], p[1] - b[1], p[2] - b[2]];
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        return [a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v];
    }
    let cp = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        return [a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
        return [
            b[0] + (c[0] - b[0]) * w,
            b[1] + (c[1] - b[1]) * w,
            b[2] + (c[2] - b[2]) * w,
        ];
    }
    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ]
}

fn face_uv_spans(
    geom: &FaceLoadGeometry,
    tu: [f64; 3],
    tv: [f64; 3],
) -> Option<(f64, f64, f64, f64)> {
    let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for tri in &geom.triangles {
        for &p in tri {
            let rel = [
                p[0] - geom.centroid[0],
                p[1] - geom.centroid[1],
                p[2] - geom.centroid[2],
            ];
            let u = dot(rel, tu);
            let v = dot(rel, tv);
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            v_min = v_min.min(v);
            v_max = v_max.max(v);
        }
    }
    (u_min.is_finite() && u_max.is_finite() && v_min.is_finite() && v_max.is_finite())
        .then_some((u_min, u_max, v_min, v_max))
}

pub(crate) fn sample_face_grid_adaptive(
    geom: &FaceLoadGeometry,
    tu: [f64; 3],
    tv: [f64; 3],
    normal: [f64; 3],
    pad: f64,
) -> Vec<[f64; 3]> {
    let Some((u_min, u_max, v_min, v_max)) = face_uv_spans(geom, tu, tv) else {
        let base = [
            geom.centroid[0] + normal[0] * pad,
            geom.centroid[1] + normal[1] * pad,
            geom.centroid[2] + normal[2] * pad,
        ];
        return distributed_face_anchors_adaptive(base, geom.bounds, tu, tv, 12.0);
    };
    let u_span = (u_max - u_min).max(0.0);
    let v_span = (v_max - v_min).max(0.0);
    let u_inset = u_span * 0.18;
    let v_inset = v_span * 0.18;
    let u0 = u_min + u_inset;
    let u1 = u_max - u_inset;
    let v0 = v_min + v_inset;
    let v1 = v_max - v_inset;

    let (nu, nv) = if u_span > v_span * 2.2 {
        (4_u32, 1_u32)
    } else if v_span > u_span * 2.2 {
        (1_u32, 4_u32)
    } else if u_span >= v_span {
        (3_u32, 2_u32)
    } else {
        (2_u32, 3_u32)
    };

    let max_span = u_span.max(v_span);
    let tol = (max_span * 0.015).max(0.5);
    let tol_sq = tol * tol;

    let mut out = Vec::with_capacity((nu * nv) as usize);
    for row in 0..nv {
        let vf = if nv <= 1 {
            0.5
        } else {
            f64::from(row) / f64::from(nv - 1)
        };
        let v = v0 + (v1 - v0) * vf;
        for col in 0..nu {
            let uf = if nu <= 1 {
                0.5
            } else {
                f64::from(col) / f64::from(nu - 1)
            };
            let u = u0 + (u1 - u0) * uf;
            let raw = offset2(geom.centroid, tu, u, tv, v);
            let snapped = if geom.triangles.is_empty() {
                raw
            } else {
                let mut best_pt = raw;
                let mut best_d2 = f64::INFINITY;
                for &[a, b, c] in &geom.triangles {
                    let cand = closest_point_on_triangle_3d(raw, a, b, c);
                    let d2 = (cand[0] - raw[0]).powi(2)
                        + (cand[1] - raw[1]).powi(2)
                        + (cand[2] - raw[2]).powi(2);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_pt = cand;
                    }
                }
                if best_d2 > tol_sq {
                    continue;
                }
                best_pt
            };
            out.push([
                snapped[0] + normal[0] * pad,
                snapped[1] + normal[1] * pad,
                snapped[2] + normal[2] * pad,
            ]);
        }
    }
    if out.is_empty() && !geom.triangles.is_empty() {
        let target_count = ((nu * nv) as usize).max(1);
        let step = (geom.triangles.len() / target_count).max(1);
        for tri in geom.triangles.iter().step_by(step).take(target_count) {
            let c = [
                (tri[0][0] + tri[1][0] + tri[2][0]) / 3.0,
                (tri[0][1] + tri[1][1] + tri[2][1]) / 3.0,
                (tri[0][2] + tri[1][2] + tri[2][2]) / 3.0,
            ];
            out.push([
                c[0] + normal[0] * pad,
                c[1] + normal[1] * pad,
                c[2] + normal[2] * pad,
            ]);
        }
    }
    out
}

fn distributed_face_anchors_adaptive(
    center: [f64; 3],
    bounds: ([f64; 3], [f64; 3]),
    tu: [f64; 3],
    tv: [f64; 3],
    max_step: f64,
) -> Vec<[f64; 3]> {
    let half_span = [
        0.32 * (bounds.1[0] - bounds.0[0]).max(0.0),
        0.32 * (bounds.1[1] - bounds.0[1]).max(0.0),
        0.32 * (bounds.1[2] - bounds.0[2]).max(0.0),
    ];
    let project_span = |axis: [f64; 3]| -> f64 {
        (axis[0].abs() * half_span[0] + axis[1].abs() * half_span[1] + axis[2].abs() * half_span[2])
            .min(max_step)
            .max(1.0)
    };
    let u_span = project_span(tu);
    let v_span = project_span(tv);
    let (nu, nv) = if u_span > v_span * 2.2 {
        (4_u32, 1_u32)
    } else if v_span > u_span * 2.2 {
        (1_u32, 4_u32)
    } else if u_span >= v_span {
        (3_u32, 2_u32)
    } else {
        (2_u32, 3_u32)
    };
    let mut pts = Vec::with_capacity((nu * nv) as usize);
    for row in 0..nv {
        let vf = if nv <= 1 {
            0.0
        } else {
            (f64::from(row) / f64::from(nv - 1)) * 2.0 - 1.0
        };
        for col in 0..nu {
            let uf = if nu <= 1 {
                0.0
            } else {
                (f64::from(col) / f64::from(nu - 1)) * 2.0 - 1.0
            };
            pts.push(offset2(center, tu, uf * u_span, tv, vf * v_span));
        }
    }
    pts
}

#[cfg(test)]
pub(crate) fn fea_orthonormal_tangent_basis(axis: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    orthonormal_tangent_basis(axis)
}

fn orthonormal_tangent_basis(axis: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ref_ax = if axis[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let c1 = [
        axis[1] * ref_ax[2] - axis[2] * ref_ax[1],
        axis[2] * ref_ax[0] - axis[0] * ref_ax[2],
        axis[0] * ref_ax[1] - axis[1] * ref_ax[0],
    ];
    let len1 = (c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2])
        .sqrt()
        .max(1e-12);
    let t1 = [c1[0] / len1, c1[1] / len1, c1[2] / len1];
    let t2 = [
        axis[1] * t1[2] - axis[2] * t1[1],
        axis[2] * t1[0] - axis[0] * t1[2],
        axis[0] * t1[1] - axis[1] * t1[0],
    ];
    (t1, t2)
}

#[inline]
fn offset2(origin: [f64; 3], a: [f64; 3], sa: f64, b: [f64; 3], sb: f64) -> [f64; 3] {
    [
        origin[0] + a[0] * sa + b[0] * sb,
        origin[1] + a[1] * sa + b[1] * sb,
        origin[2] + a[2] * sa + b[2] * sb,
    ]
}

fn format_force_magnitude_label(f_mag: f64, distribution: ForceDistribution) -> String {
    let mag = f_mag.abs();
    match distribution {
        ForceDistribution::Total => {
            if (mag - mag.round()).abs() < 0.05 {
                format!("{:.0} N", mag.round())
            } else {
                format!("{mag:.1} N")
            }
        }
        ForceDistribution::TractionMpa => {
            if (mag - mag.round()).abs() < 0.05 {
                format!("{:.0} MPa", mag.round())
            } else {
                format!("{mag:.2} MPa")
            }
        }
    }
}

const fn load_frame_tag(csys: LoadCsys) -> &'static str {
    match csys {
        LoadCsys::Global => "Global",
        LoadCsys::LocalCartesian { .. } => "Local",
        LoadCsys::Cylindrical { .. } => "Cylindrical",
    }
}

fn load_axis_tag(direction: SimLoadDirection, dir: [f64; 3]) -> &'static str {
    if direction == SimLoadDirection::NormalToFace {
        return "Normal";
    }
    match SimLoadDirection::from_force_vector(dir) {
        SimLoadDirection::GlobalNegZ => "−Z",
        SimLoadDirection::GlobalPosZ => "+Z",
        SimLoadDirection::GlobalNegX => "−X",
        SimLoadDirection::GlobalPosX => "+X",
        SimLoadDirection::GlobalNegY => "−Y",
        SimLoadDirection::GlobalPosY => "+Y",
        SimLoadDirection::NormalToFace => "Normal",
        SimLoadDirection::CustomVector => "Custom",
    }
}
