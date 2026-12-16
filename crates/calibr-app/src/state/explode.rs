//! `StudioState` exploded-view actions.

use std::collections::{BTreeMap, BTreeSet};

use calibr::assembly::{
    ExplodedStep, ExplodedStepId, ExplodedView, InstanceId, Se3, compute_exploded_view,
};
use calibr::model::BodyId;
use calibr::view::ThemeMode;

use super::part_types::explode_axis_index;
use super::{
    ExplodeStepEntry, InspectorPanel, StudioState, explode_axis_from_label, explode_axis_label,
};
use crate::components::icons::CadIcon;

pub(crate) fn translate_scene_body_delta(
    body: &mut calibr::view::SceneBody,
    delta: [f64; 3],
    eye: [f64; 3],
) {
    for pos in &mut body.mesh.welded_positions {
        pos[0] += delta[0];
        pos[1] += delta[1];
        pos[2] += delta[2];
    }
    for (a, b) in &mut body.open_boundary_edges {
        a[0] += delta[0];
        a[1] += delta[1];
        a[2] += delta[2];
        b[0] += delta[0];
        b[1] += delta[1];
        b[2] += delta[2];
    }
    body.render_mesh = body.mesh.to_render_buffers(eye);
    body.mark_geometry_dirty();
}

impl StudioState {
    /// Opens the right-hand Exploded View Inspector panel and highlights the `Explode` tool
    /// without auto-exploding the assembly.
    pub fn open_explode_panel(&mut self) {
        self.inspector = InspectorPanel::ExplodedView;
        self.active_tool = Some(CadIcon::MoveFace);

        let bids: Vec<BodyId> = self.scene.bodies.keys().copied().collect();
        let default_bid = bids.get(1).or_else(|| bids.first()).copied();
        let current_valid = self
            .explode_draft_body_id
            .is_some_and(|id| self.scene.bodies.contains_key(&BodyId(id)));
        if !current_valid && let Some(bid) = default_bid {
            self.explode_draft_body_id = Some(bid.0);
        }
        if let Some(id) = self.explode_draft_body_id {
            self.select_explode_body(id);
        }
        if !self.exploded_view {
            self.sketch_dof_label = "Exploded View: Ready (0%)".to_string();
        }
        self.bump_sketch_revision();
    }

    pub(crate) fn explode_trail_color(&self) -> [f32; 4] {
        match self.theme {
            ThemeMode::Light => [0.06_f32, 0.44, 0.62, 0.92],
            ThemeMode::Dark => [0.22_f32, 0.72, 0.95, 0.88],
        }
    }

    /// Closes the Exploded View Inspector panel, collapses any active exploded offsets,
    /// and clears all explode gizmo handles, trail lines, and focus guards.
    pub fn close_explode_panel(&mut self) {
        self.collapse_exploded_view();
        self.world_triad_anchor = None;
        self.active_gizmo_handles.clear();
        self.active_gizmo_drag = None;
        self.witness_lines.clear();
        self.dim_hud = None;
        self.inspector = InspectorPanel::Hidden;
        if self.active_tool == Some(CadIcon::MoveFace) {
            self.active_tool = None;
        }
        self.text_input_focused = false;
        self.bump_sketch_revision();
    }

    /// Selects `body_id` in the Exploded View editor and anchors the 3D translate gizmo on it.
    pub fn select_explode_body(&mut self, body_id: u64) {
        let bid = BodyId(body_id);
        if !self.scene.bodies.contains_key(&bid) {
            return;
        }
        self.explode_draft_body_id = Some(body_id);
        self.scene.selection.selected_bodies.clear();
        self.scene.selection.selected_bodies.insert(bid);
        self.scene.selection.selected_faces.clear();
        self.scene.selection.selected_edges.clear();
        let draft_axis_idx = explode_axis_index(explode_axis_from_label(&self.explode_draft_axis));
        if let Some(step) = self
            .explode_steps
            .iter()
            .find(|s| s.body_id == body_id && explode_axis_index(s.axis) == draft_axis_idx)
            .or_else(|| self.explode_steps.iter().find(|s| s.body_id == body_id))
        {
            self.explode_selected_step = Some(step.id);
            self.explode_draft_axis = explode_axis_label(step.axis).to_string();
            self.explode_draft_distance_mm = step.distance_mm;
            self.explode_draft_distance_text = format!("{:.1}", step.distance_mm);
        } else {
            self.explode_selected_step = None;
        }
        self.world_triad_anchor = None;
        self.refresh_gizmo_handles();
        self.bump_sketch_revision();
    }

    /// Selects an existing explode step by `step_id` and populates the manual step editor.
    pub fn select_explode_step(&mut self, step_id: usize) {
        let Some(step) = self.explode_steps.iter().find(|s| s.id == step_id).cloned() else {
            return;
        };
        self.explode_selected_step = Some(step.id);
        self.explode_draft_body_id = Some(step.body_id);
        self.explode_draft_axis = explode_axis_label(step.axis).to_string();
        self.explode_draft_distance_mm = step.distance_mm;
        self.explode_draft_distance_text = format!("{:.1}", step.distance_mm);
        let bid = BodyId(step.body_id);
        if self.scene.bodies.contains_key(&bid) {
            self.scene.selection.selected_bodies.clear();
            self.scene.selection.selected_bodies.insert(bid);
            self.scene.selection.selected_faces.clear();
            self.scene.selection.selected_edges.clear();
            self.world_triad_anchor = None;
            self.refresh_gizmo_handles();
        }
        self.bump_sketch_revision();
    }

    /// Computes non-overlapping extraction steps via `calibr_assembly::exploded::compute_exploded_view`
    /// and applies them at `explode_factor = 1.0`.
    pub fn auto_explode_assembly(&mut self) {
        const CLEARANCE_GAP_MM: f64 = 24.0;
        const COAXIAL_GAP_MM: f64 = 12.0;
        const FASTENER_LIFT_FLOOR_MM: f64 = 56.0;

        let bids: Vec<BodyId> = self.scene.bodies.keys().copied().collect();
        let count = bids.len();
        if count == 0 {
            return;
        }

        let mut max_assembly_z = f64::NEG_INFINITY;
        for &bid in &bids {
            let (_, mx) = self.assembled_body_aabb(bid);
            if mx[2] > max_assembly_z {
                max_assembly_z = mx[2];
            }
        }
        if !max_assembly_z.is_finite() {
            max_assembly_z = 30.0;
        }

        let anchor_bid = bids[0];
        let anchor_aabb = self.assembled_body_aabb(anchor_bid);
        let anchor_center = self.assembled_body_centroid(anchor_bid);
        let mut frontiers: BTreeMap<[i8; 3], f64> = BTreeMap::new();
        frontiers.insert([1, 0, 0], anchor_aabb.1[0]);
        frontiers.insert([-1, 0, 0], anchor_aabb.0[0]);
        frontiers.insert([0, 1, 0], anchor_aabb.1[1]);
        frontiers.insert([0, -1, 0], anchor_aabb.0[1]);
        frontiers.insert([0, 0, 1], anchor_aabb.1[2]);
        frontiers.insert([0, 0, -1], anchor_aabb.0[2]);

        self.explode_steps.clear();
        let mut next_step_id = 1usize;

        for (idx, bid) in bids.into_iter().enumerate() {
            if idx == 0 && count > 1 {
                continue;
            }
            let (body_name, is_fastener) = self.scene.bodies.get(&bid).map_or_else(
                || (format!("Body {}", bid.0), false),
                |b| (b.name.clone(), b.is_fastener),
            );
            let (bmin, bmax) = self.assembled_body_aabb(bid);
            let origin = self.assembled_body_centroid(bid);
            let dx = origin[0] - anchor_center[0];
            let dy = origin[1] - anchor_center[1];
            let dz = origin[2] - anchor_center[2];
            let ext_x = (bmax[0] - bmin[0]).abs();
            let ext_y = (bmax[1] - bmin[1]).abs();
            let ext_z = (bmax[2] - bmin[2]).abs();
            let name_lower = body_name.to_ascii_lowercase();
            let is_fastener_like = is_fastener
                || ["bolt", "screw", "shcs", "nut", "washer"]
                    .iter()
                    .any(|kw| name_lower.contains(kw));
            let vertical_fastener = ext_z + 0.5 >= ext_x.max(ext_y);
            let pose = self
                .assembly_instance_transforms
                .get(&bid)
                .copied()
                .unwrap_or_else(Se3::identity);
            let fastener_axis_w = pose.apply_dir([0.0, 0.0, 1.0]);
            let horizontal_fastener_x = is_fastener_like
                && !vertical_fastener
                && ((ext_x > ext_y.max(ext_z) + 1.0 && (ext_y - ext_z).abs() <= 1.0)
                    || fastener_axis_w[0].abs() > 0.85);

            // Respect mate separation when a vertical fastener sits beside the anchor along +/-X.
            let mated_lateral_x = is_fastener_like
                && !horizontal_fastener_x
                && !self.assembly_mates.is_empty()
                && (bmin[0] >= anchor_aabb.1[0] - 1.0 || bmax[0] <= anchor_aabb.0[0] + 1.0);

            // Extract coaxial horizontal cylindrical sleeves (above base and forward of vertical web) along +X.
            let horizontal_sleeve_x = !is_fastener_like
                && bmin[0] > anchor_aabb.0[0] + 5.0
                && origin[2] > anchor_center[2] + 5.0
                && (ext_y - ext_z).abs() <= 1.0;

            let (axis, distance_mm) = if count <= 1 {
                ([0.0, 0.0, 1.0], CLEARANCE_GAP_MM)
            } else if (is_fastener || is_fastener_like)
                && vertical_fastener
                && !horizontal_fastener_x
                && !mated_lateral_x
            {
                let dist =
                    (max_assembly_z - bmin[2] + CLEARANCE_GAP_MM).max(FASTENER_LIFT_FLOOR_MM);
                ([0.0, 0.0, 1.0], dist)
            } else {
                let dir_key: [i8; 3] = if horizontal_sleeve_x {
                    [1, 0, 0]
                } else if horizontal_fastener_x {
                    if fastener_axis_w[0].abs() > 0.85 {
                        if fastener_axis_w[0] >= 0.0 {
                            [1, 0, 0]
                        } else {
                            [-1, 0, 0]
                        }
                    } else if dx >= 0.0 {
                        [1, 0, 0]
                    } else {
                        [-1, 0, 0]
                    }
                } else if mated_lateral_x {
                    if dx >= 0.0 { [1, 0, 0] } else { [-1, 0, 0] }
                } else {
                    let (ax, ay, az) = (dx.abs(), dy.abs(), dz.abs());
                    if ax >= ay && ax >= az && ax > 1.0 {
                        if dx >= 0.0 { [1, 0, 0] } else { [-1, 0, 0] }
                    } else if ay >= az && ay > 1.0 {
                        if dy >= 0.0 { [0, 1, 0] } else { [0, -1, 0] }
                    } else if az > 1.0 {
                        if dz >= 0.0 { [0, 0, 1] } else { [0, 0, -1] }
                    } else {
                        [1, 0, 0]
                    }
                };
                let gap_mm = if horizontal_sleeve_x || horizontal_fastener_x {
                    COAXIAL_GAP_MM
                } else {
                    CLEARANCE_GAP_MM
                };
                let axis_idx = if dir_key[0] != 0 {
                    0
                } else if dir_key[1] != 0 {
                    1
                } else {
                    2
                };
                let sign = f64::from(dir_key[axis_idx]);
                let frontier = frontiers.get(&dir_key).copied().unwrap_or(if sign > 0.0 {
                    anchor_aabb.1[axis_idx]
                } else {
                    anchor_aabb.0[axis_idx]
                });
                let dist = if sign > 0.0 {
                    let d = (frontier + gap_mm - bmin[axis_idx]).max(gap_mm);
                    frontiers.insert(dir_key, bmax[axis_idx] + d);
                    d
                } else {
                    let d = (bmax[axis_idx] - (frontier - gap_mm)).max(gap_mm);
                    frontiers.insert(dir_key, bmin[axis_idx] - d);
                    d
                };
                (
                    [
                        f64::from(dir_key[0]),
                        f64::from(dir_key[1]),
                        f64::from(dir_key[2]),
                    ],
                    dist,
                )
            };

            self.explode_steps.push(ExplodeStepEntry {
                id: next_step_id,
                label: body_name,
                body_id: bid.0,
                axis,
                distance_mm,
            });
            next_step_id += 1;
        }

        self.explode_factor = 1.0;
        if let Some(first) = self.explode_steps.first().cloned() {
            self.explode_selected_step = Some(first.id);
            self.explode_draft_body_id = Some(first.body_id);
            self.explode_draft_axis = explode_axis_label(first.axis).to_string();
            self.explode_draft_distance_mm = first.distance_mm;
            self.explode_draft_distance_text = format!("{:.1}", first.distance_mm);
        }
        self.apply_explode_state();
        self.active_tool = Some(CadIcon::MoveFace);
        self.sketch_dof_label = format!(
            "Assembly: Exploded ({} steps · 100%)",
            self.explode_steps.len()
        );
        self.toast = Some((
            false,
            format!(
                "Auto-exploded assembly ({} steps)",
                self.explode_steps.len()
            ),
        ));
    }

    /// Sets the normalized explode factor (`0.0..=1.0`) and updates all body transforms and trail lines.
    pub fn set_explode_factor(&mut self, factor: f64) {
        let clamped = if factor.is_finite() {
            factor.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if clamped > 1e-6 && self.explode_steps.is_empty() {
            self.auto_explode_assembly();
            self.explode_factor = clamped;
            self.apply_explode_state();
        } else {
            self.explode_factor = clamped;
            self.apply_explode_state();
        }
        let pct = (self.explode_factor * 100.0).round() as u32;
        if self.exploded_view {
            self.sketch_dof_label = format!(
                "Assembly: Exploded ({} steps · {pct}%)",
                self.explode_steps.len()
            );
        } else {
            self.sketch_dof_label = "Assembly: Collapsed (0%)".to_string();
        }
    }

    /// Collapses the exploded view back to exact assembled positions (`explode_factor = 0.0`)
    /// while preserving `explode_steps` for re-sliding or editing.
    pub fn collapse_exploded_view(&mut self) {
        self.explode_factor = 0.0;
        self.apply_explode_state();
        self.sketch_dof_label = "Assembly: Collapsed (0%)".to_string();
        self.toast = Some((false, "Exploded view collapsed".to_string()));
    }

    /// Appends or updates the explode step for `body_id` along `axis` by `distance_mm`,
    /// refreshing live body transforms and trail lines.
    pub fn add_or_update_explode_step(&mut self, body_id: u64, axis: [f64; 3], distance_mm: f64) {
        let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let unit_axis = if norm > 1e-9 {
            [axis[0] / norm, axis[1] / norm, axis[2] / norm]
        } else {
            [1.0, 0.0, 0.0]
        };
        let clean_dist = if distance_mm.is_finite() {
            distance_mm.max(0.0)
        } else {
            0.0
        };
        let label = self
            .scene
            .bodies
            .get(&BodyId(body_id))
            .map_or_else(|| format!("Body {body_id}"), |b| b.name.clone());

        let axis_idx = explode_axis_index(unit_axis);
        if let Some(existing) = self
            .explode_steps
            .iter_mut()
            .find(|s| s.body_id == body_id && explode_axis_index(s.axis) == axis_idx)
        {
            existing.label = label;
            existing.axis = unit_axis;
            existing.distance_mm = clean_dist;
            self.explode_selected_step = Some(existing.id);
        } else {
            let next_id = self.explode_steps.iter().map(|s| s.id).max().unwrap_or(0) + 1;
            self.explode_steps.push(ExplodeStepEntry {
                id: next_id,
                label,
                body_id,
                axis: unit_axis,
                distance_mm: clean_dist,
            });
            self.explode_selected_step = Some(next_id);
        }
        self.explode_draft_body_id = Some(body_id);
        self.explode_draft_axis = explode_axis_label(unit_axis).to_string();
        self.explode_draft_distance_mm = clean_dist;
        self.explode_draft_distance_text = format!("{clean_dist:.1}");
        if self.explode_factor <= 1e-6 && clean_dist > 1e-6 {
            self.explode_factor = 1.0;
        }
        self.apply_explode_state();
        if self.exploded_view {
            let pct = (self.explode_factor * 100.0).round() as u32;
            self.sketch_dof_label = format!(
                "Assembly: Exploded ({} steps · {pct}%)",
                self.explode_steps.len()
            );
        } else {
            self.sketch_dof_label = "Assembly: Collapsed (0%)".to_string();
        }
    }

    /// Removes the explode step with identifier `step_id` and restores that body's position.
    pub fn delete_explode_step(&mut self, step_id: usize) {
        self.explode_steps.retain(|s| s.id != step_id);
        if self.explode_selected_step == Some(step_id) {
            if let Some(next) = self.explode_steps.first().cloned() {
                self.explode_selected_step = Some(next.id);
                self.explode_draft_body_id = Some(next.body_id);
                self.explode_draft_axis = explode_axis_label(next.axis).to_string();
                self.explode_draft_distance_mm = next.distance_mm;
                self.explode_draft_distance_text = format!("{:.1}", next.distance_mm);
                let bid = BodyId(next.body_id);
                if self.scene.bodies.contains_key(&bid) {
                    self.scene.selection.selected_bodies.clear();
                    self.scene.selection.selected_bodies.insert(bid);
                    self.scene.selection.selected_faces.clear();
                    self.scene.selection.selected_edges.clear();
                }
            } else {
                self.explode_selected_step = None;
            }
        }
        self.apply_explode_state();
        self.refresh_gizmo_handles();
        if self.exploded_view {
            let pct = (self.explode_factor * 100.0).round() as u32;
            self.sketch_dof_label = format!(
                "Assembly: Exploded ({} steps · {pct}%)",
                self.explode_steps.len()
            );
        } else {
            self.sketch_dof_label = "Assembly: Collapsed (0%)".to_string();
        }
    }

    pub(super) fn apply_explode_state(&mut self) {
        let factor = self.explode_factor.clamp(0.0, 1.0);
        let mut target_offsets: BTreeMap<BodyId, [f64; 3]> = BTreeMap::new();
        let mut solver_trails: Vec<([f64; 3], [f64; 3])> = Vec::new();

        if factor > 1e-6 && !self.explode_steps.is_empty() {
            if let Ok(asm) = self.build_assembly_scene_from_eval()
                && let Ok(base_worlds) = asm.world_transforms()
            {
                let mut steps = Vec::new();
                for (idx, step) in self.explode_steps.iter().enumerate() {
                    let iid = InstanceId(step.body_id);
                    if !asm.instances.contains_key(&iid) {
                        continue;
                    }
                    steps.push(ExplodedStep {
                        id: ExplodedStepId((idx as u64) + 1),
                        instances: vec![iid],
                        direction: step.axis,
                        distance_mm: step.distance_mm * factor,
                    });
                }
                let view_spec = ExplodedView {
                    name: "Active Exploded View".to_string(),
                    steps,
                };
                if let Ok(exploded) = compute_exploded_view(&asm, &view_spec) {
                    for (iid, world_se3) in exploded.transforms {
                        let base_t = base_worlds.get(&iid).map_or([0.0, 0.0, 0.0], |w| w.trans);
                        let delta = [
                            world_se3.trans[0] - base_t[0],
                            world_se3.trans[1] - base_t[1],
                            world_se3.trans[2] - base_t[2],
                        ];
                        if delta[0].abs() > 1e-6 || delta[1].abs() > 1e-6 || delta[2].abs() > 1e-6 {
                            target_offsets.insert(BodyId(iid.0), delta);
                        }
                    }
                    for (_, start_pt, end_pt) in exploded.trail_lines {
                        solver_trails.push((start_pt, end_pt));
                    }
                }
            }
            if target_offsets.is_empty() {
                for step in &self.explode_steps {
                    let bid = BodyId(step.body_id);
                    if !self.scene.bodies.contains_key(&bid) {
                        continue;
                    }
                    let entry = target_offsets.entry(bid).or_insert([0.0, 0.0, 0.0]);
                    entry[0] += step.axis[0] * step.distance_mm * factor;
                    entry[1] += step.axis[1] * step.distance_mm * factor;
                    entry[2] += step.axis[2] * step.distance_mm * factor;
                }
            }
        }

        let mut all_bids: BTreeSet<BodyId> = self.scene.bodies.keys().copied().collect();
        for &bid in self.exploded_offsets.keys() {
            all_bids.insert(bid);
        }

        let eye = self.scene.camera.eye;
        let mut next_offsets: BTreeMap<BodyId, [f64; 3]> = BTreeMap::new();
        for bid in all_bids {
            let cur = self
                .exploded_offsets
                .get(&bid)
                .copied()
                .unwrap_or([0.0, 0.0, 0.0]);
            let raw_tgt = target_offsets.get(&bid).copied().unwrap_or([0.0, 0.0, 0.0]);
            let is_nonzero =
                raw_tgt[0].abs() > 1e-6 || raw_tgt[1].abs() > 1e-6 || raw_tgt[2].abs() > 1e-6;
            let tgt = if is_nonzero { raw_tgt } else { [0.0, 0.0, 0.0] };
            let delta = [tgt[0] - cur[0], tgt[1] - cur[1], tgt[2] - cur[2]];
            if delta[0].abs() > 1e-6 || delta[1].abs() > 1e-6 || delta[2].abs() > 1e-6 {
                self.set_scene_body_explode_offset(bid, cur, tgt, eye);
            }
            if is_nonzero {
                next_offsets.insert(bid, tgt);
            }
        }

        self.exploded_offsets = next_offsets;
        self.exploded_view = factor > 1e-6 && !self.exploded_offsets.is_empty();

        self.witness_lines.clear();
        if self.exploded_view {
            self.world_callouts.clear();
            self.colored_callouts.clear();
            let trail_color = self.explode_trail_color();
            if !solver_trails.is_empty() {
                for (origin, target) in solver_trails {
                    self.witness_lines.push((origin, target, trail_color));
                }
            } else {
                let offsets_snapshot: Vec<(BodyId, [f64; 3])> = self
                    .exploded_offsets
                    .iter()
                    .map(|(&k, &v)| (k, v))
                    .collect();
                for (bid, offset) in offsets_snapshot {
                    let target = self.scene_body_centroid(bid);
                    let origin = [
                        target[0] - offset[0],
                        target[1] - offset[1],
                        target[2] - offset[2],
                    ];
                    self.witness_lines.push((origin, target, trail_color));
                }
            }
        }

        if self.inspector == InspectorPanel::ExplodedView
            && let Some(id) = self.explode_draft_body_id
            && self.scene.bodies.contains_key(&BodyId(id))
        {
            self.world_triad_anchor = None;
            self.refresh_gizmo_handles();
        }
        self.bump_geometry_revision();
    }

    /// Toggles auto-exploded view along per-part extraction axes with dashed trail lines.
    pub fn toggle_exploded_view(&mut self) -> bool {
        if self.exploded_view {
            self.collapse_exploded_view();
            self.active_tool = Some(CadIcon::Assembly);
        } else {
            self.auto_explode_assembly();
        }
        self.exploded_view
    }

    fn set_scene_body_explode_offset(
        &mut self,
        bid: BodyId,
        cur_offset: [f64; 3],
        target_offset: [f64; 3],
        eye: [f64; 3],
    ) {
        let Some(body) = self.scene.bodies.get_mut(&bid) else {
            return;
        };
        let needs_capture = self
            .exploded_base_positions
            .get(&bid)
            .is_none_or(|base| base.len() != body.mesh.welded_positions.len());
        if needs_capture {
            let base: Vec<[f64; 3]> = body
                .mesh
                .welded_positions
                .iter()
                .map(|p| {
                    [
                        p[0] - cur_offset[0],
                        p[1] - cur_offset[1],
                        p[2] - cur_offset[2],
                    ]
                })
                .collect();
            self.exploded_base_positions.insert(bid, base);
        }
        if let Some(base) = self.exploded_base_positions.get(&bid) {
            for (pos, b) in body.mesh.welded_positions.iter_mut().zip(base.iter()) {
                pos[0] = b[0] + target_offset[0];
                pos[1] = b[1] + target_offset[1];
                pos[2] = b[2] + target_offset[2];
            }
        }
        let delta = [
            target_offset[0] - cur_offset[0],
            target_offset[1] - cur_offset[1],
            target_offset[2] - cur_offset[2],
        ];
        for (a, b) in &mut body.open_boundary_edges {
            a[0] += delta[0];
            a[1] += delta[1];
            a[2] += delta[2];
            b[0] += delta[0];
            b[1] += delta[1];
            b[2] += delta[2];
        }
        body.render_mesh = body.mesh.to_render_buffers(eye);
        body.mark_geometry_dirty();
    }
}
