use calibr::model::BodyId;
use calibr::view::{OrbitCamera, PickEntity};
use calibr_axp::StudioAction;

#[cfg(any(test, feature = "video-export"))]
use super::schedule::{
    GLIDE_HOVER_SETTLE_MS, MIN_TICK_UNIT, StepSchedule, scale_ms_by_tempo, split_beat_frame_ticks,
};
use crate::automation::compute_ui_tree;
#[cfg(any(test, feature = "video-export"))]
use crate::components::CadIcon;
use crate::state::{
    CopilotTab, InspectorPanel, LayoutMetrics, PartCollectorTarget, StudioState, ToolSetupKind,
    compute_layout, face_anchor_and_normal, pixel_pick_tolerance_for, ray_for_pixel_with,
};
#[cfg(any(test, feature = "video-export"))]
use crate::state::{
    SimBrowserSelection, SimCollectorTarget, SimLoadItem, SimLoadKind, SimSetupState, SimSetupTab,
    SimSupportItem, SimSupportKind,
};
#[cfg(any(test, feature = "video-export"))]
use crate::studio_renderer::SyntheticPointer;
use crate::studio_renderer::{PersistentStudioRenderer, resolve_pointer_from_ui_tree};

/// Projects 3D world coordinates `[x, y, z]` into physical window pixels `[x, y]`.
#[must_use]
pub fn project_world_to_physical(
    state: &StudioState,
    metrics: &LayoutMetrics,
    scale: f32,
    world: [f64; 3],
) -> Option<[f32; 2]> {
    let [vx, vy, vw, vh] = metrics.viewport_rect;
    let proj = state
        .scene
        .camera
        .project_point(world, vw.max(1), vh.max(1))?;
    if !proj[0].is_finite() || !proj[1].is_finite() {
        return None;
    }
    Some([
        (vx as f32) * scale + proj[0] * scale,
        (vy as f32) * scale + proj[1] * scale,
    ])
}

/// Projects sketch-plane `[u, v]` coordinates into physical window pixels `[x, y]`.
#[must_use]
pub fn project_sketch_uv_to_physical(
    state: &StudioState,
    metrics: &LayoutMetrics,
    scale: f32,
    uv: [f64; 2],
) -> Option<[f32; 2]> {
    let (sketch, _) = state.active_sketch.as_ref()?;
    let world = sketch.plane.lift_point(uv);
    project_world_to_physical(state, metrics, scale, world)
}

pub(super) fn resolve_beat4_settled_pointer(
    renderer: &mut PersistentStudioRenderer,
    state: &StudioState,
    phys_w: u32,
    phys_h: u32,
    scale: f32,
    target_semantic_id: Option<&str>,
    drag_end_pointer: Option<[f32; 2]>,
) -> Result<Option<[f32; 2]>, String> {
    if let Some(pos) = drag_end_pointer {
        return Ok(Some(pos));
    }
    let Some(target_id) = target_semantic_id else {
        return Ok(None);
    };
    let _ = renderer.render_frame(state, false, None)?;
    Ok(resolve_step_pointer_pos(
        renderer, state, phys_w, phys_h, scale, target_id,
    ))
}

pub(super) fn dropdown_choreography_targets(
    action: &StudioAction,
) -> Option<(&'static str, String)> {
    match action {
        StudioAction::SimGenerateMesh => Some(("sim.browser.mesh.more", "sim.mesh".to_owned())),
        StudioAction::SimSetElementOrder { order } => {
            match order.trim().to_ascii_lowercase().as_str() {
                "tet4" => Some(("sim.element_order", "sim.order.tet4".to_owned())),
                "tet10" => Some(("sim.element_order", "sim.order.tet10".to_owned())),
                _ => None,
            }
        }
        _ => None,
    }
}

#[cfg(any(test, feature = "video-export"))]
pub(super) fn sim_face_pick_targets(
    action: &StudioAction,
) -> Option<(&'static str, SimCollectorTarget, &str)> {
    match action {
        StudioAction::SimSetFixedSupport {
            face_set: Some(fs), ..
        } => Some(("sim.fixed_set", SimCollectorTarget::Fixed, fs.as_str())),
        StudioAction::SimSetLoad {
            face_set: Some(fs), ..
        } => Some(("sim.load_set", SimCollectorTarget::Load, fs.as_str())),
        _ => None,
    }
}

#[cfg(not(any(test, feature = "video-export")))]
pub(super) fn sim_face_pick_targets(action: &StudioAction) -> Option<(&'static str, u8, &str)> {
    match action {
        StudioAction::SimSetFixedSupport {
            face_set: Some(fs), ..
        } => Some(("sim.fixed_set", 0, fs.as_str())),
        StudioAction::SimSetLoad {
            face_set: Some(fs), ..
        } => Some(("sim.load_set", 1, fs.as_str())),
        _ => None,
    }
}

pub(super) fn sim_face_is_front_facing(
    state: &StudioState,
    face_set: &str,
    camera: &OrbitCamera,
) -> Option<bool> {
    let (world_pt, normal) = face_anchor_and_normal(&state.scene, face_set)?;
    let eye_vec = sub3(camera.eye, world_pt);
    Some(dot3(normal, eye_vec) > 0.0)
}

pub(super) fn check_sim_face_pick_front_facing(
    state: &StudioState,
    face_set: &str,
) -> Result<[f64; 3], String> {
    let (world_pt, normal) = face_anchor_and_normal(&state.scene, face_set).ok_or_else(|| {
        format!("sim face-pick target `{face_set}` did not resolve on active scene")
    })?;
    let eye_vec = sub3(state.scene.camera.eye, world_pt);
    let facing = dot3(normal, eye_vec);
    if facing <= 0.0 {
        return Err(format!(
            "sim face-pick target `{face_set}` is back-facing from camera eye {:?} (dot={facing:.3}, normal={normal:?}, point={world_pt:?})",
            state.scene.camera.eye
        ));
    }
    Ok(world_pt)
}

pub(super) struct MateViewportPick {
    pub(super) body_id: BodyId,
    #[cfg_attr(not(any(test, feature = "video-export")), allow(dead_code))]
    pub(super) phys_pos: [f32; 2],
    pub(super) logical_pos: [f32; 2],
    #[cfg_attr(not(any(test, feature = "video-export")), allow(dead_code))]
    pub(super) vp_local: [f64; 2],
}

pub(super) fn mate_body_pick_targets<'a>(
    state: &StudioState,
    action: &'a StudioAction,
) -> Option<(&'static str, PartCollectorTarget, &'a str)> {
    let InspectorPanel::ToolSetup(ref setup) = state.inspector else {
        return None;
    };
    if setup.kind != ToolSetupKind::AssemblyMate {
        return None;
    }
    let StudioAction::ToolSetupSetParam { param, value } = action else {
        return None;
    };
    let trimmed = value.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
        return None;
    }
    let key = param.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    match key.as_str() {
        "part_a" | "entity_a" | "body_a" | "mate_body_a" => Some((
            "tool_setup.collector.mate_a",
            PartCollectorTarget::MateFrameA,
            trimmed,
        )),
        "part_b" | "entity_b" | "body_b" | "mate_body_b" => Some((
            "tool_setup.collector.mate_b",
            PartCollectorTarget::MateFrameB,
            trimmed,
        )),
        _ => None,
    }
}

pub(super) fn resolve_mate_body_viewport_pick(
    renderer: &PersistentStudioRenderer,
    state: &mut StudioState,
    logical_w: u32,
    logical_h: u32,
    scale: f32,
    body_ref: &str,
) -> Result<MateViewportPick, String> {
    let (bid_raw, _) = state
        .resolve_tool_body_ref(body_ref)
        .map_err(|e| format!("failed to resolve mate body `{body_ref}`: {e}"))?;
    let target_bid = BodyId(bid_raw);

    let s = scale.max(0.5);
    let [vx, vy, vw, vh] = renderer
        .element_rect_physical("viewport.surface")
        .unwrap_or_else(|| {
            let m = compute_layout(state, logical_w, logical_h);
            [
                (m.viewport_rect[0] as f32) * s,
                (m.viewport_rect[1] as f32) * s,
                (m.viewport_rect[2] as f32) * s,
                (m.viewport_rect[3] as f32) * s,
            ]
        });
    let lw = (vw / s).round().max(1.0) as u32;
    let lh = (vh / s).round().max(1.0) as u32;
    state.set_viewport_size(lw, lh);
    let cam = state.scene.camera;
    let bvh = state.cached_bvh();
    let edge_tol = pixel_pick_tolerance_for(&cam, (lw, lh), 6.0);
    let vert_tol = pixel_pick_tolerance_for(&cam, (lw, lh), 9.0);

    let Some(body) = state.scene.bodies.get(&target_bid) else {
        return Err(format!(
            "mate target body {} missing from scene",
            target_bid.0
        ));
    };

    let mut sum_all = [0.0_f64; 3];
    for p in &body.mesh.welded_positions {
        sum_all[0] += p[0];
        sum_all[1] += p[1];
        sum_all[2] += p[2];
    }
    let n_pos = (body.mesh.welded_positions.len().max(1)) as f64;
    let body_centroid = [sum_all[0] / n_pos, sum_all[1] / n_pos, sum_all[2] / n_pos];
    let center_proj = cam.project_point(body_centroid, lw, lh);

    // Gather per-face weighted centroids and top front-facing triangles so cylindrical/hollow
    // parts reliably yield an unobstructed mid-face pick inside viewport.surface.
    let mut face_accum: std::collections::BTreeMap<u32, ([f64; 3], f64)> =
        std::collections::BTreeMap::new();
    let mut tri_candidates: Vec<(f64, [f64; 3])> = Vec::new();
    for (ti, tri) in body.mesh.welded_triangles.iter().enumerate() {
        let p0 = body.mesh.welded_positions[tri[0]];
        let p1 = body.mesh.welded_positions[tri[1]];
        let p2 = body.mesh.welded_positions[tri[2]];
        let c = [
            (p0[0] + p1[0] + p2[0]) / 3.0,
            (p0[1] + p1[1] + p2[1]) / 3.0,
            (p0[2] + p1[2] + p2[2]) / 3.0,
        ];
        let e1 = sub3(p1, p0);
        let e2 = sub3(p2, p0);
        let cr = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let cr_len = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
        if cr_len <= 1e-9 {
            continue;
        }
        let area = 0.5 * cr_len;
        let tri_n = [cr[0] / cr_len, cr[1] / cr_len, cr[2] / cr_len];
        let to_eye = sub3(cam.eye, c);
        let eye_d = (to_eye[0] * to_eye[0] + to_eye[1] * to_eye[1] + to_eye[2] * to_eye[2])
            .sqrt()
            .max(1e-9);
        let cos_view = dot3(tri_n, to_eye) / eye_d;
        if cos_view <= 0.15 {
            continue;
        }
        let w = area * cos_view;
        let fid_idx = body.mesh.triangle_faces.get(ti).map_or(0, |f| f.index());
        let entry = face_accum.entry(fid_idx).or_insert(([0.0; 3], 0.0));
        entry.0[0] += c[0] * w;
        entry.0[1] += c[1] * w;
        entry.0[2] += c[2] * w;
        entry.1 += w;
        tri_candidates.push((w, c));
    }
    tri_candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut world_candidates: Vec<[f64; 3]> = Vec::with_capacity(32);
    let mut face_pts: Vec<(f64, [f64; 3])> = face_accum
        .into_values()
        .filter_map(|(sum, w)| (w > 1e-9).then_some((w, [sum[0] / w, sum[1] / w, sum[2] / w])))
        .collect();
    face_pts.sort_by(|a, b| b.0.total_cmp(&a.0));
    world_candidates.extend(face_pts.into_iter().map(|(_, pt)| pt));
    world_candidates.push(body_centroid);
    world_candidates.extend(tri_candidates.into_iter().take(24).map(|(_, pt)| pt));

    let mut best: Option<(f64, MateViewportPick)> = None;
    for pt in world_candidates {
        let Some(proj) = cam.project_point(pt, lw, lh) else {
            continue;
        };
        if !proj[0].is_finite()
            || !proj[1].is_finite()
            || proj[0] < 10.0
            || proj[1] < 10.0
            || proj[0] > (lw as f32) - 10.0
            || proj[1] > (lh as f32) - 10.0
        {
            continue;
        }
        if calibr::view::hit_test_viewcube_region(&cam, lw, lh, proj[0], proj[1], 1.0).is_some() {
            continue;
        }
        let vp_x = f64::from(proj[0]);
        let vp_y = f64::from(proj[1]);
        let (origin, dir) = ray_for_pixel_with(&cam, (lw, lh), vp_x, vp_y);
        let hits = bvh.pick_ray(origin, dir, edge_tol, vert_tol);
        let Some(first) = hits.first().copied() else {
            continue;
        };
        if first.body_id != target_bid {
            continue;
        }
        if !hits
            .iter()
            .any(|h| h.body_id == target_bid && matches!(h.entity, PickEntity::Face(_)))
        {
            continue;
        }
        let is_face_first = matches!(first.entity, PickEntity::Face(_));
        let view_align = {
            let te = sub3(cam.eye, first.point);
            let td = (te[0] * te[0] + te[1] * te[1] + te[2] * te[2])
                .sqrt()
                .max(1e-9);
            (dot3(first.normal, te) / td).max(0.0)
        };
        let center_penalty = center_proj.map_or(0.0, |cp| {
            let dx = f64::from(proj[0] - cp[0]);
            let dy = f64::from(proj[1] - cp[1]);
            (dx * dx + dy * dy).sqrt() / f64::from(lw.max(lh).max(1))
        });
        let score = if is_face_first { 10.0 } else { 0.0 } + view_align - 0.8 * center_penalty;
        if best.as_ref().is_none_or(|(best_s, _)| score > *best_s) {
            let phys_pos = [vx + proj[0] * s, vy + proj[1] * s];
            let logical_pos = [phys_pos[0] / s, phys_pos[1] / s];
            best = Some((
                score,
                MateViewportPick {
                    body_id: target_bid,
                    phys_pos,
                    logical_pos,
                    vp_local: [vp_x, vp_y],
                },
            ));
        }
    }

    best.map(|(_, pick)| pick).ok_or_else(|| {
        format!(
            "mate target body {} (`{body_ref}`) is not pickable inside viewport.surface",
            target_bid.0
        )
    })
}

pub(super) fn verify_mate_body_picked(
    state: &StudioState,
    target: PartCollectorTarget,
    expected_bid: BodyId,
) -> Result<(), String> {
    let InspectorPanel::ToolSetup(ref setup) = state.inspector else {
        return Err("expected ToolSetup AssemblyMate after viewport pick".to_owned());
    };
    let (picked_id, has_anchor) = match target {
        PartCollectorTarget::MateFrameA => (setup.mate_body_a, setup.mate_anchor_a.is_some()),
        PartCollectorTarget::MateFrameB => (setup.mate_body_b, setup.mate_anchor_b.is_some()),
        _ => return Err("unexpected PartCollectorTarget for mate body verify".to_owned()),
    };
    if picked_id != Some(expected_bid.0) || !has_anchor {
        return Err(format!(
            "3D viewport pick failed to populate body {} on {:?} (got picked={picked_id:?}, has_anchor={has_anchor})",
            expected_bid.0, target
        ));
    }
    if state.active_part_collector.is_some() {
        return Err("active_part_collector must disarm after 3D viewport mate pick".to_owned());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn perform_mate_body_viewport_pick(
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    logical_w: u32,
    logical_h: u32,
    scale: f32,
    collector_id: &'static str,
    target: PartCollectorTarget,
    body_ref: &str,
) -> Result<[f32; 2], String> {
    let _ = renderer.render_frame(state, false, None)?;
    let _ = renderer.ui_click_id(collector_id, state)?;
    let pick =
        resolve_mate_body_viewport_pick(renderer, state, logical_w, logical_h, scale, body_ref)?;
    let clicked = renderer.ui_click_at_logical(pick.logical_pos[0], pick.logical_pos[1], state)?;
    verify_mate_body_picked(state, target, pick.body_id)?;
    Ok(clicked)
}

#[cfg(any(test, feature = "video-export"))]
#[allow(clippy::too_many_arguments)]
fn glide_and_click_pos<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &StudioState,
    metrics: &LayoutMetrics,
    scale: f32,
    sched: StepSchedule,
    cur_ptr: &mut Option<[f32; 2]>,
    remaining: &mut u64,
    spent_ticks: &mut u64,
    end_pos: [f32; 2],
    glide_ms: u64,
    click_ms: u64,
    mut on_frame: F,
) -> Result<(), String>
where
    F: FnMut(&[u8], u64, &StudioState, SyntheticPointer) -> Result<(), String>,
{
    if sched.is_instant_tempo() {
        *cur_ptr = Some(end_pos);
        return Ok(());
    }
    let start = cur_ptr.unwrap_or_else(|| viewport_center_physical(metrics, scale));
    let dist_logical = (end_pos[0] - start[0]).hypot(end_pos[1] - start[1]) / scale.max(0.5);
    let raw_glide = effective_glide_ticks(sched, glide_ms, dist_logical).min(*remaining);
    let (travel, settle) =
        split_glide_travel_and_settle_ticks_with_tempo(raw_glide, sched.frame_ticks, sched.tempo);
    let s = emit_glide_frames(
        renderer,
        state,
        start,
        end_pos,
        travel,
        settle,
        sched.frame_ticks,
        |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
    )?;
    *spent_ticks = spent_ticks.saturating_add(s);
    *remaining = remaining.saturating_sub(s);
    *cur_ptr = Some(end_pos);

    if click_ms > 0 {
        let click_ticks = sched.scale_ticks(click_ms).min(*remaining);
        let c = emit_click_frames(
            renderer,
            state,
            end_pos,
            click_ticks,
            sched.frame_ticks,
            |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
        )?;
        *spent_ticks = spent_ticks.saturating_add(c);
        *remaining = remaining.saturating_sub(c);
    }
    Ok(())
}

#[cfg(any(test, feature = "video-export"))]
#[allow(clippy::too_many_arguments)]
fn emit_hold_frames<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &StudioState,
    ptr_pos: Option<[f32; 2]>,
    hold_ticks: u64,
    frame_ticks: u64,
    remaining: &mut u64,
    spent_ticks: &mut u64,
    mut on_frame: F,
) -> Result<(), String>
where
    F: FnMut(&[u8], u64, &StudioState, SyntheticPointer) -> Result<(), String>,
{
    let hold_budget = hold_ticks.min(*remaining);
    if hold_budget < MIN_TICK_UNIT {
        return Ok(());
    }
    let frames = split_beat_frame_ticks(hold_budget, frame_ticks);
    let ptr = ptr_pos.map_or(
        SyntheticPointer {
            x: -100.0,
            y: -100.0,
            click_progress: None,
        },
        |p| SyntheticPointer {
            x: p[0],
            y: p[1],
            click_progress: None,
        },
    );
    let send_ptr = ptr_pos.map(|_| ptr);
    for fticks in frames {
        let rgba = renderer.render_frame(state, false, send_ptr)?;
        on_frame(rgba, fticks, state, ptr)?;
        *spent_ticks = spent_ticks.saturating_add(fticks);
        *remaining = remaining.saturating_sub(fticks);
    }
    Ok(())
}

#[cfg(any(test, feature = "video-export"))]
fn select_sim_browser_node_for_choreography(
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    selection: SimBrowserSelection,
) -> Result<(), String> {
    state.sim_setup.selected_node = selection;
    state.sim_setup.active_tab = if matches!(selection, SimBrowserSelection::Results) {
        SimSetupTab::Results
    } else {
        SimSetupTab::Setup
    };
    state.inspector = InspectorPanel::SimSetup;
    match selection {
        SimBrowserSelection::Material(_) => {
            let first_bid = state
                .bodies
                .iter()
                .find(|b| !b.is_open_surface && !state.hole_bodies.contains(&b.id))
                .map(|b| calibr::model::BodyId(b.id))
                .or_else(|| state.scene.bodies.keys().next().copied())
                .unwrap_or(calibr::model::BodyId(1));
            state.sim_setup.materials_section_open = true;
            state.sim_setup.expanded_material_body = Some(first_bid);
            state.sim_setup.expanded_support_id = None;
            state.sim_setup.expanded_load_id = None;
        }
        SimBrowserSelection::Support(idx) => {
            state.sim_setup.active_support_idx = idx;
            state.sim_setup.supports_section_open = true;
            state.sim_setup.expanded_support_id =
                Some(state.sim_setup.supports.get(idx).map_or(1, |s| s.id));
            state.sim_setup.expanded_load_id = None;
            state.sim_setup.expanded_material_body = None;
        }
        SimBrowserSelection::Load(idx) => {
            state.sim_setup.active_load_idx = idx;
            state.sim_setup.loads_section_open = true;
            state.sim_setup.expanded_load_id =
                Some(state.sim_setup.loads.get(idx).map_or(1, |l| l.id));
            state.sim_setup.expanded_support_id = None;
            state.sim_setup.expanded_material_body = None;
        }
        _ => {
            state.sim_setup.expanded_material_body = None;
            state.sim_setup.expanded_support_id = None;
            state.sim_setup.expanded_load_id = None;
        }
    }
    let _ = renderer.render_frame(state, false, None)?;
    Ok(())
}

#[cfg(any(test, feature = "video-export"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_dropdown_select_choreography<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    logical_w: u32,
    logical_h: u32,
    scale: f32,
    sched: StepSchedule,
    trigger_id: &str,
    option_id: &str,
    initial_pointer: Option<[f32; 2]>,
    mut on_frame: F,
) -> Result<DragChoreographyOutcome, String>
where
    F: FnMut(&[u8], u64, &StudioState, SyntheticPointer) -> Result<(), String>,
{
    if sched.is_instant_tempo() {
        if trigger_id == "sim.element_order" {
            select_sim_browser_node_for_choreography(
                renderer,
                state,
                SimBrowserSelection::GlobalMesh,
            )?;
        }
        state.open_popover_id = None;
        if trigger_id == "sim.browser.mesh.more" && option_id == "sim.mesh" {
            state.sim_setup.selected_node = SimBrowserSelection::GlobalMesh;
            state.sim_setup.active_tab = SimSetupTab::Setup;
            state.inspector = InspectorPanel::SimSetup;
        }
        return Ok(DragChoreographyOutcome {
            spent_ticks: 0,
            end_pointer: initial_pointer,
        });
    }
    let (phys_w, phys_h) = renderer.physical_dimensions();
    let max_motion_ticks = sched
        .total_ticks
        .saturating_sub(sched.frame_ticks.min(sched.total_ticks));
    let mut remaining = max_motion_ticks;
    let mut spent_ticks = 0u64;
    let metrics = compute_layout(state, logical_w, logical_h);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let mut cur_ptr = initial_pointer;

    if trigger_id == "sim.element_order" {
        select_sim_browser_node_for_choreography(renderer, state, SimBrowserSelection::GlobalMesh)?;
    }

    if let Some(trigger_pos) =
        resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, trigger_id)
    {
        glide_and_click_pos(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut remaining,
            &mut spent_ticks,
            trigger_pos,
            380,
            240,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    }

    state.open_popover_id = Some(trigger_id.to_owned());
    let _ = renderer.render_frame(state, false, None)?;
    let option_reserve_ticks = sched.scale_ticks(900);
    let open_hold_ticks = remaining
        .saturating_sub(option_reserve_ticks)
        .min(sched.scale_ticks(950));
    if open_hold_ticks > 0 {
        emit_hold_frames(
            renderer,
            state,
            cur_ptr,
            open_hold_ticks,
            sched.frame_ticks,
            &mut remaining,
            &mut spent_ticks,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    }

    if let Some(opt_pos) =
        resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, option_id)
    {
        glide_and_click_pos(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut remaining,
            &mut spent_ticks,
            opt_pos,
            400,
            300,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    }

    state.open_popover_id = None;
    if trigger_id == "sim.browser.mesh.more" && option_id == "sim.mesh" {
        state.sim_setup.selected_node = SimBrowserSelection::GlobalMesh;
        state.sim_setup.active_tab = SimSetupTab::Setup;
        state.inspector = InspectorPanel::SimSetup;
    }
    Ok(DragChoreographyOutcome {
        spent_ticks,
        end_pointer: cur_ptr,
    })
}

#[cfg(any(test, feature = "video-export"))]
fn material_search_query(slug: &str, display_name: &str) -> String {
    display_name
        .split(|c: char| c.is_whitespace() || c == '-')
        .find(|tok| tok.len() >= 3 && tok.chars().any(|c| c.is_ascii_digit()))
        .map_or_else(|| slug.to_owned(), str::to_owned)
}

#[cfg(any(test, feature = "video-export"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_material_library_choreography<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    logical_w: u32,
    logical_h: u32,
    scale: f32,
    sched: StepSchedule,
    slug: &str,
    initial_pointer: Option<[f32; 2]>,
    mut on_frame: F,
) -> Result<DragChoreographyOutcome, String>
where
    F: FnMut(&[u8], u64, &StudioState, SyntheticPointer) -> Result<(), String>,
{
    if sched.is_instant_tempo() {
        return Ok(DragChoreographyOutcome {
            spent_ticks: 0,
            end_pointer: initial_pointer,
        });
    }
    let (phys_w, phys_h) = renderer.physical_dimensions();
    let max_motion_ticks = sched
        .total_ticks
        .saturating_sub(sched.frame_ticks.min(sched.total_ticks));
    let mut remaining = max_motion_ticks;
    let mut spent_ticks = 0u64;
    let metrics = compute_layout(state, logical_w, logical_h);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let mut cur_ptr = initial_pointer;

    select_sim_browser_node_for_choreography(renderer, state, SimBrowserSelection::Material(0))?;

    if let Some(trigger_pos) =
        resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, "sim.material")
    {
        glide_and_click_pos(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut remaining,
            &mut spent_ticks,
            trigger_pos,
            420,
            280,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    }

    state.open_popover_id = None;
    state.material_library_modal.open = true;
    state.material_library_modal.category = "all".to_owned();
    state.material_library_modal.search.clear();
    state.material_library_modal.preview_slug = state.sim_setup.material_id.clone();
    let _ = renderer.render_frame(state, false, None)?;
    emit_hold_frames(
        renderer,
        state,
        cur_ptr,
        sched.scale_ticks(400),
        sched.frame_ticks,
        &mut remaining,
        &mut spent_ticks,
        |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
    )?;

    let mat_id = format!("sim.mat.{slug}");
    let apply_rect = renderer.element_rect_physical("sim.material.apply");
    let mut mat_pos = resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, &mat_id)
        .filter(|pos| apply_rect.is_none_or(|ar| pos[1] < ar[1]));
    let entry = SimSetupState::material_catalog()
        .into_iter()
        .find(|e| e.slug == slug);
    let apply_reserve_ticks = sched.scale_ticks(750);
    let select_reserve_ticks = sched.scale_ticks(950);

    if let Some(ref cat_entry) = entry
        && cat_entry.category_group != "all"
        && (mat_pos.is_none()
            || remaining > apply_reserve_ticks + select_reserve_ticks + sched.scale_ticks(750))
    {
        let cat_id = format!("sim.material.cat.{}", cat_entry.category_group);
        if let Some(cat_pos) =
            resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, &cat_id)
        {
            glide_and_click_pos(
                renderer,
                state,
                &metrics,
                scale,
                sched,
                &mut cur_ptr,
                &mut remaining,
                &mut spent_ticks,
                cat_pos,
                280,
                160,
                |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
            )?;
        }
        state.material_library_modal.category = cat_entry.category_group.to_owned();
        let _ = renderer.render_frame(state, false, None)?;
        emit_hold_frames(
            renderer,
            state,
            cur_ptr,
            sched.scale_ticks(240),
            sched.frame_ticks,
            &mut remaining,
            &mut spent_ticks,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
        mat_pos = resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, &mat_id)
            .filter(|pos| apply_rect.is_none_or(|ar| pos[1] < ar[1]));
    }

    if mat_pos.is_none()
        || remaining > apply_reserve_ticks + select_reserve_ticks + sched.scale_ticks(850)
    {
        let query = entry
            .as_ref()
            .map_or_else(|| slug.to_owned(), |e| material_search_query(slug, &e.name));
        if let Some(search_pos) = resolve_step_pointer_pos(
            renderer,
            state,
            phys_w,
            phys_h,
            scale,
            "sim.material.search",
        ) {
            glide_and_click_pos(
                renderer,
                state,
                &metrics,
                scale,
                sched,
                &mut cur_ptr,
                &mut remaining,
                &mut spent_ticks,
                search_pos,
                280,
                160,
                |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
            )?;
        }
        state.text_input_focused = true;
        for ch in query.chars() {
            state.material_library_modal.search.push(ch);
            let _ = renderer.render_frame(state, false, None)?;
            emit_hold_frames(
                renderer,
                state,
                cur_ptr,
                sched.scale_ticks(65),
                sched.frame_ticks,
                &mut remaining,
                &mut spent_ticks,
                |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
            )?;
        }
        emit_hold_frames(
            renderer,
            state,
            cur_ptr,
            sched.scale_ticks(250),
            sched.frame_ticks,
            &mut remaining,
            &mut spent_ticks,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
        mat_pos = resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, &mat_id)
            .filter(|pos| apply_rect.is_none_or(|ar| pos[1] < ar[1]));
    }

    if mat_pos.is_none() {
        state.material_library_modal.search = slug.to_owned();
        let _ = renderer.render_frame(state, false, None)?;
        mat_pos = resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, &mat_id);
    }

    if let Some(pos) = mat_pos {
        glide_and_click_pos(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut remaining,
            &mut spent_ticks,
            pos,
            300,
            180,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    }

    state.text_input_focused = false;
    state.material_library_modal.preview_slug = slug.to_owned();
    let _ = renderer.render_frame(state, false, None)?;
    emit_hold_frames(
        renderer,
        state,
        cur_ptr,
        sched.scale_ticks(500),
        sched.frame_ticks,
        &mut remaining,
        &mut spent_ticks,
        |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
    )?;

    if let Some(apply_pos) =
        resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, "sim.material.apply")
    {
        glide_and_click_pos(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut remaining,
            &mut spent_ticks,
            apply_pos,
            320,
            220,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    }

    state.material_library_modal.open = false;
    state.text_input_focused = false;
    Ok(DragChoreographyOutcome {
        spent_ticks,
        end_pointer: cur_ptr,
    })
}

#[cfg(any(test, feature = "video-export"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_sketch_start_choreography<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    logical_w: u32,
    logical_h: u32,
    scale: f32,
    sched: StepSchedule,
    plane: &str,
    offset_mm: Option<f64>,
    initial_pointer: Option<[f32; 2]>,
    mut on_frame: F,
) -> Result<DragChoreographyOutcome, String>
where
    F: FnMut(&[u8], u64, &StudioState, SyntheticPointer) -> Result<(), String>,
{
    if sched.is_instant_tempo() {
        return Ok(DragChoreographyOutcome {
            spent_ticks: 0,
            end_pointer: initial_pointer,
        });
    }
    let (phys_w, phys_h) = renderer.physical_dimensions();
    let max_motion_ticks = sched
        .total_ticks
        .saturating_sub(sched.frame_ticks.min(sched.total_ticks));
    let mut remaining = max_motion_ticks;
    let mut spent_ticks = 0u64;
    let mut metrics = compute_layout(state, logical_w, logical_h);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let mut cur_ptr = initial_pointer;

    if !state.pending_sketch_plane_pick {
        if let Some(create_pos) =
            resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, "tool.create-sketch")
        {
            glide_and_click_pos(
                renderer,
                state,
                &metrics,
                scale,
                sched,
                &mut cur_ptr,
                &mut remaining,
                &mut spent_ticks,
                create_pos,
                350,
                180,
                |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
            )?;
        }
        state.enter_sketch_session();
        metrics = compute_layout(state, logical_w, logical_h);
        state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
        let _ = renderer.render_frame(state, false, None)?;
        let triad_hold_ms = if offset_mm.is_some_and(|o| o.abs() > 1e-6) {
            450
        } else {
            750
        };
        emit_hold_frames(
            renderer,
            state,
            cur_ptr,
            sched.scale_ticks(triad_hold_ms),
            sched.frame_ticks,
            &mut remaining,
            &mut spent_ticks,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    }

    if let Some(offset) = offset_mm
        && offset.abs() > 1e-6
    {
        if let Some(off_pos) = resolve_step_pointer_pos(
            renderer,
            state,
            phys_w,
            phys_h,
            scale,
            "sketch.pick_plane.offset",
        ) {
            glide_and_click_pos(
                renderer,
                state,
                &metrics,
                scale,
                sched,
                &mut cur_ptr,
                &mut remaining,
                &mut spent_ticks,
                off_pos,
                300,
                180,
                |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
            )?;
        }
        state.focused_semantic_id = Some("sketch.pick_plane.offset".to_owned());
        state.sketch_plane_offset_mm = offset;
        state.bump_sketch_revision();
        let _ = renderer.render_frame(state, false, None)?;
        emit_hold_frames(
            renderer,
            state,
            cur_ptr,
            sched.scale_ticks(400),
            sched.frame_ticks,
            &mut remaining,
            &mut spent_ticks,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
        state.focused_semantic_id = None;
    }

    let plane_id = format!("sketch.pick_plane.{}", plane.trim().to_ascii_lowercase());
    if let Some(plane_pos) =
        resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, &plane_id)
    {
        glide_and_click_pos(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut remaining,
            &mut spent_ticks,
            plane_pos,
            400,
            0,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
        emit_hold_frames(
            renderer,
            state,
            Some(plane_pos),
            sched.scale_ticks(240),
            sched.frame_ticks,
            &mut remaining,
            &mut spent_ticks,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
        let click_ticks = sched.scale_ticks(600).min(remaining);
        let c = emit_click_frames(
            renderer,
            state,
            plane_pos,
            click_ticks,
            sched.frame_ticks,
            |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
        )?;
        spent_ticks = spent_ticks.saturating_add(c);
    }

    Ok(DragChoreographyOutcome {
        spent_ticks,
        end_pointer: cur_ptr,
    })
}

#[cfg(any(test, feature = "video-export"))]
#[allow(clippy::too_many_arguments)]
fn glide_and_click_capped<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &StudioState,
    metrics: &LayoutMetrics,
    scale: f32,
    sched: StepSchedule,
    cur_ptr: &mut Option<[f32; 2]>,
    remaining: &mut u64,
    spent_ticks: &mut u64,
    end_pos: [f32; 2],
    max_glide_ms: u64,
    max_click_ms: u64,
    mut on_frame: F,
) -> Result<(), String>
where
    F: FnMut(&[u8], u64, &StudioState, SyntheticPointer) -> Result<(), String>,
{
    if sched.is_instant_tempo() {
        *cur_ptr = Some(end_pos);
        return Ok(());
    }
    let start = cur_ptr.unwrap_or_else(|| viewport_center_physical(metrics, scale));
    let raw_glide = sched.scale_ticks(max_glide_ms).min(*remaining);
    let (travel, settle) =
        split_glide_travel_and_settle_ticks_with_tempo(raw_glide, sched.frame_ticks, sched.tempo);
    let s = emit_glide_frames(
        renderer,
        state,
        start,
        end_pos,
        travel,
        settle,
        sched.frame_ticks,
        |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
    )?;
    *spent_ticks = spent_ticks.saturating_add(s);
    *remaining = remaining.saturating_sub(s);
    *cur_ptr = Some(end_pos);

    if max_click_ms > 0 {
        let click_ticks = sched.scale_ticks(max_click_ms).min(*remaining);
        let c = emit_click_frames(
            renderer,
            state,
            end_pos,
            click_ticks,
            sched.frame_ticks,
            |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
        )?;
        *spent_ticks = spent_ticks.saturating_add(c);
        *remaining = remaining.saturating_sub(c);
    }
    Ok(())
}

pub(super) fn format_optimize_prompt(
    min_fos: Option<f64>,
    max_disp_mm: Option<f64>,
    max_mass_g: Option<f64>,
    target_param: Option<&str>,
) -> String {
    let mut goals = Vec::new();
    if let Some(fos) = min_fos {
        goals.push(format!("Min FOS >= {fos:.1}"));
    }
    if let Some(disp) = max_disp_mm {
        goals.push(format!("Max disp <= {disp:.2} mm"));
    }
    if let Some(mass) = max_mass_g {
        goals.push(format!("Max mass <= {mass:.0} g"));
    }
    if goals.is_empty() {
        goals.push("Min FOS >= 2.5".to_owned());
    }
    let goal_str = goals.join(", ");
    match target_param.map(str::trim).filter(|s| !s.is_empty()) {
        Some(param) => format!("Optimize {param} for {goal_str}"),
        None => format!("Optimize for {goal_str}"),
    }
}

pub(super) fn stage_assistant_optimize_prompt(
    state: &mut StudioState,
    min_fos: Option<f64>,
    max_disp_mm: Option<f64>,
    max_mass_g: Option<f64>,
    target_param: Option<&str>,
) {
    let prompt = format_optimize_prompt(min_fos, max_disp_mm, max_mass_g, target_param);
    state.copilot.open = true;
    state.copilot.active_tab = CopilotTab::Chat;
    state.copilot.mention_picker_open = false;
    state.record_copilot_user_prompt(&prompt);
}

#[cfg(feature = "video-export")]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_assistant_optimize_choreography<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    logical_w: u32,
    logical_h: u32,
    scale: f32,
    sched: StepSchedule,
    min_fos: Option<f64>,
    max_disp_mm: Option<f64>,
    max_mass_g: Option<f64>,
    target_param: Option<&str>,
    initial_pointer: Option<[f32; 2]>,
    mut on_frame: F,
) -> Result<DragChoreographyOutcome, String>
where
    F: FnMut(&[u8], u64, &StudioState, SyntheticPointer) -> Result<(), String>,
{
    if sched.is_instant_tempo() {
        stage_assistant_optimize_prompt(state, min_fos, max_disp_mm, max_mass_g, target_param);
        return Ok(DragChoreographyOutcome {
            spent_ticks: 0,
            end_pointer: initial_pointer,
        });
    }
    let (phys_w, phys_h) = renderer.physical_dimensions();
    let max_motion_ticks = sched
        .total_ticks
        .saturating_sub(sched.frame_ticks.min(sched.total_ticks));
    let mut remaining = max_motion_ticks;
    let mut spent_ticks = 0u64;
    let metrics = compute_layout(state, logical_w, logical_h);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let mut cur_ptr = initial_pointer;

    let prompt = format_optimize_prompt(min_fos, max_disp_mm, max_mass_g, target_param);
    state.copilot.open = true;
    state.copilot.active_tab = CopilotTab::Chat;
    state.copilot.prompt_input.clear();
    state.copilot.mention_picker_open = false;
    let _ = renderer.render_frame(state, false, None)?;

    let send_reserve_ticks = sched.scale_ticks(900);
    if let Some(input_pos) =
        resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, "assistant.input")
    {
        let mut click_budget = remaining.saturating_sub(send_reserve_ticks);
        let mut click_spent = 0u64;
        glide_and_click_capped(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut click_budget,
            &mut click_spent,
            input_pos,
            340,
            160,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
        spent_ticks = spent_ticks.saturating_add(click_spent);
        remaining = remaining.saturating_sub(click_spent);
    }

    state.focused_semantic_id = Some("assistant.input".to_owned());
    state.text_input_focused = true;
    let typing_budget_ticks = remaining.saturating_sub(send_reserve_ticks);
    let chars: Vec<char> = prompt.chars().collect();
    if !chars.is_empty() && typing_budget_ticks >= sched.frame_ticks {
        let max_chunks = (typing_budget_ticks / sched.frame_ticks).max(1) as usize;
        let per_chunk = chars.len().div_ceil(max_chunks).max(1);
        let chunks: Vec<&[char]> = chars.chunks(per_chunk).collect();
        let min_step_ticks = sched.scale_ticks(16).max(MIN_TICK_UNIT);
        let max_step_ticks = sched.scale_ticks(48).max(min_step_ticks);
        let per_step_ticks = (typing_budget_ticks / (chunks.len() as u64).max(1))
            .clamp(min_step_ticks, max_step_ticks);
        for chunk in chunks {
            for &ch in chunk {
                state.copilot.prompt_input.push(ch);
            }
            let _ = renderer.render_frame(state, false, None)?;
            emit_hold_frames(
                renderer,
                state,
                cur_ptr,
                per_step_ticks,
                sched.frame_ticks,
                &mut remaining,
                &mut spent_ticks,
                |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
            )?;
        }
        emit_hold_frames(
            renderer,
            state,
            cur_ptr,
            sched.scale_ticks(180),
            sched.frame_ticks,
            &mut remaining,
            &mut spent_ticks,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    } else {
        state.copilot.prompt_input = prompt.clone();
    }

    state.text_input_focused = false;
    state.focused_semantic_id = None;

    if let Some(send_pos) =
        resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, "assistant.send")
    {
        glide_and_click_pos(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut remaining,
            &mut spent_ticks,
            send_pos,
            320,
            240,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    }

    state.record_copilot_user_prompt(&prompt);
    Ok(DragChoreographyOutcome {
        spent_ticks,
        end_pointer: cur_ptr,
    })
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_sim_face_pick_choreography<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    logical_w: u32,
    logical_h: u32,
    scale: f32,
    sched: StepSchedule,
    collector_id: &str,
    target_kind: SimCollectorTarget,
    face_set: &str,
    initial_pointer: Option<[f32; 2]>,
    on_frame: F,
) -> Result<DragChoreographyOutcome, String>
where
    F: FnMut(&[u8], u64, &StudioState, SyntheticPointer) -> Result<(), String>,
{
    run_sim_face_pick_choreography_with_budget(
        renderer,
        state,
        logical_w,
        logical_h,
        scale,
        sched,
        0,
        collector_id,
        target_kind,
        face_set,
        initial_pointer,
        on_frame,
    )
}

#[cfg(any(test, feature = "video-export"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_sim_face_pick_choreography_with_budget<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    logical_w: u32,
    logical_h: u32,
    scale: f32,
    sched: StepSchedule,
    already_spent_ticks: u64,
    collector_id: &str,
    target_kind: SimCollectorTarget,
    face_set: &str,
    initial_pointer: Option<[f32; 2]>,
    mut on_frame: F,
) -> Result<DragChoreographyOutcome, String>
where
    F: FnMut(&[u8], u64, &StudioState, SyntheticPointer) -> Result<(), String>,
{
    if sched.is_instant_tempo() {
        return Ok(DragChoreographyOutcome {
            spent_ticks: 0,
            end_pointer: initial_pointer,
        });
    }
    let (phys_w, phys_h) = renderer.physical_dimensions();
    let max_motion_ticks = sched
        .total_ticks
        .saturating_sub(already_spent_ticks)
        .saturating_sub(sched.frame_ticks.min(sched.total_ticks));
    let mut remaining = max_motion_ticks;
    let mut spent_ticks = 0u64;
    let metrics = compute_layout(state, logical_w, logical_h);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let mut cur_ptr = initial_pointer;

    let _ = renderer.render_frame(state, false, None)?;
    let collector_and_pick_reserve = sched.scale_ticks(2_000);
    let plus_spec = match target_kind {
        SimCollectorTarget::Fixed if state.sim_setup.supports.is_empty() => {
            Some(("sim.browser.supports.add", "sim.browser.supports.add.fixed"))
        }
        SimCollectorTarget::Load if state.sim_setup.loads.is_empty() => Some((
            "sim.browser.loads.add",
            "sim.browser.loads.add.distributed_force",
        )),
        _ => None,
    };
    if let Some((add_btn_id, opt_id)) = plus_spec {
        let mut phase_rem = remaining.saturating_sub(collector_and_pick_reserve);
        let mut phase_spent = 0u64;
        if phase_rem >= sched.scale_ticks(300).max(MIN_TICK_UNIT)
            && let Some(add_pos) =
                resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, add_btn_id)
        {
            glide_and_click_capped(
                renderer,
                state,
                &metrics,
                scale,
                sched,
                &mut cur_ptr,
                &mut phase_rem,
                &mut phase_spent,
                add_pos,
                260,
                160,
                |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
            )?;
            state.open_popover_id = Some(add_btn_id.to_owned());
            let _ = renderer.render_frame(state, false, None)?;
            emit_hold_frames(
                renderer,
                state,
                cur_ptr,
                sched.scale_ticks(120),
                sched.frame_ticks,
                &mut phase_rem,
                &mut phase_spent,
                |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
            )?;
            if let Some(opt_pos) =
                resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, opt_id)
            {
                glide_and_click_capped(
                    renderer,
                    state,
                    &metrics,
                    scale,
                    sched,
                    &mut cur_ptr,
                    &mut phase_rem,
                    &mut phase_spent,
                    opt_pos,
                    240,
                    160,
                    |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
                )?;
            }
            state.open_popover_id = None;
            spent_ticks = spent_ticks.saturating_add(phase_spent);
            remaining = remaining.saturating_sub(phase_spent);
        }
    }

    match target_kind {
        SimCollectorTarget::Fixed if state.sim_setup.supports.is_empty() => {
            let id = state.sim_setup.next_support_id();
            state.sim_setup.supports.push(SimSupportItem {
                id,
                name: format!("Fixed {id}"),
                kind: SimSupportKind::Fixed,
                ..SimSupportItem::default()
            });
            state.sim_setup.active_support_idx = 0;
            state.sim_setup.sync_items_to_legacy();
        }
        SimCollectorTarget::Load if state.sim_setup.loads.is_empty() => {
            let id = state.sim_setup.next_load_id();
            state.sim_setup.loads.push(SimLoadItem {
                id,
                name: format!("Distributed Force {id}"),
                kind: SimLoadKind::DistributedForce,
                ..SimLoadItem::default()
            });
            state.sim_setup.active_load_idx = 0;
            state.sim_setup.sync_items_to_legacy();
        }
        _ => {}
    }

    let desired_selection = match target_kind {
        SimCollectorTarget::Fixed => SimBrowserSelection::Support(0),
        SimCollectorTarget::Load => SimBrowserSelection::Load(0),
        _ => SimBrowserSelection::StudySettings,
    };
    select_sim_browser_node_for_choreography(renderer, state, desired_selection)?;

    if let Some(collector_pos) =
        resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, collector_id)
    {
        let mut col_rem = remaining
            .saturating_sub(sched.scale_ticks(1_100))
            .min(remaining);
        let mut col_spent = 0u64;
        glide_and_click_capped(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut col_rem,
            &mut col_spent,
            collector_pos,
            340,
            220,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
        spent_ticks = spent_ticks.saturating_add(col_spent);
        remaining = remaining.saturating_sub(col_spent);
    }

    state.active_sim_collector = Some(target_kind);
    let _ = renderer.render_frame(state, false, None)?;
    emit_hold_frames(
        renderer,
        state,
        cur_ptr,
        sched.scale_ticks(420),
        sched.frame_ticks,
        &mut remaining,
        &mut spent_ticks,
        |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
    )?;

    let world_pt = check_sim_face_pick_front_facing(state, face_set)?;
    if let Some(face_pos) = renderer
        .element_rect_physical("viewport.surface")
        .and_then(|[vx, vy, vw, vh]| {
            let lw = (vw / scale.max(0.5)).round().max(1.0) as u32;
            let lh = (vh / scale.max(0.5)).round().max(1.0) as u32;
            let proj = state.scene.camera.project_point(world_pt, lw, lh)?;
            (proj[0].is_finite() && proj[1].is_finite())
                .then_some([vx + proj[0] * scale, vy + proj[1] * scale])
        })
        .or_else(|| project_world_to_physical(state, &metrics, scale, world_pt))
    {
        let mut face_glide_rem = remaining.saturating_sub(sched.scale_ticks(500));
        let mut face_glide_spent = 0u64;
        glide_and_click_capped(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut face_glide_rem,
            &mut face_glide_spent,
            face_pos,
            380,
            0,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
        spent_ticks = spent_ticks.saturating_add(face_glide_spent);
        remaining = remaining.saturating_sub(face_glide_spent);

        let [vp_x, vp_y] = renderer
            .element_rect_physical("viewport.surface")
            .map_or_else(
                || {
                    [
                        metrics.viewport_rect[0] as f32,
                        metrics.viewport_rect[1] as f32,
                    ]
                },
                |[vx, vy, _, _]| [vx / scale.max(0.5), vy / scale.max(0.5)],
            );
        let vx = (face_pos[0] / scale.max(0.5)) - vp_x;
        let vy = (face_pos[1] / scale.max(0.5)) - vp_y;
        state.hover_at(f64::from(vx), f64::from(vy));
        emit_hold_frames(
            renderer,
            state,
            Some(face_pos),
            sched.scale_ticks(350),
            sched.frame_ticks,
            &mut remaining,
            &mut spent_ticks,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
        let click_ticks = sched.scale_ticks(600).min(remaining);
        let c = emit_click_frames(
            renderer,
            state,
            face_pos,
            click_ticks,
            sched.frame_ticks,
            |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
        )?;
        spent_ticks = spent_ticks.saturating_add(c);
    }

    state.scene.hover = calibr::view::HoverState::default();
    state.bump_scene_revision();
    state.active_sim_collector = None;
    Ok(DragChoreographyOutcome {
        spent_ticks,
        end_pointer: cur_ptr,
    })
}

#[cfg(any(test, feature = "video-export"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_mate_body_pick_choreography<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    logical_w: u32,
    logical_h: u32,
    scale: f32,
    sched: StepSchedule,
    collector_id: &'static str,
    target_kind: PartCollectorTarget,
    body_ref: &str,
    initial_pointer: Option<[f32; 2]>,
    mut on_frame: F,
) -> Result<DragChoreographyOutcome, String>
where
    F: FnMut(&[u8], u64, &StudioState, SyntheticPointer) -> Result<(), String>,
{
    if sched.is_instant_tempo() {
        let clicked = perform_mate_body_viewport_pick(
            renderer,
            state,
            logical_w,
            logical_h,
            scale,
            collector_id,
            target_kind,
            body_ref,
        )?;
        return Ok(DragChoreographyOutcome {
            spent_ticks: 0,
            end_pointer: Some(clicked),
        });
    }

    let (phys_w, phys_h) = renderer.physical_dimensions();
    let max_motion_ticks = sched
        .total_ticks
        .saturating_sub(sched.frame_ticks.min(sched.total_ticks));
    let mut remaining = max_motion_ticks;
    let mut spent_ticks = 0u64;
    let metrics = compute_layout(state, logical_w, logical_h);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let mut cur_ptr = initial_pointer;

    let _ = renderer.render_frame(state, false, None)?;
    if let Some(collector_pos) =
        resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, collector_id)
    {
        let mut col_rem = remaining.saturating_sub(sched.scale_ticks(1_200));
        let mut col_spent = 0u64;
        glide_and_click_capped(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut col_rem,
            &mut col_spent,
            collector_pos,
            340,
            220,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
        spent_ticks = spent_ticks.saturating_add(col_spent);
        remaining = remaining.saturating_sub(col_spent);
    }

    let _ = renderer.ui_click_id(collector_id, state)?;
    let _ = renderer.render_frame(state, false, None)?;
    emit_hold_frames(
        renderer,
        state,
        cur_ptr,
        sched.scale_ticks(380),
        sched.frame_ticks,
        &mut remaining,
        &mut spent_ticks,
        |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
    )?;

    let pick =
        resolve_mate_body_viewport_pick(renderer, state, logical_w, logical_h, scale, body_ref)?;
    let mut vp_glide_rem = remaining.saturating_sub(sched.scale_ticks(550));
    let mut vp_glide_spent = 0u64;
    glide_and_click_capped(
        renderer,
        state,
        &metrics,
        scale,
        sched,
        &mut cur_ptr,
        &mut vp_glide_rem,
        &mut vp_glide_spent,
        pick.phys_pos,
        420,
        0,
        |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
    )?;
    spent_ticks = spent_ticks.saturating_add(vp_glide_spent);
    remaining = remaining.saturating_sub(vp_glide_spent);

    state.hover_at(pick.vp_local[0], pick.vp_local[1]);
    emit_hold_frames(
        renderer,
        state,
        Some(pick.phys_pos),
        sched.scale_ticks(320),
        sched.frame_ticks,
        &mut remaining,
        &mut spent_ticks,
        |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
    )?;

    let click_ticks = sched.scale_ticks(550).min(remaining);
    let c = emit_click_frames(
        renderer,
        state,
        pick.phys_pos,
        click_ticks,
        sched.frame_ticks,
        |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
    )?;
    spent_ticks = spent_ticks.saturating_add(c);

    state.scene.hover = calibr::view::HoverState::default();
    state.bump_scene_revision();
    let clicked = renderer.ui_click_at_logical(pick.logical_pos[0], pick.logical_pos[1], state)?;
    verify_mate_body_picked(state, target_kind, pick.body_id)?;
    let _ = renderer.render_frame(state, false, None)?;
    Ok(DragChoreographyOutcome {
        spent_ticks,
        end_pointer: Some(clicked),
    })
}

#[cfg(any(test, feature = "video-export"))]
pub(super) struct DragChoreographyOutcome {
    pub(super) spent_ticks: u64,
    pub(super) end_pointer: Option<[f32; 2]>,
}

#[cfg(any(test, feature = "video-export"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glide_frames<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &StudioState,
    start_pos: [f32; 2],
    end_pos: [f32; 2],
    travel_ticks: u64,
    settle_ticks: u64,
    frame_ticks: u64,
    mut on_frame: F,
) -> Result<u64, String>
where
    F: FnMut(&[u8], u64, SyntheticPointer) -> Result<(), String>,
{
    let mut spent = 0u64;
    let dx = end_pos[0] - start_pos[0];
    let dy = end_pos[1] - start_pos[1];
    let travel_frames = split_beat_frame_ticks(travel_ticks, frame_ticks);
    let n = travel_frames.len();
    for (fi, &fticks) in travel_frames.iter().enumerate() {
        let t = (fi + 1) as f32 / n as f32;
        let e = ease_out_quint(t);
        let ptr = SyntheticPointer {
            x: start_pos[0] + dx * e,
            y: start_pos[1] + dy * e,
            click_progress: None,
        };
        let rgba = renderer.render_frame(state, true, Some(ptr))?;
        on_frame(rgba, fticks, ptr)?;
        spent = spent.saturating_add(fticks);
    }
    if settle_ticks >= MIN_TICK_UNIT {
        let settle_ptr = SyntheticPointer {
            x: end_pos[0],
            y: end_pos[1],
            click_progress: None,
        };
        let rgba = renderer.render_frame(state, true, Some(settle_ptr))?;
        on_frame(rgba, settle_ticks, settle_ptr)?;
        spent = spent.saturating_add(settle_ticks);
    }
    Ok(spent)
}

#[cfg(any(test, feature = "video-export"))]
pub(super) fn emit_click_frames<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &StudioState,
    click_pos: [f32; 2],
    click_ticks: u64,
    frame_ticks: u64,
    mut on_frame: F,
) -> Result<u64, String>
where
    F: FnMut(&[u8], u64, SyntheticPointer) -> Result<(), String>,
{
    let mut spent = 0u64;
    let click_frames = split_beat_frame_ticks(click_ticks, frame_ticks);
    let n = click_frames.len();
    for (fi, &fticks) in click_frames.iter().enumerate() {
        let t = if n <= 1 {
            0.5
        } else {
            fi as f32 / (n - 1) as f32
        };
        let ptr = SyntheticPointer {
            x: click_pos[0],
            y: click_pos[1],
            click_progress: Some(t),
        };
        let rgba = renderer.render_frame(state, true, Some(ptr))?;
        on_frame(rgba, fticks, ptr)?;
        spent = spent.saturating_add(fticks);
    }
    Ok(spent)
}

#[cfg(any(test, feature = "video-export"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_sketch_rect_drag_choreography<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    logical_w: u32,
    logical_h: u32,
    scale: f32,
    sched: StepSchedule,
    target_semantic_id: Option<&str>,
    min: [f64; 2],
    max: [f64; 2],
    initial_pointer: Option<[f32; 2]>,
    mut on_frame: F,
) -> Result<DragChoreographyOutcome, String>
where
    F: FnMut(&[u8], u64, &StudioState, SyntheticPointer) -> Result<(), String>,
{
    if sched.is_instant_tempo() {
        state.enter_sketch_tool(CadIcon::Rectangle);
        return Ok(DragChoreographyOutcome {
            spent_ticks: 0,
            end_pointer: initial_pointer,
        });
    }
    let (phys_w, phys_h) = renderer.physical_dimensions();
    let max_motion_ticks = sched
        .total_ticks
        .saturating_sub(sched.frame_ticks.min(sched.total_ticks));
    let mut remaining = max_motion_ticks;
    let mut spent_ticks = 0u64;
    let mut metrics = compute_layout(state, logical_w, logical_h);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let mut cur_ptr = initial_pointer;

    // 1. Glide to `tool.rect`, click ripple, and activate the Rectangle sketch tool.
    let rect_btn_id = target_semantic_id.unwrap_or("tool.rect");
    if let Some(btn_pos) =
        resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, rect_btn_id)
    {
        let start = cur_ptr.unwrap_or_else(|| viewport_center_physical(&metrics, scale));
        let dist_logical = (btn_pos[0] - start[0]).hypot(btn_pos[1] - start[1]) / scale.max(0.5);
        let raw_glide = effective_glide_ticks(sched, 400, dist_logical).min(remaining);
        let (travel, settle) = split_glide_travel_and_settle_ticks_with_tempo(
            raw_glide,
            sched.frame_ticks,
            sched.tempo,
        );
        let s = emit_glide_frames(
            renderer,
            state,
            start,
            btn_pos,
            travel,
            settle,
            sched.frame_ticks,
            |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
        )?;
        spent_ticks = spent_ticks.saturating_add(s);
        remaining = remaining.saturating_sub(s);
        cur_ptr = Some(btn_pos);

        let tool_click_ticks = sched.scale_ticks(260).min(remaining);
        let c = emit_click_frames(
            renderer,
            state,
            btn_pos,
            tool_click_ticks,
            sched.frame_ticks,
            |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
        )?;
        spent_ticks = spent_ticks.saturating_add(c);
        remaining = remaining.saturating_sub(c);
    }

    state.enter_sketch_tool(CadIcon::Rectangle);
    metrics = compute_layout(state, logical_w, logical_h);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let _ = renderer.render_frame(state, false, None)?;

    // 2. Glide to p0, pause + click ripple, and set `sketch_draw_anchor`.
    let p0 = project_sketch_uv_to_physical(state, &metrics, scale, min);
    let p1 = project_sketch_uv_to_physical(state, &metrics, scale, max);
    if let Some(p0_pos) = p0 {
        let start = cur_ptr.unwrap_or_else(|| viewport_center_physical(&metrics, scale));
        let dist_logical = (p0_pos[0] - start[0]).hypot(p0_pos[1] - start[1]) / scale.max(0.5);
        let move_budget = sched
            .scale_ticks(360)
            .max(sched.scale_ticks(recommended_glide_ms(dist_logical)))
            .min(remaining);
        let settle_budget = sched
            .scale_ticks(100)
            .min(remaining.saturating_sub(move_budget));
        let s = emit_glide_frames(
            renderer,
            state,
            start,
            p0_pos,
            move_budget,
            settle_budget,
            sched.frame_ticks,
            |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
        )?;
        spent_ticks = spent_ticks.saturating_add(s);
        remaining = remaining.saturating_sub(s);
        cur_ptr = Some(p0_pos);

        let start_click_ticks = sched.scale_ticks(150).min(remaining);
        let c = emit_click_frames(
            renderer,
            state,
            p0_pos,
            start_click_ticks,
            sched.frame_ticks,
            |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
        )?;
        spent_ticks = spent_ticks.saturating_add(c);
        remaining = remaining.saturating_sub(c);
    }

    state.sketch_draw_anchor = Some(min);
    state.sketch_hover_point = Some(min);
    state.bump_sketch_revision();

    // 3. Interpolate rubber-band drag across `0.0..=1.0` (~450 ms, `ease_out_quint`).
    let drag_budget = sched.scale_ticks(450).min(remaining);
    let drag_frames = split_beat_frame_ticks(drag_budget, sched.frame_ticks);
    let start_drag = p0
        .or(cur_ptr)
        .unwrap_or_else(|| viewport_center_physical(&metrics, scale));
    let end_drag = p1.unwrap_or(start_drag);
    let n_drag = drag_frames.len();
    for (fi, &fticks) in drag_frames.iter().enumerate() {
        let t = (fi + 1) as f64 / n_drag as f64;
        let e = ease_out_quint_f64(t);
        state.sketch_hover_point = Some([
            min[0] + (max[0] - min[0]) * e,
            min[1] + (max[1] - min[1]) * e,
        ]);
        state.bump_sketch_revision();
        let e_f32 = e as f32;
        let ptr = SyntheticPointer {
            x: start_drag[0] + (end_drag[0] - start_drag[0]) * e_f32,
            y: start_drag[1] + (end_drag[1] - start_drag[1]) * e_f32,
            click_progress: None,
        };
        let rgba = renderer.render_frame(state, true, Some(ptr))?;
        on_frame(rgba, fticks, state, ptr)?;
        spent_ticks = spent_ticks.saturating_add(fticks);
        remaining = remaining.saturating_sub(fticks);
    }
    cur_ptr = Some(end_drag);

    // 4. Click ripple at p1 and clear preview anchor/hover before `SketchDrawRect` commit.
    if let Some(p1_pos) = p1 {
        let end_click_ticks = sched.scale_ticks(180).min(remaining);
        let c = emit_click_frames(
            renderer,
            state,
            p1_pos,
            end_click_ticks,
            sched.frame_ticks,
            |rgba, fticks, ptr| on_frame(rgba, fticks, state, ptr),
        )?;
        spent_ticks = spent_ticks.saturating_add(c);
        cur_ptr = Some(p1_pos);
    }

    state.sketch_draw_anchor = None;
    state.sketch_hover_point = None;
    state.bump_sketch_revision();

    Ok(DragChoreographyOutcome {
        spent_ticks,
        end_pointer: cur_ptr,
    })
}

#[cfg(feature = "video-export")]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_ui_select_option_replay<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    logical_w: u32,
    logical_h: u32,
    scale: f32,
    sched: StepSchedule,
    trigger_id: &str,
    option_id: &str,
    initial_pointer: Option<[f32; 2]>,
    mut on_frame: F,
) -> Result<DragChoreographyOutcome, String>
where
    F: FnMut(&[u8], u64, &StudioState, SyntheticPointer) -> Result<(), String>,
{
    if sched.is_instant_tempo() {
        let opt_pos = renderer.ui_select_popover_option(trigger_id, option_id, state)?;
        return Ok(DragChoreographyOutcome {
            spent_ticks: 0,
            end_pointer: Some(opt_pos),
        });
    }

    let (phys_w, phys_h) = renderer.physical_dimensions();
    let max_motion_ticks = sched
        .total_ticks
        .saturating_sub(sched.frame_ticks.min(sched.total_ticks));
    let mut remaining = max_motion_ticks;
    let mut spent_ticks = 0u64;
    let metrics = compute_layout(state, logical_w, logical_h);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let mut cur_ptr = initial_pointer;

    if let Some(trigger_pos) =
        resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, trigger_id)
    {
        glide_and_click_pos(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut remaining,
            &mut spent_ticks,
            trigger_pos,
            320,
            180,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    }

    let _ = renderer.ui_click_id(trigger_id, state)?;
    let _ = renderer.render_frame(state, false, None)?;
    let option_reserve_ticks = sched.scale_ticks(600);
    let open_hold_ticks = remaining
        .saturating_sub(option_reserve_ticks)
        .min(sched.scale_ticks(300));
    if open_hold_ticks > 0 {
        emit_hold_frames(
            renderer,
            state,
            cur_ptr,
            open_hold_ticks,
            sched.frame_ticks,
            &mut remaining,
            &mut spent_ticks,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    }

    if let Some(opt_pos) =
        resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, option_id)
    {
        glide_and_click_pos(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut remaining,
            &mut spent_ticks,
            opt_pos,
            320,
            200,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    }

    let clicked_opt_pos = renderer.ui_click_id(option_id, state)?;
    cur_ptr = Some(clicked_opt_pos);
    Ok(DragChoreographyOutcome {
        spent_ticks,
        end_pointer: cur_ptr,
    })
}

#[cfg(feature = "video-export")]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_ui_type_replay<F>(
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    logical_w: u32,
    logical_h: u32,
    scale: f32,
    sched: StepSchedule,
    target_id: &str,
    text: &str,
    submit: bool,
    initial_pointer: Option<[f32; 2]>,
    mut on_frame: F,
) -> Result<DragChoreographyOutcome, String>
where
    F: FnMut(&[u8], u64, &StudioState, SyntheticPointer) -> Result<(), String>,
{
    if sched.is_instant_tempo() {
        let pos = renderer.ui_type_into_id(target_id, text, submit, state)?;
        return Ok(DragChoreographyOutcome {
            spent_ticks: 0,
            end_pointer: Some(pos),
        });
    }

    let (phys_w, phys_h) = renderer.physical_dimensions();
    let max_motion_ticks = sched
        .total_ticks
        .saturating_sub(sched.frame_ticks.min(sched.total_ticks));
    let mut remaining = max_motion_ticks;
    let mut spent_ticks = 0u64;
    let metrics = compute_layout(state, logical_w, logical_h);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let mut cur_ptr = initial_pointer;

    if let Some(input_pos) =
        resolve_step_pointer_pos(renderer, state, phys_w, phys_h, scale, target_id)
    {
        glide_and_click_pos(
            renderer,
            state,
            &metrics,
            scale,
            sched,
            &mut cur_ptr,
            &mut remaining,
            &mut spent_ticks,
            input_pos,
            300,
            160,
            |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
        )?;
    }

    let submit_reserve = sched.scale_ticks(180);
    let typing_budget = remaining.saturating_sub(submit_reserve);
    let chars: Vec<char> = text.chars().collect();
    if chars.len() > 1 && typing_budget >= sched.frame_ticks {
        let max_chunks = (typing_budget / sched.frame_ticks).max(1) as usize;
        let per_chunk = chars.len().div_ceil(max_chunks).max(1);
        let chunks: Vec<&[char]> = chars.chunks(per_chunk).collect();
        let min_step_ticks = sched.scale_ticks(24).max(MIN_TICK_UNIT);
        let max_step_ticks = sched.scale_ticks(60).max(min_step_ticks);
        let per_step_ticks =
            (typing_budget / (chunks.len() as u64).max(1)).clamp(min_step_ticks, max_step_ticks);
        let mut prefix = String::with_capacity(text.len());
        let last_idx = chunks.len().saturating_sub(1);
        for (ci, chunk) in chunks.into_iter().enumerate() {
            for &ch in chunk {
                prefix.push(ch);
            }
            if ci == last_idx {
                break;
            }
            let pos = renderer.ui_type_into_id(target_id, &prefix, false, state)?;
            cur_ptr = Some(pos);
            let _ = renderer.render_frame(state, false, None)?;
            emit_hold_frames(
                renderer,
                state,
                cur_ptr,
                per_step_ticks,
                sched.frame_ticks,
                &mut remaining,
                &mut spent_ticks,
                |rgba, fticks, st, ptr| on_frame(rgba, fticks, st, ptr),
            )?;
        }
    }

    let pos = renderer.ui_type_into_id(target_id, text, submit, state)?;
    cur_ptr = Some(pos);
    Ok(DragChoreographyOutcome {
        spent_ticks,
        end_pointer: cur_ptr,
    })
}

pub(super) fn resolve_step_pointer_pos(
    renderer: &PersistentStudioRenderer,
    state: &StudioState,
    phys_w: u32,
    phys_h: u32,
    scale: f32,
    semantic_id: &str,
) -> Option<[f32; 2]> {
    if let Some([x, y, w, h]) = renderer.element_rect_physical(semantic_id) {
        return Some([x + w * 0.5, y + h * 0.5]);
    }
    let tree = compute_ui_tree(state, (0, 0), (phys_w.max(1), phys_h.max(1)), scale);
    resolve_pointer_from_ui_tree(&tree, semantic_id, None).map(|p| [p.x, p.y])
}

#[cfg(any(test, feature = "video-export"))]
pub(super) fn viewport_center_physical(metrics: &LayoutMetrics, scale: f32) -> [f32; 2] {
    let [vx, vy, vw, vh] = metrics.viewport_rect;
    [
        ((vx as f32) + (vw as f32) * 0.5) * scale,
        ((vy as f32) + (vh as f32) * 0.5) * scale,
    ]
}

#[cfg(any(test, feature = "video-export"))]
pub(super) fn recommended_glide_ms(dist_logical: f32) -> u64 {
    if !dist_logical.is_finite() || dist_logical < 2.0 {
        return 0;
    }
    (220.0 + 10.0 * dist_logical.sqrt())
        .clamp(250.0, 550.0)
        .round() as u64
}

#[cfg(any(test, feature = "video-export"))]
pub(super) fn effective_glide_ticks(
    sched: StepSchedule,
    configured_glide_ms: u64,
    dist_logical: f32,
) -> u64 {
    if configured_glide_ms == 0 || sched.is_instant_tempo() {
        return 0;
    }
    let scaled_configured = sched.scale_ms(configured_glide_ms);
    let scaled_travel = sched.scale_ms(recommended_glide_ms(dist_logical));
    let scaled_settle = sched.scale_ms(GLIDE_HOVER_SETTLE_MS);
    let target_ms = if scaled_travel > 0 {
        scaled_configured.max(scaled_travel.saturating_add(scaled_settle))
    } else {
        scaled_configured
    };
    let target_ticks = target_ms.saturating_mul(MIN_TICK_UNIT);
    let min_hold_ticks = sched.frame_ticks.min(sched.total_ticks);
    let max_glide_ticks = sched
        .glide_ticks
        .saturating_add(sched.hold_ticks.saturating_sub(min_hold_ticks));
    target_ticks.min(max_glide_ticks)
}

#[cfg(any(test, feature = "video-export"))]
pub(super) fn split_glide_travel_and_settle_ticks_with_tempo(
    total_glide_ticks: u64,
    frame_ticks: u64,
    tempo: f64,
) -> (u64, u64) {
    if total_glide_ticks < MIN_TICK_UNIT || !tempo.is_finite() || tempo <= 0.0 {
        return (0, 0);
    }
    let settle_ticks =
        scale_ms_by_tempo(GLIDE_HOVER_SETTLE_MS, tempo).saturating_mul(MIN_TICK_UNIT);
    if settle_ticks >= MIN_TICK_UNIT && total_glide_ticks > settle_ticks.saturating_add(frame_ticks)
    {
        (total_glide_ticks - settle_ticks, settle_ticks)
    } else {
        (total_glide_ticks, 0)
    }
}

#[cfg(any(test, feature = "video-export"))]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn split_glide_travel_and_settle_ticks(
    total_glide_ticks: u64,
    frame_ticks: u64,
) -> (u64, u64) {
    split_glide_travel_and_settle_ticks_with_tempo(total_glide_ticks, frame_ticks, 1.0)
}

#[cfg(any(test, feature = "video-export"))]
pub(super) fn ease_out_quint(t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    1.0 - (1.0 - u).powi(5)
}

#[cfg(any(test, feature = "video-export"))]
fn ease_out_quint_f64(t: f64) -> f64 {
    let u = t.clamp(0.0, 1.0);
    1.0 - (1.0 - u).powi(5)
}

#[cfg(feature = "video-export")]
pub(super) fn ease_in_out_cubic_f64(t: f64) -> f64 {
    let u = t.clamp(0.0, 1.0);
    if u < 0.5 {
        4.0 * u * u * u
    } else {
        1.0 - (-2.0 * u + 2.0).powi(3) * 0.5
    }
}

#[cfg(feature = "video-export")]
pub(super) fn camera_changed(a: &OrbitCamera, b: &OrbitCamera) -> bool {
    let eye_sq = (a.eye[0] - b.eye[0]).powi(2)
        + (a.eye[1] - b.eye[1]).powi(2)
        + (a.eye[2] - b.eye[2]).powi(2);
    let target_sq = (a.target[0] - b.target[0]).powi(2)
        + (a.target[1] - b.target[1]).powi(2)
        + (a.target[2] - b.target[2]).powi(2);
    eye_sq > 1e-8 || target_sq > 1e-8 || (a.fov_y - b.fov_y).abs() > 1e-4
}

pub(super) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[cfg(any(test, feature = "video-export"))]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[cfg(any(test, feature = "video-export"))]
fn scale3(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[cfg(any(test, feature = "video-export"))]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(any(test, feature = "video-export"))]
pub(super) fn norm3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

#[cfg(any(test, feature = "video-export"))]
fn normalize_or(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let len = norm3(v);
    if len.is_finite() && len > 1e-12 {
        scale3(v, 1.0 / len)
    } else {
        fallback
    }
}

#[cfg(any(test, feature = "video-export"))]
fn slerp_unit3(u: [f64; 3], v: [f64; 3], t: f64, preferred_up: [f64; 3]) -> [f64; 3] {
    let dot = dot3(u, v).clamp(-1.0, 1.0);
    if dot > 0.999_999 {
        return normalize_or(add3(scale3(u, 1.0 - t), scale3(v, t)), u);
    }
    if dot < -0.999_999 {
        let mut ortho = cross3(u, preferred_up);
        if norm3(ortho) <= 1e-6 {
            let alt = if u[2].abs() < 0.9 {
                [0.0, 0.0, 1.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            ortho = cross3(u, alt);
        }
        let ortho_unit = normalize_or(ortho, [0.0, 1.0, 0.0]);
        let angle = std::f64::consts::PI * t;
        return normalize_or(
            add3(scale3(u, angle.cos()), scale3(ortho_unit, angle.sin())),
            u,
        );
    }
    let theta = dot.acos();
    let sin_theta = theta.sin();
    let w0 = ((1.0 - t) * theta).sin() / sin_theta;
    let w1 = (t * theta).sin() / sin_theta;
    normalize_or(add3(scale3(u, w0), scale3(v, w1)), u)
}

/// Smoothly interpolates `target` linearly, `(dir, dist)` via spherical slerp, and `fov_y` linearly.
#[cfg(any(test, feature = "video-export"))]
pub(super) fn interpolate_camera_spherical(
    a: &OrbitCamera,
    b: &OrbitCamera,
    t: f64,
) -> OrbitCamera {
    let u = t.clamp(0.0, 1.0);
    let target = [
        a.target[0] + (b.target[0] - a.target[0]) * u,
        a.target[1] + (b.target[1] - a.target[1]) * u,
        a.target[2] + (b.target[2] - a.target[2]) * u,
    ];
    let va = sub3(a.eye, a.target);
    let vb = sub3(b.eye, b.target);
    let dist_a = norm3(va).max(1e-9);
    let dist_b = norm3(vb).max(1e-9);
    let dir_a = normalize_or(va, [1.0, 0.0, 0.0]);
    let dir_b = normalize_or(vb, [1.0, 0.0, 0.0]);
    let up_a = normalize_or(a.up, [0.0, 0.0, 1.0]);
    let up_b = normalize_or(b.up, [0.0, 0.0, 1.0]);

    let dir = slerp_unit3(dir_a, dir_b, u, up_a);
    let dist = dist_a + (dist_b - dist_a) * u;
    let eye = add3(target, scale3(dir, dist));
    let up = slerp_unit3(up_a, up_b, u, [0.0, 0.0, 1.0]);
    let fov_y = a.fov_y + (b.fov_y - a.fov_y) * u;
    let ortho_half_height = a.ortho_half_height + (b.ortho_half_height - a.ortho_half_height) * u;
    let near = a.near + (b.near - a.near) * u;
    let far = a.far + (b.far - a.far) * u;

    let mut out = if u < 0.5 { *a } else { *b };
    out.eye = eye;
    out.target = target;
    out.up = up;
    out.fov_y = fov_y;
    out.ortho_half_height = ortho_half_height;
    out.near = near;
    out.far = far;
    out
}
