use std::fs;
use std::io::Cursor;

use calibr::model::BodyId;
use calibr_axp::{StudioAction, Trajectory};

use super::super::choreography::{
    effective_glide_ticks, mate_body_pick_targets, perform_mate_body_viewport_pick,
    run_mate_body_pick_choreography, sim_face_is_front_facing,
    split_glide_travel_and_settle_ticks_with_tempo, sub3,
};
use super::super::compiler::apply_trajectory_camera;
use super::super::schedule::{
    MIN_TICK_UNIT, StepSchedule, build_step_schedules, pace_wpm_ms, scale_ms_by_tempo,
};
use super::super::*;
use super::{TempDirGuard, repo_root, verify_non_black_png};
use crate::state::{StudioState, WorkspaceMode, compute_layout, face_anchor_and_normal};
use crate::studio_renderer::PersistentStudioRenderer;

#[test]
fn evaluate_step_assertion_checks_min_fos_bounds_and_explode_factor() {
    use std::collections::BTreeMap;

    use calibr_axp::StepAssertion;

    use super::super::artifacts::evaluate_step_assertion;

    let mut checks = BTreeMap::new();
    let mut failures = Vec::new();
    let pass_spec = StepAssertion {
        min_fos_lt: Some(2.0),
        min_fos_ge: Some(1.2),
        explode_factor: Some(0.5),
        ..StepAssertion::default()
    };
    let _ = evaluate_step_assertion(
        &pass_spec,
        0,
        1,
        10_000.0,
        true,
        "sim",
        Some(1.45),
        0.52,
        &[255, 255, 255, 255],
        1,
        1,
        None,
        &mut checks,
        &mut failures,
    );
    assert_eq!(checks.get("min_fos_lt"), Some(&true));
    assert_eq!(checks.get("min_fos_ge"), Some(&true));
    assert_eq!(checks.get("explode_factor"), Some(&true));
    assert!(failures.is_empty(), "unexpected failures: {failures:?}");

    let mut fail_checks = BTreeMap::new();
    let mut fail_reasons = Vec::new();
    let fail_spec = StepAssertion {
        min_fos_lt: Some(2.0),
        min_fos_ge: Some(2.5),
        explode_factor: Some(1.0),
        ..StepAssertion::default()
    };
    let _ = evaluate_step_assertion(
        &fail_spec,
        0,
        1,
        10_000.0,
        true,
        "sim",
        None,
        0.5,
        &[255, 255, 255, 255],
        1,
        1,
        None,
        &mut fail_checks,
        &mut fail_reasons,
    );
    assert_eq!(fail_checks.get("min_fos_lt"), Some(&false));
    assert_eq!(fail_checks.get("min_fos_ge"), Some(&false));
    assert_eq!(fail_checks.get("explode_factor"), Some(&false));
    assert_eq!(fail_reasons.len(), 3);
}

fn replay_action_via_renderer(
    renderer: &mut PersistentStudioRenderer,
    state: &mut StudioState,
    action: &StudioAction,
) -> Result<(), String> {
    let (logical_w, logical_h, scale) = renderer.logical_dimensions_and_scale();
    let metrics = compute_layout(state, logical_w, logical_h);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let _ = renderer.render_frame(state, false, None)?;
    if let Some((collector_id, target_kind, body_ref)) = mate_body_pick_targets(state, action) {
        return perform_mate_body_viewport_pick(
            renderer,
            state,
            logical_w,
            logical_h,
            scale,
            collector_id,
            target_kind,
            body_ref,
        )
        .map(|_| ());
    }
    match action {
        StudioAction::UiClick { target_id } => renderer.ui_click_id(target_id, state).map(|_| ()),
        StudioAction::UiType {
            target_id,
            text,
            submit,
        } => renderer
            .ui_type_into_id(target_id, text, submit.unwrap_or(false), state)
            .map(|_| ()),
        StudioAction::UiSelectOption {
            trigger_id,
            option_id,
        } => renderer
            .ui_select_popover_option(trigger_id, option_id, state)
            .map(|_| ()),
        StudioAction::UiKeyPress { key } => renderer.ui_key_press(key, state),
        _ => state
            .dispatch_action(action)
            .map(|_| ())
            .map_err(|e| e.to_string()),
    }
}

#[test]
fn ai_closed_loop_optimize_1440p60_validates_and_replays_cleanly()
-> Result<(), Box<dyn std::error::Error>> {
    let traj_path =
        repo_root().join("scenarios/tutorials/ai_closed_loop_optimize_1440p60.trajectory.json");
    let raw = fs::read_to_string(&traj_path)?;
    let traj = Trajectory::from_json_str(&raw)?;
    validate_no_magic_demo_steps(&traj)?;
    assert_eq!(traj.doc_title.as_deref(), Some("cantilever-beam.calibr"));
    assert_eq!(traj.tempo, Some(1.0));
    assert_eq!(traj.resolution, Some([2560, 1440]));
    assert_eq!(traj.ui_scale, Some(2.0));
    assert_eq!(traj.motion_fps, Some(60));
    assert_eq!(traj.pace_wpm, Some(130));
    assert_eq!(traj.theme.as_deref(), Some("light"));

    let mut chapters: Vec<&str> = Vec::new();
    for (idx, step) in traj.steps.iter().enumerate() {
        if chapters.last().copied() != Some(step.chapter.as_str()) {
            chapters.push(step.chapter.as_str());
        }
        let target_id = step
            .target_semantic_id
            .as_deref()
            .ok_or_else(|| format!("step `{}` missing target_semantic_id", step.title))?;
        assert!(
            !target_id.trim().is_empty(),
            "step `{}` has blank target_semantic_id",
            step.title
        );
        let pace_ms = pace_wpm_ms(&step.narration, traj.pace_wpm);
        let tr_ms = step.transition.map_or(0, |t| {
            t.glide_ms
                .saturating_add(t.click_ms)
                .saturating_add(t.camera_ms)
        });
        assert!(
            step.duration_ms >= pace_ms.saturating_add(tr_ms),
            "step {} (`{}`) duration_ms ({}) < pace_wpm_ms ({pace_ms}) + transition ({tr_ms})",
            idx + 1,
            step.title,
            step.duration_ms
        );
    }
    assert_eq!(chapters.len(), 4, "expected 4 chapters, got {chapters:?}");
    assert!(
        traj.steps.iter().any(|s| matches!(
            &s.action,
            StudioAction::UiClick { target_id } if target_id == "sim.browser.material.0"
        )),
        "Demo 2 must select sim.browser.material.0 before assigning Aluminum 6061-T6"
    );
    assert!(
        traj.steps.iter().any(|s| matches!(
            &s.action,
            StudioAction::UiClick { target_id } if target_id == "sim.mesh.generate"
        )),
        "Demo 2 must click sim.mesh.generate button directly"
    );
    assert!(
        traj.steps.iter().any(|s| matches!(
            &s.action,
            StudioAction::UiSelectOption { trigger_id, option_id }
                if trigger_id == "sim.browser.supports.add"
                    && option_id == "sim.browser.supports.add.fixed"
        )),
        "Demo 2 must open Supports + -> Fixed explicitly"
    );
    assert!(
        traj.steps.iter().any(|s| matches!(
            &s.action,
            StudioAction::UiType { target_id, text, .. }
                if target_id == "sim.fos_limit" && text == "2.5"
        )),
        "Demo 2 must set sim.fos_limit to 2.5 via real UI typing"
    );

    let schedules = build_step_schedules(&traj, 1.0);
    for sched in &schedules {
        assert_eq!(
            sched.glide_ticks + sched.click_ticks + sched.camera_ticks + sched.hold_ticks,
            sched.total_ticks
        );
        assert!(sched.hold_ticks >= sched.frame_ticks.min(sched.total_ticks));
    }

    let base_fea_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(s.action, StudioAction::SimRunFea)
                && s.assert.as_ref().and_then(|a| a.min_fos_lt).is_some()
        })
        .ok_or("missing baseline SimRunFea step with assert.min_fos_lt")?;
    let post_fea_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(s.action, StudioAction::SimRunFea)
                && s.assert.as_ref().and_then(|a| a.min_fos_ge).is_some()
        })
        .ok_or("missing post-optimize SimRunFea step with assert.min_fos_ge")?;
    let drawing_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(
                &s.action,
                StudioAction::WorkspaceSet { workspace } if workspace.eq_ignore_ascii_case("drawing")
            ) || matches!(
                &s.action,
                StudioAction::UiClick { target_id } if target_id == "rail.drawing"
            )
        })
        .ok_or("missing Drawing workspace entry step")?;
    let fixed_idx = traj
        .steps
        .iter()
        .position(|s| matches!(s.action, StudioAction::SimSetFixedSupport { .. }))
        .ok_or("missing SimSetFixedSupport step")?;
    let load_idx = traj
        .steps
        .iter()
        .position(|s| matches!(s.action, StudioAction::SimSetLoad { .. }))
        .ok_or("missing SimSetLoad step")?;

    // Check X-min under FixedSupport camera and X-max under Load camera (after pre-pick orbit,
    // verifying both ViewCube F/R/T orientation and that hover_at lands on the true +X end face).
    let mut pick_state = StudioState::blank();
    let logical_w = 1280u32;
    let logical_h = 720u32;
    let scale = 2.0f32;
    let init_metrics = compute_layout(&pick_state, logical_w, logical_h);
    pick_state.set_viewport_size(init_metrics.viewport_rect[2], init_metrics.viewport_rect[3]);
    let mut pick_renderer =
        PersistentStudioRenderer::new(&pick_state, logical_w, logical_h, scale)?;
    for step in &traj.steps[..6] {
        replay_action_via_renderer(&mut pick_renderer, &mut pick_state, &step.action)
            .map_err(|e| format!("pick pre-step `{}` failed: {e}", step.title))?;
        if let Some(cam) = &step.camera {
            apply_trajectory_camera(&mut pick_state, cam)?;
        }
    }
    if let Some(cam) = &traj.steps[fixed_idx].camera {
        apply_trajectory_camera(&mut pick_state, cam)?;
    }
    let metrics = compute_layout(&pick_state, logical_w, logical_h);
    pick_state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let _ = pick_renderer.render_frame(&pick_state, false, None)?;
    let dom_vp = pick_renderer
        .element_rect_physical("viewport.surface")
        .ok_or("missing viewport.surface DOM rect")?;
    let (xmin_pt, _) =
        face_anchor_and_normal(&pick_state.scene, "X-min").ok_or("missing X-min anchor")?;
    assert_eq!(
        sim_face_is_front_facing(&pick_state, "X-min", &pick_state.scene.camera),
        Some(true),
        "cantilever X-min must be front-facing under fixed-support camera"
    );
    let xmin_px = project_world_to_physical(&pick_state, &metrics, scale, xmin_pt)
        .ok_or("X-min did not project")?;
    pick_state.hover_at(
        f64::from((xmin_px[0] - dom_vp[0]) / scale),
        f64::from((xmin_px[1] - dom_vp[1]) / scale),
    );
    let xmin_fid = pick_state
        .scene
        .hover
        .face_id
        .ok_or("cantilever X-min pick must hit visible face")?;
    let xmin_n = pick_state
        .last_eval
        .as_ref()
        .and_then(|ev| ev.bodies.get(&BodyId(1)))
        .ok_or("missing body 1 eval")?
        .solid
        .model
        .faces
        .get(xmin_fid)
        .ok_or("missing X-min B-Rep face")?
        .face_normal_at(0.0, 0.0);
    assert!(
        xmin_n[0] < -0.9,
        "expected X-min face normal (-1,0,0), got {xmin_n:?}"
    );

    if let Some(cam) = &traj.steps[load_idx].camera {
        apply_trajectory_camera(&mut pick_state, cam)?;
    }
    let load_cam = pick_state.scene.camera;
    let load_view_dir = sub3(load_cam.eye, load_cam.target);
    assert!(
        load_view_dir[0] > 0.0 && load_view_dir[1] < 0.0 && load_view_dir[2] > 0.0,
        "expected F / R / T ViewCube octant (+X, -Y, +Z) for Apply 2000 N Tip Load, got {load_view_dir:?}"
    );
    assert_eq!(
        sim_face_is_front_facing(&pick_state, "X-max", &load_cam),
        Some(true),
        "cantilever X-max must be front-facing after pre-pick orbit"
    );
    let (xmax_pt, _) =
        face_anchor_and_normal(&pick_state.scene, "X-max").ok_or("missing X-max anchor")?;
    let xmax_px = project_world_to_physical(&pick_state, &metrics, scale, xmax_pt)
        .ok_or("X-max did not project under load camera")?;
    pick_state.hover_at(
        f64::from((xmax_px[0] - dom_vp[0]) / scale),
        f64::from((xmax_px[1] - dom_vp[1]) / scale),
    );
    let xmax_fid = pick_state
        .scene
        .hover
        .face_id
        .ok_or("cantilever X-max pick must hit visible face under load camera")?;
    let xmax_n = pick_state
        .last_eval
        .as_ref()
        .and_then(|ev| ev.bodies.get(&BodyId(1)))
        .ok_or("missing body 1 eval")?
        .solid
        .model
        .faces
        .get(xmax_fid)
        .ok_or("missing X-max B-Rep face")?
        .face_normal_at(0.0, 0.0);
    assert!(
        xmax_n[0] > 0.9,
        "Apply 2000 N Tip Load hover_at must hit true X-max face (normal ~ [+1,0,0]), got {xmax_n:?}"
    );

    let guard = TempDirGuard(std::env::temp_dir().join(format!(
        "calibr_ai_closed_loop_1440p60_test_{}",
        std::process::id()
    )));
    let _ = fs::remove_dir_all(&guard.0);
    let opts = CompileTrajectoryOptions {
        out_dir: guard.0.clone(),
        video: TrajectoryVideoMode::None,
        reference_frames_dir: None,
        strict_demo: true,
        tempo: None,
    };
    let report = compile_trajectory_file(&traj_path, &opts)?;
    assert!(
        report.passed,
        "ai_closed_loop_optimize_1440p60 failed: {:?}",
        report.steps
    );
    assert_eq!(report.failed_steps, 0);
    assert_eq!(report.total_steps, traj.steps.len());
    for step in &report.steps {
        verify_non_black_png(&guard.0.join(&step.frame_path))?;
    }
    assert_eq!(
        report.steps[base_fea_idx].checks.get("min_fos_lt"),
        Some(&true),
        "baseline FEA must prove min_fos < 2.0"
    );
    assert_eq!(
        report.steps[post_fea_idx].checks.get("min_fos_ge"),
        Some(&true),
        "post-approve FEA must prove min_fos >= 2.5"
    );
    let fea_png = fs::read(guard.0.join(&report.steps[post_fea_idx].frame_path))?;
    let drawing_png = fs::read(guard.0.join(&report.steps[drawing_idx].frame_path))?;
    assert_ne!(
        fea_png, drawing_png,
        "drawing frame must differ from post-approve FEA frame"
    );
    Ok(())
}

#[test]
fn assembly_motion_explode_1440p60_validates_and_replays_cleanly()
-> Result<(), Box<dyn std::error::Error>> {
    let traj_path =
        repo_root().join("scenarios/tutorials/assembly_motion_explode_1440p60.trajectory.json");
    let raw = fs::read_to_string(&traj_path)?;
    let traj = Trajectory::from_json_str(&raw)?;
    validate_no_magic_demo_steps(&traj)?;
    assert_eq!(traj.tempo, Some(1.0));
    assert_eq!(traj.resolution, Some([2560, 1440]));
    assert_eq!(traj.ui_scale, Some(2.0));
    assert_eq!(traj.motion_fps, Some(60));
    assert_eq!(traj.pace_wpm, Some(130));
    assert_eq!(traj.theme.as_deref(), Some("light"));

    let mut chapters: Vec<&str> = Vec::new();
    for step in &traj.steps {
        if chapters.last().copied() != Some(step.chapter.as_str()) {
            chapters.push(step.chapter.as_str());
        }
        let target_id = step
            .target_semantic_id
            .as_deref()
            .ok_or_else(|| format!("step `{}` missing target_semantic_id", step.title))?;
        assert!(
            !target_id.trim().is_empty(),
            "step `{}` has blank target_semantic_id",
            step.title
        );
    }
    assert_eq!(chapters.len(), 3, "expected 3 chapters, got {chapters:?}");

    let schedules = build_step_schedules(&traj, 1.0);
    for sched in &schedules {
        assert_eq!(
            sched.glide_ticks + sched.click_ticks + sched.camera_ticks + sched.hold_ticks,
            sched.total_ticks
        );
        assert!(sched.hold_ticks >= sched.frame_ticks.min(sched.total_ticks));
    }

    let pick_a_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(
                &s.action,
                StudioAction::ToolSetupSetParam { param, .. } if param == "part_a"
            )
        })
        .ok_or("missing Entity A mate pick step")?;
    let pick_b_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(
                &s.action,
                StudioAction::ToolSetupSetParam { param, .. } if param == "part_b"
            )
        })
        .ok_or("missing Entity B mate pick step")?;
    let interference_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(
                &s.action,
                StudioAction::UiClick { target_id } if target_id == "tool.interference"
            )
        })
        .ok_or("missing tool.interference step")?;
    let mate_apply_idx = traj
        .steps
        .iter()
        .enumerate()
        .rfind(|(_, s)| {
            matches!(s.action, StudioAction::ToolSetupApply)
                || matches!(
                    &s.action,
                    StudioAction::UiClick { target_id } if target_id == "tool_setup.apply"
                )
        })
        .map(|(i, _)| i)
        .ok_or("missing Mate ToolSetupApply / UiClick(tool_setup.apply) step")?;
    let motion_sim_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(s.action, StudioAction::MotionSimulate { .. })
                || matches!(
                    &s.action,
                    StudioAction::UiClick { target_id } if target_id == "motion.run"
                )
        })
        .ok_or("missing MotionSimulate / UiClick(motion.run) step")?;
    let motion_scrub_idx = traj
        .steps
        .iter()
        .position(|s| matches!(s.action, StudioAction::MotionScrub { .. }))
        .ok_or("missing MotionScrub step")?;
    let motion_reset_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(s.action, StudioAction::MotionReset)
                || matches!(
                    &s.action,
                    StudioAction::UiClick { target_id }
                        if target_id == "lower_panel.timeline.reset" || target_id == "motion.reset"
                )
        })
        .ok_or("missing MotionReset / UiClick(timeline.reset) step")?;
    let explode_open_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(
                &s.action,
                StudioAction::ToolInvoke { label } if label.eq_ignore_ascii_case("Explode")
            ) || matches!(
                &s.action,
                StudioAction::UiClick { target_id } if target_id == "tool.explode"
            )
        })
        .ok_or("missing ToolInvoke(Explode) / UiClick(tool.explode) step")?;
    let explode_auto_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(s.action, StudioAction::ExplodeAuto)
                || matches!(
                    &s.action,
                    StudioAction::UiClick { target_id } if target_id == "explode.auto"
                )
        })
        .ok_or("missing ExplodeAuto / UiClick(explode.auto) step")?;
    let explode_half_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(
                s.action,
                StudioAction::ExplodeSetFactor { factor } if (factor - 0.5).abs() < 1e-6
            )
        })
        .ok_or("missing ExplodeSetFactor(0.5) step")?;
    let explode_full_idx = traj
        .steps
        .iter()
        .rposition(|s| {
            matches!(
                s.action,
                StudioAction::ExplodeSetFactor { factor } if (factor - 1.0).abs() < 1e-6
            )
        })
        .ok_or("missing ExplodeSetFactor(1.0) step")?;

    // Replay through mounted PersistentStudioRenderer to verify real UI controls, solver motion steps,
    // explode_steps, and witness_lines directly.
    let mut sim_state = StudioState::blank();
    let init_metrics = compute_layout(&sim_state, 1280, 720);
    sim_state.set_viewport_size(init_metrics.viewport_rect[2], init_metrics.viewport_rect[3]);
    let mut sim_renderer = PersistentStudioRenderer::new(&sim_state, 1280, 720, 2.0)?;
    let mut motion_baseline_centroids: Vec<(BodyId, [f64; 3])> = Vec::new();
    for (idx, step) in traj.steps.iter().enumerate() {
        replay_action_via_renderer(&mut sim_renderer, &mut sim_state, &step.action)
            .map_err(|e| format!("step `{}` failed: {e}", step.title))?;
        if let Some(cam) = &step.camera {
            apply_trajectory_camera(&mut sim_state, cam)?;
        }
        if idx == pick_a_idx {
            let crate::state::InspectorPanel::ToolSetup(ref ts) = sim_state.inspector else {
                return Err("expected ToolSetup AssemblyMate after Entity A pick".into());
            };
            assert_eq!(ts.mate_body_a, Some(2));
            assert!(ts.mate_anchor_a.is_some());
            assert!(ts.mate_frame_a.is_some());
            assert!(sim_state.active_part_collector.is_none());
        }
        if idx == pick_b_idx {
            let crate::state::InspectorPanel::ToolSetup(ref ts) = sim_state.inspector else {
                return Err("expected ToolSetup AssemblyMate after Entity B pick".into());
            };
            assert_eq!(ts.mate_body_b, Some(5));
            assert!(ts.mate_anchor_b.is_some());
            assert!(ts.mate_frame_b.is_some());
            assert!(sim_state.active_part_collector.is_none());
        }
        if idx == mate_apply_idx {
            let last_mate = sim_state
                .assembly_mates
                .last()
                .ok_or("missing solved Concentric mate in assembly_mates")?;
            assert!(
                matches!(
                    last_mate.kind,
                    calibr::assembly::MateKind::Concentric { aligned: true }
                ),
                "expected Concentric aligned mate, got {:?}",
                last_mate.kind
            );
            let bolt5 = sim_state
                .scene
                .bodies
                .get(&BodyId(5))
                .ok_or("missing inserted M10 fastener body 5 after concentric mate")?;
            let (mut mn5, mut mx5) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            for p in &bolt5.mesh.welded_positions {
                for axis in 0..3 {
                    mn5[axis] = mn5[axis].min(p[axis]);
                    mx5[axis] = mx5[axis].max(p[axis]);
                }
            }
            assert!(
                (mn5[0] - 13.0).abs() < 0.2 && (mx5[0] - 48.0).abs() < 0.2,
                "concentric mate must seat M10x25 bolt axially into Bearing Clamp bore [13..48], got X=[{:.2}, {:.2}]",
                mn5[0],
                mx5[0]
            );
            assert!(
                (mn5[1] + 8.0).abs() < 0.2
                    && (mx5[1] - 8.0).abs() < 0.2
                    && (mn5[2] - 22.0).abs() < 0.2
                    && (mx5[2] - 38.0).abs() < 0.2,
                "concentric mate must align M10 head/shank on (y=0, z=30) centerline, got Y=[{:.2}, {:.2}] Z=[{:.2}, {:.2}]",
                mn5[1],
                mx5[1],
                mn5[2],
                mx5[2]
            );
        }
        if idx == interference_idx {
            let report = sim_state
                .assembly_last_interference
                .as_ref()
                .ok_or("missing assembly_last_interference after Interference click")?;
            assert!(
                report.interferences.is_empty(),
                "coaxial concentric M10 mate must yield 0 interference hits, got {:?}",
                report.interferences
            );
        }
        if idx == motion_sim_idx {
            motion_baseline_centroids = (1_u64..=5)
                .map(|id| (BodyId(id), sim_state.scene_body_centroid(BodyId(id))))
                .collect();
            let res = sim_state
                .motion
                .result
                .as_ref()
                .ok_or("missing MotionSimulate result")?;
            assert!(
                res.steps.len() > 1,
                "MotionSimulate must generate > 1 trajectory steps, got {}",
                res.steps.len()
            );
            assert!(
                res.max_constraint_violation < 1e-4,
                "expected tight slider+concentric constraint alignment, got {}",
                res.max_constraint_violation
            );

            let body_slot = |bid: u64| -> Result<usize, Box<dyn std::error::Error>> {
                sim_state
                    .motion
                    .simulated_body_ids
                    .iter()
                    .position(|&b| b.0 == bid)
                    .ok_or_else(|| format!("body #{bid} missing from simulated_body_ids").into())
            };

            // Grounded bodies (Machined Bracket + M6 Bolts A/B) must remain completely stationary.
            for grounded_id in [1_u64, 3, 4] {
                assert!(
                    sim_state.motion.fixed_bodies.contains(&BodyId(grounded_id)),
                    "body #{grounded_id} must be grounded before MotionSimulate"
                );
                let slot = body_slot(grounded_id)?;
                let p0 = res.steps[0].poses[slot].trans;
                let r0 = res.steps[0].poses[slot].rot;
                for (step_idx, step_pose) in res.steps.iter().enumerate() {
                    let pk = step_pose.poses[slot].trans;
                    let rk = step_pose.poses[slot].rot;
                    let disp = ((pk[0] - p0[0]).powi(2)
                        + (pk[1] - p0[1]).powi(2)
                        + (pk[2] - p0[2]).powi(2))
                    .sqrt();
                    assert!(
                        disp < 1e-12,
                        "grounded body #{grounded_id} displaced by {disp} m at step {step_idx}"
                    );
                    let rot_err: f64 = (0..3)
                        .flat_map(|r| (0..3).map(move |c| (r, c)))
                        .map(|(r, c)| (rk[r][c] - r0[r][c]).abs())
                        .fold(0.0_f64, f64::max);
                    assert!(
                        rot_err < 1e-12,
                        "grounded body #{grounded_id} rotated by {rot_err} at step {step_idx}"
                    );
                }
            }

            // Bearing Clamp (body 2) and Concentric M10 fastener (body 5) must translate together along +X without clipping.
            assert!(
                !sim_state.motion.fixed_bodies.contains(&BodyId(2)),
                "Bearing Clamp (body 2) must remain free to slide"
            );
            assert!(
                !sim_state.motion.fixed_bodies.contains(&BodyId(5)),
                "Concentric ISO4762-M10-25 (body 5) must remain coupled with Bearing Clamp"
            );
            let clamp_slot = body_slot(2)?;
            let bolt_slot = body_slot(5)?;
            let clamp_p0 = res.steps[0].poses[clamp_slot].trans;
            let clamp_r0 = res.steps[0].poses[clamp_slot].rot;
            let bolt_p0 = res.steps[0].poses[bolt_slot].trans;
            let bolt_r0 = res.steps[0].poses[bolt_slot].rot;
            let mut max_clamp_slide_mm = 0.0_f64;
            for (step_idx, step_pose) in res.steps.iter().enumerate() {
                let pk = step_pose.poses[clamp_slot].trans;
                let rk = step_pose.poses[clamp_slot].rot;
                let bp = step_pose.poses[bolt_slot].trans;
                let br = step_pose.poses[bolt_slot].rot;
                let dx_mm = (pk[0] - clamp_p0[0]) * 1000.0;
                let lat_drift_m = (pk[1] - clamp_p0[1]).hypot(pk[2] - clamp_p0[2]);
                assert!(
                    dx_mm >= -1e-6,
                    "Bearing Clamp moved backward by {dx_mm} mm at step {step_idx}"
                );
                assert!(
                    lat_drift_m < 1e-6,
                    "Bearing Clamp lateral/Z slider drift {lat_drift_m} m at step {step_idx}"
                );
                let bolt_rel_err = ((bp[0] - bolt_p0[0]) - (pk[0] - clamp_p0[0])).abs()
                    + ((bp[1] - bolt_p0[1]) - (pk[1] - clamp_p0[1])).abs()
                    + ((bp[2] - bolt_p0[2]) - (pk[2] - clamp_p0[2])).abs();
                assert!(
                    bolt_rel_err < 1e-6,
                    "Concentric M10 bolt slipped relative to Bearing Clamp by {bolt_rel_err} m at step {step_idx}"
                );
                let rot_delta: f64 = (0..3)
                    .flat_map(|r| (0..3).map(move |c| (r, c)))
                    .map(|(r, c)| {
                        (rk[r][c] - clamp_r0[r][c])
                            .abs()
                            .max((br[r][c] - bolt_r0[r][c]).abs())
                    })
                    .fold(0.0_f64, f64::max);
                assert!(
                    rot_delta < 1e-6,
                    "Clamp/fastener pair rotated unexpectedly by {rot_delta} at step {step_idx}"
                );
                max_clamp_slide_mm = max_clamp_slide_mm.max(dx_mm);
            }
            assert!(
                max_clamp_slide_mm > 15.0 && max_clamp_slide_mm < 80.0,
                "Bearing Clamp must slide visibly along +X inside the viewport, max_dx={max_clamp_slide_mm:.2} mm"
            );
        }
        if idx == motion_scrub_idx {
            let &(bid2, c0) = &motion_baseline_centroids[1];
            let &(bid5, c5_0) = &motion_baseline_centroids[4];
            assert_eq!(bid2, BodyId(2));
            assert_eq!(bid5, BodyId(5));
            let c2 = sim_state.scene_body_centroid(BodyId(2));
            let c5 = sim_state.scene_body_centroid(BodyId(5));
            assert!(
                c2[0] - c0[0] > 10.0,
                "MotionScrub must visibly displace Bearing Clamp along +X (dx={:.2} mm)",
                c2[0] - c0[0]
            );
            assert!(
                (c2[1] - c0[1]).hypot(c2[2] - c0[2]) < 1e-3,
                "MotionScrub must keep Bearing Clamp aligned on X bore axis"
            );
            assert!(
                ((c5[0] - c5_0[0]) - (c2[0] - c0[0])).abs() < 1e-2
                    && (c5[1] - c5_0[1]).hypot(c5[2] - c5_0[2]) < 1e-2,
                "MotionScrub must translate concentric M10 fastener lockstep with Bearing Clamp"
            );
            for (bid, base_c) in &motion_baseline_centroids {
                if *bid == BodyId(2) || *bid == BodyId(5) {
                    continue;
                }
                let cur_c = sim_state.scene_body_centroid(*bid);
                let drift = ((cur_c[0] - base_c[0]).powi(2)
                    + (cur_c[1] - base_c[1]).powi(2)
                    + (cur_c[2] - base_c[2]).powi(2))
                .sqrt();
                assert!(
                    drift < 1e-9,
                    "grounded body #{} moved by {drift} mm during MotionScrub",
                    bid.0
                );
            }
        }
        if idx == motion_reset_idx {
            for (bid, base_c) in &motion_baseline_centroids {
                let cur_c = sim_state.scene_body_centroid(*bid);
                let drift = ((cur_c[0] - base_c[0]).powi(2)
                    + (cur_c[1] - base_c[1]).powi(2)
                    + (cur_c[2] - base_c[2]).powi(2))
                .sqrt();
                assert!(
                    drift < 1e-9,
                    "body #{} failed to snap back on MotionReset (drift={drift} mm)",
                    bid.0
                );
            }
        }
        if idx == explode_auto_idx || idx == explode_full_idx {
            assert!(
                !sim_state.explode_steps.is_empty(),
                "explode_steps must be populated after step {}",
                idx + 1
            );
            assert!(
                !sim_state.witness_lines.is_empty(),
                "witness_lines must be populated after step {}",
                idx + 1
            );
            assert!((sim_state.explode_factor - 1.0).abs() < 1e-6);
            if idx == explode_auto_idx {
                let clamp_step = sim_state
                    .explode_steps
                    .iter()
                    .find(|s| s.body_id == 2)
                    .ok_or("missing Bearing Clamp explode step")?;
                let bolt5_step = sim_state
                    .explode_steps
                    .iter()
                    .find(|s| s.body_id == 5)
                    .ok_or("missing ISO4762-M10-25 explode step")?;
                assert!(
                    (clamp_step.axis[0] - 1.0).abs() < 1e-6
                        && (50.0..=68.0).contains(&clamp_step.distance_mm),
                    "expected Bearing Clamp +X explode 50..68 mm, got {:?}",
                    clamp_step
                );
                assert!(
                    (bolt5_step.axis[0] - 1.0).abs() < 1e-6
                        && (95.0..=115.0).contains(&bolt5_step.distance_mm),
                    "expected ISO4762-M10-25 +X explode 95..115 mm ahead of clamp, got {:?}",
                    bolt5_step
                );
                for bid_z in [3_u64, 4] {
                    let s = sim_state
                        .explode_steps
                        .iter()
                        .find(|s| s.body_id == bid_z)
                        .ok_or("missing M6 bolt explode step")?;
                    assert!((s.axis[2] - 1.0).abs() < 1e-6 && s.distance_mm >= 56.0);
                }
            }
        }
    }

    let guard = TempDirGuard(std::env::temp_dir().join(format!(
        "calibr_assembly_motion_explode_1440p60_test_{}",
        std::process::id()
    )));
    let _ = fs::remove_dir_all(&guard.0);
    let opts = CompileTrajectoryOptions {
        out_dir: guard.0.clone(),
        video: TrajectoryVideoMode::None,
        reference_frames_dir: None,
        strict_demo: true,
        tempo: None,
    };
    let report = compile_trajectory_file(&traj_path, &opts)?;
    assert!(
        report.passed,
        "assembly_motion_explode_1440p60 failed: {:?}",
        report.steps
    );
    assert_eq!(report.failed_steps, 0);
    assert_eq!(report.total_steps, traj.steps.len());
    for step in &report.steps {
        verify_non_black_png(&guard.0.join(&step.frame_path))?;
    }
    for idx in [
        explode_open_idx,
        explode_auto_idx,
        explode_half_idx,
        explode_full_idx,
    ] {
        assert_eq!(
            report.steps[idx].checks.get("explode_factor"),
            Some(&true),
            "explode_factor check must pass at step {}",
            idx + 1
        );
    }

    let explode_zero_png = fs::read(guard.0.join(&report.steps[explode_open_idx].frame_path))?;
    let explode_auto_png = fs::read(guard.0.join(&report.steps[explode_auto_idx].frame_path))?;
    let explode_half_png = fs::read(guard.0.join(&report.steps[explode_half_idx].frame_path))?;
    let explode_full_png = fs::read(guard.0.join(&report.steps[explode_full_idx].frame_path))?;
    assert_ne!(
        explode_zero_png, explode_auto_png,
        "0% vs 100% auto-exploded PNG frames must differ"
    );
    assert_ne!(
        explode_zero_png, explode_full_png,
        "0% vs 100% slider-exploded PNG frames must differ"
    );
    assert_ne!(
        explode_half_png, explode_full_png,
        "50% vs 100% exploded PNG frames must differ"
    );
    Ok(())
}

#[test]
fn validate_no_magic_demo_steps_rejects_headless_shortcuts_and_accepts_mounting_bracket_tutorial()
-> Result<(), Box<dyn std::error::Error>> {
    use calibr_axp::{TRAJECTORY_SCHEMA_VERSION, TrajectoryStep};

    let traj_path =
        repo_root().join("scenarios/tutorials/mounting_bracket_1440p60.trajectory.json");
    let raw = fs::read_to_string(&traj_path)?;
    let tutorial_traj = Trajectory::from_json_str(&raw)?;
    validate_no_magic_demo_steps(&tutorial_traj)?;

    let make_single =
        |action: StudioAction, target: Option<&str>, initial_cst: Option<&str>| Trajectory {
            schema_version: TRAJECTORY_SCHEMA_VERSION,
            id: "anti_magic_test".to_owned(),
            title: "Anti-Magic Gate".to_owned(),
            description: "Reject headless shortcuts.".to_owned(),
            resolution: Some([1280, 720]),
            ui_scale: Some(1.0),
            motion_fps: Some(60),
            pace_wpm: None,
            theme: Some("light".to_owned()),
            tempo: None,
            doc_title: None,
            initial_cst: initial_cst.map(str::to_owned),
            steps: vec![TrajectoryStep {
                chapter: "01 Test".to_owned(),
                title: "Step One".to_owned(),
                narration: "Execute test step.".to_owned(),
                action,
                target_semantic_id: target.map(str::to_owned),
                camera: None,
                duration_ms: 1000,
                motion: Some(false),
                transition: None,
                assert: None,
            }],
        };

    for (label, traj) in [
        (
            "DocApplyCst",
            make_single(
                StudioAction::DocApplyCst {
                    cst_source: "calibr 1\n".to_owned(),
                },
                Some("rail.part"),
                None,
            ),
        ),
        (
            "AssemblyInsert",
            make_single(StudioAction::AssemblyInsert, Some("tool_setup.apply"), None),
        ),
        (
            "AssemblyAddMate",
            make_single(
                StudioAction::AssemblyAddMate {
                    part_a: Some("1".to_owned()),
                    part_b: Some("2".to_owned()),
                    mate_kind: Some("concentric".to_owned()),
                    offset_mm: None,
                },
                Some("tool_setup.apply"),
                None,
            ),
        ),
        (
            "initial_cst",
            make_single(
                StudioAction::WorkspaceSet {
                    workspace: "part".to_owned(),
                },
                Some("rail.part"),
                Some("calibr 1\n"),
            ),
        ),
        (
            "missing_target_semantic_id",
            make_single(
                StudioAction::WorkspaceSet {
                    workspace: "part".to_owned(),
                },
                None,
                None,
            ),
        ),
        (
            "empty_ui_key_press",
            make_single(
                StudioAction::UiKeyPress {
                    key: "   ".to_owned(),
                },
                None,
                None,
            ),
        ),
        (
            "empty_ui_select_option",
            make_single(
                StudioAction::UiSelectOption {
                    trigger_id: "sim.study_kind".to_owned(),
                    option_id: String::new(),
                },
                Some("sim.study_kind"),
                None,
            ),
        ),
    ] {
        let res = validate_no_magic_demo_steps(&traj);
        assert!(
            res.is_err(),
            "expected validate_no_magic_demo_steps to reject {label}"
        );
    }

    for valid_ui_traj in [
        make_single(
            StudioAction::UiClick {
                target_id: "rail.assembly".to_owned(),
            },
            None,
            None,
        ),
        make_single(
            StudioAction::UiType {
                target_id: "motion.duration".to_owned(),
                text: "3.5".to_owned(),
                submit: Some(true),
            },
            None,
            None,
        ),
        make_single(
            StudioAction::UiSelectOption {
                trigger_id: "sim.study_kind".to_owned(),
                option_id: "sim.study_kind.modal".to_owned(),
            },
            None,
            None,
        ),
        make_single(
            StudioAction::UiKeyPress {
                key: "Escape".to_owned(),
            },
            None,
            None,
        ),
    ] {
        validate_no_magic_demo_steps(&valid_ui_traj)?;
    }
    Ok(())
}

#[test]
fn tempo_scheduling_supports_instant_slow_and_fast_multipliers()
-> Result<(), Box<dyn std::error::Error>> {
    use calibr_axp::{StepTransition, TRAJECTORY_SCHEMA_VERSION, TrajectoryStep};

    assert_eq!(scale_ms_by_tempo(1_000, 0.0), 0);
    assert_eq!(scale_ms_by_tempo(1_000, 0.5), 2_000);
    assert_eq!(scale_ms_by_tempo(1_000, 1.0), 1_000);
    assert_eq!(scale_ms_by_tempo(1_000, 2.0), 500);
    assert_eq!(scale_ms_by_tempo(0, 0.5), 0);

    let traj = Trajectory {
        schema_version: TRAJECTORY_SCHEMA_VERSION,
        id: "tempo_scale_test".to_owned(),
        title: "Tempo Scale Test".to_owned(),
        description: "Check numeric tempo scaling across instant, slow, nominal, and fast runs."
            .to_owned(),
        resolution: Some([1280, 720]),
        ui_scale: Some(1.0),
        motion_fps: Some(60),
        pace_wpm: None,
        theme: Some("light".to_owned()),
        tempo: Some(2.0),
        doc_title: None,
        initial_cst: None,
        steps: vec![TrajectoryStep {
            chapter: "01 Test".to_owned(),
            title: "Tempo Step".to_owned(),
            narration: "Check step schedule.".to_owned(),
            action: StudioAction::UiClick {
                target_id: "rail.part".to_owned(),
            },
            target_semantic_id: Some("rail.part".to_owned()),
            camera: None,
            duration_ms: 2_000,
            motion: Some(true),
            transition: Some(StepTransition {
                glide_ms: 400,
                click_ms: 200,
                camera_ms: 600,
            }),
            assert: None,
        }],
    };

    let instant = build_step_schedules(&traj, 0.0);
    assert_eq!(instant[0].glide_ticks, 0);
    assert_eq!(instant[0].click_ticks, 0);
    assert_eq!(instant[0].camera_ticks, 0);
    assert_eq!(instant[0].total_ticks, instant[0].frame_ticks);
    assert_eq!(instant[0].hold_ticks, instant[0].frame_ticks);
    assert_eq!(effective_glide_ticks(instant[0], 400, 1200.0), 0);
    assert_eq!(
        split_glide_travel_and_settle_ticks_with_tempo(40_000, instant[0].frame_ticks, 0.0),
        (0, 0)
    );

    let nominal = build_step_schedules(&traj, 1.0);
    let slow = build_step_schedules(&traj, 0.5);
    let fast = build_step_schedules(&traj, 2.0);
    assert_eq!(nominal[0].duration_ms(), 2_000);
    assert_eq!(slow[0].duration_ms(), 4_000);
    assert_eq!(fast[0].duration_ms(), 1_000);
    assert_eq!(slow[0].glide_ticks, nominal[0].glide_ticks * 2);
    assert_eq!(slow[0].click_ticks, nominal[0].click_ticks * 2);
    assert_eq!(slow[0].camera_ticks, nominal[0].camera_ticks * 2);
    assert_eq!(fast[0].glide_ticks, nominal[0].glide_ticks / 2);
    assert_eq!(fast[0].click_ticks, nominal[0].click_ticks / 2);
    assert_eq!(fast[0].camera_ticks, nominal[0].camera_ticks / 2);

    let glide_nom = effective_glide_ticks(nominal[0], 400, 1200.0);
    let glide_slow = effective_glide_ticks(slow[0], 400, 1200.0);
    let glide_fast = effective_glide_ticks(fast[0], 400, 1200.0);
    assert_eq!(glide_slow, glide_nom * 2);
    assert_eq!(glide_fast, glide_nom / 2);

    // CompileTrajectoryOptions::tempo overrides trajectory.tempo.
    let guard_override = TempDirGuard(
        std::env::temp_dir().join(format!("calibr_tempo_override_test_{}", std::process::id())),
    );
    let _ = fs::remove_dir_all(&guard_override.0);
    let report = compile_trajectory(
        &traj,
        &CompileTrajectoryOptions {
            out_dir: guard_override.0.clone(),
            video: TrajectoryVideoMode::None,
            reference_frames_dir: None,
            strict_demo: true,
            tempo: Some(0.5),
        },
    )?;
    assert!(report.passed);
    assert_eq!(report.steps[0].duration_ms, 4_000);
    Ok(())
}

#[test]
fn compile_trajectory_applies_doc_title_and_replays_ui_actions_in_strict_demo_mode()
-> Result<(), Box<dyn std::error::Error>> {
    use calibr_axp::{StepAssertion, TRAJECTORY_SCHEMA_VERSION, TrajectoryStep};

    let make_ui_traj = |doc_title: Option<&str>| Trajectory {
        schema_version: TRAJECTORY_SCHEMA_VERSION,
        id: "ui_replay_doc_title".to_owned(),
        title: "UI Replay Doc Title".to_owned(),
        description: "Verify doc_title tab rendering and strict UI action replay.".to_owned(),
        resolution: Some([1280, 720]),
        ui_scale: Some(1.0),
        motion_fps: Some(60),
        pace_wpm: None,
        theme: Some("light".to_owned()),
        tempo: Some(0.0),
        doc_title: doc_title.map(str::to_owned),
        initial_cst: None,
        steps: vec![
            TrajectoryStep {
                chapter: "01 Sim".to_owned(),
                title: "Switch to Simulation".to_owned(),
                narration: "Open Simulation workbench.".to_owned(),
                action: StudioAction::UiClick {
                    target_id: "rail.sim".to_owned(),
                },
                target_semantic_id: None,
                camera: None,
                duration_ms: 1_000,
                motion: Some(true),
                transition: None,
                assert: Some(StepAssertion {
                    workspace: Some("sim".to_owned()),
                    ..Default::default()
                }),
            },
            TrajectoryStep {
                chapter: "01 Sim".to_owned(),
                title: "Open Study Settings".to_owned(),
                narration: "Select Study Settings in the Simulation browser.".to_owned(),
                action: StudioAction::UiClick {
                    target_id: "sim.browser.study-settings".to_owned(),
                },
                target_semantic_id: None,
                camera: None,
                duration_ms: 1_000,
                motion: Some(true),
                transition: None,
                assert: Some(StepAssertion {
                    workspace: Some("sim".to_owned()),
                    ..Default::default()
                }),
            },
            TrajectoryStep {
                chapter: "01 Sim".to_owned(),
                title: "Choose Modal Study".to_owned(),
                narration: "Select Modal study from Study Type dropdown.".to_owned(),
                action: StudioAction::UiSelectOption {
                    trigger_id: "sim.study_kind".to_owned(),
                    option_id: "sim.study_kind.modal".to_owned(),
                },
                target_semantic_id: None,
                camera: None,
                duration_ms: 1_000,
                motion: Some(true),
                transition: None,
                assert: Some(StepAssertion {
                    workspace: Some("sim".to_owned()),
                    ..Default::default()
                }),
            },
            TrajectoryStep {
                chapter: "02 Motion".to_owned(),
                title: "Switch to Motion".to_owned(),
                narration: "Open Motion workbench.".to_owned(),
                action: StudioAction::UiClick {
                    target_id: "rail.motion".to_owned(),
                },
                target_semantic_id: None,
                camera: None,
                duration_ms: 1_000,
                motion: Some(true),
                transition: None,
                assert: Some(StepAssertion {
                    workspace: Some("motion".to_owned()),
                    ..Default::default()
                }),
            },
            TrajectoryStep {
                chapter: "02 Motion".to_owned(),
                title: "Open Motion Setup".to_owned(),
                narration: "Open the Motion Setup inspector.".to_owned(),
                action: StudioAction::UiClick {
                    target_id: "tool.motion-setup".to_owned(),
                },
                target_semantic_id: None,
                camera: None,
                duration_ms: 1_000,
                motion: Some(true),
                transition: None,
                assert: Some(StepAssertion {
                    workspace: Some("motion".to_owned()),
                    ..Default::default()
                }),
            },
            TrajectoryStep {
                chapter: "02 Motion".to_owned(),
                title: "Set Duration".to_owned(),
                narration: "Type 3.5 s into Duration and commit.".to_owned(),
                action: StudioAction::UiType {
                    target_id: "motion.duration".to_owned(),
                    text: "3.5".to_owned(),
                    submit: Some(true),
                },
                target_semantic_id: None,
                camera: None,
                duration_ms: 1_000,
                motion: Some(true),
                transition: None,
                assert: Some(StepAssertion {
                    workspace: Some("motion".to_owned()),
                    ..Default::default()
                }),
            },
            TrajectoryStep {
                chapter: "02 Motion".to_owned(),
                title: "Press Escape".to_owned(),
                narration: "Send Escape key.".to_owned(),
                action: StudioAction::UiKeyPress {
                    key: "Escape".to_owned(),
                },
                target_semantic_id: None,
                camera: None,
                duration_ms: 1_000,
                motion: Some(false),
                transition: None,
                assert: Some(StepAssertion {
                    workspace: Some("motion".to_owned()),
                    ..Default::default()
                }),
            },
        ],
    };

    let guard_custom = TempDirGuard(std::env::temp_dir().join(format!(
        "calibr_ui_replay_custom_title_{}",
        std::process::id()
    )));
    let guard_default = TempDirGuard(std::env::temp_dir().join(format!(
        "calibr_ui_replay_default_title_{}",
        std::process::id()
    )));
    let _ = fs::remove_dir_all(&guard_custom.0);
    let _ = fs::remove_dir_all(&guard_default.0);

    let report_custom = compile_trajectory(
        &make_ui_traj(Some("cantilever-beam.calibr")),
        &CompileTrajectoryOptions {
            out_dir: guard_custom.0.clone(),
            video: TrajectoryVideoMode::None,
            reference_frames_dir: None,
            strict_demo: true,
            tempo: None,
        },
    )?;
    assert!(
        report_custom.passed,
        "strict UI replay failed: {:?}",
        report_custom.steps
    );
    assert_eq!(report_custom.failed_steps, 0);
    assert_eq!(report_custom.total_steps, 7);
    for step in &report_custom.steps {
        verify_non_black_png(&guard_custom.0.join(&step.frame_path))?;
        assert_eq!(step.checks.get("action"), Some(&true));
    }

    let report_default = compile_trajectory(
        &make_ui_traj(None),
        &CompileTrajectoryOptions {
            out_dir: guard_default.0.clone(),
            video: TrajectoryVideoMode::None,
            reference_frames_dir: None,
            strict_demo: true,
            tempo: None,
        },
    )?;
    assert!(report_default.passed);

    let custom_png = fs::read(guard_custom.0.join(&report_custom.steps[0].frame_path))?;
    let default_png = fs::read(guard_default.0.join(&report_default.steps[0].frame_path))?;
    assert_ne!(
        custom_png, default_png,
        "custom trajectory.doc_title must update the rendered active tab label in TopBar"
    );
    Ok(())
}

#[test]
fn ai_closed_loop_optimize_1440p60_zero_tempo_clears_unmounted_cursor_and_shows_user_prompt()
-> Result<(), Box<dyn std::error::Error>> {
    let traj_path =
        repo_root().join("scenarios/tutorials/ai_closed_loop_optimize_1440p60.trajectory.json");
    let traj = Trajectory::from_json_str(&fs::read_to_string(&traj_path)?)?;
    let finish_idx = traj
        .steps
        .iter()
        .position(|s| {
            matches!(
                &s.action,
                StudioAction::UiClick { target_id } if target_id == "tool.finish-sketch"
            )
        })
        .ok_or("missing tool.finish-sketch step")?;
    let opt_idx = traj
        .steps
        .iter()
        .position(|s| matches!(s.action, StudioAction::AssistantOptimizeDesign { .. }))
        .ok_or("missing AssistantOptimizeDesign step")?;

    let guard = TempDirGuard(std::env::temp_dir().join(format!(
        "calibr_zero_tempo_cursor_prompt_{}",
        std::process::id()
    )));
    let _ = fs::remove_dir_all(&guard.0);
    let report = compile_trajectory_file(
        &traj_path,
        &CompileTrajectoryOptions {
            out_dir: guard.0.clone(),
            video: TrajectoryVideoMode::None,
            reference_frames_dir: None,
            strict_demo: true,
            tempo: Some(0.0),
        },
    )?;
    assert!(
        report.passed,
        "zero-tempo compile failed: {:?}",
        report.steps
    );

    // Build pointer-free state after Step 03 (`tool.finish-sketch`) and compare the `tool.mirror`
    // region against the compiled PNG to ensure no stale cursor overlaps `Mirror`.
    let mut clean_state = StudioState::blank();
    clean_state.apply_resolved_theme(calibr::view::ThemeMode::Light);
    clean_state.doc_title = "cantilever-beam.calibr".to_owned();
    if let Some(tab) = clean_state.open_tabs.first_mut() {
        tab.title = "cantilever-beam.calibr".to_owned();
    }
    let init_m = compute_layout(&clean_state, 1280, 720);
    clean_state.set_viewport_size(init_m.viewport_rect[2], init_m.viewport_rect[3]);
    let mut clean_renderer = PersistentStudioRenderer::new(&clean_state, 1280, 720, 2.0)?;
    for step in &traj.steps[..=finish_idx] {
        replay_action_via_renderer(&mut clean_renderer, &mut clean_state, &step.action)?;
        if let Some(cam) = &step.camera {
            apply_trajectory_camera(&mut clean_state, cam)?;
        }
    }
    let clean_rgba = clean_renderer
        .render_frame(&clean_state, false, None)?
        .to_vec();
    let mirror_rect = clean_renderer
        .element_rect_physical("tool.mirror")
        .ok_or("missing tool.mirror after finishing sketch")?;

    let step3_png = fs::read(guard.0.join(&report.steps[finish_idx].frame_path))?;
    let dec = png::Decoder::new(Cursor::new(&step3_png));
    let mut reader = dec.read_info()?;
    let mut step3_rgba = vec![0u8; reader.output_buffer_size().ok_or("PNG buffer overflow")?];
    let info = reader.next_frame(&mut step3_rgba)?;
    let (w, h) = (info.width as usize, info.height as usize);
    let x0 = (mirror_rect[0].floor().max(0.0) as usize).min(w);
    let y0 = (mirror_rect[1].floor().max(0.0) as usize).min(h);
    let x1 = ((mirror_rect[0] + mirror_rect[2]).ceil().max(0.0) as usize).min(w);
    let y1 = ((mirror_rect[1] + mirror_rect[3]).ceil().max(0.0) as usize).min(h);
    for y in y0..y1 {
        let row_start = (y * w + x0) * 4;
        let row_end = (y * w + x1) * 4;
        assert_eq!(
            &step3_rgba[row_start..row_end],
            &clean_rgba[row_start..row_end],
            "stale synthetic pointer leaked over tool.mirror at row {y}"
        );
    }

    // Build state at `opt_idx` WITHOUT calling `stage_assistant_optimize_prompt` and confirm
    // `step-XX.png` visually renders the user optimization prompt bubble inside the chat thread.
    let mut no_prompt_state = StudioState::blank();
    no_prompt_state.apply_resolved_theme(calibr::view::ThemeMode::Light);
    no_prompt_state.doc_title = "cantilever-beam.calibr".to_owned();
    if let Some(tab) = no_prompt_state.open_tabs.first_mut() {
        tab.title = "cantilever-beam.calibr".to_owned();
    }
    no_prompt_state.set_viewport_size(init_m.viewport_rect[2], init_m.viewport_rect[3]);
    let mut no_prompt_renderer = PersistentStudioRenderer::new(&no_prompt_state, 1280, 720, 2.0)?;
    for step in &traj.steps[..=opt_idx] {
        replay_action_via_renderer(&mut no_prompt_renderer, &mut no_prompt_state, &step.action)?;
        if let Some(cam) = &step.camera {
            apply_trajectory_camera(&mut no_prompt_state, cam)?;
        }
    }
    let no_prompt_rgba = no_prompt_renderer
        .render_frame(&no_prompt_state, false, None)?
        .to_vec();
    let opt_png = fs::read(guard.0.join(&report.steps[opt_idx].frame_path))?;
    let opt_dec = png::Decoder::new(Cursor::new(&opt_png));
    let mut opt_reader = opt_dec.read_info()?;
    let mut opt_rgba = vec![
        0u8;
        opt_reader
            .output_buffer_size()
            .ok_or("PNG buffer overflow")?
    ];
    let opt_info = opt_reader.next_frame(&mut opt_rgba)?;
    assert_eq!(opt_info.width, 2560);
    assert_eq!(opt_info.height, 1440);
    // The upper region of `.copilot-scroll-chat` (around y=170..260, x=1100..1860 physical)
    // must differ from prompt-less output when the user optimization bubble renders.
    let mut chat_diff_pixels = 0usize;
    for y in 160..280 {
        for x in 1100..1860 {
            let off = (y * 2560 + x) * 4;
            if opt_rgba[off..off + 3] != no_prompt_rgba[off..off + 3] {
                chat_diff_pixels += 1;
            }
        }
    }
    assert!(
        chat_diff_pixels > 200,
        "expected user optimization prompt bubble pixels at tempo=0.0, got diff={chat_diff_pixels}"
    );
    Ok(())
}

#[test]
fn concentric_fastener_mate_viewport_pick_choreography_seats_with_zero_interference()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::state::PartCollectorTarget;

    let mut state = StudioState::blank();
    state
        .open_sample("mounting-bracket")
        .map_err(|e| format!("open sample failed: {e}"))?;
    state.scene.camera.eye = [145.0, -105.0, 90.0];
    state.scene.camera.target = [48.0, 0.0, 22.0];
    state.scene.camera.up = [0.0, 0.0, 1.0];
    let _ = state.insert_hardware_fastener("ISO 4762 SHCS", "M10", 25.0)?;
    state.set_workspace(WorkspaceMode::Assembly);
    state.open_tool_setup(crate::state::ToolSetupKind::AssemblyMate);
    let metrics = compute_layout(&state, 1280, 720);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let mut renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;

    let sched = StepSchedule {
        start_ticks: 0,
        total_ticks: 9_000 * MIN_TICK_UNIT,
        frame_ticks: 1_000,
        glide_ticks: 450 * MIN_TICK_UNIT,
        click_ticks: 650 * MIN_TICK_UNIT,
        camera_ticks: 0,
        hold_ticks: 7_900 * MIN_TICK_UNIT,
        tempo: 1.0,
    };

    let mut saw_collector_a = false;
    let out_a = run_mate_body_pick_choreography(
        &mut renderer,
        &mut state,
        1280,
        720,
        1.0,
        sched,
        "tool_setup.collector.mate_a",
        PartCollectorTarget::MateFrameA,
        "Bearing Clamp",
        None,
        |_rgba, _fticks, st, _ptr| {
            if st.active_part_collector == Some(PartCollectorTarget::MateFrameA) {
                saw_collector_a = true;
            }
            Ok(())
        },
    )?;
    assert!(saw_collector_a);
    assert!(out_a.spent_ticks > 0);

    let mut saw_collector_b = false;
    let out_b = run_mate_body_pick_choreography(
        &mut renderer,
        &mut state,
        1280,
        720,
        1.0,
        sched,
        "tool_setup.collector.mate_b",
        PartCollectorTarget::MateFrameB,
        "ISO4762-M10-25",
        out_a.end_pointer,
        |_rgba, _fticks, st, _ptr| {
            if st.active_part_collector == Some(PartCollectorTarget::MateFrameB) {
                saw_collector_b = true;
            }
            Ok(())
        },
    )?;
    assert!(saw_collector_b);
    assert!(out_b.spent_ticks > 0);

    let _ = renderer.ui_select_popover_option(
        "tool_setup.mate_kind",
        "tool_setup.mate_kind.concentric",
        &mut state,
    )?;
    let _ = renderer.ui_click_id("tool_setup.apply", &mut state)?;
    let report = state.assembly_check_interference()?;
    assert!(
        report.interferences.is_empty(),
        "expected 0 interference hits after concentric seating, got {:?}",
        report.interferences
    );
    Ok(())
}
