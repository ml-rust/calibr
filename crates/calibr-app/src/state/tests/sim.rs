//! Simulation and FEA state tests.

use calibr::model::BodyId;
use calibr::view::{FeaPlotMode, ShadingMode};
use calibr_axp::StudioAction;

use crate::error::AppError;
use crate::state::fea_solve::select_boundary_nodes_with_box;
use crate::state::{
    InspectorPanel, SimCollectorTarget, SimSetupState, StudioState, WorkspaceMode,
    extract_face_boundary_box,
};

#[test]
fn live_fea_populates_vertex_scalars_and_positive_von_mises_legend() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    state.sim_set_fixed_support(Some("X-min"), None)?;
    state.sim_set_load(Some([0.0, 0.0, -1000.0]), Some("X-max"), None)?;

    let peak_mpa = state.run_live_fea()?;
    assert!(
        peak_mpa.is_finite() && peak_mpa > 0.0,
        "expected positive peak Von Mises stress, got {peak_mpa}"
    );

    let legend =
        state.scene.scalar_legend.as_ref().ok_or_else(|| {
            AppError::Render("missing scalar_legend after run_live_fea".to_string())
        })?;
    assert_eq!(legend.title, "VON MISES");
    assert_eq!(legend.unit, "MPa");
    assert!(legend.max_val > 0.0);
    assert!(legend.safety_factor.is_some());

    for body in state.scene.bodies.values().filter(|b| b.visible) {
        let scalars = body.vertex_scalars.as_ref().ok_or_else(|| {
            AppError::Render("missing vertex_scalars after run_live_fea".to_string())
        })?;
        assert_eq!(scalars.len(), body.mesh.welded_positions.len());
        assert!(scalars.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(scalars.iter().copied().fold(0.0_f32, f32::max) > 0.0);
    }
    Ok(())
}

#[test]
fn configurable_sim_setup_scales_fea_stress_and_populates_gpu_overlay_arrows()
-> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;

    // Run FEA with Aluminum 6061-T6, -1000 N
    state.sim_set_fixed_support(Some("X-min"), None)?;
    state.sim_set_load(Some([0.0, 0.0, -1000.0]), Some("X-max"), None)?;
    let peak_1x = state.run_live_fea()?;
    assert!(peak_1x > 0.0);
    assert!(!state.overlay_3d_lines.is_empty());

    // Double the load and switch to Steel 1045 -> linear elastic peak VM stress doubles (~2x)
    state.sim_setup = SimSetupState::steel_1045();
    state.sim_set_fixed_support(Some("X-min"), None)?;
    state.sim_set_load(Some([0.0, 0.0, -2000.0]), Some("X-max"), None)?;
    let (nodes, elems) = state.sim_generate_mesh()?;
    assert!(nodes >= 4 && elems >= 1);

    let peak_2x = state.run_live_fea()?;
    assert!(
        peak_2x > peak_1x * 1.5,
        "expected doubling load to increase peak VM stress (1x={peak_1x}, 2x={peak_2x})"
    );
    assert!(
        state.sketch_dof_label.starts_with("FEA · SF "),
        "unexpected FEA status label: {}",
        state.sketch_dof_label
    );
    assert_eq!(state.sim_setup.material_name, "Steel 1045");
    Ok(())
}

#[test]
fn select_boundary_nodes_maps_picked_face_instead_of_x_fallback() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    let body = state
        .scene
        .bodies
        .get(&BodyId(1))
        .ok_or_else(|| AppError::Render("missing Body 1".to_string()))?;

    // Find the top Z-max face index on the 80x40x16 box (centroid z ~= 16 mm, x ~= 40 mm).
    let mut top_face_idx = None;
    for (tri, fid) in body
        .mesh
        .welded_triangles
        .iter()
        .zip(body.mesh.triangle_faces.iter())
    {
        let z_avg = (body.mesh.welded_positions[tri[0]][2]
            + body.mesh.welded_positions[tri[1]][2]
            + body.mesh.welded_positions[tri[2]][2])
            / 3.0;
        if (z_avg - 16.0).abs() < 0.1 {
            top_face_idx = Some(fid.index());
            break;
        }
    }
    let face_idx =
        top_face_idx.ok_or_else(|| AppError::Render("missing top Z face".to_string()))?;
    let nodes = vec![
        [0.0, 20.0, 0.0],   // X-min, Z=0 (would be selected by X-min fallback)
        [0.0, 20.0, 8.0],   // X-min, Z=8
        [40.0, 20.0, 16.0], // Top face center (Z=16)
        [60.0, 10.0, 16.0], // Top face (Z=16)
        [20.0, 30.0, 16.0], // Top face (Z=16)
    ];
    let set_name = format!("Face {face_idx} (Body 1)");
    let mapped = select_boundary_nodes_with_box(
        &nodes,
        &set_name,
        true,
        extract_face_boundary_box(&state.scene, &set_name),
    );
    assert!(mapped.contains(&2));
    assert!(mapped.contains(&3));
    assert!(mapped.contains(&4));
    assert!(
        !mapped.contains(&0),
        "picked Z-max face must not silently fall back to X-min node 0"
    );
    Ok(())
}

#[test]
fn matlr_builtin_presets_populate_sim_setup_state_and_studies() {
    let presets = SimSetupState::available_presets();
    assert_eq!(
        presets.len(),
        20,
        "expected all 20 built-in matlr solid presets"
    );
    for slug in [
        "al_6061_t6",
        "steel_1045",
        "pla_fdm",
        "petg_fdm",
        "ti_6al_4v",
        "silicone_60a",
    ] {
        let mut setup = SimSetupState::default();
        assert!(
            setup.apply_matlr_preset(slug),
            "expected matlr preset '{slug}' to apply cleanly"
        );
        assert_eq!(setup.material_id, slug);
        assert!(setup.youngs_modulus_mpa > 0.0);
        assert!(setup.yield_mpa > 0.0);
    }
}

#[test]
fn side_mirror_housing_sample_evaluates_and_analyzes_mold_draft_cleanly() -> Result<(), AppError> {
    let mut state = StudioState::with_start_hub();
    state.open_sample("side-mirror-housing")?;
    let report = state.run_mold_tooling_analysis()?;
    assert!(report.core_area_mm2 > 0.0);
    assert!(report.cavity_area_mm2 > 0.0);
    assert!(!state.overlay_3d_lines.is_empty());
    assert_eq!(state.scene.shading, ShadingMode::DraftAngle);
    Ok(())
}

#[test]
fn fea_fp64_reactions_instant_fos_plot_switch_and_stress_probe() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    state.sim_set_fixed_support(Some("X-min"), None)?;
    state.sim_set_load(Some([0.0, 0.0, -1000.0]), Some("X-max"), None)?;

    let peak_vm = state.run_live_fea()?;
    assert!(peak_vm.is_finite() && peak_vm > 0.0);

    let reaction = state.sim_setup.total_reaction_n.ok_or_else(|| {
        AppError::Render("missing total_reaction_n after run_live_fea".to_string())
    })?;
    assert!(reaction.iter().all(|v| v.is_finite()));

    let balance_res = state.sim_setup.reaction_balance_residual_n.ok_or_else(|| {
        AppError::Render("missing reaction_balance_residual_n after run_live_fea".to_string())
    })?;
    assert!(
        balance_res.is_finite() && balance_res < 1e-4,
        "expected reaction balance residual < 1e-4 N, got {balance_res}"
    );

    let min_fos = state
        .sim_setup
        .min_fos
        .ok_or_else(|| AppError::Render("missing min_fos after run_live_fea".to_string()))?;
    assert!(
        min_fos.is_finite() && min_fos > 0.0,
        "expected min_fos > 0.0, got {min_fos}"
    );
    assert!(state.sim_setup.last_fea_mesh.is_some());
    assert!(state.sim_setup.last_fea_result.is_some());

    let vm_scalars = state
        .scene
        .bodies
        .values()
        .find(|b| b.visible)
        .and_then(|b| b.vertex_scalars.clone())
        .ok_or_else(|| AppError::Render("missing initial Von Mises vertex_scalars".to_string()))?;

    // Switch plot mode to FactorOfSafety instantaneously without re-solving.
    state.sim_setup.plot_mode = FeaPlotMode::FactorOfSafety;
    state.apply_fea_post_settings();
    assert_eq!(state.scene.fea_post.plot_mode, FeaPlotMode::FactorOfSafety);
    let legend =
        state.scene.scalar_legend.as_ref().ok_or_else(|| {
            AppError::Render("missing scalar_legend after FOS switch".to_string())
        })?;
    assert_eq!(legend.title, "FACTOR OF SAFETY");
    assert_eq!(legend.unit, "FOS");

    let fos_scalars = state
        .scene
        .bodies
        .values()
        .find(|b| b.visible)
        .and_then(|b| b.vertex_scalars.clone())
        .ok_or_else(|| AppError::Render("missing FOS vertex_scalars".to_string()))?;
    assert_eq!(fos_scalars.len(), vm_scalars.len());
    assert_ne!(
        fos_scalars, vm_scalars,
        "expected FactorOfSafety plot mode to remap body.vertex_scalars without re-solving"
    );

    // Probe exact barycentric stress at the mesh centroid.
    let (bmin, bmax) = state
        .scene
        .bounding_box()
        .ok_or_else(|| AppError::Render("missing scene bounding box for probe".to_string()))?;
    let mid = [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        0.5 * (bmin[2] + bmax[2]),
    ];
    let probe = state
        .probe_stress_at_point(mid)
        .ok_or_else(|| AppError::Render("probe_stress_at_point returned None".to_string()))?;
    assert!(probe.von_mises_mpa.is_finite() && probe.von_mises_mpa >= 0.0);
    assert!(probe.displacement_mag_mm.is_finite() && probe.displacement_mag_mm >= 0.0);
    assert!(
        probe
            .factor_of_safety
            .is_some_and(|f| f.is_finite() && f > 0.0)
    );
    assert_eq!(state.sim_setup.last_probe, Some(probe));
    Ok(())
}

#[test]
fn leaving_sim_closes_sim_setup_and_clears_overlay_arrows_via_workspace_set_and_drawing_generate()
-> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;

    // 1. WorkspaceSet from Sim -> Drawing closes SimSetup and clears sim arrow overlays.
    let _ = state.dispatch_action(&StudioAction::WorkspaceSet {
        workspace: "simulation".to_owned(),
    })?;
    state.sim_set_fixed_support(Some("X-min"), None)?;
    state.sim_set_load(Some([0.0, 0.0, -1000.0]), Some("X-max"), None)?;
    let _ = state.run_live_fea()?;
    assert_eq!(state.workspace, WorkspaceMode::Sim);
    assert_eq!(state.inspector, InspectorPanel::SimSetup);
    assert!(!state.overlay_3d_lines.is_empty());

    let _ = state.dispatch_action(&StudioAction::WorkspaceSet {
        workspace: "drawing".to_owned(),
    })?;
    assert_eq!(state.workspace, WorkspaceMode::Drawing);
    assert_eq!(state.inspector, InspectorPanel::Hidden);
    assert!(state.overlay_3d_lines.is_empty());
    assert!(state.sim_mesh_wireframe_lines.is_empty());
    assert!(state.colored_callouts.is_empty());

    // 2. Direct DrawingGenerate from Sim (with SimSetup open) also closes SimSetup and clears arrows.
    let _ = state.dispatch_action(&StudioAction::WorkspaceSet {
        workspace: "simulation".to_owned(),
    })?;
    let _ = state.run_live_fea()?;
    assert_eq!(state.workspace, WorkspaceMode::Sim);
    assert_eq!(state.inspector, InspectorPanel::SimSetup);
    assert!(!state.overlay_3d_lines.is_empty());

    let _ = state.dispatch_action(&StudioAction::DrawingGenerate {
        include_section: false,
        include_dims: Some(true),
        show_title_block: Some(true),
        export_format: None,
        export_path: None,
    })?;
    assert_eq!(state.workspace, WorkspaceMode::Drawing);
    assert_eq!(state.inspector, InspectorPanel::Hidden);
    assert!(state.overlay_3d_lines.is_empty());
    assert!(state.sim_mesh_wireframe_lines.is_empty());
    assert!(state.colored_callouts.is_empty());
    Ok(())
}

#[test]
fn l_bracket_x_max_load_anchor_lands_on_flange_with_arrow_wings_and_tet4_wireframe()
-> Result<(), AppError> {
    let mut state = StudioState::default();
    let l_bracket_cst = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"LBracket\"\n",
        "feature 1 extrude \"L-Flange\" body=1 {\n",
        "    plane = xz\n",
        "    points = [[0 mm, 0 mm], [80 mm, 0 mm], [80 mm, 10 mm], [12 mm, 10 mm], [12 mm, 60 mm], [0 mm, 60 mm]]\n",
        "    distance = 40 mm\n",
        "}\n",
    );
    state
        .dispatch_action(&StudioAction::DocApplyCst {
            cst_source: l_bracket_cst.to_owned(),
        })
        .map_err(|e| AppError::Render(e.to_string()))?;

    state.set_workspace(WorkspaceMode::Sim);
    state.sim_set_fixed_support(Some("X-min"), None)?;
    state.sim_set_load(Some([0.0, 0.0, -1000.0]), Some("X-max"), None)?;
    state.update_sim_overlay_arrows();

    let red_lines: Vec<_> = state
        .overlay_3d_lines
        .iter()
        .filter(|l| l.color[0] > 0.7 && l.color[1] < 0.35)
        .collect();
    assert!(
        red_lines.len() >= 5,
        "expected shaft + 4 arrowhead wings (>= 5 segments), got {}",
        red_lines.len()
    );
    // Arrow tip sits at x ~= 80+pad, z <= 10.0 on the horizontal flange (never mid-air z = 30.0).
    let tip = red_lines[0].end;
    assert!(
        tip[0] >= 79.0 && tip[2] <= 10.0,
        "expected X-max arrow tip on horizontal flange (x>=79, z<=10), got {tip:?}"
    );
    assert!(
        state
            .colored_callouts
            .iter()
            .any(|((_, _, _, lbl), _)| lbl == "-1000 N"),
        "expected '-1000 N' callout in {:?}",
        state.colored_callouts
    );

    // SimGenerateMesh populates persistent Tet4 wireframe outside overlay_3d_lines.
    let (nodes, elems) = state.sim_generate_mesh()?;
    assert!(nodes >= 4 && elems >= 1);
    assert!(
        !state.sim_mesh_wireframe_lines.is_empty(),
        "expected non-empty sim_mesh_wireframe_lines after sim_generate_mesh"
    );

    // Solving clears pre-solve wireframe overlay cleanly while keeping arrows.
    let _ = state.run_live_fea()?;
    assert!(
        state.sim_mesh_wireframe_lines.is_empty(),
        "expected sim_mesh_wireframe_lines to clear when FEA contours apply"
    );
    assert!(!state.overlay_3d_lines.is_empty());

    // Re-meshing then leaving Sim clears wireframe, arrows, and callouts.
    let _ = state.sim_generate_mesh()?;
    assert!(!state.sim_mesh_wireframe_lines.is_empty());
    state.set_workspace(WorkspaceMode::Drawing);
    assert!(state.sim_mesh_wireframe_lines.is_empty());
    assert!(state.overlay_3d_lines.is_empty());
    assert!(state.colored_callouts.is_empty());
    Ok(())
}

#[test]
fn sim_setup_defaults_unassigned_blocks_solve_until_set_and_routes_collector_face_picks()
-> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;

    // Fresh SimSetupState has empty fixed_set and load_set (no silent pre-selection).
    assert!(state.sim_setup.fixed_set.is_empty());
    assert!(state.sim_setup.load_set.is_empty());

    // Running FEA before setting BCs returns a clear error and focuses Fixed collector.
    let err = state.run_live_fea();
    assert!(err.is_err());
    assert_eq!(state.active_sim_collector, Some(SimCollectorTarget::Fixed));
    assert!(state.toast.as_ref().is_some_and(|(is_err, _)| *is_err));

    // Clicking a 3D face while active_sim_collector is Fixed assigns fixed_set via pick_at.
    state.set_workspace(WorkspaceMode::Sim);
    state.open_sim_setup_inspector();
    state.active_sim_collector = Some(SimCollectorTarget::Fixed);
    let (w, h) = state.viewport_size;
    state.pick_at(f64::from(w) * 0.5, f64::from(h) * 0.5);
    assert!(
        state.sim_setup.fixed_set.starts_with("Face "),
        "expected pick_at to populate fixed_set chip, got `{}`",
        state.sim_setup.fixed_set
    );
    assert_eq!(state.active_sim_collector, None);

    // Clicking a 3D face while active_sim_collector is Load assigns load_set via pick_at.
    state.active_sim_collector = Some(SimCollectorTarget::Load);
    state.pick_at(f64::from(w) * 0.55, f64::from(h) * 0.45);
    assert!(
        state.sim_setup.load_set.starts_with("Face "),
        "expected pick_at to populate load_set chip, got `{}`",
        state.sim_setup.load_set
    );
    assert_eq!(state.active_sim_collector, None);

    // Clearing the chip resets to empty string and removes callouts.
    state.sim_setup.fixed_set.clear();
    state.sim_setup.load_set.clear();
    state.update_sim_overlay_arrows();
    assert!(state.overlay_3d_lines.is_empty());
    assert!(state.colored_callouts.is_empty());
    Ok(())
}
