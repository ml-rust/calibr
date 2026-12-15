//! Simulation and FEA state tests.

use std::collections::BTreeSet;

use calibr::model::{BodyId, CstDocument};
use calibr::view::{FeaPlotMode, OverlayPrimitive, ShadingMode};
use calibr_axp::StudioAction;

use crate::document::CommandHistory;
use crate::error::AppError;
use crate::state::fea_solve::select_boundary_nodes_with_box;
use crate::state::{
    InspectorPanel, SimCollectorTarget, SimSetupState, StudioState, WorkspaceMode,
    collect_coplanar_extremal_faces, extract_face_boundary_box, face_geometry_metrics,
};
use crate::viewport_bridge::{ViewportSnapshot, build_overlay_scene};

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
    assert!(!state.scene.overlay_meshes.is_empty());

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
    assert!(!state.scene.overlay_meshes.is_empty());

    let _ = state.dispatch_action(&StudioAction::WorkspaceSet {
        workspace: "drawing".to_owned(),
    })?;
    assert_eq!(state.workspace, WorkspaceMode::Drawing);
    assert_eq!(state.inspector, InspectorPanel::Hidden);
    assert!(state.overlay_3d_lines.is_empty());
    assert!(state.scene.overlay_meshes.is_empty());
    assert!(state.sim_mesh_wireframe_lines.is_empty());
    assert!(state.colored_callouts.is_empty());

    // 2. Direct DrawingGenerate from Sim (with SimSetup open) also closes SimSetup and clears arrows.
    let _ = state.dispatch_action(&StudioAction::WorkspaceSet {
        workspace: "simulation".to_owned(),
    })?;
    let _ = state.run_live_fea()?;
    assert_eq!(state.workspace, WorkspaceMode::Sim);
    assert_eq!(state.inspector, InspectorPanel::SimSetup);
    assert!(!state.scene.overlay_meshes.is_empty());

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
    assert!(state.scene.overlay_meshes.is_empty());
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

    let red_mesh = state
        .scene
        .overlay_meshes
        .iter()
        .find(|m| m.color[0] > 0.7 && m.color[1] < 0.35 && m.color[3] >= 0.99)
        .ok_or_else(|| AppError::Render("missing opaque red load arrow mesh".to_owned()))?;
    assert!(
        !red_mesh.indices.is_empty(),
        "expected non-empty solid load arrow triangles"
    );
    // Arrow tip sits at x ~= 80+pad, z <= 10.0 on the horizontal flange (never mid-air z = 30.0).
    let min_z = red_mesh
        .positions
        .iter()
        .filter(|p| p[0] >= 79.0)
        .map(|p| p[2])
        .fold(f64::INFINITY, f64::min);
    assert!(
        min_z <= 10.5,
        "expected X-max arrow tip on horizontal flange (x>=79, z<=10.5), got min_z={min_z}"
    );
    assert!(
        state
            .colored_callouts
            .iter()
            .any(|((_, _, _, lbl), _)| lbl == "1000 N · Global −Z · Total"),
        "expected '1000 N · Global −Z · Total' callout in {:?}",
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
    assert!(!state.scene.overlay_meshes.is_empty());

    // Re-meshing then leaving Sim clears wireframe, arrows, and callouts.
    let _ = state.sim_generate_mesh()?;
    assert!(!state.sim_mesh_wireframe_lines.is_empty());
    state.set_workspace(WorkspaceMode::Drawing);
    assert!(state.sim_mesh_wireframe_lines.is_empty());
    assert!(state.overlay_3d_lines.is_empty());
    assert!(state.scene.overlay_meshes.is_empty());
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

#[test]
fn sim_load_kind_assemblies_and_3d_fbd_glyphs_verify_physics() -> Result<(), AppError> {
    use crate::state::fea_solve::{build_bcs_and_loads_for_mesh_with_geom, face_geometry_metrics};
    use crate::state::{SimLoadDirection, SimLoadKind, SimSetupState};

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    state.set_workspace(WorkspaceMode::Sim);
    state.sim_setup.fixed_set = "X-min".to_owned();
    state.sim_setup.load_set = "X-max".to_owned();
    state.sim_setup.load_force_n = [0.0, 0.0, -1000.0];
    state.sim_setup.load_pressure_mpa = 2.0;
    state.sim_setup.load_torque_nm = 12.0;

    let geom = face_geometry_metrics(&state.scene, "X-max")
        .ok_or_else(|| AppError::Render("missing X-max face geometry".to_owned()))?;
    assert!(geom.area_mm2 > 1.0);
    assert!(!geom.perimeter_edges.is_empty());

    // Synthetic regular 3x3 face mesh on X-max plane (x = geom.centroid[0]) + fixed X-min nodes.
    let mut nodes: Vec<[f64; 3]> = vec![
        [0.0, -10.0, -5.0],
        [0.0, 10.0, -5.0],
        [0.0, -10.0, 5.0],
        [0.0, 10.0, 5.0],
    ];
    for iy in [-10.0_f64, 0.0, 10.0] {
        for iz in [-5.0_f64, 0.0, 5.0] {
            nodes.push([
                geom.centroid[0],
                geom.centroid[1] + iy,
                geom.centroid[2] + iz,
            ]);
        }
    }

    // 1. DistributedForce: equal split across all 9 load nodes + multi-arrow 3D FBD (>= 9*5 + 8 envelope lines).
    let mut setup = SimSetupState {
        fixed_set: "X-min".to_owned(),
        load_set: "X-max".to_owned(),
        load_kind: SimLoadKind::DistributedForce,
        load_direction: SimLoadDirection::GlobalNegZ,
        load_force_n: [0.0, 0.0, -900.0],
        ..SimSetupState::default()
    };
    let (_, _, _, dist_loads) =
        build_bcs_and_loads_for_mesh_with_geom(&nodes, &setup, None, None, Some(geom.clone()));
    assert_eq!(dist_loads.len(), 9);
    let dist_sum: [f64; 3] = dist_loads.iter().fold([0.0; 3], |a, l| {
        [
            a[0] + l.force_n[0],
            a[1] + l.force_n[1],
            a[2] + l.force_n[2],
        ]
    });
    assert!((dist_sum[2] + 900.0).abs() < 1e-6);

    state.sim_setup.load_kind = SimLoadKind::DistributedForce;
    state.update_sim_overlay_arrows();
    let dist_tris: usize = state
        .scene
        .overlay_meshes
        .iter()
        .filter(|m| m.color[0] > 0.7 && m.color[3] >= 0.99)
        .map(|m| m.indices.len())
        .sum();
    assert!(
        state
            .colored_callouts
            .first()
            .is_some_and(|((_, _, _, lbl), _)| lbl == "1000 N · Global −Z · Total"),
        "expected '1000 N · Global −Z · Total' callout, got {:?}",
        state.colored_callouts
    );

    // 2. Pressure: F_total = p_mpa * area_mm2 * (-normal).
    setup.load_kind = SimLoadKind::Pressure;
    setup.load_pressure_mpa = 2.5;
    let (_, _, _, press_loads) =
        build_bcs_and_loads_for_mesh_with_geom(&nodes, &setup, None, None, Some(geom.clone()));
    assert_eq!(press_loads.len(), 9);
    let press_sum: [f64; 3] = press_loads.iter().fold([0.0; 3], |a, l| {
        [
            a[0] + l.force_n[0],
            a[1] + l.force_n[1],
            a[2] + l.force_n[2],
        ]
    });
    let expected_mag = 2.5 * geom.area_mm2;
    let got_mag =
        (press_sum[0] * press_sum[0] + press_sum[1] * press_sum[1] + press_sum[2] * press_sum[2])
            .sqrt();
    assert!((got_mag - expected_mag).abs() < 1e-6);
    assert!(
        press_sum[0] * geom.normal[0]
            + press_sum[1] * geom.normal[1]
            + press_sum[2] * geom.normal[2]
            < 0.0,
        "pressure must act inward along -normal"
    );

    // 3. PointForce: concentrated force on single node nearest centroid + fewer glyph lines than Distributed.
    setup.load_kind = SimLoadKind::PointForce;
    setup.load_force_n = [0.0, 0.0, -500.0];
    let (_, _, _, pt_loads) =
        build_bcs_and_loads_for_mesh_with_geom(&nodes, &setup, None, None, Some(geom.clone()));
    assert_eq!(pt_loads.len(), 1);
    assert_eq!(pt_loads[0].force_n, [0.0, 0.0, -500.0]);
    let closest_pos = nodes[pt_loads[0].node];
    assert!(
        (closest_pos[1] - geom.centroid[1]).abs() < 1e-6
            && (closest_pos[2] - geom.centroid[2]).abs() < 1e-6
    );

    state.sim_setup.load_kind = SimLoadKind::PointForce;
    state.update_sim_overlay_arrows();
    let pt_tris: usize = state
        .scene
        .overlay_meshes
        .iter()
        .filter(|m| m.color[0] > 0.7 && m.color[3] >= 0.99)
        .map(|m| m.indices.len())
        .sum();
    assert!(
        dist_tris > pt_tris,
        "expected multi-arrow distributed FBD ({dist_tris} tris) to emit more load triangles than single-arrow PointForce ({pt_tris} tris)"
    );
    assert!(
        state
            .colored_callouts
            .first()
            .is_some_and(|((_, _, _, lbl), _)| lbl.contains("Point")),
    );

    // 4. Torque: zero net force + exact moment M_nmm * n around centroid.
    setup.load_kind = SimLoadKind::Torque;
    setup.load_torque_nm = 15.0;
    let (_, _, _, torque_loads) =
        build_bcs_and_loads_for_mesh_with_geom(&nodes, &setup, None, None, Some(geom.clone()));
    assert_eq!(torque_loads.len(), 9);
    let mut net_f = [0.0_f64; 3];
    let mut net_m = [0.0_f64; 3];
    for load in &torque_loads {
        let p = nodes[load.node];
        let r = [
            p[0] - geom.centroid[0],
            p[1] - geom.centroid[1],
            p[2] - geom.centroid[2],
        ];
        let f = load.force_n;
        net_f[0] += f[0];
        net_f[1] += f[1];
        net_f[2] += f[2];
        net_m[0] += r[1] * f[2] - r[2] * f[1];
        net_m[1] += r[2] * f[0] - r[0] * f[2];
        net_m[2] += r[0] * f[1] - r[1] * f[0];
    }
    let net_f_norm = (net_f[0] * net_f[0] + net_f[1] * net_f[1] + net_f[2] * net_f[2]).sqrt();
    assert!(
        net_f_norm < 1e-8,
        "Torque couple must have zero net force, got {net_f_norm}"
    );
    let axial_moment_nmm =
        net_m[0] * geom.normal[0] + net_m[1] * geom.normal[1] + net_m[2] * geom.normal[2];
    assert!(
        (axial_moment_nmm - 15_000.0).abs() < 1e-5,
        "Torque axial moment must equal 15000 N*mm, got {axial_moment_nmm}"
    );

    state.sim_setup.load_kind = SimLoadKind::Torque;
    state.update_sim_overlay_arrows();
    assert!(
        state
            .colored_callouts
            .first()
            .is_some_and(|((_, _, _, lbl), _)| lbl.contains("Torque")),
    );
    Ok(())
}

#[test]
fn material_catalog_populates_matlr_properties_and_filters_by_category_and_search()
-> Result<(), AppError> {
    let catalog = SimSetupState::material_catalog();
    assert!(!catalog.is_empty());

    let al = catalog
        .iter()
        .find(|entry| entry.slug == "al_6061_t6")
        .ok_or_else(|| AppError::Render("missing al_6061_t6 in matlr catalog".to_owned()))?;
    assert_eq!(al.category_group, "metals");
    assert!(al.youngs_modulus_mpa > 60_000.0);
    assert!((0.2..0.45).contains(&al.poissons_ratio));
    assert!(al.yield_mpa > 200.0);
    assert!(al.density_kg_m3 > 2_000.0);
    assert!(al.thermal_conductivity_w_mk > 100.0);
    assert!(al.cte_per_k > 1e-6);

    let metals = SimSetupState::filter_material_catalog(&catalog, "metals", "");
    assert!(!metals.is_empty());
    assert!(metals.iter().all(|e| e.category_group == "metals"));

    let polymers = SimSetupState::filter_material_catalog(&catalog, "polymers", "");
    assert!(polymers.iter().all(|e| e.category_group == "polymers"));
    assert!(
        !polymers.iter().any(|e| e.slug == "al_6061_t6"),
        "al_6061_t6 must not appear under polymers"
    );

    let search_hits = SimSetupState::filter_material_catalog(&catalog, "all", "6061");
    assert!(search_hits.iter().any(|e| e.slug == "al_6061_t6"));
    assert!(
        SimSetupState::filter_material_catalog(&catalog, "polymers", "6061").is_empty(),
        "category filter + search query must compose"
    );
    Ok(())
}

#[test]
fn sample_face_grid_adaptive_picks_aspect_counts_and_insets_18_percent() {
    use crate::state::fea::{fea_orthonormal_tangent_basis, sample_face_grid_adaptive};
    use crate::state::fea_solve::FaceLoadGeometry;

    let make_rect_face = |w: f64, h: f64| FaceLoadGeometry {
        centroid: [w * 0.5, h * 0.5, 0.0],
        normal: [0.0, 0.0, 1.0],
        area_mm2: w * h,
        bounds: ([0.0, 0.0, 0.0], [w, h, 0.0]),
        perimeter_edges: Vec::new(),
        triangles: vec![
            [[0.0, 0.0, 0.0], [w, 0.0, 0.0], [w, h, 0.0]],
            [[0.0, 0.0, 0.0], [w, h, 0.0], [0.0, h, 0.0]],
        ],
    };

    let normal = [0.0, 0.0, 1.0];
    let (tu, tv) = fea_orthonormal_tangent_basis(normal);

    // 40 x 10 narrow face -> (4, 1) = 4 points strictly inset >= 18% from all edges.
    let narrow = make_rect_face(40.0, 10.0);
    let narrow_pts = sample_face_grid_adaptive(&narrow, tu, tv, normal, 0.0);
    assert_eq!(narrow_pts.len(), 4);
    for p in &narrow_pts {
        assert!(
            p[0] >= 40.0 * 0.18 - 1e-6 && p[0] <= 40.0 * 0.82 + 1e-6,
            "narrow face sample x={} outside 18% inset",
            p[0]
        );
        assert!(
            p[1] >= 10.0 * 0.18 - 1e-6 && p[1] <= 10.0 * 0.82 + 1e-6,
            "narrow face sample y={} outside 18% inset",
            p[1]
        );
    }

    // 40 x 60 face -> (2, 3) = 6 points strictly inset >= 18% from all edges.
    let tall = make_rect_face(40.0, 60.0);
    let tall_pts = sample_face_grid_adaptive(&tall, tu, tv, normal, 0.0);
    assert_eq!(tall_pts.len(), 6);
    for p in &tall_pts {
        assert!(
            p[0] >= 40.0 * 0.18 - 1e-6 && p[0] <= 40.0 * 0.82 + 1e-6,
            "tall face sample x={} outside 18% inset",
            p[0]
        );
        assert!(
            p[1] >= 60.0 * 0.18 - 1e-6 && p[1] <= 60.0 * 0.82 + 1e-6,
            "tall face sample y={} outside 18% inset",
            p[1]
        );
    }
}

#[test]
fn rebuild_fea_overlay_glyphs_emits_solid_meshes_and_tints_and_clears_in_drawing()
-> Result<(), AppError> {
    use crate::viewport_bridge::ViewportSnapshot;

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    state.set_workspace(WorkspaceMode::Sim);
    state.sim_set_fixed_support(Some("X-min"), None)?;
    state.sim_set_load(Some([0.0, 0.0, -1000.0]), Some("Z-max"), None)?;
    state.rebuild_fea_overlay_glyphs();

    assert!(
        state.overlay_3d_lines.is_empty(),
        "expected FEA glyphs to use solid overlay_meshes instead of 1px wireframe lines"
    );
    let has_opaque_glyph = state
        .scene
        .overlay_meshes
        .iter()
        .any(|m| m.color[3] >= 0.99);
    let has_translucent_tint = state
        .scene
        .overlay_meshes
        .iter()
        .any(|m| m.color[3] < 0.99 && m.color[3] > 0.0);
    assert!(has_opaque_glyph, "expected opaque solid glyph mesh");
    assert!(has_translucent_tint, "expected translucent face tint mesh");

    for mesh in &state.scene.overlay_meshes {
        assert_eq!(mesh.positions.len(), mesh.normals.len());
        assert!(!mesh.indices.is_empty());
        for &[a, b, c] in &mesh.indices {
            assert!((a as usize) < mesh.positions.len());
            assert!((b as usize) < mesh.positions.len());
            assert!((c as usize) < mesh.positions.len());
        }
        for n in &mesh.normals {
            assert!(n.iter().all(|v| v.is_finite()));
        }
    }

    // ViewportSnapshot clears overlay_meshes when workspace is Drawing.
    state.workspace = WorkspaceMode::Drawing;
    let draw_snap = ViewportSnapshot::from_state(&state);
    assert!(draw_snap.scene.overlay_meshes.is_empty());

    // Switching workspace out of Sim also clears scene.overlay_meshes.
    state.workspace = WorkspaceMode::Sim;
    state.set_workspace(WorkspaceMode::Drawing);
    assert!(state.scene.overlay_meshes.is_empty());
    Ok(())
}

#[test]
fn tangential_load_arrows_anchor_on_x_max_face_with_tint_and_teal_outline() -> Result<(), AppError>
{
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    state.set_workspace(WorkspaceMode::Sim);
    let (bmin, bmax) = state
        .scene
        .bounding_box()
        .ok_or_else(|| AppError::Render("missing bounding box".to_owned()))?;

    state.sim_set_fixed_support(Some("X-min"), None)?;
    state.sim_set_load(Some([0.0, 0.0, -1000.0]), Some("X-max"), None)?;
    state.rebuild_fea_overlay_glyphs();

    let red_arrow_mesh = state
        .scene
        .overlay_meshes
        .iter()
        .find(|m| m.color[3] >= 0.99 && m.color[0] > 0.7 && m.color[1] < 0.3)
        .ok_or_else(|| AppError::Render("missing opaque red load arrow mesh".to_owned()))?;
    assert!(!red_arrow_mesh.positions.is_empty());

    let red_tint_mesh = state
        .scene
        .overlay_meshes
        .iter()
        .find(|m| m.color[0] > 0.8 && m.color[1] < 0.25 && m.color[3] > 0.18 && m.color[3] < 0.30)
        .ok_or_else(|| AppError::Render("missing translucent red face tint mesh".to_owned()))?;
    assert!(!red_tint_mesh.indices.is_empty());

    let teal_outline_mesh = state
        .scene
        .overlay_meshes
        .iter()
        .find(|m| {
            m.color[3] >= 0.99
                && m.color[0] < 0.10
                && (m.color[1] - 0.427).abs() < 0.05
                && (m.color[2] - 0.404).abs() < 0.05
        })
        .ok_or_else(|| AppError::Render("missing crisp teal perimeter outline mesh".to_owned()))?;
    assert!(!teal_outline_mesh.indices.is_empty());
    for pos in &teal_outline_mesh.positions {
        assert!(
            (pos[0] - (bmax[0] + 0.08)).abs() < 1e-4,
            "teal outline must lie flush on X-max+0.08 mm plane, got x={}",
            pos[0]
        );
    }
    for n in &teal_outline_mesh.normals {
        assert!(
            (n[0] - 1.0).abs() < 1e-4 && n[1].abs() < 1e-4 && n[2].abs() < 1e-4,
            "teal outline must use flat face-normal shading, got {n:?}"
        );
    }

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_z = f64::INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    for pos in &red_arrow_mesh.positions {
        min_x = min_x.min(pos[0]);
        max_x = max_x.max(pos[0]);
        min_z = min_z.min(pos[2]);
        max_z = max_z.max(pos[2]);
        if pos[2] >= bmin[2] {
            assert!(
                pos[0] > bmax[0] + 0.20,
                "red arrow shafts and anchor dots on X-max must sit strictly in front of teal border (x={}), got {}",
                bmax[0] + 0.08,
                pos[0]
            );
        }
    }
    assert!(
        max_x > bmax[0] && max_x <= bmax[0] + 2.5 && min_x >= bmax[0] - 1.5,
        "face-anchored tangential arrows should sit right on x_max={} (not floating 5-10mm out): [{min_x}, {max_x}]",
        bmax[0]
    );
    assert!(
        max_z < bmax[2] && min_z < bmin[2],
        "tangential -Z arrows should start at interior anchor dots below z_max={} and extend below z_min={}: [{min_z}, {max_z}]",
        bmax[2],
        bmin[2]
    );

    // Grazing-inward load (dot(dir, n) ~ -0.65 < -0.15) for both DistributedForce and PointForce
    // must keep all arrow vertices strictly outside the X-max face.
    for kind in [
        crate::state::SimLoadKind::DistributedForce,
        crate::state::SimLoadKind::PointForce,
    ] {
        state.sim_setup.loads[0].kind = kind;
        state.sim_setup.loads[0].direction = crate::state::SimLoadDirection::CustomVector;
        state.sim_setup.loads[0].force_n = [-650.0, 0.0, -760.0];
        state.sim_setup.sync_items_to_legacy();
        state.rebuild_fea_overlay_glyphs();

        let grazing_mesh = state
            .scene
            .overlay_meshes
            .iter()
            .find(|m| m.color[3] >= 0.99 && m.color[0] > 0.7 && m.color[1] < 0.3)
            .ok_or_else(|| AppError::Render("missing opaque red grazing arrow mesh".to_owned()))?;
        assert!(!grazing_mesh.positions.is_empty());
        for pos in &grazing_mesh.positions {
            assert!(
                pos[0] > bmax[0],
                "grazing {kind:?} arrow vertex x={} must stay strictly outside x_max={}",
                pos[0],
                bmax[0]
            );
        }
    }
    Ok(())
}

#[test]
fn multi_load_cantilever_superposition_through_sim_setup_state() -> Result<(), AppError> {
    use crate::state::{
        SimLoadDirection, SimLoadItem, SimLoadKind, SimSupportItem, SimSupportKind, SimTargetRegion,
    };

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    state.set_workspace(WorkspaceMode::Sim);

    // 1. Multi-item setup: Fixed on X-min + Pin on X-min (radial+tangential+axial) +
    //    DistributedForce [0, 0, -500] + upward slanted PointForce [0, 200, 300] + Torque 15 N*m on X-max.
    let (bmin, bmax) = state
        .scene
        .bounding_box()
        .ok_or_else(|| AppError::Render("missing bounding box".to_owned()))?;
    let x_max_center = [
        bmax[0],
        0.5 * (bmin[1] + bmax[1]),
        0.5 * (bmin[2] + bmax[2]),
    ];

    state.sim_setup.supports = vec![
        SimSupportItem {
            id: 1,
            name: "Clamp X-min".to_owned(),
            enabled: true,
            kind: SimSupportKind::Fixed,
            target: SimTargetRegion::Faces(vec!["X-min".to_owned()]),
            ..SimSupportItem::default()
        },
        SimSupportItem {
            id: 2,
            name: "Pin X-min".to_owned(),
            enabled: true,
            kind: SimSupportKind::Pin,
            target: SimTargetRegion::Faces(vec!["X-min".to_owned()]),
            radial_fixed: true,
            axial_fixed: true,
            tangential_fixed: false,
            axis_origin_mm: [
                bmin[0],
                0.5 * (bmin[1] + bmax[1]),
                0.5 * (bmin[2] + bmax[2]),
            ],
            axis_dir: [1.0, 0.0, 0.0],
            ..SimSupportItem::default()
        },
    ];
    state.sim_setup.loads = vec![
        SimLoadItem {
            id: 1,
            name: "Downward Tip Shear".to_owned(),
            enabled: true,
            kind: SimLoadKind::DistributedForce,
            target: SimTargetRegion::Faces(vec!["X-max".to_owned()]),
            direction: SimLoadDirection::GlobalNegZ,
            force_n: [0.0, 0.0, -500.0],
            ..SimLoadItem::default()
        },
        SimLoadItem {
            id: 2,
            name: "Upward Slanted Point Load".to_owned(),
            enabled: true,
            kind: SimLoadKind::PointForce,
            target: SimTargetRegion::Point {
                pos_mm: x_max_center,
            },
            direction: SimLoadDirection::CustomVector,
            force_n: [0.0, 200.0, 300.0],
            ..SimLoadItem::default()
        },
        SimLoadItem {
            id: 3,
            name: "End Torque".to_owned(),
            enabled: true,
            kind: SimLoadKind::Torque,
            target: SimTargetRegion::Faces(vec!["X-max".to_owned()]),
            torque_nm: 15.0,
            ..SimLoadItem::default()
        },
    ];
    state.sim_setup.sync_items_to_legacy();
    assert_eq!(state.sim_setup.fixed_set, "X-min");
    assert_eq!(state.sim_setup.load_set, "X-max");

    let peak_vm = state.run_live_fea()?;
    assert!(peak_vm.is_finite() && peak_vm > 0.0);

    let applied = state
        .sim_setup
        .total_applied_load_n
        .ok_or_else(|| AppError::Render("missing total_applied_load_n".to_owned()))?;
    assert!(
        (applied[0] - 0.0).abs() < 1e-2
            && (applied[1] - 200.0).abs() < 1e-2
            && (applied[2] + 200.0).abs() < 1e-2,
        "expected superposed net force [0, 200, -200] N, got {applied:?}"
    );
    let balance_f = state
        .sim_setup
        .reaction_balance_residual_n
        .ok_or_else(|| AppError::Render("missing reaction_balance_residual_n".to_owned()))?;
    assert!(
        balance_f < 1e-2,
        "expected force balance residual < 1e-2 N, got {balance_f}"
    );
    assert!(
        state.sim_setup.net_applied_moment_nm.is_some()
            && state.sim_setup.net_reaction_moment_nm.is_some(),
        "expected static study moment equilibrium outputs"
    );
    let balance_m = state
        .sim_setup
        .moment_balance_residual_n_m
        .ok_or_else(|| AppError::Render("missing moment_balance_residual_n_m".to_owned()))?;
    assert!(
        balance_m < 1e-2,
        "expected moment balance residual < 1e-2 N*m, got {balance_m}"
    );
    Ok(())
}

#[test]
fn localized_circular_patch_10mm_solves_with_graded_mesh() -> Result<(), AppError> {
    use crate::state::{SimLoadItem, SimLoadKind, SimSupportItem, SimSupportKind, SimTargetRegion};

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    state.set_workspace(WorkspaceMode::Sim);

    let (bmin, bmax) = state
        .scene
        .bounding_box()
        .ok_or_else(|| AppError::Render("missing bounding box".to_owned()))?;
    let body = state
        .scene
        .bodies
        .get(&BodyId(1))
        .ok_or_else(|| AppError::Render("missing Body 1".to_owned()))?;
    let top_face_idx = body
        .mesh
        .welded_triangles
        .iter()
        .zip(body.mesh.triangle_faces.iter())
        .find_map(|(tri, fid)| {
            let z_avg = (body.mesh.welded_positions[tri[0]][2]
                + body.mesh.welded_positions[tri[1]][2]
                + body.mesh.welded_positions[tri[2]][2])
                / 3.0;
            ((z_avg - bmax[2]).abs() < 0.1).then_some(fid.index())
        })
        .ok_or_else(|| AppError::Render("missing Z-max top face".to_owned()))?;
    let top_face = format!("Face {top_face_idx} (Body 1)");
    let patch_center = [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        bmax[2],
    ];

    state.sim_setup.supports = vec![SimSupportItem {
        id: 1,
        name: "Fixed X-min".to_owned(),
        enabled: true,
        kind: SimSupportKind::Fixed,
        target: SimTargetRegion::Faces(vec!["X-min".to_owned()]),
        ..SimSupportItem::default()
    }];
    state.sim_setup.loads = vec![SimLoadItem {
        id: 1,
        name: "Patch Pressure Ø10".to_owned(),
        enabled: true,
        kind: SimLoadKind::Pressure,
        target: SimTargetRegion::CircularPatch {
            face: top_face,
            center_mm: patch_center,
            diameter_mm: 10.0,
        },
        pressure_mpa: 2.0,
        ..SimLoadItem::default()
    }];
    state.sim_setup.sync_items_to_legacy();

    let (nodes, elems) = state.sim_generate_mesh()?;
    assert!(nodes >= 20 && elems >= 20);

    let peak_vm = state.run_live_fea()?;
    assert!(peak_vm.is_finite() && peak_vm > 0.0);

    let mesh = state
        .sim_setup
        .last_fea_mesh
        .as_ref()
        .ok_or_else(|| AppError::Render("missing cached graded FEA mesh".to_owned()))?;
    let patch_nodes = mesh
        .nodes
        .iter()
        .filter(|p| {
            let dx = p[0] - patch_center[0];
            let dy = p[1] - patch_center[1];
            (p[2] - patch_center[2]).abs() < 0.25 && (dx * dx + dy * dy).sqrt() <= 5.2
        })
        .count();
    assert!(
        patch_nodes >= 5,
        "expected graded mesh to refine inside Ø10 mm CircularPatch, got {patch_nodes} nodes"
    );

    let applied = state
        .sim_setup
        .total_applied_load_n
        .ok_or_else(|| AppError::Render("missing total_applied_load_n".to_owned()))?;
    let expected_fz = -2.0 * std::f64::consts::PI * 25.0; // 2 MPa * pi * (5 mm)^2 = -157.08 N
    assert!(
        (applied[2] - expected_fz).abs() < 25.0,
        "expected Ø10 mm patch pressure resultant near {expected_fz:.1} N, got {:?}",
        applied
    );

    state.rebuild_fea_overlay_glyphs();
    assert!(state.overlay_3d_lines.is_empty());
    assert!(
        state.scene.overlay_meshes.len() >= 4,
        "expected tints, patch ring, cones, and pressure arrows"
    );
    Ok(())
}

#[test]
fn multi_glyph_rebuild_fea_overlay_glyphs_renders_all_support_and_load_kinds()
-> Result<(), AppError> {
    use calibr::sim::LoadCsys;

    use crate::state::{
        SimLoadDirection, SimLoadItem, SimLoadKind, SimSupportItem, SimSupportKind, SimTargetRegion,
    };

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    state.set_workspace(WorkspaceMode::Sim);
    let (bmin, bmax) = state
        .scene
        .bounding_box()
        .ok_or_else(|| AppError::Render("missing bounding box".to_owned()))?;
    let mid = [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        0.5 * (bmin[2] + bmax[2]),
    ];

    state.sim_setup.supports = vec![
        SimSupportItem {
            id: 1,
            name: "Fixed".to_owned(),
            enabled: true,
            kind: SimSupportKind::Fixed,
            target: SimTargetRegion::Faces(vec!["X-min".to_owned()]),
            ..SimSupportItem::default()
        },
        SimSupportItem {
            id: 2,
            name: "Roller".to_owned(),
            enabled: true,
            kind: SimSupportKind::Roller,
            target: SimTargetRegion::Faces(vec!["Y-min".to_owned()]),
            ..SimSupportItem::default()
        },
        SimSupportItem {
            id: 3,
            name: "Pin".to_owned(),
            enabled: true,
            kind: SimSupportKind::Pin,
            target: SimTargetRegion::Faces(vec!["Z-min".to_owned()]),
            ..SimSupportItem::default()
        },
        SimSupportItem {
            id: 4,
            name: "Disp".to_owned(),
            enabled: true,
            kind: SimSupportKind::PrescribedDisplacement,
            target: SimTargetRegion::CircularPatch {
                face: "Z-max".to_owned(),
                center_mm: [mid[0], mid[1], bmax[2]],
                diameter_mm: 10.0,
            },
            fix_xyz: [true, false, true],
            disp_mm: [0.5, 0.0, -0.2],
            csys: LoadCsys::Global,
            ..SimSupportItem::default()
        },
        SimSupportItem {
            id: 5,
            name: "Symmetry".to_owned(),
            enabled: true,
            kind: SimSupportKind::Symmetry,
            target: SimTargetRegion::Faces(vec!["Y-max".to_owned()]),
            ..SimSupportItem::default()
        },
        SimSupportItem {
            id: 6,
            name: "Winkler".to_owned(),
            enabled: true,
            kind: SimSupportKind::ElasticWinkler,
            target: SimTargetRegion::RectPatch {
                face: "Z-max".to_owned(),
                center_mm: [bmin[0] + 15.0, mid[1], bmax[2]],
                width_mm: 12.0,
                height_mm: 8.0,
                tangent_u: [1.0, 0.0, 0.0],
            },
            ..SimSupportItem::default()
        },
    ];

    state.sim_setup.loads = vec![
        SimLoadItem {
            id: 1,
            name: "Dist".to_owned(),
            enabled: true,
            kind: SimLoadKind::DistributedForce,
            target: SimTargetRegion::Faces(vec!["X-max".to_owned()]),
            direction: SimLoadDirection::GlobalNegZ,
            force_n: [0.0, 0.0, -1000.0],
            ..SimLoadItem::default()
        },
        SimLoadItem {
            id: 2,
            name: "Press".to_owned(),
            enabled: true,
            kind: SimLoadKind::Pressure,
            target: SimTargetRegion::CircularPatch {
                face: "Z-max".to_owned(),
                center_mm: [mid[0], mid[1], bmax[2]],
                diameter_mm: 8.0,
            },
            pressure_mpa: 1.5,
            ..SimLoadItem::default()
        },
        SimLoadItem {
            id: 3,
            name: "Hydro".to_owned(),
            enabled: true,
            kind: SimLoadKind::Hydrostatic,
            target: SimTargetRegion::Faces(vec!["Y-max".to_owned()]),
            pressure_mpa: 0.2,
            ..SimLoadItem::default()
        },
        SimLoadItem {
            id: 4,
            name: "Point".to_owned(),
            enabled: true,
            kind: SimLoadKind::PointForce,
            target: SimTargetRegion::Point {
                pos_mm: [bmax[0], mid[1], bmax[2]],
            },
            force_n: [0.0, 0.0, -250.0],
            ..SimLoadItem::default()
        },
        SimLoadItem {
            id: 5,
            name: "Bearing".to_owned(),
            enabled: true,
            kind: SimLoadKind::Bearing,
            target: SimTargetRegion::Faces(vec!["X-max".to_owned()]),
            bearing_total_force_n: 800.0,
            ..SimLoadItem::default()
        },
        SimLoadItem {
            id: 6,
            name: "Torque".to_owned(),
            enabled: true,
            kind: SimLoadKind::Torque,
            target: SimTargetRegion::Faces(vec!["X-max".to_owned()]),
            torque_nm: 12.0,
            ..SimLoadItem::default()
        },
        SimLoadItem {
            id: 7,
            name: "Remote".to_owned(),
            enabled: true,
            kind: SimLoadKind::RemoteForce,
            target: SimTargetRegion::Faces(vec!["X-max".to_owned()]),
            ref_point_mm: [bmax[0] + 20.0, mid[1], mid[2]],
            force_n: [0.0, -100.0, -300.0],
            ..SimLoadItem::default()
        },
        SimLoadItem {
            id: 8,
            name: "Gravity".to_owned(),
            enabled: true,
            kind: SimLoadKind::Gravity,
            target: SimTargetRegion::AllBodies,
            ..SimLoadItem::default()
        },
        SimLoadItem {
            id: 9,
            name: "Centrifugal".to_owned(),
            enabled: true,
            kind: SimLoadKind::Centrifugal,
            target: SimTargetRegion::AllBodies,
            omega_rad_s: 120.0,
            ..SimLoadItem::default()
        },
    ];
    state.sim_setup.sync_items_to_legacy();
    state.rebuild_fea_overlay_glyphs();

    assert!(state.overlay_3d_lines.is_empty());
    assert_eq!(state.colored_callouts.len(), 9);
    assert!(
        state.scene.overlay_meshes.len() >= 20,
        "expected distinct solid meshes + tints + patch rings for all 6 support and 9 load kinds, got {}",
        state.scene.overlay_meshes.len()
    );
    for mesh in &state.scene.overlay_meshes {
        assert_eq!(mesh.positions.len(), mesh.normals.len());
        assert!(!mesh.indices.is_empty());
        for &[a, b, c] in &mesh.indices {
            assert!((a as usize) < mesh.positions.len());
            assert!((b as usize) < mesh.positions.len());
            assert!((c as usize) < mesh.positions.len());
        }
        for n in &mesh.normals {
            assert!(n.iter().all(|v| v.is_finite()));
        }
    }

    state.sim_setup.loads[8].enabled = false;
    state.rebuild_fea_overlay_glyphs();
    assert_eq!(state.colored_callouts.len(), 8);
    Ok(())
}

#[test]
fn fea_f3_through_f6_studies_solve_with_real_solvers_and_populate_post_state()
-> Result<(), AppError> {
    use crate::state::{
        SimBoltPreloadItem, SimContactItem, SimContactMode, SimStudyKind, SimSupportItem,
        SimSupportKind, SimTargetRegion, SimThermalBcItem, SimThermalBcKind,
    };

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    state.sim_set_fixed_support(Some("X-min"), None)?;
    state.sim_set_load(Some([0.0, 0.0, -1000.0]), Some("X-max"), None)?;

    // 1. Thermal conduction + Robin convection cooling at T_ambient = 20 C
    state.dispatch_action(&StudioAction::SimSetStudyKind {
        kind: "thermal".to_owned(),
    })?;
    assert_eq!(state.sim_setup.study_kind, SimStudyKind::Thermal);
    state.sim_setup.thermal_bcs = vec![
        SimThermalBcItem {
            id: 1,
            name: "Hot".to_owned(),
            enabled: true,
            kind: SimThermalBcKind::FixedTemp,
            target: SimTargetRegion::Faces(vec!["X-max".to_owned()]),
            temperature_c: 95.0,
            ..SimThermalBcItem::default()
        },
        SimThermalBcItem {
            id: 2,
            name: "Ambient Cooling".to_owned(),
            enabled: true,
            kind: SimThermalBcKind::Convection,
            target: SimTargetRegion::Faces(vec!["X-min".to_owned()]),
            temperature_c: 20.0,
            convection_h_w_m2k: 500.0,
            ..SimThermalBcItem::default()
        },
    ];
    let _ = state.run_live_fea()?;
    assert_eq!(state.sim_setup.plot_mode, FeaPlotMode::Temperature);
    assert!(
        state
            .sim_setup
            .thermal_min_temp_c
            .is_some_and(|t| (20.0..94.9).contains(&t)),
        "expected Robin convection at 20 C to cool below 95 C, got {:?}",
        state.sim_setup.thermal_min_temp_c
    );
    assert!(
        state
            .sim_setup
            .thermal_max_temp_c
            .is_some_and(|t| (t - 95.0).abs() < 1e-3)
    );
    assert_eq!(
        state.scene.scalar_legend.as_ref().map(|l| l.title.as_str()),
        Some("TEMPERATURE")
    );

    // 2. SIMP Topology optimization
    state.dispatch_action(&StudioAction::SimSetStudyKind {
        kind: "simp".to_owned(),
    })?;
    assert_eq!(state.sim_setup.study_kind, SimStudyKind::Simp);
    state.sim_setup.simp_config.volume_fraction = 0.5;
    state.sim_setup.simp_config.max_iterations = 6;
    state.sim_setup.simp_config.density_threshold = 0.4;
    let _ = state.run_live_fea()?;
    assert_eq!(state.sim_setup.plot_mode, FeaPlotMode::Density);
    assert!(!state.sim_setup.simp_densities.is_empty());
    assert!(
        state
            .sim_setup
            .simp_final_compliance
            .is_some_and(|c| c > 0.0)
    );
    assert!(
        !state.scene.overlay_meshes.is_empty(),
        "SIMP must emit density-thresholded 3D overlay mesh"
    );

    // 3. Contact across opposing C-slot faces (verifies outward master normals & plot reset)
    let c_slot_cst = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "active_config 1\n",
        "body 1 \"C-Slot\"\n",
        "feature 1 extrude \"C-Profile\" body=1 {\n",
        "    plane = xz\n",
        "    points = [[0 mm, 0 mm], [40 mm, 0 mm], [40 mm, 10 mm], [10 mm, 10 mm], [10 mm, 14 mm], [40 mm, 14 mm], [40 mm, 24 mm], [0 mm, 24 mm]]\n",
        "    distance = 12 mm\n",
        "    symmetric = true\n",
        "}\n",
        "config 1 \"6061-T6\" {\n",
        "    material = \"6061-T6\"\n",
        "}\n",
    );
    let mut contact_state = StudioState::default();
    let doc = CstDocument::parse(c_slot_cst)?;
    contact_state.history = CommandHistory::new(doc, 128);
    let _ = contact_state.evaluate_and_sync_scene()?;
    let eval = contact_state
        .last_eval
        .as_ref()
        .ok_or_else(|| AppError::Render("missing C-Slot eval".to_owned()))?;
    let body = eval
        .bodies
        .values()
        .next()
        .ok_or_else(|| AppError::Render("missing C-Slot body".to_owned()))?;
    let mut slot_floor = None;
    let mut slot_ceiling = None;
    for fid in body.solid.face_ids() {
        let label = format!("Face {} (Body {})", fid.index(), body.id.0);
        if let Some(geom) = face_geometry_metrics(&contact_state.scene, &label) {
            if geom.normal[2] > 0.9 && geom.centroid[2] < 20.0 {
                slot_floor = Some(label);
            } else if geom.normal[2] < -0.9 && geom.centroid[2] > 5.0 {
                slot_ceiling = Some(label);
            }
        }
    }
    let slot_floor = slot_floor.ok_or_else(|| AppError::Render("missing slot floor".to_owned()))?;
    let slot_ceiling =
        slot_ceiling.ok_or_else(|| AppError::Render("missing slot ceiling".to_owned()))?;
    contact_state.sim_set_fixed_support(Some("X-min"), None)?;
    contact_state.sim_set_load(Some([0.0, 0.0, -200.0]), Some("Z-max"), None)?;
    contact_state.dispatch_action(&StudioAction::SimSetStudyKind {
        kind: "contact".to_owned(),
    })?;
    assert_eq!(contact_state.sim_setup.study_kind, SimStudyKind::Contact);
    contact_state.sim_setup.plot_mode = FeaPlotMode::Density;
    contact_state.sim_setup.contacts = vec![SimContactItem {
        id: 1,
        name: "Slot Contact".to_owned(),
        enabled: true,
        mode: SimContactMode::Frictional,
        master_target: SimTargetRegion::Faces(vec![slot_floor]),
        slave_target: SimTargetRegion::Faces(vec![slot_ceiling]),
        friction_coeff: 0.2,
        normal_stiffness_n_per_mm: 5_000.0,
    }];
    let contact_vm = contact_state.run_live_fea()?;
    assert!(contact_vm.is_finite() && contact_vm > 0.0);
    assert_eq!(contact_state.sim_setup.plot_mode, FeaPlotMode::VonMises);
    assert_eq!(contact_state.sim_setup.contact_converged, Some(true));
    assert!(!contact_state.sim_setup.contact_pair_results.is_empty());

    // 4. Bolt Preload (both ends restrained so pretension pulls lower & upper halves toward cut)
    state.dispatch_action(&StudioAction::SimSetStudyKind {
        kind: "bolt_preload".to_owned(),
    })?;
    assert_eq!(state.sim_setup.study_kind, SimStudyKind::BoltPreload);
    let prev_supports = state.sim_setup.supports.clone();
    state.sim_setup.supports.push(SimSupportItem {
        id: 99,
        name: "Clamp X-max".to_owned(),
        enabled: true,
        kind: SimSupportKind::Fixed,
        target: SimTargetRegion::Faces(vec!["X-max".to_owned()]),
        ..SimSupportItem::default()
    });
    state.sim_set_load(Some([0.0, 0.0, -500.0]), Some("Z-max"), None)?;
    state.sim_setup.bolt_preloads = vec![SimBoltPreloadItem {
        id: 1,
        name: "M6 Bolt".to_owned(),
        enabled: true,
        target: SimTargetRegion::Faces(vec!["X-max".to_owned()]),
        preload_force_n: 4_000.0,
        bolt_axis: Some([1.0, 0.0, 0.0]),
        lock_stiffness_n_per_mm: 1_000_000.0,
    }];
    let bolt_vm = state.run_live_fea()?;
    assert!(bolt_vm.is_finite() && bolt_vm > 0.0);
    assert!(
        state
            .sim_setup
            .bolt_final_axial_force_n
            .first()
            .is_some_and(|&f| f > 0.0)
    );
    assert!(
        state
            .sim_setup
            .bolt_closure_mm
            .first()
            .is_some_and(|&d| d.is_finite() && d > 0.0)
    );
    state.sim_setup.supports = prev_supports;
    state.sim_setup.sync_items_to_legacy();
    state.sim_set_load(Some([0.0, 0.0, -1000.0]), Some("X-max"), None)?;

    // 5. Elastoplastic J2
    state.dispatch_action(&StudioAction::SimSetStudyKind {
        kind: "elastoplastic".to_owned(),
    })?;
    assert_eq!(state.sim_setup.study_kind, SimStudyKind::Elastoplastic);
    state.sim_setup.yield_mpa = 5.0; // Low yield so -1000 N on cantilever induces plastic flow
    state.sim_setup.plastic_config.tangent_modulus_mpa = 2_000.0;
    state.sim_setup.plastic_config.num_load_steps = 4;
    let ep_vm = state.run_live_fea()?;
    assert!(ep_vm.is_finite() && ep_vm > 0.0);
    assert_eq!(state.sim_setup.elastoplastic_converged, Some(true));
    assert!(
        state
            .sim_setup
            .max_plastic_strain
            .is_some_and(|eps| eps > 0.0)
    );
    assert_eq!(state.sim_setup.plot_mode, FeaPlotMode::PlasticStrain);

    // 6. Switching back to Static resets stale PlasticStrain plot_mode to VonMises.
    state.dispatch_action(&StudioAction::SimSetStudyKind {
        kind: "static".to_owned(),
    })?;
    let static_vm = state.run_live_fea()?;
    assert!(static_vm.is_finite() && static_vm > 0.0);
    assert_eq!(state.sim_setup.plot_mode, FeaPlotMode::VonMises);
    Ok(())
}

#[test]
fn multi_body_per_body_materials_solve_with_distinct_stiffness() -> Result<(), AppError> {
    use crate::state::SimBodyMaterial;

    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Bracket\"\n",
        "body 2 \"Connector\"\n",
        "feature 1 box \"BracketBox\" body=1 {\n",
        "    origin = [0 mm, 0 mm, 0 mm]\n",
        "    width = 30 mm\n",
        "    depth = 20 mm\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 2 box \"ConnectorBox\" body=2 {\n",
        "    origin = [30 mm, 0 mm, 0 mm]\n",
        "    width = 30 mm\n",
        "    depth = 20 mm\n",
        "    height = 10 mm\n",
        "}\n",
    );

    let setup_two_body = || -> Result<StudioState, AppError> {
        let mut state = StudioState::blank();
        state.history.doc = CstDocument::parse(src)?;
        let _ = state.evaluate_and_sync_scene()?;
        state.sim_set_fixed_support(Some("X-min"), None)?;
        state.sim_set_load(Some([0.0, 0.0, -500.0]), Some("X-max"), None)?;
        state.sim_setup.plot_mode = FeaPlotMode::Displacement;
        Ok(state)
    };

    let max_body_disp = |state: &StudioState| -> f32 {
        state
            .scene
            .bodies
            .values()
            .filter_map(|b| b.vertex_scalars.as_ref())
            .flat_map(|s| s.iter().copied())
            .fold(0.0_f32, f32::max)
    };

    // 1. Uniform Aluminum 6061-T6 across both bodies.
    let mut uniform_al = setup_two_body()?;
    let _ = uniform_al.run_live_fea()?;
    let disp_uniform_al = max_body_disp(&uniform_al);
    assert!(
        disp_uniform_al.is_finite() && disp_uniform_al > 0.0,
        "uniform Aluminum displacement must be positive, got {disp_uniform_al}"
    );
    assert!(
        uniform_al
            .sim_setup
            .reaction_balance_residual_n
            .is_some_and(|r| r < 0.05),
        "multi-body tied solve must satisfy static force equilibrium, residual={:?}",
        uniform_al.sim_setup.reaction_balance_residual_n
    );

    // 2. Mixed materials: Body 1 = Aluminum 6061-T6, Body 2 = ABS (FDM Printed) via body_materials.
    let mut mixed_state = setup_two_body()?;
    let abs_mat = SimBodyMaterial::from_slug("abs_fdm")
        .ok_or_else(|| AppError::Cli("missing abs_fdm preset".to_owned()))?;
    mixed_state
        .sim_setup
        .body_materials
        .insert(BodyId(2), abs_mat);
    let _ = mixed_state.run_live_fea()?;
    let disp_mixed = max_body_disp(&mixed_state);
    assert!(
        disp_mixed > disp_uniform_al * 3.0,
        "assigning softer ABS to Body 2 must yield significantly larger displacement ({disp_mixed}) than uniform Aluminum ({disp_uniform_al})"
    );
    assert!(
        mixed_state
            .sim_setup
            .reaction_balance_residual_n
            .is_some_and(|r| r < 0.05),
        "mixed-material solve must satisfy force equilibrium, residual={:?}",
        mixed_state.sim_setup.reaction_balance_residual_n
    );

    // 3. Stiffer Body 2: Steel 1045 via body_materials lowers displacement vs uniform Aluminum.
    let mut stiff_state = setup_two_body()?;
    let steel_mat = SimBodyMaterial::from_slug("steel_1045")
        .ok_or_else(|| AppError::Cli("missing steel_1045 preset".to_owned()))?;
    stiff_state
        .sim_setup
        .body_materials
        .insert(BodyId(2), steel_mat);
    let _ = stiff_state.run_live_fea()?;
    let disp_stiff = max_body_disp(&stiff_state);
    assert!(
        disp_stiff < disp_uniform_al * 0.9,
        "assigning stiffer Steel 1045 to Body 2 must reduce displacement ({disp_stiff}) below uniform Aluminum ({disp_uniform_al})"
    );

    Ok(())
}

#[test]
fn sim_tree_expand_collapse_and_per_body_material_sync() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;

    // Support add expands that support and collapses any expanded load.
    let add_sup: StudioAction = serde_json::from_value(serde_json::json!({
        "action": "sim_add_support",
        "kind": "fixed",
        "face_set": "X-min"
    }))
    .map_err(|e| AppError::Cli(e.to_string()))?;
    state.dispatch_action(&add_sup)?;
    assert_eq!(
        state.sim_setup.expanded_support_id,
        Some(state.sim_setup.supports[0].id)
    );
    assert_eq!(state.sim_setup.expanded_load_id, None);

    // Load add expands that load and auto-collapses the active support.
    let add_ld: StudioAction = serde_json::from_value(serde_json::json!({
        "action": "sim_add_load",
        "kind": "distributed_force",
        "face_set": "X-max",
        "force_n": [0.0, 0.0, -500.0]
    }))
    .map_err(|e| AppError::Cli(e.to_string()))?;
    state.dispatch_action(&add_ld)?;
    assert_eq!(
        state.sim_setup.expanded_load_id,
        Some(state.sim_setup.loads[0].id)
    );
    assert_eq!(state.sim_setup.expanded_support_id, None);

    // Selecting support again expands support and collapses load.
    state.dispatch_action(&StudioAction::SimSelectSupport { index: 0 })?;
    assert_eq!(
        state.sim_setup.expanded_support_id,
        Some(state.sim_setup.supports[0].id)
    );
    assert_eq!(state.sim_setup.expanded_load_id, None);

    // Per-body material assignment to Body 2 preserves primary material fields for Body 1.
    state.sim_setup.material_modal_target_body = Some(BodyId(2));
    state.dispatch_action(&StudioAction::SimApplyMaterial {
        slug: "abs_fdm".to_owned(),
    })?;
    assert_eq!(state.sim_setup.material_modal_target_body, None);
    assert_eq!(state.sim_setup.material_id, "al_6061_t6");
    assert_eq!(
        state
            .sim_setup
            .effective_material_for_body(BodyId(2))
            .material_id,
        "abs_fdm"
    );

    // Applying with target_body = None (single-body/AXP compatibility) syncs primary fields.
    state.dispatch_action(&StudioAction::SimApplyMaterial {
        slug: "steel_1045".to_owned(),
    })?;
    assert_eq!(state.sim_setup.material_id, "steel_1045");
    assert_eq!(
        state
            .sim_setup
            .effective_material_for_body(BodyId(1))
            .material_id,
        "steel_1045"
    );
    Ok(())
}

fn build_boolean_unioned_l_bracket_state() -> Result<StudioState, AppError> {
    let mut state = StudioState::blank();
    let actions = [
        serde_json::json!({"action": "sketch_start", "plane": "xy", "offset_mm": 0.0}),
        serde_json::json!({"action": "sketch_draw_rect", "min": [0.0, 0.0], "max": [80.0, 40.0]}),
        serde_json::json!({"action": "sketch_finish", "discard": false}),
        serde_json::json!({"action": "feature_builder_open", "kind": "extrude"}),
        serde_json::json!({"action": "feature_builder_set_param", "key": "primary", "value": "10"}),
        serde_json::json!({"action": "feature_builder_apply"}),
        serde_json::json!({"action": "sketch_start", "plane": "xy", "offset_mm": 10.0}),
        serde_json::json!({"action": "sketch_draw_rect", "min": [0.0, 0.0], "max": [12.0, 40.0]}),
        serde_json::json!({"action": "sketch_finish", "discard": false}),
        serde_json::json!({"action": "feature_builder_open", "kind": "extrude"}),
        serde_json::json!({"action": "feature_builder_set_param", "key": "primary", "value": "50"}),
        serde_json::json!({"action": "feature_builder_apply"}),
    ];
    for val in actions {
        let act: StudioAction =
            serde_json::from_value(val).map_err(|e| AppError::Cli(e.to_string()))?;
        state.dispatch_action(&act)?;
    }
    Ok(state)
}

#[test]
fn sim_coplanar_x_min_hover_collects_all_coplanar_faces_and_strips_interior_seam_edge()
-> Result<(), AppError> {
    let mut state = build_boolean_unioned_l_bracket_state()?;
    let (bid, body) = state
        .scene
        .bodies
        .iter()
        .next()
        .ok_or_else(|| AppError::Render("missing unioned L-bracket body".to_owned()))?;
    let bid = *bid;

    // Collect all B-Rep FaceIds whose triangles sit on x = 0 (`X-min` wall split by z = 10 seam).
    let mut x_min_fids = BTreeSet::new();
    for (tri, &fid) in body
        .mesh
        .welded_triangles
        .iter()
        .zip(body.mesh.triangle_faces.iter())
    {
        let on_x_min = tri.iter().all(|&vi| {
            body.mesh
                .welded_positions
                .get(vi)
                .is_some_and(|p| p[0].abs() < 1e-3)
        });
        if on_x_min {
            x_min_fids.insert(fid);
        }
    }
    assert!(
        x_min_fids.len() >= 2,
        "expected boolean-unioned L-bracket X-min wall to be split across >= 2 faces, got {x_min_fids:?}"
    );

    // Direct helper check: passing any one X-min FaceId returns all coplanar X-min faces.
    let first_fid = *x_min_fids
        .iter()
        .next()
        .ok_or_else(|| AppError::Render("missing X-min face id".to_owned()))?;
    let collected = collect_coplanar_extremal_faces(&state.scene, bid, first_fid);
    for &fid in &x_min_fids {
        assert!(
            collected.contains(&(bid, fid)),
            "expected coplanar extremal collector to include X-min face {fid:?}"
        );
    }

    // Hovering the upper X-min face (`z = 35`) during SimCollectorTarget::Fixed highlights the full X-min wall.
    state.set_workspace(WorkspaceMode::Sim);
    state.open_sim_setup_inspector();
    state.active_sim_collector = Some(SimCollectorTarget::Fixed);
    state.scene.camera.target = [40.0, 20.0, 30.0];
    state.scene.camera.eye = [-110.0, -70.0, 90.0];
    let (w, h) = state.viewport_size;
    let upper_px = state
        .scene
        .camera
        .project_point([0.0, 20.0, 35.0], w, h)
        .ok_or_else(|| AppError::Render("upper X-min wall failed to project".to_owned()))?;
    state.hover_at(f64::from(upper_px[0]), f64::from(upper_px[1]));
    let hit_fid = state
        .scene
        .hover
        .face_id
        .ok_or_else(|| AppError::Render("hover_at did not hit upper X-min face".to_owned()))?;
    assert!(x_min_fids.contains(&hit_fid));
    assert!(
        state.scene.selection.hovered_faces.len() >= 2,
        "expected full coplanar X-min hover set, got {:?}",
        state.scene.selection.hovered_faces
    );
    for &fid in &x_min_fids {
        assert!(
            state.scene.selection.hovered_faces.contains(&(bid, fid)),
            "expected Viewport/StudioState hovered_faces to contain X-min face {fid:?}"
        );
    }

    // ViewportSnapshot mirrors coplanar hovered_faces in Sim and clears them outside Sim.
    let sim_snap = ViewportSnapshot::from_state(&state);
    assert_eq!(
        sim_snap.scene.selection.hovered_faces,
        state.scene.selection.hovered_faces
    );
    state.active_sim_collector = None;
    state.set_workspace(WorkspaceMode::Part);
    state.hover_at(f64::from(upper_px[0]), f64::from(upper_px[1]));
    assert!(
        state.scene.selection.hovered_faces.is_empty(),
        "expected hovered_faces to stay empty outside Sim"
    );

    // Merged coplanar perimeter edges on X-min must cancel the shared z = 10 mm seam edge.
    let x_min_geom = face_geometry_metrics(&state.scene, "X-min")
        .ok_or_else(|| AppError::Render("missing X-min FaceLoadGeometry".to_owned()))?;
    assert!(!x_min_geom.perimeter_edges.is_empty());
    let has_interior_z10_seam = x_min_geom.perimeter_edges.iter().any(|&(a, b)| {
        let my = 0.5 * (a[1] + b[1]);
        (a[2] - 10.0).abs() < 1e-2 && (b[2] - 10.0).abs() < 1e-2 && my > 0.1 && my < 39.9
    });
    assert!(
        !has_interior_z10_seam,
        "expected merged X-min perimeter_edges to cancel shared z = 10 mm coplanar seam"
    );
    Ok(())
}

#[test]
fn sim_mesh_wireframe_extracts_surface_only_and_renders_via_depth_tested_overlays()
-> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    state.set_workspace(WorkspaceMode::Sim);
    let _ = state.sim_generate_mesh()?;

    assert!(
        !state.sim_mesh_wireframe_lines.is_empty(),
        "expected surface wireframe edges after sim_generate_mesh"
    );
    let (bmin, bmax) = state
        .scene
        .bounding_box()
        .ok_or_else(|| AppError::Render("missing bounding box".to_owned()))?;
    let on_box_boundary = |p: [f32; 3]| -> bool {
        let eps = 0.05_f32;
        (f64::from(p[0]) - bmin[0]).abs() <= f64::from(eps)
            || (f64::from(p[0]) - bmax[0]).abs() <= f64::from(eps)
            || (f64::from(p[1]) - bmin[1]).abs() <= f64::from(eps)
            || (f64::from(p[1]) - bmax[1]).abs() <= f64::from(eps)
            || (f64::from(p[2]) - bmin[2]).abs() <= f64::from(eps)
            || (f64::from(p[2]) - bmax[2]).abs() <= f64::from(eps)
    };
    for &(a, b) in &state.sim_mesh_wireframe_lines {
        let mid = [
            0.5 * (a[0] + b[0]),
            0.5 * (a[1] + b[1]),
            0.5 * (a[2] + b[2]),
        ];
        assert!(
            on_box_boundary(a) && on_box_boundary(b) && on_box_boundary(mid),
            "wireframe edge {a:?} -> {b:?} must lie strictly on exterior surface (no internal tet edges)"
        );
    }

    // Wireframe segments route into depth-tested `scene.overlays` rather than un-depth-tested 2D lines.
    let snap = ViewportSnapshot::from_state(&state);
    assert!(
        snap.scene.overlays.len() >= state.sim_mesh_wireframe_lines.len(),
        "expected sim_mesh_wireframe_lines in depth-tested snap.scene.overlays"
    );
    let ov_2d = build_overlay_scene(&snap, 800, 600, 1.0, false);
    let has_mesh_2d_lines = ov_2d.primitives.iter().any(|p| {
        matches!(
            p,
            OverlayPrimitive::Line { width, color, .. }
            if (*width - 0.9).abs() < 0.05 && (color[2] - 0.56).abs() < 0.02
        )
    });
    assert!(
        !has_mesh_2d_lines,
        "sim mesh wireframe must not emit un-depth-tested 2D OverlayPrimitive::Line primitives"
    );
    Ok(())
}

#[test]
fn collect_coplanar_extremal_faces_finds_oblique_and_interior_stepped_faces() -> Result<(), AppError>
{
    use std::collections::BTreeMap;

    use cadr::brep::{FaceId, TessellatedMesh};

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    let body = state
        .scene
        .bodies
        .get_mut(&BodyId(1))
        .ok_or_else(|| AppError::Render("missing Body 1".to_owned()))?;

    let fids: Vec<FaceId> = body
        .mesh
        .triangle_faces
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    assert!(
        fids.len() >= 6,
        "expected >= 6 distinct B-Rep FaceIds on default box, got {}",
        fids.len()
    );
    let [obl_a, obl_b, obl_offset, step_a, step_b, curved] =
        [fids[0], fids[1], fids[2], fids[3], fids[4], fids[5]];

    let s = std::f64::consts::FRAC_1_SQRT_2;
    let n_obl = [s, 0.0, s];
    let n_z = [0.0, 0.0, 1.0];

    let positions = vec![
        // obl_a on x + z = 40
        [40.0, 0.0, 0.0],
        [40.0, 20.0, 0.0],
        [20.0, 0.0, 20.0],
        // obl_b coplanar on x + z = 40
        [40.0, 20.0, 0.0],
        [40.0, 40.0, 0.0],
        [20.0, 40.0, 20.0],
        // obl_offset parallel on x + z = 20 (must not merge with obl_a)
        [20.0, 0.0, 0.0],
        [20.0, 20.0, 0.0],
        [0.0, 0.0, 20.0],
        // step_a on interior stepped plane z = 10
        [0.0, 0.0, 10.0],
        [20.0, 0.0, 10.0],
        [0.0, 20.0, 10.0],
        // step_b coplanar on interior stepped plane z = 10
        [20.0, 0.0, 10.0],
        [30.0, 0.0, 10.0],
        [20.0, 20.0, 10.0],
        // curved / non-planar face with two triangles tilted relative to each other
        [0.0, 0.0, 40.0],
        [10.0, 0.0, 40.0],
        [0.0, 10.0, 40.0],
        [10.0, 0.0, 40.0],
        [20.0, 0.0, 30.0],
        [10.0, 10.0, 40.0],
    ];
    let triangles = vec![
        [0, 1, 2],
        [3, 4, 5],
        [6, 7, 8],
        [9, 10, 11],
        [12, 13, 14],
        [15, 16, 17],
        [18, 19, 20],
    ];
    let triangle_faces = vec![obl_a, obl_b, obl_offset, step_a, step_b, curved, curved];
    let face_normals = vec![
        [n_obl, n_obl, n_obl],
        [n_obl, n_obl, n_obl],
        [n_obl, n_obl, n_obl],
        [n_z, n_z, n_z],
        [n_z, n_z, n_z],
        [n_z, n_z, n_z],
        [n_obl, n_obl, n_obl],
    ];

    body.mesh = TessellatedMesh {
        welded_positions: positions,
        welded_triangles: triangles,
        face_normals,
        triangle_faces,
        edges: Vec::new(),
        vertices: BTreeMap::new(),
    };

    let oblique = collect_coplanar_extremal_faces(&state.scene, BodyId(1), obl_a);
    assert!(oblique.contains(&(BodyId(1), obl_a)));
    assert!(oblique.contains(&(BodyId(1), obl_b)));
    assert!(
        !oblique.contains(&(BodyId(1), obl_offset)),
        "parallel offset oblique face must not be merged with coplanar oblique face"
    );
    assert!(!oblique.contains(&(BodyId(1), step_a)));

    let stepped = collect_coplanar_extremal_faces(&state.scene, BodyId(1), step_a);
    assert!(stepped.contains(&(BodyId(1), step_a)));
    assert!(stepped.contains(&(BodyId(1), step_b)));
    assert!(!stepped.contains(&(BodyId(1), obl_a)));

    let non_planar = collect_coplanar_extremal_faces(&state.scene, BodyId(1), curved);
    assert!(
        non_planar.is_empty(),
        "non-planar/curved face must return an empty coplanar set, got {non_planar:?}"
    );
    Ok(())
}

#[test]
fn sim_target_region_multi_face_emits_glyphs_and_tints_on_both_faces() -> Result<(), AppError> {
    use crate::state::{
        SimLoadDirection, SimLoadItem, SimLoadKind, SimSupportItem, SimSupportKind, SimTargetRegion,
    };

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    state.set_workspace(WorkspaceMode::Sim);
    let (bmin, bmax) = state
        .scene
        .bounding_box()
        .ok_or_else(|| AppError::Render("missing bounding box".to_owned()))?;
    let body = state
        .scene
        .bodies
        .get(&BodyId(1))
        .ok_or_else(|| AppError::Render("missing Body 1".to_owned()))?;

    let mut x_max_fid = None;
    let mut z_max_fid = None;
    let mut x_min_fid = None;
    let mut y_min_fid = None;
    for (tri, &fid) in body
        .mesh
        .welded_triangles
        .iter()
        .zip(body.mesh.triangle_faces.iter())
    {
        let p0 = body.mesh.welded_positions[tri[0]];
        let p1 = body.mesh.welded_positions[tri[1]];
        let p2 = body.mesh.welded_positions[tri[2]];
        let avg = [
            (p0[0] + p1[0] + p2[0]) / 3.0,
            (p0[1] + p1[1] + p2[1]) / 3.0,
            (p0[2] + p1[2] + p2[2]) / 3.0,
        ];
        if (avg[0] - bmax[0]).abs() < 1e-2 {
            x_max_fid = Some(fid.index());
        } else if (avg[2] - bmax[2]).abs() < 1e-2 {
            z_max_fid = Some(fid.index());
        } else if (avg[0] - bmin[0]).abs() < 1e-2 {
            x_min_fid = Some(fid.index());
        } else if (avg[1] - bmin[1]).abs() < 1e-2 {
            y_min_fid = Some(fid.index());
        }
    }
    let label_x_max = format!(
        "Face {} (Body 1)",
        x_max_fid.ok_or_else(|| AppError::Render("missing X-max face".to_owned()))?
    );
    let label_z_max = format!(
        "Face {} (Body 1)",
        z_max_fid.ok_or_else(|| AppError::Render("missing Z-max face".to_owned()))?
    );
    let label_x_min = format!(
        "Face {} (Body 1)",
        x_min_fid.ok_or_else(|| AppError::Render("missing X-min face".to_owned()))?
    );
    let label_y_min = format!(
        "Face {} (Body 1)",
        y_min_fid.ok_or_else(|| AppError::Render("missing Y-min face".to_owned()))?
    );

    state.sim_setup.supports = vec![SimSupportItem {
        id: 1,
        name: "Multi-Face Fixed".to_owned(),
        enabled: true,
        kind: SimSupportKind::Fixed,
        target: SimTargetRegion::Faces(vec![label_x_min, label_y_min]),
        ..SimSupportItem::default()
    }];
    state.sim_setup.loads = vec![SimLoadItem {
        id: 1,
        name: "Multi-Face Load".to_owned(),
        enabled: true,
        kind: SimLoadKind::DistributedForce,
        target: SimTargetRegion::Faces(vec![label_x_max, label_z_max]),
        direction: SimLoadDirection::GlobalNegZ,
        force_n: [0.0, 0.0, -1000.0],
        ..SimLoadItem::default()
    }];
    state.rebuild_fea_overlay_glyphs();

    let red_tint_verts: Vec<[f64; 3]> = state
        .scene
        .overlay_meshes
        .iter()
        .filter(|m| m.color[0] > 0.7 && m.color[1] < 0.35 && m.color[3] > 0.0 && m.color[3] < 0.99)
        .flat_map(|m| m.positions.iter().copied())
        .collect();
    assert!(
        red_tint_verts
            .iter()
            .any(|p| (p[0] - bmax[0]).abs() < 1.0 && p[2] < bmax[2] - 1.0),
        "expected red face tint on first load face (X-max)"
    );
    assert!(
        red_tint_verts
            .iter()
            .any(|p| (p[2] - bmax[2]).abs() < 1.0 && p[0] < bmax[0] - 5.0),
        "expected red face tint on second load face (Z-max)"
    );

    let red_arrow_verts: Vec<[f64; 3]> = state
        .scene
        .overlay_meshes
        .iter()
        .filter(|m| m.color[0] > 0.7 && m.color[1] < 0.35 && m.color[3] >= 0.99)
        .flat_map(|m| m.positions.iter().copied())
        .collect();
    assert!(
        red_arrow_verts.iter().any(|p| p[0] >= bmax[0] - 0.5),
        "expected opaque load arrow glyphs on first load face (X-max)"
    );
    assert!(
        red_arrow_verts
            .iter()
            .any(|p| p[2] >= bmax[2] - 0.5 && p[0] < bmax[0] - 5.0),
        "expected opaque load arrow glyphs on second load face (Z-max)"
    );

    let support_tint_verts: Vec<[f64; 3]> = state
        .scene
        .overlay_meshes
        .iter()
        .filter(|m| m.color[0] < 0.35 && m.color[3] > 0.0 && m.color[3] < 0.99)
        .flat_map(|m| m.positions.iter().copied())
        .collect();
    assert!(
        support_tint_verts
            .iter()
            .any(|p| (p[0] - bmin[0]).abs() < 1.0 && p[1] > bmin[1] + 1.0),
        "expected support face tint on first support face (X-min)"
    );
    assert!(
        support_tint_verts
            .iter()
            .any(|p| (p[1] - bmin[1]).abs() < 1.0 && p[0] > bmin[0] + 5.0),
        "expected support face tint on second support face (Y-min)"
    );
    Ok(())
}

#[test]
fn sample_face_grid_adaptive_rejects_points_inside_hole_cutout() {
    use crate::state::fea::{fea_orthonormal_tangent_basis, sample_face_grid_adaptive};
    use crate::state::fea_solve::FaceLoadGeometry;

    // 60 x 20 planar plate [0..60, 0..20, 0] with a central [18..42, 4..16] cutout hole.
    let quad_tris = |x0: f64, y0: f64, x1: f64, y1: f64| -> [[[f64; 3]; 3]; 2] {
        [
            [[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0]],
            [[x0, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]],
        ]
    };
    let mut triangles = Vec::new();
    triangles.extend_from_slice(&quad_tris(0.0, 0.0, 60.0, 4.0));
    triangles.extend_from_slice(&quad_tris(0.0, 16.0, 60.0, 20.0));
    triangles.extend_from_slice(&quad_tris(0.0, 4.0, 18.0, 16.0));
    triangles.extend_from_slice(&quad_tris(42.0, 4.0, 60.0, 16.0));

    let normal = [0.0, 0.0, 1.0];
    let geom = FaceLoadGeometry {
        centroid: [30.0, 10.0, 0.0],
        normal,
        area_mm2: 60.0 * 20.0 - 24.0 * 12.0,
        bounds: ([0.0, 0.0, 0.0], [60.0, 20.0, 0.0]),
        perimeter_edges: Vec::new(),
        triangles,
    };

    let (tu, tv) = fea_orthonormal_tangent_basis(normal);
    let pts = sample_face_grid_adaptive(&geom, tu, tv, normal, 0.0);

    // 60 x 20 selects a (4, 1) grid: middle two samples (x=23.6, x=36.4, y=10.0) fall inside
    // the [18..42, 4..16] cutout and must be rejected rather than snapped onto the hole rim.
    assert_eq!(
        pts.len(),
        2,
        "expected 2 solid points after rejecting 2 interior-hole points, got {pts:?}"
    );
    for p in &pts {
        let in_or_on_hole =
            p[0] >= 18.0 - 1e-3 && p[0] <= 42.0 + 1e-3 && p[1] >= 4.0 - 1e-3 && p[1] <= 16.0 + 1e-3;
        assert!(
            !in_or_on_hole,
            "sample point {p:?} landed inside or piled onto hole cutout rim [18..42, 4..16]"
        );
        assert!(
            p[0] < 17.5 || p[0] > 42.5,
            "expected surviving sample {p:?} to lie cleanly in left or right solid strip"
        );
    }
}

#[test]
fn build_bcs_and_loads_for_candidate_excludes_tris_touching_fixed_nodes() -> Result<(), AppError> {
    use calibr::sim::{ElementOrder, generate_tet_mesh_from_solid};

    use crate::state::{
        SimLoadDirection, SimLoadKind, SimSetupState, build_bcs_and_loads_for_candidate,
    };

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    let eval = state
        .last_eval
        .as_ref()
        .ok_or_else(|| AppError::Render("missing last_eval".to_owned()))?;
    let (&bid, body) = eval
        .bodies
        .iter()
        .next()
        .ok_or_else(|| AppError::Render("missing solid body in last_eval".to_owned()))?;

    let mesh =
        generate_tet_mesh_from_solid(&body.solid.model, body.solid.solid, 8.0, ElementOrder::Tet4)
            .map_err(|err| AppError::Render(err.to_string()))?;

    let zmax_fid = body
        .solid
        .face_ids()
        .into_iter()
        .find(|&fid| {
            let (nodes, tris) = calibr_study::collect_face_nodes_and_tris_on_mesh(&mesh, fid);
            !tris.is_empty()
                && nodes
                    .iter()
                    .filter_map(|&ni| mesh.nodes.get(ni))
                    .all(|p| (p[2] - 16.0).abs() < 1e-3)
        })
        .ok_or_else(|| AppError::Render("missing Z-max top face on tet mesh".to_owned()))?;
    let (_, raw_load_tris) = calibr_study::collect_face_nodes_and_tris_on_mesh(&mesh, zmax_fid);

    let setup = SimSetupState {
        fixed_set: "X-min".to_owned(),
        load_set: format!("Face {} (Body {})", zmax_fid.index(), bid.0),
        load_kind: SimLoadKind::DistributedForce,
        load_direction: SimLoadDirection::GlobalNegZ,
        load_force_n: [0.0, 0.0, -1000.0],
        ..SimSetupState::default()
    };

    let (bcs, nodal_loads, tractions) =
        build_bcs_and_loads_for_candidate(body, &mesh, &setup, None, None, None, None)
            .map_err(|err| AppError::Render(err.to_string()))?;

    assert!(nodal_loads.is_empty());
    assert_eq!(bcs.len(), 1);
    assert_eq!(tractions.len(), 1);

    let fixed_nodes = &bcs[0].nodes;
    assert!(
        raw_load_tris
            .iter()
            .any(|tri| tri.iter().any(|ni| fixed_nodes.contains(ni))),
        "expected raw Z-max load face triangles along X-min edge to touch fixed_nodes"
    );

    let active_tris = &tractions[0].triangles;
    assert!(!active_tris.is_empty());
    assert!(active_tris.len() < raw_load_tris.len());
    assert!(
        active_tris
            .iter()
            .all(|tri| tri.iter().all(|ni| !fixed_nodes.contains(ni))),
        "filtered traction triangles must not touch fixed_nodes when strictly-free triangles exist"
    );

    let mut active_area = 0.0_f64;
    for &[a, b, c] in active_tris {
        let (Some(&p0), Some(&p1), Some(&p2)) =
            (mesh.nodes.get(a), mesh.nodes.get(b), mesh.nodes.get(c))
        else {
            continue;
        };
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cx = e1[1] * e2[2] - e1[2] * e2[1];
        let cy = e1[2] * e2[0] - e1[0] * e2[2];
        let cz = e1[0] * e2[1] - e1[1] * e2[0];
        active_area += 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
    }
    let total_fz = active_area * tractions[0].traction_mpa[2];
    assert!(
        (total_fz + 1000.0).abs() < 1e-6,
        "expected integrated Z force -1000 N on free triangles, got {total_fz}"
    );
    Ok(())
}

#[test]
fn apply_cst_patch_clears_stale_scalar_legend_after_live_fea() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    state.sim_set_fixed_support(Some("X-min"), None)?;
    state.sim_set_load(Some([0.0, 0.0, -1000.0]), Some("X-max"), None)?;

    let _ = state.run_live_fea()?;
    assert!(state.scene.scalar_legend.is_some());

    let patch = crate::document::upsert_param_patch("width", "90 mm");
    state.apply_cst_patch(patch, "Edit width")?;
    assert!(
        state.scene.scalar_legend.is_none(),
        "geometry edit must clear stale FEA scalar_legend from viewport"
    );
    assert!(
        state
            .scene
            .bodies
            .values()
            .all(|b| b.vertex_scalars.is_none()),
        "re-evaluated grey geometry must not retain stale vertex_scalars"
    );
    Ok(())
}
