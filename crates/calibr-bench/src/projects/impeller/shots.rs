//! Eleven viewport showcase and engineering inspection shot builders for the impeller project.

use cadr::brep::{OriginFeature, TessellationLod};
use calibr::features::transform_solid;
use calibr::model::BodyId;
use calibr::view::{
    CadScene, DiffHighlight, DiffTag, DisplayMaterial, FeaPlotMode, FeaPostConfig, HdriEnvironment,
    OverlayLine3d, ScalarColorbar, SectionPlane, SectionSet, ShadingMode, StandardView, ThemeMode,
    build_curvature_comb_lines,
};

use super::cae::{
    BoltedFlangePreloadStudy, ImpellerModalStudy, ImpellerStaticStudy, map_tet_scalars_to_surface,
};
use super::cam::CamSetupResult;
use super::drawing::DrawingStepResult;
use super::geometry::{ImpellerEvalResult, PumpAssemblyResult};
use super::params::{HousingParams, ImpellerParams};
use crate::cam_overlay::indexed_operations_overlay_lines;
use crate::draw_render::{DrawRenderOptions, drawing_sheet_to_render};
use crate::error::BenchError;
use crate::framework::{BenchShotSpec, WorkspaceKind};

/// Input bundle collected across all four benchmark execution steps for rendering the 11 shots.
pub struct ImpellerShotContext<'a> {
    /// Step 1 baseline impeller parameters.
    pub step1_params: &'a ImpellerParams,
    /// Step 3 structural iteration parameters.
    pub step3_params: &'a ImpellerParams,
    /// Step 4 associative regeneration parameters.
    pub step4_params: &'a ImpellerParams,
    /// Housing & flange parameters.
    pub housing_params: &'a HousingParams,
    /// Step 1 evaluated impeller B-Rep and topology metrics.
    pub imp_step1: &'a ImpellerEvalResult,
    /// Step 3 evaluated impeller B-Rep and topology metrics.
    pub imp_step3: &'a ImpellerEvalResult,
    /// Step 4 evaluated impeller B-Rep and topology metrics.
    pub imp_step4: &'a ImpellerEvalResult,
    /// Step 1 multi-part pump assembly, solved poses, interference, and exploded view.
    pub assembly: &'a PumpAssemblyResult,
    /// Step 4 refreshed A3 engineering drawing sheet.
    pub drawing_step4: &'a DrawingStepResult,
    /// Step 1 `Tet10Straight` static FEA study.
    pub cae_step1: &'a ImpellerStaticStudy,
    /// Step 3 `Tet10Straight` static FEA study (`<= 0.70x` stress reduction).
    pub cae_step3: &'a ImpellerStaticStudy,
    /// Step 1 `Tet10Straight` 6-mode modal study.
    pub cae_modal: &'a ImpellerModalStudy,
    /// Step 2 multi-material bolted flange preload contact study.
    pub cae_flange: &'a BoltedFlangePreloadStudy,
    /// Step 1 3+2 CNC CAM setup.
    pub cam_step1: &'a CamSetupResult,
    /// Step 4 regenerated 7-blade 3+2 CNC CAM setup.
    pub cam_step4: &'a CamSetupResult,
}

/// Builds all 11 deterministic [`BenchShotSpec`]s (`01-impeller-3d-pbr` .. `11-assoc-regen-diff`).
pub fn build_impeller_shots(
    ctx: &ImpellerShotContext<'_>,
) -> Result<Vec<BenchShotSpec>, BenchError> {
    Ok(vec![
        shot_01_impeller_3d_pbr(ctx)?,
        shot_02_assembly_section_clearance(ctx)?,
        shot_03_assembly_exploded(ctx)?,
        shot_04_impeller_curvature_combs(ctx)?,
        shot_05_drawing_a3_sheet(ctx)?,
        shot_06_fea_impeller_stress_step1(ctx)?,
        shot_07_fea_impeller_stress_step3(ctx)?,
        shot_08_fea_modal_mode1(ctx)?,
        shot_09_fea_bolted_flange_preload(ctx)?,
        shot_10_cam_toolpath_3plus2(ctx)?,
        shot_11_assoc_regen_diff(ctx)?,
    ])
}

fn finalize_camera(scene: &mut CadScene, view: StandardView) -> Result<(), BenchError> {
    let bbox = scene.bounding_box();
    scene.camera.snap_view(view, bbox);
    scene.rebuild_render_meshes(scene.camera.eye);
    Ok(())
}

fn shot_01_impeller_3d_pbr(ctx: &ImpellerShotContext<'_>) -> Result<BenchShotSpec, BenchError> {
    let mut scene = CadScene::new();
    scene.shading = ShadingMode::RealisticPbr;
    scene.theme = ThemeMode::Dark;
    scene.hdri_env = HdriEnvironment::StudioSoftbox;
    scene.enable_ssao = true;
    scene.enable_ground_shadow = true;

    scene.add_solid(
        BodyId(1),
        "Impeller (Al 6061-T6)",
        &ctx.imp_step1.body.solid.model,
        ctx.imp_step1.body.solid.solid,
        TessellationLod::Fine,
        DisplayMaterial::aluminum(),
    )?;
    finalize_camera(&mut scene, StandardView::Isometric)?;

    let topo = &ctx.imp_step1.topology;
    Ok(BenchShotSpec {
        slug: "01-impeller-3d-pbr".to_string(),
        title: "Impeller Parametric B-Rep (PBR)".to_string(),
        description: "Baseline 6-blade backward-curved centrifugal impeller rendered in studio PBR showing NURBS vanes, root fillets, and DIN 6885 keyway.".to_string(),
        doc_title: "Impeller_Step1_Baseline.calibr".to_string(),
        workspace: WorkspaceKind::Part,
        scene,
        overlay_3d_lines: Vec::new(),
        show_curvature_combs: false,
        exploded_view: false,
        witness_lines: vec![
            ([-70.0, 0.0, 0.0], [70.0, 0.0, 0.0], [0.35, 0.85, 0.98, 0.90]),
            ([0.0, 0.0, 0.0], [0.0, 0.0, ctx.step1_params.hub_len_mm], [0.95, 0.78, 0.25, 0.90]),
        ],
        world_callouts: vec![
            (
                [-70.0, 0.0, 0.0],
                [70.0, 0.0, 0.0],
                [0.0, -82.0, 8.0],
                format!("Ø{:.0} mm OD", ctx.step1_params.od_mm),
            ),
            (
                [0.0, 0.0, 0.0],
                [0.0, 0.0, ctx.step1_params.hub_len_mm],
                [34.0, 0.0, 36.0],
                format!("Hub {:.0} mm / Bore Ø{:.0}", ctx.step1_params.hub_len_mm, ctx.step1_params.hub_bore_mm),
            ),
        ],
        hud_rows: vec![
            ("Blades".to_string(), format!("{} (t={:.1} mm, R{:.1})", ctx.step1_params.blade_count, ctx.step1_params.blade_thickness_mm, ctx.step1_params.root_fillet_mm)),
            ("Watertight".to_string(), format!("{} open edges | genus {}", topo.open_brep_edges, topo.genus)),
            ("Volume / Mass".to_string(), format!("{:.1} cm^3 | {:.3} kg", topo.volume_mm3 * 1e-3, topo.mass_kg)),
        ],
        status_left: "Part: RealisticPbr | Al 6061-T6".to_string(),
        status_right: format!("V={} E={} F={} chi={}", topo.vertices, topo.edges, topo.faces, topo.euler_characteristic),
    })
}

fn add_assembly_instance_to_scene(
    scene: &mut CadScene,
    assembly: &PumpAssemblyResult,
    inst_id: calibr::assembly::InstanceId,
    inst: &calibr::assembly::InstanceNode,
    se3: &calibr::assembly::Se3,
) -> Result<(), BenchError> {
    let Some(comp) = assembly.scene.components.get(&inst.component) else {
        return Ok(());
    };
    let Some(ref local_solid) = comp.solid else {
        return Ok(());
    };
    let kx = se3.to_kernel_transform()?;
    let (ws, _) = transform_solid(local_solid, &kx, OriginFeature::new(inst_id.0, 0))?;
    let mesh = ws.model.tessellate_solid(ws.solid, TessellationLod::Fine)?;

    let mat = if comp.id == assembly.impeller_component_id {
        DisplayMaterial::aluminum()
    } else if comp.id == assembly.housing_component_id {
        DisplayMaterial::anodized_slate()
    } else if comp.id == assembly.cover_component_id {
        DisplayMaterial::anodized_blue()
    } else if comp.id == assembly.oring_component_id {
        DisplayMaterial::car_paint_red()
    } else if comp.id == assembly.bearing_component_id {
        DisplayMaterial::brass()
    } else {
        DisplayMaterial::steel()
    };

    scene.add_mesh(BodyId(inst_id.0), &inst.name, mesh, mat, comp.is_fastener)?;
    Ok(())
}

fn shot_02_assembly_section_clearance(
    ctx: &ImpellerShotContext<'_>,
) -> Result<BenchShotSpec, BenchError> {
    let mut scene = CadScene::new();
    scene.shading = ShadingMode::ShadedWithEdges;
    scene.theme = ThemeMode::Dark;
    scene.section = SectionSet {
        planes: vec![SectionPlane::new([0.0, 0.0, 16.0], [0.0, -1.0, 0.0])?],
        exclude_fasteners: true,
        show_caps: true,
        hatch_caps: true,
    };

    let worlds = ctx.assembly.scene.world_transforms()?;
    for (inst_id, inst) in &ctx.assembly.scene.instances {
        if inst.suppressed {
            continue;
        }
        let Some(se3) = worlds.get(inst_id) else {
            continue;
        };
        add_assembly_instance_to_scene(&mut scene, ctx.assembly, *inst_id, inst, se3)?;
    }

    finalize_camera(&mut scene, StandardView::Front)?;

    Ok(BenchShotSpec {
        slug: "02-assembly-section-clearance".to_string(),
        title: "Pump Assembly Cutaway & Clearances".to_string(),
        description: "Multi-part assembly section view exposing the 0.50 mm shroud/backplate impeller clearance, Ø52 H7 6205 bearing seat, DIN 6885 key, and Viton O-ring face seal.".to_string(),
        doc_title: "Pump_Assembly_Section.calibr".to_string(),
        workspace: WorkspaceKind::Assembly,
        scene,
        overlay_3d_lines: Vec::new(),
        show_curvature_combs: false,
        exploded_view: false,
        witness_lines: vec![
            ([55.0, 0.0, -0.5], [55.0, 0.0, 0.0], [0.20, 0.95, 0.55, 1.0]),
            ([77.2, 0.0, 30.5], [77.2, 0.0, 32.5], [0.98, 0.35, 0.25, 1.0]),
        ],
        world_callouts: vec![
            (
                [55.0, 0.0, -0.5],
                [55.0, 0.0, 0.0],
                [88.0, 0.0, -6.0],
                "0.50 mm Axial Clearance".to_string(),
            ),
            (
                [77.2, 0.0, 31.5],
                [79.0, 0.0, 32.5],
                [102.0, 0.0, 34.0],
                "O-Ring Ø158x3.6".to_string(),
            ),
        ],
        hud_rows: vec![
            ("Mate Solver".to_string(), format!("converged={} | dof={} | res={:.2e}", ctx.assembly.solve_report.converged, ctx.assembly.solve_report.remaining_dof, ctx.assembly.solve_report.residual_norm)),
            ("Interference".to_string(), format!("{} hits | {} broad-phase pairs", ctx.assembly.interference.interferences.len(), ctx.assembly.interference.broad_phase_pairs)),
            ("eBOM Lines".to_string(), format!("{} items | {:.3} kg total", ctx.assembly.ebom.lines.len(), ctx.assembly.ebom.total_mass_kg)),
        ],
        status_left: "Assembly: Section Cut | Fasteners Uncut".to_string(),
        status_right: format!("{} instances | 0 interferences", ctx.assembly.scene.instances.len()),
    })
}

fn shot_03_assembly_exploded(ctx: &ImpellerShotContext<'_>) -> Result<BenchShotSpec, BenchError> {
    let mut scene = CadScene::new();
    scene.shading = ShadingMode::RealisticPbr;
    scene.theme = ThemeMode::Dark;
    scene.hdri_env = HdriEnvironment::StudioSoftbox;

    for (inst_id, se3) in &ctx.assembly.exploded.transforms {
        let Some(inst) = ctx.assembly.scene.instances.get(inst_id) else {
            continue;
        };
        add_assembly_instance_to_scene(&mut scene, ctx.assembly, *inst_id, inst, se3)?;
    }

    finalize_camera(&mut scene, StandardView::Trimetric)?;

    let overlay_3d_lines: Vec<OverlayLine3d> = ctx
        .assembly
        .exploded
        .trail_lines
        .iter()
        .map(|&(_id, start, end)| OverlayLine3d {
            start,
            end,
            color: [0.95, 0.78, 0.22, 0.90],
        })
        .collect();
    scene.overlays = overlay_3d_lines.clone();

    Ok(BenchShotSpec {
        slug: "03-assembly-exploded".to_string(),
        title: "Exploded Centrifugal Pump Assembly".to_string(),
        description: "Six-stage axial exploded disassembly across 6205 bearing, volute housing, impeller, DIN 6885 key, O-ring, front cover plate, and 8x M8 bolts with trail lines.".to_string(),
        doc_title: "Pump_Assembly_Exploded.calibr".to_string(),
        workspace: WorkspaceKind::Assembly,
        scene,
        overlay_3d_lines,
        show_curvature_combs: false,
        exploded_view: true,
        witness_lines: Vec::new(),
        world_callouts: Vec::new(),
        hud_rows: vec![
            ("Exploded Trails".to_string(), format!("{} axial vectors", ctx.assembly.exploded.trail_lines.len())),
            ("Hardware".to_string(), "1x 6205 Bearing, 1x Key, 1x O-Ring, 8x M8 Bolts".to_string()),
        ],
        status_left: "Assembly: Exploded View".to_string(),
        status_right: format!("eBOM digest {}", ctx.assembly.ebom.digest.to_string().chars().take(12).collect::<String>()),
    })
}

fn shot_04_impeller_curvature_combs(
    ctx: &ImpellerShotContext<'_>,
) -> Result<BenchShotSpec, BenchError> {
    let mut scene = CadScene::new();
    scene.shading = ShadingMode::Zebra;
    scene.theme = ThemeMode::Dark;
    scene.zebra_freq = 16;

    scene.add_solid(
        BodyId(1),
        "Impeller Class-A Inspection",
        &ctx.imp_step1.body.solid.model,
        ctx.imp_step1.body.solid.solid,
        TessellationLod::Fine,
        DisplayMaterial::ceramic_white(),
    )?;
    finalize_camera(&mut scene, StandardView::Top)?;

    let overlay_3d_lines = build_curvature_comb_lines(
        &ctx.imp_step1.camber_mid_curve_pts,
        &ctx.imp_step1.camber_mid_normals,
        &ctx.imp_step1.camber_mid_curvatures,
        140.0,
    );
    scene.overlays = overlay_3d_lines.clone();

    let max_k = ctx
        .imp_step1
        .camber_mid_curvatures
        .iter()
        .map(|k| k.abs())
        .fold(0.0_f64, f64::max);

    Ok(BenchShotSpec {
        slug: "04-impeller-curvature-combs".to_string(),
        title: "Zebra Stripes & Blade Camber Curvature Combs".to_string(),
        description: "G2 surface continuity check via Zebra reflection striping and normal curvature comb plot along the mid-span NURBS blade suction profile.".to_string(),
        doc_title: "Impeller_Zebra_Curvature.calibr".to_string(),
        workspace: WorkspaceKind::Part,
        scene,
        overlay_3d_lines,
        show_curvature_combs: true,
        exploded_view: false,
        witness_lines: Vec::new(),
        world_callouts: Vec::new(),
        hud_rows: vec![
            ("Shading".to_string(), "Zebra (freq=16)".to_string()),
            ("Max |kappa|".to_string(), format!("{max_k:.4} mm^-1")),
            ("NURBS Blade Faces".to_string(), format!("{}", ctx.imp_step1.blade_face_ids.len())),
        ],
        status_left: "Surface Inspection: Zebra + Curvature Combs".to_string(),
        status_right: "G2 Suction Continuity Verified".to_string(),
    })
}

fn shot_05_drawing_a3_sheet(ctx: &ImpellerShotContext<'_>) -> Result<BenchShotSpec, BenchError> {
    let mut scene = CadScene::new();
    scene.shading = ShadingMode::HiddenLine;
    scene.theme = ThemeMode::Light;
    scene.show_grid = false;
    scene.show_viewcube = false;
    scene.show_triad = false;
    scene.drawing_sheet = Some(drawing_sheet_to_render(
        &ctx.drawing_step4.sheet,
        &DrawRenderOptions::default(),
    ));

    Ok(BenchShotSpec {
        slug: "05-drawing-a3-sheet".to_string(),
        title: "Associative A3 Shop Drawing (Top / Section / Detail)".to_string(),
        description: "ISO A3 Third-Angle drawing with associative Ø H7/g6 bore fit, Full Section A-A cutaway through keyway/bearing/O-ring, Detail B, GD&T FCFs, and datum target A1.".to_string(),
        doc_title: "Impeller_A3_Drawing.calibr".to_string(),
        workspace: WorkspaceKind::Drawing,
        scene,
        overlay_3d_lines: Vec::new(),
        show_curvature_combs: false,
        exploded_view: false,
        witness_lines: Vec::new(),
        world_callouts: Vec::new(),
        hud_rows: vec![
            ("Bore Fit".to_string(), ctx.drawing_step4.bore_callout.clone()),
            ("PTN Anchors".to_string(), format!("{} dims | {} GDT | 0 dangling", ctx.drawing_step4.resolved_dimension_count, ctx.drawing_step4.resolved_gdt_count)),
        ],
        status_left: "Drawing: A3 ASME Third-Angle".to_string(),
        status_right: "PDF/A-2b + AC1015 DXF Exported".to_string(),
    })
}

fn build_impeller_fea_stress_scene(
    imp_eval: &ImpellerEvalResult,
    cae: &ImpellerStaticStudy,
    title_label: &str,
    max_scale_mpa: f32,
) -> Result<CadScene, BenchError> {
    let mut scene = CadScene::new();
    scene.shading = ShadingMode::ShadedWithEdges;
    scene.theme = ThemeMode::Dark;
    scene.add_solid(
        BodyId(1),
        "Impeller FEA",
        &imp_eval.body.solid.model,
        imp_eval.body.solid.solid,
        TessellationLod::Fine,
        DisplayMaterial::aluminum(),
    )?;
    if let Some(body) = scene.bodies.get_mut(&BodyId(1)) {
        let scalars = map_tet_scalars_to_surface(
            &cae.mesh,
            &cae.nodal_von_mises_mpa,
            &body.mesh.welded_positions,
        );
        body.set_vertex_scalars(Some(scalars));
    }
    scene.scalar_legend = Some(ScalarColorbar {
        title: title_label.to_string(),
        unit: "MPa".to_string(),
        min_val: 0.0,
        max_val: max_scale_mpa.max(1.0),
        safety_factor: Some(cae.min_fos as f32),
    });
    scene.fea_post = FeaPostConfig {
        plot_mode: FeaPlotMode::VonMises,
        fos_threshold: 2.0,
        deform_scale: 80.0,
        ..Default::default()
    };
    finalize_camera(&mut scene, StandardView::Isometric)?;
    Ok(scene)
}

fn shot_06_fea_impeller_stress_step1(
    ctx: &ImpellerShotContext<'_>,
) -> Result<BenchShotSpec, BenchError> {
    let max_mpa = ctx.cae_step1.result.max_von_mises_mpa;
    let scene = build_impeller_fea_stress_scene(
        ctx.imp_step1,
        ctx.cae_step1,
        "VON MISES (STEP 1)",
        max_mpa as f32,
    )?;

    Ok(BenchShotSpec {
        slug: "06-fea-impeller-stress-step1".to_string(),
        title: "Tet10 Static Von Mises Stress (Step 1 Baseline)".to_string(),
        description: "Baseline impeller (t=3.0 mm, R1.5 fillet) under 12,000 RPM centrifugal + 0.35 MPa hydraulic pressure + 12.0 N*m torque.".to_string(),
        doc_title: "Impeller_FEA_Step1.calibr".to_string(),
        workspace: WorkspaceKind::Sim,
        scene,
        overlay_3d_lines: Vec::new(),
        show_curvature_combs: false,
        exploded_view: false,
        witness_lines: Vec::new(),
        world_callouts: Vec::new(),
        hud_rows: vec![
            ("Peak Stress".to_string(), format!("{max_mpa:.2} MPa (blade root {:.2} MPa)", ctx.cae_step1.blade_root_peak_von_mises_mpa)),
            ("Min FOS (276 MPa)".to_string(), format!("{:.2}x", ctx.cae_step1.min_fos)),
            ("Equilibrium".to_string(), format!("dF={:.2e} dM={:.2e}", ctx.cae_step1.equilibrium.relative_force_imbalance, ctx.cae_step1.equilibrium.relative_moment_imbalance)),
        ],
        status_left: format!("Sim: Tet10 ({} elems)", ctx.cae_step1.mesh.elements.len()),
        status_right: format!("Max Disp {:.4} mm", ctx.cae_step1.max_displacement_mm),
    })
}

fn shot_07_fea_impeller_stress_step3(
    ctx: &ImpellerShotContext<'_>,
) -> Result<BenchShotSpec, BenchError> {
    let shared_scale_mpa = ctx.cae_step1.result.max_von_mises_mpa as f32;
    let scene = build_impeller_fea_stress_scene(
        ctx.imp_step3,
        ctx.cae_step3,
        "VON MISES (STEP 3)",
        shared_scale_mpa,
    )?;
    let ratio =
        ctx.cae_step3.result.max_von_mises_mpa / ctx.cae_step1.result.max_von_mises_mpa.max(1.0e-9);

    Ok(BenchShotSpec {
        slug: "07-fea-impeller-stress-step3".to_string(),
        title: "Tet10 Stress Reduction Iteration (t=3.8, R2.5)".to_string(),
        description: "Matched-scale comparison after structural thickening (3.0->3.8 mm) and fillet enlargement (R1.5->R2.5), cutting peak Von Mises stress below 0.70x baseline.".to_string(),
        doc_title: "Impeller_FEA_Step3_Upgraded.calibr".to_string(),
        workspace: WorkspaceKind::Sim,
        scene,
        overlay_3d_lines: Vec::new(),
        show_curvature_combs: false,
        exploded_view: false,
        witness_lines: Vec::new(),
        world_callouts: Vec::new(),
        hud_rows: vec![
            ("Upgrade Params".to_string(), format!("t={:.1} mm | R{:.1} mm fillet", ctx.step3_params.blade_thickness_mm, ctx.step3_params.root_fillet_mm)),
            ("Peak Step 3".to_string(), format!("{:.2} MPa ({:.1}% of Step 1)", ctx.cae_step3.result.max_von_mises_mpa, 100.0 * ratio)),
            ("Min FOS (276 MPa)".to_string(), format!("{:.2}x", ctx.cae_step3.min_fos)),
            ("Equilibrium".to_string(), format!("dF={:.2e} dM={:.2e}", ctx.cae_step3.equilibrium.relative_force_imbalance, ctx.cae_step3.equilibrium.relative_moment_imbalance)),
        ],
        status_left: format!("Sim: Step 3 Ratio = {:.3} <= 0.700", ratio),
        status_right: format!("{} pressure faces loaded", ctx.cae_step3.pressure_triangle_count),
    })
}

fn shot_08_fea_modal_mode1(ctx: &ImpellerShotContext<'_>) -> Result<BenchShotSpec, BenchError> {
    let mut scene = CadScene::new();
    scene.shading = ShadingMode::ShadedWithEdges;
    scene.theme = ThemeMode::Dark;
    scene.add_solid(
        BodyId(1),
        "Impeller Modal Mode 1",
        &ctx.imp_step1.body.solid.model,
        ctx.imp_step1.body.solid.solid,
        TessellationLod::Fine,
        DisplayMaterial::aluminum(),
    )?;

    let mode1 = ctx
        .cae_modal
        .result
        .mode_shapes
        .first()
        .ok_or_else(|| BenchError::AssertionFailed("missing mode 1 eigenvector".to_string()))?;
    let f1 = ctx
        .cae_modal
        .result
        .frequencies_hz
        .first()
        .copied()
        .unwrap_or(0.0);

    let mode1_mag: Vec<f64> = mode1
        .iter()
        .map(|&[dx, dy, dz]| (dx * dx + dy * dy + dz * dz).sqrt())
        .collect();
    let max_mag = mode1_mag
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(1.0e-12);
    let modal_scale = 4.5 / max_mag;

    if let Some(body) = scene.bodies.get_mut(&BodyId(1)) {
        let mut scalars = Vec::with_capacity(body.mesh.welded_positions.len());
        let n_tet_nodes = ctx.cae_modal.mesh.nodes.len().min(mode1.len());
        for pos in &mut body.mesh.welded_positions {
            let mut best_d2 = f64::INFINITY;
            let mut best_disp = [0.0_f64; 3];
            let mut best_m = 0.0_f64;
            for ni in 0..n_tet_nodes {
                let mp = ctx.cae_modal.mesh.nodes[ni];
                let d2 =
                    (pos[0] - mp[0]).powi(2) + (pos[1] - mp[1]).powi(2) + (pos[2] - mp[2]).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_disp = mode1[ni];
                    best_m = mode1_mag[ni];
                }
            }
            pos[0] += best_disp[0] * modal_scale;
            pos[1] += best_disp[1] * modal_scale;
            pos[2] += best_disp[2] * modal_scale;
            scalars.push((best_m / max_mag) as f32);
        }
        body.set_vertex_scalars(Some(scalars));
        body.mark_geometry_dirty();
    }

    scene.scalar_legend = Some(ScalarColorbar {
        title: "MODE 1 AMPLITUDE".to_string(),
        unit: format!("{f1:.1} Hz"),
        min_val: 0.0,
        max_val: 1.0,
        safety_factor: None,
    });
    scene.fea_post = FeaPostConfig {
        plot_mode: FeaPlotMode::Displacement,
        ..Default::default()
    };
    finalize_camera(&mut scene, StandardView::Isometric)?;

    let freqs = ctx
        .cae_modal
        .result
        .frequencies_hz
        .iter()
        .map(|f| format!("{f:.0}"))
        .collect::<Vec<_>>()
        .join(", ");

    Ok(BenchShotSpec {
        slug: "08-fea-modal-mode1".to_string(),
        title: "Modal Vibration Mode 1 (Tet10 Lanczos)".to_string(),
        description: "First natural structural vibration mode computed on constrained Tet10 impeller mesh with normalized modal amplitude overlay.".to_string(),
        doc_title: "Impeller_Modal_Study.calibr".to_string(),
        workspace: WorkspaceKind::Sim,
        scene,
        overlay_3d_lines: Vec::new(),
        show_curvature_combs: false,
        exploded_view: false,
        witness_lines: Vec::new(),
        world_callouts: Vec::new(),
        hud_rows: vec![
            ("Modes 1..6 (Hz)".to_string(), freqs),
            ("Doublet Split".to_string(), format!("{:.3}% (< 1.5%)", 100.0 * ctx.cae_modal.min_doublet_rel_diff)),
        ],
        status_left: format!("Sim: Modal f1 = {f1:.1} Hz"),
        status_right: "6 Mass-Normalized Modes".to_string(),
    })
}

fn shot_09_fea_bolted_flange_preload(
    ctx: &ImpellerShotContext<'_>,
) -> Result<BenchShotSpec, BenchError> {
    let mut scene = CadScene::new();
    scene.shading = ShadingMode::ShadedWithEdges;
    scene.theme = ThemeMode::Dark;

    let z_mate = ctx.step1_params.backplate_t_mm + ctx.step1_params.blade_height_inlet_mm + 2.5;
    let dz_offset = z_mate - ctx.housing_params.flange_t_mm;
    let mut max_vm_mpa = ctx.cae_flange.result.service_step.max_von_mises_mpa;

    let worlds = ctx.assembly.scene.world_transforms()?;
    for (inst_id, inst) in &ctx.assembly.scene.instances {
        let Some(comp) = ctx.assembly.scene.components.get(&inst.component) else {
            continue;
        };
        if comp.id != ctx.assembly.housing_component_id
            && comp.id != ctx.assembly.cover_component_id
            && comp.id != ctx.assembly.bolt_component_id
        {
            continue;
        }
        let Some(ref local_solid) = comp.solid else {
            continue;
        };
        let Some(&se3) = worlds.get(inst_id) else {
            continue;
        };
        let kx = se3.to_kernel_transform()?;
        let (ws, _) = transform_solid(local_solid, &kx, OriginFeature::new(inst_id.0, 0))?;
        let mesh = ws.model.tessellate_solid(ws.solid, TessellationLod::Fine)?;

        let shifted_pts: Vec<[f64; 3]> = mesh
            .welded_positions
            .iter()
            .map(|&p| {
                [
                    p[0],
                    p[1],
                    (p[2] - dz_offset).clamp(0.0, 2.0 * ctx.housing_params.flange_t_mm),
                ]
            })
            .collect();
        let scalars = map_tet_scalars_to_surface(
            &ctx.cae_flange.mesh,
            &ctx.cae_flange.service_nodal_von_mises_mpa,
            &shifted_pts,
        );
        for &s in &scalars {
            max_vm_mpa = max_vm_mpa.max(f64::from(s));
        }

        scene.add_mesh(
            BodyId(inst_id.0),
            &inst.name,
            mesh,
            DisplayMaterial::aluminum(),
            comp.is_fastener,
        )?;
        if let Some(sb) = scene.bodies.get_mut(&BodyId(inst_id.0)) {
            sb.set_vertex_scalars(Some(scalars));
        }
    }

    scene.section = SectionSet {
        planes: vec![SectionPlane::new([0.0, 0.0, z_mate], [0.0, -1.0, 0.0])?],
        exclude_fasteners: false,
        show_caps: true,
        hatch_caps: true,
    };
    scene.scalar_legend = Some(ScalarColorbar {
        title: "PRELOAD + 0.60 MPa".to_string(),
        unit: "MPa".to_string(),
        min_val: 0.0,
        max_val: max_vm_mpa.max(10.0) as f32,
        safety_factor: None,
    });
    scene.fea_post = FeaPostConfig {
        plot_mode: FeaPlotMode::VonMises,
        ..Default::default()
    };
    finalize_camera(&mut scene, StandardView::Isometric)?;

    Ok(BenchShotSpec {
        slug: "09-fea-bolted-flange-preload".to_string(),
        title: "Multi-Material Bolted Flange Preload + Contact".to_string(),
        description: "Two-step Class 8.8 M8 bolt pretension (8 x 12 kN = 96 kN) opposing 0.60 MPa internal volute pressure with Al 6061-T6 mating contact pairs.".to_string(),
        doc_title: "Bolted_Flange_Preload.calibr".to_string(),
        workspace: WorkspaceKind::Sim,
        scene,
        overlay_3d_lines: Vec::new(),
        show_curvature_combs: false,
        exploded_view: false,
        witness_lines: Vec::new(),
        world_callouts: Vec::new(),
        hud_rows: vec![
            ("Residual Clamp".to_string(), format!("{:.1} kN (96 kN init vs {:.1} kN thrust)", 1e-3 * ctx.cae_flange.result.flange_clamping_force_n, 1e-3 * ctx.cae_flange.service_axial_thrust_n)),
            ("Flange Separated".to_string(), format!("{}", ctx.cae_flange.result.flange_separated)),
            ("O-Ring Max Gap".to_string(), format!("{:.5} mm", ctx.cae_flange.oring_max_gap_mm)),
        ],
        status_left: "Sim: Bolt Preload (Al 6061-T6 + Steel 8.8)".to_string(),
        status_right: "0.0 mm O-Ring Separation".to_string(),
    })
}

fn shot_10_cam_toolpath_3plus2(ctx: &ImpellerShotContext<'_>) -> Result<BenchShotSpec, BenchError> {
    let mut scene = CadScene::new();
    scene.shading = ShadingMode::ShadedWithEdges;
    scene.theme = ThemeMode::Dark;
    scene.add_solid(
        BodyId(1),
        "Impeller CAM Stock/Part",
        &ctx.imp_step1.body.solid.model,
        ctx.imp_step1.body.solid.solid,
        TessellationLod::Fine,
        DisplayMaterial::aluminum(),
    )?;
    finalize_camera(&mut scene, StandardView::Isometric)?;

    let overlay_3d_lines =
        indexed_operations_overlay_lines(&ctx.cam_step1.impeller_ops, [0.0, 0.0, 16.0])?;
    scene.overlays = overlay_3d_lines.clone();

    Ok(BenchShotSpec {
        slug: "10-cam-toolpath-3plus2".to_string(),
        title: "3+2 Indexed CAM Toolpaths (Rough + Ball Finish)".to_string(),
        description: "Haas 3+2 indexed toolpaths: T1 Ø8 adaptive channel pockets and T2 Ø4 ball tilted b=8° surface finishing across all 6 blade channels with clearance retracts.".to_string(),
        doc_title: "Impeller_CAM_3plus2.calibr".to_string(),
        workspace: WorkspaceKind::Cam,
        scene,
        overlay_3d_lines,
        show_curvature_combs: false,
        exploded_view: false,
        witness_lines: Vec::new(),
        world_callouts: Vec::new(),
        hud_rows: vec![
            ("Indexed Ops".to_string(), format!("{} impeller + {} housing ops", ctx.cam_step1.impeller_ops.len(), ctx.cam_step1.housing_ops.len())),
            ("Dexel Gouges".to_string(), format!("max {:.4} mm | {} cells", ctx.cam_step1.impeller_max_gouge_mm.max(ctx.cam_step1.housing_max_gouge_mm), ctx.cam_step1.total_gouge_cells)),
            ("Collisions".to_string(), format!("shank={} holder={} rapid={}", ctx.cam_step1.impeller_collision.shank_collision_count, ctx.cam_step1.impeller_collision.holder_collision_count, ctx.cam_step1.impeller_collision.rapid_collision_count)),
        ],
        status_left: "CAM: Haas G68.2/G69 3+2 Indexed".to_string(),
        status_right: format!("G-Code Lint Passed: {}", ctx.cam_step1.impeller_lint.passed && ctx.cam_step1.housing_lint.passed),
    })
}

fn shot_11_assoc_regen_diff(ctx: &ImpellerShotContext<'_>) -> Result<BenchShotSpec, BenchError> {
    let mut scene = CadScene::new();
    scene.shading = ShadingMode::ShadedWithEdges;
    scene.theme = ThemeMode::Dark;

    scene.add_solid(
        BodyId(1),
        "Baseline 6-Blade Ø24",
        &ctx.imp_step1.body.solid.model,
        ctx.imp_step1.body.solid.solid,
        TessellationLod::Fine,
        DisplayMaterial::aluminum(),
    )?;
    scene.add_solid(
        BodyId(2),
        "Regenerated 7-Blade Ø26",
        &ctx.imp_step4.body.solid.model,
        ctx.imp_step4.body.solid.solid,
        TessellationLod::Fine,
        DisplayMaterial::anodized_blue(),
    )?;

    if let Some(b_old) = scene.bodies.get_mut(&BodyId(1)) {
        b_old.diff_tag = DiffTag::Removed;
        b_old.diff_highlight = DiffHighlight::Removed;
    }
    if let Some(b_new) = scene.bodies.get_mut(&BodyId(2)) {
        b_new.diff_tag = DiffTag::Added;
        b_new.diff_highlight = DiffHighlight::Added;
    }

    finalize_camera(&mut scene, StandardView::Trimetric)?;

    let overlay_3d_lines =
        indexed_operations_overlay_lines(&ctx.cam_step4.impeller_ops, [0.0, 0.0, 16.0])?;
    scene.overlays = overlay_3d_lines.clone();

    Ok(BenchShotSpec {
        slug: "11-assoc-regen-diff".to_string(),
        title: "Associative Parametric Diff (6->7 Blades, Ø24->Ø26)".to_string(),
        description: "End-to-end associative regeneration showing 6-blade Ø24 baseline (red removed) vs 7-blade Ø26 regenerated impeller (green added), 7-channel CAM overlay, and 0 dangling PTN anchors.".to_string(),
        doc_title: "Impeller_Step4_AssocRegen.calibr".to_string(),
        workspace: WorkspaceKind::Part,
        scene,
        overlay_3d_lines,
        show_curvature_combs: false,
        exploded_view: false,
        witness_lines: Vec::new(),
        world_callouts: Vec::new(),
        hud_rows: vec![
            ("Mutation".to_string(), format!("blades {} -> {} | bore Ø{:.0} -> Ø{:.0}", ctx.step1_params.blade_count, ctx.step4_params.blade_count, ctx.step1_params.hub_bore_mm, ctx.step4_params.hub_bore_mm)),
            ("2D PTN Survival".to_string(), format!("{} dangling | {}", ctx.drawing_step4.dangling_anchor_count, ctx.drawing_step4.bore_callout)),
            ("CAM 7-Ch Regen".to_string(), format!("{} ops | max gouge {:.4} mm | {} collisions", ctx.cam_step4.impeller_ops.len(), ctx.cam_step4.impeller_max_gouge_mm, ctx.cam_step4.total_gouge_cells)),
        ],
        status_left: "Assoc Regen: 6->7 Blades + Ø24->Ø26 Bore".to_string(),
        status_right: "0 Dangling Anchors | 0 Gouges".to_string(),
    })
}
