//! A14 maker, A15 PBR, A16 mold draft, and A17 class-A zebra scenes.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;
use std::sync::Arc;

use cadr::brep::{
    BrepModel, OriginFeature, Profile2d, ProfileLoop2d, ProfileSegment2d, TessellationLod,
};
use cadr::nurbs::NurbsCurve2d;
use calibr::model::BodyId;
use calibr::view::{
    CadScene, DisplayMaterial, GpuOverlayLine3d, HdriEnvironment, ShadingMode, ThemeMode,
};

use super::ShotSpec;
use super::common::{body_color_rgb, bracket_eval_to_state, eval_cst, populate_scene};
use super::hardware::{build_hardware_bracket_eval, hardware_materials};
use crate::components::icons::CadIcon;
use crate::document::CommandHistory;
use crate::error::AppError;
use crate::state::{
    BodyTreeRow, FeatureTreeRow, InspectorPanel, ParamRow, StudioState, WorkspaceMode,
    WorkspaceProfile,
};

pub(super) fn shot_a14_light_maker() -> Result<ShotSpec, AppError> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param base_w = 52 mm\n",
        "param base_d = 38 mm\n",
        "body 1 \"Base Block\"\n",
        "body 2 \"Turret Cyl\"\n",
        "body 3 \"Center Bore\"\n",
        "body 4 \"Side Rib\"\n",
        "feature 1 box \"Base Block\" body=1 {\n",
        "    origin = [-26 mm, -19 mm, 0 mm]\n",
        "    width = base_w\n",
        "    depth = base_d\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 2 cylinder \"Turret Cyl\" body=2 {\n",
        "    plane = xy@10 mm\n",
        "    center = [0 mm, 0 mm]\n",
        "    radius = 13 mm\n",
        "    height = 16 mm\n",
        "}\n",
        "feature 3 cylinder \"Center Bore\" body=3 {\n",
        "    plane = xy@0 mm\n",
        "    center = [0 mm, 0 mm]\n",
        "    radius = 6.5 mm\n",
        "    height = 30 mm\n",
        "}\n",
        "feature 4 box \"Side Rib\" body=4 {\n",
        "    origin = [11 mm, -6 mm, 10 mm]\n",
        "    width = 14 mm\n",
        "    depth = 12 mm\n",
        "    height = 11 mm\n",
        "}\n",
    );
    let (doc, eval) = eval_cst(src, None)?;
    let coral = DisplayMaterial {
        base_rgb: [0.92, 0.42, 0.24],
        metallic: 0.08,
        roughness: 0.46,
        opacity: 1.0,
        ..DisplayMaterial::default()
    };
    let teal = DisplayMaterial {
        base_rgb: [0.16, 0.68, 0.72],
        metallic: 0.12,
        roughness: 0.42,
        opacity: 1.0,
        ..DisplayMaterial::default()
    };
    let hole_red = DisplayMaterial {
        base_rgb: [0.88, 0.22, 0.26],
        metallic: 0.05,
        roughness: 0.55,
        opacity: 0.42,
        ..DisplayMaterial::default()
    };
    let cobalt = DisplayMaterial::anodized_blue();

    let mut mats = BTreeMap::new();
    mats.insert(BodyId(1), coral);
    mats.insert(BodyId(2), teal);
    mats.insert(BodyId(3), hole_red);
    mats.insert(BodyId(4), cobalt);

    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Light;
    populate_scene(&mut scene, &eval, &mats, &BTreeSet::new())?;

    let bodies = eval
        .bodies
        .iter()
        .map(|(&bid, b)| BodyTreeRow {
            id: bid.0,
            label: b.name.clone(),
            is_open_surface: false,
            visible: true,
            color_hex: body_color_rgb(mats.get(&bid).copied().unwrap_or_default()),
        })
        .collect();

    let mut hole_bodies = BTreeSet::new();
    hole_bodies.insert(3);

    let state = StudioState {
        doc_title: "maker_turret_remix.calibr".to_string(),
        workspace: WorkspaceMode::Part,
        active_profile: WorkspaceProfile::Maker,
        nav_preset: WorkspaceProfile::Maker.default_nav_preset(),
        hole_bodies,
        active_tool: Some(CadIcon::Extrude),
        theme: ThemeMode::Light,
        features: vec![
            FeatureTreeRow {
                id: 1,
                body_id: Some(1),
                icon: CadIcon::Cube,
                label: "Base Block".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 2,
                body_id: Some(1),
                icon: CadIcon::Extrude,
                label: "Turret Cyl".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 3,
                body_id: Some(1),
                icon: CadIcon::CutExtrude,
                label: "Center Bore".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: true,
            },
            FeatureTreeRow {
                id: 4,
                body_id: Some(1),
                icon: CadIcon::Cube,
                label: "Side Rib".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
        ],
        bodies,
        params: vec![
            ParamRow {
                name: "base_w".to_string(),
                expr: "52 mm".to_string(),
                value: "52.000".to_string(),
                error: None,
            },
            ParamRow {
                name: "base_d".to_string(),
                expr: "38 mm".to_string(),
                value: "38.000".to_string(),
                error: None,
            },
        ],
        inspector: InspectorPanel::Hidden,
        sketch_dof_label: "Maker: 3 Solids · 1 Hole".to_string(),
        selection_label: "Selected: Center Bore".to_string(),
        scene,
        history: CommandHistory::new(doc, 128),
        last_eval_digest: Some(eval.digest),
        last_eval: Some(Arc::new(eval)),
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "A14_light_maker",
        part: "A",
        theme: ThemeMode::Light,
        filename: "showcase/A14_light_maker.png",
        description: "Studio Light Maker profile with left Shape Library bin, active Solid/Hole toggle, and multi-primitive remix",
        state,
    })
}

pub(super) fn shot_a15_dark_realistic_pbr() -> Result<ShotSpec, AppError> {
    let (doc, eval) = build_hardware_bracket_eval()?;
    let mats = hardware_materials();
    let mut fasteners = BTreeSet::new();
    fasteners.insert(BodyId(4));
    fasteners.insert(BodyId(5));

    let mut state = bracket_eval_to_state(&doc, &eval, ThemeMode::Dark, false)?;
    state.scene = CadScene::new();
    state.scene.theme = ThemeMode::Dark;
    populate_scene(&mut state.scene, &eval, &mats, &fasteners)?;
    state.bodies = eval
        .bodies
        .iter()
        .map(|(&bid, b)| BodyTreeRow {
            id: bid.0,
            label: b.name.clone(),
            is_open_surface: false,
            visible: true,
            color_hex: body_color_rgb(mats.get(&bid).copied().unwrap_or_default()),
        })
        .collect();
    state.scene.shading = ShadingMode::RealisticPbr;
    state.scene.hdri_env = HdriEnvironment::StudioSoftbox;
    state.scene.enable_ssao = true;
    state.scene.enable_ground_shadow = true;
    state.scene.fit_all(1.44)?;
    state.scene.camera.orbit(-0.36, 0.24);
    state.scene.rebuild_render_meshes(state.scene.camera.eye);

    state.doc_title = "bracket_studio_pbr.calibr".to_string();
    state.workspace = WorkspaceMode::Part;
    state.active_profile = WorkspaceProfile::Viz;
    state.nav_preset = WorkspaceProfile::Viz.default_nav_preset();
    state.active_tool = Some(CadIcon::Layers);
    state.inspector = InspectorPanel::Hidden;
    state.sketch_dof_label = "PBR GGX · Studio Softbox · SSAO".to_string();
    state.selection_label = "Realistic PBR · Ground Shadow".to_string();

    Ok(ShotSpec {
        id: "A15_dark_realistic_pbr",
        part: "A",
        theme: ThemeMode::Dark,
        filename: "showcase/A15_dark_realistic_pbr.png",
        description: "Viz profile in Realistic PBR mode with Cook-Torrance GGX, brushed aluminum, anodized clamp, brass bushing, dark-oxide M6 socket-head cap screws, Studio Softbox HDRI, ground plane shadow, and SSAO",
        state,
    })
}

pub(super) fn shot_a16_dark_mold_draft() -> Result<ShotSpec, AppError> {
    use cadr::brep::{RevolveConfig, revolve_profile};

    // Exact analytic two-tier drafted automotive mirror/actuator housing so all 3 signed
    // draft zones are unmistakably visible simultaneously from the camera:
    // - Upper drafted core housing (z = 22..46 mm, r = 34 -> 22 mm, +26.6° draft) -> Green core pass
    // - Narrow vertical parting band at waist (z = 16..22 mm, r = 34 mm, 0° draft) -> Yellow marginal
    // - Lower inverted drafted cavity skirt (z = 0..16 mm, r = 26 -> 34 mm, -26.6° draft) -> Blue cavity pass
    // - Clean open central through-bore (Actuator Harness Bore, D20 mm, r = 10 mm) with no cap.
    let segs = vec![
        ProfileSegment2d::Line {
            start: [10.0, 0.0],
            end: [26.0, 0.0],
        },
        ProfileSegment2d::Line {
            start: [26.0, 0.0],
            end: [34.0, 16.0],
        },
        ProfileSegment2d::Line {
            start: [34.0, 16.0],
            end: [34.0, 22.0],
        },
        ProfileSegment2d::Line {
            start: [34.0, 22.0],
            end: [22.0, 46.0],
        },
        ProfileSegment2d::Line {
            start: [22.0, 46.0],
            end: [10.0, 46.0],
        },
        ProfileSegment2d::Line {
            start: [10.0, 46.0],
            end: [10.0, 0.0],
        },
    ];
    let prof = Profile2d::new(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        ProfileLoop2d::from_segments(segs)?,
        Vec::new(),
    )?;
    let mut model = BrepModel::new();
    let (solid, _hist) = revolve_profile(
        &mut model,
        &prof,
        RevolveConfig::new(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            TAU,
            OriginFeature::new(1, 0),
        ),
    )?;

    let mesh = model.tessellate_solid(solid, TessellationLod::Fine)?;
    let mut state = StudioState {
        doc_title: "side_mirror_mold_draft.calibr".to_string(),
        workspace: WorkspaceMode::Inspect,
        active_tool: Some(CadIcon::Inspect),
        theme: ThemeMode::Dark,
        last_render_ms: Some(12.6),
        features: vec![
            FeatureTreeRow {
                id: 1,
                body_id: Some(1),
                icon: CadIcon::Revolve,
                label: "Two-Tier Drafted Housing".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 2,
                body_id: Some(1),
                icon: CadIcon::Inspect,
                label: "Split Mold Draft (+Z / -Z)".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: true,
            },
            FeatureTreeRow {
                id: 3,
                body_id: Some(1),
                icon: CadIcon::Hole,
                label: "Actuator Harness Bore D20".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
        ],
        bodies: vec![BodyTreeRow {
            id: 1,
            label: "Side-Mirror Housing".to_string(),
            is_open_surface: false,
            visible: true,
            color_hex: [48, 184, 96],
        }],
        params: vec![
            ParamRow {
                name: "waist_od".to_string(),
                expr: "68 mm".to_string(),
                value: "68.000".to_string(),
                error: None,
            },
            ParamRow {
                name: "shell_h".to_string(),
                expr: "46 mm".to_string(),
                value: "46.000".to_string(),
                error: None,
            },
            ParamRow {
                name: "min_draft".to_string(),
                expr: "2.0 deg".to_string(),
                value: "2.000".to_string(),
                error: None,
            },
        ],
        ..StudioState::default()
    };
    state.scene.theme = ThemeMode::Dark;
    state.scene.add_mesh(
        BodyId(1),
        "Side-Mirror Housing",
        mesh,
        DisplayMaterial::aluminum(),
        false,
    )?;
    state.scene.pull_direction = [0.0, 0.0, 1.0];
    state.scene.draft_pull_dir = [0.0, 0.0, 1.0];
    state.scene.min_draft_deg = 2.0;
    let _ = state.run_mold_tooling_analysis()?;
    state.scene.fit_all(1.38)?;
    state.scene.camera.orbit(-0.36, 0.12);
    state.scene.rebuild_render_meshes(state.scene.camera.eye);
    state.toast = None;

    // Draw only the visible front-facing outer waist parting-line arc cleanly at the perimeter
    // (no X-ray wireframe bleed through opaque front walls or internal bore walls).
    let cam_phi = state.scene.camera.eye[1].atan2(state.scene.camera.eye[0]);
    let parting_col = [1.0_f32, 0.90, 0.18, 1.0];
    let waist_r = 34.3_f64;
    let waist_z = 19.0_f64;
    let arc_steps = 40_usize;
    let half_span = 1.42_f64;
    let mut visible_parting_lines = Vec::with_capacity(arc_steps);
    for i in 0..arc_steps {
        let t0 = cam_phi - half_span + (2.0 * half_span) * (i as f64) / (arc_steps as f64);
        let t1 = cam_phi - half_span + (2.0 * half_span) * ((i + 1) as f64) / (arc_steps as f64);
        visible_parting_lines.push(GpuOverlayLine3d {
            start: [waist_r * t0.cos(), waist_r * t0.sin(), waist_z],
            end: [waist_r * t1.cos(), waist_r * t1.sin(), waist_z],
            color: parting_col,
        });
    }
    state.overlay_3d_lines = visible_parting_lines;
    state.selection_label = "Pull +Z · Min Draft 2.0°".to_string();

    Ok(ShotSpec {
        id: "A16_dark_mold_draft",
        part: "A",
        theme: ThemeMode::Dark,
        filename: "showcase/A16_dark_mold_draft.png",
        description: "Automotive Side-Mirror Housing with 3-zone signed Draft Map (Green core, Blue cavity, Yellow parting band), open through-bore, clean front parting-line overlay, and Mold Tooling inspector",
        state,
    })
}

pub(super) fn shot_a17_dark_class_a_zebra() -> Result<ShotSpec, AppError> {
    use cadr::brep::{RevolveConfig, revolve_profile};

    // Single smooth C2/G2 cubic NURBS S-curve profile from flared aerodynamic skirt ->
    // inflection bell -> tapered neck with zero G0 kinks or sharp transitions.
    let outer_pts: [[f64; 2]; 9] = [
        [34.0, 0.0],
        [33.4, 4.5],
        [31.4, 9.5],
        [27.8, 15.0],
        [23.2, 20.5],
        [19.2, 26.0],
        [16.6, 31.2],
        [15.4, 35.8],
        [15.0, 40.0],
    ];
    let outer_nurbs = NurbsCurve2d::interpolate(&outer_pts, 3).map_err(|e| {
        AppError::Render(format!("Class-A NURBS profile interpolation failed: {e}"))
    })?;

    let segs = vec![
        ProfileSegment2d::Line {
            start: [12.0, 0.0],
            end: [34.0, 0.0],
        },
        ProfileSegment2d::Nurbs(outer_nurbs.clone()),
        ProfileSegment2d::Line {
            start: [15.0, 40.0],
            end: [12.0, 40.0],
        },
        ProfileSegment2d::Line {
            start: [12.0, 40.0],
            end: [12.0, 0.0],
        },
    ];
    let prof = Profile2d::new(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        ProfileLoop2d::from_segments(segs)?,
        Vec::new(),
    )?;
    let mut model = BrepModel::new();
    let (solid_id, _hist) = revolve_profile(
        &mut model,
        &prof,
        RevolveConfig::new(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            TAU,
            OriginFeature::new(1, 0),
        ),
    )?;

    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Dark;
    scene.shading = ShadingMode::Zebra;
    scene.zebra_freq = 14;
    scene.add_solid(
        BodyId(1),
        "Class-A Aero Housing (C2 NURBS)",
        &model,
        solid_id,
        TessellationLod::Fine,
        DisplayMaterial::ceramic_white(),
    )?;
    scene.fit_all(1.38)?;
    scene.camera.orbit(-0.36, 0.22);
    scene.rebuild_render_meshes(scene.camera.eye);

    // Sample true analytical curvature comb along the C2 NURBS meridian on the visible 3/4 profile.
    let cam_phi = scene.camera.eye[1].atan2(scene.camera.eye[0]);
    let comb_phi = cam_phi + 0.58;
    let (sin_phi, cos_phi) = comb_phi.sin_cos();
    let (u0, u1) = outer_nurbs.domain();
    let steps = 36_usize;
    let needle_col = [0.98_f32, 0.45, 0.10, 1.0];
    let env_col = [0.10_f32, 0.85, 0.98, 1.0];
    let mut comb_lines = Vec::with_capacity((steps + 1) * 2);
    let mut tips = Vec::with_capacity(steps + 1);
    let mut peak_kappa = 0.0_f64;

    for i in 0..=steps {
        let u = u0 + (u1 - u0) * (i as f64) / (steps as f64);
        let ders = outer_nurbs
            .eval_derivatives(u, 2)
            .map_err(|e| AppError::Render(format!("NURBS curvature derivative failed: {e}")))?;
        let [r, z] = ders[0];
        let [dr, dz] = ders[1];
        let [ddr, ddz] = ders[2];
        let speed = dr.hypot(dz).max(1e-9);
        // Outward normal in (r, z) for upward-going profile (dz > 0) is (dz, -dr) / speed.
        let nr = dz / speed;
        let nz = -dr / speed;
        let kappa = ((dr * ddz - dz * ddr) / speed.powi(3)).abs();
        peak_kappa = peak_kappa.max(kappa);

        let base = [
            (r + nr * 0.15) * cos_phi,
            (r + nr * 0.15) * sin_phi,
            z + nz * 0.15,
        ];
        let len = (kappa * 115.0 + 1.2).min(7.5);
        let tip = [
            base[0] + nr * len * cos_phi,
            base[1] + nr * len * sin_phi,
            base[2] + nz * len,
        ];
        comb_lines.push(GpuOverlayLine3d {
            start: base,
            end: tip,
            color: needle_col,
        });
        tips.push(tip);
    }
    for pair in tips.windows(2) {
        comb_lines.push(GpuOverlayLine3d {
            start: pair[0],
            end: pair[1],
            color: env_col,
        });
    }

    let state = StudioState {
        doc_title: "class_a_mirror_blend.calibr".to_string(),
        workspace: WorkspaceMode::Surface,
        active_tool: Some(CadIcon::Spline),
        theme: ThemeMode::Dark,
        last_render_ms: Some(14.2),
        features: vec![
            FeatureTreeRow {
                id: 1,
                body_id: Some(1),
                icon: CadIcon::Spline,
                label: "C2 NURBS Meridian Profile".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 2,
                body_id: Some(1),
                icon: CadIcon::Revolve,
                label: "Class-A G2 Aero Revolve".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: true,
            },
        ],
        bodies: vec![BodyTreeRow {
            id: 1,
            label: "Class-A Aero Housing".to_string(),
            is_open_surface: false,
            visible: true,
            color_hex: [230, 234, 240],
        }],
        params: vec![
            ParamRow {
                name: "skirt_r".to_string(),
                expr: "34 mm".to_string(),
                value: "34.000".to_string(),
                error: None,
            },
            ParamRow {
                name: "neck_r".to_string(),
                expr: "15 mm".to_string(),
                value: "15.000".to_string(),
                error: None,
            },
        ],
        overlay_3d_lines: comb_lines,
        show_curvature_combs: true,
        inspector: InspectorPanel::FeatureEdit {
            title: "Class-A Surface Continuity".to_string(),
            fields: vec![
                ("Continuity".to_string(), "G2 Curvature".to_string()),
                ("Profile".to_string(), "Cubic C2 NURBS".to_string()),
                ("Zebra Freq".to_string(), "14 Hz".to_string()),
                ("Comb Teeth".to_string(), format!("{} samples", steps + 1)),
                ("Peak κ".to_string(), format!("{peak_kappa:.3} mm⁻¹")),
            ],
            mode_chips: vec![("Zebra".to_string(), true), ("Combs".to_string(), true)],
        },
        sketch_dof_label: format!("Class-A Zebra (14 Hz) · C2/G2 · {} samples", steps + 1),
        selection_label: "G2 Blend · Curvature Combs".to_string(),
        scene,
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "A17_dark_class_a_zebra",
        part: "A",
        theme: ThemeMode::Dark,
        filename: "showcase/A17_dark_class_a_zebra.png",
        description: "Single smooth C2/G2 revolved cubic NURBS automotive aerodynamic housing in Zebra reflection mode with high-contrast cyan/orange 3D curvature combs",
        state,
    })
}
