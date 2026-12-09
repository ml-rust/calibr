//! Part A showcase scenes A06 through A09: direct edit, configurations, zebra, and section measure.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_PI_2, TAU};

use cadr::brep::{
    BrepModel, EntityKind, LocalRole, OriginFeature, PersistentRef, Surface, TessellationLod,
};
use calibr::model::{BodyId, ConfigId, EntityAnchor, FeatureId};
use calibr::view::{
    CadScene, DisplayMaterial, MeasurePrecision, MeasureTarget, SectionPlane, ShadingMode,
    ThemeMode, measure_targets,
};

use super::ShotSpec;
use super::common::{body_color_rgb, eval_cst, populate_scene};
use crate::components::icons::CadIcon;
use crate::error::AppError;
use crate::state::{
    BodyTreeRow, FeatureTreeRow, InspectorPanel, ParamRow, StudioState, WorkspaceMode,
};

pub(super) fn shot_a06_dark_direct_edit() -> Result<ShotSpec, AppError> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Stepped Block\"\n",
        "feature 1 box \"Base Plate\" body=1 {\n",
        "    origin = [0 mm, 0 mm, 0 mm]\n",
        "    width = 56 mm\n",
        "    depth = 40 mm\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 2 box \"Center Boss\" body=1 deps=1 {\n",
        "    origin = [14 mm, 8 mm, 10 mm]\n",
        "    width = 28 mm\n",
        "    depth = 24 mm\n",
        "    height = 8 mm\n",
        "    mode = merge\n",
        "}\n",
        "feature 3 offset_face \"Offset Boss +6\" body=1 deps=2 {\n",
        "    target = face:2:0:cap_end:0\n",
        "    distance = 6 mm\n",
        "}\n",
        "feature 4 fillet \"Base Edge Blends\" body=1 deps=3 {\n",
        "    radius = 3.5 mm\n",
        "    edges = near:[56 mm, 0 mm, 5 mm] | [56 mm, 40 mm, 5 mm]\n",
        "    edge_tol = 2 mm\n",
        "}\n",
    );
    let (_doc, eval) = eval_cst(src, None)?;
    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Dark;

    if let Some(bs) = eval.bodies.get(&BodyId(1)) {
        let mesh = bs
            .solid
            .model
            .tessellate_solid(bs.solid.solid, TessellationLod::Fine)?;
        scene.add_mesh(
            BodyId(1),
            "Stepped Block",
            mesh,
            DisplayMaterial::aluminum(),
            false,
        )?;

        let boss_anchor = EntityAnchor::from_persistent_ref(PersistentRef::root(
            OriginFeature::new(2, 0),
            EntityKind::Face,
            LocalRole::CapEnd { index: 0 },
        ));
        if let Ok(fid) = bs
            .solid
            .resolve_face_anchor(&bs.history, &boss_anchor, FeatureId(3))
        {
            scene.selection.selected_faces.insert((BodyId(1), fid));
        }
        for (fid, face) in bs.solid.model.faces.iter() {
            if matches!(face.surface, Surface::Cylinder { .. }) {
                scene.selection.selected_faces.insert((BodyId(1), fid));
            }
        }
        scene.selection.xray_selected = false;
    }
    scene.fit_all(1.3)?;
    scene.camera.orbit(-0.34, 0.25);
    scene.rebuild_render_meshes(scene.camera.eye);

    let state = StudioState {
        doc_title: "direct_edit_ptn.calibr".to_string(),
        workspace: WorkspaceMode::Part,
        active_tool: Some(CadIcon::OffsetFace),
        theme: ThemeMode::Dark,
        inspector: InspectorPanel::DirectEdit {
            title: "Direct Face Offset".to_string(),
            op_name: "OffsetFace (PTN Tracked)".to_string(),
            delta_label: "+6.000 mm (+Z)".to_string(),
            ptn_status: "2 downstream R3.5 fillets intact via PTN".to_string(),
        },
        features: vec![
            FeatureTreeRow {
                id: 1,
                body_id: Some(1),
                icon: CadIcon::Extrude,
                label: "Base Plate".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 2,
                body_id: Some(1),
                icon: CadIcon::Extrude,
                label: "Center Boss".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 3,
                body_id: Some(1),
                icon: CadIcon::OffsetFace,
                label: "Offset Boss +6".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: true,
            },
            FeatureTreeRow {
                id: 4,
                body_id: Some(1),
                icon: CadIcon::Fillet,
                label: "Base Edge Blends R3.5".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
        ],
        bodies: vec![BodyTreeRow {
            id: 1,
            label: "Stepped Block".to_string(),
            is_open_surface: false,
            visible: true,
            color_hex: body_color_rgb(DisplayMaterial::aluminum()),
        }],
        selection_label: "Top Boss + 2 R3.5 Fillets".to_string(),
        scene,
        world_triad_anchor: Some([28.0, 20.0, 24.0]),
        world_callouts: vec![(
            [12.0, 8.0, 18.0],
            [12.0, 8.0, 24.0],
            [-6.0, 4.0, 21.0],
            "OffsetFace dZ = +6.000 mm".to_string(),
        )],
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "A06_dark_direct_edit",
        part: "A",
        theme: ThemeMode::Dark,
        filename: "showcase/A06_dark_direct_edit.png",
        description: "Live OffsetFace direct edit with solid PBR shading, highlighted top boss and PTN fillets, and clear dimension callout",
        state,
    })
}

pub(super) fn shot_a07_light_configs() -> Result<ShotSpec, AppError> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "active_config 1\n",
        "param arm_len = 72 mm\n",
        "param web_w = 32 mm\n",
        "body 1 \"Configurable Arm\"\n",
        "feature 1 extrude \"Tapered Arm Web\" body=1 {\n",
        "    plane = xy@0 mm\n",
        "    points = [[0 mm, -16 mm], [28 mm, -16 mm], [arm_len - 18 mm, -11.5 mm], [arm_len, -11.5 mm], [arm_len, 11.5 mm], [arm_len - 18 mm, 11.5 mm], [28 mm, 16 mm], [0 mm, 16 mm]]\n",
        "    distance = 6 mm\n",
        "}\n",
        "feature 2 cylinder \"Pivot Hub Boss\" body=1 deps=1 {\n",
        "    plane = xy@5 mm\n",
        "    center = [14 mm, 0 mm]\n",
        "    radius = 12 mm\n",
        "    height = 13 mm\n",
        "    mode = merge\n",
        "}\n",
        "feature 3 cylinder \"Linkage Boss\" body=1 deps=2 {\n",
        "    plane = xy@5 mm\n",
        "    center = [arm_len - 9 mm, 0 mm]\n",
        "    radius = 7.5 mm\n",
        "    height = 9 mm\n",
        "    mode = merge\n",
        "}\n",
        "feature 4 hole \"Pivot Bore\" body=1 deps=3 {\n",
        "    entry_point = [14 mm, 0 mm, 18 mm]\n",
        "    direction = -z\n",
        "    diameter = 12 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 5 hole \"Linkage Bore\" body=1 deps=4 {\n",
        "    entry_point = [arm_len - 9 mm, 0 mm, 14 mm]\n",
        "    direction = -z\n",
        "    diameter = 7 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 6 box \"Lightening Pocket\" body=1 deps=5 {\n",
        "    origin = [30 mm, -4.5 mm, -1 mm]\n",
        "    width = 11 mm\n",
        "    depth = 9 mm\n",
        "    height = 8 mm\n",
        "    cut = true\n",
        "}\n",
        "feature 7 fillet \"Cosmetic Rounds\" body=1 deps=6 {\n",
        "    radius = 2.5 mm\n",
        "    edges = near:[0 mm, -16 mm, 3 mm] | [0 mm, 16 mm, 3 mm]\n",
        "    edge_tol = 2 mm\n",
        "}\n",
        "config 1 \"Production\" {\n",
        "    material = \"6061-T6\"\n",
        "    part_number = \"ARM-01\"\n",
        "}\n",
        "config 2 \"FEA Defeatured\" {\n",
        "    param arm_len = 62 mm\n",
        "    suppress 7 = true\n",
        "    bom_excluded = true\n",
        "    fea_defeature_min_radius_mm = 2.5\n",
        "}\n",
    );
    let (_d1, eval_prod) = eval_cst(src, Some(ConfigId(1)))?;
    let (_d2, eval_fea) = eval_cst(src, Some(ConfigId(2)))?;

    let m_prod = eval_prod
        .combined_mass
        .as_ref()
        .map_or(0.0, |m| m.mass * 1000.0);
    let m_fea = eval_fea
        .combined_mass
        .as_ref()
        .map_or(0.0, |m| m.mass * 1000.0);

    let arm_mat = DisplayMaterial {
        base_rgb: [0.74, 0.78, 0.83],
        metallic: 0.48,
        roughness: 0.42,
        opacity: 1.0,
        ..DisplayMaterial::default()
    };
    let mut mats = BTreeMap::new();
    mats.insert(BodyId(1), arm_mat);
    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Light;
    populate_scene(&mut scene, &eval_fea, &mats, &BTreeSet::new())?;

    let state = StudioState {
        doc_title: "family_arm.calibr".to_string(),
        configs: vec!["Production".to_string(), "FEA Defeatured".to_string()],
        active_config: "FEA Defeatured".to_string(),
        workspace: WorkspaceMode::Part,
        theme: ThemeMode::Light,
        inspector: InspectorPanel::FeatureEdit {
            title: "Configurations: FEA Defeatured".to_string(),
            fields: vec![
                ("Active Config".to_string(), "FEA Defeatured".to_string()),
                (
                    "arm_len override".to_string(),
                    "62.000 mm (was 72)".to_string(),
                ),
                (
                    "Suppressed Fillets".to_string(),
                    "Cosmetic R <= 2.5 mm".to_string(),
                ),
                (
                    "Mass Delta".to_string(),
                    format!("{:+.2} g vs Prod", m_fea - m_prod),
                ),
            ],
            mode_chips: vec![
                ("BOM Excluded".to_string(), true),
                ("Defeatured".to_string(), true),
            ],
        },
        features: vec![
            FeatureTreeRow {
                id: 1,
                body_id: Some(1),
                icon: CadIcon::Extrude,
                label: "Tapered Arm (62x32)".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 4,
                body_id: Some(1),
                icon: CadIcon::Hole,
                label: "Pivot Bore D12".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 6,
                body_id: Some(1),
                icon: CadIcon::CutExtrude,
                label: "Lightening Pocket".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 7,
                body_id: Some(1),
                icon: CadIcon::Fillet,
                label: "Cosmetic Rounds R2.5".to_string(),
                suppressed: true,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
        ],
        bodies: vec![BodyTreeRow {
            id: 1,
            label: "Configurable Arm".to_string(),
            is_open_surface: false,
            visible: true,
            color_hex: body_color_rgb(arm_mat),
        }],
        params: vec![
            ParamRow {
                name: "arm_len".to_string(),
                expr: "62 mm (ovr)".to_string(),
                value: "62.000".to_string(),
                error: None,
            },
            ParamRow {
                name: "web_w".to_string(),
                expr: "32 mm".to_string(),
                value: "32.000".to_string(),
                error: None,
            },
        ],
        scene,
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "A07_light_configs",
        part: "A",
        theme: ThemeMode::Light,
        filename: "showcase/A07_light_configs.png",
        description: "FamilyTable configuration switch (Production vs FEA Defeatured) on mechanical mounting arm with hubs, pocket, and mass delta",
        state,
    })
}

pub(super) fn shot_a08_dark_zebra() -> Result<ShotSpec, AppError> {
    use cadr::brep::{Profile2d, ProfileLoop2d, ProfileSegment2d, RevolveConfig, revolve_profile};
    let mut model = BrepModel::new();
    let segs = vec![
        ProfileSegment2d::Line {
            start: [14.0, 0.0],
            end: [32.0, 0.0],
        },
        ProfileSegment2d::Line {
            start: [32.0, 0.0],
            end: [32.0, 8.0],
        },
        ProfileSegment2d::Arc {
            center: [32.0, 24.0],
            radius: 16.0,
            start_angle: -FRAC_PI_2,
            sweep: -FRAC_PI_2,
        },
        ProfileSegment2d::Line {
            start: [16.0, 24.0],
            end: [16.0, 38.0],
        },
        ProfileSegment2d::Line {
            start: [16.0, 38.0],
            end: [14.0, 38.0],
        },
        ProfileSegment2d::Line {
            start: [14.0, 38.0],
            end: [14.0, 0.0],
        },
    ];
    let prof = Profile2d::new(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        ProfileLoop2d::from_segments(segs)?,
        Vec::new(),
    )?;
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
        "Axisymmetric Nozzle Blend",
        &model,
        solid_id,
        TessellationLod::Fine,
        DisplayMaterial::ceramic_white(),
    )?;
    scene.fit_all(1.4)?;
    scene.camera.orbit(-0.35, 0.22);
    scene.rebuild_render_meshes(scene.camera.eye);

    let state = StudioState {
        doc_title: "nozzle_transition.calibr".to_string(),
        workspace: WorkspaceMode::Inspect,
        active_tool: Some(CadIcon::Inspect),
        theme: ThemeMode::Dark,
        features: vec![FeatureTreeRow {
            id: 1,
            body_id: Some(1),
            icon: CadIcon::Revolve,
            label: "Toroidal Bell Revolve".to_string(),
            suppressed: false,
            rolled_back: false,
            has_error: false,
            is_selected: false,
        }],
        bodies: vec![BodyTreeRow {
            id: 1,
            label: "Axisymmetric Nozzle".to_string(),
            is_open_surface: false,
            visible: true,
            color_hex: [230, 234, 240],
        }],
        sketch_dof_label: "Zebra Stripes (14 Hz)".to_string(),
        scene,
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "A08_dark_zebra",
        part: "A",
        theme: ThemeMode::Dark,
        filename: "showcase/A08_dark_zebra.png",
        description: "Class-A surface G1/G2 inspection with ShadingMode::Zebra and analysis legend",
        state,
    })
}

pub(super) fn shot_a09_dark_section_measure() -> Result<ShotSpec, AppError> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Manifold Block\"\n",
        "body 2 \"Brass Bore Sleeve\"\n",
        "body 3 \"Dowel Pin (Uncut)\"\n",
        "feature 1 box \"Block\" body=1 {\n",
        "    origin = [-30 mm, -20 mm, 0 mm]\n",
        "    width = 60 mm\n",
        "    depth = 40 mm\n",
        "    height = 28 mm\n",
        "}\n",
        "feature 2 hole \"Primary Port\" body=1 deps=1 {\n",
        "    entry_point = [-12 mm, 0 mm, 28 mm]\n",
        "    direction = -z\n",
        "    diameter = 16 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 3 hole \"Secondary Port\" body=1 deps=2 {\n",
        "    entry_point = [14 mm, 0 mm, 28 mm]\n",
        "    direction = -z\n",
        "    diameter = 8 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 4 revolve \"Brass Sleeve\" body=2 {\n",
        "    plane = xz\n",
        "    points = [[-6 mm, 1 mm], [-4.1 mm, 1 mm], [-4.1 mm, 21 mm], [-6 mm, 21 mm]]\n",
        "    axis_origin = [-12 mm, 0 mm, 0 mm]\n",
        "    axis_dir = z\n",
        "    angle = 360 deg\n",
        "}\n",
        "feature 5 cylinder \"Alignment Pin\" body=3 {\n",
        "    plane = xy@0 mm\n",
        "    center = [14 mm, 0 mm]\n",
        "    radius = 3.8 mm\n",
        "    height = 34 mm\n",
        "}\n",
    );
    let (_doc, eval) = eval_cst(src, None)?;
    let mut mats = BTreeMap::new();
    mats.insert(BodyId(1), DisplayMaterial::aluminum());
    mats.insert(BodyId(2), DisplayMaterial::brass());
    mats.insert(BodyId(3), DisplayMaterial::steel());

    let mut fasteners = BTreeSet::new();
    fasteners.insert(BodyId(3));

    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Dark;
    scene
        .section
        .planes
        .push(SectionPlane::new([0.0, 0.0, 0.0], [0.0, -1.0, 0.0])?);
    scene
        .section
        .planes
        .push(SectionPlane::new([0.0, 0.0, 20.0], [0.0, 0.0, 1.0])?);
    scene.section.exclude_fasteners = true;
    scene.section.show_caps = true;
    scene.section.hatch_caps = true;
    populate_scene(&mut scene, &eval, &mats, &fasteners)?;

    let bore_a = MeasureTarget::Cylinder {
        origin: [-12.0, 0.0, 10.0],
        axis: [0.0, 0.0, 1.0],
        radius: 6.0,
    };
    let bore_b = MeasureTarget::Cylinder {
        origin: [14.0, 0.0, 10.0],
        axis: [0.0, 0.0, 1.0],
        radius: 4.0,
    };
    let m_res = measure_targets(&bore_a, &bore_b);

    let mass_summary = eval.combined_mass.as_ref().map(|mp| {
        format!(
            "Vol: {:.0} mm3 | Area: {:.0} mm2 | Mass: {:.1} g",
            mp.volume,
            mp.surface_area,
            mp.mass * 1000.0
        )
    });

    let state = StudioState {
        doc_title: "manifold_section.calibr".to_string(),
        workspace: WorkspaceMode::Inspect,
        active_tool: Some(CadIcon::Section),
        theme: ThemeMode::Dark,
        inspector: InspectorPanel::Measure(m_res),
        active_measures: vec![(m_res, MeasurePrecision::Millimetre(3))],
        world_callouts: vec![
            (
                [-12.0, 0.0, 18.0],
                [14.0, 0.0, 18.0],
                [1.0, 0.0, 28.0],
                "Center-to-Center: 26.000 mm".to_string(),
            ),
            (
                [-18.0, 0.0, 3.0],
                [18.0, 0.0, 3.0],
                [0.0, 4.0, -4.0],
                "Max Outer Wall: 36.000 mm".to_string(),
            ),
        ],
        mass_summary,
        features: vec![
            FeatureTreeRow {
                id: 1,
                body_id: Some(1),
                icon: CadIcon::Extrude,
                label: "Manifold Block".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 2,
                body_id: Some(1),
                icon: CadIcon::Hole,
                label: "Primary Port D16 + Sleeve".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: true,
            },
            FeatureTreeRow {
                id: 3,
                body_id: Some(1),
                icon: CadIcon::Hole,
                label: "Secondary Port D8".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: true,
            },
        ],
        bodies: vec![
            BodyTreeRow {
                id: 1,
                label: "Manifold Block".to_string(),
                is_open_surface: false,
                visible: true,
                color_hex: body_color_rgb(DisplayMaterial::aluminum()),
            },
            BodyTreeRow {
                id: 2,
                label: "Brass Sleeve".to_string(),
                is_open_surface: false,
                visible: true,
                color_hex: body_color_rgb(DisplayMaterial::brass()),
            },
            BodyTreeRow {
                id: 3,
                label: "Dowel Pin (Fastener)".to_string(),
                is_open_surface: false,
                visible: true,
                color_hex: body_color_rgb(DisplayMaterial::steel()),
            },
        ],
        sketch_dof_label: "Min Gap: 16.000 | C2C: 26.000 | Max: 36.000 mm".to_string(),
        selection_label: "2 Cylindrical Bores".to_string(),
        scene,
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "A09_dark_section_measure",
        part: "A",
        theme: ThemeMode::Dark,
        filename: "showcase/A09_dark_section_measure.png",
        description: "Multi-plane hatched Section view showing Brass Sleeve bore cross-section, uncut Alignment Pin, and aligned Measure callouts",
        state,
    })
}
