//! Multi-material hardware bracket assembly builders and the A10 assembly scene.

use std::collections::{BTreeMap, BTreeSet};

use calibr::features::PartEvaluation;
use calibr::model::{BodyId, CstDocument};
use calibr::view::{CadScene, DisplayMaterial, ThemeMode};

use super::ShotSpec;
use super::common::{body_color_rgb, bracket_eval_to_state, eval_cst, populate_scene};
use crate::components::icons::CadIcon;
use crate::error::AppError;
use crate::state::{BodyTreeRow, InspectorPanel, WorkspaceMode};

/// Builds a detailed multi-material bracket assembly with brushed aluminum bracket,
/// anodized clamp housing, C360 brass bearing bushing, and stepped M6 socket-head cap screws.
pub(super) fn build_hardware_bracket_eval() -> Result<(CstDocument, PartEvaluation), AppError> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "active_config 1\n",
        "param flange_w = 64 mm\n",
        "param span_y = 42 mm\n",
        "param web_h = 46 mm\n",
        "param wall = 12 mm\n",
        "body 1 \"Machined Bracket\"\n",
        "body 2 \"Bearing Clamp\"\n",
        "body 3 \"Brass Bushing\"\n",
        "body 4 \"M6 SHCS A\"\n",
        "body 5 \"M6 SHCS B\"\n",
        "feature 1 extrude \"L-Flange Base\" body=1 {\n",
        "    plane = xz\n",
        "    points = [[0 mm, 0 mm], [64 mm, 0 mm], [64 mm, 12 mm], [14 mm, 12 mm], [14 mm, 46 mm], [0 mm, 46 mm]]\n",
        "    distance = span_y\n",
        "    symmetric = true\n",
        "}\n",
        "feature 2 hole \"Clamp Mount A\" body=1 deps=1 {\n",
        "    entry_point = [46 mm, -11 mm, 12 mm]\n",
        "    direction = -z\n",
        "    diameter = 6.5 mm\n",
        "    cbore_diameter = 11 mm\n",
        "    cbore_depth = 3 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 3 hole \"Clamp Mount B\" body=1 deps=2 {\n",
        "    entry_point = [46 mm, 11 mm, 12 mm]\n",
        "    direction = -z\n",
        "    diameter = 6.5 mm\n",
        "    cbore_diameter = 11 mm\n",
        "    cbore_depth = 3 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 4 hole \"Shaft Bore\" body=1 deps=3 {\n",
        "    entry_point = [14 mm, 0 mm, 30 mm]\n",
        "    direction = -x\n",
        "    diameter = 14 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 5 fillet \"Corner Rounds\" body=1 deps=4 {\n",
        "    radius = 4 mm\n",
        "    edges = near:[64 mm, -21 mm, 6 mm] | [64 mm, 21 mm, 6 mm]\n",
        "    edge_tol = 2 mm\n",
        "}\n",
        "feature 6 cylinder \"Clamp Housing\" body=2 {\n",
        "    plane = yz@14 mm\n",
        "    center = [0 mm, 30 mm]\n",
        "    radius = 12 mm\n",
        "    height = 24 mm\n",
        "}\n",
        "feature 7 hole \"Bearing Bore\" body=2 deps=6 {\n",
        "    entry_point = [38 mm, 0 mm, 30 mm]\n",
        "    direction = -x\n",
        "    diameter = 14 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 8 cylinder \"Bushing Sleeve\" body=3 {\n",
        "    plane = yz@11 mm\n",
        "    center = [0 mm, 30 mm]\n",
        "    radius = 7.4 mm\n",
        "    height = 30 mm\n",
        "}\n",
        "feature 9 hole \"Bushing ID\" body=3 deps=8 {\n",
        "    entry_point = [41 mm, 0 mm, 30 mm]\n",
        "    direction = -x\n",
        "    diameter = 10 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 10 cylinder \"SHCS-A Shank\" body=4 {\n",
        "    plane = xy@0 mm\n",
        "    center = [46 mm, -11 mm]\n",
        "    radius = 3.0 mm\n",
        "    height = 12.5 mm\n",
        "}\n",
        "feature 11 cylinder \"SHCS-A Head\" body=4 deps=10 {\n",
        "    plane = xy@12 mm\n",
        "    center = [46 mm, -11 mm]\n",
        "    radius = 5.0 mm\n",
        "    height = 6.0 mm\n",
        "    mode = merge\n",
        "}\n",
        "feature 12 hole \"SHCS-A Socket\" body=4 deps=11 {\n",
        "    entry_point = [46 mm, -11 mm, 18 mm]\n",
        "    direction = -z\n",
        "    diameter = 5.0 mm\n",
        "    depth = 3.2 mm\n",
        "}\n",
        "feature 13 cylinder \"SHCS-B Shank\" body=5 {\n",
        "    plane = xy@0 mm\n",
        "    center = [46 mm, 11 mm]\n",
        "    radius = 3.0 mm\n",
        "    height = 12.5 mm\n",
        "}\n",
        "feature 14 cylinder \"SHCS-B Head\" body=5 deps=13 {\n",
        "    plane = xy@12 mm\n",
        "    center = [46 mm, 11 mm]\n",
        "    radius = 5.0 mm\n",
        "    height = 6.0 mm\n",
        "    mode = merge\n",
        "}\n",
        "feature 15 hole \"SHCS-B Socket\" body=5 deps=14 {\n",
        "    entry_point = [46 mm, 11 mm, 18 mm]\n",
        "    direction = -z\n",
        "    diameter = 5.0 mm\n",
        "    depth = 3.2 mm\n",
        "}\n",
        "config 1 \"Production\" {\n",
        "    material = \"6061-T6\"\n",
        "    part_number = \"BRK-204\"\n",
        "}\n",
    );
    eval_cst(src, None)
}

pub(super) fn hardware_materials() -> BTreeMap<BodyId, DisplayMaterial> {
    let mut mats = BTreeMap::new();
    // Brushed aluminum (#C5CDD6)
    mats.insert(
        BodyId(1),
        DisplayMaterial {
            base_rgb: [0.773, 0.804, 0.839],
            metallic: 0.88,
            roughness: 0.25,
            opacity: 1.0,
            ..DisplayMaterial::default()
        },
    );
    // Anodized blue bearing clamp
    mats.insert(
        BodyId(2),
        DisplayMaterial {
            base_rgb: [0.16, 0.42, 0.80],
            metallic: 0.76,
            roughness: 0.28,
            opacity: 1.0,
            ..DisplayMaterial::default()
        },
    );
    // Warm C360 brass bushing (#C8A24A)
    mats.insert(
        BodyId(3),
        DisplayMaterial {
            base_rgb: [0.784, 0.635, 0.290],
            metallic: 0.90,
            roughness: 0.26,
            opacity: 1.0,
            ..DisplayMaterial::default()
        },
    );
    // Dark oxide alloy steel socket-head cap screws (#3A3F47)
    let dark_oxide = DisplayMaterial {
        base_rgb: [0.227, 0.247, 0.278],
        metallic: 0.82,
        roughness: 0.36,
        opacity: 1.0,
        ..DisplayMaterial::default()
    };
    mats.insert(BodyId(4), dark_oxide);
    mats.insert(BodyId(5), dark_oxide);
    mats
}

pub(super) fn shot_a10_dark_assembly() -> Result<ShotSpec, AppError> {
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

    let (_, _, mass_g) = crate::document::compute_scene_mass_props(&state.scene);
    state.doc_title = "clamp_subassembly.calibr".to_string();
    state.workspace = WorkspaceMode::Assembly;
    state.active_tool = Some(CadIcon::Assembly);
    state.witness_lines = vec![
        (
            [46.0, -11.0, 0.0],
            [46.0, -11.0, 24.0],
            [0.22, 0.78, 0.94, 0.9],
        ),
        (
            [46.0, 11.0, 0.0],
            [46.0, 11.0, 24.0],
            [0.22, 0.78, 0.94, 0.9],
        ),
        ([0.0, 0.0, 30.0], [45.0, 0.0, 30.0], [0.95, 0.72, 0.24, 0.9]),
    ];
    state.colored_callouts = vec![
        (
            (
                [14.0, 0.0, 30.0],
                [41.0, 0.0, 30.0],
                [26.0, 0.0, 46.0],
                "Concentric: Brass Bushing".to_string(),
            ),
            [0.95, 0.72, 0.24, 1.0],
        ),
        (
            (
                [46.0, -11.0, 18.0],
                [46.0, 11.0, 18.0],
                [54.0, 0.0, 26.0],
                "2x M6 SHCS Oxide".to_string(),
            ),
            [0.22, 0.78, 0.94, 1.0],
        ),
    ];
    state.inspector = InspectorPanel::FeatureEdit {
        title: "Assembly Mates & BOM".to_string(),
        fields: vec![
            ("Mate 1".to_string(), "Coincident (Flange)".to_string()),
            ("Mate 2".to_string(), "Concentric (Bushing)".to_string()),
            ("Mate 3".to_string(), "M6-A (46, -11 mm)".to_string()),
            ("Mate 4".to_string(), "M6-B (46, +11 mm)".to_string()),
            ("BOM Parts".to_string(), "5 inst (4 unique)".to_string()),
            ("Mass".to_string(), format!("{mass_g:.1} g")),
        ],
        mode_chips: vec![
            ("Mates OK".to_string(), true),
            ("0 Clashes".to_string(), true),
            ("BOM".to_string(), false),
        ],
    };
    state.sketch_dof_label = "Assembly: 0 DOF (4 Mates)".to_string();
    state.selection_label = "5 parts · 0 collisions".to_string();

    Ok(ShotSpec {
        id: "A10_dark_assembly",
        part: "A",
        theme: ThemeMode::Dark,
        filename: "showcase/A10_dark_assembly.png",
        description: "Assembly workspace with brushed aluminum bracket, anodized clamp, brass bushing, dark-oxide stepped M6 socket-head cap screws, mate axes, and Mates/BOM inspector",
        state,
    })
}
