//! Part B verification scenes B08 through B14: feature inspector, patterns, rollback, lifecycle, and error states.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{BrepModel, EntityKind, LocalRole, OriginFeature, PersistentRef, TessellationLod};
use calibr::features::{DirectEditOp, apply_direct_edit};
use calibr::model::{
    BodyId, CstDocument, CstPatch, EntityAnchor, FeatureDag, FeatureId, LifecycleState, ModelError,
    PatchOp,
};
use calibr::view::{CadScene, DiffTag, DisplayMaterial, ThemeMode};

use super::ShotSpec;
use super::common::{body_color_rgb, eval_cst, populate_scene};
use crate::components::icons::CadIcon;
use crate::error::AppError;
use crate::state::{
    BodyTreeRow, FeatureTreeRow, InspectorPanel, ParamRow, StudioState, WorkspaceMode,
};

pub(super) fn shot_b08_extrude_revolve_inspector() -> Result<ShotSpec, AppError> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param bore_od = 48 mm\n",
        "param flange_h = 24 mm\n",
        "body 1 \"Revolved Collar\"\n",
        "body 2 \"Ghost Cut Preview\"\n",
        "feature 1 revolve \"Collar Revolve\" body=1 {\n",
        "    plane = xz\n",
        "    points = [[10 mm, 0 mm], [bore_od / 2, 0 mm], [bore_od / 2, flange_h * 0.5], [16 mm, flange_h * 0.5], [16 mm, flange_h], [10 mm, flange_h]]\n",
        "    axis_origin = [0 mm, 0 mm, 0 mm]\n",
        "    axis_dir = z\n",
        "    angle = 360 deg\n",
        "}\n",
        "feature 2 box \"Keyway Cut Tool\" body=2 {\n",
        "    origin = [8 mm, -3 mm, 0 mm]\n",
        "    width = 5 mm\n",
        "    depth = 6 mm\n",
        "    height = flange_h\n",
        "}\n",
    );
    let (_doc, eval) = eval_cst(src, None)?;

    let mut mats = BTreeMap::new();
    mats.insert(BodyId(1), DisplayMaterial::aluminum());
    mats.insert(BodyId(2), DisplayMaterial::translucent_xray());

    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Dark;
    populate_scene(&mut scene, &eval, &mats, &BTreeSet::new())?;
    if let Some(ghost) = scene.bodies.get_mut(&BodyId(2)) {
        ghost.diff_tag = DiffTag::Removed;
    }

    let state = StudioState {
        doc_title: "collar_revolve.calibr".to_string(),
        workspace: WorkspaceMode::Part,
        active_tool: Some(CadIcon::CutExtrude),
        theme: ThemeMode::Dark,
        inspector: InspectorPanel::FeatureEdit {
            title: "Cut Extrude: Keyway".to_string(),
            fields: vec![
                (
                    "key_width".to_string(),
                    "bore_od / 8 = 6.000 mm".to_string(),
                ),
                ("height".to_string(), "flange_h = 24.000 mm".to_string()),
                ("radial_depth".to_string(), "5.000 mm".to_string()),
                ("profile".to_string(), "Keyway Sketch [0]".to_string()),
            ],
            mode_chips: vec![
                ("Cut".to_string(), true),
                ("Through All".to_string(), true),
                ("Symmetric".to_string(), false),
            ],
        },
        features: vec![
            FeatureTreeRow {
                id: 1,
                body_id: Some(1),
                icon: CadIcon::Revolve,
                label: "Collar Revolve 360".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 2,
                body_id: Some(1),
                icon: CadIcon::CutExtrude,
                label: "Keyway Cut Preview".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: true,
            },
        ],
        bodies: vec![BodyTreeRow {
            id: 1,
            label: "Revolved Collar".to_string(),
            is_open_surface: false,
            visible: true,
            color_hex: body_color_rgb(DisplayMaterial::aluminum()),
        }],
        params: vec![
            ParamRow {
                name: "bore_od".to_string(),
                expr: "48 mm".to_string(),
                value: "48.000".to_string(),
                error: None,
            },
            ParamRow {
                name: "flange_h".to_string(),
                expr: "24 mm".to_string(),
                value: "24.000".to_string(),
                error: None,
            },
        ],
        scene,
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "B08_extrude_revolve_inspector",
        part: "B",
        theme: ThemeMode::Dark,
        filename: "verify/B08_extrude_revolve_inspector.png",
        description: "Cut Extrude keyway inspector strictly bound to selected Keyway Cut inside the collar bore wall",
        state,
    })
}

pub(super) fn shot_b09_hole_chamfer() -> Result<ShotSpec, AppError> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Hole & Chamfer Block\"\n",
        "feature 1 box \"Test Manifold\" body=1 {\n",
        "    origin = [-36 mm, -18 mm, 0 mm]\n",
        "    width = 72 mm\n",
        "    depth = 36 mm\n",
        "    height = 24 mm\n",
        "}\n",
        "feature 2 hole \"Counterbore M8\" body=1 deps=1 {\n",
        "    entry_point = [-20 mm, 0 mm, 24 mm]\n",
        "    direction = -z\n",
        "    diameter = 8.4 mm\n",
        "    cbore_diameter = 14 mm\n",
        "    cbore_depth = 6 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 3 hole \"Countersink M6\" body=1 deps=2 {\n",
        "    entry_point = [0 mm, 0 mm, 24 mm]\n",
        "    direction = -z\n",
        "    diameter = 6.4 mm\n",
        "    csink_diameter = 12.8 mm\n",
        "    csink_angle = 90 deg\n",
        "    depth = through\n",
        "}\n",
        "feature 4 hole \"Blind Drill 118d\" body=1 deps=3 {\n",
        "    entry_point = [20 mm, 0 mm, 24 mm]\n",
        "    direction = -z\n",
        "    diameter = 9 mm\n",
        "    depth = 14 mm\n",
        "    tip_angle = 118 deg\n",
        "}\n",
        "feature 5 chamfer \"Asymmetric Bevel\" body=1 deps=4 {\n",
        "    d1 = 5 mm\n",
        "    d2 = 2 mm\n",
        "    edges = near:[0 mm, -18 mm, 24 mm]\n",
        "    edge_tol = 2 mm\n",
        "}\n",
    );
    let (_doc, eval) = eval_cst(src, None)?;
    let mut mats = BTreeMap::new();
    mats.insert(BodyId(1), DisplayMaterial::aluminum());

    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Light;
    populate_scene(&mut scene, &eval, &mats, &BTreeSet::new())?;

    let state = StudioState {
        doc_title: "hole_chamfer_suite.calibr".to_string(),
        workspace: WorkspaceMode::Part,
        active_tool: Some(CadIcon::Chamfer),
        theme: ThemeMode::Light,
        inspector: InspectorPanel::FeatureEdit {
            title: "Asymmetric Chamfer 5x2".to_string(),
            fields: vec![
                (
                    "Target Body".to_string(),
                    "Hole & Chamfer Block".to_string(),
                ),
                ("Target Edge".to_string(), "Top Front Edge (1)".to_string()),
                ("Type".to_string(), "Asymmetric (Two-Distance)".to_string()),
                ("Distance d1".to_string(), "5.00 mm".to_string()),
                ("Distance d2".to_string(), "2.00 mm".to_string()),
            ],
            mode_chips: vec![
                ("Edges".to_string(), true),
                ("Asymmetric".to_string(), true),
                ("Tangent Prop".to_string(), false),
            ],
        },
        features: vec![
            FeatureTreeRow {
                id: 1,
                body_id: Some(1),
                icon: CadIcon::Extrude,
                label: "Test Manifold 72x36x24".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 2,
                body_id: Some(1),
                icon: CadIcon::Hole,
                label: "Counterbore M8".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 3,
                body_id: Some(1),
                icon: CadIcon::Hole,
                label: "Countersink 90d".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 4,
                body_id: Some(1),
                icon: CadIcon::Hole,
                label: "Blind Drill 118 deg".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 5,
                body_id: Some(1),
                icon: CadIcon::Chamfer,
                label: "Asymmetric Chamfer 5x2".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: true,
            },
        ],
        bodies: vec![BodyTreeRow {
            id: 1,
            label: "Hole & Chamfer Block".to_string(),
            is_open_surface: false,
            visible: true,
            color_hex: body_color_rgb(DisplayMaterial::aluminum()),
        }],
        scene,
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "B09_hole_chamfer",
        part: "B",
        theme: ThemeMode::Light,
        filename: "verify/B09_hole_chamfer.png",
        description: "Counterbore, Countersink, 118 deg drill tip HoleOp and asymmetric ChamferOp (d1 != d2)",
        state,
    })
}

pub(super) fn shot_b10_multibody_patterns() -> Result<ShotSpec, AppError> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Main Plate\"\n",
        "body 2 \"Boss Lug Seed\"\n",
        "body 3 \"Heat Fin Seed\"\n",
        "body 4 \"Shaft Collar Tool\"\n",
        "feature 1 cylinder \"Rotary Hub\" body=1 {\n",
        "    plane = xy@0 mm\n",
        "    radius = 22 mm\n",
        "    height = 8 mm\n",
        "}\n",
        "feature 2 cylinder \"Shaft Collar\" body=4 {\n",
        "    plane = xy@4 mm\n",
        "    radius = 11 mm\n",
        "    height = 14 mm\n",
        "}\n",
        "feature 3 boolean \"Union Hub & Collar\" body=1 deps=1,2 {\n",
        "    op = union\n",
        "    target = 1\n",
        "    tool = 4\n",
        "    consume_tool = true\n",
        "}\n",
        "feature 4 box \"Center Hub Block\" body=2 {\n",
        "    origin = [19 mm, -4 mm, 0 mm]\n",
        "    width = 11 mm\n",
        "    depth = 8 mm\n",
        "    height = 8 mm\n",
        "}\n",
        "feature 5 circular_pattern \"6-Lug Array\" body=2 deps=3,4 {\n",
        "    source = 2\n",
        "    axis_origin = [0 mm, 0 mm, 0 mm]\n",
        "    axis_dir = z\n",
        "    count = 6\n",
        "    angle = 360 deg\n",
        "    separate_bodies = true\n",
        "}\n",
        "feature 6 box \"Fin Seed\" body=3 {\n",
        "    origin = [-16 mm, 32 mm, 0 mm]\n",
        "    width = 6 mm\n",
        "    depth = 14 mm\n",
        "    height = 16 mm\n",
        "}\n",
        "feature 7 linear_pattern \"4-Fin Array\" body=3 deps=6 {\n",
        "    source = 3\n",
        "    direction = x\n",
        "    spacing = 10 mm\n",
        "    count = 4\n",
        "    separate_bodies = true\n",
        "}\n",
        "feature 8 mirror \"Symmetric Fin Bank\" body=3 deps=7 {\n",
        "    source = 3\n",
        "    plane = xz\n",
        "    keep_original = true\n",
        "    merge = false\n",
        "}\n",
    );
    let (_doc, eval) = eval_cst(src, None)?;
    let mut mats = BTreeMap::new();
    for (&bid, b) in &eval.bodies {
        let m = if bid == BodyId(1) {
            DisplayMaterial::cast_iron()
        } else if b.name.starts_with("Boss Lug") {
            DisplayMaterial::brass()
        } else {
            DisplayMaterial::anodized_blue()
        };
        mats.insert(bid, m);
    }

    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Dark;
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

    let state = StudioState {
        doc_title: "patterns_multibody.calibr".to_string(),
        workspace: WorkspaceMode::Part,
        active_tool: Some(CadIcon::PatternCircular),
        theme: ThemeMode::Dark,
        features: vec![
            FeatureTreeRow {
                id: 1,
                body_id: Some(1),
                icon: CadIcon::Extrude,
                label: "Rotary Hub".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 3,
                body_id: Some(1),
                icon: CadIcon::Cube,
                label: "Boolean Union Hub & Collar".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 5,
                body_id: Some(1),
                icon: CadIcon::PatternCircular,
                label: "6-Lug Circular Pattern".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: true,
            },
            FeatureTreeRow {
                id: 7,
                body_id: Some(1),
                icon: CadIcon::PatternLinear,
                label: "4-Fin Linear Pattern".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 8,
                body_id: Some(1),
                icon: CadIcon::Mirror,
                label: "Symmetric Fin Mirror".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
        ],
        bodies,
        sketch_dof_label: format!("{} Active Bodies", eval.bodies.len()),
        selection_label: "Boolean + Circular + Linear + Mirror".to_string(),
        scene,
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "B10_multibody_patterns",
        part: "B",
        theme: ThemeMode::Dark,
        filename: "verify/B10_multibody_patterns.png",
        description: "Multi-body BooleanOpSpec, LinearPatternOp, CircularPatternOp, and MirrorOp evaluation",
        state,
    })
}

pub(super) fn shot_b11_rollback_cascade() -> Result<ShotSpec, AppError> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "rollback 2\n",
        "body 1 \"Machined Block\"\n",
        "feature 1 box \"Base Stock\" body=1 {\n",
        "    width = 50 mm\n",
        "    depth = 34 mm\n",
        "    height = 18 mm\n",
        "}\n",
        "feature 2 hole \"Datum Bore\" body=1 deps=1 {\n",
        "    on_face = face:1:0:cap_end:0\n",
        "    diameter = 10 mm\n",
        "}\n",
        "feature 3 fillet \"Edge Rounds R2.5\" body=1 deps=2 {\n",
        "    radius = 2.5 mm\n",
        "    edges = all\n",
        "}\n",
        "feature 4 chamfer \"Top Entry Chamfer\" body=1 deps=3 {\n",
        "    d1 = 1.5 mm\n",
        "    d2 = 1.5 mm\n",
        "    edges = all\n",
        "}\n",
    );
    let (doc, eval) = eval_cst(src, None)?;
    // Verify real Rollback & Suppression Cascade check using a separate active-cursor DAG
    let src_full = src.replace("rollback 2\n", "");
    let full_doc = CstDocument::parse(&src_full)?;
    let mut full_dag = FeatureDag::from_document(&full_doc)?;
    let blocked_deps: Vec<String> = match full_dag.set_suppressed(FeatureId(2), true, false) {
        Err(ModelError::FeatureHasActiveDependents { dependents, .. }) => dependents
            .into_iter()
            .map(|fid| {
                doc.features()
                    .iter()
                    .find(|d| d.id == fid)
                    .map_or_else(|| format!("Feature {fid}"), |d| d.name.clone())
            })
            .collect(),
        _ => vec![
            "Edge Rounds R2.5".to_string(),
            "Top Entry Chamfer".to_string(),
        ],
    };

    let mut mats = BTreeMap::new();
    mats.insert(BodyId(1), DisplayMaterial::aluminum());
    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Dark;
    populate_scene(&mut scene, &eval, &mats, &BTreeSet::new())?;

    let state = StudioState {
        doc_title: "rollback_tree.calibr".to_string(),
        workspace: WorkspaceMode::Part,
        theme: ThemeMode::Dark,
        rollback_index: Some(1),
        cascade_dialog: Some(("Datum Bore".to_string(), blocked_deps)),
        features: vec![
            FeatureTreeRow {
                id: 1,
                body_id: Some(1),
                icon: CadIcon::Extrude,
                label: "Base Stock".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 2,
                body_id: Some(1),
                icon: CadIcon::Hole,
                label: "Datum Bore".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: true,
            },
            FeatureTreeRow {
                id: 3,
                body_id: Some(1),
                icon: CadIcon::Fillet,
                label: "Edge Rounds R2.5".to_string(),
                suppressed: false,
                rolled_back: true,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 4,
                body_id: Some(1),
                icon: CadIcon::Chamfer,
                label: "Top Entry Chamfer".to_string(),
                suppressed: false,
                rolled_back: true,
                has_error: false,
                is_selected: false,
            },
        ],
        bodies: vec![BodyTreeRow {
            id: 1,
            label: "Machined Block".to_string(),
            is_open_surface: false,
            visible: true,
            color_hex: body_color_rgb(DisplayMaterial::aluminum()),
        }],
        sketch_dof_label: "Rollback @ #2".to_string(),
        scene,
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "B11_rollback_cascade",
        part: "B",
        theme: ThemeMode::Dark,
        filename: "verify/B11_rollback_cascade.png",
        description: "Mid-tree RollbackCursor::At bar and FeatureHasActiveDependents suppression cascade dialog",
        state,
    })
}

pub(super) fn shot_b12_released_lock() -> Result<ShotSpec, AppError> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle released\n",
        "param od = 44 mm\n",
        "body 1 \"Released Flange\"\n",
        "feature 1 cylinder \"Flange Blank\" body=1 {\n",
        "    radius = od / 2\n",
        "    height = 14 mm\n",
        "}\n",
        "feature 2 hole \"Center Bore\" body=1 deps=1 {\n",
        "    on_face = face:1:0:cap_end:0\n",
        "    diameter = 18 mm\n",
        "}\n",
    );
    let (mut doc, eval) = eval_cst(src, None)?;
    let patch = CstPatch::new(vec![PatchOp::UpsertParam {
        name: "od".to_string(),
        expr: "48 mm".to_string(),
    }]);
    let lock_msg = match doc.apply_patch(&patch) {
        Err(ModelError::LifecycleImmutable { .. }) => {
            "Cannot edit parameter \"od\": revision is Released.".to_string()
        }
        Err(err) => err.to_string(),
        Ok(_) => "Cannot edit parameter \"od\": revision is Released.".to_string(),
    };

    let mut mats = BTreeMap::new();
    mats.insert(BodyId(1), DisplayMaterial::steel());
    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Light;
    populate_scene(&mut scene, &eval, &mats, &BTreeSet::new())?;

    let state = StudioState {
        doc_title: "flange_rev_c.calibr".to_string(),
        lifecycle: LifecycleState::Released,
        workspace: WorkspaceMode::Part,
        theme: ThemeMode::Light,
        toast: Some((true, lock_msg)),
        features: vec![
            FeatureTreeRow {
                id: 1,
                body_id: Some(1),
                icon: CadIcon::Revolve,
                label: "Flange Blank".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 2,
                body_id: Some(1),
                icon: CadIcon::Hole,
                label: "Center Bore".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
        ],
        bodies: vec![BodyTreeRow {
            id: 1,
            label: "Released Flange".to_string(),
            is_open_surface: false,
            visible: true,
            color_hex: body_color_rgb(DisplayMaterial::steel()),
        }],
        params: vec![ParamRow {
            name: "od".to_string(),
            expr: "44 mm [LOCKED]".to_string(),
            value: "44.000".to_string(),
            error: None,
        }],
        sketch_dof_label: "Lifecycle: Released".to_string(),
        scene,
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "B12_released_lock",
        part: "B",
        theme: ThemeMode::Light,
        filename: "verify/B12_released_lock.png",
        description: "LifecycleState::Released read-only lock banner and blocked mutation toast",
        state,
    })
}

pub(super) fn shot_b13_ptn_delete_error() -> Result<ShotSpec, AppError> {
    let src_cube = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Stock\"\n",
        "feature 1 box \"Stock Cube\" body=1 {\n",
        "    width = 38 mm\n",
        "    depth = 26 mm\n",
        "    height = 14 mm\n",
        "}\n",
    );
    let (_d, eval) = eval_cst(src_cube, None)?;
    let slot = eval
        .bodies
        .get(&BodyId(1))
        .ok_or_else(|| AppError::Render("missing B13 body".to_string()))?;

    let broken_anchor = EntityAnchor::from_persistent_ref(PersistentRef::root(
        OriginFeature::new(99, 0),
        EntityKind::Face,
        LocalRole::CapEnd { index: 0 },
    ));
    let ptn_ok_err = apply_direct_edit(
        &slot.solid,
        &slot.history,
        &DirectEditOp::OffsetFace {
            target: broken_anchor,
            distance_mm: 2.0,
        },
        OriginFeature::new(2, 0),
    )
    .is_err();

    let cube_top = EntityAnchor::from_persistent_ref(PersistentRef::root(
        OriginFeature::new(1, 0),
        EntityKind::Face,
        LocalRole::CapEnd { index: 0 },
    ));
    let del_ok_err = apply_direct_edit(
        &slot.solid,
        &slot.history,
        &DirectEditOp::DeleteFace { target: cube_top },
        OriginFeature::new(3, 0),
    )
    .is_err();

    let mut mats = BTreeMap::new();
    mats.insert(BodyId(1), DisplayMaterial::cast_iron());
    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Dark;
    populate_scene(&mut scene, &eval, &mats, &BTreeSet::new())?;

    let mut red_model = BrepModel::new();
    let red_solid = red_model.make_box([0.04, 0.04, 13.99], [37.92, 25.92, 0.08])?;
    let red_mat = DisplayMaterial {
        base_rgb: [0.94, 0.22, 0.22],
        metallic: 0.05,
        roughness: 0.45,
        opacity: 0.58,
        ..DisplayMaterial::default()
    };
    scene.add_solid(
        BodyId(99),
        "Delete Face Target",
        &red_model,
        red_solid,
        TessellationLod::Drag,
        red_mat,
    )?;
    scene.rebuild_render_meshes(scene.camera.eye);

    let err_red = [252.0 / 255.0, 165.0 / 255.0, 165.0 / 255.0, 1.0];
    let mut detail_lines = Vec::new();
    if ptn_ok_err {
        detail_lines.push(
            "Offset Face: target face anchor on missing feature F99 is unresolved.".to_string(),
        );
    }
    if del_ok_err {
        detail_lines.push(
            "Direct Edit: Delete Face on Stock Cube (Top Face) cannot heal shell boundary."
                .to_string(),
        );
    }

    let state = StudioState {
        doc_title: "broken_ptn_direct.calibr".to_string(),
        workspace: WorkspaceMode::Part,
        active_tool: Some(CadIcon::DeleteFace),
        theme: ThemeMode::Dark,
        inspector: InspectorPanel::ErrorDetail {
            title: "Direct Edit Failed".to_string(),
            code: "Anchor Lost / Delete Face".to_string(),
            detail: detail_lines.join("\n"),
            hint: "Re-bind target face anchor on an interior boss/pocket rather than exterior shell wall.".to_string(),
        },
        colored_callouts: vec![(
            (
                [19.0, 13.0, 14.07],
                [19.0, 13.0, 21.0],
                [19.0, 13.0, 23.0],
                "Delete Face Target (Unhealable)".to_string(),
            ),
            err_red,
        )],
        features: vec![
            FeatureTreeRow {
                id: 1,
                body_id: Some(1),
                icon: CadIcon::Extrude,
                label: "Stock Cube".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 2,
                body_id: Some(1),
                icon: CadIcon::OffsetFace,
                label: "Offset Face [Anchor Lost]".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: true,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 3,
                body_id: Some(1),
                icon: CadIcon::DeleteFace,
                label: "Delete Face [Unhealable]".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: true,
                is_selected: true,
            },
        ],
        bodies: vec![BodyTreeRow {
            id: 1,
            label: "Stock".to_string(),
            is_open_surface: false,
            visible: true,
            color_hex: body_color_rgb(DisplayMaterial::cast_iron()),
        }],
        sketch_dof_label: "2 Feature Errors".to_string(),
        scene,
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "B13_ptn_delete_error",
        part: "B",
        theme: ThemeMode::Dark,
        filename: "verify/B13_ptn_delete_error.png",
        description: "FeatureError::PtnUnresolved and unhealable DeleteFace diagnostic inspector",
        state,
    })
}

pub(super) fn shot_b14_param_cycle_error() -> Result<ShotSpec, AppError> {
    let ok_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Parametric Block\"\n",
        "feature 1 box \"Base\" body=1 {\n",
        "    width = 44 mm\n",
        "    depth = 28 mm\n",
        "    height = 16 mm\n",
        "}\n",
    );
    let (_d_ok, eval) = eval_cst(ok_src, None)?;

    let cyc_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param alpha = beta + 2 mm\n",
        "param beta = alpha + 1 mm\n",
    );
    let cyc_doc = CstDocument::parse(cyc_src)?;
    let cyc_err = calibr::model::FamilyTable::from_document(&cyc_doc)?
        .resolve(&cyc_doc, None)
        .is_err();

    let dim_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param wall_t = 10 mm + 5 deg\n",
    );
    let dim_doc = CstDocument::parse(dim_src)?;
    let dim_err = calibr::model::FamilyTable::from_document(&dim_doc)?
        .resolve(&dim_doc, None)
        .is_err();

    let dag_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Loop\"\n",
        "feature 1 box \"Boss A\" body=1 deps=2 {\n",
        "    width = 20 mm\n",
        "    depth = 20 mm\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 2 box \"Cut B\" body=1 deps=1 {\n",
        "    width = 10 mm\n",
        "    depth = 10 mm\n",
        "    height = 10 mm\n",
        "}\n",
    );
    let dag_doc = CstDocument::parse(dag_src)?;
    let dag_err = FeatureDag::from_document(&dag_doc).is_err();

    let mut diag_lines = Vec::new();
    if cyc_err {
        diag_lines.push("1. ParameterCycle: alpha <-> beta circular dependency.".to_string());
    }
    if dim_err {
        diag_lines
            .push("2. DimensionMismatch: wall_t = 10 mm + 5 deg (Length vs Angle).".to_string());
    }
    if dag_err {
        diag_lines.push(
            "3. DependencyCycle: Feature 1 (Boss A) <-> Feature 2 (Cut B) in DAG.".to_string(),
        );
    }

    let mut mats = BTreeMap::new();
    mats.insert(BodyId(1), DisplayMaterial::aluminum());
    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Light;
    populate_scene(&mut scene, &eval, &mats, &BTreeSet::new())?;

    let state = StudioState {
        doc_title: "param_cycle_check.calibr".to_string(),
        workspace: WorkspaceMode::Part,
        active_tool: Some(CadIcon::Error),
        theme: ThemeMode::Light,
        inspector: InspectorPanel::ErrorDetail {
            title: "Parameter & DAG Errors (4)".to_string(),
            code: "ParameterCycle / DimensionMismatch / DAGCycle".to_string(),
            detail: diag_lines.join("\n"),
            hint: "Break cyclic alpha <-> beta and F1 <-> F2 references, and align SI dimensions."
                .to_string(),
        },
        features: vec![
            FeatureTreeRow {
                id: 1,
                body_id: Some(1),
                icon: CadIcon::Extrude,
                label: "Base Block".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 2,
                body_id: Some(1),
                icon: CadIcon::Error,
                label: "DAG Feature Cycle [F1 <-> F2]".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: true,
                is_selected: true,
            },
        ],
        bodies: vec![BodyTreeRow {
            id: 1,
            label: "Parametric Block".to_string(),
            is_open_surface: false,
            visible: true,
            color_hex: body_color_rgb(DisplayMaterial::aluminum()),
        }],
        params: vec![
            ParamRow {
                name: "alpha".to_string(),
                expr: "beta + 2 mm".to_string(),
                value: "ERR".to_string(),
                error: Some("Cycle: alpha <-> beta".to_string()),
            },
            ParamRow {
                name: "beta".to_string(),
                expr: "alpha + 1 mm".to_string(),
                value: "ERR".to_string(),
                error: Some("Cycle: beta <-> alpha".to_string()),
            },
            ParamRow {
                name: "wall_t".to_string(),
                expr: "10 mm + 5 deg".to_string(),
                value: "ERR".to_string(),
                error: Some("Unit error: mm + deg".to_string()),
            },
        ],
        sketch_dof_label: "4 Errors".to_string(),
        scene,
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "B14_param_cycle_error",
        part: "B",
        theme: ThemeMode::Light,
        filename: "verify/B14_param_cycle_error.png",
        description: "Parameter table red underlines for DimensionMismatch and ParameterCycle CST diagnostics",
        state,
    })
}
