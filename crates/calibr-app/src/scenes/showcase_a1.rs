//! Part A showcase scenes A01 through A05: bracket, housing, sketch, CST diff, and STEP heal.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{BrepModel, Curve, EdgeId, Surface, TessellationLod, VertexId};
use calibr::model::BodyId;
use calibr::sketch::{IconCullConfig, PointHandle, Sketch2d, SketchConstraint, analyze_sketch};
use calibr::step::{
    StepBody, StepBodyKind, StepExportConfig, StepImportConfig, export_step, import_step,
};
use calibr::view::{
    CadScene, DiffTag, DisplayMaterial, ProjectionMode, StandardView, ThemeMode, ThemePalette,
};

use super::ShotSpec;
use super::common::{
    body_color_rgb, bracket_state, brep_vertex_point, eval_cst, populate_scene,
    tessellate_open_planar_shell,
};
use crate::components::icons::CadIcon;
use crate::error::AppError;
use crate::state::{
    BodyTreeRow, FeatureTreeRow, InspectorPanel, ParamRow, StudioState, WorkspaceMode,
};

pub(super) fn shot_a01_dark_bracket() -> Result<ShotSpec, AppError> {
    let state = bracket_state(ThemeMode::Dark, false)?;
    Ok(ShotSpec {
        id: "A01_dark_bracket",
        part: "A",
        theme: ThemeMode::Dark,
        filename: "showcase/A01_dark_bracket.png",
        description: "Multi-body machined aluminum bracket + anodized blue bearing clamp + idle hidden inspector",
        state,
    })
}

pub(super) fn shot_a02_light_housing() -> Result<ShotSpec, AppError> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param bore_d = 18 mm\n",
        "param boss_r = 17 mm\n",
        "body 1 \"Gearbox Cast Housing\"\n",
        "body 2 \"Brass Bearing Collar\"\n",
        "body 3 \"Inspection Cover\"\n",
        "body 4 \"Retainer Dowel\"\n",
        "feature 1 box \"Flange Base\" body=1 {\n",
        "    origin = [-34 mm, -26 mm, 0 mm]\n",
        "    width = 68 mm\n",
        "    depth = 52 mm\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 2 box \"Housing Body\" body=1 deps=1 {\n",
        "    origin = [-26 mm, -20 mm, 9 mm]\n",
        "    width = 52 mm\n",
        "    depth = 40 mm\n",
        "    height = 18 mm\n",
        "    mode = merge\n",
        "}\n",
        "feature 3 cylinder \"Bearing Boss\" body=1 deps=2 {\n",
        "    plane = xy@26 mm\n",
        "    radius = boss_r\n",
        "    height = 8 mm\n",
        "    mode = merge\n",
        "}\n",
        "feature 4 hole \"Main Bore\" body=1 deps=3 {\n",
        "    entry_point = [0 mm, 0 mm, 34 mm]\n",
        "    direction = -z\n",
        "    diameter = bore_d\n",
        "    depth = through\n",
        "}\n",
        "feature 5 chamfer \"Flange Perimeter Bevel\" body=1 deps=4 {\n",
        "    d1 = 2 mm\n",
        "    d2 = 2 mm\n",
        "    edges = near:[0 mm, -26 mm, 10 mm] | [0 mm, 26 mm, 10 mm] | [-34 mm, 0 mm, 10 mm] | [34 mm, 0 mm, 10 mm]\n",
        "    edge_tol = 2 mm\n",
        "}\n",
        "feature 6 hole \"Flange Bolt A\" body=1 deps=5 {\n",
        "    entry_point = [-29 mm, -21 mm, 10 mm]\n",
        "    direction = -z\n",
        "    diameter = 5 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 7 hole \"Flange Bolt B\" body=1 deps=6 {\n",
        "    entry_point = [29 mm, 21 mm, 10 mm]\n",
        "    direction = -z\n",
        "    diameter = 5 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 8 hole \"Dowel Socket\" body=1 deps=7 {\n",
        "    entry_point = [29 mm, -21 mm, 10 mm]\n",
        "    direction = -z\n",
        "    diameter = 5.2 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 9 cylinder \"Brass Collar\" body=2 {\n",
        "    plane = xy@28 mm\n",
        "    radius = 13.5 mm\n",
        "    height = 9 mm\n",
        "}\n",
        "feature 10 hole \"Collar ID\" body=2 deps=9 {\n",
        "    entry_point = [0 mm, 0 mm, 37 mm]\n",
        "    direction = -z\n",
        "    diameter = bore_d\n",
        "    depth = through\n",
        "}\n",
        "feature 11 box \"Inspection Cover\" body=3 {\n",
        "    origin = [26 mm, -14 mm, 12 mm]\n",
        "    width = 5 mm\n",
        "    depth = 28 mm\n",
        "    height = 13 mm\n",
        "}\n",
        "feature 12 cylinder \"Retainer Dowel\" body=4 {\n",
        "    plane = xy@0 mm\n",
        "    center = [29 mm, -21 mm]\n",
        "    radius = 2.4 mm\n",
        "    height = 17 mm\n",
        "}\n",
    );
    let (_doc, eval) = eval_cst(src, None)?;
    let cast_gray = DisplayMaterial {
        base_rgb: [0.62, 0.65, 0.70],
        metallic: 0.42,
        roughness: 0.56,
        opacity: 1.0,
        ..DisplayMaterial::default()
    };
    let mut mats = BTreeMap::new();
    mats.insert(BodyId(1), cast_gray);
    mats.insert(BodyId(2), DisplayMaterial::brass());
    mats.insert(BodyId(3), DisplayMaterial::aluminum());
    mats.insert(BodyId(4), DisplayMaterial::steel());

    let mut fasteners = BTreeSet::new();
    fasteners.insert(BodyId(4));

    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Light;
    populate_scene(&mut scene, &eval, &mats, &fasteners)?;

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
        doc_title: "gearbox_housing.calibr".to_string(),
        theme: ThemeMode::Light,
        features: vec![
            FeatureTreeRow {
                id: 1,
                body_id: Some(1),
                icon: CadIcon::Extrude,
                label: "Flange Base".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 3,
                body_id: Some(1),
                icon: CadIcon::Extrude,
                label: "Bearing Boss D34".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 4,
                body_id: Some(1),
                icon: CadIcon::Hole,
                label: "Main Bore D18".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 5,
                body_id: Some(1),
                icon: CadIcon::Chamfer,
                label: "Flange Bevel 2x2".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 9,
                body_id: Some(2),
                icon: CadIcon::Revolve,
                label: "Brass Bearing Collar".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 12,
                body_id: Some(4),
                icon: CadIcon::Extrude,
                label: "Steel Retainer Dowel".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
        ],
        bodies,
        params: vec![
            ParamRow {
                name: "bore_d".to_string(),
                expr: "18 mm".to_string(),
                value: "18.000".to_string(),
                error: None,
            },
            ParamRow {
                name: "boss_r".to_string(),
                expr: "17 mm".to_string(),
                value: "17.000".to_string(),
                error: None,
            },
        ],
        scene,
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "A02_light_housing",
        part: "A",
        theme: ThemeMode::Light,
        filename: "showcase/A02_light_housing.png",
        description: "Studio Light cast-gray multi-feature gearbox housing with flange bevel, bearing boss, brass collar, inspection cover, and visible steel retainer dowel",
        state,
    })
}

pub(super) fn shot_a03_light_sketch() -> Result<ShotSpec, AppError> {
    let mut model = BrepModel::new();
    let plate = model.make_box([-42.0, -28.0, -6.0], [84.0, 56.0, 6.0])?;
    let plate_mesh = model.tessellate_solid(plate, TessellationLod::Fine)?;

    let mut sk = Sketch2d::xy();
    let p_bl = sk.add_point([-32.0, -18.0], true, true)?;
    let _p_orig = sk.add_point([0.0, 0.0], true, true)?;
    // Keep centerline inside [-22, 22] so V constraint badges at x=+/-32 remain clear
    let axis_h = sk.add_line([-22.0, 0.0], [22.0, 0.0], true, true)?;
    let l0 = sk.add_line([-32.0, -18.0], [32.0, -18.0], false, false)?;
    let l1 = sk.add_line([32.0, -18.0], [32.0, 18.0], false, false)?;
    let l2 = sk.add_line([32.0, 18.0], [-32.0, 18.0], false, false)?;
    let l3 = sk.add_line([-32.0, 18.0], [-32.0, -18.0], false, false)?;
    let hole_c = sk.add_circle([0.0, 0.0], 8.5, false, false)?;

    let _ = sk.add_constraint(SketchConstraint::Coincident(
        PointHandle::SegmentStart(l0),
        PointHandle::Point(p_bl),
    ))?;
    let _ = sk.add_constraint(SketchConstraint::Coincident(
        PointHandle::SegmentEnd(l0),
        PointHandle::SegmentStart(l1),
    ))?;
    let _ = sk.add_constraint(SketchConstraint::Coincident(
        PointHandle::SegmentEnd(l1),
        PointHandle::SegmentStart(l2),
    ))?;
    let _ = sk.add_constraint(SketchConstraint::Coincident(
        PointHandle::SegmentEnd(l2),
        PointHandle::SegmentStart(l3),
    ))?;
    let _ = sk.add_constraint(SketchConstraint::Coincident(
        PointHandle::SegmentEnd(l3),
        PointHandle::SegmentStart(l0),
    ))?;
    let _ = sk.add_constraint(SketchConstraint::Horizontal(l0))?;
    let _ = sk.add_constraint(SketchConstraint::Vertical(l1))?;
    let _ = sk.add_constraint(SketchConstraint::Horizontal(l2))?;
    let _ = sk.add_constraint(SketchConstraint::Vertical(l3))?;
    let _ = sk.add_constraint(SketchConstraint::Distance(
        PointHandle::SegmentStart(l0),
        PointHandle::SegmentEnd(l0),
        64.0,
    ))?;
    let _ = sk.add_constraint(SketchConstraint::Distance(
        PointHandle::SegmentStart(l1),
        PointHandle::SegmentEnd(l1),
        36.0,
    ))?;
    let _ = sk.add_constraint(SketchConstraint::Radius(hole_c, 8.5))?;
    let _ = sk.add_constraint(SketchConstraint::PointOnLine(
        PointHandle::SegmentCenter(hole_c),
        axis_h,
    ))?;
    let diag = analyze_sketch(&sk, 1e-9)?;

    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Light;
    let mut ref_mat = DisplayMaterial::aluminum();
    ref_mat.opacity = 0.34;
    scene.add_mesh(
        BodyId(1),
        "Reference Datum Plate",
        plate_mesh,
        ref_mat,
        false,
    )?;
    scene.camera.projection = ProjectionMode::Orthographic;
    scene.camera.snap_view(
        StandardView::Top,
        Some(([-46.0, -32.0, -6.0], [46.0, 32.0, 4.0])),
    );
    scene.rebuild_render_meshes(scene.camera.eye);

    let dim_col = ThemePalette::for_mode(ThemeMode::Light).crease;
    let state = StudioState {
        doc_title: "flange_sketch.calibr".to_string(),
        workspace: WorkspaceMode::Sketch,
        active_tool: Some(CadIcon::Constraint),
        theme: ThemeMode::Light,
        features: vec![
            FeatureTreeRow {
                id: 1,
                body_id: Some(1),
                icon: CadIcon::Extrude,
                label: "Base Mounting Plate".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 2,
                body_id: Some(1),
                icon: CadIcon::Sketch,
                label: "Profile Sketch (XY)".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: true,
            },
        ],
        bodies: vec![BodyTreeRow {
            id: 1,
            label: "Base Mounting Plate".to_string(),
            is_open_surface: false,
            visible: true,
            color_hex: [194, 200, 208],
        }],
        params: vec![
            ParamRow {
                name: "w_outer".to_string(),
                expr: "64 mm".to_string(),
                value: "64.000".to_string(),
                error: None,
            },
            ParamRow {
                name: "bore_r".to_string(),
                expr: "8.5 mm".to_string(),
                value: "8.500".to_string(),
                error: None,
            },
        ],
        sketch_dof_label: format!("DOF: {} rem", diag.dof.remaining),
        selection_label: "1 Under-Constrained (Bore X)".to_string(),
        scene,
        active_sketch: Some((sk, IconCullConfig::default())),
        witness_lines: vec![
            ([-32.0, -18.0, 0.0], [-32.0, -23.0, 0.0], dim_col),
            ([32.0, -18.0, 0.0], [32.0, -23.0, 0.0], dim_col),
            ([32.0, -18.0, 0.0], [38.0, -18.0, 0.0], dim_col),
            ([32.0, 18.0, 0.0], [38.0, 18.0, 0.0], dim_col),
        ],
        world_callouts: vec![
            (
                [-32.0, -22.0, 0.0],
                [32.0, -22.0, 0.0],
                [0.0, -26.0, 0.0],
                "64.000 mm".to_string(),
            ),
            (
                [36.5, -18.0, 0.0],
                [36.5, 18.0, 0.0],
                [44.5, 0.0, 0.0],
                "36.000 mm".to_string(),
            ),
            (
                [0.0, 0.0, 0.0],
                [6.0, 6.0, 0.0],
                [14.0, 10.0, 0.0],
                "R8.500 mm".to_string(),
            ),
        ],
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "A03_light_sketch",
        part: "A",
        theme: ThemeMode::Light,
        filename: "showcase/A03_light_sketch.png",
        description: "Orthographic 2D Sketch mode with well-constrained black outer rectangle, 1-DOF blue circle, witness lines, and clear constraint badges",
        state,
    })
}

pub(super) fn shot_a04_dark_cst_diff() -> Result<ShotSpec, AppError> {
    let old_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param base_h = 12 mm\n",
        "body 1 \"Housing Base\"\n",
        "body 2 \"Legacy Lug\"\n",
        "feature 1 box \"Base Plate\" body=1 {\n",
        "    origin = [0 mm, 0 mm, 0 mm]\n",
        "    width = 60 mm\n",
        "    depth = 42 mm\n",
        "    height = base_h\n",
        "}\n",
        "feature 2 box \"Legacy Lug\" body=2 {\n",
        "    origin = [42 mm, 12 mm, 12 mm]\n",
        "    width = 16 mm\n",
        "    depth = 18 mm\n",
        "    height = 12 mm\n",
        "}\n",
    );
    let new_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param base_h = 15 mm\n",
        "body 1 \"Housing Base\"\n",
        "body 2 \"Stiffener Rib\"\n",
        "feature 1 box \"Base Plate\" body=1 {\n",
        "    origin = [0 mm, 0 mm, 0 mm]\n",
        "    width = 60 mm\n",
        "    depth = 42 mm\n",
        "    height = base_h\n",
        "}\n",
        "feature 2 extrude \"Stiffener Rib\" body=2 {\n",
        "    plane = xz@21 mm\n",
        "    points = [[10 mm, 15 mm], [38 mm, 15 mm], [20 mm, 35 mm], [10 mm, 35 mm]]\n",
        "    distance = 6 mm\n",
        "    symmetric = true\n",
        "}\n",
    );
    let (_d_old, eval_old) = eval_cst(old_src, None)?;
    let (_d_new, eval_new) = eval_cst(new_src, None)?;

    let vol_old = eval_old.combined_mass.as_ref().map_or(0.0, |m| m.volume);
    let vol_new = eval_new.combined_mass.as_ref().map_or(0.0, |m| m.volume);
    let mass_old_g = eval_old
        .combined_mass
        .as_ref()
        .map_or(0.0, |m| m.mass * 1000.0);
    let mass_new_g = eval_new
        .combined_mass
        .as_ref()
        .map_or(0.0, |m| m.mass * 1000.0);

    let neutral_tint_base = DisplayMaterial::ceramic_white();
    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Dark;
    if let Some(b1) = eval_new.bodies.get(&BodyId(1)) {
        let m1 = b1
            .solid
            .model
            .tessellate_solid(b1.solid.solid, TessellationLod::Fine)?;
        scene.add_mesh(
            BodyId(1),
            "Base Plate (Modified)",
            m1,
            neutral_tint_base,
            false,
        )?;
        if let Some(sb) = scene.bodies.get_mut(&BodyId(1)) {
            sb.diff_tag = DiffTag::Modified;
        }
    }
    if let Some(b2) = eval_new.bodies.get(&BodyId(2)) {
        let m2 = b2
            .solid
            .model
            .tessellate_solid(b2.solid.solid, TessellationLod::Fine)?;
        scene.add_mesh(
            BodyId(2),
            "Stiffener Rib (Added)",
            m2,
            neutral_tint_base,
            false,
        )?;
        if let Some(sb) = scene.bodies.get_mut(&BodyId(2)) {
            sb.diff_tag = DiffTag::Added;
        }
    }
    if let Some(b_old) = eval_old.bodies.get(&BodyId(2)) {
        let m_rem = b_old
            .solid
            .model
            .tessellate_solid(b_old.solid.solid, TessellationLod::Fine)?;
        scene.add_mesh(
            BodyId(3),
            "Legacy Lug (Removed)",
            m_rem,
            neutral_tint_base,
            false,
        )?;
        if let Some(sb) = scene.bodies.get_mut(&BodyId(3)) {
            sb.diff_tag = DiffTag::Removed;
        }
    }
    scene.fit_all(1.3)?;
    scene.camera.orbit(-0.35, 0.25);
    scene.rebuild_render_meshes(scene.camera.eye);

    let state = StudioState {
        doc_title: "bracket.calibr [HEAD~1..HEAD]".to_string(),
        workspace: WorkspaceMode::Inspect,
        active_tool: Some(CadIcon::Diff),
        theme: ThemeMode::Dark,
        inspector: InspectorPanel::CstDiff {
            old_lines: vec![
                "param base_h = 12 mm".to_string(),
                "body 2 \"Legacy Lug\"".to_string(),
                "feature 2 box \"Legacy Lug\" width=16".to_string(),
            ],
            new_lines: vec![
                "param base_h = 15 mm".to_string(),
                "body 2 \"Stiffener Rib\"".to_string(),
                "feature 2 extrude \"Stiffener Rib\" t=6 mm".to_string(),
            ],
            volume_delta_mm3: vol_new - vol_old,
            mass_delta_g: mass_new_g - mass_old_g,
        },
        features: vec![
            FeatureTreeRow {
                id: 1,
                body_id: Some(1),
                icon: CadIcon::Extrude,
                label: "Base Plate [MOD]".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 2,
                body_id: Some(1),
                icon: CadIcon::Extrude,
                label: "Stiffener Rib [ADD]".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: true,
            },
        ],
        bodies: vec![
            BodyTreeRow {
                id: 1,
                label: "Base Plate (Mod)".to_string(),
                is_open_surface: false,
                visible: true,
                color_hex: [245, 158, 11],
            },
            BodyTreeRow {
                id: 2,
                label: "Stiffener Rib (Add)".to_string(),
                is_open_surface: false,
                visible: true,
                color_hex: [16, 185, 129],
            },
            BodyTreeRow {
                id: 3,
                label: "Legacy Lug (Del)".to_string(),
                is_open_surface: false,
                visible: true,
                color_hex: [239, 68, 68],
            },
        ],
        scene,
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "A04_dark_cst_diff",
        part: "A",
        theme: ThemeMode::Dark,
        filename: "showcase/A04_dark_cst_diff.png",
        description: "Git-diffable .calibr CST revision comparison with tapered 6 mm gusset rib, unified DiffTags, and volume/mass delta",
        state,
    })
}

fn build_unsewn_valve_block_step() -> Result<String, AppError> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"vendor_valve_block\"\n",
        "feature 1 box \"Valve Base\" body=1 {\n",
        "    origin = [-28 mm, -20 mm, 0 mm]\n",
        "    width = 56 mm\n",
        "    depth = 40 mm\n",
        "    height = 20 mm\n",
        "}\n",
        "feature 2 box \"Upper Manifold Boss\" body=1 deps=1 {\n",
        "    origin = [-16 mm, -12 mm, 19 mm]\n",
        "    width = 32 mm\n",
        "    depth = 24 mm\n",
        "    height = 11 mm\n",
        "    mode = merge\n",
        "}\n",
        "feature 3 hole \"Primary Port\" body=1 deps=2 {\n",
        "    entry_point = [-7 mm, 0 mm, 30 mm]\n",
        "    direction = -z\n",
        "    diameter = 10 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 4 hole \"Pilot Port\" body=1 deps=3 {\n",
        "    entry_point = [7 mm, 0 mm, 30 mm]\n",
        "    direction = -z\n",
        "    diameter = 7 mm\n",
        "    depth = through\n",
        "}\n",
    );
    let (_doc, eval) = eval_cst(src, None)?;
    let slot = eval
        .bodies
        .get(&BodyId(1))
        .ok_or_else(|| AppError::Render("missing A05 valve block body".to_string()))?;
    let src_model = &slot.solid.model;
    let src_solid = src_model
        .solids
        .get(slot.solid.solid)
        .ok_or_else(|| AppError::Render("missing A05 solid".to_string()))?;
    let src_shell = src_model
        .shells
        .get(src_solid.outer_shell)
        .ok_or_else(|| AppError::Render("missing A05 outer shell".to_string()))?;

    let mut raw_model = BrepModel::new();
    let (tmp_solid, open_shell) = raw_model.create_solid_shell();
    raw_model.solids.remove(tmp_solid);

    let mut flipped_one = false;
    for &fid in &src_shell.faces {
        let Some(face) = src_model.faces.get(fid) else {
            continue;
        };
        let mut face_verts: BTreeMap<VertexId, VertexId> = BTreeMap::new();
        let mut face_edges: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();

        let mut clone_loop =
            |loop_id| -> Result<Vec<(EdgeId, bool, Option<cadr::brep::Curve2d>)>, AppError> {
                let ces = src_model.loop_coedges(loop_id)?;
                let mut out = Vec::with_capacity(ces.len());
                for ce_id in ces {
                    let ce = src_model
                        .coedges
                        .get(ce_id)
                        .ok_or_else(|| AppError::Render(format!("missing coedge {ce_id:?}")))?;
                    let new_eid = if let Some(&cached) = face_edges.get(&ce.edge) {
                        cached
                    } else {
                        let edge = src_model.edges.get(ce.edge).ok_or_else(|| {
                            AppError::Render(format!("missing edge {:?}", ce.edge))
                        })?;
                        let va = if let Some(&v) = face_verts.get(&edge.start) {
                            v
                        } else {
                            let pt = brep_vertex_point(src_model, edge.start)?;
                            let v = raw_model.add_vertex(pt)?;
                            face_verts.insert(edge.start, v);
                            v
                        };
                        let vb = if edge.end == edge.start {
                            va
                        } else if let Some(&v) = face_verts.get(&edge.end) {
                            v
                        } else {
                            let pt = brep_vertex_point(src_model, edge.end)?;
                            let v = raw_model.add_vertex(pt)?;
                            face_verts.insert(edge.end, v);
                            v
                        };
                        let eid = raw_model.add_edge(va, vb, edge.curve.clone(), edge.t_range);
                        face_edges.insert(ce.edge, eid);
                        eid
                    };
                    out.push((new_eid, ce.sense, None));
                }
                Ok(out)
            };

        let outer_ces = clone_loop(face.outer_loop)?;
        let mut inner_ces = Vec::with_capacity(face.inner_loops.len());
        for &in_lid in &face.inner_loops {
            inner_ces.push(clone_loop(in_lid)?);
        }

        let is_flip_candidate = !flipped_one
            && matches!(face.surface, Surface::Plane { .. })
            && face.inner_loops.is_empty()
            && face.face_normal_at(0.0, 0.0)[1] < -0.9;
        let sense = if is_flip_candidate {
            flipped_one = true;
            !face.sense
        } else {
            face.sense
        };

        let _ = raw_model.add_face_with_loops(
            open_shell,
            face.surface.clone(),
            sense,
            &outer_ces,
            &inner_ces,
        )?;
    }

    let body = StepBody {
        name: "vendor_valve_block".to_string(),
        kind: StepBodyKind::OpenSurface(open_shell),
        color: None,
        face_colors: BTreeMap::new(),
        placement: calibr::step::StepPlacement::identity(),
    };
    Ok(export_step(
        &raw_model,
        &[body],
        &StepExportConfig::default(),
    )?)
}

pub(super) fn shot_a05_dark_step_heal() -> Result<ShotSpec, AppError> {
    let raw_step = build_unsewn_valve_block_step()?;
    let imported = import_step(&raw_step, &StepImportConfig::default())?;

    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Dark;
    for (idx, body) in imported.bodies.iter().enumerate() {
        let bid = BodyId((idx + 1) as u64);
        match body.kind {
            StepBodyKind::ClosedSolid(sid) => {
                scene.add_solid(
                    bid,
                    &body.name,
                    &imported.model,
                    sid,
                    TessellationLod::Fine,
                    DisplayMaterial::aluminum(),
                )?;
            }
            StepBodyKind::OpenSurface(open_sh) => {
                let mesh = tessellate_open_planar_shell(&imported.model, open_sh)?;
                scene.add_mesh(bid, &body.name, mesh, DisplayMaterial::aluminum(), false)?;
            }
        }
    }
    if let Some(sb) = scene.bodies.get(&BodyId(1)) {
        for edge in sb.display_edges() {
            let p0 = sb
                .mesh
                .welded_positions
                .get(*edge.vertex_indices.first().unwrap_or(&0))
                .copied()
                .unwrap_or([0.0; 3]);
            let p1 = sb
                .mesh
                .welded_positions
                .get(*edge.vertex_indices.last().unwrap_or(&0))
                .copied()
                .unwrap_or([0.0; 3]);
            let near_turret_seam = (p0[2] - 20.0).abs() < 0.2 && (p1[2] - 20.0).abs() < 0.2;
            let is_curved_port = imported
                .model
                .edges
                .get(edge.edge)
                .is_some_and(|e| matches!(e.curve, Curve::Circle { .. }));
            if near_turret_seam || is_curved_port {
                scene
                    .selection
                    .selected_edges
                    .insert((BodyId(1), edge.edge));
            }
        }
    }
    if !scene.bodies.is_empty() {
        scene.fit_all(1.3)?;
        scene.camera.orbit(-0.35, 0.24);
        scene.rebuild_render_meshes(scene.camera.eye);
    }

    let state = StudioState {
        doc_title: "vendor_valve_block.stp".to_string(),
        workspace: WorkspaceMode::Inspect,
        active_tool: Some(CadIcon::Heal),
        theme: ThemeMode::Dark,
        inspector: InspectorPanel::HealReport(imported.report.clone()),
        features: vec![FeatureTreeRow {
            id: 1,
            body_id: Some(1),
            icon: CadIcon::Heal,
            label: "STEP AP242 Sew & Heal".to_string(),
            suppressed: false,
            rolled_back: false,
            has_error: false,
            is_selected: true,
        }],
        bodies: vec![BodyTreeRow {
            id: 1,
            label: "vendor_valve_block".to_string(),
            is_open_surface: false,
            visible: true,
            color_hex: body_color_rgb(DisplayMaterial::aluminum()),
        }],
        sketch_dof_label: format!("Closed Solids: {}", imported.report.closed_solids),
        selection_label: "Healed Watertight (Seams Highlighted)".to_string(),
        scene,
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "A05_dark_step_heal",
        part: "A",
        theme: ThemeMode::Dark,
        filename: "showcase/A05_dark_step_heal.png",
        description: "Multi-port hydraulic valve block STEP repaired into watertight solid with highlighted sewn seams",
        state,
    })
}
