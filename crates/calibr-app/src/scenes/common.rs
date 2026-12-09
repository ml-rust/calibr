//! Shared evaluation, scene population, and bracket-state helpers used across showcase and verification scenes.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use cadr::brep::{
    BrepModel, EdgeId, ShellId, TessellatedEdge, TessellatedMesh, TessellationLod, VertexId,
};
use calibr::features::{EvaluatorConfig, PartEvaluation, evaluate_document};
use calibr::model::{BodyId, ConfigId, CstDocument, FeatureId};
use calibr::view::{CadScene, DisplayMaterial, ThemeMode};

use crate::components::icons::CadIcon;
use crate::document::CommandHistory;
use crate::error::AppError;
use crate::state::{
    BodyTreeRow, FeatureTreeRow, InspectorPanel, ParamRow, StudioState, WorkspaceMode,
};

pub(super) fn eval_cst(
    src: &str,
    config: Option<ConfigId>,
) -> Result<(CstDocument, PartEvaluation), AppError> {
    let doc = CstDocument::parse(src)?;
    let eval = evaluate_document(&doc, config, &BTreeMap::new(), &EvaluatorConfig::default())?;
    Ok((doc, eval))
}

pub(super) fn populate_scene(
    scene: &mut CadScene,
    eval: &PartEvaluation,
    mats: &BTreeMap<BodyId, DisplayMaterial>,
    fasteners: &BTreeSet<BodyId>,
) -> Result<(), AppError> {
    for (&bid, body) in &eval.bodies {
        let mat = mats
            .get(&bid)
            .copied()
            .unwrap_or_else(DisplayMaterial::aluminum);
        let mesh = body
            .solid
            .model
            .tessellate_solid(body.solid.solid, TessellationLod::Fine)?;
        scene.add_mesh(bid, &body.name, mesh, mat, fasteners.contains(&bid))?;
    }
    if !scene.bodies.is_empty() {
        scene.fit_all(1.52)?;
        scene.camera.orbit(-0.32, 0.24);
        scene.rebuild_render_meshes(scene.camera.eye);
    }
    Ok(())
}

pub(super) fn body_color_rgb(mat: DisplayMaterial) -> [u8; 3] {
    [
        (mat.base_rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (mat.base_rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (mat.base_rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
    ]
}

pub(super) fn build_bracket_eval() -> Result<(CstDocument, PartEvaluation), AppError> {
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
        "body 3 \"M6 Bolt A\"\n",
        "body 4 \"M6 Bolt B\"\n",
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
        "    cbore_depth = 4 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 3 hole \"Clamp Mount B\" body=1 deps=2 {\n",
        "    entry_point = [46 mm, 11 mm, 12 mm]\n",
        "    direction = -z\n",
        "    diameter = 6.5 mm\n",
        "    cbore_diameter = 11 mm\n",
        "    cbore_depth = 4 mm\n",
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
        "feature 8 cylinder \"Fastener M6-A\" body=3 {\n",
        "    plane = xy@4 mm\n",
        "    center = [46 mm, -11 mm]\n",
        "    radius = 3.2 mm\n",
        "    height = 12 mm\n",
        "}\n",
        "feature 9 cylinder \"Fastener M6-B\" body=4 {\n",
        "    plane = xy@4 mm\n",
        "    center = [46 mm, 11 mm]\n",
        "    radius = 3.2 mm\n",
        "    height = 12 mm\n",
        "}\n",
        "config 1 \"Production\" {\n",
        "    material = \"6061-T6\"\n",
        "    part_number = \"BRK-204\"\n",
        "}\n",
    );
    eval_cst(src, None)
}

pub(super) fn bracket_eval_to_state(
    doc: &CstDocument,
    eval: &PartEvaluation,
    theme: ThemeMode,
    zen_mode: bool,
) -> Result<StudioState, AppError> {
    let mut mats = BTreeMap::new();
    mats.insert(BodyId(1), DisplayMaterial::aluminum());
    mats.insert(BodyId(2), DisplayMaterial::anodized_blue());
    mats.insert(BodyId(3), DisplayMaterial::steel());
    mats.insert(BodyId(4), DisplayMaterial::steel());

    let mut fasteners = BTreeSet::new();
    fasteners.insert(BodyId(3));
    fasteners.insert(BodyId(4));

    let mut scene = CadScene::new();
    scene.theme = theme;
    populate_scene(&mut scene, eval, &mats, &fasteners)?;

    let bodies = eval
        .bodies
        .iter()
        .map(|(&bid, b)| BodyTreeRow {
            id: bid.0,
            label: b.name.clone(),
            is_open_surface: false,
            visible: true,
            color_hex: body_color_rgb(
                mats.get(&bid)
                    .copied()
                    .unwrap_or_else(DisplayMaterial::aluminum),
            ),
        })
        .collect();

    let param_expr = |name: &str, fallback: &str| -> String {
        doc.params()
            .into_iter()
            .find(|p| p.name == name)
            .map_or_else(|| fallback.to_string(), |p| p.expr.clone())
    };
    let strip_mm = |raw: &str| -> String {
        raw.trim()
            .strip_suffix("mm")
            .map_or(raw.trim(), str::trim)
            .to_string()
    };
    let flange_expr = param_expr("flange_w", "64 mm");
    let span_expr = param_expr("span_y", "42 mm");
    let wall_expr = param_expr("wall", "12 mm");
    let fillet_r = doc
        .features()
        .into_iter()
        .find(|f| f.id == FeatureId(5))
        .and_then(|f| f.params.get("radius"))
        .map(|r| strip_mm(r))
        .unwrap_or_else(|| "4".to_string());

    Ok(StudioState {
        doc_title: "bracket_assembly.calibr".to_string(),
        lifecycle: doc.header().lifecycle,
        configs: vec!["Production".to_string()],
        active_config: "Production".to_string(),
        workspace: WorkspaceMode::Part,
        active_tool: None,
        theme,
        zen_mode,
        left_dock_open: !zen_mode,
        inspector: InspectorPanel::Hidden,
        features: vec![
            FeatureTreeRow {
                id: 1,
                body_id: Some(1),
                icon: CadIcon::Extrude,
                label: "L-Flange Base".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 2,
                body_id: Some(1),
                icon: CadIcon::Hole,
                label: "Clamp Mount A (M6 CBore)".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 3,
                body_id: Some(1),
                icon: CadIcon::Hole,
                label: "Clamp Mount B (M6 CBore)".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 4,
                body_id: Some(1),
                icon: CadIcon::Hole,
                label: "Shaft Bore D14".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 5,
                body_id: Some(1),
                icon: CadIcon::Fillet,
                label: format!("Corner Rounds R{fillet_r}"),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 6,
                body_id: Some(2),
                icon: CadIcon::Extrude,
                label: "Bearing Clamp Boss".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
        ],
        bodies,
        params: vec![
            ParamRow {
                name: "flange_w".to_string(),
                value: strip_mm(&flange_expr),
                expr: flange_expr,
                error: None,
            },
            ParamRow {
                name: "span_y".to_string(),
                value: strip_mm(&span_expr),
                expr: span_expr,
                error: None,
            },
            ParamRow {
                name: "wall".to_string(),
                value: strip_mm(&wall_expr),
                expr: wall_expr,
                error: None,
            },
        ],
        sketch_dof_label: "Manifold OK".to_string(),
        selection_label: "0 selected".to_string(),
        scene,
        history: CommandHistory::new(doc.clone(), 128),
        last_eval: Some(Arc::new(eval.clone())),
        last_eval_digest: Some(eval.digest),
        ..StudioState::default()
    })
}

pub(super) fn bracket_state(theme: ThemeMode, zen_mode: bool) -> Result<StudioState, AppError> {
    let (doc, eval) = build_bracket_eval()?;
    bracket_eval_to_state(&doc, &eval, theme, zen_mode)
}

pub(super) fn brep_vertex_point(model: &BrepModel, vid: VertexId) -> Result<[f64; 3], AppError> {
    model.vertices.get(vid).map(|v| v.point).ok_or_else(|| {
        AppError::Brep(cadr::brep::BrepError::InvalidEntityId(format!(
            "missing vertex {vid:?}"
        )))
    })
}

pub(super) fn tessellate_open_planar_shell(
    model: &BrepModel,
    shell_id: ShellId,
) -> Result<TessellatedMesh, AppError> {
    let shell = model
        .shells
        .get(shell_id)
        .ok_or_else(|| AppError::Render(format!("missing shell {shell_id:?}")))?;

    let mut vert_idx_map: BTreeMap<VertexId, usize> = BTreeMap::new();
    let mut welded_positions: Vec<[f64; 3]> = Vec::new();
    let mut welded_triangles: Vec<[usize; 3]> = Vec::new();
    let mut face_normals: Vec<[[f64; 3]; 3]> = Vec::new();
    let mut triangle_faces = Vec::new();
    let mut edge_seen: BTreeSet<EdgeId> = BTreeSet::new();
    let mut edges: Vec<TessellatedEdge> = Vec::new();

    for &fid in &shell.faces {
        let Some(face) = model.faces.get(fid) else {
            continue;
        };
        let nrm = face.face_normal_at(0.0, 0.0);
        let ces = model.loop_coedges(face.outer_loop)?;
        let mut loop_vs: Vec<usize> = Vec::with_capacity(ces.len());

        for ce_id in ces {
            let Some(ce) = model.coedges.get(ce_id) else {
                continue;
            };
            let Some(edge) = model.edges.get(ce.edge) else {
                continue;
            };
            let v_start = if ce.sense { edge.start } else { edge.end };
            let idx_s =
                intern_brep_vertex(model, v_start, &mut vert_idx_map, &mut welded_positions)?;
            loop_vs.push(idx_s);

            if edge_seen.insert(ce.edge) {
                let i0 = intern_brep_vertex(
                    model,
                    edge.start,
                    &mut vert_idx_map,
                    &mut welded_positions,
                )?;
                let i1 =
                    intern_brep_vertex(model, edge.end, &mut vert_idx_map, &mut welded_positions)?;
                edges.push(TessellatedEdge {
                    edge: ce.edge,
                    vertex_indices: vec![i0, i1],
                    is_sharp: true,
                });
            }
        }

        if loop_vs.len() >= 3 {
            let i0 = loop_vs[0];
            for k in 1..(loop_vs.len() - 1) {
                welded_triangles.push([i0, loop_vs[k], loop_vs[k + 1]]);
                face_normals.push([nrm, nrm, nrm]);
                triangle_faces.push(fid);
            }
        }
    }

    Ok(TessellatedMesh {
        welded_positions,
        welded_triangles,
        face_normals,
        triangle_faces,
        edges,
        vertices: vert_idx_map,
    })
}

fn intern_brep_vertex(
    model: &BrepModel,
    vid: VertexId,
    map: &mut BTreeMap<VertexId, usize>,
    positions: &mut Vec<[f64; 3]>,
) -> Result<usize, AppError> {
    if let Some(&idx) = map.get(&vid) {
        return Ok(idx);
    }
    let pt = brep_vertex_point(model, vid)?;
    let idx = positions.len();
    positions.push(pt);
    map.insert(vid, idx);
    Ok(idx)
}
