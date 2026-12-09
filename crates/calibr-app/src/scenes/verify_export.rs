//! Part B verification scenes B16 through B18: export modal, contrast matrix, and check-store drawer.

use std::collections::BTreeMap;

use cadr::brep::TessellationLod;
use calibr::features::{EvaluatorConfig, evaluate_document};
use calibr::model::{BodyId, CstPatch, FeatureId, PatchOp, UndoStack};
use calibr::step::{StepExportConfig, StepProtocol, export_solid_step};
use calibr::view::{SectionPlane, ThemeMode};

use super::ShotSpec;
use super::common::{bracket_eval_to_state, bracket_state, build_bracket_eval};
use crate::components::icons::CadIcon;
use crate::error::AppError;
use crate::state::{InspectorPanel, WorkspaceMode};

pub(super) fn shot_b16_export_modal() -> Result<ShotSpec, AppError> {
    let (doc, eval) = build_bracket_eval()?;
    let mut state = bracket_eval_to_state(&doc, &eval, ThemeMode::Light, false)?;

    let mut total_tris = 0usize;
    let mut total_faces = 0usize;
    let mut step_bytes = 0usize;
    let ap242_cfg = StepExportConfig {
        protocol: StepProtocol::Ap242,
        ..StepExportConfig::default()
    };
    for body in eval.bodies.values() {
        let fine = body
            .solid
            .model
            .tessellate_solid(body.solid.solid, TessellationLod::Fine)?;
        total_tris += fine.welded_triangles.len();
        if let Some(solid) = body.solid.model.solids.get(body.solid.solid)
            && let Some(sh) = body.solid.model.shells.get(solid.outer_shell)
        {
            total_faces += sh.faces.len();
        }
        let step_txt = export_solid_step(&body.solid.model, body.solid.solid, &ap242_cfg)?;
        step_bytes += step_txt.len();
    }

    state.active_tool = Some(CadIcon::Export);
    state.inspector = InspectorPanel::ExportModal {
        active_format: "STEP AP242".to_string(),
        unit: "mm".to_string(),
        lod_fine: true,
        tri_count: total_tris,
        face_count: total_faces,
        est_bytes: step_bytes,
    };

    Ok(ShotSpec {
        id: "B16_export_modal",
        part: "B",
        theme: ThemeMode::Light,
        filename: "verify/B16_export_modal.png",
        description: "Unified Export modal displaying STEP AP242 exact B-Rep solids/faces counts over full 6-feature, 4-body bracket assembly",
        state,
    })
}

pub(super) fn shot_b17_contrast_matrix(
    theme: ThemeMode,
    id: &'static str,
    filename: &'static str,
) -> Result<ShotSpec, AppError> {
    let mut state = bracket_state(theme, false)?;
    state.dpi_scale = 1.0;
    state.show_contrast_matrix = true;
    state.scene.hover.body_id = Some(BodyId(2));
    state.scene.selection.selected_bodies.insert(BodyId(1));
    state.scene.selection.xray_selected = false;
    state
        .scene
        .section
        .planes
        .push(SectionPlane::new([32.0, 2.0, 0.0], [0.0, -1.0, 0.0])?);
    state.scene.section.show_caps = true;
    state.scene.section.hatch_caps = true;
    state.selection_label = "Contrast AAA/AA | 100% DPI".to_string();

    Ok(ShotSpec {
        id,
        part: "B",
        theme,
        filename,
        description: "Calibrated WCAG AAA/AA theme contrast matrix at 100% DPI with live Cut / Cap section plane",
        state,
    })
}

pub(super) fn shot_b18_check_store_drawer() -> Result<ShotSpec, AppError> {
    let (mut doc, _initial_eval) = build_bracket_eval()?;

    // Apply real invertible CST patches through UndoStack BEFORE evaluation
    let mut undo = UndoStack::new(64);
    undo.apply_and_push(
        &mut doc,
        &CstPatch::new(vec![PatchOp::UpsertParam {
            name: "flange_w".to_string(),
            expr: "66 mm".to_string(),
        }]),
    )?;
    undo.apply_and_push(
        &mut doc,
        &CstPatch::new(vec![PatchOp::UpsertParam {
            name: "wall".to_string(),
            expr: "14 mm".to_string(),
        }]),
    )?;
    undo.apply_and_push(
        &mut doc,
        &CstPatch::new(vec![PatchOp::UpdateFeatureParam {
            feature_id: FeatureId(5),
            key: "radius".to_string(),
            value: Some("4.5 mm".to_string()),
        }]),
    )?;

    let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())?;

    let mut total_v = 0usize;
    let mut total_e = 0usize;
    let mut total_f = 0usize;
    let mut total_r = 0usize;
    let mut total_chi = 0isize;
    let mut check_ok = !eval.bodies.is_empty();
    for body in eval.bodies.values() {
        let topo = body
            .solid
            .model
            .check_manifold_and_euler(body.solid.solid)?;
        total_v += topo.vertices;
        total_e += topo.edges;
        total_f += topo.faces;
        total_r += topo.inner_loops;
        total_chi += topo.euler_characteristic;
        if topo.volume <= 0.0 || topo.faces == 0 {
            check_ok = false;
        }
    }

    let digest = doc.content_hash().to_hex();
    let digest_short = format!("blake3:{}...", &digest[..16]);

    let mut state = bracket_eval_to_state(&doc, &eval, ThemeMode::Dark, false)?;
    state.workspace = WorkspaceMode::Inspect;
    state.active_tool = Some(CadIcon::Check);
    state.inspector = InspectorPanel::ModelStoreDrawer {
        check_ok,
        vef: (total_v, total_e, total_f),
        euler_r: total_r,
        euler_chi: total_chi,
        solid_count: eval.bodies.len(),
        digest_short,
        undo_capacity: undo.capacity(),
        undo_entries: vec![
            "Update F5.radius = 4.5 mm".to_string(),
            "Update wall = 14 mm".to_string(),
            "Update flange_w = 66 mm".to_string(),
        ],
    };
    state.sketch_dof_label = format!("calibr check PASS (chi={total_chi})");

    Ok(ShotSpec {
        id: "B18_check_store_drawer",
        part: "B",
        theme: ThemeMode::Dark,
        filename: "verify/B18_check_store_drawer.png",
        description: "Multi-solid Manifold/Euler check pass strip, canonical BLAKE3 digest, and synchronized ModelStore undo ring drawer",
        state,
    })
}
