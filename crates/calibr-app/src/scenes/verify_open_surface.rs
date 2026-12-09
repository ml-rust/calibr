//! Part B verification scene B15: open-surface STEP import with tessellated planar shells.

use std::collections::BTreeMap;

use cadr::brep::BrepModel;
use calibr::model::BodyId;
use calibr::step::{
    StepBody, StepBodyKind, StepExportConfig, StepImportConfig, export_step, import_step,
};
use calibr::view::{CadScene, DisplayMaterial, ThemeMode};

use super::ShotSpec;
use super::common::{body_color_rgb, tessellate_open_planar_shell};
use crate::components::icons::CadIcon;
use crate::error::AppError;
use crate::state::{BodyTreeRow, FeatureTreeRow, InspectorPanel, StudioState, WorkspaceMode};

pub(super) fn shot_b15_open_surface_step() -> Result<ShotSpec, AppError> {
    let mut raw_model = BrepModel::new();
    let solid_id = raw_model.make_box([0.0, 0.0, 0.0], [48.0, 32.0, 22.0])?;
    let shell_id = raw_model
        .solids
        .get(solid_id)
        .ok_or_else(|| AppError::Render("missing solid".to_string()))?
        .outer_shell;

    let mut kept_faces = Vec::new();
    if let Some(sh) = raw_model.shells.get(shell_id) {
        for &fid in &sh.faces {
            if let Some(f) = raw_model.faces.get(fid) {
                // Remove top +Z cap face so shell stays unclosed with 4 free edges
                let n = f.face_normal_at(0.0, 0.0);
                if n[2] < 0.9 {
                    kept_faces.push(fid);
                }
            }
        }
    }
    if let Some(sh) = raw_model.shells.get_mut(shell_id) {
        sh.faces = kept_faces;
    }

    let step_src = export_step(
        &raw_model,
        &[StepBody {
            name: "open_tray_shell".to_string(),
            kind: StepBodyKind::OpenSurface(shell_id),
            color: None,
            face_colors: BTreeMap::new(),
            placement: calibr::step::StepPlacement::identity(),
        }],
        &StepExportConfig::default(),
    )?;

    let imported = import_step(&step_src, &StepImportConfig::default())?;
    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Dark;

    for (idx, body) in imported.bodies.iter().enumerate() {
        if let StepBodyKind::OpenSurface(open_sh) = body.kind {
            let mesh = tessellate_open_planar_shell(&imported.model, open_sh)?;
            scene.add_mesh(
                BodyId((idx + 1) as u64),
                &body.name,
                mesh,
                DisplayMaterial::anodized_slate(),
                false,
            )?;
        }
    }
    if !scene.bodies.is_empty() {
        scene.fit_all(1.3)?;
        scene.camera.orbit(-0.36, 0.30);
        scene.rebuild_render_meshes(scene.camera.eye);
    }

    let state = StudioState {
        doc_title: "vendor_open_tray.stp".to_string(),
        workspace: WorkspaceMode::Inspect,
        active_tool: Some(CadIcon::Heal),
        theme: ThemeMode::Dark,
        inspector: InspectorPanel::HealReport(imported.report.clone()),
        features: vec![FeatureTreeRow {
            id: 1,
            body_id: Some(1),
            icon: CadIcon::Heal,
            label: "Open Shell [4 Free Edges]".to_string(),
            suppressed: false,
            rolled_back: false,
            has_error: false,
            is_selected: true,
        }],
        bodies: vec![BodyTreeRow {
            id: 1,
            label: "open_tray_shell".to_string(),
            is_open_surface: true,
            visible: true,
            color_hex: body_color_rgb(DisplayMaterial::anodized_slate()),
        }],
        sketch_dof_label: format!("Open Surfaces: {}", imported.report.open_surfaces),
        selection_label: "4 Free Boundary Edges".to_string(),
        scene,
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "B15_open_surface_step",
        part: "B",
        theme: ThemeMode::Dark,
        filename: "verify/B15_open_surface_step.png",
        description: "Partially healed StepBodyKind::OpenSurface with bright magenta free edges and tolerance slider",
        state,
    })
}
