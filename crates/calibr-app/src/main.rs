//! Native desktop workbench and headless preview CLI for Calibr Studio.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use cadr::brep::TessellationLod;
use calibr::features::{EvaluatorConfig, evaluate_document};
use calibr::model::{BodyId, CstDocument};
use calibr::step::{StepBodyKind, StepImportConfig, import_step};
use calibr::view::{CadScene, DisplayMaterial, ThemeMode};
use calibr_app::chrome::render_studio_frame;
use calibr_app::error::AppError;
use calibr_app::icons::CadIcon;
use calibr_app::scenes::all_shots;
use calibr_app::state::{BodyTreeRow, FeatureTreeRow, InspectorPanel, ParamRow, StudioState};
use clap::{Parser, ValueEnum};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliTheme {
    Dark,
    Light,
}

impl From<CliTheme> for ThemeMode {
    fn from(value: CliTheme) -> Self {
        match value {
            CliTheme::Dark => Self::Dark,
            CliTheme::Light => Self::Light,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "calibr-app",
    version,
    about = "Pure-Rust parametric 3D CAD workbench for Calibr Studio"
)]
struct Cli {
    /// Optional `.calibr` CST or `.stp`/`.step` file to open on startup.
    #[arg(long)]
    open: Option<PathBuf>,

    /// UI and viewport color theme (`dark` or `light`).
    #[arg(long, value_enum, default_value_t = CliTheme::Dark)]
    theme: CliTheme,

    /// Render a single headless `1440x900` studio PNG preview to `<path>` and exit.
    #[arg(long)]
    render: Option<PathBuf>,
}

fn load_open_file(path: &Path, theme: ThemeMode) -> Result<StudioState, AppError> {
    let raw = fs::read_to_string(path)?;
    let title = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model")
        .to_string();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    let mut scene = CadScene::new();
    scene.theme = theme;

    if ext == "stp" || ext == "step" {
        let imported = import_step(&raw, &StepImportConfig::default())?;
        let mut bodies = Vec::new();
        for (idx, body) in imported.bodies.iter().enumerate() {
            let bid = BodyId((idx + 1) as u64);
            if let StepBodyKind::ClosedSolid(sid) = body.kind {
                scene.add_solid(
                    bid,
                    &body.name,
                    &imported.model,
                    sid,
                    TessellationLod::Fine,
                    DisplayMaterial::aluminum(),
                )?;
                bodies.push(BodyTreeRow {
                    id: bid.0,
                    label: body.name.clone(),
                    is_open_surface: false,
                    visible: true,
                    color_hex: [194, 200, 208],
                });
            }
        }
        if !scene.bodies.is_empty() {
            scene.fit_all(1.5)?;
            scene.camera.orbit(-0.32, 0.24);
            scene.rebuild_render_meshes(scene.camera.eye);
        }
        return Ok(StudioState {
            doc_title: title,
            theme,
            inspector: InspectorPanel::HealReport(imported.report),
            bodies,
            scene,
            ..StudioState::default()
        });
    }

    let doc = CstDocument::parse(&raw)?;
    let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())?;
    let mut body_rows = Vec::new();
    for (&bid, b) in &eval.bodies {
        let mesh = b
            .solid
            .model
            .tessellate_solid(b.solid.solid, TessellationLod::Fine)?;
        scene.add_mesh(bid, &b.name, mesh, DisplayMaterial::aluminum(), false)?;
        body_rows.push(BodyTreeRow {
            id: bid.0,
            label: b.name.clone(),
            is_open_surface: false,
            visible: true,
            color_hex: [194, 200, 208],
        });
    }
    if !scene.bodies.is_empty() {
        scene.fit_all(1.5)?;
        scene.camera.orbit(-0.32, 0.24);
        scene.rebuild_render_meshes(scene.camera.eye);
    }
    let skipped: BTreeSet<_> = eval.skipped_features;
    let features = doc
        .features()
        .into_iter()
        .map(|f| FeatureTreeRow {
            id: f.id.0,
            icon: CadIcon::Extrude,
            label: f.name.clone(),
            suppressed: f.suppressed || skipped.contains(&f.id),
            rolled_back: false,
            has_error: false,
            is_selected: false,
        })
        .collect();
    let params = doc
        .params()
        .into_iter()
        .map(|p| ParamRow {
            name: p.name.clone(),
            expr: p.expr.clone(),
            value: p.expr.clone(),
            error: None,
        })
        .collect();

    Ok(StudioState {
        doc_title: title,
        lifecycle: doc.header().lifecycle,
        theme,
        features,
        bodies: body_rows,
        params,
        scene,
        ..StudioState::default()
    })
}

fn run(cli: Cli) -> Result<(), AppError> {
    let theme: ThemeMode = cli.theme.into();
    let state = match &cli.open {
        Some(path) => load_open_file(path, theme)?,
        None => {
            let target_id = match theme {
                ThemeMode::Dark => "A01_dark_bracket",
                ThemeMode::Light => "A02_light_housing",
            };
            let mut shots = all_shots()?;
            let pos = shots
                .iter()
                .position(|s| s.id == target_id)
                .ok_or_else(|| AppError::Cli(format!("missing default scene {target_id}")))?;
            let mut s = shots.swap_remove(pos).state;
            s.theme = theme;
            s.scene.theme = theme;
            s
        }
    };

    if let Some(out_path) = &cli.render {
        let (frame, metrics) = render_studio_frame(&state, 1440, 900)?;
        let png = frame.encode_png()?;
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(out_path, png)?;
        println!(
            "Calibr Studio rendered {} ({}x{}, viewport {:.1}%, top bar {} px)",
            out_path.display(),
            frame.width,
            frame.height,
            metrics.viewport_area_ratio * 100.0,
            metrics.top_bar_px
        );
    } else {
        println!(
            "Calibr Studio {} ready (doc: {}, theme: {:?}, bodies: {}, shading: {:?})",
            env!("CARGO_PKG_VERSION"),
            state.doc_title,
            state.theme,
            state.bodies.len(),
            state.scene.shading
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("calibr-app error: {err}");
            ExitCode::FAILURE
        }
    }
}
