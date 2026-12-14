//! Headless dual-theme (`dark/` + `light/`) screenshot generator for Calibr Studio.

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use calibr::view::ThemeMode;
use calibr_app::error::AppError;
use calibr_app::screenshots::{bench_shots_to_dual_theme, render_state_png, showcase_shots};
use calibr_app::state::{LayoutMetrics, StudioState};
use clap::Parser;
use serde::Serialize;

#[derive(Debug, Parser)]
#[command(
    name = "calibr-screenshots",
    version,
    about = "Generate symmetric dark/<feature>.png and light/<feature>.png Calibr Studio screenshots via Dioxus Native + Vello CPU"
)]
struct Cli {
    /// Output directory where dark/*.png, light/*.png, and manifest.json are written.
    #[arg(long, alias = "out", default_value = "calibr-screenshots-out")]
    out_dir: PathBuf,

    /// Output image width in pixels.
    #[arg(long, default_value_t = 1440)]
    width: u32,

    /// Output image height in pixels.
    #[arg(long, default_value_t = 900)]
    height: u32,

    /// Optional comma-separated filter matching feature slug, relative path, source shot ID, or theme
    /// (for example `bracket-hero,dark/sketch-constraints`).
    #[arg(long, alias = "only")]
    filter: Option<String>,

    /// Optional registered benchmark project slug to run and render (for example `impeller`).
    #[arg(long)]
    bench: Option<String>,
}

#[derive(Debug, Serialize)]
struct ManifestEntry {
    slug: String,
    source_shot_id: String,
    title: String,
    theme: &'static str,
    path: String,
    viewport_area_ratio: f64,
    top_bar_px: u32,
    bytes: usize,
}

#[derive(Debug, Serialize)]
struct ScreenshotManifest {
    width: u32,
    height: u32,
    count: usize,
    shots: Vec<ManifestEntry>,
}

fn matches_filter(
    filter: Option<&str>,
    slug: &str,
    rel_path: &str,
    source_shot_id: &str,
    theme_str: &str,
) -> bool {
    let Some(filter_str) = filter else {
        return true;
    };
    filter_str
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .any(|token| {
            slug.starts_with(token)
                || rel_path.starts_with(token)
                || source_shot_id.starts_with(token)
                || theme_str == token
        })
}

fn theme_label(theme: ThemeMode) -> &'static str {
    match theme {
        ThemeMode::Dark => "dark",
        ThemeMode::Light => "light",
    }
}

fn render_and_write_png(
    cli: &Cli,
    rel_path: &str,
    state: &StudioState,
    min_viewport_area_ratio: Option<f64>,
) -> Result<(usize, LayoutMetrics), AppError> {
    let (png_bytes, metrics) = render_state_png(state, cli.width, cli.height)?;
    if metrics.top_bar_px > 112 {
        return Err(AppError::Render(format!(
            "shot {rel_path} exceeded 112 px top bar budget: {} px",
            metrics.top_bar_px
        )));
    }
    if let Some(min_ratio) = min_viewport_area_ratio
        && metrics.viewport_area_ratio < min_ratio
    {
        return Err(AppError::Render(format!(
            "shot {rel_path} viewport_area_ratio {:.4} fell below {min_ratio:.2}",
            metrics.viewport_area_ratio
        )));
    }

    let out_path = cli.out_dir.join(rel_path);
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, &png_bytes)?;
    Ok((png_bytes.len(), metrics))
}

fn write_manifest(cli: &Cli, shots: Vec<ManifestEntry>) -> Result<usize, AppError> {
    let count = shots.len();
    let manifest = ScreenshotManifest {
        width: cli.width,
        height: cli.height,
        count,
        shots,
    };
    fs::create_dir_all(&cli.out_dir)?;
    let json = serde_json::to_string_pretty(&manifest)?;
    fs::write(cli.out_dir.join("manifest.json"), json)?;
    Ok(count)
}

fn run_bench(cli: &Cli, slug: &str) -> Result<(), AppError> {
    let project = calibr_bench::find_project(slug)
        .ok_or_else(|| AppError::Cli(format!("unknown benchmark project: {slug}")))?;
    fs::create_dir_all(&cli.out_dir)?;
    let bench_out = project.run(&cli.out_dir)?;
    if !bench_out.report.all_passed {
        return Err(AppError::Cli(format!(
            "benchmark project `{slug}` failed one or more assertions"
        )));
    }

    let dual_shots = bench_shots_to_dual_theme(&bench_out.shots);
    let mut entries = Vec::new();

    for shot in dual_shots {
        let theme_str = theme_label(shot.theme);
        if !matches_filter(
            cli.filter.as_deref(),
            &shot.slug,
            &shot.rel_path,
            &shot.source_shot_id,
            theme_str,
        ) {
            continue;
        }

        let (bytes, metrics) = render_and_write_png(cli, &shot.rel_path, &shot.state, None)?;

        entries.push(ManifestEntry {
            slug: shot.slug,
            source_shot_id: shot.source_shot_id,
            title: shot.title,
            theme: theme_str,
            path: shot.rel_path,
            viewport_area_ratio: metrics.viewport_area_ratio,
            top_bar_px: metrics.top_bar_px,
            bytes,
        });
    }

    let count = write_manifest(cli, entries)?;
    println!(
        "Rendered {} Calibr benchmark `{}` screenshots to {} ({}x{})",
        count,
        slug,
        cli.out_dir.display(),
        cli.width,
        cli.height
    );
    Ok(())
}

fn run(cli: Cli) -> Result<(), AppError> {
    if let Some(slug) = cli.bench.as_deref() {
        return run_bench(&cli, slug);
    }

    let all = showcase_shots()?;
    let mut entries = Vec::new();

    for shot in all {
        let theme_str = theme_label(shot.theme);
        if !matches_filter(
            cli.filter.as_deref(),
            shot.slug,
            &shot.rel_path,
            shot.source_shot_id,
            theme_str,
        ) {
            continue;
        }

        let min_ratio = (shot.slug == "bracket-hero").then_some(if cli.width >= 2560 {
            0.72
        } else if cli.width >= 1600 {
            0.68
        } else {
            0.62
        });
        let (bytes, metrics) = render_and_write_png(&cli, &shot.rel_path, &shot.state, min_ratio)?;

        entries.push(ManifestEntry {
            slug: shot.slug.to_string(),
            source_shot_id: shot.source_shot_id.to_string(),
            title: shot.title.to_string(),
            theme: theme_str,
            path: shot.rel_path,
            viewport_area_ratio: metrics.viewport_area_ratio,
            top_bar_px: metrics.top_bar_px,
            bytes,
        });
    }

    let count = write_manifest(&cli, entries)?;
    println!(
        "Rendered {} Calibr Studio screenshots to {} ({}x{})",
        count,
        cli.out_dir.display(),
        cli.width,
        cli.height
    );
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("calibr-screenshots error: {err}");
            ExitCode::FAILURE
        }
    }
}
