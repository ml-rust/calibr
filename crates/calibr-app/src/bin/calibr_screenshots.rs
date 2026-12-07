//! Headless dual-theme (`dark/` + `light/`) screenshot generator for Calibr Studio.

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use calibr::view::ThemeMode;
use calibr_app::error::AppError;
use calibr_app::screenshots::{render_state_png, showcase_shots};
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
}

#[derive(Debug, Serialize)]
struct ManifestEntry {
    slug: &'static str,
    source_shot_id: &'static str,
    title: &'static str,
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

fn run(cli: Cli) -> Result<(), AppError> {
    let all = showcase_shots()?;
    let mut entries = Vec::new();

    for shot in all {
        let theme_str = match shot.theme {
            ThemeMode::Dark => "dark",
            ThemeMode::Light => "light",
        };
        if let Some(filter_str) = &cli.filter {
            let matches = filter_str
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .any(|token| {
                    shot.slug.starts_with(token)
                        || shot.rel_path.starts_with(token)
                        || shot.source_shot_id.starts_with(token)
                        || theme_str == token
                });
            if !matches {
                continue;
            }
        }

        let (png_bytes, metrics) = render_state_png(&shot.state, cli.width, cli.height)?;
        if metrics.top_bar_px > 76 {
            return Err(AppError::Render(format!(
                "shot {} exceeded 76 px top bar budget: {} px",
                shot.rel_path, metrics.top_bar_px
            )));
        }
        if shot.slug == "bracket-hero" && metrics.viewport_area_ratio < 0.72 {
            return Err(AppError::Render(format!(
                "shot {} viewport_area_ratio {:.4} fell below 0.72",
                shot.rel_path, metrics.viewport_area_ratio
            )));
        }

        let out_path = cli.out_dir.join(&shot.rel_path);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&out_path, &png_bytes)?;

        entries.push(ManifestEntry {
            slug: shot.slug,
            source_shot_id: shot.source_shot_id,
            title: shot.title,
            theme: theme_str,
            path: shot.rel_path,
            viewport_area_ratio: metrics.viewport_area_ratio,
            top_bar_px: metrics.top_bar_px,
            bytes: png_bytes.len(),
        });
    }

    let manifest = ScreenshotManifest {
        width: cli.width,
        height: cli.height,
        count: entries.len(),
        shots: entries,
    };
    fs::create_dir_all(&cli.out_dir)?;
    let json = serde_json::to_string_pretty(&manifest)?;
    fs::write(cli.out_dir.join("manifest.json"), json)?;
    println!(
        "Rendered {} Calibr Studio screenshots to {} ({}x{})",
        manifest.count,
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
