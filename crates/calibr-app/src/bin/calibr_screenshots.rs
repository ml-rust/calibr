//! Headless two-part Dark/Light screenshot generator and layout verifier for Calibr Studio.

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use calibr::view::ThemeMode;
use calibr_app::chrome::render_studio_frame;
use calibr_app::error::AppError;
use calibr_app::scenes::all_shots;
use clap::Parser;
use serde::Serialize;

#[derive(Debug, Parser)]
#[command(
    name = "calibr-screenshots",
    version,
    about = "Generate two-part Dark/Light Calibr Studio screenshots and verify layout invariants"
)]
struct Cli {
    /// Output directory where showcase/*.png, verify/*.png, and manifest.json are written.
    #[arg(long, default_value = "calibr-screenshots-out")]
    out_dir: PathBuf,

    /// Output image width in pixels.
    #[arg(long, default_value_t = 1440)]
    width: u32,

    /// Output image height in pixels.
    #[arg(long, default_value_t = 900)]
    height: u32,

    /// Optional shot ID prefix filter (for example `A0` or `B03`).
    #[arg(long)]
    filter: Option<String>,
}

#[derive(Debug, Serialize)]
struct ManifestEntry {
    id: &'static str,
    part: &'static str,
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
    let all = all_shots()?;
    let mut entries = Vec::new();

    for shot in all {
        if let Some(prefix) = &cli.filter
            && !shot.id.starts_with(prefix.as_str())
        {
            continue;
        }

        let (frame, metrics) = render_studio_frame(&shot.state, cli.width, cli.height)?;
        if metrics.top_bar_px > 76 {
            return Err(AppError::Render(format!(
                "shot {} exceeded 76 px top bar budget: {} px",
                shot.id, metrics.top_bar_px
            )));
        }
        if shot.id == "A01_dark_bracket" && metrics.viewport_area_ratio < 0.72 {
            return Err(AppError::Render(format!(
                "shot {} viewport_area_ratio {:.4} fell below 0.72",
                shot.id, metrics.viewport_area_ratio
            )));
        }
        if shot.id == "B02_zen_mode" && metrics.viewport_area_ratio < 0.90 {
            return Err(AppError::Render(format!(
                "shot {} zen viewport_area_ratio {:.4} fell below 0.90",
                shot.id, metrics.viewport_area_ratio
            )));
        }

        let png_bytes = frame.encode_png()?;
        let out_path = cli.out_dir.join(shot.filename);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&out_path, &png_bytes)?;

        let theme_str = match shot.theme {
            ThemeMode::Dark => "dark",
            ThemeMode::Light => "light",
        };
        entries.push(ManifestEntry {
            id: shot.id,
            part: shot.part,
            theme: theme_str,
            path: shot.filename.to_string(),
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
