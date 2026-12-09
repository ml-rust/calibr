//! Headless CLI runner executing registered Calibr benchmark projects.

use std::path::PathBuf;
use std::process::ExitCode;

use calibr_bench::{BenchError, find_project, registry};
use clap::Parser;

#[derive(Debug, Parser)]
#[command(
    name = "calibr-bench",
    about = "Run headless CAD/CAE/CAM/Drawing Calibr engineering benchmarks"
)]
struct Cli {
    /// Benchmark project slug to execute (for example `impeller`).
    project_slug: Option<String>,

    /// List all registered benchmark projects and exit.
    #[arg(long)]
    list: bool,

    /// Directory where JSON/Markdown reports, drawings, and NC G-code artifacts are written.
    #[arg(long, default_value = "/mnt/tmp/calibr-bench-out")]
    out_dir: PathBuf,
}

fn run_cli() -> Result<bool, BenchError> {
    let cli = Cli::parse();
    if cli.list {
        for project in registry() {
            println!("{}\t{}", project.slug(), project.title());
        }
        return Ok(true);
    }

    let slug = cli.project_slug.unwrap_or_else(|| "impeller".to_string());
    let project = find_project(&slug).ok_or(BenchError::UnknownProject(slug))?;

    let project_out = cli.out_dir.join(project.slug());
    let out = project.run(&project_out)?;

    let json_path = project_out.join("benchmark-report.json");
    let md_path = project_out.join("benchmark-report.md");
    out.report.write_json(&json_path)?;
    out.report.write_markdown(&md_path)?;

    println!(
        "{} ({}): {} | {:.2}/100.00 | {} shots | {:.1} ms",
        out.report.project_title,
        out.report.project_slug,
        if out.report.all_passed {
            "PASS"
        } else {
            "FAIL"
        },
        out.report.scorecard.total_points,
        out.shots.len(),
        out.report.total_duration_ms,
    );
    println!("  JSON: {}", json_path.display());
    println!("  MD:   {}", md_path.display());

    Ok(out.report.all_passed)
}

fn main() -> ExitCode {
    match run_cli() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => {
            eprintln!("benchmark assertions failed");
            ExitCode::FAILURE
        }
        Err(err) => {
            eprintln!("calibr-bench error: {err}");
            ExitCode::FAILURE
        }
    }
}
