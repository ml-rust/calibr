//! Demo Mode (`calibr-demo` / `calibr-trajectory`) CLI compiling `trajectory.json` into
//! CI regression reports, chaptered VFR walkthrough videos, Markdown guides, and `tutorial.json`.

use std::path::PathBuf;
use std::process::ExitCode;

use calibr_app::{CompileTrajectoryOptions, TrajectoryVideoMode, compile_trajectory_file};
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum VideoArg {
    Mp4,
    Mkv,
    None,
}

impl From<VideoArg> for TrajectoryVideoMode {
    fn from(arg: VideoArg) -> Self {
        match arg {
            VideoArg::Mp4 => Self::Mp4,
            VideoArg::Mkv => Self::Mkv,
            VideoArg::None => Self::None,
        }
    }
}

/// Demo Mode (`calibr-demo` / `calibr-trajectory`) deterministic walkthrough recorder and compiler for Calibr Studio.
#[derive(Debug, Parser)]
#[command(name = "calibr-demo", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Record or compile a canonical `trajectory.json` into CI reports, video, Markdown guide, and `tutorial.json`.
    #[command(visible_alias = "record")]
    Compile {
        /// Path to the input `trajectory.json` file.
        trajectory: PathBuf,
        /// Output directory for generated artifacts (`report.json`, `guide.md`, `tutorial.json`, `frames/`, optional video).
        #[arg(long)]
        out: PathBuf,
        /// Output video container format (`mp4`, `mkv`, or `none`).
        #[arg(long, value_enum, default_value_t = default_video_arg())]
        video: VideoArg,
        /// Optional reference PNG directory (`step-XX.png`) for SSIM regression assertions.
        #[arg(long = "reference-frames")]
        reference_frames: Option<PathBuf>,
    },
}

const fn default_video_arg() -> VideoArg {
    #[cfg(feature = "video-export")]
    {
        VideoArg::Mp4
    }
    #[cfg(not(feature = "video-export"))]
    {
        VideoArg::None
    }
}

#[allow(dead_code)]
fn main() -> ExitCode {
    run()
}

/// Runs the Demo Mode / Trajectory Compiler CLI.
pub fn run() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Commands::Compile {
            trajectory,
            out,
            video,
            reference_frames,
        } => {
            let opts = CompileTrajectoryOptions {
                out_dir: out,
                video: video.into(),
                reference_frames_dir: reference_frames,
                strict_demo: true,
            };
            match compile_trajectory_file(&trajectory, &opts) {
                Ok(report) => {
                    match serde_json::to_string_pretty(&report) {
                        Ok(json) => println!("{json}"),
                        Err(err) => {
                            eprintln!("failed to serialize trajectory report: {err}");
                            return ExitCode::FAILURE;
                        }
                    }
                    if report.passed {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::FAILURE
                    }
                }
                Err(err) => {
                    eprintln!("calibr-trajectory compile error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
    }
}
