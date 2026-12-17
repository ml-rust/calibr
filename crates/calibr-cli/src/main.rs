//! Headless CLI binary entry point for Calibr.

mod axp_cmd;
mod commands;
mod engineering;
mod manufacturing;
mod physics;

use std::process::ExitCode;

use clap::Parser;

use commands::{Cli, dispatch};

fn main() -> ExitCode {
    axp_core::keeper::run_helper_if_requested();
    let cli = Cli::parse();
    match dispatch(cli) {
        Ok(output) => {
            print!("{output}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
