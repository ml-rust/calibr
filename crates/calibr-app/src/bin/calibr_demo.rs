//! Demo Mode (`calibr-demo`) CLI alias for `calibr-trajectory`.

#[path = "calibr_trajectory.rs"]
mod trajectory_cli;

fn main() -> std::process::ExitCode {
    trajectory_cli::run()
}
