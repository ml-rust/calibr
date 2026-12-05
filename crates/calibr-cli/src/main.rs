//! Headless CLI binary for Calibr.

use calibr::model::LifecycleState;

fn main() {
    println!(
        "calibr-cli {} (default lifecycle: {:?})",
        env!("CARGO_PKG_VERSION"),
        LifecycleState::InWork
    );
}
