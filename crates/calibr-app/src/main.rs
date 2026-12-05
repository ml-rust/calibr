//! Native desktop workbench binary for Calibr Studio.

use calibr_view::ShadingMode;

fn main() {
    let default_mode = ShadingMode::ShadedWithEdges;
    println!(
        "Calibr Studio {} (default shading: {:?})",
        env!("CARGO_PKG_VERSION"),
        default_mode
    );
}
