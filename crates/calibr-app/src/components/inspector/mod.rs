//! Context-sensitive Right Inspector (`264 px`, hidden when idle or `ExportModal`)
//! for Feature Edit, Direct Edit, STEP Healing, Measurement, CST Diff, Error Detail, and Model Store.

mod assembly_drawing;
mod collectors;
mod diagnostics;
mod hardware_preview;
mod panel;
mod part;
mod sim;
mod sim_sections;
#[cfg(test)]
mod tests;
mod tool_setup;

pub use panel::Inspector;
