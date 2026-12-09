//! Centrifugal pump impeller + bolted bearing/volute housing benchmark project.

pub mod cae;
pub mod cam;
pub mod drawing;
pub mod geometry;
pub mod params;
pub mod runner;
pub mod shots;

pub use runner::ImpellerBenchProject;
