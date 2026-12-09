//! Headless Studio showcase and verification scene builders backed by live `cadr` / `calibr` geometry.

mod assistant_hub;
mod common;
mod drawing;
mod hardware;
mod maker_mold;
mod sheet_fea;
mod showcase_a1;
mod showcase_a2;
mod spec;
#[cfg(test)]
mod tests;
mod verify_export;
mod verify_features;
mod verify_open_surface;
mod verify_sketch;
mod verify_ui;

pub use spec::{ShotSpec, all_shots, default_launch_state};
