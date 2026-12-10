//! State test modules.

#[cfg(not(target_arch = "wasm32"))]
mod actions;
mod assistant;
mod io;
mod part;
mod sim;
mod support;
