//! Browser WebAssembly bridge and JSON/byte viewport handle for Calibr Studio.

pub mod bridge;
#[cfg(target_arch = "wasm32")]
pub mod gpu;

pub use bridge::WebStudioHandle;
#[cfg(target_arch = "wasm32")]
pub use gpu::WebGpuViewport;
