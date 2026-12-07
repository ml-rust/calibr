//! Optional loopback HTTP JSON-RPC + SSE router wrapping an in-process [`AxpRuntime`].

use std::path::Path;

use axp_core::AxpRuntime;
use axp_transport::{AppState, ServerPolicy};

use crate::error::CalibrAxpError;

/// Builds a security-hardened loopback [`axum::Router`] backed by `runtime`, enforcing
/// bearer bootstrap token authentication and workspace root confinement.
pub fn build_loopback_router(
    runtime: AxpRuntime,
    token: &str,
    workspace_root: impl AsRef<Path>,
) -> Result<axum::Router, CalibrAxpError> {
    let policy = ServerPolicy::default()
        .with_bootstrap_token(token)?
        .with_workspace_roots(vec![workspace_root])?;
    Ok(axp_transport::build_router(
        AppState::with_runtime(runtime).with_policy(policy),
    ))
}
