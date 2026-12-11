//! Loopback HTTP JSON-RPC + SSE router wrapping an in-process [`AxpRuntime`].

use std::path::Path;

use axp_core::{AxpRuntime, CapabilitySet};
use axp_proto::EnforcementTier;
use axp_transport::{AppState, ServerPolicy};
use axum::extract::DefaultBodyLimit;

use crate::error::CalibrAxpError;
use crate::provider::all_calibr_session_capabilities;

/// Maximum allowed HTTP request body size for AXP loopback routers (`16 MiB`).
pub const MAX_AXP_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Builds a security-hardened loopback [`axum::Router`] backed by `runtime`, enforcing
/// bearer bootstrap token authentication, workspace root confinement, L0 discovery metadata,
/// default session policy for in-process Calibr capabilities, inbound MCP edge, and an explicit
/// [`MAX_AXP_HTTP_BODY_BYTES`] body limit.
pub fn build_loopback_router(
    runtime: AxpRuntime,
    token: &str,
    workspace_root: impl AsRef<Path>,
) -> Result<axum::Router, CalibrAxpError> {
    let root = workspace_root.as_ref();
    let policy = ServerPolicy::default()
        .with_allow_dev_none(true)
        .with_allow_in_process_providers(true)
        .with_bootstrap_token(token)?
        .with_workspace_roots([root])?
        .with_default_workspace_shared(root)?
        .with_default_sandbox_tier(EnforcementTier::DevNone)
        .with_default_capabilities(CapabilitySet::new(all_calibr_session_capabilities()))
        .with_title("Calibr Studio")
        .map_err(|err| CalibrAxpError::InvalidInput(err.to_string()))?
        .with_summary("Parametric 3D CAD, simulation, drawing, and CAM studio AXP endpoint.")
        .map_err(|err| CalibrAxpError::InvalidInput(err.to_string()))?
        .with_mcp_edge(true);
    Ok(
        axp_transport::build_router(AppState::with_runtime(runtime).with_policy(policy))
            .layer(DefaultBodyLimit::max(MAX_AXP_HTTP_BODY_BYTES)),
    )
}
