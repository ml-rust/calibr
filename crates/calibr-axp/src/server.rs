//! Loopback HTTP JSON-RPC + SSE router wrapping an in-process [`AxpRuntime`].

use std::path::Path;

use axp_core::{AxpRuntime, CapabilitySet};
use axp_proto::EnforcementTier;
pub use axp_studio::server::MAX_AXP_HTTP_BODY_BYTES;
use axp_studio::server::{build_loopback_router_with_policy, default_loopback_policy};

use crate::error::CalibrAxpError;
use crate::provider::all_calibr_session_capabilities;

/// Vendor AXP profile identifier for Calibr CAD studio capabilities.
pub const CALIBR_CAD_PROFILE: &str = "x-calibr.cad";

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
    let policy = default_loopback_policy(token, root)?
        .with_enabled_profiles([
            "axp.core",
            "axp.execution",
            "axp.state",
            "axp.artifact",
            CALIBR_CAD_PROFILE,
        ])
        .with_allow_dev_none(true)
        .with_default_workspace_shared(root)?
        .with_default_sandbox_tier(EnforcementTier::DevNone)
        .with_default_capabilities(CapabilitySet::new(all_calibr_session_capabilities()))
        .with_title("Calibr Studio")
        .map_err(|err| CalibrAxpError::InvalidInput(err.to_string()))?
        .with_summary("Parametric 3D CAD, simulation, drawing, and CAM studio AXP endpoint.")
        .map_err(|err| CalibrAxpError::InvalidInput(err.to_string()))?
        .with_mcp_edge(true);
    Ok(build_loopback_router_with_policy(runtime, policy))
}
