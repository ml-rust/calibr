//! Loopback HTTP JSON-RPC + SSE router wrapping an in-process [`AxpRuntime`].

use std::path::Path;

use axp_core::AxpRuntime;
use axp_proto::EnforcementTier;
pub use axp_studio::server::MAX_AXP_HTTP_BODY_BYTES;
use axp_studio::server::{build_loopback_router_with_policy, default_loopback_policy};
use axp_transport::{DEFAULT_MAX_REQUEST_BODY_BYTES, ServerPolicy};

use crate::error::CalibrAxpError;
use crate::provider::all_calibr_session_wire_capabilities;

/// Vendor AXP profile identifier for Calibr CAD studio capabilities.
pub const CALIBR_CAD_PROFILE: &str = "x-calibr.cad";

/// Latest vendor profile version for [`CALIBR_CAD_PROFILE`].
pub const CALIBR_CAD_PROFILE_VERSION: &str = "1.0";

/// Supported vendor profile versions for [`CALIBR_CAD_PROFILE`].
pub const CALIBR_CAD_SUPPORTED_VERSIONS: &[&str] = &["1.0", "0.2"];

/// Builds and validates the security-hardened loopback [`ServerPolicy`] for Calibr Studio,
/// defaulting `min_protocol_version` to [`axp_proto::PROTOCOL_VERSION`] (`"1.0.0"`).
pub fn build_loopback_policy(
    token: &str,
    workspace_root: impl AsRef<Path>,
) -> Result<ServerPolicy, CalibrAxpError> {
    build_loopback_policy_with_min_version(token, workspace_root, Some(axp_proto::PROTOCOL_VERSION))
}

/// Builds and validates the security-hardened loopback [`ServerPolicy`] for Calibr Studio
/// with an optional `min_protocol_version` override (e.g. `"0.2.0"` or `"1.0.0"`).
pub fn build_loopback_policy_with_min_version(
    token: &str,
    workspace_root: impl AsRef<Path>,
    min_protocol_version: Option<&str>,
) -> Result<ServerPolicy, CalibrAxpError> {
    let root = workspace_root.as_ref();
    let mut policy = default_loopback_policy(token, root)?
        .with_enabled_profiles([
            "axp.core",
            "axp.execution",
            "axp.state",
            "axp.artifact",
            CALIBR_CAD_PROFILE,
        ])
        .with_vendor_profile_versions(CALIBR_CAD_PROFILE, CALIBR_CAD_SUPPORTED_VERSIONS)
        .with_allow_dev_none(true)
        .with_default_workspace_shared(root)?
        .with_default_sandbox_tier(EnforcementTier::DevNone)
        .with_default_capabilities_wire(&all_calibr_session_wire_capabilities())
        .map_err(|err| CalibrAxpError::InvalidInput(err.to_string()))?
        .with_title("Calibr Studio")
        .map_err(|err| CalibrAxpError::InvalidInput(err.to_string()))?
        .with_summary("Parametric 3D CAD, simulation, drawing, and CAM studio AXP endpoint.")
        .map_err(|err| CalibrAxpError::InvalidInput(err.to_string()))?
        .with_max_request_body_bytes(DEFAULT_MAX_REQUEST_BODY_BYTES)
        .with_mcp_edge(true);
    if let Some(min_ver) = min_protocol_version {
        policy = policy.with_min_protocol_version(min_ver);
    }
    policy
        .validate_startup()
        .map_err(CalibrAxpError::InvalidInput)?;
    Ok(policy)
}

/// Builds a security-hardened loopback [`axum::Router`] backed by `runtime`, enforcing
/// bearer bootstrap token authentication, workspace root confinement, L0 discovery metadata,
/// default session policy for in-process Calibr capabilities, inbound MCP edge, and an explicit
/// [`MAX_AXP_HTTP_BODY_BYTES`] body limit.
pub fn build_loopback_router(
    runtime: AxpRuntime,
    token: &str,
    workspace_root: impl AsRef<Path>,
) -> Result<axum::Router, CalibrAxpError> {
    let policy = build_loopback_policy(token, workspace_root)?;
    Ok(build_loopback_router_with_policy(runtime, policy))
}
