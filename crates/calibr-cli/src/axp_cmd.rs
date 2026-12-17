//! Headless `calibr axp` server command using `axp_transport::serve_with_shutdown`
//! and `calibr_axp::build_loopback_policy_with_min_version`.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use axp_transport::AppState;
use calibr::model::CstDocument;
use calibr_axp::{CalibrAxpHost, PathConfinement, build_loopback_policy_with_min_version};
use clap::Args;

use crate::commands::{CliError, read_and_parse};
use crate::engineering::DEFAULT_MCP_DOCUMENT;

/// CLI arguments for `calibr axp`.
#[derive(Debug, Args)]
pub struct AxpArgs {
    /// Optional `.calibr` document path loaded into the AXP host session.
    #[arg(long)]
    pub file: Option<PathBuf>,
    /// Loopback bind address (e.g. `127.0.0.1:7777`).
    #[arg(long, default_value = "127.0.0.1:7777")]
    pub bind: String,
    /// Bearer bootstrap token for authenticating AXP HTTP requests.
    #[arg(long)]
    pub token: String,
    /// Minimum accepted AXP protocol version (e.g. `0.2.0` or `1.0.0`).
    #[arg(long)]
    pub min_protocol_version: Option<String>,
    /// Optional durable state directory (one-way upgrade for existing 0.x redb state; back up before upgrading).
    #[arg(long)]
    pub state_dir: Option<PathBuf>,
    /// Optional Unix domain socket path instead of TCP loopback bind.
    #[arg(long)]
    pub socket: Option<PathBuf>,
    /// Optional keeper reattach window in seconds when `--state-dir` is enabled (0 disables).
    #[arg(long, default_value_t = 0)]
    pub reattach_window_secs: u64,
}

/// Builds an in-process [`CalibrAxpHost`] with `fs.read` / `fs.write` grant enforcement
/// and its validated [`AppState`] for `file`, `token`, optional `min_protocol_version`,
/// and optional durable `state_dir`.
#[cfg(test)]
pub fn build_axp_host_and_state(
    file: Option<&Path>,
    token: &str,
    min_protocol_version: Option<&str>,
    state_dir: Option<&Path>,
) -> Result<(CalibrAxpHost, AppState), CliError> {
    build_axp_host_and_state_with_reattach(file, token, min_protocol_version, state_dir, 0)
}

/// Builds an in-process [`CalibrAxpHost`] with `fs.read` / `fs.write` grant enforcement,
/// durable `state_dir`, `reattach_window_secs`, and its validated [`AppState`].
pub fn build_axp_host_and_state_with_reattach(
    file: Option<&Path>,
    token: &str,
    min_protocol_version: Option<&str>,
    state_dir: Option<&Path>,
    reattach_window_secs: u64,
) -> Result<(CalibrAxpHost, AppState), CliError> {
    if token.trim().is_empty() {
        return Err(CliError::InvalidArgs(
            "AXP bootstrap token must not be empty".to_string(),
        ));
    }
    let doc = match file {
        Some(path) => read_and_parse(path)?,
        None => CstDocument::parse(DEFAULT_MCP_DOCUMENT)?,
    };
    let workspace_root = match file.and_then(Path::parent) {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => std::env::current_dir().map_err(|source| CliError::Io {
            path: ".".to_string(),
            source,
        })?,
    };
    let host = CalibrAxpHost::with_durable_options(
        doc,
        None,
        PathConfinement::default(),
        true,
        state_dir,
        Duration::from_secs(reattach_window_secs),
    )?;
    let policy =
        build_loopback_policy_with_min_version(token, &workspace_root, min_protocol_version)?;
    let state = AppState::with_runtime(host.runtime().clone())
        .try_with_policy(policy)
        .map_err(|err| CliError::InvalidArgs(err.to_string()))?;
    Ok((host, state))
}

/// Builds an in-process [`CalibrAxpHost`] and its loopback [`axum::Router`] for `file` and `token`.
#[cfg(test)]
pub fn build_axp_host_and_router(
    file: Option<&Path>,
    token: &str,
) -> Result<(CalibrAxpHost, axum::Router), CliError> {
    if token.trim().is_empty() {
        return Err(CliError::InvalidArgs(
            "AXP bootstrap token must not be empty".to_string(),
        ));
    }
    let doc = match file {
        Some(path) => read_and_parse(path)?,
        None => CstDocument::parse(DEFAULT_MCP_DOCUMENT)?,
    };
    let workspace_root = match file.and_then(Path::parent) {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => std::env::current_dir().map_err(|source| CliError::Io {
            path: ".".to_string(),
            source,
        })?,
    };
    let host = CalibrAxpHost::with_options(doc, None, PathConfinement::default(), true, None)?;
    let router = calibr_axp::build_loopback_router(host.runtime().clone(), token, &workspace_root)?;
    Ok((host, router))
}

/// Starts the loopback AXP HTTP JSON-RPC + SSE host server for [`AxpArgs`].
pub fn cmd_axp(args: AxpArgs) -> Result<String, CliError> {
    let (_host, state) = build_axp_host_and_state_with_reattach(
        args.file.as_deref(),
        &args.token,
        args.min_protocol_version.as_deref(),
        args.state_dir.as_deref(),
        args.reattach_window_secs,
    )?;
    let rt = tokio::runtime::Runtime::new().map_err(|source| CliError::Io {
        path: "tokio-runtime".to_string(),
        source,
    })?;

    if let Some(sock_path) = args.socket {
        #[cfg(unix)]
        {
            rt.block_on(async move {
                axp_transport::serve_unix_with_shutdown(&sock_path, state, async {
                    let _ = tokio::signal::ctrl_c().await;
                })
                .await
                .map_err(|source| CliError::Io {
                    path: sock_path.display().to_string(),
                    source,
                })
            })?;
            return Ok(String::new());
        }
        #[cfg(not(unix))]
        {
            let _ = sock_path;
            return Err(CliError::InvalidArgs(
                "--socket is only supported on Unix platforms".to_string(),
            ));
        }
    }

    let addr: SocketAddr = args.bind.parse().map_err(|err| {
        CliError::InvalidArgs(format!("invalid AXP bind address `{}`: {err}", args.bind))
    })?;
    if !addr.ip().is_loopback() {
        return Err(CliError::InvalidArgs(format!(
            "AXP server must bind to a loopback address (127.0.0.1 or ::1), got `{}`",
            args.bind
        )));
    }
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .map_err(|source| CliError::Io {
                path: addr.to_string(),
                source,
            })?;
        axp_transport::serve_with_shutdown(listener, state, async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
        .map_err(|source| CliError::Io {
            path: addr.to_string(),
            source,
        })
    })?;
    Ok(String::new())
}
