//! Optional loopback HTTP JSON-RPC + SSE routers wrapping an in-process [`AxpRuntime`]
//! and [`ActivityBus`].

use std::collections::VecDeque;
use std::convert::Infallible;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use axp_core::AxpRuntime;
use axp_transport::{AppState, ServerPolicy};
use axum::Json;
use axum::Router;
use axum::extract::{DefaultBodyLimit, Query, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::routing::{get, post};
use futures_util::stream;
use serde::Deserialize;
use tokio::sync::broadcast::error::RecvError;

use crate::activity::{
    ActivityBus, ActivityEvent, ActivitySnapshot, StudioAutomationState, UiTreeSnapshot,
};
use crate::controller::{LiveStudioController, StudioAction, StudioActionResult};
use crate::error::CalibrAxpError;

/// Maximum allowed HTTP request body size for AXP loopback routers (`16 MiB`).
pub const MAX_AXP_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Builds a security-hardened loopback [`axum::Router`] backed by `runtime`, enforcing
/// bearer bootstrap token authentication, workspace root confinement, and an explicit
/// [`MAX_AXP_HTTP_BODY_BYTES`] body limit.
pub fn build_loopback_router(
    runtime: AxpRuntime,
    token: &str,
    workspace_root: impl AsRef<Path>,
) -> Result<axum::Router, CalibrAxpError> {
    let policy = ServerPolicy::default()
        .with_bootstrap_token(token)?
        .with_workspace_roots(vec![workspace_root])?;
    Ok(
        axp_transport::build_router(AppState::with_runtime(runtime).with_policy(policy))
            .layer(DefaultBodyLimit::max(MAX_AXP_HTTP_BODY_BYTES)),
    )
}

#[derive(Clone)]
struct AutomationRouterState {
    bus: Arc<ActivityBus>,
    controller: Option<LiveStudioController>,
    bearer_token: Arc<str>,
}

#[derive(Debug, Deserialize)]
struct EventsQuery {
    since: Option<u64>,
}

/// Constant-time byte slice equality check for bearer token verification.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0_u8;
    for (&lhs, &rhs) in a.iter().zip(b.iter()) {
        diff |= lhs ^ rhs;
    }
    diff == 0
}

fn check_bearer_auth(headers: &HeaderMap, expected_token: &str) -> Result<(), StatusCode> {
    let raw = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .ok_or(StatusCode::UNAUTHORIZED)?;
    let supplied = raw
        .strip_prefix("Bearer ")
        .ok_or(StatusCode::UNAUTHORIZED)?;
    if constant_time_eq(supplied.as_bytes(), expected_token.as_bytes()) {
        Ok(())
    } else {
        Err(StatusCode::UNAUTHORIZED)
    }
}

/// Builds the opt-in loopback automation [`axum::Router`] exposing:
/// - `GET /v1/activity` -> [`ActivitySnapshot`]
/// - `GET /v1/events` -> `text/event-stream` SSE of [`ActivityEvent`] with `Last-Event-ID` / `?since=` replay
/// - `GET /v1/ui-tree` -> [`UiTreeSnapshot`]
/// - `GET /v1/state` -> [`StudioAutomationState`]
///
/// Every route enforces `Authorization: Bearer <token>` and returns `401 Unauthorized` otherwise.
///
/// # Errors
///
/// Returns [`CalibrAxpError::InvalidInput`] if `bearer_token` is empty.
pub fn build_automation_router(
    bus: Arc<ActivityBus>,
    bearer_token: &str,
) -> Result<Router, CalibrAxpError> {
    build_live_automation_router(bus, None, bearer_token)
}

/// Builds the opt-in loopback automation [`axum::Router`] exposing:
/// - `GET /v1/activity` -> [`ActivitySnapshot`]
/// - `GET /v1/events` -> `text/event-stream` SSE of [`ActivityEvent`] with `Last-Event-ID` / `?since=` replay
/// - `GET /v1/ui-tree` -> [`UiTreeSnapshot`]
/// - `GET /v1/state` -> [`StudioAutomationState`]
/// - `POST /v1/action` -> dispatches [`StudioAction`] onto `controller` (`503` when `None`)
///
/// Every route enforces `Authorization: Bearer <token>` and returns `401 Unauthorized` otherwise.
///
/// # Errors
///
/// Returns [`CalibrAxpError::InvalidInput`] if `bearer_token` is empty.
pub fn build_live_automation_router(
    bus: Arc<ActivityBus>,
    controller: Option<LiveStudioController>,
    bearer_token: &str,
) -> Result<Router, CalibrAxpError> {
    if bearer_token.trim().is_empty() {
        return Err(CalibrAxpError::InvalidInput(
            "automation bearer token must not be empty".to_owned(),
        ));
    }
    let state = AutomationRouterState {
        bus,
        controller,
        bearer_token: Arc::from(bearer_token),
    };
    Ok(Router::new()
        .route("/v1/activity", get(handle_activity))
        .route("/v1/events", get(handle_events))
        .route("/v1/ui-tree", get(handle_ui_tree))
        .route("/v1/state", get(handle_state))
        .route("/v1/action", post(handle_action))
        .with_state(state)
        .layer(DefaultBodyLimit::max(MAX_AXP_HTTP_BODY_BYTES)))
}

async fn handle_activity(
    State(state): State<AutomationRouterState>,
    headers: HeaderMap,
) -> Result<Json<ActivitySnapshot>, StatusCode> {
    check_bearer_auth(&headers, &state.bearer_token)?;
    Ok(Json(state.bus.snapshot()))
}

async fn handle_ui_tree(
    State(state): State<AutomationRouterState>,
    headers: HeaderMap,
) -> Result<Json<UiTreeSnapshot>, StatusCode> {
    check_bearer_auth(&headers, &state.bearer_token)?;
    Ok(Json(state.bus.ui_tree()))
}

async fn handle_state(
    State(state): State<AutomationRouterState>,
    headers: HeaderMap,
) -> Result<Json<StudioAutomationState>, StatusCode> {
    check_bearer_auth(&headers, &state.bearer_token)?;
    Ok(Json(state.bus.studio_state()))
}

async fn handle_action(
    State(state): State<AutomationRouterState>,
    headers: HeaderMap,
    body: bytes::Bytes,
) -> Result<(StatusCode, Json<StudioActionResult>), StatusCode> {
    check_bearer_auth(&headers, &state.bearer_token)?;
    let action: StudioAction = match serde_json::from_slice(&body) {
        Ok(action) => action,
        Err(err) => {
            return Ok((
                StatusCode::BAD_REQUEST,
                Json(StudioActionResult::error(format!(
                    "invalid StudioAction JSON: {err}"
                ))),
            ));
        }
    };
    let Some(controller) = &state.controller else {
        return Ok((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(StudioActionResult::error(
                "live studio controller is not attached",
            )),
        ));
    };
    match controller.dispatch(action).await {
        Ok(res) => Ok((StatusCode::OK, Json(res))),
        Err(msg) => Ok((
            StatusCode::BAD_REQUEST,
            Json(StudioActionResult::error(msg)),
        )),
    }
}

fn event_to_sse(ev: &ActivityEvent) -> Event {
    let payload = serde_json::to_string(ev).unwrap_or_else(|_| "{}".to_owned());
    Event::default()
        .id(ev.seq.to_string())
        .event("activity")
        .data(payload)
}

async fn handle_events(
    State(state): State<AutomationRouterState>,
    headers: HeaderMap,
    Query(query): Query<EventsQuery>,
) -> Result<Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>>, StatusCode> {
    check_bearer_auth(&headers, &state.bearer_token)?;

    let header_since = headers
        .get("last-event-id")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok());
    let since = match (header_since, query.since) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };

    // Subscribe before replaying so no event is dropped in the gap.
    let rx = state.bus.subscribe();
    let replay: VecDeque<ActivityEvent> = match since {
        Some(seq) => state.bus.replay_since(seq).into(),
        None => VecDeque::new(),
    };
    let last_sent = since.unwrap_or(0);

    let bus = Arc::clone(&state.bus);
    let sse_stream = stream::unfold(
        (bus, replay, rx, last_sent),
        |(bus, mut replay, mut rx, mut last_sent)| async move {
            if let Some(ev) = replay.pop_front() {
                last_sent = last_sent.max(ev.seq);
                return Some((Ok(event_to_sse(&ev)), (bus, replay, rx, last_sent)));
            }
            loop {
                match rx.recv().await {
                    Ok(ev) => {
                        if ev.seq <= last_sent {
                            continue;
                        }
                        last_sent = ev.seq;
                        return Some((Ok(event_to_sse(&ev)), (bus, replay, rx, last_sent)));
                    }
                    Err(RecvError::Lagged(_)) => {
                        let missed = bus.replay_since(last_sent);
                        if !missed.is_empty() {
                            replay.extend(missed);
                            if let Some(ev) = replay.pop_front() {
                                last_sent = last_sent.max(ev.seq);
                                return Some((Ok(event_to_sse(&ev)), (bus, replay, rx, last_sent)));
                            }
                        }
                        continue;
                    }
                    Err(RecvError::Closed) => return None,
                }
            }
        },
    );

    Ok(Sse::new(sse_stream).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(5))
            .text("keep-alive"),
    ))
}
