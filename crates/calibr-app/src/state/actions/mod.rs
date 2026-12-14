//! Unified [`StudioAction`] dispatcher on [`StudioState`] serving interactive GUI widgets,
//! loopback AXP clients, and in-process AXP capabilities (`calibr.ui.action`).

mod dispatch;
mod dispatch_workbenches;
mod helpers;

pub(crate) use helpers::parse_workspace_mode;
