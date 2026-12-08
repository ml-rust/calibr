//! Closed-loop computer-use CLI (`calibr-cu`) for Calibr Studio's opt-in loopback
//! automation server (`/v1/activity`, `/v1/events`, `/v1/ui-tree`, `/v1/state`).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Duration, Instant};

use calibr_app::{AutomationManifest, latest_manifest_path};
use calibr_axp::{
    ActivityEvent, ActivityPhase, ActivitySnapshot, StudioAutomationState, UiElementRect,
    UiTreeSnapshot,
};
use clap::{Parser, Subcommand};
use serde_json::json;

/// Closed-loop computer-use CLI for a running `calibr-app --automation` instance.
#[derive(Debug, Parser)]
#[command(name = "calibr-cu", version, about)]
struct Cli {
    /// Optional path to a Calibr automation manifest JSON (defaults to `~/.config/calibr/run/latest.json`).
    #[arg(long, global = true)]
    manifest: Option<PathBuf>,

    /// Emit JSON output on stdout (enabled by default for all structured commands).
    #[arg(long, global = true, default_value_t = false)]
    json: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Fetch the live presence and activity snapshot (`GET /v1/activity`).
    Activity,
    /// Stream real-time activity events as NDJSON (`GET /v1/events`).
    Watch {
        /// Optional starting sequence number (`?since=<seq>`).
        #[arg(long)]
        since: Option<u64>,
    },
    /// Block until both human and AI actors are idle (optionally waiting for a `Responded` event).
    WaitIdle {
        /// Maximum seconds to wait before timing out.
        #[arg(long, default_value_t = 180)]
        timeout_s: u64,
        /// Require an Assistant `Responded` event before returning.
        #[arg(long, default_value_t = false)]
        require_responded: bool,
        /// Optional starting sequence number (for example `before_seq` returned by `type --submit`).
        #[arg(long)]
        since: Option<u64>,
    },
    /// Capture a desktop screenshot via `cap screenshot --screen 0 --path <path> --json`.
    Screenshot {
        /// Output image file path.
        #[arg(long)]
        path: PathBuf,
    },
    /// Fetch the live semantic UI geometry tree (`GET /v1/ui-tree`).
    UiTree,
    /// Fetch the current studio automation state (`GET /v1/state`).
    State,
    /// Smoothly move the pointer to a semantic UI element and click it.
    Click {
        /// Semantic UI element identifier (for example `assistant.toggle` or `hud.iso`).
        semantic_id: String,
        /// Bypass the `human_active` safety check.
        #[arg(long, default_value_t = false)]
        force: bool,
    },
    /// Click a semantic UI input element, type text smoothly, and optionally press Return.
    Type {
        /// Semantic UI element identifier (for example `assistant.input`).
        semantic_id: String,
        /// Text to type into the focused element.
        text: String,
        /// Press `Return` after typing.
        #[arg(long, default_value_t = false)]
        submit: bool,
        /// Bypass the `human_active` safety check.
        #[arg(long, default_value_t = false)]
        force: bool,
    },
    /// Perform a smooth eased 3D viewport orbit drag anchored at `safe_open_center`.
    Orbit {
        /// Horizontal drag delta in physical pixels.
        #[arg(long, allow_hyphen_values = true)]
        dx: i32,
        /// Vertical drag delta in physical pixels.
        #[arg(long, allow_hyphen_values = true)]
        dy: i32,
        /// Number of interpolated pointer motion steps.
        #[arg(long, default_value_t = 24)]
        steps: u32,
        /// Bypass the `human_active` safety check.
        #[arg(long, default_value_t = false)]
        force: bool,
    },
    /// Perform a smooth eased 3D viewport pan drag anchored at `safe_open_center`.
    Pan {
        /// Horizontal drag delta in physical pixels.
        #[arg(long, allow_hyphen_values = true)]
        dx: i32,
        /// Vertical drag delta in physical pixels.
        #[arg(long, allow_hyphen_values = true)]
        dy: i32,
        /// Number of interpolated pointer motion steps.
        #[arg(long, default_value_t = 16)]
        steps: u32,
        /// Bypass the `human_active` safety check.
        #[arg(long, default_value_t = false)]
        force: bool,
    },
}

struct CuClient {
    http: reqwest::Client,
    sse_http: reqwest::Client,
    manifest: AutomationManifest,
}

fn validate_loopback_url(raw_url: &str) -> Result<(), String> {
    let parsed = reqwest::Url::parse(raw_url)
        .map_err(|err| format!("invalid automation manifest URL '{raw_url}': {err}"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(format!(
            "refusing non-HTTP(S) automation URL '{raw_url}' before sending bearer token"
        ));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(format!(
            "refusing automation URL with embedded credentials: '{raw_url}'"
        ));
    }
    let host = parsed.host_str().unwrap_or_default();
    if !matches!(host, "127.0.0.1" | "localhost" | "[::1]" | "::1") {
        return Err(format!(
            "refusing non-loopback automation URL '{raw_url}' (host '{host}' is not 127.0.0.1, localhost, or [::1])"
        ));
    }
    Ok(())
}

impl CuClient {
    fn from_manifest_path(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path).map_err(|err| {
            format!(
                "failed to read automation manifest '{}': {err} (is calibr-app running with --automation?)",
                path.display()
            )
        })?;
        let manifest: AutomationManifest = serde_json::from_str(&raw).map_err(|err| {
            format!(
                "failed to parse automation manifest '{}': {err}",
                path.display()
            )
        })?;
        validate_loopback_url(&manifest.url)?;
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|err| format!("failed to build HTTP client: {err}"))?;
        let sse_http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .build()
            .map_err(|err| format!("failed to build SSE HTTP client: {err}"))?;
        Ok(Self {
            http,
            sse_http,
            manifest,
        })
    }

    fn auth_header(&self) -> String {
        format!("Bearer {}", self.manifest.token)
    }

    async fn get_json<T: serde::de::DeserializeOwned>(&self, path: &str) -> Result<T, String> {
        let url = format!("{}{path}", self.manifest.url.trim_end_matches('/'));
        let resp = self
            .http
            .get(&url)
            .header(reqwest::header::AUTHORIZATION, self.auth_header())
            .send()
            .await
            .map_err(|err| format!("GET {url} failed: {err}"))?;
        let status = resp.status();
        if !status.is_success() {
            return Err(format!("GET {url} returned HTTP {status}"));
        }
        resp.json::<T>()
            .await
            .map_err(|err| format!("failed to decode JSON from {url}: {err}"))
    }

    async fn activity(&self) -> Result<ActivitySnapshot, String> {
        self.get_json("/v1/activity").await
    }

    async fn ui_tree(&self) -> Result<UiTreeSnapshot, String> {
        self.get_json("/v1/ui-tree").await
    }

    async fn state(&self) -> Result<StudioAutomationState, String> {
        self.get_json("/v1/state").await
    }

    async fn open_events_stream(&self, since: Option<u64>) -> Result<reqwest::Response, String> {
        let base = self.manifest.url.trim_end_matches('/');
        let url = match since {
            Some(seq) => format!("{base}/v1/events?since={seq}"),
            None => format!("{base}/v1/events"),
        };
        let mut req = self
            .sse_http
            .get(&url)
            .header(reqwest::header::AUTHORIZATION, self.auth_header())
            .header(reqwest::header::ACCEPT, "text/event-stream");
        if let Some(seq) = since {
            req = req.header("Last-Event-ID", seq.to_string());
        }
        let resp = req
            .send()
            .await
            .map_err(|err| format!("GET {url} failed: {err}"))?;
        let status = resp.status();
        if !status.is_success() {
            return Err(format!("GET {url} returned HTTP {status}"));
        }
        Ok(resp)
    }
}

/// Incremental SSE `data:` frame parser producing [`ActivityEvent`] items.
#[derive(Default)]
struct SseBuffer {
    buf: Vec<u8>,
    data_lines: Vec<String>,
}

impl SseBuffer {
    fn push_bytes(&mut self, chunk: &[u8]) -> Vec<ActivityEvent> {
        self.buf.extend_from_slice(chunk);
        let mut out = Vec::new();
        while let Some(nl_idx) = self.buf.iter().position(|&b| b == b'\n') {
            let mut raw_line: Vec<u8> = self.buf.drain(..=nl_idx).collect();
            if raw_line.last() == Some(&b'\n') {
                raw_line.pop();
            }
            if raw_line.last() == Some(&b'\r') {
                raw_line.pop();
            }
            let line = String::from_utf8_lossy(&raw_line);
            if line.is_empty() {
                if !self.data_lines.is_empty() {
                    let payload = self.data_lines.join("\n");
                    self.data_lines.clear();
                    if let Ok(ev) = serde_json::from_str::<ActivityEvent>(&payload) {
                        out.push(ev);
                    }
                }
            } else if let Some(rest) = line.strip_prefix("data:") {
                self.data_lines.push(rest.trim_start().to_owned());
            }
        }
        out
    }
}

fn print_pretty_json<T: serde::Serialize>(value: &T) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|err| format!("JSON serialization failed: {err}"))?;
    println!("{text}");
    Ok(())
}

fn ensure_human_idle(snap: &ActivitySnapshot, force: bool) -> Result<(), String> {
    if snap.human_active && !force {
        return Err(
            "human user is currently active; wait for human_active=false or pass --force"
                .to_owned(),
        );
    }
    Ok(())
}

fn resolve_element<'a>(
    tree: &'a UiTreeSnapshot,
    semantic_id: &str,
) -> Result<&'a UiElementRect, String> {
    let elem = tree
        .elements
        .iter()
        .find(|el| el.id == semantic_id)
        .ok_or_else(|| format!("semantic element '{semantic_id}' not found in /v1/ui-tree"))?;
    if !elem.visible {
        return Err(format!("semantic element '{semantic_id}' is not visible"));
    }
    if !elem.enabled {
        return Err(format!("semantic element '{semantic_id}' is disabled"));
    }
    Ok(elem)
}

fn rect_center(rect: [i32; 4]) -> [i32; 2] {
    [rect[0] + rect[2] / 2, rect[1] + rect[3] / 2]
}

fn ease_in_out_cubic(t: f64) -> f64 {
    let clamped = t.clamp(0.0, 1.0);
    if clamped < 0.5 {
        4.0 * clamped * clamped * clamped
    } else {
        1.0 - (-2.0 * clamped + 2.0).powi(3) / 2.0
    }
}

fn run_xdotool(args: &[&str]) -> Result<String, String> {
    let output = Command::new("xdotool")
        .args(args)
        .output()
        .map_err(|err| format!("failed to execute xdotool {args:?}: {err}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "xdotool {args:?} exited with {}: {}",
            output.status,
            stderr.trim()
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn current_mouse_pos() -> Option<[i32; 2]> {
    let out = run_xdotool(&["getmouselocation", "--shell"]).ok()?;
    let mut x = None;
    let mut y = None;
    for line in out.lines() {
        if let Some(v) = line.strip_prefix("X=") {
            x = v.trim().parse::<i32>().ok();
        } else if let Some(v) = line.strip_prefix("Y=") {
            y = v.trim().parse::<i32>().ok();
        }
    }
    Some([x?, y?])
}

async fn smooth_move_pointer(target: [i32; 2], steps: u32) -> Result<(), String> {
    let start = current_mouse_pos().unwrap_or(target);
    let total_steps = steps.max(1);
    for i in 1..=total_steps {
        let t = ease_in_out_cubic(f64::from(i) / f64::from(total_steps));
        let x = (f64::from(start[0]) + f64::from(target[0] - start[0]) * t).round() as i32;
        let y = (f64::from(start[1]) + f64::from(target[1] - start[1]) * t).round() as i32;
        let xs = x.to_string();
        let ys = y.to_string();
        run_xdotool(&["mousemove", &xs, &ys])?;
        tokio::time::sleep(Duration::from_millis(8)).await;
    }
    Ok(())
}

/// Resolves `(mouse_button, optional_x11_modifier)` for orbit or pan under `nav_preset`.
fn resolve_nav_drag_binding(
    nav_preset: &str,
    is_pan: bool,
) -> (&'static str, Option<&'static str>) {
    if is_pan {
        match nav_preset {
            "RightDrag" | "ShiftMiddleOrbit" => ("2", None),
            "ClassicCad" => ("2", Some("Control_L")),
            "AltLeftOrbit" => ("2", Some("Alt_L")),
            _ => ("2", Some("Shift_L")),
        }
    } else {
        match nav_preset {
            "RightDrag" => ("3", None),
            "ShiftMiddleOrbit" => ("2", Some("Shift_L")),
            "AltLeftOrbit" => ("1", Some("Alt_L")),
            _ => ("2", None),
        }
    }
}

async fn smooth_drag(
    origin: [i32; 2],
    dx: i32,
    dy: i32,
    steps: u32,
    button: &str,
    modifier: Option<&str>,
) -> Result<(), String> {
    smooth_move_pointer(origin, 10).await?;
    if let Some(mod_key) = modifier {
        run_xdotool(&["keydown", mod_key])?;
    }
    let mut button_down = false;
    let drag_res = async {
        run_xdotool(&["mousedown", button])?;
        button_down = true;
        let total_steps = steps.max(1);
        for i in 1..=total_steps {
            let t = ease_in_out_cubic(f64::from(i) / f64::from(total_steps));
            let x = (f64::from(origin[0]) + f64::from(dx) * t).round() as i32;
            let y = (f64::from(origin[1]) + f64::from(dy) * t).round() as i32;
            let xs = x.to_string();
            let ys = y.to_string();
            run_xdotool(&["mousemove", &xs, &ys])?;
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        Ok::<(), String>(())
    }
    .await;
    let up_res = if button_down {
        run_xdotool(&["mouseup", button]).map(|_| ())
    } else {
        Ok(())
    };
    if let Some(mod_key) = modifier {
        let _ = run_xdotool(&["keyup", mod_key]);
    }
    drag_res.and(up_res)
}

fn cmd_screenshot(path: &Path) -> Result<(), String> {
    let output = Command::new("cap")
        .args(["screenshot", "--screen", "0", "--path"])
        .arg(path)
        .arg("--json")
        .output()
        .map_err(|err| format!("failed to execute cap screenshot: {err}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "cap screenshot exited with {}: {}",
            output.status,
            stderr.trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        print_pretty_json(&json!({
            "ok": true,
            "action": "screenshot",
            "path": path,
        }))
    } else {
        println!("{trimmed}");
        Ok(())
    }
}

async fn cmd_watch(client: &CuClient, since: Option<u64>) -> Result<(), String> {
    let mut resp = client.open_events_stream(since).await?;
    let mut parser = SseBuffer::default();
    let mut stdout = std::io::stdout();
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                return Ok(());
            }
            chunk = resp.chunk() => {
                match chunk {
                    Ok(Some(bytes)) => {
                        for ev in parser.push_bytes(&bytes) {
                            let line = serde_json::to_string(&ev)
                                .map_err(|err| format!("failed to serialize event: {err}"))?;
                            writeln!(stdout, "{line}")
                                .map_err(|err| format!("stdout write failed: {err}"))?;
                            let _ = stdout.flush();
                        }
                    }
                    Ok(None) => return Ok(()),
                    Err(err) => return Err(format!("SSE stream read failed: {err}")),
                }
            }
        }
    }
}

async fn cmd_wait_idle(
    client: &CuClient,
    timeout_s: u64,
    require_responded: bool,
    since: Option<u64>,
) -> Result<(), String> {
    let deadline = Instant::now() + Duration::from_secs(timeout_s);
    let initial = client.activity().await?;
    if !require_responded && !initial.ai_active && !initial.human_active {
        let state = client.state().await?;
        return print_pretty_json(&json!({ "activity": initial, "state": state }));
    }

    let mut seen_responded = false;
    let start_seq = since.unwrap_or(initial.last_seq);
    let mut resp = client.open_events_stream(Some(start_seq)).await?;
    let mut parser = SseBuffer::default();
    let mut poll_interval = tokio::time::interval(Duration::from_millis(400));

    loop {
        let now = Instant::now();
        if now >= deadline {
            return Err(format!("timed out after {timeout_s}s waiting for idle"));
        }
        let remaining = deadline.saturating_duration_since(now);

        tokio::select! {
            _ = tokio::time::sleep(remaining) => {
                return Err(format!("timed out after {timeout_s}s waiting for idle"));
            }
            _ = poll_interval.tick() => {
                let snap = client.activity().await?;
                if (!require_responded || seen_responded) && !snap.ai_active && !snap.human_active {
                    let state = client.state().await?;
                    return print_pretty_json(&json!({ "activity": snap, "state": state }));
                }
            }
            chunk = resp.chunk() => {
                match chunk {
                    Ok(Some(bytes)) => {
                        for ev in parser.push_bytes(&bytes) {
                            if matches!(ev.phase, ActivityPhase::Responded { .. }) {
                                seen_responded = true;
                            }
                        }
                        let snap = client.activity().await?;
                        if (!require_responded || seen_responded)
                            && !snap.ai_active
                            && !snap.human_active
                        {
                            let state = client.state().await?;
                            return print_pretty_json(&json!({ "activity": snap, "state": state }));
                        }
                    }
                    Ok(None) => {
                        let snap = client.activity().await?;
                        if (!require_responded || seen_responded)
                            && !snap.ai_active
                            && !snap.human_active
                        {
                            let state = client.state().await?;
                            return print_pretty_json(&json!({ "activity": snap, "state": state }));
                        }
                        return Err("SSE stream closed before studio became idle".to_owned());
                    }
                    Err(err) => return Err(format!("SSE stream read failed: {err}")),
                }
            }
        }
    }
}

async fn run() -> Result<(), String> {
    let cli = Cli::parse();
    let manifest_path = cli.manifest.unwrap_or_else(latest_manifest_path);

    match cli.command {
        Commands::Screenshot { path } => cmd_screenshot(&path),
        Commands::Activity => {
            let client = CuClient::from_manifest_path(&manifest_path)?;
            let snap = client.activity().await?;
            print_pretty_json(&snap)
        }
        Commands::Watch { since } => {
            let client = CuClient::from_manifest_path(&manifest_path)?;
            cmd_watch(&client, since).await
        }
        Commands::WaitIdle {
            timeout_s,
            require_responded,
            since,
        } => {
            let client = CuClient::from_manifest_path(&manifest_path)?;
            cmd_wait_idle(&client, timeout_s, require_responded, since).await
        }
        Commands::UiTree => {
            let client = CuClient::from_manifest_path(&manifest_path)?;
            let tree = client.ui_tree().await?;
            print_pretty_json(&tree)
        }
        Commands::State => {
            let client = CuClient::from_manifest_path(&manifest_path)?;
            let state = client.state().await?;
            print_pretty_json(&state)
        }
        Commands::Click { semantic_id, force } => {
            let client = CuClient::from_manifest_path(&manifest_path)?;
            let snap = client.activity().await?;
            ensure_human_idle(&snap, force)?;
            let tree = client.ui_tree().await?;
            let elem = resolve_element(&tree, &semantic_id)?;
            let pt = rect_center(elem.rect_physical);
            smooth_move_pointer(pt, 14).await?;
            run_xdotool(&["click", "1"])?;
            print_pretty_json(&json!({
                "ok": true,
                "action": "click",
                "target_id": semantic_id,
                "point": pt,
            }))
        }
        Commands::Type {
            semantic_id,
            text,
            submit,
            force,
        } => {
            let client = CuClient::from_manifest_path(&manifest_path)?;
            let snap = client.activity().await?;
            ensure_human_idle(&snap, force)?;
            let tree = client.ui_tree().await?;
            let elem = resolve_element(&tree, &semantic_id)?;
            let pt = rect_center(elem.rect_physical);
            smooth_move_pointer(pt, 14).await?;
            run_xdotool(&["click", "1"])?;
            tokio::time::sleep(Duration::from_millis(60)).await;
            let before_seq = client.activity().await?.last_seq;
            run_xdotool(&["type", "--delay", "18", "--clearmodifiers", "--", &text])?;
            if submit {
                tokio::time::sleep(Duration::from_millis(40)).await;
                run_xdotool(&["key", "Return"])?;
            }
            print_pretty_json(&json!({
                "ok": true,
                "action": "type",
                "target_id": semantic_id,
                "point": pt,
                "submitted": submit,
                "before_seq": before_seq,
            }))
        }
        Commands::Orbit {
            dx,
            dy,
            steps,
            force,
        } => {
            let client = CuClient::from_manifest_path(&manifest_path)?;
            let snap = client.activity().await?;
            ensure_human_idle(&snap, force)?;
            let state = client.state().await?;
            let tree = client.ui_tree().await?;
            let (button, modifier) = resolve_nav_drag_binding(&state.nav_preset, false);
            smooth_drag(tree.safe_open_center, dx, dy, steps, button, modifier).await?;
            print_pretty_json(&json!({
                "ok": true,
                "action": "orbit",
                "nav_preset": state.nav_preset,
                "origin": tree.safe_open_center,
                "dx": dx,
                "dy": dy,
                "steps": steps,
            }))
        }
        Commands::Pan {
            dx,
            dy,
            steps,
            force,
        } => {
            let client = CuClient::from_manifest_path(&manifest_path)?;
            let snap = client.activity().await?;
            ensure_human_idle(&snap, force)?;
            let state = client.state().await?;
            let tree = client.ui_tree().await?;
            let (button, modifier) = resolve_nav_drag_binding(&state.nav_preset, true);
            smooth_drag(tree.safe_open_center, dx, dy, steps, button, modifier).await?;
            print_pretty_json(&json!({
                "ok": true,
                "action": "pan",
                "nav_preset": state.nav_preset,
                "origin": tree.safe_open_center,
                "dx": dx,
                "dy": dy,
                "steps": steps,
            }))
        }
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("calibr-cu error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_loopback_url_accepts_loopback_and_rejects_remote() {
        assert!(validate_loopback_url("http://127.0.0.1:41234").is_ok());
        assert!(validate_loopback_url("http://localhost:8080").is_ok());
        assert!(validate_loopback_url("http://[::1]:8080").is_ok());

        assert!(validate_loopback_url("http://192.168.1.10:8080").is_err());
        assert!(validate_loopback_url("http://evil.example.com:8080").is_err());
        assert!(validate_loopback_url("http://127.0.0.1.evil.com:8080").is_err());
        assert!(validate_loopback_url("http://user:pass@127.0.0.1:8080").is_err());
        assert!(validate_loopback_url("file:///etc/passwd").is_err());
    }

    #[test]
    fn sse_buffer_handles_multibyte_utf8_split_across_chunks() {
        let mut buf = SseBuffer::default();
        // Multi-byte UTF-8: '°' (0xC2 0xB0) and '—' (0xE2 0x80 0x94)
        let payload = concat!(
            "data: {\"seq\":7,\"ts_ms\":1000,\"actor\":\"assistant\",",
            "\"phase\":{\"kind\":\"thinking\",\"step\":\"45° — bevel\",\"elapsed_s\":1}}\n\n"
        );
        let bytes = payload.as_bytes();
        let split_at = bytes.iter().position(|&b| b == 0xC2).unwrap_or(10) + 1;
        assert!(buf.push_bytes(&bytes[..split_at]).is_empty());
        let events = buf.push_bytes(&bytes[split_at..]);
        assert_eq!(events.len(), 1);
        assert_eq!(
            events[0].phase,
            ActivityPhase::Thinking {
                step: "45° — bevel".to_owned(),
                elapsed_s: 1,
            }
        );
    }
}
