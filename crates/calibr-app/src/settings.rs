//! Persistent user settings, LLM provider profiles, popup geometry, and secure disk I/O.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use calibr::view::{NavPreset, ThemeMode};
use calibr_axp::{LlmConfig, LlmProviderPreset, RedactedSecret};
use serde::{Deserialize, Serialize};

use crate::vault;

/// Current persisted settings schema version.
pub const SETTINGS_SCHEMA_VERSION: u32 = 1;

/// Minimum allowed context window token budget for an LLM profile.
pub const MIN_CONTEXT_WINDOW_TOKENS: usize = 4_096;

/// Default context window size in tokens for local Ollama and Blazr profiles.
const DEFAULT_LOCAL_CONTEXT_WINDOW_TOKENS: usize = 8_192;

/// Default compaction context budget in tokens for Ollama Cloud and Custom profiles (128k).
const DEFAULT_CLOUD_CONTEXT_WINDOW_TOKENS: usize = 128_000;

/// Default context window size in tokens for OpenAI profiles.
const DEFAULT_OPENAI_CONTEXT_WINDOW_TOKENS: usize = 128_000;

/// Default maximum tool-calling rounds for seeded LLM profiles.
const DEFAULT_MAX_TOOL_ROUNDS: usize = 8;

/// Default sampling temperature for seeded LLM profiles.
const DEFAULT_TEMPERATURE: f32 = 0.2;

/// Minimum floating copilot popup width in logical pixels.
const POPUP_MIN_WIDTH: f32 = 300.0;

/// Maximum floating copilot popup width in logical pixels.
const POPUP_MAX_WIDTH: f32 = 640.0;

/// Minimum floating copilot popup height in logical pixels.
const POPUP_MIN_HEIGHT: f32 = 360.0;

/// Maximum floating copilot popup height in logical pixels.
const POPUP_MAX_HEIGHT: f32 = 760.0;

/// Viewport edge margin applied when clamping floating popup coordinates.
const POPUP_VIEWPORT_MARGIN: f32 = 8.0;

/// Default initial main Studio window width in logical pixels.
pub const MAIN_WINDOW_DEFAULT_WIDTH: u32 = 1440;

/// Default initial main Studio window height in logical pixels.
pub const MAIN_WINDOW_DEFAULT_HEIGHT: u32 = 900;

/// Minimum main Studio window width in logical pixels.
pub const MAIN_WINDOW_MIN_WIDTH: u32 = 1024;

/// Minimum main Studio window height in logical pixels.
pub const MAIN_WINDOW_MIN_HEIGHT: u32 = 640;

/// Minimum detached Assistant window width in logical pixels.
pub const ASSISTANT_WINDOW_MIN_WIDTH: u32 = 320;

/// Minimum detached Assistant window height in logical pixels.
pub const ASSISTANT_WINDOW_MIN_HEIGHT: u32 = 480;

/// Supported Studio UI interface size zoom presets in percent.
pub const UI_ZOOM_PRESETS: [u16; 4] = [90, 100, 110, 125];

/// Default Studio UI interface size zoom percentage (`100%`).
pub const DEFAULT_UI_ZOOM_PERCENT: u16 = 100;

/// Snaps an arbitrary UI zoom percentage to the nearest supported preset in [`UI_ZOOM_PRESETS`].
#[must_use]
pub const fn normalize_ui_zoom_percent(percent: u16) -> u16 {
    if percent <= 95 {
        90
    } else if percent <= 105 {
        100
    } else if percent <= 117 {
        110
    } else {
        125
    }
}

/// Advances `current` to the next supported preset in [`UI_ZOOM_PRESETS`] (`90 -> 100 -> 110 -> 125 -> 90`).
#[must_use]
pub const fn next_ui_zoom_percent(current: u16) -> u16 {
    match normalize_ui_zoom_percent(current) {
        90 => 100,
        100 => 110,
        110 => 125,
        _ => 90,
    }
}

/// Returns the root CSS `html { font-size: ...; }` rule corresponding to `percent`.
#[must_use]
pub fn ui_zoom_root_font_size_css(percent: u16) -> String {
    let size = match normalize_ui_zoom_percent(percent) {
        90 => "9px",
        100 => "10px",
        110 => "11px",
        _ => "12.5px",
    };
    format!("html {{ font-size: {size}; }}")
}

/// Returns the OS-native path to Calibr's persisted `settings.json` file.
///
/// - Linux: `$XDG_CONFIG_HOME/calibr/settings.json`, fallback `$HOME/.config/calibr/settings.json`.
/// - macOS: `$HOME/Library/Application Support/calibr/settings.json`.
/// - Windows: `%LOCALAPPDATA%\calibr\settings.json`, fallback `%APPDATA%\calibr\settings.json`.
///
/// Never resolves to a path inside the repository workspace.
pub fn settings_file_path() -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = non_empty_env_path("HOME") {
            return home
                .join("Library")
                .join("Application Support")
                .join("calibr")
                .join("settings.json");
        }
        std::env::temp_dir().join("calibr").join("settings.json")
    }

    #[cfg(target_os = "windows")]
    {
        if let Some(local_app_data) = non_empty_env_path("LOCALAPPDATA") {
            return local_app_data.join("calibr").join("settings.json");
        }
        if let Some(app_data) = non_empty_env_path("APPDATA") {
            return app_data.join("calibr").join("settings.json");
        }
        if let Some(profile) = non_empty_env_path("USERPROFILE") {
            return profile
                .join("AppData")
                .join("Local")
                .join("calibr")
                .join("settings.json");
        }
        std::env::temp_dir().join("calibr").join("settings.json")
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        if let Some(xdg) = non_empty_env_path("XDG_CONFIG_HOME") {
            return xdg.join("calibr").join("settings.json");
        }
        if let Some(home) = non_empty_env_path("HOME") {
            return home.join(".config").join("calibr").join("settings.json");
        }
        std::env::temp_dir().join("calibr").join("settings.json")
    }
}

/// Returns the OS-native path to the persisted `rkyv` Assistant session archive
/// (`~/.config/calibr/sessions/default.rkyv` on Linux).
pub fn default_session_rkyv_path() -> PathBuf {
    let settings_path = settings_file_path();
    if let Some(parent) = settings_path.parent() {
        return parent.join("sessions").join("default.rkyv");
    }
    std::env::temp_dir()
        .join("calibr")
        .join("sessions")
        .join("default.rkyv")
}

fn non_empty_env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key).and_then(|val| {
        if val.is_empty() {
            None
        } else {
            Some(PathBuf::from(val))
        }
    })
}

fn non_empty_trimmed(value: Option<String>) -> Option<String> {
    value.and_then(|raw| {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        }
    })
}

/// Persisted geometry and open state of the floating copilot popup.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PopupGeometry {
    /// Horizontal offset from the viewport left edge in logical pixels (used when undocked).
    pub x: f32,
    /// Vertical offset from the viewport top edge in logical pixels.
    pub y: f32,
    /// Popup width in logical pixels.
    pub width: f32,
    /// Popup height in logical pixels.
    pub height: f32,
    /// Whether the floating popup is open.
    pub open: bool,
    /// Whether the popup stays anchored flush to the right viewport edge (`right: 12px`).
    #[serde(default = "default_true")]
    pub docked_right: bool,
}

impl Default for PopupGeometry {
    fn default() -> Self {
        Self {
            x: 840.0,
            y: 48.0,
            width: 410.0,
            height: 680.0,
            open: false,
            docked_right: true,
        }
    }
}

impl PopupGeometry {
    /// Clamps popup dimensions to allowed bounds and keeps `(x, y)` inside the viewport margin.
    pub fn clamp_to_viewport(&mut self, vp_w: f32, vp_h: f32) {
        let defaults = Self::default();
        let width = if self.width.is_finite() {
            self.width
        } else {
            defaults.width
        };
        let height = if self.height.is_finite() {
            self.height
        } else {
            defaults.height
        };
        self.width = width.clamp(POPUP_MIN_WIDTH, POPUP_MAX_WIDTH);
        self.height = height.clamp(POPUP_MIN_HEIGHT, POPUP_MAX_HEIGHT);

        let safe_vp_w = if vp_w.is_finite() { vp_w } else { 0.0 };
        let safe_vp_h = if vp_h.is_finite() { vp_h } else { 0.0 };
        let max_x = (safe_vp_w - self.width - POPUP_VIEWPORT_MARGIN).max(POPUP_VIEWPORT_MARGIN);
        let max_y = (safe_vp_h - self.height - POPUP_VIEWPORT_MARGIN).max(POPUP_VIEWPORT_MARGIN);

        let x = if self.x.is_finite() {
            self.x
        } else {
            POPUP_VIEWPORT_MARGIN
        };
        let y = if self.y.is_finite() {
            self.y
        } else {
            POPUP_VIEWPORT_MARGIN
        };
        self.x = x.clamp(POPUP_VIEWPORT_MARGIN, max_x);
        self.y = y.clamp(POPUP_VIEWPORT_MARGIN, max_y);
    }
}

/// Named BYOK OpenAI-compatible LLM provider profile stored in [`UserSettings`].
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmProfile {
    /// Stable profile identifier key (for example `"ollama_cloud"`).
    pub id: String,
    /// Human-readable display label shown in the UI.
    pub label: String,
    /// Provider preset governing default endpoints and env-var scoping.
    pub preset: LlmProviderPreset,
    /// OpenAI-compatible API base URL (without `/chat/completions`).
    pub base_url: String,
    /// Stored bearer API key (empty when unset or sourced from environment variables).
    #[serde(default)]
    pub api_key: String,
    /// Model identifier sent in chat completion requests.
    pub model: String,
    /// Sampling temperature passed to `/chat/completions`.
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    /// Maximum number of AXP meta-tool rounds per turn.
    #[serde(default = "default_max_tool_rounds")]
    pub max_tool_rounds: usize,
    /// Maximum model context window budget in tokens (clamped to `>= 4096`).
    #[serde(default = "default_context_window_tokens")]
    pub context_window_tokens: usize,
}

impl fmt::Debug for LlmProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LlmProfile")
            .field("id", &self.id)
            .field("label", &self.label)
            .field("preset", &self.preset)
            .field("base_url", &self.base_url)
            .field("api_key", &"[REDACTED]")
            .field("model", &self.model)
            .field("temperature", &self.temperature)
            .field("max_tool_rounds", &self.max_tool_rounds)
            .field("context_window_tokens", &self.context_window_tokens)
            .finish()
    }
}

/// Persisted main Studio window geometry (physical outer position, logical inner size).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowGeometry {
    /// Horizontal outer window position in physical virtual-desktop pixels
    /// (matching `winit::Window::outer_position()` / `Position::Physical`; `None` on platforms like Wayland).
    #[serde(default)]
    pub x: Option<i32>,
    /// Vertical outer window position in physical virtual-desktop pixels
    /// (matching `winit::Window::outer_position()` / `Position::Physical`; `None` on platforms like Wayland).
    #[serde(default)]
    pub y: Option<i32>,
    /// Inner surface width in logical pixels (`Size::Logical`).
    pub width: u32,
    /// Inner surface height in logical pixels (`Size::Logical`).
    pub height: u32,
    /// Whether the window was maximized.
    #[serde(default)]
    pub maximized: bool,
}

/// Physical virtual-desktop bounding rectangle and DPI scale of a connected display monitor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MonitorRect {
    /// Monitor left origin in physical virtual-desktop pixels.
    pub x: i32,
    /// Monitor top origin in physical virtual-desktop pixels.
    pub y: i32,
    /// Monitor width in physical pixels.
    pub width: u32,
    /// Monitor height in physical pixels.
    pub height: u32,
    /// Monitor HiDPI scale factor (`>= 1.0`, sanitized to `1.0` if non-finite or `<= 0.0`).
    pub scale_factor: f64,
}

impl MonitorRect {
    /// Returns a finite, strictly positive DPI scale factor, falling back to `1.0`.
    #[must_use]
    pub fn sanitized_scale(self) -> f64 {
        if self.scale_factor.is_finite() && self.scale_factor > 0.0 {
            self.scale_factor
        } else {
            1.0
        }
    }

    /// Returns the monitor width converted to logical pixels (`>= 1`).
    #[must_use]
    pub fn logical_width(self) -> u32 {
        (f64::from(self.width) / self.sanitized_scale())
            .round()
            .max(1.0) as u32
    }

    /// Returns the monitor height converted to logical pixels (`>= 1`).
    #[must_use]
    pub fn logical_height(self) -> u32 {
        (f64::from(self.height) / self.sanitized_scale())
            .round()
            .max(1.0) as u32
    }

    /// Converts a logical `(logical_w, logical_h)` size into physical pixels on this monitor.
    #[must_use]
    pub fn physical_size_for_logical(self, logical_w: u32, logical_h: u32) -> (u32, u32) {
        let scale = self.sanitized_scale();
        (
            (f64::from(logical_w) * scale).round().max(1.0) as u32,
            (f64::from(logical_h) * scale).round().max(1.0) as u32,
        )
    }
}

/// Computes the initial main Studio window geometry for the given `monitor`.
pub fn compute_initial_window_geometry(monitor: Option<MonitorRect>) -> WindowGeometry {
    let Some(m) = monitor else {
        return WindowGeometry {
            x: None,
            y: None,
            width: MAIN_WINDOW_DEFAULT_WIDTH,
            height: MAIN_WINDOW_DEFAULT_HEIGHT,
            maximized: false,
        };
    };
    let logical_w = m.logical_width();
    let logical_h = m.logical_height();
    let w = ((f64::from(logical_w) * 0.85).round() as u32)
        .clamp(
            MAIN_WINDOW_MIN_WIDTH.min(logical_w),
            MAIN_WINDOW_DEFAULT_WIDTH,
        )
        .min(logical_w);
    let h = ((f64::from(logical_h) * 0.85).round() as u32)
        .clamp(
            MAIN_WINDOW_MIN_HEIGHT.min(logical_h),
            MAIN_WINDOW_DEFAULT_HEIGHT,
        )
        .min(logical_h);
    let (phys_w, phys_h) = m.physical_size_for_logical(w, h);
    let x =
        m.x.saturating_add((m.width.saturating_sub(phys_w) / 2) as i32);
    let y =
        m.y.saturating_add((m.height.saturating_sub(phys_h) / 2) as i32);
    let maximized = logical_w < 1280 || logical_h < 800;
    WindowGeometry {
        x: Some(x),
        y: Some(y),
        width: w,
        height: h,
        maximized,
    }
}

fn overlap_area_with_monitor(geom: WindowGeometry, m: MonitorRect) -> Option<i64> {
    if geom.width == 0 || geom.height == 0 {
        return None;
    }
    let (Some(wx), Some(wy)) = (geom.x, geom.y) else {
        return None;
    };
    let scale = m.sanitized_scale();
    let (phys_w, phys_h) = m.physical_size_for_logical(geom.width, geom.height);
    let wx0 = i64::from(wx);
    let wy0 = i64::from(wy);
    let wx1 = wx0 + i64::from(phys_w);
    let wy1 = wy0 + i64::from(phys_h);
    let mx0 = i64::from(m.x);
    let my0 = i64::from(m.y);
    let mx1 = mx0 + i64::from(m.width);
    let my1 = my0 + i64::from(m.height);
    let overlap_w = wx1.min(mx1) - wx0.max(mx0);
    let overlap_h = wy1.min(my1) - wy0.max(my0);
    let min_w = (100.0 * scale).round() as i64;
    let min_h = (50.0 * scale).round() as i64;
    if overlap_w >= min_w && overlap_h >= min_h {
        Some(overlap_w.saturating_mul(overlap_h))
    } else {
        None
    }
}

/// Returns `true` when `geom` overlaps at least one monitor in `monitors` by at least
/// `100` logical pixels wide and `50` logical pixels tall (scaled to each monitor's DPI),
/// or when position is omitted or `monitors` is empty.
pub fn window_overlaps_any_monitor(geom: WindowGeometry, monitors: &[MonitorRect]) -> bool {
    if geom.width == 0 || geom.height == 0 {
        return false;
    }
    if geom.x.is_none() || geom.y.is_none() || monitors.is_empty() {
        return true;
    }
    monitors
        .iter()
        .any(|&m| overlap_area_with_monitor(geom, m).is_some())
}

fn clamp_size_to_monitor(width: u32, height: u32, m: MonitorRect) -> (u32, u32) {
    let logical_w = m.logical_width();
    let logical_h = m.logical_height();
    (
        width.clamp(MAIN_WINDOW_MIN_WIDTH.min(logical_w), logical_w),
        height.clamp(MAIN_WINDOW_MIN_HEIGHT.min(logical_h), logical_h),
    )
}

/// Resolves the startup main Studio window geometry from optional persisted `saved` geometry
/// and the currently connected `monitors` / `active_monitor`.
pub fn resolve_startup_window_geometry(
    saved: Option<WindowGeometry>,
    monitors: &[MonitorRect],
    active_monitor: Option<MonitorRect>,
) -> WindowGeometry {
    let fallback_monitor = active_monitor.or_else(|| monitors.first().copied());
    let Some(saved) = saved else {
        return compute_initial_window_geometry(fallback_monitor);
    };
    let width = saved.width.max(MAIN_WINDOW_MIN_WIDTH);
    let height = saved.height.max(MAIN_WINDOW_MIN_HEIGHT);
    if let (Some(wx), Some(wy)) = (saved.x, saved.y)
        && !monitors.is_empty()
    {
        let candidate = WindowGeometry {
            width,
            height,
            ..saved
        };
        let best = monitors
            .iter()
            .copied()
            .filter_map(|m| overlap_area_with_monitor(candidate, m).map(|area| (area, m)))
            .max_by_key(|(area, _)| *area)
            .map(|(_, m)| m);
        if let Some(m) = best {
            let (clamped_w, clamped_h) = clamp_size_to_monitor(width, height, m);
            let (phys_w, phys_h) = m.physical_size_for_logical(clamped_w, clamped_h);
            let max_x = m
                .x
                .saturating_add(i32::try_from(m.width.saturating_sub(phys_w)).unwrap_or(i32::MAX));
            let max_y = m
                .y
                .saturating_add(i32::try_from(m.height.saturating_sub(phys_h)).unwrap_or(i32::MAX));
            return WindowGeometry {
                x: Some(wx.clamp(m.x, max_x)),
                y: Some(wy.clamp(m.y, max_y)),
                width: clamped_w,
                height: clamped_h,
                maximized: saved.maximized,
            };
        }
        return compute_initial_window_geometry(fallback_monitor);
    }
    let (clamped_w, clamped_h) = match fallback_monitor {
        Some(m) => clamp_size_to_monitor(width, height, m),
        None => (width, height),
    };
    WindowGeometry {
        x: None,
        y: None,
        width: clamped_w,
        height: clamped_h,
        maximized: saved.maximized,
    }
}

/// Updates persisted [`WindowGeometry`] from live window position, size, and state flags.
///
/// Minimized or zero-sized states leave `prev` unchanged; maximized states preserve `prev`'s
/// normal unmaximized bounds while setting `maximized: true`.
pub fn update_window_geometry_from_state(
    prev: Option<WindowGeometry>,
    pos: Option<(i32, i32)>,
    size: (u32, u32),
    maximized: bool,
    minimized: bool,
) -> Option<WindowGeometry> {
    if minimized || size.0 == 0 || size.1 == 0 {
        return prev;
    }
    if maximized && let Some(p) = prev {
        return Some(WindowGeometry {
            maximized: true,
            ..p
        });
    }
    Some(WindowGeometry {
        x: pos.map(|p| p.0),
        y: pos.map(|p| p.1),
        width: size.0.max(MAIN_WINDOW_MIN_WIDTH),
        height: size.1.max(MAIN_WINDOW_MIN_HEIGHT),
        maximized,
    })
}

/// User-selectable Studio workbench and 3D viewport theme preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThemePreference {
    /// Follow the host operating system appearance (default).
    #[default]
    System,
    /// Force the light workbench and 3D viewport theme.
    Light,
    /// Force the dark workbench and 3D viewport theme.
    Dark,
}

impl ThemePreference {
    /// Human-readable label shown in Settings controls.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::System => "System",
            Self::Light => "Light",
            Self::Dark => "Dark",
        }
    }

    /// Resolves this preference against an optional OS `system_theme`,
    /// falling back deterministically to [`ThemeMode::Dark`] when headless.
    #[must_use]
    pub const fn resolve(self, system_theme: Option<ThemeMode>) -> ThemeMode {
        match self {
            Self::System => match system_theme {
                Some(mode) => mode,
                None => ThemeMode::Dark,
            },
            Self::Light => ThemeMode::Light,
            Self::Dark => ThemeMode::Dark,
        }
    }
}

/// Reads a lightweight OS theme hint from environment variables when available,
/// returning `None` in headless sessions so callers fall back deterministically.
#[must_use]
pub fn detect_os_theme_hint() -> Option<ThemeMode> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Ok(gtk) = std::env::var("GTK_THEME") {
            let trimmed = gtk.trim();
            if !trimmed.is_empty() {
                return Some(if trimmed.to_ascii_lowercase().contains("dark") {
                    ThemeMode::Dark
                } else {
                    ThemeMode::Light
                });
            }
        }
    }
    None
}

/// General Calibr Studio UI preferences and recent history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct StudioPreferences {
    /// Selected workbench and viewport theme preference (`system`, `light`, or `dark`).
    pub theme: ThemePreference,
    /// Preferred 3D viewport navigation preset identifier.
    pub nav_preset: String,
    /// Preferred default display unit label (for example `"mm"`).
    pub default_unit: String,
    /// Recently opened document file paths.
    pub recent_files: Vec<String>,
    /// Recent copilot prompt entries.
    pub prompt_history: Vec<String>,
    /// Persisted main Studio window geometry (physical outer position, logical inner size).
    pub window: Option<WindowGeometry>,
    /// Persisted Studio UI interface size percentage (`90`, `100`, `110`, or `125`).
    pub ui_zoom_percent: u16,
    /// Inverts scroll-wheel zoom direction when `true` (default `false`: scroll up zooms in).
    pub invert_scroll_zoom: bool,
}

#[derive(Deserialize)]
struct StudioPreferencesSerde {
    #[serde(default)]
    theme: Option<ThemePreference>,
    #[serde(default)]
    dark_theme: Option<bool>,
    #[serde(default = "default_nav_preset")]
    nav_preset: String,
    #[serde(default = "default_unit")]
    default_unit: String,
    #[serde(default)]
    recent_files: Vec<String>,
    #[serde(default)]
    prompt_history: Vec<String>,
    #[serde(default)]
    window: Option<WindowGeometry>,
    #[serde(default = "default_ui_zoom_percent")]
    ui_zoom_percent: u16,
    #[serde(default)]
    invert_scroll_zoom: bool,
}

impl<'de> Deserialize<'de> for StudioPreferences {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = StudioPreferencesSerde::deserialize(deserializer)?;
        let theme = match (raw.theme, raw.dark_theme) {
            (Some(pref), _) => pref,
            (None, Some(false)) => ThemePreference::Light,
            (None, Some(true)) => ThemePreference::Dark,
            (None, None) => ThemePreference::System,
        };
        Ok(Self {
            theme,
            nav_preset: raw.nav_preset,
            default_unit: raw.default_unit,
            recent_files: raw.recent_files,
            prompt_history: raw.prompt_history,
            window: raw.window,
            ui_zoom_percent: raw.ui_zoom_percent,
            invert_scroll_zoom: raw.invert_scroll_zoom,
        })
    }
}

impl Default for StudioPreferences {
    fn default() -> Self {
        Self {
            theme: ThemePreference::System,
            nav_preset: default_nav_preset(),
            default_unit: default_unit(),
            recent_files: Vec::new(),
            prompt_history: Vec::new(),
            window: None,
            ui_zoom_percent: default_ui_zoom_percent(),
            invert_scroll_zoom: false,
        }
    }
}

/// Top-level persisted Calibr user settings stored in `settings.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UserSettings {
    /// Settings schema version for forward-compatible migrations.
    #[serde(default = "default_settings_version")]
    pub version: u32,
    /// Identifier of the active [`LlmProfile`] in [`Self::profiles`].
    #[serde(default = "default_active_profile_id")]
    pub active_profile_id: String,
    /// Seeded and user-edited LLM provider profiles keyed by profile id.
    #[serde(default = "default_profiles")]
    pub profiles: BTreeMap<String, LlmProfile>,
    /// Persisted floating copilot popup geometry and open state.
    #[serde(default)]
    pub copilot_popup: PopupGeometry,
    /// General Studio UI preferences and history.
    #[serde(default)]
    pub studio: StudioPreferences,
    /// Whether the Assistant is permitted to adjust the 3D viewport camera via `calibr.view.camera`.
    #[serde(default = "default_true")]
    pub allow_assistant_camera_control: bool,
}

impl Default for UserSettings {
    fn default() -> Self {
        Self {
            version: default_settings_version(),
            active_profile_id: default_active_profile_id(),
            profiles: default_profiles(),
            copilot_popup: PopupGeometry::default(),
            studio: StudioPreferences::default(),
            allow_assistant_camera_control: default_true(),
        }
    }
}

impl UserSettings {
    /// Resolves the active [`LlmConfig`] using process environment variables as a non-mutating
    /// fallback when the active profile has an empty `api_key`.
    ///
    /// Returns `(config, key_from_env)` where `key_from_env` is `true` only when the API key was
    /// resolved from an environment variable.
    pub fn effective_llm_config(&self) -> (LlmConfig, bool) {
        self.effective_llm_config_with_env(|key| std::env::var(key).ok())
    }

    /// Resolves the active [`LlmConfig`] using `lookup` for environment variable queries.
    ///
    /// Resolution order when the active profile's stored `api_key` is empty:
    /// 1. `CALIBR_LLM_API_KEY`
    /// 2. `OLLAMA_API_KEY` only when `preset == LlmProviderPreset::OllamaCloud`
    /// 3. `OPENAI_API_KEY` only when `preset == LlmProviderPreset::OpenAi`
    pub fn effective_llm_config_with_env<F>(&self, mut lookup: F) -> (LlmConfig, bool)
    where
        F: FnMut(&str) -> Option<String>,
    {
        let fallback_profile;
        let profile = match self
            .profiles
            .get(&self.active_profile_id)
            .or_else(|| self.profiles.values().next())
        {
            Some(found) => found,
            None => {
                fallback_profile = seed_profile(
                    "ollama_local",
                    "Ollama Local",
                    LlmProviderPreset::OllamaLocal,
                    "http://localhost:11434/v1",
                    "qwen2.5-coder:14b",
                );
                &fallback_profile
            }
        };

        let stored_key = profile.api_key.trim();
        let (api_key, key_from_env) = if !stored_key.is_empty() {
            (Some(stored_key.to_owned()), false)
        } else {
            let env_key =
                non_empty_trimmed(lookup("CALIBR_LLM_API_KEY")).or_else(|| match profile.preset {
                    LlmProviderPreset::OllamaCloud => non_empty_trimmed(lookup("OLLAMA_API_KEY")),
                    LlmProviderPreset::OpenAi => non_empty_trimmed(lookup("OPENAI_API_KEY")),
                    LlmProviderPreset::OllamaLocal
                    | LlmProviderPreset::BlazrLocal
                    | LlmProviderPreset::Custom => None,
                });
            let from_env = env_key.is_some();
            (env_key, from_env)
        };

        let config = LlmConfig {
            preset: profile.preset,
            base_url: profile.base_url.clone(),
            api_key: api_key.map(RedactedSecret::new),
            model: profile.model.clone(),
            max_tool_rounds: profile.max_tool_rounds,
            temperature: profile.temperature,
            context_limit_tokens: profile.context_window_tokens.max(MIN_CONTEXT_WINDOW_TOKENS),
            allow_camera_control: self.allow_assistant_camera_control,
            api_key_from_env: key_from_env,
        };
        (config, key_from_env)
    }

    /// Atomically writes scrubbed settings JSON to `path` (`0o700` parent directory, `0o600` file
    /// on Unix) and stores all non-empty API keys in the sibling encrypted `vault.rkyv`.
    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            create_private_dir_all(parent)?;
        }

        let mut vault_keys = BTreeMap::new();
        let mut scrubbed = self.clone();
        for (id, profile) in &mut scrubbed.profiles {
            let trimmed = profile.api_key.trim();
            if !trimmed.is_empty() {
                vault_keys.insert(id.clone(), trimmed.to_owned());
            }
            profile.api_key.clear();
            profile.context_window_tokens =
                profile.context_window_tokens.max(MIN_CONTEXT_WINDOW_TOKENS);
        }

        let vault_path = vault::vault_path_for_settings(path);
        vault::save_vault_keys(&vault_path, &vault_keys)?;

        let encoded = serde_json::to_string_pretty(&scrubbed)
            .map_err(|err| format!("failed to serialize user settings: {err}"))?;

        let (tmp_path, mut file) = create_unique_temp_sibling(path)?;
        let write_result = (|| -> Result<(), String> {
            file.write_all(encoded.as_bytes()).map_err(|err| {
                format!(
                    "failed to write temporary settings file `{}`: {err}",
                    tmp_path.display()
                )
            })?;
            file.sync_all().map_err(|err| {
                format!(
                    "failed to sync temporary settings file `{}`: {err}",
                    tmp_path.display()
                )
            })?;
            Ok(())
        })();

        drop(file);

        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }

        if let Err(err) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!(
                "failed to replace `{}` from `{}`: {err}",
                path.display(),
                tmp_path.display()
            ));
        }

        Ok(())
    }

    /// Loads settings from `path` and merges decrypted API keys from sibling `vault.rkyv`.
    ///
    /// Performs a one-time automatic migration whenever `settings.json` or legacy `copilot.json`
    /// still contains plaintext API keys, moving them into encrypted `vault.rkyv` and rewriting a
    /// scrubbed `settings.json`.
    ///
    /// Falls back cleanly to [`UserSettings::default`] if the file is missing or corrupt.
    pub fn load_from_path(path: &Path) -> Self {
        if path.exists() {
            let Ok(raw) = fs::read_to_string(path) else {
                return Self::default();
            };
            let Ok(mut loaded) = serde_json::from_str::<Self>(&raw) else {
                return Self::default();
            };
            loaded.merge_missing_defaults();

            let had_plaintext_json_keys = loaded
                .profiles
                .values()
                .any(|profile| !profile.api_key.trim().is_empty());

            let vault_path = vault::vault_path_for_settings(path);
            if let Ok(vault_keys) = vault::load_vault_keys(&vault_path) {
                for (id, secret) in vault_keys {
                    if let Some(profile) = loaded.profiles.get_mut(&id)
                        && profile.api_key.trim().is_empty()
                    {
                        profile.api_key = secret;
                    }
                }
            }

            if had_plaintext_json_keys {
                let _ = loaded.save_to_path(path);
            }

            return loaded;
        }

        let legacy_path = path.with_file_name("copilot.json");
        if legacy_path.exists()
            && let Ok(raw) = fs::read_to_string(&legacy_path)
            && let Ok(legacy) = serde_json::from_str::<LlmConfig>(&raw)
        {
            let mut settings = Self::default();
            let target_id = profile_id_for_preset(legacy.preset);
            if let Some(profile) = settings.profiles.get_mut(target_id) {
                profile.preset = legacy.preset;
                profile.base_url = legacy.base_url;
                profile.api_key = legacy
                    .api_key
                    .map(|secret| secret.expose().to_owned())
                    .unwrap_or_default();
                profile.model = legacy.model;
                profile.temperature = legacy.temperature;
                profile.max_tool_rounds = legacy.max_tool_rounds;
                profile.context_window_tokens =
                    legacy.context_limit_tokens.max(MIN_CONTEXT_WINDOW_TOKENS);
            }
            settings.active_profile_id = target_id.to_owned();
            if settings
                .profiles
                .values()
                .any(|profile| !profile.api_key.trim().is_empty())
            {
                let _ = settings.save_to_path(path);
            }
            return settings;
        }

        Self::default()
    }

    /// Loads settings from [`settings_file_path`].
    pub fn load_default() -> Self {
        Self::load_from_path(&settings_file_path())
    }

    /// Saves settings to [`settings_file_path`].
    pub fn save_default(&self) -> Result<(), String> {
        self.save_to_path(&settings_file_path())
    }

    fn merge_missing_defaults(&mut self) {
        if self.version == 0 {
            self.version = SETTINGS_SCHEMA_VERSION;
        }
        for (id, profile) in default_profiles() {
            self.profiles.entry(id).or_insert(profile);
        }
        for profile in self.profiles.values_mut() {
            profile.context_window_tokens =
                profile.context_window_tokens.max(MIN_CONTEXT_WINDOW_TOKENS);
        }
        if !self.profiles.contains_key(&self.active_profile_id) {
            self.active_profile_id = default_active_profile_id();
        }
    }
}

fn create_private_dir_all(parent: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;

        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(parent)
            .map_err(|err| {
                format!(
                    "failed to create settings directory `{}`: {err}",
                    parent.display()
                )
            })
    }

    #[cfg(not(unix))]
    {
        fs::create_dir_all(parent).map_err(|err| {
            format!(
                "failed to create settings directory `{}`: {err}",
                parent.display()
            )
        })
    }
}

fn create_unique_temp_sibling(path: &Path) -> Result<(PathBuf, fs::File), String> {
    let pid = std::process::id();
    let base_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("settings.json");

    for attempt in 0_u128..64 {
        let nanos = base_nanos.saturating_add(attempt);
        let tmp_path = path.with_file_name(format!("{file_name}.tmp.{pid}.{nanos}"));
        let open_result = open_private_new_file(&tmp_path);
        match open_result {
            Ok(file) => return Ok((tmp_path, file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(format!(
                    "failed to create temporary settings file `{}`: {err}",
                    tmp_path.display()
                ));
            }
        }
    }

    Err(format!(
        "failed to allocate unique temporary sibling for `{}` after 64 attempts",
        path.display()
    ))
}

fn open_private_new_file(path: &Path) -> std::io::Result<fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)?;
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
        Ok(file)
    }

    #[cfg(not(unix))]
    {
        OpenOptions::new().write(true).create_new(true).open(path)
    }
}

fn profile_id_for_preset(preset: LlmProviderPreset) -> &'static str {
    match preset {
        LlmProviderPreset::OllamaCloud => "ollama_cloud",
        LlmProviderPreset::OllamaLocal => "ollama_local",
        LlmProviderPreset::OpenAi => "openai",
        LlmProviderPreset::BlazrLocal => "blazr_local",
        LlmProviderPreset::Custom => "custom",
    }
}

/// Returns the default context window size in tokens for `preset`.
pub const fn default_context_window_for_preset(preset: LlmProviderPreset) -> usize {
    match preset {
        LlmProviderPreset::OllamaLocal | LlmProviderPreset::BlazrLocal => {
            DEFAULT_LOCAL_CONTEXT_WINDOW_TOKENS
        }
        LlmProviderPreset::OllamaCloud | LlmProviderPreset::Custom => {
            DEFAULT_CLOUD_CONTEXT_WINDOW_TOKENS
        }
        LlmProviderPreset::OpenAi => DEFAULT_OPENAI_CONTEXT_WINDOW_TOKENS,
    }
}

fn seed_profile(
    id: &str,
    label: &str,
    preset: LlmProviderPreset,
    base_url: &str,
    model: &str,
) -> LlmProfile {
    LlmProfile {
        id: id.to_owned(),
        label: label.to_owned(),
        preset,
        base_url: base_url.to_owned(),
        api_key: String::new(),
        model: model.to_owned(),
        temperature: DEFAULT_TEMPERATURE,
        max_tool_rounds: DEFAULT_MAX_TOOL_ROUNDS,
        context_window_tokens: default_context_window_for_preset(preset),
    }
}

fn default_profiles() -> BTreeMap<String, LlmProfile> {
    let entries = [
        seed_profile(
            "ollama_cloud",
            "Ollama Cloud",
            LlmProviderPreset::OllamaCloud,
            "https://ollama.com/v1",
            "deepseek-v4.1-flash:cloud",
        ),
        seed_profile(
            "ollama_local",
            "Ollama Local",
            LlmProviderPreset::OllamaLocal,
            "http://localhost:11434/v1",
            "qwen2.5-coder:14b",
        ),
        seed_profile(
            "openai",
            "OpenAI",
            LlmProviderPreset::OpenAi,
            "https://api.openai.com/v1",
            "gpt-4o",
        ),
        seed_profile(
            "blazr_local",
            "Blazr Local",
            LlmProviderPreset::BlazrLocal,
            "http://127.0.0.1:8080/v1",
            "default",
        ),
        seed_profile(
            "custom",
            "Custom",
            LlmProviderPreset::Custom,
            "https://api.openai.com/v1",
            "gpt-4o",
        ),
    ];

    let mut map = BTreeMap::new();
    for profile in entries {
        map.insert(profile.id.clone(), profile);
    }
    map
}

const fn default_settings_version() -> u32 {
    SETTINGS_SCHEMA_VERSION
}

fn default_active_profile_id() -> String {
    "ollama_local".to_owned()
}

const fn default_temperature() -> f32 {
    DEFAULT_TEMPERATURE
}

const fn default_max_tool_rounds() -> usize {
    DEFAULT_MAX_TOOL_ROUNDS
}

const fn default_context_window_tokens() -> usize {
    DEFAULT_CLOUD_CONTEXT_WINDOW_TOKENS
}

const fn default_true() -> bool {
    true
}

fn default_nav_preset() -> String {
    "calibr".to_owned()
}

/// Converts a persisted navigation preset identifier into a [`NavPreset`].
#[must_use]
pub fn parse_nav_preset(raw: &str) -> NavPreset {
    match raw.trim().to_ascii_lowercase().as_str() {
        "classic" | "classic_cad" | "classiccad" | "classic cad" => NavPreset::ClassicCad,
        "trackpad" => NavPreset::Trackpad,
        "right_drag" | "rightdrag" | "right drag" | "right-drag" => NavPreset::RightDrag,
        "middle_orbit" | "middleorbit" | "middle orbit" => NavPreset::MiddleOrbit,
        "shift_middle_pan" | "shiftmiddlepan" | "shift+middle pan" => NavPreset::ShiftMiddlePan,
        "shift_middle_orbit" | "shiftmiddleorbit" | "shift+middle orbit" => {
            NavPreset::ShiftMiddleOrbit
        }
        "alt_left_orbit" | "altleftorbit" | "alt+left orbit" => NavPreset::AltLeftOrbit,
        "middle_right_chord_orbit" | "middlerightchordorbit" | "middle+right orbit" => {
            NavPreset::MiddleRightChordOrbit
        }
        _ => NavPreset::Calibr,
    }
}

/// Returns the canonical persistence slug for `preset`.
#[must_use]
pub const fn nav_preset_slug(preset: NavPreset) -> &'static str {
    match preset {
        NavPreset::Calibr => "calibr",
        NavPreset::ClassicCad => "classic_cad",
        NavPreset::Trackpad => "trackpad",
        NavPreset::RightDrag => "right_drag",
        NavPreset::MiddleOrbit => "middle_orbit",
        NavPreset::ShiftMiddlePan => "shift_middle_pan",
        NavPreset::ShiftMiddleOrbit => "shift_middle_orbit",
        NavPreset::AltLeftOrbit => "alt_left_orbit",
        NavPreset::MiddleRightChordOrbit => "middle_right_chord_orbit",
    }
}

fn default_unit() -> String {
    "mm".to_owned()
}

const fn default_ui_zoom_percent() -> u16 {
    DEFAULT_UI_ZOOM_PERCENT
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_test_dir(tag: &str) -> Result<PathBuf, String> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "calibr-settings-test-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir)
            .map_err(|err| format!("failed to create test dir `{}`: {err}", dir.display()))?;
        Ok(dir)
    }

    #[test]
    fn round_trip_save_load_and_unix_permissions() -> Result<(), String> {
        let dir = unique_test_dir("roundtrip")?;
        let path = dir.join("nested").join("settings.json");

        let mut settings = UserSettings {
            active_profile_id: "ollama_cloud".to_owned(),
            ..UserSettings::default()
        };
        if let Some(profile) = settings.profiles.get_mut("ollama_cloud") {
            profile.api_key = "test-ollama-cloud-secret".to_owned();
        }
        settings.copilot_popup = PopupGeometry {
            x: 120.0,
            y: 90.0,
            width: 420.0,
            height: 580.0,
            open: true,
            docked_right: false,
        };
        settings.studio.theme = ThemePreference::Light;
        settings.studio.recent_files = vec!["/tmp/bracket.calibr".to_owned()];

        settings.save_to_path(&path)?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            let metadata = fs::metadata(&path)
                .map_err(|err| format!("failed to stat `{}`: {err}", path.display()))?;
            assert_eq!(metadata.permissions().mode() & 0o777, 0o600);
        }

        let loaded = UserSettings::load_from_path(&path);
        assert_eq!(loaded, settings);
        assert_eq!(loaded.profiles.len(), 5);

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn llm_profile_debug_redacts_api_key() {
        let mut settings = UserSettings::default();
        if let Some(profile) = settings.profiles.get_mut("openai") {
            profile.api_key = "sk-super-secret-value-12345".to_owned();
            let debug_text = format!("{profile:?}");
            assert!(debug_text.contains("[REDACTED]"));
            assert!(!debug_text.contains("sk-super-secret-value-12345"));
        }
    }

    #[test]
    fn popup_geometry_clamp_enforces_size_and_margins() {
        let mut geom = PopupGeometry {
            x: -50.0,
            y: 9999.0,
            width: 120.0,
            height: 999.0,
            open: true,
            docked_right: false,
        };
        geom.clamp_to_viewport(1280.0, 900.0);
        assert_eq!(geom.width, 300.0);
        assert_eq!(geom.height, 760.0);
        assert_eq!(geom.x, 8.0);
        assert_eq!(geom.y, 900.0 - 760.0 - 8.0);

        let mut oversize = PopupGeometry {
            x: 2000.0,
            y: -10.0,
            width: 900.0,
            height: 100.0,
            open: false,
            docked_right: false,
        };
        oversize.clamp_to_viewport(1280.0, 900.0);
        assert_eq!(oversize.width, 640.0);
        assert_eq!(oversize.height, 360.0);
        assert_eq!(oversize.x, 1280.0 - 640.0 - 8.0);
        assert_eq!(oversize.y, 8.0);

        let mut tiny_viewport = PopupGeometry {
            x: 500.0,
            y: 500.0,
            width: 400.0,
            height: 400.0,
            open: true,
            docked_right: false,
        };
        tiny_viewport.clamp_to_viewport(200.0, 200.0);
        assert_eq!(tiny_viewport.x, 8.0);
        assert_eq!(tiny_viewport.y, 8.0);
    }

    #[test]
    fn env_var_resolution_is_strictly_scoped_by_preset() {
        let mut settings = UserSettings {
            active_profile_id: "openai".to_owned(),
            ..UserSettings::default()
        };

        // OLLAMA_API_KEY must NOT leak to OpenAi profile.
        let (cfg, from_env) = settings.effective_llm_config_with_env(|key| match key {
            "OLLAMA_API_KEY" => Some("ollama-secret".to_owned()),
            _ => None,
        });
        assert_eq!(cfg.preset, LlmProviderPreset::OpenAi);
        assert_eq!(cfg.api_key, None);
        assert!(!from_env);

        // OPENAI_API_KEY applies to OpenAi profile without mutating stored profile.
        let (cfg, from_env) = settings.effective_llm_config_with_env(|key| match key {
            "OPENAI_API_KEY" => Some("openai-secret".to_owned()),
            _ => None,
        });
        assert_eq!(
            cfg.api_key.as_ref().map(RedactedSecret::expose),
            Some("openai-secret")
        );
        assert!(from_env);
        assert_eq!(
            settings
                .profiles
                .get("openai")
                .map(|profile| profile.api_key.as_str()),
            Some("")
        );

        // OPENAI_API_KEY must NOT leak to OllamaCloud profile.
        settings.active_profile_id = "ollama_cloud".to_owned();
        let (cfg, from_env) = settings.effective_llm_config_with_env(|key| match key {
            "OPENAI_API_KEY" => Some("openai-secret".to_owned()),
            _ => None,
        });
        assert_eq!(cfg.preset, LlmProviderPreset::OllamaCloud);
        assert_eq!(cfg.api_key, None);
        assert!(!from_env);

        // CALIBR_LLM_API_KEY takes precedence over provider-specific env vars.
        let (cfg, from_env) = settings.effective_llm_config_with_env(|key| match key {
            "CALIBR_LLM_API_KEY" => Some("universal-secret".to_owned()),
            "OLLAMA_API_KEY" => Some("ollama-secret".to_owned()),
            _ => None,
        });
        assert_eq!(
            cfg.api_key.as_ref().map(RedactedSecret::expose),
            Some("universal-secret")
        );
        assert!(from_env);

        // Stored profile key takes precedence over all env vars.
        if let Some(profile) = settings.profiles.get_mut("ollama_cloud") {
            profile.api_key = "stored-secret".to_owned();
        }
        let (cfg, from_env) = settings.effective_llm_config_with_env(|key| match key {
            "CALIBR_LLM_API_KEY" => Some("universal-secret".to_owned()),
            "OLLAMA_API_KEY" => Some("ollama-secret".to_owned()),
            _ => None,
        });
        assert_eq!(
            cfg.api_key.as_ref().map(RedactedSecret::expose),
            Some("stored-secret")
        );
        assert!(!from_env);
    }

    #[test]
    fn load_migrates_legacy_copilot_json_and_handles_corrupt_settings() -> Result<(), String> {
        let dir = unique_test_dir("legacy")?;
        let settings_path = dir.join("settings.json");
        let legacy_path = dir.join("copilot.json");

        let legacy = LlmConfig {
            preset: LlmProviderPreset::OpenAi,
            base_url: "https://api.openai.com/v1".to_owned(),
            api_key: Some(RedactedSecret::new("legacy-openai-key")),
            model: "gpt-4.1".to_owned(),
            max_tool_rounds: 6,
            temperature: 0.1,
            context_limit_tokens: default_context_window_for_preset(LlmProviderPreset::OpenAi),
            allow_camera_control: true,
            api_key_from_env: false,
        };
        let encoded = serde_json::to_string_pretty(&legacy)
            .map_err(|err| format!("failed to serialize legacy config: {err}"))?;
        fs::write(&legacy_path, encoded)
            .map_err(|err| format!("failed to write legacy config: {err}"))?;

        let migrated = UserSettings::load_from_path(&settings_path);
        assert_eq!(migrated.active_profile_id, "openai");
        assert_eq!(migrated.profiles.len(), 5);
        let openai = migrated
            .profiles
            .get("openai")
            .ok_or_else(|| "missing openai profile".to_owned())?;
        assert_eq!(openai.api_key, "legacy-openai-key");
        assert_eq!(openai.model, "gpt-4.1");
        assert_eq!(openai.max_tool_rounds, 6);

        fs::write(&settings_path, "{ not valid json")
            .map_err(|err| format!("failed to write corrupt settings: {err}"))?;
        let recovered = UserSettings::load_from_path(&settings_path);
        assert_eq!(recovered, UserSettings::default());

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn settings_save_scrubs_json_and_persists_keys_in_encrypted_vault() -> Result<(), String> {
        let dir = unique_test_dir("vault-scrub")?;
        let settings_path = dir.join("settings.json");
        let vault_path = vault::vault_path_for_settings(&settings_path);
        let secret = "sk-live-calibr-never-in-json-777";

        let mut settings = UserSettings {
            active_profile_id: "openai".to_owned(),
            ..UserSettings::default()
        };
        if let Some(profile) = settings.profiles.get_mut("openai") {
            profile.api_key = secret.to_owned();
            profile.context_window_tokens = 64_000;
        }
        if let Some(local) = settings.profiles.get_mut("ollama_local") {
            local.context_window_tokens = 1_024;
        }

        settings.save_to_path(&settings_path)?;

        let json_text = fs::read_to_string(&settings_path)
            .map_err(|err| format!("failed to read settings json: {err}"))?;
        assert!(
            !json_text.contains(secret),
            "settings.json on disk must never contain plaintext API keys"
        );

        assert!(vault_path.exists(), "encrypted vault.rkyv must exist");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            let vault_meta = fs::metadata(&vault_path)
                .map_err(|err| format!("failed to stat vault.rkyv: {err}"))?;
            assert_eq!(vault_meta.permissions().mode() & 0o777, 0o600);
        }

        let vault_bytes = fs::read(&vault_path)
            .map_err(|err| format!("failed to read vault.rkyv bytes: {err}"))?;
        assert!(
            !vault_bytes
                .windows(secret.len())
                .any(|window| window == secret.as_bytes()),
            "vault.rkyv on disk must never contain raw plaintext API key bytes"
        );

        let loaded = UserSettings::load_from_path(&settings_path);
        let openai = loaded
            .profiles
            .get("openai")
            .ok_or_else(|| "missing openai profile".to_owned())?;
        assert_eq!(openai.api_key, secret);
        assert_eq!(openai.context_window_tokens, 64_000);

        let local = loaded
            .profiles
            .get("ollama_local")
            .ok_or_else(|| "missing ollama_local profile".to_owned())?;
        assert_eq!(local.context_window_tokens, MIN_CONTEXT_WINDOW_TOKENS);

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn settings_migrates_plaintext_json_key_into_vault() -> Result<(), String> {
        let dir = unique_test_dir("plaintext-migration")?;
        let settings_path = dir.join("settings.json");
        let vault_path = vault::vault_path_for_settings(&settings_path);
        let legacy_secret = "ollama-legacy-plaintext-key-42";

        let mut raw_settings = UserSettings {
            active_profile_id: "ollama_cloud".to_owned(),
            ..UserSettings::default()
        };
        if let Some(profile) = raw_settings.profiles.get_mut("ollama_cloud") {
            profile.api_key = legacy_secret.to_owned();
        }
        let raw_json = serde_json::to_string_pretty(&raw_settings)
            .map_err(|err| format!("failed to serialize raw plaintext settings: {err}"))?;
        fs::write(&settings_path, &raw_json)
            .map_err(|err| format!("failed to write raw plaintext settings: {err}"))?;

        let loaded = UserSettings::load_from_path(&settings_path);
        let cloud = loaded
            .profiles
            .get("ollama_cloud")
            .ok_or_else(|| "missing ollama_cloud profile".to_owned())?;
        assert_eq!(cloud.api_key, legacy_secret);

        let scrubbed_json = fs::read_to_string(&settings_path)
            .map_err(|err| format!("failed to read migrated settings.json: {err}"))?;
        assert!(
            !scrubbed_json.contains(legacy_secret),
            "settings.json must be scrubbed after plaintext migration"
        );
        assert!(
            vault_path.exists(),
            "vault.rkyv must be created during plaintext migration"
        );

        let reloaded = UserSettings::load_from_path(&settings_path);
        let reloaded_cloud = reloaded
            .profiles
            .get("ollama_cloud")
            .ok_or_else(|| "missing ollama_cloud profile on reload".to_owned())?;
        assert_eq!(reloaded_cloud.api_key, legacy_secret);

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn window_geometry_serde_backward_compat_and_roundtrip() -> Result<(), String> {
        let legacy_json = r#"{"dark_theme":true,"nav_preset":"calibr","default_unit":"mm"}"#;
        let legacy: StudioPreferences = serde_json::from_str(legacy_json)
            .map_err(|err| format!("failed to parse legacy StudioPreferences: {err}"))?;
        assert_eq!(legacy.window, None);
        assert_eq!(legacy.theme, ThemePreference::Dark);

        let legacy_light_json = r#"{"dark_theme":false}"#;
        let legacy_light: StudioPreferences = serde_json::from_str(legacy_light_json)
            .map_err(|err| format!("failed to parse legacy light StudioPreferences: {err}"))?;
        assert_eq!(legacy_light.theme, ThemePreference::Light);

        let geom = WindowGeometry {
            x: Some(120),
            y: Some(64),
            width: 1360,
            height: 820,
            maximized: false,
        };
        let prefs = StudioPreferences {
            window: Some(geom),
            ..StudioPreferences::default()
        };
        let encoded = serde_json::to_string(&prefs)
            .map_err(|err| format!("failed to serialize StudioPreferences: {err}"))?;
        let decoded: StudioPreferences = serde_json::from_str(&encoded)
            .map_err(|err| format!("failed to deserialize StudioPreferences: {err}"))?;
        assert_eq!(decoded.window, Some(geom));
        Ok(())
    }

    #[test]
    fn compute_initial_window_geometry_covers_monitor_sizes() {
        let none_geom = compute_initial_window_geometry(None);
        assert_eq!(
            none_geom,
            WindowGeometry {
                x: None,
                y: None,
                width: MAIN_WINDOW_DEFAULT_WIDTH,
                height: MAIN_WINDOW_DEFAULT_HEIGHT,
                maximized: false,
            }
        );

        let fhd = compute_initial_window_geometry(Some(MonitorRect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
            scale_factor: 1.0,
        }));
        assert_eq!(fhd.width, MAIN_WINDOW_DEFAULT_WIDTH);
        assert_eq!(fhd.height, MAIN_WINDOW_DEFAULT_HEIGHT);
        assert_eq!(fhd.x, Some(240));
        assert_eq!(fhd.y, Some(90));
        assert!(!fhd.maximized);

        let laptop = compute_initial_window_geometry(Some(MonitorRect {
            x: 0,
            y: 0,
            width: 1366,
            height: 768,
            scale_factor: 1.0,
        }));
        assert!(laptop.maximized);
        assert!(laptop.width <= 1366 && laptop.height <= 768);

        let scaled_150 = compute_initial_window_geometry(Some(MonitorRect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
            scale_factor: 1.5,
        }));
        assert!(scaled_150.maximized);
        assert!(scaled_150.width <= 1280 && scaled_150.height <= 720);

        let hd_plus = compute_initial_window_geometry(Some(MonitorRect {
            x: 100,
            y: 50,
            width: 1600,
            height: 900,
            scale_factor: 1.0,
        }));
        assert_eq!(hd_plus.width, 1360);
        assert_eq!(hd_plus.height, 765);
        assert_eq!(hd_plus.x, Some(220));
        assert_eq!(hd_plus.y, Some(117));
        assert!(!hd_plus.maximized);
    }

    #[test]
    fn resolve_startup_window_geometry_handles_valid_unplugged_and_wayland() {
        let primary = MonitorRect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
            scale_factor: 1.0,
        };
        let monitors = [primary];

        let valid_saved = WindowGeometry {
            x: Some(200),
            y: Some(100),
            width: 1200,
            height: 800,
            maximized: false,
        };
        assert_eq!(
            resolve_startup_window_geometry(Some(valid_saved), &monitors, Some(primary)),
            valid_saved
        );

        let unplugged_saved = WindowGeometry {
            x: Some(2500),
            y: Some(100),
            width: 1200,
            height: 800,
            maximized: false,
        };
        assert_eq!(
            resolve_startup_window_geometry(Some(unplugged_saved), &monitors, Some(primary)),
            compute_initial_window_geometry(Some(primary))
        );

        let wayland_saved = WindowGeometry {
            x: None,
            y: None,
            width: 1300,
            height: 820,
            maximized: true,
        };
        assert_eq!(
            resolve_startup_window_geometry(Some(wayland_saved), &monitors, Some(primary)),
            wayland_saved
        );
    }

    #[test]
    fn resolve_startup_window_geometry_mixed_dpi_and_bounds_clamping() {
        // Mixed-DPI Example A: 2560x1600 @ 2.0x at (0, 0) + 1920x1080 @ 1.0x at (2560, 0).
        let retina_primary = MonitorRect {
            x: 0,
            y: 0,
            width: 2560,
            height: 1600,
            scale_factor: 2.0,
        };
        let external_1x = MonitorRect {
            x: 2560,
            y: 0,
            width: 1920,
            height: 1080,
            scale_factor: 1.0,
        };
        let saved_on_external = WindowGeometry {
            x: Some(2700),
            y: Some(100),
            width: 1200,
            height: 800,
            maximized: false,
        };
        assert_eq!(
            resolve_startup_window_geometry(
                Some(saved_on_external),
                &[retina_primary, external_1x],
                Some(retina_primary),
            ),
            saved_on_external
        );

        // Mixed-DPI Example B: 1920x1080 @ 1.0x at (0, 0) + 3840x2160 @ 2.0x at (1920, 0).
        let fhd_primary = MonitorRect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
            scale_factor: 1.0,
        };
        let uhd_2x = MonitorRect {
            x: 1920,
            y: 0,
            width: 3840,
            height: 2160,
            scale_factor: 2.0,
        };
        let saved_on_4k = WindowGeometry {
            x: Some(2000),
            y: Some(100),
            width: 1440,
            height: 900,
            maximized: false,
        };
        assert_eq!(
            resolve_startup_window_geometry(
                Some(saved_on_4k),
                &[fhd_primary, uhd_2x],
                Some(fhd_primary),
            ),
            saved_on_4k
        );

        // Oversized 2000x1200 window restored onto 1366x768 @ 1.0x laptop clamps size and origin.
        let laptop = MonitorRect {
            x: 0,
            y: 0,
            width: 1366,
            height: 768,
            scale_factor: 1.0,
        };
        let oversized = WindowGeometry {
            x: Some(100),
            y: Some(50),
            width: 2000,
            height: 1200,
            maximized: false,
        };
        assert_eq!(
            resolve_startup_window_geometry(Some(oversized), &[laptop], Some(laptop)),
            WindowGeometry {
                x: Some(0),
                y: Some(0),
                width: 1366,
                height: 768,
                maximized: false,
            }
        );

        // Corner-only window at (1250, 700) with 1024x640 on 1366x768 @ 1.0x clamps to (342, 128).
        let corner_only = WindowGeometry {
            x: Some(1250),
            y: Some(700),
            width: 1024,
            height: 640,
            maximized: false,
        };
        assert_eq!(
            resolve_startup_window_geometry(Some(corner_only), &[laptop], Some(laptop)),
            WindowGeometry {
                x: Some(342),
                y: Some(128),
                width: 1024,
                height: 640,
                maximized: false,
            }
        );
    }

    #[test]
    fn update_window_geometry_from_state_handles_normal_maximized_and_minimized() {
        let normal =
            update_window_geometry_from_state(None, Some((150, 80)), (1280, 760), false, false);
        assert_eq!(
            normal,
            Some(WindowGeometry {
                x: Some(150),
                y: Some(80),
                width: 1280,
                height: 760,
                maximized: false,
            })
        );

        let maximized =
            update_window_geometry_from_state(normal, Some((0, 0)), (1920, 1080), true, false);
        assert_eq!(
            maximized,
            Some(WindowGeometry {
                x: Some(150),
                y: Some(80),
                width: 1280,
                height: 760,
                maximized: true,
            })
        );

        let minimized = update_window_geometry_from_state(
            maximized,
            Some((-32000, -32000)),
            (0, 0),
            false,
            true,
        );
        assert_eq!(minimized, maximized);
    }

    #[test]
    fn ui_zoom_helpers_normalize_cycle_and_emit_root_css() {
        assert_eq!(normalize_ui_zoom_percent(50), 90);
        assert_eq!(normalize_ui_zoom_percent(95), 90);
        assert_eq!(normalize_ui_zoom_percent(96), 100);
        assert_eq!(normalize_ui_zoom_percent(105), 100);
        assert_eq!(normalize_ui_zoom_percent(106), 110);
        assert_eq!(normalize_ui_zoom_percent(117), 110);
        assert_eq!(normalize_ui_zoom_percent(118), 125);
        assert_eq!(normalize_ui_zoom_percent(200), 125);

        assert_eq!(next_ui_zoom_percent(90), 100);
        assert_eq!(next_ui_zoom_percent(100), 110);
        assert_eq!(next_ui_zoom_percent(110), 125);
        assert_eq!(next_ui_zoom_percent(125), 90);

        assert_eq!(ui_zoom_root_font_size_css(90), "html { font-size: 9px; }");
        assert_eq!(ui_zoom_root_font_size_css(100), "html { font-size: 10px; }");
        assert_eq!(ui_zoom_root_font_size_css(110), "html { font-size: 11px; }");
        assert_eq!(
            ui_zoom_root_font_size_css(125),
            "html { font-size: 12.5px; }"
        );
    }

    #[test]
    fn studio_preferences_ui_zoom_defaults_and_roundtrips() -> Result<(), String> {
        let parsed: StudioPreferences =
            serde_json::from_str("{}").map_err(|err| err.to_string())?;
        assert_eq!(parsed.ui_zoom_percent, DEFAULT_UI_ZOOM_PERCENT);

        let prefs = StudioPreferences {
            ui_zoom_percent: 125,
            ..StudioPreferences::default()
        };
        let encoded = serde_json::to_string(&prefs).map_err(|err| err.to_string())?;
        let decoded: StudioPreferences =
            serde_json::from_str(&encoded).map_err(|err| err.to_string())?;
        assert_eq!(decoded.ui_zoom_percent, 125);
        assert!(!parsed.invert_scroll_zoom);
        let inverted = StudioPreferences {
            invert_scroll_zoom: true,
            ..StudioPreferences::default()
        };
        let inv_json = serde_json::to_string(&inverted).map_err(|err| err.to_string())?;
        let inv_decoded: StudioPreferences =
            serde_json::from_str(&inv_json).map_err(|err| err.to_string())?;
        assert!(inv_decoded.invert_scroll_zoom);
        Ok(())
    }

    #[test]
    fn studio_preferences_defaults_to_system_and_persists_explicit_themes() -> Result<(), String> {
        let defaults = StudioPreferences::default();
        assert_eq!(defaults.theme, ThemePreference::System);

        let empty: StudioPreferences = serde_json::from_str("{}").map_err(|err| err.to_string())?;
        assert_eq!(empty.theme, ThemePreference::System);

        assert_eq!(
            ThemePreference::System.resolve(Some(ThemeMode::Light)),
            ThemeMode::Light
        );
        assert_eq!(
            ThemePreference::System.resolve(Some(ThemeMode::Dark)),
            ThemeMode::Dark
        );
        assert_eq!(ThemePreference::System.resolve(None), ThemeMode::Dark);
        assert_eq!(
            ThemePreference::Light.resolve(Some(ThemeMode::Dark)),
            ThemeMode::Light
        );
        assert_eq!(
            ThemePreference::Dark.resolve(Some(ThemeMode::Light)),
            ThemeMode::Dark
        );

        let dir = unique_test_dir("theme-pref")?;
        let path = dir.join("settings.json");
        for pref in [
            ThemePreference::Light,
            ThemePreference::Dark,
            ThemePreference::System,
        ] {
            let mut settings = UserSettings::default();
            settings.studio.theme = pref;
            settings.save_to_path(&path)?;
            let loaded = UserSettings::load_from_path(&path);
            assert_eq!(loaded.studio.theme, pref);
        }
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
