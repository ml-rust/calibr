//! JSON and byte-buffer bridge wrapping [`StudioCoreSession`] for browser and `wasm32` hosts.

use std::fmt;

use calibr_studio_core::{FeaTransferSnapshot, ShadingMode, StudioCoreSession, ThemeMode};
use calibr_view::DrawingSheetRender;
#[cfg(target_arch = "wasm32")]
use calibr_view::RenderConfig;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::JsValue;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::wasm_bindgen;

/// Browser- and `wasm32`-ready studio session handle exposing JSON summaries,
/// optional WebGPU/WebGL2 rendering, zero-copy RGBA8 software buffers, and STEP/IGES/STL exports.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct WebStudioHandle {
    session: StudioCoreSession,
    rgba_buf: Vec<u8>,
    #[cfg(target_arch = "wasm32")]
    gpu: Option<crate::gpu::WebGpuViewport>,
}

impl fmt::Debug for WebStudioHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WebStudioHandle")
            .field("revision", &self.session.revision())
            .field("backend", &self.backend_name())
            .field("rgba_len", &self.rgba_buf.len())
            .finish()
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl WebStudioHandle {
    /// Creates a new browser studio handle initialized with the default parametric bracket
    /// in the Studio Light theme.
    ///
    /// # Errors
    ///
    /// Returns a formatted error string if default bracket construction fails.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(constructor))]
    pub fn new() -> Result<Self, String> {
        let mut session = StudioCoreSession::new_bracket().map_err(|e| e.to_string())?;
        session.set_theme(ThemeMode::Light);
        Ok(Self {
            session,
            rgba_buf: Vec::new(),
            #[cfg(target_arch = "wasm32")]
            gpu: None,
        })
    }

    /// Replaces the active document from a `.calibr` CST source string and returns the new summary JSON.
    ///
    /// # Errors
    ///
    /// Returns a formatted error string if parsing or evaluation fails.
    pub fn load_cst(&mut self, src: &str) -> Result<String, String> {
        let theme = self.session.theme();
        let dpi_scale = self.session.dpi_scale();
        let mut session = StudioCoreSession::from_cst(src).map_err(|e| e.to_string())?;
        session.set_theme(theme);
        session.set_dpi_scale(dpi_scale);
        self.session = session;
        Ok(self.summary_json())
    }

    /// Returns the 5 curated sample descriptors serialized as a deterministic JSON array.
    #[must_use]
    pub fn list_samples(&self) -> String {
        serde_json::to_string(&self.session.list_samples()).unwrap_or_else(|_| "[]".to_string())
    }

    /// Loads one curated sample by `id`, frames the camera, and returns the new summary JSON.
    ///
    /// # Errors
    ///
    /// Returns a formatted error string if `id` is unknown or evaluation fails.
    pub fn load_sample(&mut self, id: &str) -> Result<String, String> {
        let _ = self.session.load_sample(id).map_err(|e| e.to_string())?;
        Ok(self.summary_json())
    }

    /// Updates or inserts a named parameter expression and returns the updated summary JSON.
    ///
    /// # Errors
    ///
    /// Returns a formatted error string if validation or re-evaluation fails.
    pub fn set_parameter(&mut self, name: &str, value: &str) -> Result<String, String> {
        self.session
            .set_parameter(name, value)
            .map_err(|e| e.to_string())?;
        Ok(self.summary_json())
    }

    /// Undoes the most recent document edit and returns the updated summary JSON.
    ///
    /// # Errors
    ///
    /// Returns a formatted error string if applying the inverse patch or re-evaluation fails.
    pub fn undo(&mut self) -> Result<String, String> {
        let _ = self.session.undo().map_err(|e| e.to_string())?;
        Ok(self.summary_json())
    }

    /// Redoes the most recently undone document edit and returns the updated summary JSON.
    ///
    /// # Errors
    ///
    /// Returns a formatted error string if applying the forward patch or re-evaluation fails.
    pub fn redo(&mut self) -> Result<String, String> {
        let _ = self.session.redo().map_err(|e| e.to_string())?;
        Ok(self.summary_json())
    }

    /// Orbits the viewport camera by yaw `dx` and pitch `dy` in radians.
    pub fn orbit(&mut self, dx: f64, dy: f64) {
        self.session.orbit(dx, dy);
    }

    /// Pans the viewport camera by normalized viewport fractions `(dx, dy)`.
    pub fn pan(&mut self, dx: f64, dy: f64) {
        self.session.pan(dx, dy);
    }

    /// Zooms the viewport camera by multiplicative `factor` (`< 1.0` zooms in, `> 1.0` zooms out).
    pub fn zoom(&mut self, factor: f64) {
        self.session.zoom(factor);
    }

    /// Frames all visible geometry to fit viewport aspect ratio `aspect`.
    pub fn fit_all(&mut self, aspect: f64) {
        self.session.fit_all(aspect);
    }

    /// Snaps the viewport camera to a named standard view (`front`, `back`, `left`, `right`,
    /// `top`, `bottom`, `isometric`, or `trimetric`).
    ///
    /// # Errors
    ///
    /// Returns a formatted error string when `view` is unrecognized.
    pub fn snap_view(&mut self, view: &str) -> Result<(), String> {
        self.session.try_snap_view(view).map_err(|e| e.to_string())
    }

    /// Hit-tests the top-right 26-zone ViewCube at `(px, py)` and snaps the camera when hit.
    pub fn click_viewcube(
        &mut self,
        px: f32,
        py: f32,
        vp_w: u32,
        vp_h: u32,
        dpi_scale: f32,
    ) -> bool {
        self.session.click_viewcube(px, py, vp_w, vp_h, dpi_scale)
    }

    /// Updates ViewCube hover state for pointer `(px, py)` and returns whether any zone is hovered.
    pub fn hover_viewcube(
        &mut self,
        px: f32,
        py: f32,
        vp_w: u32,
        vp_h: u32,
        dpi_scale: f32,
    ) -> bool {
        self.session.hover_viewcube(px, py, vp_w, vp_h, dpi_scale)
    }

    /// Enables or clears an analytical 3D section cut plane along `axis` (`"x"`, `"y"`, `"z"`)
    /// at normalized `offset_ratio` in `-0.9..=0.9`.
    ///
    /// # Errors
    ///
    /// Returns a formatted error string when `axis` is invalid.
    pub fn set_section_plane(
        &mut self,
        enabled: bool,
        axis: &str,
        offset_ratio: f64,
    ) -> Result<(), String> {
        self.session
            .try_set_section_plane(enabled, axis, offset_ratio)
            .map_err(|e| e.to_string())
    }

    /// Meshes the primary solid, runs real FP64 linear static FEA under `load_n`, applies contour
    /// colors for `plot_mode`, and returns serialized `WebFeaSummary` JSON.
    ///
    /// # Errors
    ///
    /// Returns a formatted error string if meshing, boundary setup, or solving fails.
    pub fn run_fea(&mut self, plot_mode: &str, load_n: f64) -> Result<String, String> {
        let summary = self
            .session
            .run_fea(plot_mode, load_n)
            .map_err(|e| e.to_string())?;
        serde_json::to_string(&summary).map_err(|e| e.to_string())
    }

    /// Switches the active FEA scalar contour mode (`"von_mises"`, `"fos"`, or `"displacement"`).
    ///
    /// # Errors
    ///
    /// Returns a formatted error string when `mode` is unrecognized.
    pub fn set_fea_plot_mode(&mut self, mode: &str) -> Result<(), String> {
        self.session
            .try_set_fea_plot_mode(mode)
            .map_err(|e| e.to_string())
    }

    /// Clears active FEA results, vertex scalars, and colorbar legend.
    pub fn clear_fea(&mut self) {
        self.session.clear_fea();
    }

    /// Switches between 3D model viewport (`false`) and projected ISO A3 2D drawing sheet (`true`).
    ///
    /// # Errors
    ///
    /// Returns a formatted error string if HLR drawing projection fails.
    pub fn set_drawing_mode(&mut self, enabled: bool) -> Result<(), String> {
        self.session
            .set_drawing_mode(enabled)
            .map_err(|e| e.to_string())
    }

    /// Switches the viewport color theme (`"dark"` or `"light"`).
    ///
    /// # Errors
    ///
    /// Returns a formatted error string when `theme` is unrecognized.
    pub fn set_theme(&mut self, theme: &str) -> Result<(), String> {
        let parsed = parse_theme_mode(theme)?;
        self.session.set_theme(parsed);
        Ok(())
    }

    /// Returns the active viewport color theme (`"light"` or `"dark"`).
    #[must_use]
    pub fn theme(&self) -> String {
        match self.session.theme() {
            ThemeMode::Light => "light".to_string(),
            ThemeMode::Dark => "dark".to_string(),
        }
    }

    /// Returns the active viewport rendering backend (`"WebGPU"`, `"WebGL2"`, or `"CPU"`).
    #[must_use]
    pub fn backend_name(&self) -> String {
        #[cfg(target_arch = "wasm32")]
        if let Some(gpu) = self.gpu.as_ref() {
            return gpu.backend_label().to_string();
        }
        "CPU".to_string()
    }

    /// Returns whether ISO A3 2D engineering drawing mode is currently active.
    #[must_use]
    pub fn is_drawing_mode(&self) -> bool {
        self.session.is_drawing_mode()
    }

    /// Updates the HiDPI HUD scale factor used when rendering RGBA8 and GPU frames.
    pub fn set_dpi_scale(&mut self, dpi_scale: f32) {
        self.session.set_dpi_scale(dpi_scale);
    }

    /// Sets the active viewport shading mode by canonical name.
    ///
    /// Supported values: `shaded_with_edges`, `wireframe`, `hidden_line`, `zebra`,
    /// `curvature`, `draft_angle`, and `realistic_pbr`.
    ///
    /// # Errors
    ///
    /// Returns an error string when `mode` is not recognized.
    pub fn set_shading_mode(&mut self, mode: &str) -> Result<(), String> {
        let parsed = parse_shading_mode(mode)?;
        self.session.set_shading_mode(parsed);
        Ok(())
    }

    /// Renders a tightly packed RGBA8 software viewport frame of size `width x height`.
    #[must_use]
    pub fn render_rgba_frame(&mut self, width: u32, height: u32) -> Vec<u8> {
        let mut out = Vec::new();
        self.session.render_rgba8_into(width, height, &mut out);
        out
    }

    /// Renders an RGBA8 software frame of size `width x height` into the persistent internal buffer
    /// and returns its byte length for zero-copy WASM memory views via [`Self::rgba_ptr`].
    ///
    /// # Errors
    ///
    /// Returns a formatted error string when `width` or `height` is zero or exceeds addressable bounds.
    pub fn render_rgba_in_place(&mut self, width: u32, height: u32) -> Result<usize, String> {
        if width == 0 || height == 0 {
            return Err("viewport width and height must be non-zero".to_string());
        }
        let expected_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| {
                format!("viewport {width}x{height} RGBA buffer overflows addressable memory")
            })?;
        self.session
            .render_rgba8_into(width, height, &mut self.rgba_buf);
        if self.rgba_buf.len() != expected_bytes {
            return Err(format!(
                "unexpected RGBA buffer byte length {} (expected {expected_bytes})",
                self.rgba_buf.len()
            ));
        }
        Ok(self.rgba_buf.len())
    }

    /// Returns the starting byte pointer of the persistent RGBA8 buffer in linear memory.
    #[must_use]
    pub fn rgba_ptr(&self) -> usize {
        self.rgba_buf.as_ptr() as usize
    }

    /// Returns the active byte length of the persistent RGBA8 buffer.
    #[must_use]
    pub fn rgba_len(&self) -> usize {
        self.rgba_buf.len()
    }

    /// Serializes the active `.calibr` CST document source for Web Worker synchronization.
    #[must_use]
    pub fn export_cst(&self) -> String {
        self.session.cst_source()
    }

    /// Exports active FEA vertex scalars, colorbar legend, and metrics as JSON (`"null"` if inactive).
    ///
    /// # Errors
    ///
    /// Returns a formatted error string if JSON serialization fails.
    pub fn export_fea_snapshot_json(&self) -> Result<String, String> {
        serde_json::to_string(&self.session.export_fea_snapshot()).map_err(|e| e.to_string())
    }

    /// Applies a JSON-serialized FEA snapshot transferred from a Web Worker and returns updated summary JSON.
    ///
    /// # Errors
    ///
    /// Returns a formatted error string if JSON decoding or target body matching fails.
    pub fn apply_fea_snapshot_json(&mut self, json: &str) -> Result<String, String> {
        let parsed: Option<FeaTransferSnapshot> =
            serde_json::from_str(json).map_err(|e| e.to_string())?;
        match parsed {
            Some(snapshot) => self
                .session
                .apply_fea_snapshot(&snapshot)
                .map_err(|e| e.to_string())?,
            None => self.session.clear_fea(),
        }
        Ok(self.summary_json())
    }

    /// Exports the active projected ISO A3 2D drawing sheet as JSON (`"null"` if 3D mode is active).
    ///
    /// # Errors
    ///
    /// Returns a formatted error string if JSON serialization fails.
    pub fn export_drawing_sheet_json(&self) -> Result<String, String> {
        serde_json::to_string(&self.session.export_drawing_sheet()).map_err(|e| e.to_string())
    }

    /// Installs or clears a pre-projected ISO A3 drawing sheet JSON transferred from a Web Worker.
    ///
    /// # Errors
    ///
    /// Returns a formatted error string if JSON decoding fails.
    pub fn apply_drawing_sheet_json(&mut self, json: &str) -> Result<String, String> {
        let sheet: Option<DrawingSheetRender> =
            serde_json::from_str(json).map_err(|e| e.to_string())?;
        self.session.apply_drawing_sheet(sheet);
        Ok(self.summary_json())
    }

    /// Exports all evaluated B-Rep bodies as an ISO 10303-21 STEP AP242 string.
    ///
    /// # Errors
    ///
    /// Returns a formatted error string if export fails.
    pub fn export_step(&self) -> Result<String, String> {
        self.session.export_step().map_err(|e| e.to_string())
    }

    /// Exports all visible scene meshes as a little-endian binary STL byte buffer.
    ///
    /// # Errors
    ///
    /// Returns a formatted error string if export fails.
    pub fn export_stl(&self) -> Result<Vec<u8>, String> {
        self.session.export_stl_binary().map_err(|e| e.to_string())
    }

    /// Exports all evaluated B-Rep bodies as an IGES 5.3 string.
    ///
    /// # Errors
    ///
    /// Returns a formatted error string if export fails.
    pub fn export_iges(&self) -> Result<String, String> {
        self.session.export_iges().map_err(|e| e.to_string())
    }

    /// Returns the deterministic JSON summary string for the current studio session.
    #[must_use]
    pub fn summary_json(&self) -> String {
        self.session.summary_json().to_string()
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl WebStudioHandle {
    /// Probes WebGPU and falls back to WebGL2 on `canvas`, returning `"WebGPU"`, `"WebGL2"`, or `"CPU"`.
    pub async fn init_gpu(
        &mut self,
        canvas: web_sys::HtmlCanvasElement,
        width: u32,
        height: u32,
    ) -> String {
        match crate::gpu::WebGpuViewport::try_init(canvas, width, height).await {
            Ok(viewport) => {
                let label = viewport.backend_label().to_string();
                self.gpu = Some(viewport);
                label
            }
            Err(_) => {
                self.gpu = None;
                "CPU".to_string()
            }
        }
    }

    /// Renders the 3D scene directly onto the active GPU canvas when not in 2D drawing mode.
    ///
    /// Returns `Ok(true)` when rendered on GPU, or `Ok(false)` when caller should render via CPU.
    ///
    /// # Errors
    ///
    /// Returns a [`JsValue`] error string when GPU surface acquisition or rendering fails.
    pub fn render_gpu_frame(&mut self, width: u32, height: u32) -> Result<bool, JsValue> {
        if self.session.is_drawing_mode() {
            return Ok(false);
        }
        let Some(gpu) = self.gpu.as_mut() else {
            return Ok(false);
        };
        if width == 0 || height == 0 {
            return Err(JsValue::from_str(
                "viewport width and height must be non-zero",
            ));
        }
        let dpr = self.session.dpi_scale();
        let cfg = RenderConfig {
            width,
            height,
            supersample: 1,
            dpi_scale: dpr,
        };
        gpu.render_scene(self.session.scene(), &cfg, dpr)
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(true)
    }
}

fn parse_shading_mode(mode: &str) -> Result<ShadingMode, String> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "shaded_with_edges" | "shaded" => Ok(ShadingMode::ShadedWithEdges),
        "wireframe" => Ok(ShadingMode::Wireframe),
        "hidden_line" | "hiddenline" => Ok(ShadingMode::HiddenLine),
        "zebra" => Ok(ShadingMode::Zebra),
        "curvature" => Ok(ShadingMode::Curvature),
        "draft_angle" | "draft" => Ok(ShadingMode::DraftAngle),
        "realistic_pbr" | "pbr" => Ok(ShadingMode::RealisticPbr),
        other => Err(format!(
            "unknown shading mode '{other}' (expected shaded_with_edges, wireframe, hidden_line, zebra, curvature, draft_angle, realistic_pbr)"
        )),
    }
}

fn parse_theme_mode(theme: &str) -> Result<ThemeMode, String> {
    match theme.trim().to_ascii_lowercase().as_str() {
        "dark" => Ok(ThemeMode::Dark),
        "light" => Ok(ThemeMode::Light),
        other => Err(format!("unknown theme '{other}' (expected dark or light)")),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use serde_json::Value;

    use super::*;

    #[test]
    fn web_studio_handle_roundtrips_json_and_renders_frame() -> Result<(), String> {
        let mut handle = WebStudioHandle::new()?;
        let initial_json: Value =
            serde_json::from_str(&handle.summary_json()).map_err(|e| e.to_string())?;
        assert_eq!(initial_json["revision"], 1);
        let initial_vol = initial_json["volume_mm3"]
            .as_f64()
            .ok_or_else(|| "missing volume_mm3".to_string())?;
        assert!(initial_vol > 0.0);

        let edited_raw = handle.set_parameter("height", "24 mm")?;
        let edited_json: Value = serde_json::from_str(&edited_raw).map_err(|e| e.to_string())?;
        assert_eq!(edited_json["revision"], 2);
        let edited_vol = edited_json["volume_mm3"]
            .as_f64()
            .ok_or_else(|| "missing edited volume_mm3".to_string())?;
        assert!(edited_vol > initial_vol);

        let undone_raw = handle.undo()?;
        let undone_json: Value = serde_json::from_str(&undone_raw).map_err(|e| e.to_string())?;
        let undone_vol = undone_json["volume_mm3"]
            .as_f64()
            .ok_or_else(|| "missing undone volume_mm3".to_string())?;
        assert!((undone_vol - initial_vol).abs() < 1e-6);

        let redone_raw = handle.redo()?;
        let redone_json: Value = serde_json::from_str(&redone_raw).map_err(|e| e.to_string())?;
        let redone_vol = redone_json["volume_mm3"]
            .as_f64()
            .ok_or_else(|| "missing redone volume_mm3".to_string())?;
        assert!((redone_vol - edited_vol).abs() < 1e-6);

        handle.set_shading_mode("wireframe")?;
        handle.set_shading_mode("shaded_with_edges")?;
        handle.orbit(0.3, 0.2);

        let frame = handle.render_rgba_frame(128, 96);
        assert_eq!(frame.len(), 128 * 96 * 4);
        let mut colors: BTreeSet<[u8; 3]> = BTreeSet::new();
        for &[r, g, b, _] in frame.as_chunks::<4>().0 {
            colors.insert([r, g, b]);
        }
        assert!(colors.len() > 8);

        let step = handle.export_step()?;
        assert!(step.contains("ISO-10303-21;"));
        let iges = handle.export_iges()?;
        assert!(iges.contains("S      1"));
        let stl = handle.export_stl()?;
        assert!(stl.len() >= 84);

        let custom_cst = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "param side = 20 mm\n",
            "body 1 \"Cube\"\n",
            "feature 1 box \"Cube\" body=1 {\n",
            "    origin = [0 mm, 0 mm, 0 mm]\n",
            "    width = side\n",
            "    depth = side\n",
            "    height = side\n",
            "}\n",
        );
        let loaded_raw = handle.load_cst(custom_cst)?;
        let loaded_json: Value = serde_json::from_str(&loaded_raw).map_err(|e| e.to_string())?;
        let cube_vol = loaded_json["volume_mm3"]
            .as_f64()
            .ok_or_else(|| "missing cube volume_mm3".to_string())?;
        assert!((cube_vol - 8_000.0).abs() < 1e-3);
        Ok(())
    }

    #[test]
    fn web_studio_handle_samples_viewcube_section_fea_and_drawing() -> Result<(), String> {
        let mut handle = WebStudioHandle::new()?;
        let samples_json: Value =
            serde_json::from_str(&handle.list_samples()).map_err(|e| e.to_string())?;
        let samples = samples_json
            .as_array()
            .ok_or_else(|| "list_samples must return array".to_string())?;
        assert_eq!(samples.len(), 5);

        let loaded_raw = handle.load_sample("fea-l-bracket")?;
        let loaded: Value = serde_json::from_str(&loaded_raw).map_err(|e| e.to_string())?;
        assert_eq!(loaded["sample_id"], "fea-l-bracket");

        handle.snap_view("front")?;
        handle.snap_view("isometric")?;
        handle.fit_all(16.0 / 9.0);
        let vc_cx = 800.0_f32 - 12.0 - 38.0;
        let vc_cy = 12.0_f32 + 38.0;
        assert!(handle.hover_viewcube(vc_cx, vc_cy, 800, 600, 1.0));
        assert!(!handle.hover_viewcube(12.0, 12.0, 800, 600, 1.0));
        assert!(handle.click_viewcube(vc_cx, vc_cy, 800, 600, 1.0));

        handle.set_section_plane(true, "z", 0.0)?;
        handle.set_section_plane(false, "z", 0.0)?;

        let fea_raw = handle.run_fea("von_mises", 1000.0)?;
        let fea: Value = serde_json::from_str(&fea_raw).map_err(|e| e.to_string())?;
        assert!(
            fea["min_fos"]
                .as_f64()
                .is_some_and(|v| v.is_finite() && v > 0.0)
        );
        assert!(
            fea["peak_vm_mpa"]
                .as_f64()
                .is_some_and(|v| v.is_finite() && v > 0.0)
        );
        handle.set_fea_plot_mode("fos")?;
        handle.clear_fea();

        handle.set_theme("light")?;
        handle.set_drawing_mode(true)?;
        let draw_frame = handle.render_rgba_frame(320, 240);
        assert_eq!(draw_frame.len(), 320 * 240 * 4);
        let mut draw_colors: BTreeSet<[u8; 3]> = BTreeSet::new();
        for &[r, g, b, _] in draw_frame.as_chunks::<4>().0 {
            draw_colors.insert([r, g, b]);
        }
        assert!(draw_colors.len() > 8);
        handle.set_drawing_mode(false)?;
        Ok(())
    }

    #[test]
    fn web_studio_handle_light_default_zero_copy_rgba_and_worker_snapshots() -> Result<(), String> {
        let mut handle = WebStudioHandle::new()?;
        assert_eq!(handle.theme(), "light");
        assert_eq!(handle.backend_name(), "CPU");
        assert!(!handle.is_drawing_mode());

        handle.set_theme("dark")?;
        assert_eq!(handle.theme(), "dark");
        let summary: Value =
            serde_json::from_str(&handle.summary_json()).map_err(|e| e.to_string())?;
        assert_eq!(summary["theme"], "dark");

        handle.set_theme("light")?;
        assert_eq!(handle.theme(), "light");

        // Zero-copy RGBA8 render in place reuses persistent allocation for equal/smaller frames.
        assert!(handle.render_rgba_in_place(0, 100).is_err());
        let len_a = handle.render_rgba_in_place(128, 96)?;
        assert_eq!(len_a, 128 * 96 * 4);
        assert_eq!(handle.rgba_len(), len_a);
        let ptr_a = handle.rgba_ptr();
        assert_ne!(ptr_a, 0);

        handle.orbit(0.2, 0.1);
        let len_b = handle.render_rgba_in_place(128, 96)?;
        assert_eq!(len_b, len_a);
        assert_eq!(handle.rgba_ptr(), ptr_a);
        let expected = handle.render_rgba_frame(128, 96);
        assert_eq!(handle.rgba_buf, expected);

        // Worker FEA and drawing sheet JSON snapshot transfer roundtrips.
        let _ = handle.load_sample("fea-l-bracket")?;
        assert_eq!(handle.theme(), "light");
        let _ = handle.run_fea("von_mises", 1000.0)?;
        let fea_json = handle.export_fea_snapshot_json()?;
        handle.set_drawing_mode(true)?;
        assert!(handle.is_drawing_mode());
        let sheet_json = handle.export_drawing_sheet_json()?;

        let mut replica = WebStudioHandle::new()?;
        let cst = handle.export_cst();
        let _ = replica.load_cst(&cst)?;
        assert_eq!(replica.theme(), "light");
        let after_fea: Value = serde_json::from_str(&replica.apply_fea_snapshot_json(&fea_json)?)
            .map_err(|e| e.to_string())?;
        assert!(after_fea["fea"]["min_fos"].as_f64().is_some());

        let after_draw: Value =
            serde_json::from_str(&replica.apply_drawing_sheet_json(&sheet_json)?)
                .map_err(|e| e.to_string())?;
        assert_eq!(after_draw["drawing_mode"], true);
        assert!(replica.is_drawing_mode());

        let _ = replica.apply_fea_snapshot_json("null")?;
        let after_clear: Value =
            serde_json::from_str(&replica.summary_json()).map_err(|e| e.to_string())?;
        assert!(after_clear["fea"].is_null());
        Ok(())
    }
}
