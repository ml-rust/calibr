//! JSON and byte-buffer bridge wrapping [`StudioCoreSession`] for browser and `wasm32` hosts.

use calibr_studio_core::{ShadingMode, StudioCoreSession};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::wasm_bindgen;

/// Browser- and `wasm32`-ready studio session handle exposing JSON summaries,
/// RGBA8 software frames, and STEP/IGES/STL byte exports.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[derive(Debug, Clone)]
pub struct WebStudioHandle {
    session: StudioCoreSession,
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl WebStudioHandle {
    /// Creates a new browser studio handle initialized with the default parametric bracket.
    ///
    /// # Errors
    ///
    /// Returns a formatted error string if default bracket construction fails.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(constructor))]
    pub fn new() -> Result<Self, String> {
        let session = StudioCoreSession::new_bracket().map_err(|e| e.to_string())?;
        Ok(Self { session })
    }

    /// Replaces the active document from a `.calibr` CST source string and returns the new summary JSON.
    ///
    /// # Errors
    ///
    /// Returns a formatted error string if parsing or evaluation fails.
    pub fn load_cst(&mut self, src: &str) -> Result<String, String> {
        let session = StudioCoreSession::from_cst(src).map_err(|e| e.to_string())?;
        self.session = session;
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
    pub fn render_rgba_frame(&self, width: u32, height: u32) -> Vec<u8> {
        self.session.render_rgba8(width, height)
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
}
