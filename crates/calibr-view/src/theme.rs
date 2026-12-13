//! Dark (default) and Studio Light color token palettes for CAD viewport and overlays.

use serde::{Deserialize, Serialize};

/// Active viewport color theme.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum ThemeMode {
    /// Engineering dark studio theme (default).
    #[default]
    Dark,
    /// High-contrast studio light theme.
    Light,
}

/// Complete color palette in normalized sRGB RGBA `[r, g, b, a]` for viewport rendering.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThemePalette {
    /// Top color of the vertical background gradient.
    pub bg_top: [f32; 4],
    /// Bottom color of the vertical background gradient.
    pub bg_bottom: [f32; 4],
    /// Sharp B-Rep crease edge color.
    pub crease: [f32; 4],
    /// Subtle crease rim highlight color.
    pub rim: [f32; 4],
    /// Smooth G1 tangent edge color.
    pub tangent: [f32; 4],
    /// Pre-selection hover highlight color.
    pub hover: [f32; 4],
    /// Active entity selection highlight color.
    pub select: [f32; 4],
    /// Section cap fill color.
    pub section_cap: [f32; 4],
    /// Section cut outline color.
    pub cut: [f32; 4],
    /// Under-constrained sketch entity color.
    pub sketch_under: [f32; 4],
    /// Fully-constrained sketch entity color.
    pub sketch_full: [f32; 4],
    /// Inconsistent over-constrained sketch entity color.
    pub sketch_inconsistent: [f32; 4],
    /// Redundant over-constrained sketch entity color.
    pub sketch_redundant: [f32; 4],
    /// Broken projected reference entity color.
    pub sketch_broken: [f32; 4],
    /// Construction/reference sketch geometry color (slate).
    pub sketch_construction: [f32; 4],
    /// Closed sketch profile interior tint color.
    pub sketch_profile_fill: [f32; 4],
    /// Diff overlay color for added geometry.
    pub diff_added: [f32; 4],
    /// Diff overlay color for removed geometry.
    pub diff_removed: [f32; 4],
    /// Diff overlay color for modified geometry.
    pub diff_modified: [f32; 4],
    /// Open-surface free boundary edge highlight color (bright magenta).
    pub free_boundary: [f32; 4],
    /// Matte surface fill color used in hidden-line technical mode.
    pub hidden_line_fill: [f32; 4],
    /// Minor reference ground grid line color.
    pub grid_minor: [f32; 4],
    /// Major reference ground grid line color.
    pub grid_major: [f32; 4],
    /// Foreground label and HUD ink color.
    pub text_fg: [f32; 4],
    /// Secondary and muted label text color.
    pub text_muted: [f32; 4],
    /// Primary teal CAD action and parameter accent color.
    pub accent_teal: [f32; 4],
}

/// Converts a `0xRRGGBB` hex color and alpha byte into normalized sRGB `[f32; 4]`.
#[inline]
pub const fn rgba_hex(rgb: u32, alpha: u8) -> [f32; 4] {
    let r = ((rgb >> 16) & 0xFF) as f32 / 255.0;
    let g = ((rgb >> 8) & 0xFF) as f32 / 255.0;
    let b = (rgb & 0xFF) as f32 / 255.0;
    let a = alpha as f32 / 255.0;
    [r, g, b, a]
}

/// Converts an sRGB `[f32; 4]` color into 8-bit `[u8; 4]` RGBA channels.
#[inline]
pub fn f32_to_rgba_u8(c: [f32; 4]) -> [u8; 4] {
    [
        (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
    ]
}

/// Converts a single sRGB channel in `[0.0, 1.0]` to linear light.
#[inline]
pub fn srgb_to_linear_chan(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts a single linear-light channel in `[0.0, 1.0]` to sRGB.
#[inline]
pub fn linear_to_srgb_chan(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Converts an sRGB `[f32; 3]` triplet into linear light `[f32; 3]`.
#[inline]
pub fn srgb_to_linear(rgb: [f32; 3]) -> [f32; 3] {
    [
        srgb_to_linear_chan(rgb[0]),
        srgb_to_linear_chan(rgb[1]),
        srgb_to_linear_chan(rgb[2]),
    ]
}

/// Converts linear light `[f32; 3]` into sRGB `[f32; 3]`.
#[inline]
pub fn linear_to_srgb(rgb: [f32; 3]) -> [f32; 3] {
    [
        linear_to_srgb_chan(rgb[0]),
        linear_to_srgb_chan(rgb[1]),
        linear_to_srgb_chan(rgb[2]),
    ]
}

/// Computes the WCAG 2.1 relative luminance of an sRGB color in `[0.0, 1.0]`.
#[inline]
pub fn relative_luminance(rgb: [f32; 3]) -> f32 {
    let lin = srgb_to_linear(rgb);
    0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
}

/// Computes the WCAG 2.1 contrast ratio (`[1.0, 21.0]`) between two sRGB colors.
#[inline]
pub fn wcag_contrast_ratio(fg: [f32; 4], bg: [f32; 4]) -> f32 {
    let lf = relative_luminance([fg[0], fg[1], fg[2]]);
    let lb = relative_luminance([bg[0], bg[1], bg[2]]);
    let hi = lf.max(lb);
    let lo = lf.min(lb);
    (hi + 0.05) / (lo + 0.05)
}

impl ThemePalette {
    /// Returns the default dark CAD viewport palette.
    #[inline]
    pub const fn dark() -> Self {
        Self {
            bg_top: rgba_hex(0x1B1E24, 255),
            bg_bottom: rgba_hex(0x131519, 255),
            crease: rgba_hex(0x0B0D10, 255),
            rim: rgba_hex(0x9AA6B8, 255),
            tangent: rgba_hex(0x4A5260, 255),
            hover: rgba_hex(0x38BDF8, 255),
            select: rgba_hex(0x0EA5E9, 255),
            section_cap: rgba_hex(0xF59E0B, 255),
            cut: rgba_hex(0xF97316, 255),
            sketch_under: rgba_hex(0x60A5FA, 255),
            sketch_full: rgba_hex(0xF3F4F6, 255),
            sketch_inconsistent: rgba_hex(0xEF4444, 255),
            sketch_redundant: rgba_hex(0xF59E0B, 255),
            sketch_broken: rgba_hex(0xFB7185, 255),
            sketch_construction: rgba_hex(0x94A3B8, 225),
            sketch_profile_fill: rgba_hex(0x06B6D4, 48),
            diff_added: rgba_hex(0x10B981, 255),
            diff_removed: rgba_hex(0xEF4444, 150),
            diff_modified: rgba_hex(0xF59E0B, 255),
            free_boundary: rgba_hex(0xEC4899, 255),
            hidden_line_fill: rgba_hex(0x1E222A, 255),
            grid_minor: rgba_hex(0x2B313B, 140),
            grid_major: rgba_hex(0x3E4756, 200),
            text_fg: rgba_hex(0xE5E7EB, 255),
            text_muted: rgba_hex(0x94A0B2, 255),
            accent_teal: rgba_hex(0x14B8A6, 255),
        }
    }

    /// Returns the studio light CAD viewport palette.
    #[inline]
    pub const fn light() -> Self {
        Self {
            bg_top: rgba_hex(0xF6F8FA, 255),
            bg_bottom: rgba_hex(0xECEFF4, 255),
            crease: rgba_hex(0x111827, 255),
            rim: rgba_hex(0xCBD5E1, 255),
            tangent: rgba_hex(0x475569, 255),
            hover: rgba_hex(0x0284C7, 255),
            select: rgba_hex(0x2563EB, 255),
            section_cap: rgba_hex(0xD97706, 255),
            cut: rgba_hex(0xEA580C, 255),
            sketch_under: rgba_hex(0x2563EB, 255),
            sketch_full: rgba_hex(0x111827, 255),
            sketch_inconsistent: rgba_hex(0xDC2626, 255),
            sketch_redundant: rgba_hex(0xD97706, 255),
            sketch_broken: rgba_hex(0xE11D48, 255),
            sketch_construction: rgba_hex(0x64748B, 225),
            sketch_profile_fill: rgba_hex(0x06B6D4, 42),
            diff_added: rgba_hex(0x059669, 255),
            diff_removed: rgba_hex(0xDC2626, 140),
            diff_modified: rgba_hex(0xD97706, 255),
            free_boundary: rgba_hex(0xDB2777, 255),
            hidden_line_fill: rgba_hex(0xF8FAFC, 255),
            grid_minor: rgba_hex(0xCBD5E1, 150),
            grid_major: rgba_hex(0x94A3B8, 210),
            text_fg: rgba_hex(0x111827, 255),
            text_muted: rgba_hex(0x475569, 255),
            accent_teal: rgba_hex(0x0F766E, 255),
        }
    }

    /// Selects the palette corresponding to `mode`.
    #[inline]
    pub const fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::Dark => Self::dark(),
            ThemeMode::Light => Self::light(),
        }
    }
}

/// Returns `(base_face_rgb, border_rgba, label_rgba)` for ViewCube rendering in `theme`.
#[inline]
pub(crate) const fn viewcube_colors(theme: ThemeMode) -> ([f32; 3], [f32; 4], [f32; 4]) {
    match theme {
        ThemeMode::Dark => (
            [0.22_f32, 0.25, 0.30],
            ThemePalette::dark().rim,
            ThemePalette::dark().text_fg,
        ),
        ThemeMode::Light => (
            [0.88_f32, 0.91, 0.95],
            rgba_hex(0x64748B, 255),
            rgba_hex(0x0F172A, 255),
        ),
    }
}

/// Returns `(pill_bg_rgba, pill_border_rgba, text_rgba)` for `DimensionCallout` pills,
/// enforcing WCAG AA `>= 4.5:1` foreground contrast against the pill surface.
#[inline]
pub(crate) fn callout_pill_colors(
    theme: ThemeMode,
    requested_fg: [f32; 4],
) -> ([f32; 4], [f32; 4], [f32; 4]) {
    let (pill_bg, pill_border, fallback_fg) = match theme {
        ThemeMode::Dark => (
            rgba_hex(0x0F141C, 224),
            [0.78_f32, 0.84, 0.92, 0.45],
            rgba_hex(0xF8FAFC, 255),
        ),
        ThemeMode::Light => (
            rgba_hex(0xFFFFFF, 240),
            rgba_hex(0x94A3B8, 220),
            rgba_hex(0x0F172A, 255),
        ),
    };
    let text_col = if wcag_contrast_ratio(requested_fg, pill_bg) >= 4.5 {
        requested_fg
    } else {
        fallback_fg
    };
    (pill_bg, pill_border, text_col)
}

/// Returns `(max_rgba, min_rgba)` tick label colors for the FEA scalar colorbar in `theme`.
#[inline]
pub(crate) const fn colorbar_extremum_colors(theme: ThemeMode) -> ([f32; 4], [f32; 4]) {
    match theme {
        ThemeMode::Dark => ([0.98, 0.34, 0.30, 1.0], [0.32, 0.66, 0.98, 1.0]),
        ThemeMode::Light => (rgba_hex(0xB91C1C, 255), rgba_hex(0x1D4ED8, 255)),
    }
}

impl Default for ThemePalette {
    #[inline]
    fn default() -> Self {
        Self::dark()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_mode_tokens_meet_wcag_aa_contrast_and_hidden_line_fills() {
        let dark = ThemePalette::dark();
        let light = ThemePalette::light();
        let white = rgba_hex(0xFFFFFF, 255);

        assert_eq!(dark.hidden_line_fill, rgba_hex(0x1E222A, 255));
        assert_eq!(light.hidden_line_fill, rgba_hex(0xF8FAFC, 255));
        assert_eq!(light.text_muted, rgba_hex(0x475569, 255));
        assert_eq!(light.accent_teal, rgba_hex(0x0F766E, 255));

        assert!(wcag_contrast_ratio(light.text_fg, white) > 4.5);
        assert!(wcag_contrast_ratio(light.text_muted, white) > 4.5);
        assert!(wcag_contrast_ratio(light.accent_teal, white) >= 5.1);
        assert!(wcag_contrast_ratio(light.text_muted, light.bg_top) > 4.5);
        assert!(wcag_contrast_ratio(light.accent_teal, light.bg_top) > 4.5);
        assert!(wcag_contrast_ratio(light.accent_teal, light.bg_bottom) > 4.5);

        let (max_light, min_light) = colorbar_extremum_colors(ThemeMode::Light);
        let light_card = rgba_hex(0xFAFAFC, 255);
        assert!(wcag_contrast_ratio(max_light, light_card) >= 4.5);
        assert!(wcag_contrast_ratio(min_light, light_card) >= 4.5);

        let (pill_light_bg, _, pill_light_fg) =
            callout_pill_colors(ThemeMode::Light, light.text_fg);
        assert!(wcag_contrast_ratio(pill_light_fg, pill_light_bg) >= 4.5);
        let (pill_dark_bg, _, pill_dark_fg) = callout_pill_colors(ThemeMode::Dark, dark.text_fg);
        assert!(wcag_contrast_ratio(pill_dark_fg, pill_dark_bg) >= 4.5);

        let (vc_face, vc_border, vc_lbl) = viewcube_colors(ThemeMode::Light);
        assert!(wcag_contrast_ratio(vc_lbl, [vc_face[0], vc_face[1], vc_face[2], 1.0]) >= 4.5);
        assert_eq!(vc_border, rgba_hex(0x64748B, 255));
    }
}
