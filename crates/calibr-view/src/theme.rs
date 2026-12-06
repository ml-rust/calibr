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
            sketch_profile_fill: rgba_hex(0x06B6D4, 48),
            diff_added: rgba_hex(0x10B981, 255),
            diff_removed: rgba_hex(0xEF4444, 150),
            diff_modified: rgba_hex(0xF59E0B, 255),
            free_boundary: rgba_hex(0xEC4899, 255),
            hidden_line_fill: rgba_hex(0x20242C, 255),
            grid_minor: rgba_hex(0x2B313B, 140),
            grid_major: rgba_hex(0x3E4756, 200),
            text_fg: rgba_hex(0xE5E7EB, 255),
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
            tangent: rgba_hex(0x64748B, 255),
            hover: rgba_hex(0x0284C7, 255),
            select: rgba_hex(0x2563EB, 255),
            section_cap: rgba_hex(0xD97706, 255),
            cut: rgba_hex(0xEA580C, 255),
            sketch_under: rgba_hex(0x2563EB, 255),
            sketch_full: rgba_hex(0x111827, 255),
            sketch_inconsistent: rgba_hex(0xDC2626, 255),
            sketch_redundant: rgba_hex(0xD97706, 255),
            sketch_broken: rgba_hex(0xE11D48, 255),
            sketch_profile_fill: rgba_hex(0x06B6D4, 42),
            diff_added: rgba_hex(0x059669, 255),
            diff_removed: rgba_hex(0xDC2626, 140),
            diff_modified: rgba_hex(0xD97706, 255),
            free_boundary: rgba_hex(0xDB2777, 255),
            hidden_line_fill: rgba_hex(0xF8FAFC, 255),
            grid_minor: rgba_hex(0xCBD5E1, 150),
            grid_major: rgba_hex(0x94A3B8, 210),
            text_fg: rgba_hex(0x111827, 255),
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

impl Default for ThemePalette {
    #[inline]
    fn default() -> Self {
        Self::dark()
    }
}
