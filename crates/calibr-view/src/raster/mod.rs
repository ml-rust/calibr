//! Pure-Rust supersampled RGBA8 CAD viewport rasterizer, PNG export, and SSIM comparison.

mod drawing;
mod framebuffer;
mod mesh;
mod overlays;

pub use framebuffer::{CpuRasterScratch, RenderConfig, RenderedFrame};
pub use mesh::{render_scene, render_scene_rgba8_into};
pub use overlays::{ViewCubeHit, ViewCubeRegion, hit_test_viewcube, hit_test_viewcube_region};

#[cfg(test)]
use framebuffer::rgba_to_luminance;

#[cfg(test)]
use crate::camera::ProjectionMode;
#[cfg(test)]
use crate::error::ViewError;
#[cfg(test)]
use crate::overlay::{OverlayPrimitive, OverlayScene};
#[cfg(test)]
use crate::scene::{
    CadScene, DrawingBalloon, DrawingBomTable, DrawingDatumTag, DrawingDetailMarker, DrawingDim2d,
    DrawingGdtFrame, DrawingSectionMarker, DrawingSheetRender, DrawingViewRender, FeaPlotMode,
    ScalarColorbar, ShadingMode,
};
#[cfg(test)]
use crate::theme::{ThemeMode, ThemePalette};

#[cfg(test)]
mod tests;
