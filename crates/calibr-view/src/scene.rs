//! Multi-body CAD scene state, engineering materials, shading modes, diff tags, and selection.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};

use cadr::brep::{
    BrepError, BrepModel, EdgeId, FaceId, RenderMeshF32, ShellId, SolidId, Surface,
    TessellatedEdge, TessellatedMesh, TessellationLod, VertexId,
};
use calibr_model::BodyId;
use serde::{Deserialize, Serialize};

use crate::camera::{OrbitCamera, dot3};
use crate::error::ViewError;
use crate::pbr::HdriEnvironment;
use crate::section::SectionSet;
use crate::theme::ThemeMode;

static NEXT_GEOMETRY_REVISION: AtomicU64 = AtomicU64::new(1);

/// Returns the next strictly monotonic geometry revision identifier for [`SceneBody`].
#[inline]
#[must_use]
pub fn next_geometry_revision() -> u64 {
    NEXT_GEOMETRY_REVISION.fetch_add(1, Ordering::Relaxed)
}

/// Computes the finite axis-aligned bounding box `([min], [max])` of `mesh`.
#[must_use]
pub(crate) fn compute_mesh_aabb(mesh: &TessellatedMesh) -> Option<([f64; 3], [f64; 3])> {
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut any = false;
    for &p in &mesh.welded_positions {
        if p.iter().all(|v| v.is_finite()) {
            any = true;
            for k in 0..3 {
                bmin[k] = bmin[k].min(p[k]);
                bmax[k] = bmax[k].max(p[k]);
            }
        }
    }
    if any && bmin.iter().all(|v| v.is_finite()) && bmax.iter().all(|v| v.is_finite()) {
        Some((bmin, bmax))
    } else {
        None
    }
}

/// Visual shading modes supported by the CAD viewport.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum ShadingMode {
    /// Matte dual-lobe PBR shading with crisp analytic B-Rep crease edges.
    #[default]
    ShadedWithEdges,
    /// Wireframe B-Rep edges only.
    Wireframe,
    /// Technical hidden-line removed view with matte surface occlusion.
    HiddenLine,
    /// View-dependent zebra reflection stripes for G1/G2 continuity inspection.
    Zebra,
    /// Surface curvature colormap derived from normal variation.
    Curvature,
    /// Draft angle analysis relative to the scene pull direction.
    DraftAngle,
    /// Physically based Cook-Torrance GGX shading with HDRI IBL, ACES tone mapping, and SSAO.
    RealisticPbr,
}

/// Generic diff classification tag for 3D model revision overlays.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum DiffTag {
    /// Geometry unchanged between revisions.
    #[default]
    Unchanged,
    /// Geometry added in the target revision.
    Added,
    /// Geometry removed from the base revision.
    Removed,
    /// Geometry modified between revisions.
    Modified,
}

/// Translucent ghost-diff tinting for `dry_run` preview bodies in CPU and GPU render passes.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum DiffHighlight {
    /// Standard body shading with no ghost-diff tint.
    #[default]
    None,
    /// Translucent green (`[0.18, 0.82, 0.45]`, `opacity = 0.42`) ghost preview for added bodies.
    Added,
    /// Translucent red (`[0.92, 0.25, 0.25]`, `opacity = 0.35`) ghost preview for removed bodies.
    Removed,
}

#[inline]
const fn default_ior() -> f32 {
    1.5
}

#[inline]
const fn default_transmission() -> f32 {
    0.0
}

#[inline]
const fn default_clearcoat() -> f32 {
    0.0
}

#[inline]
const fn default_clearcoat_roughness() -> f32 {
    0.1
}

#[inline]
const fn default_anisotropy() -> f32 {
    0.0
}

/// Physically based surface appearance parameters for engineering materials.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DisplayMaterial {
    /// Linear-like sRGB surface albedo `[r, g, b]` in `[0.0, 1.0]`.
    pub base_rgb: [f32; 3],
    /// Metallic factor in `[0.0, 1.0]`.
    pub metallic: f32,
    /// Perceptual surface roughness in `[0.04, 1.0]`.
    pub roughness: f32,
    /// Surface opacity in `[0.0, 1.0]` (`< 1.0` enables translucent X-ray rendering).
    pub opacity: f32,
    /// Index of refraction for dielectric Fresnel reflectance and transmission (default `1.5`).
    #[serde(default = "default_ior")]
    pub ior: f32,
    /// Dielectric light transmission factor in `[0.0, 1.0]` (default `0.0`).
    #[serde(default = "default_transmission")]
    pub transmission: f32,
    /// Clearcoat dielectric top-layer weight in `[0.0, 1.0]` (default `0.0`).
    #[serde(default = "default_clearcoat")]
    pub clearcoat: f32,
    /// Perceptual roughness of the clearcoat layer in `[0.0, 1.0]` (default `0.1`).
    #[serde(default = "default_clearcoat_roughness")]
    pub clearcoat_roughness: f32,
    /// Surface specular anisotropy in `[-1.0, 1.0]` (default `0.0`).
    #[serde(default = "default_anisotropy")]
    pub anisotropy: f32,
}

impl DisplayMaterial {
    /// Machined 6061/7075 aluminum preset.
    #[inline]
    pub const fn aluminum() -> Self {
        Self {
            base_rgb: [0.76, 0.78, 0.81],
            metallic: 0.85,
            roughness: 0.32,
            opacity: 1.0,
            ior: default_ior(),
            transmission: default_transmission(),
            clearcoat: default_clearcoat(),
            clearcoat_roughness: default_clearcoat_roughness(),
            anisotropy: default_anisotropy(),
        }
    }

    /// Cold-rolled structural steel preset.
    #[inline]
    pub const fn steel() -> Self {
        Self {
            base_rgb: [0.58, 0.61, 0.65],
            metallic: 0.88,
            roughness: 0.38,
            opacity: 1.0,
            ior: default_ior(),
            transmission: default_transmission(),
            clearcoat: default_clearcoat(),
            clearcoat_roughness: default_clearcoat_roughness(),
            anisotropy: default_anisotropy(),
        }
    }

    /// Free-machining C360 brass preset.
    #[inline]
    pub const fn brass() -> Self {
        Self {
            base_rgb: [0.85, 0.68, 0.30],
            metallic: 0.90,
            roughness: 0.30,
            opacity: 1.0,
            ior: default_ior(),
            transmission: default_transmission(),
            clearcoat: default_clearcoat(),
            clearcoat_roughness: default_clearcoat_roughness(),
            anisotropy: default_anisotropy(),
        }
    }

    /// Blue anodized aluminum preset.
    #[inline]
    pub const fn anodized_blue() -> Self {
        Self {
            base_rgb: [0.16, 0.42, 0.72],
            metallic: 0.72,
            roughness: 0.34,
            opacity: 1.0,
            ior: default_ior(),
            transmission: default_transmission(),
            clearcoat: default_clearcoat(),
            clearcoat_roughness: default_clearcoat_roughness(),
            anisotropy: default_anisotropy(),
        }
    }

    /// Slate anodized aluminum preset.
    #[inline]
    pub const fn anodized_slate() -> Self {
        Self {
            base_rgb: [0.32, 0.36, 0.42],
            metallic: 0.60,
            roughness: 0.42,
            opacity: 1.0,
            ior: default_ior(),
            transmission: default_transmission(),
            clearcoat: default_clearcoat(),
            clearcoat_roughness: default_clearcoat_roughness(),
            anisotropy: default_anisotropy(),
        }
    }

    /// Matte grey cast iron preset.
    #[inline]
    pub const fn cast_iron() -> Self {
        Self {
            base_rgb: [0.24, 0.25, 0.27],
            metallic: 0.45,
            roughness: 0.68,
            opacity: 1.0,
            ior: default_ior(),
            transmission: default_transmission(),
            clearcoat: default_clearcoat(),
            clearcoat_roughness: default_clearcoat_roughness(),
            anisotropy: default_anisotropy(),
        }
    }

    /// Matte technical ceramic / clay inspection preset.
    #[inline]
    pub const fn ceramic_white() -> Self {
        Self {
            base_rgb: [0.90, 0.92, 0.94],
            metallic: 0.0,
            roughness: 0.30,
            opacity: 1.0,
            ior: default_ior(),
            transmission: default_transmission(),
            clearcoat: default_clearcoat(),
            clearcoat_roughness: default_clearcoat_roughness(),
            anisotropy: default_anisotropy(),
        }
    }

    /// Translucent X-ray overlay preset for occluded bodies and reference envelopes.
    #[inline]
    pub const fn translucent_xray() -> Self {
        Self {
            base_rgb: [0.42, 0.72, 0.94],
            metallic: 0.05,
            roughness: 0.35,
            opacity: 0.28,
            ior: default_ior(),
            transmission: default_transmission(),
            clearcoat: default_clearcoat(),
            clearcoat_roughness: default_clearcoat_roughness(),
            anisotropy: default_anisotropy(),
        }
    }

    /// Optically clear crown glass preset (`ior = 1.52`, `transmission = 0.92`, `roughness = 0.02`).
    #[inline]
    pub const fn clear_glass() -> Self {
        Self {
            base_rgb: [0.98, 0.99, 1.0],
            metallic: 0.0,
            roughness: 0.02,
            opacity: 1.0,
            ior: 1.52,
            transmission: 0.92,
            clearcoat: 0.0,
            clearcoat_roughness: default_clearcoat_roughness(),
            anisotropy: default_anisotropy(),
        }
    }

    /// Glossy metallic red automotive clearcoat paint preset (`clearcoat = 0.9`, `clearcoat_roughness = 0.04`).
    #[inline]
    pub const fn car_paint_red() -> Self {
        Self {
            base_rgb: [0.78, 0.06, 0.08],
            metallic: 0.35,
            roughness: 0.28,
            opacity: 1.0,
            ior: default_ior(),
            transmission: 0.0,
            clearcoat: 0.9,
            clearcoat_roughness: 0.04,
            anisotropy: default_anisotropy(),
        }
    }
}

impl Default for DisplayMaterial {
    #[inline]
    fn default() -> Self {
        Self::aluminum()
    }
}

/// 3D world-space colored line segment for sketch, measure, load-arrow, or support overlays.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OverlayLine3d {
    /// World-space start point in mm.
    pub start: [f64; 3],
    /// World-space end point in mm.
    pub end: [f64; 3],
    /// Normalized sRGB RGBA color.
    pub color: [f32; 4],
}

/// Shaded 3D world-space overlay triangle mesh for FEA glyphs and translucent face tints.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OverlayMesh3d {
    /// World-space vertex positions in mm.
    pub positions: Vec<[f64; 3]>,
    /// Per-vertex surface normals.
    pub normals: Vec<[f32; 3]>,
    /// Triangle index triples into `positions` and `normals`.
    pub indices: Vec<[u32; 3]>,
    /// Normalized sRGB RGBA color (`alpha >= 0.99` opaque, `< 0.99` translucent).
    pub color: [f32; 4],
}

/// Scalar field legend metadata for FEA stress or displacement contour plots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScalarColorbar {
    /// Header title (for example `"VON MISES"`).
    pub title: String,
    /// Engineering unit label (for example `"MPa"`).
    pub unit: String,
    /// Lower bound mapped to cool blue (`0.0`).
    pub min_val: f32,
    /// Upper bound mapped to hot red (`1.0`).
    pub max_val: f32,
    /// Optional minimum safety factor badge (`SF`).
    pub safety_factor: Option<f32>,
}

/// FEA post-processing scalar plot mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum FeaPlotMode {
    /// Von Mises equivalent stress contour plot.
    #[default]
    VonMises,
    /// Total displacement magnitude contour plot.
    Displacement,
    /// Safety factor plot mapped through [`colormap_fos`].
    FactorOfSafety,
    /// Maximum principal stress contour plot.
    PrincipalMax,
    /// Steady-state nodal temperature contour plot in degrees Celsius.
    Temperature,
    /// SIMP topology optimization relative density contour plot.
    Density,
    /// Equivalent plastic strain contour plot.
    PlasticStrain,
}

#[inline]
const fn default_iso_clip_max() -> f64 {
    f64::INFINITY
}

fn deserialize_iso_clip_max<'de, D>(deserializer: D) -> Result<f64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<f64>::deserialize(deserializer)?.unwrap_or(f64::INFINITY))
}

/// SolidWorks-grade FEA post-processing configuration attached to [`CadScene`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FeaPostConfig {
    /// Active FEA scalar plot mode.
    pub plot_mode: FeaPlotMode,
    /// Factor-of-safety threshold separating unsafe (`< threshold`) from marginal/safe regions.
    pub fos_threshold: f64,
    /// When `true`, skips triangles whose mean vertex scalar falls outside `[iso_clip_min, iso_clip_max]`.
    pub iso_clip_enabled: bool,
    /// Inclusive lower bound for ISO clipping.
    pub iso_clip_min: f64,
    /// Inclusive upper bound for ISO clipping.
    #[serde(
        default = "default_iso_clip_max",
        deserialize_with = "deserialize_iso_clip_max"
    )]
    pub iso_clip_max: f64,
    /// Deformation exaggeration scale factor (`0.0` disables deformation).
    pub deform_scale: f64,
    /// Deformation animation phase in `0.0..=1.0`.
    pub deform_phase: f64,
}

impl Default for FeaPostConfig {
    #[inline]
    fn default() -> Self {
        Self {
            plot_mode: FeaPlotMode::VonMises,
            fos_threshold: 2.0,
            iso_clip_enabled: false,
            iso_clip_min: 0.0,
            iso_clip_max: f64::INFINITY,
            deform_scale: 0.0,
            deform_phase: 1.0,
        }
    }
}

/// Maps a Factor of Safety value `fos` relative to `threshold` into an sRGB `[r, g, b]` color.
///
/// - `fos < threshold`: vivid red (`[0.92, 0.16, 0.16]`) to orange (`[0.96, 0.55, 0.12]`)
/// - `threshold <= fos < 2.0 * threshold`: amber (`[0.95, 0.78, 0.14]`) to green (`[0.18, 0.72, 0.36]`)
/// - `fos >= 2.0 * threshold`: cool teal/blue (`[0.14, 0.58, 0.84]`)
#[inline]
#[must_use]
pub fn colormap_fos(fos: f64, threshold: f64) -> [f32; 3] {
    if !fos.is_finite() {
        return if fos.is_sign_positive() {
            [0.14, 0.58, 0.84]
        } else {
            [0.92, 0.16, 0.16]
        };
    }
    let thresh = if threshold.is_finite() && threshold > 1e-6 {
        threshold
    } else {
        1.0
    };
    if fos < thresh {
        let t = (fos / thresh).clamp(0.0, 1.0) as f32;
        [
            0.92 + t * (0.96 - 0.92),
            0.16 + t * (0.55 - 0.16),
            0.16 + t * (0.12 - 0.16),
        ]
    } else if fos < 2.0 * thresh {
        let t = ((fos - thresh) / thresh).clamp(0.0, 1.0) as f32;
        [
            0.95 + t * (0.18 - 0.95),
            0.78 + t * (0.72 - 0.78),
            0.14 + t * (0.36 - 0.14),
        ]
    } else {
        [0.14, 0.58, 0.84]
    }
}

/// Engineering FEA contour colormap (Deep Blue -> Cyan -> Green -> Yellow -> Orange -> Red).
#[inline]
#[must_use]
pub(crate) fn fea_colormap_srgb(t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    let stops: [(f32, [f32; 3]); 6] = [
        (0.00, [0.11, 0.30, 0.85]),
        (0.22, [0.02, 0.72, 0.83]),
        (0.46, [0.13, 0.78, 0.38]),
        (0.68, [0.98, 0.82, 0.10]),
        (0.85, [0.98, 0.45, 0.09]),
        (1.00, [0.92, 0.16, 0.16]),
    ];
    for w in stops.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if t <= t1 {
            let u = ((t - t0) / (t1 - t0).max(1e-6)).clamp(0.0, 1.0);
            return [
                c0[0] + u * (c1[0] - c0[0]),
                c0[1] + u * (c1[1] - c0[1]),
                c0[2] + u * (c1[2] - c0[2]),
            ];
        }
    }
    stops[5].1
}

/// Evaluates the sRGB color for an FEA scalar value using `fea_post` mode and optional `legend`.
#[inline]
#[must_use]
pub(crate) fn eval_fea_scalar_srgb(
    scalar_val: f32,
    fea_post: &FeaPostConfig,
    legend: Option<&ScalarColorbar>,
) -> [f32; 3] {
    if fea_post.plot_mode == FeaPlotMode::FactorOfSafety {
        colormap_fos(f64::from(scalar_val), fea_post.fos_threshold)
    } else if let Some(legend) = legend {
        let denom_s = (legend.max_val - legend.min_val).max(1e-6);
        let t_s = ((scalar_val - legend.min_val) / denom_s).clamp(0.0, 1.0);
        fea_colormap_srgb(t_s)
    } else {
        fea_colormap_srgb(scalar_val.clamp(0.0, 1.0))
    }
}

/// Computes the `ScalarColorbar` SF badge label and `(fill, border, text)` sRGB RGBA colors
/// by comparing `safety_factor` against `fos_threshold` (falling back to `2.0` if non-finite or `<= 0`).
#[must_use]
pub(crate) fn scalar_colorbar_sf_badge(
    safety_factor: f32,
    fos_threshold: f64,
) -> (String, [f32; 4], [f32; 4], [f32; 4]) {
    let limit = if fos_threshold.is_finite() && fos_threshold > 0.0 {
        fos_threshold
    } else {
        2.0
    };
    let pass = safety_factor.is_finite() && f64::from(safety_factor) >= limit;
    if pass {
        (
            format!("SF: {safety_factor:.2} PASS"),
            [0.08, 0.36, 0.22, 0.90],
            [0.24, 0.82, 0.52, 0.95],
            [0.92, 0.99, 0.94, 1.0],
        )
    } else {
        (
            format!("SF: {safety_factor:.2} FAIL"),
            [0.54, 0.10, 0.14, 0.90],
            [0.92, 0.28, 0.30, 0.95],
            [0.99, 0.92, 0.92, 1.0],
        )
    }
}

/// Linear, diameter, or radius dimension drawn inside a 2D orthographic drawing view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrawingDim2d {
    /// First witness anchor in view-local mm.
    pub a_mm: [f64; 2],
    /// Second witness anchor in view-local mm.
    pub b_mm: [f64; 2],
    /// Dimension line offset or leader elbow point in view-local mm.
    pub dim_pt_mm: [f64; 2],
    /// Formatted engineering dimension text (for example `"80.0"`, `"Ø16.0"`, `"R6.0"`).
    pub label: String,
    /// Draws a single leader arrow from `a_mm` to `dim_pt_mm` when `true`, or a dual-arrow linear dimension when `false`.
    pub is_leader: bool,
}

/// Section cutting-plane line and directional arrows drawn on a parent view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrawingSectionMarker {
    /// Cut line start endpoint in view-local mm.
    pub a_mm: [f64; 2],
    /// Cut line end endpoint in view-local mm.
    pub b_mm: [f64; 2],
    /// Viewing direction vector in view-local 2D coordinates.
    pub view_dir_2d: [f64; 2],
    /// Section identifier letter (for example `"A"`).
    pub label: String,
}

/// Circular detail view crop boundary and callout drawn on a parent view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrawingDetailMarker {
    /// Circle center `[x, y]` in view-local mm.
    pub center_mm: [f64; 2],
    /// Crop circle radius in view-local mm.
    pub radius_mm: f64,
    /// Detail identifier label (for example `"DETAIL A"`).
    pub label: String,
}

/// GD&T Feature Control Frame rendered with leader arrow and multi-cell tolerance compartments.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrawingGdtFrame {
    /// Leader arrow target `[x, y]` in view-local mm.
    pub target_mm: [f64; 2],
    /// Top-left frame origin `[x, y]` in view-local mm.
    pub box_mm: [f64; 2],
    /// Ordered compartment strings (symbol, tolerance, datum refs).
    pub cells: Vec<String>,
}

/// ISO/ASME datum feature triangle and letter box rendered on a view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrawingDatumTag {
    /// Base triangle attachment point `[x, y]` in view-local mm.
    pub anchor_mm: [f64; 2],
    /// Datum square box center `[x, y]` in view-local mm.
    pub box_mm: [f64; 2],
    /// Datum identifier letter (for example `"A"`).
    pub letter: String,
}

/// Numbered BOM item balloon with leader line anchored to a component in the view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrawingBalloon {
    /// Target attachment point `[x, y]` on the component in view-local mm.
    pub target_mm: [f64; 2],
    /// Balloon circle center `[x, y]` in view-local mm.
    pub center_mm: [f64; 2],
    /// One-based BOM item number printed inside the balloon.
    pub item_no: u32,
}

/// Paper-space Bill-of-Materials table rendered above or beside the title block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrawingBomTable {
    /// Table title header (for example `"BILL OF MATERIALS"`).
    pub title: String,
    /// Column header labels (for example `["ITEM", "PART NO", "DESCRIPTION", "QTY"]`).
    pub headers: Vec<String>,
    /// Ordered table rows matching [`Self::headers`].
    pub rows: Vec<Vec<String>>,
}

/// Projected 2D view placed on a paper-space engineering drawing sheet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrawingViewRender {
    /// View title printed below the view (for example `"FRONT"`, `"TOP"`, `"RIGHT"`, `"ISO"`).
    pub label: String,
    /// Normalized placement box `[x0, y0, x1, y1]` inside the sheet drawing frame (`0.0..=1.0`).
    pub rect_norm: [f32; 4],
    /// Solid visible outline segments in view-local mm.
    pub visible_segments: Vec<([f64; 2], [f64; 2])>,
    /// Dashed hidden-line segments in view-local mm.
    pub hidden_segments: Vec<([f64; 2], [f64; 2])>,
    /// Dash-dot chain centerline segments in view-local mm.
    pub center_segments: Vec<([f64; 2], [f64; 2])>,
    /// Thin section cross-hatch segments in view-local mm.
    #[serde(default)]
    pub hatch_segments: Vec<([f64; 2], [f64; 2])>,
    /// View-local axis-aligned bounds `(min_xy, max_xy)` in mm.
    pub bounds_mm: ([f64; 2], [f64; 2]),
    /// Engineering dimension annotations in view-local mm.
    pub dimensions: Vec<DrawingDim2d>,
    /// Section cut markers drawn on this view.
    #[serde(default)]
    pub section_markers: Vec<DrawingSectionMarker>,
    /// Circular detail markers drawn on this view.
    #[serde(default)]
    pub detail_markers: Vec<DrawingDetailMarker>,
    /// GD&T feature control frames anchored to this view.
    #[serde(default)]
    pub gdt_frames: Vec<DrawingGdtFrame>,
    /// Datum feature tags anchored to this view.
    #[serde(default)]
    pub datum_tags: Vec<DrawingDatumTag>,
    /// BOM item balloons anchored to this view.
    #[serde(default)]
    pub balloons: Vec<DrawingBalloon>,
    /// Whether this view participates in the shared orthographic scale (`false` for reference ISO).
    pub use_shared_scale: bool,
}

/// ISO A3 engineering drawing title block metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrawingTitleBlock {
    /// Part or assembly drawing title.
    pub title: String,
    /// Material specification.
    pub material: String,
    /// Drawing scale string (for example `"1:1"`).
    pub scale: String,
    /// Drawing unit string (for example `"MM"`).
    pub units: String,
    /// Revision code (for example `"A"`).
    pub rev: String,
    /// Sheet pagination (for example `"1/1"`).
    pub sheet: String,
    /// Draws third-angle projection symbol when `true` (or first-angle when `false`).
    pub third_angle: bool,
}

/// Complete 2D orthographic multi-view engineering drawing sheet rendered in paper space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrawingSheetRender {
    /// Ordered projected views on the sheet.
    pub views: Vec<DrawingViewRender>,
    /// Bottom-right ISO title block.
    pub title_block: DrawingTitleBlock,
    /// Extra bottom margin in logical pixels reserved for UI sheet tabs and command bar.
    pub bottom_inset_px: f32,
    /// Optional paper-space BOM table rendered above the title block.
    #[serde(default)]
    pub bom_table: Option<DrawingBomTable>,
    /// Sheet size tag displayed on the border (for example `"A3"`, `"A4"`).
    #[serde(default)]
    pub sheet_size_label: String,
}

/// Tessellated B-Rep solid or open surface body stored inside a [`CadScene`].
#[derive(Debug, Clone, PartialEq)]
pub struct SceneBody {
    /// Stable body identifier.
    pub id: BodyId,
    /// Human-readable body label.
    pub name: String,
    /// Exact `f64` watertight mesh with topological face, edge, and vertex provenance.
    pub mesh: TessellatedMesh,
    /// Relative-to-eye `f32` GPU render buffers matching `mesh`.
    pub render_mesh: RenderMeshF32,
    /// Surface display material.
    pub material: DisplayMaterial,
    /// Diff classification tag for visual revision comparison.
    pub diff_tag: DiffTag,
    /// Translucent ghost-diff highlight override for `dry_run` previews.
    pub diff_highlight: DiffHighlight,
    /// Visibility toggle.
    pub visible: bool,
    /// Fastener flag allowing section views to skip cutting standard hardware.
    pub is_fastener: bool,
    /// Marks open sheet/shell bodies whose free boundary edges are highlighted in magenta.
    pub is_open_surface: bool,
    /// Unmatched free boundary edges (`(a, b)`) highlighted on open surfaces.
    pub open_boundary_edges: Vec<([f64; 3], [f64; 3])>,
    /// Smooth same-face periodic UV seam edges omitted from display edges.
    pub seam_edges: BTreeSet<EdgeId>,
    /// Optional per-vertex scalar field (parallel to `mesh.welded_positions`) for FEA contour shading.
    pub vertex_scalars: Option<Vec<f32>>,
    /// Strictly monotonic revision bumped whenever mesh geometry, render buffers, or scalars change.
    pub geometry_revision: u64,
    /// Cached axis-aligned bounding box `([min], [max])` derived from `mesh`.
    pub local_aabb: Option<([f64; 3], [f64; 3])>,
}

impl SceneBody {
    /// Creates a [`SceneBody`] from an already-tessellated `mesh`, computing its cached
    /// [`Self::local_aabb`] and assigning a fresh monotonic [`Self::geometry_revision`].
    #[must_use]
    pub fn from_mesh(
        id: BodyId,
        name: impl Into<String>,
        mesh: TessellatedMesh,
        origin_shift: [f64; 3],
        material: DisplayMaterial,
        is_fastener: bool,
    ) -> Self {
        let render_mesh = mesh.to_render_buffers(origin_shift);
        let open_boundary_edges = detect_open_boundary_edges(&mesh);
        let seam_edges = detect_seam_edges(&mesh);
        let is_open_surface = !open_boundary_edges.is_empty();
        let local_aabb = compute_mesh_aabb(&mesh);
        Self {
            id,
            name: name.into(),
            mesh,
            render_mesh,
            material,
            diff_tag: DiffTag::Unchanged,
            diff_highlight: DiffHighlight::None,
            visible: true,
            is_fastener,
            is_open_surface,
            open_boundary_edges,
            seam_edges,
            vertex_scalars: None,
            geometry_revision: next_geometry_revision(),
            local_aabb,
        }
    }

    /// Bumps [`Self::geometry_revision`] monotonically and recomputes [`Self::local_aabb`] from [`Self::mesh`].
    #[inline]
    pub fn mark_geometry_dirty(&mut self) {
        self.geometry_revision = next_geometry_revision();
        self.local_aabb = compute_mesh_aabb(&self.mesh);
    }

    /// Replaces [`Self::vertex_scalars`] and bumps [`Self::geometry_revision`] monotonically.
    #[inline]
    pub fn set_vertex_scalars(&mut self, scalars: Option<Vec<f32>>) {
        self.vertex_scalars = scalars;
        self.geometry_revision = next_geometry_revision();
    }

    /// Replaces [`Self::render_mesh`] and bumps [`Self::geometry_revision`] monotonically.
    #[inline]
    pub fn replace_render_mesh(&mut self, render_mesh: RenderMeshF32) {
        self.render_mesh = render_mesh;
        self.geometry_revision = next_geometry_revision();
    }

    /// Iterates over non-seam B-Rep edges suitable for viewport edge rendering.
    #[inline]
    pub fn display_edges(&self) -> impl Iterator<Item = &TessellatedEdge> {
        self.mesh
            .edges
            .iter()
            .filter(|e| !self.seam_edges.contains(&e.edge))
    }
}

/// Ephemeral pointer pre-selection hover state across topology hierarchy levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HoverState {
    /// Hovered body identifier, if any.
    pub body_id: Option<BodyId>,
    /// Hovered B-Rep face identifier, if any.
    pub face_id: Option<FaceId>,
    /// Hovered B-Rep edge identifier, if any.
    pub edge_id: Option<EdgeId>,
    /// Hovered B-Rep vertex identifier, if any.
    pub vertex_id: Option<VertexId>,
}

/// Deterministic active selection sets across bodies, faces, and edges.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SelectionState {
    /// Selected body identifiers.
    pub selected_bodies: BTreeSet<BodyId>,
    /// Selected `(body_id, face_id)` pairs.
    pub selected_faces: BTreeSet<(BodyId, FaceId)>,
    /// Multi-face hover expansion `(body_id, face_id)` pairs (e.g. coplanar extremal faces in Sim).
    pub hovered_faces: BTreeSet<(BodyId, FaceId)>,
    /// Selected `(body_id, edge_id)` pairs.
    pub selected_edges: BTreeSet<(BodyId, EdgeId)>,
    /// Renders selected bodies/faces in translucent X-ray mode to inspect internal features.
    pub xray_selected: bool,
}

/// Complete CAD viewport scene graph, camera, shading, theme, section, and selection state.
#[derive(Debug, Clone)]
pub struct CadScene {
    /// Visible and hidden bodies keyed deterministically by [`BodyId`].
    pub bodies: BTreeMap<BodyId, SceneBody>,
    /// 64-bit viewport orbit camera.
    pub camera: OrbitCamera,
    /// Active viewport shading mode.
    pub shading: ShadingMode,
    /// Active Dark or Studio Light color theme.
    pub theme: ThemeMode,
    /// Active multi-plane section configuration.
    pub section: SectionSet,
    /// Current pointer hover pre-selection state.
    pub hover: HoverState,
    /// Current multi-entity selection state.
    pub selection: SelectionState,
    /// Toggles the infinite metric `z = 0` reference grid.
    pub show_grid: bool,
    /// Toggles the interactive `76x76` ViewCube in the top-right corner.
    pub show_viewcube: bool,
    /// Highlights the top-right ViewCube with a hover halo ring when `true`.
    pub viewcube_hovered: bool,
    /// Toggles the RGB coordinate axis triad.
    pub show_triad: bool,
    /// Mold/tooling pull vector used by [`ShadingMode::DraftAngle`].
    pub draft_pull_dir: [f64; 3],
    /// Minimum acceptable draft angle in degrees for [`ShadingMode::DraftAngle`].
    pub min_draft_deg: f32,
    /// Mold/tooling pull direction vector for [`ShadingMode::DraftAngle`].
    pub pull_direction: [f32; 3],
    /// Sensitivity multiplier for [`ShadingMode::Curvature`].
    pub curvature_scale: f64,
    /// Stripe frequency for [`ShadingMode::Zebra`].
    pub zebra_freq: u32,
    /// Active procedural HDRI environment used by [`ShadingMode::RealisticPbr`].
    pub hdri_env: HdriEnvironment,
    /// Enables screen-space depth ambient occlusion post-pass.
    pub enable_ssao: bool,
    /// Enables soft directional ground-plane shadow attenuation on the `z = 0` plane.
    pub enable_ground_shadow: bool,
    /// Optional FEA scalar contour colorbar legend.
    pub scalar_legend: Option<ScalarColorbar>,
    /// SolidWorks-grade FEA post-processing configuration (plot mode, FOS threshold, ISO clip, deformation).
    pub fea_post: FeaPostConfig,
    /// Optional 2D orthographic multi-view engineering drawing sheet rendered in paper space.
    pub drawing_sheet: Option<DrawingSheetRender>,
    /// Optional 3D world-space overlay line segments (sketch, measure, load arrows, supports).
    pub overlays: Vec<OverlayLine3d>,
    /// Optional 3D shaded overlay triangle meshes (solid FEA glyphs and translucent face tints).
    pub overlay_meshes: Vec<OverlayMesh3d>,
    /// Monotonic revision counter bumped when `overlay_meshes` changes to invalidate GPU caches.
    pub overlay_revision: u64,
}

impl Default for CadScene {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl CadScene {
    /// Creates an empty [`CadScene`] with engineering dark defaults.
    pub fn new() -> Self {
        Self {
            bodies: BTreeMap::new(),
            camera: OrbitCamera::default(),
            shading: ShadingMode::ShadedWithEdges,
            theme: ThemeMode::Dark,
            section: SectionSet::default(),
            hover: HoverState::default(),
            selection: SelectionState::default(),
            show_grid: true,
            show_viewcube: true,
            viewcube_hovered: false,
            show_triad: true,
            draft_pull_dir: [0.0, 0.0, 1.0],
            min_draft_deg: 2.0,
            pull_direction: [0.0, 0.0, 1.0],
            curvature_scale: 1.0,
            zebra_freq: 12,
            hdri_env: HdriEnvironment::StudioSoftbox,
            enable_ssao: false,
            enable_ground_shadow: false,
            scalar_legend: None,
            fea_post: FeaPostConfig::default(),
            drawing_sheet: None,
            overlays: Vec::new(),
            overlay_meshes: Vec::new(),
            overlay_revision: 0,
        }
    }

    /// Bumps [`Self::overlay_revision`] to signal GPU overlay mesh caches to re-upload.
    #[inline]
    pub fn mark_overlays_dirty(&mut self) {
        self.overlay_revision = self.overlay_revision.wrapping_add(1);
    }

    /// Tessellates `solid_id` inside `model` at `lod` and inserts or replaces body `id`.
    pub fn add_solid(
        &mut self,
        id: BodyId,
        name: impl Into<String>,
        model: &BrepModel,
        solid_id: SolidId,
        lod: TessellationLod,
        material: DisplayMaterial,
    ) -> Result<(), ViewError> {
        let mesh = model.tessellate_solid(solid_id, lod)?;
        self.add_mesh(id, name, mesh, material, false)
    }

    /// Tessellates an open B-Rep `shell_id` inside `model` at `lod`, extracts all boundary edges
    /// with `incident_tris == 1` into `open_boundary_edges`, and marks `is_open_surface: true`.
    pub fn add_shell(
        &mut self,
        id: BodyId,
        name: impl Into<String>,
        model: &BrepModel,
        shell_id: ShellId,
        lod: TessellationLod,
        material: DisplayMaterial,
    ) -> Result<(), ViewError> {
        let mesh = tessellate_open_shell(model, shell_id, lod)?;
        let mut body = SceneBody::from_mesh(id, name, mesh, self.camera.eye, material, false);
        body.is_open_surface = true;
        self.bodies.insert(id, body);
        Ok(())
    }

    /// Inserts an already-tessellated `mesh` (closed solid or open surface) as body `id`.
    pub fn add_mesh(
        &mut self,
        id: BodyId,
        name: impl Into<String>,
        mesh: TessellatedMesh,
        material: DisplayMaterial,
        is_fastener: bool,
    ) -> Result<(), ViewError> {
        let body = SceneBody::from_mesh(id, name, mesh, self.camera.eye, material, is_fastener);
        self.bodies.insert(id, body);
        Ok(())
    }

    /// Removes body `id` from the scene if present.
    pub fn remove_body(&mut self, id: BodyId) -> Option<SceneBody> {
        self.selection.selected_bodies.remove(&id);
        self.selection.selected_faces.retain(|&(bid, _)| bid != id);
        self.selection.hovered_faces.retain(|&(bid, _)| bid != id);
        self.selection.selected_edges.retain(|&(bid, _)| bid != id);
        if self.hover.body_id == Some(id) {
            self.hover = HoverState::default();
        }
        self.bodies.remove(&id)
    }

    /// Computes the combined axis-aligned bounding box `([min], [max])` of all visible bodies
    /// using each body's cached [`SceneBody::local_aabb`].
    pub fn bounding_box(&self) -> Option<([f64; 3], [f64; 3])> {
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        let mut any = false;

        for body in self.bodies.values() {
            if !body.visible {
                continue;
            }
            if let Some((lo, hi)) = body.local_aabb
                && lo.iter().all(|v| v.is_finite())
                && hi.iter().all(|v| v.is_finite())
            {
                any = true;
                for k in 0..3 {
                    bmin[k] = bmin[k].min(lo[k]);
                    bmax[k] = bmax[k].max(hi[k]);
                }
            }
        }

        if any && bmin.iter().all(|v| v.is_finite()) && bmax.iter().all(|v| v.is_finite()) {
            Some((bmin, bmax))
        } else {
            None
        }
    }

    /// Frames all visible scene bodies in `self.camera`, returning [`ViewError::EmptyScene`] if empty.
    pub fn fit_all(&mut self, aspect: f64) -> Result<(), ViewError> {
        let (bmin, bmax) = self.bounding_box().ok_or(ViewError::EmptyScene)?;
        self.camera.fit_bounds(bmin, bmax, aspect);
        Ok(())
    }

    /// Rebuilds GPU relative-to-eye `f32` vertex buffers for all bodies using `origin_shift`.
    pub fn rebuild_render_meshes(&mut self, origin_shift: [f64; 3]) {
        for body in self.bodies.values_mut() {
            body.render_mesh = body.mesh.to_render_buffers(origin_shift);
            body.mark_geometry_dirty();
        }
    }

    /// Returns the active mold pull direction as `[f64; 3]`, preferring `pull_direction`
    /// when modified from its `+Z` default and falling back to `draft_pull_dir`.
    #[inline]
    #[must_use]
    pub fn effective_pull_direction(&self) -> [f64; 3] {
        if self.pull_direction != [0.0, 0.0, 1.0] {
            [
                f64::from(self.pull_direction[0]),
                f64::from(self.pull_direction[1]),
                f64::from(self.pull_direction[2]),
            ]
        } else {
            self.draft_pull_dir
        }
    }
}

/// Detects all boundary edges with `incident_tris == 1` in `mesh`.
fn detect_open_boundary_edges(mesh: &TessellatedMesh) -> Vec<([f64; 3], [f64; 3])> {
    let mut edge_counts: BTreeMap<(usize, usize), (usize, (usize, usize))> = BTreeMap::new();
    for &[a, b, c] in &mesh.welded_triangles {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if u != v {
                let key = if u < v { (u, v) } else { (v, u) };
                edge_counts
                    .entry(key)
                    .and_modify(|(cnt, _)| *cnt += 1)
                    .or_insert((1, (u, v)));
            }
        }
    }

    let mut out = Vec::new();
    for &(cnt, (u, v)) in edge_counts.values() {
        if cnt == 1
            && let (Some(&pa), Some(&pb)) =
                (mesh.welded_positions.get(u), mesh.welded_positions.get(v))
        {
            out.push((pa, pb));
        }
    }
    out
}

fn tessellate_open_shell(
    model: &BrepModel,
    shell_id: ShellId,
    lod: TessellationLod,
) -> Result<TessellatedMesh, ViewError> {
    let config = lod.config();
    config.validate()?;

    let shell = model
        .shells
        .get(shell_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing shell {shell_id:?}")))?;
    if shell.faces.is_empty() {
        return Err(ViewError::EmptyScene);
    }

    let grid_steps: usize = match lod {
        TessellationLod::Drag => 8,
        TessellationLod::Fine => 16,
        TessellationLod::Custom(cfg) => {
            let from_ang = (std::f64::consts::PI / cfg.angular_tolerance.max(1e-3)).ceil() as usize;
            from_ang.max(cfg.min_edge_subdivisions).clamp(4, 48)
        }
    };

    let mut welded_positions: Vec<[f64; 3]> = Vec::new();
    let mut weld_map: BTreeMap<[i64; 3], usize> = BTreeMap::new();
    let mut welded_triangles: Vec<[usize; 3]> = Vec::new();
    let mut face_normals: Vec<[[f64; 3]; 3]> = Vec::new();
    let mut triangle_faces: Vec<FaceId> = Vec::new();
    let mut edge_ids: BTreeSet<EdgeId> = BTreeSet::new();
    let mut vertices: BTreeMap<VertexId, usize> = BTreeMap::new();

    let weld_point = |p: [f64; 3],
                      positions: &mut Vec<[f64; 3]>,
                      map: &mut BTreeMap<[i64; 3], usize>|
     -> usize {
        let key = [
            (p[0] * 1e6).round() as i64,
            (p[1] * 1e6).round() as i64,
            (p[2] * 1e6).round() as i64,
        ];
        if let Some(&idx) = map.get(&key) {
            idx
        } else {
            let idx = positions.len();
            positions.push(p);
            map.insert(key, idx);
            idx
        }
    };

    for &face_id in &shell.faces {
        let face = model
            .faces
            .get(face_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;

        // Walk outer loop to collect topological edges and vertices.
        let mut loop_points: Vec<[f64; 3]> = Vec::new();
        if let Some(lp) = model.loops.get(face.outer_loop) {
            let start_ce = lp.coedge;
            let mut cur_ce = start_ce;
            for _ in 0..4096 {
                let Some(ce) = model.coedges.get(cur_ce) else {
                    break;
                };
                edge_ids.insert(ce.edge);
                if let Some(edge) = model.edges.get(ce.edge) {
                    let (t0, t1) = edge.t_range;
                    let steps = match edge.curve {
                        cadr::brep::Curve::Line { .. } => 1usize,
                        _ => grid_steps.max(4),
                    };
                    for s in 0..steps {
                        let frac = (s as f64) / (steps as f64);
                        let t = if ce.sense {
                            t0 + frac * (t1 - t0)
                        } else {
                            t1 - frac * (t1 - t0)
                        };
                        if let Ok(pt) = edge.curve.try_eval(t) {
                            loop_points.push(pt);
                        }
                    }
                }
                cur_ce = ce.next;
                if cur_ce == start_ce {
                    break;
                }
            }
        }

        match &face.surface {
            Surface::Nurbs(ns) => {
                let (u0, u1) = ns.domain_u();
                let (v0, v1) = ns.domain_v();
                let nu = grid_steps;
                let nv = grid_steps;
                let stride = nv + 1;
                let mut grid_idx = vec![0usize; (nu + 1) * stride];
                let mut grid_nrm = vec![[0.0_f64, 0.0, 1.0]; (nu + 1) * stride];

                for i in 0..=nu {
                    let u = u0 + ((i as f64) / (nu as f64)) * (u1 - u0);
                    for j in 0..=nv {
                        let v = v0 + ((j as f64) / (nv as f64)) * (v1 - v0);
                        let p = ns.eval(u, v).map_err(BrepError::from)?;
                        let n = face.face_normal_at(u, v);
                        let slot = i * stride + j;
                        grid_idx[slot] = weld_point(p, &mut welded_positions, &mut weld_map);
                        grid_nrm[slot] = n;
                    }
                }

                for i in 0..nu {
                    for j in 0..nv {
                        let s00 = i * stride + j;
                        let s10 = (i + 1) * stride + j;
                        let s11 = s10 + 1;
                        let s01 = s00 + 1;
                        let i00 = grid_idx[s00];
                        let i10 = grid_idx[s10];
                        let i11 = grid_idx[s11];
                        let i01 = grid_idx[s01];
                        let n00 = grid_nrm[s00];
                        let n10 = grid_nrm[s10];
                        let n11 = grid_nrm[s11];
                        let n01 = grid_nrm[s01];

                        if i00 != i10 && i10 != i11 && i11 != i00 {
                            if face.sense {
                                welded_triangles.push([i00, i10, i11]);
                                face_normals.push([n00, n10, n11]);
                            } else {
                                welded_triangles.push([i00, i11, i10]);
                                face_normals.push([n00, n11, n10]);
                            }
                            triangle_faces.push(face_id);
                        }
                        if i00 != i11 && i11 != i01 && i01 != i00 {
                            if face.sense {
                                welded_triangles.push([i00, i11, i01]);
                                face_normals.push([n00, n11, n01]);
                            } else {
                                welded_triangles.push([i00, i01, i11]);
                                face_normals.push([n00, n01, n11]);
                            }
                            triangle_faces.push(face_id);
                        }
                    }
                }
            }
            Surface::Plane { .. } => {
                if loop_points.len() >= 3 {
                    let n = face.face_normal_at(0.0, 0.0);
                    let idxs: Vec<usize> = loop_points
                        .iter()
                        .map(|&p| weld_point(p, &mut welded_positions, &mut weld_map))
                        .collect();
                    let v0 = idxs[0];
                    for k in 1..(idxs.len() - 1) {
                        let v1 = idxs[k];
                        let v2 = idxs[k + 1];
                        if v0 != v1 && v1 != v2 && v2 != v0 {
                            welded_triangles.push([v0, v1, v2]);
                            face_normals.push([n, n, n]);
                            triangle_faces.push(face_id);
                        }
                    }
                }
            }
            other_surf => {
                let mut u_min = f64::INFINITY;
                let mut u_max = f64::NEG_INFINITY;
                let mut v_min = f64::INFINITY;
                let mut v_max = f64::NEG_INFINITY;
                for &p in &loop_points {
                    if let Ok((u, v)) = other_surf.uv_project(p) {
                        u_min = u_min.min(u);
                        u_max = u_max.max(u);
                        v_min = v_min.min(v);
                        v_max = v_max.max(v);
                    }
                }
                if u_min.is_finite()
                    && u_max.is_finite()
                    && v_min.is_finite()
                    && v_max.is_finite()
                    && (u_max - u_min) > 1e-9
                    && (v_max - v_min) > 1e-9
                {
                    let nu = grid_steps;
                    let nv = grid_steps;
                    let stride = nv + 1;
                    let mut grid_idx = vec![0usize; (nu + 1) * stride];
                    let mut grid_nrm = vec![[0.0_f64, 0.0, 1.0]; (nu + 1) * stride];

                    for i in 0..=nu {
                        let u = u_min + ((i as f64) / (nu as f64)) * (u_max - u_min);
                        for j in 0..=nv {
                            let v = v_min + ((j as f64) / (nv as f64)) * (v_max - v_min);
                            let p = other_surf.eval(u, v);
                            let n = face.face_normal_at(u, v);
                            let slot = i * stride + j;
                            grid_idx[slot] = weld_point(p, &mut welded_positions, &mut weld_map);
                            grid_nrm[slot] = n;
                        }
                    }

                    for i in 0..nu {
                        for j in 0..nv {
                            let s00 = i * stride + j;
                            let s10 = (i + 1) * stride + j;
                            let s11 = s10 + 1;
                            let s01 = s00 + 1;
                            let i00 = grid_idx[s00];
                            let i10 = grid_idx[s10];
                            let i11 = grid_idx[s11];
                            let i01 = grid_idx[s01];
                            let n00 = grid_nrm[s00];
                            let n10 = grid_nrm[s10];
                            let n11 = grid_nrm[s11];
                            let n01 = grid_nrm[s01];

                            if i00 != i10 && i10 != i11 && i11 != i00 {
                                welded_triangles.push([i00, i10, i11]);
                                face_normals.push([n00, n10, n11]);
                                triangle_faces.push(face_id);
                            }
                            if i00 != i11 && i11 != i01 && i01 != i00 {
                                welded_triangles.push([i00, i11, i01]);
                                face_normals.push([n00, n11, n01]);
                                triangle_faces.push(face_id);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut edges = Vec::with_capacity(edge_ids.len());
    for eid in edge_ids {
        let Some(edge) = model.edges.get(eid) else {
            continue;
        };
        if let Some(vs) = model.vertices.get(edge.start) {
            let idx = weld_point(vs.point, &mut welded_positions, &mut weld_map);
            vertices.insert(edge.start, idx);
        }
        if let Some(ve) = model.vertices.get(edge.end) {
            let idx = weld_point(ve.point, &mut welded_positions, &mut weld_map);
            vertices.insert(edge.end, idx);
        }

        let (t0, t1) = edge.t_range;
        let steps = match edge.curve {
            cadr::brep::Curve::Line { .. } => 1usize,
            _ => grid_steps.max(4),
        };
        let mut chain = Vec::with_capacity(steps + 1);
        for s in 0..=steps {
            let t = t0 + ((s as f64) / (steps as f64)) * (t1 - t0);
            if let Ok(p) = edge.curve.try_eval(t) {
                chain.push(weld_point(p, &mut welded_positions, &mut weld_map));
            }
        }
        edges.push(TessellatedEdge {
            edge: eid,
            vertex_indices: chain,
            is_sharp: true,
        });
    }

    Ok(TessellatedMesh {
        welded_positions,
        welded_triangles,
        face_normals,
        triangle_faces,
        edges,
        vertices,
    })
}

/// Detects smooth same-face periodic UV seam edges (e.g., cylinder/torus seams) so bores
/// do not render fake internal seam lines while multi-face G1 tangent edges remain visible.
fn detect_seam_edges(mesh: &TessellatedMesh) -> BTreeSet<EdgeId> {
    let mut edge_tris: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (tri_idx, &[a, b, c]) in mesh.welded_triangles.iter().enumerate() {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if u != v {
                let key = if u < v { (u, v) } else { (v, u) };
                edge_tris.entry(key).or_default().push(tri_idx);
            }
        }
    }

    let mut seams = BTreeSet::new();
    for edge in &mesh.edges {
        if edge.is_sharp {
            continue;
        }
        let mut saw_segment = false;
        let mut all_seam_segments = true;
        for pair in edge.vertex_indices.windows(2) {
            let u = pair[0];
            let v = pair[1];
            if u == v {
                continue;
            }
            saw_segment = true;
            let key = if u < v { (u, v) } else { (v, u) };
            let Some(tris) = edge_tris.get(&key) else {
                all_seam_segments = false;
                break;
            };
            if tris.len() != 2 {
                all_seam_segments = false;
                break;
            }
            let t0 = tris[0];
            let t1 = tris[1];
            let (Some(&f0), Some(&f1)) = (mesh.triangle_faces.get(t0), mesh.triangle_faces.get(t1))
            else {
                all_seam_segments = false;
                break;
            };
            if f0 != f1 {
                all_seam_segments = false;
                break;
            }
            let (Some(n0_u), Some(n1_u), Some(n0_v), Some(n1_v)) = (
                tri_corner_normal(mesh, t0, u),
                tri_corner_normal(mesh, t1, u),
                tri_corner_normal(mesh, t0, v),
                tri_corner_normal(mesh, t1, v),
            ) else {
                all_seam_segments = false;
                break;
            };
            let dot_u = dot3(n0_u, n1_u);
            let dot_v = dot3(n0_v, n1_v);
            if dot_u < 0.999 || dot_v < 0.999 {
                all_seam_segments = false;
                break;
            }
        }
        if saw_segment && all_seam_segments {
            seams.insert(edge.edge);
        }
    }
    seams
}

fn tri_corner_normal(mesh: &TessellatedMesh, tri_idx: usize, vert_idx: usize) -> Option<[f64; 3]> {
    let tri = mesh.welded_triangles.get(tri_idx)?;
    let nrms = mesh.face_normals.get(tri_idx)?;
    for (k, &vi) in tri.iter().enumerate() {
        if vi == vert_idx {
            return Some(nrms[k]);
        }
    }
    None
}

/// Computes the docked screen-space `[x0, y0, x1, y1]` card rectangle for a [`ScalarColorbar`].
///
/// Docks on the left viewport edge (`x0 = 16.0 * scale, y0 = 16.0 * scale`) clear of top-right
/// ViewCube, right-side FEA load callouts, and the bottom-left coordinate axes triad.
#[must_use]
pub fn scalar_colorbar_rect(
    has_safety_factor: bool,
    _has_viewcube: bool,
    viewport_w: f32,
    viewport_h: f32,
    scale: f32,
) -> Option<[f32; 4]> {
    let s = if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    };
    if viewport_w < 200.0 * s || viewport_h < 240.0 * s {
        return None;
    }
    let card_w = 184.0_f32 * s;
    let card_h = (if has_safety_factor {
        286.0_f32
    } else {
        254.0_f32
    }) * s;
    let x0 = 16.0_f32 * s;
    let base_y0 = 56.0_f32 * s;
    let triad_clearance = (viewport_h - card_h - 104.0 * s).max(16.0 * s);
    let max_y0 = (viewport_h - card_h - 14.0 * s).max(14.0 * s);
    let y0 = base_y0.min(triad_clearance).min(max_y0);
    let x1 = (x0 + card_w).min(viewport_w - 14.0 * s);
    let y1 = (y0 + card_h).min(viewport_h - 14.0 * s);
    if x1 - x0 < 120.0 * s || y1 - y0 < 150.0 * s {
        return None;
    }
    Some([x0, y0, x1, y1])
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI};

    use cadr::brep::{
        ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, ProfileSegment2d, extrude_profile,
    };

    use super::*;

    #[test]
    fn cylinder_bore_uv_seam_edge_is_hidden_while_tangent_fillets_remain() -> Result<(), ViewError>
    {
        let r = 4.0_f64;
        let w = 40.0_f64;
        let h = 30.0_f64;
        let outer = ProfileLoop2d::from_segments(vec![
            ProfileSegment2d::Line {
                start: [r, 0.0],
                end: [w - r, 0.0],
            },
            ProfileSegment2d::Arc {
                center: [w - r, r],
                radius: r,
                start_angle: -FRAC_PI_2,
                sweep: FRAC_PI_2,
            },
            ProfileSegment2d::Line {
                start: [w, r],
                end: [w, h - r],
            },
            ProfileSegment2d::Arc {
                center: [w - r, h - r],
                radius: r,
                start_angle: 0.0,
                sweep: FRAC_PI_2,
            },
            ProfileSegment2d::Line {
                start: [w - r, h],
                end: [r, h],
            },
            ProfileSegment2d::Arc {
                center: [r, h - r],
                radius: r,
                start_angle: FRAC_PI_2,
                sweep: FRAC_PI_2,
            },
            ProfileSegment2d::Line {
                start: [0.0, h - r],
                end: [0.0, r],
            },
            ProfileSegment2d::Arc {
                center: [r, r],
                radius: r,
                start_angle: PI,
                sweep: FRAC_PI_2,
            },
        ])?;
        let hole = ProfileLoop2d::circle([20.0, 15.0], 5.0)?.with_segment_ids(vec![100])?;
        let profile = Profile2d::xy(outer, vec![hole])?;

        let mut model = BrepModel::new();
        let (solid, _) = extrude_profile(
            &mut model,
            &profile,
            ExtrudeConfig::new(10.0, false, OriginFeature::new(1, 0)),
        )?;

        let mut scene = CadScene::new();
        scene.add_solid(
            BodyId(1),
            "PlateWithHole",
            &model,
            solid,
            TessellationLod::Fine,
            DisplayMaterial::aluminum(),
        )?;

        let body = scene.bodies.get(&BodyId(1)).ok_or(ViewError::EmptyScene)?;
        assert_eq!(body.seam_edges.len(), 1);
        assert_eq!(body.display_edges().count() + 1, body.mesh.edges.len());
        assert!(body.display_edges().any(|e| !e.is_sharp));
        Ok(())
    }

    #[test]
    fn add_shell_extracts_open_boundary_edges_and_curvature_comb_emits_lines()
    -> Result<(), ViewError> {
        use cadr::brep::boundary_surface;
        use cadr::nurbs::NurbsCurve;

        use crate::overlay::build_curvature_comb_lines;

        let line_nurbs = |a: [f64; 3], b: [f64; 3]| -> Result<NurbsCurve, ViewError> {
            let c = NurbsCurve::new(
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                vec![[a[0], a[1], a[2], 1.0], [b[0], b[1], b[2], 1.0]],
            )
            .map_err(BrepError::from)?;
            Ok(c)
        };
        let c0 = line_nurbs([0.0, 0.0, 0.0], [20.0, 0.0, 0.0])?;
        let c1 = line_nurbs([20.0, 0.0, 0.0], [20.0, 15.0, 4.0])?;
        let c2 = line_nurbs([20.0, 15.0, 4.0], [0.0, 15.0, 0.0])?;
        let c3 = line_nurbs([0.0, 15.0, 0.0], [0.0, 0.0, 0.0])?;

        let mut model = BrepModel::new();
        let face_id = boundary_surface(&mut model, &[c0, c1, c2, c3])?;
        let shell_id = model.faces.get(face_id).ok_or(ViewError::EmptyScene)?.shell;

        let mut scene = CadScene::new();
        scene.add_shell(
            BodyId(7),
            "OpenPatch",
            &model,
            shell_id,
            TessellationLod::Drag,
            DisplayMaterial::anodized_blue(),
        )?;

        let body = scene.bodies.get(&BodyId(7)).ok_or(ViewError::EmptyScene)?;
        assert!(body.is_open_surface);
        assert!(!body.mesh.welded_triangles.is_empty());
        // An 8x8 open quad grid has 4 * 8 = 32 boundary edges with incident_tris == 1.
        assert_eq!(body.open_boundary_edges.len(), 32);

        let pts = [
            [0.0, 0.0, 0.0],
            [5.0, 0.0, 1.0],
            [10.0, 0.0, 2.5],
            [15.0, 0.0, 1.0],
        ];
        let nrms = [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ];
        let curvs = [0.05, 0.12, -0.08, 0.04];
        let comb = build_curvature_comb_lines(&pts, &nrms, &curvs, 10.0);
        // 4 teeth + 3 envelope segments = 7 lines.
        assert_eq!(comb.len(), 7);
        assert!((comb[0].end[2] - 0.5).abs() < 1e-9);
        assert!((comb[2].end[2] - 1.7).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn colormap_fos_maps_below_threshold_red_and_above_2x_blue() {
        let thresh = 2.0;

        let unsafe_low = colormap_fos(0.0, thresh);
        assert!((unsafe_low[0] - 0.92).abs() < 1e-5);
        assert!((unsafe_low[1] - 0.16).abs() < 1e-5);
        assert!((unsafe_low[2] - 0.16).abs() < 1e-5);

        let unsafe_mid = colormap_fos(1.0, thresh);
        assert!(unsafe_mid[0] > 0.90 && unsafe_mid[1] > 0.30 && unsafe_mid[2] < 0.20);

        let marginal = colormap_fos(2.0, thresh);
        assert!((marginal[0] - 0.95).abs() < 1e-5);
        assert!((marginal[1] - 0.78).abs() < 1e-5);

        let safe_green = colormap_fos(3.8, thresh);
        assert!(safe_green[1] > safe_green[0] && safe_green[1] > safe_green[2]);

        let high_safe = colormap_fos(4.5, thresh);
        assert!((high_safe[0] - 0.14).abs() < 1e-5);
        assert!((high_safe[1] - 0.58).abs() < 1e-5);
        assert!((high_safe[2] - 0.84).abs() < 1e-5);
    }

    #[test]
    fn scene_body_mark_geometry_dirty_bumps_revision_and_updates_cached_aabb()
    -> Result<(), ViewError> {
        let mut model = BrepModel::new();
        let solid = model.make_box([0.0, 0.0, 0.0], [10.0, 20.0, 30.0])?;
        let mut scene = CadScene::new();
        scene.add_solid(
            BodyId(1),
            "Block",
            &model,
            solid,
            TessellationLod::Fine,
            DisplayMaterial::aluminum(),
        )?;

        let body = scene
            .bodies
            .get_mut(&BodyId(1))
            .ok_or(ViewError::EmptyScene)?;
        let rev0 = body.geometry_revision;
        let tri_count = body.mesh.welded_triangles.len();
        let vert_count = body.mesh.welded_positions.len();
        let (lo0, hi0) = body.local_aabb.ok_or(ViewError::EmptyScene)?;
        assert!((lo0[0] - 0.0).abs() < 1e-9 && (hi0[0] - 10.0).abs() < 1e-9);
        assert!((lo0[1] - 0.0).abs() < 1e-9 && (hi0[1] - 20.0).abs() < 1e-9);
        assert!((lo0[2] - 0.0).abs() < 1e-9 && (hi0[2] - 30.0).abs() < 1e-9);

        // Translate all vertices in place without changing triangle or vertex counts.
        for p in &mut body.mesh.welded_positions {
            p[0] += 5.0;
            p[1] -= 3.0;
            p[2] += 2.0;
        }
        body.mark_geometry_dirty();

        let rev1 = body.geometry_revision;
        assert!(rev1 > rev0);
        assert_eq!(body.mesh.welded_triangles.len(), tri_count);
        assert_eq!(body.mesh.welded_positions.len(), vert_count);
        let (lo1, hi1) = body.local_aabb.ok_or(ViewError::EmptyScene)?;
        assert!((lo1[0] - 5.0).abs() < 1e-9 && (hi1[0] - 15.0).abs() < 1e-9);
        assert!((lo1[1] + 3.0).abs() < 1e-9 && (hi1[1] - 17.0).abs() < 1e-9);
        assert!((lo1[2] - 2.0).abs() < 1e-9 && (hi1[2] - 32.0).abs() < 1e-9);

        body.mark_geometry_dirty();
        let rev2 = body.geometry_revision;
        assert!(rev2 > rev1);

        body.set_vertex_scalars(Some(vec![1.0; vert_count]));
        let rev3 = body.geometry_revision;
        assert!(rev3 > rev2);
        Ok(())
    }

    #[test]
    fn cad_scene_bounding_box_uses_cached_local_aabb_without_vertex_rescan() -> Result<(), ViewError>
    {
        let mut model = BrepModel::new();
        let s1 = model.make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
        let s2 = model.make_box([20.0, 5.0, -4.0], [10.0, 10.0, 10.0])?;
        let mut scene = CadScene::new();
        scene.add_solid(
            BodyId(1),
            "BoxA",
            &model,
            s1,
            TessellationLod::Drag,
            DisplayMaterial::aluminum(),
        )?;
        scene.add_solid(
            BodyId(2),
            "BoxB",
            &model,
            s2,
            TessellationLod::Drag,
            DisplayMaterial::steel(),
        )?;

        let (lo, hi) = scene.bounding_box().ok_or(ViewError::EmptyScene)?;
        assert!((lo[0] - 0.0).abs() < 1e-9 && (hi[0] - 30.0).abs() < 1e-9);
        assert!((lo[1] - 0.0).abs() < 1e-9 && (hi[1] - 15.0).abs() < 1e-9);
        assert!((lo[2] + 4.0).abs() < 1e-9 && (hi[2] - 10.0).abs() < 1e-9);

        // Overriding cached local_aabb directly proves bounding_box() reads the cache, not vertices.
        if let Some(b1) = scene.bodies.get_mut(&BodyId(1)) {
            b1.local_aabb = Some(([100.0, 100.0, 100.0], [110.0, 110.0, 110.0]));
        }
        let (lo_cached, hi_cached) = scene.bounding_box().ok_or(ViewError::EmptyScene)?;
        assert!((lo_cached[0] - 20.0).abs() < 1e-9 && (hi_cached[0] - 110.0).abs() < 1e-9);
        assert!((lo_cached[2] + 4.0).abs() < 1e-9 && (hi_cached[2] - 110.0).abs() < 1e-9);

        // Hidden body is excluded from the combined bounding box.
        if let Some(b1) = scene.bodies.get_mut(&BodyId(1)) {
            b1.visible = false;
        }
        let (lo_vis, hi_vis) = scene.bounding_box().ok_or(ViewError::EmptyScene)?;
        assert!((lo_vis[0] - 20.0).abs() < 1e-9 && (hi_vis[0] - 30.0).abs() < 1e-9);
        assert!((lo_vis[1] - 5.0).abs() < 1e-9 && (hi_vis[1] - 15.0).abs() < 1e-9);
        assert!((lo_vis[2] + 4.0).abs() < 1e-9 && (hi_vis[2] - 6.0).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn compute_mesh_aabb_and_scene_bounding_box_ignore_non_finite_values() {
        let empty = TessellatedMesh {
            welded_positions: Vec::new(),
            welded_triangles: Vec::new(),
            face_normals: Vec::new(),
            triangle_faces: Vec::new(),
            edges: Vec::new(),
            vertices: BTreeMap::new(),
        };
        assert_eq!(compute_mesh_aabb(&empty), None);

        let all_bad = TessellatedMesh {
            welded_positions: vec![
                [f64::NAN, 0.0, 0.0],
                [0.0, f64::INFINITY, 0.0],
                [0.0, 0.0, f64::NEG_INFINITY],
            ],
            ..empty.clone()
        };
        assert_eq!(compute_mesh_aabb(&all_bad), None);

        let mixed = TessellatedMesh {
            welded_positions: vec![
                [f64::NAN, 100.0, 100.0],
                [1.0, -2.0, 3.0],
                [4.0, 5.0, f64::INFINITY],
                [-1.0, 6.0, 7.0],
            ],
            ..empty
        };
        assert_eq!(
            compute_mesh_aabb(&mixed),
            Some(([-1.0, -2.0, 3.0], [1.0, 6.0, 7.0]))
        );

        let mut scene = CadScene::new();
        let mut body = SceneBody::from_mesh(
            BodyId(1),
            "Mixed",
            mixed,
            [0.0; 3],
            DisplayMaterial::aluminum(),
            false,
        );
        body.local_aabb = Some(([0.0, f64::NAN, 0.0], [1.0, 1.0, 1.0]));
        scene.bodies.insert(BodyId(1), body);
        assert_eq!(scene.bounding_box(), None);
    }

    #[test]
    fn scalar_colorbar_rect_docks_left_and_clears_triad_and_bottom_edge() {
        let with_vc = scalar_colorbar_rect(true, true, 1280.0, 720.0, 1.0);
        let without_vc = scalar_colorbar_rect(true, false, 1280.0, 720.0, 1.0);
        assert_eq!(with_vc, Some([16.0, 56.0, 200.0, 342.0]));
        assert_eq!(without_vc, Some([16.0, 56.0, 200.0, 342.0]));

        // 2x DPI scaling preserves logical top-left dock clear of right-side load callouts and ViewCube.
        let hidpi = scalar_colorbar_rect(false, true, 2560.0, 1440.0, 2.0);
        assert_eq!(hidpi, Some([32.0, 112.0, 400.0, 620.0]));

        let short = scalar_colorbar_rect(true, true, 800.0, 360.0, 1.0);
        assert!(short.is_some());
        if let Some([x0, y0, x1, y1]) = short {
            assert_eq!(x0, 16.0);
            assert!(x1 <= 200.0 + 1e-4);
            assert!(y0 <= 56.0 + 1e-4);
            assert!(y1 <= 360.0 - 14.0 + 1e-4);
        }
    }

    #[test]
    fn scalar_colorbar_sf_badge_checks_threshold_and_switches_pass_fail() {
        let (lbl_fail, fill_fail, border_fail, _) = scalar_colorbar_sf_badge(0.28, 2.0);
        assert_eq!(lbl_fail, "SF: 0.28 FAIL");
        assert!(fill_fail[0] > fill_fail[1] && border_fail[0] > border_fail[1]);

        let (lbl_boundary, fill_pass, border_pass, _) = scalar_colorbar_sf_badge(2.0, 2.0);
        assert_eq!(lbl_boundary, "SF: 2.00 PASS");
        assert!(fill_pass[1] > fill_pass[0] && border_pass[1] > border_pass[0]);

        let (lbl_custom_fail, _, _, _) = scalar_colorbar_sf_badge(2.3, 2.5);
        assert_eq!(lbl_custom_fail, "SF: 2.30 FAIL");
    }
}
