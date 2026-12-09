//! Data model types for STEP import/export configuration, placements, assemblies, and reports.

use std::collections::BTreeMap;

use cadr::brep::{BrepModel, FaceId, ShellId, SolidId};
use serde::{Deserialize, Serialize};

use crate::math::{cross3, dot3, normalize_or_default, scale3, sub3};

/// Supported STEP application protocol targets.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum StepProtocol {
    /// ISO 10303-214 automotive mechanical design.
    #[default]
    Ap214,
    /// ISO 10303-242 managed model-based 3D engineering.
    Ap242,
}

/// Supported STEP length units.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum StepLengthUnit {
    /// Millimetres (`1.0 mm`).
    #[default]
    Millimetre,
    /// Metres (`1000.0 mm`).
    Metre,
    /// International inches (`25.4 mm`).
    Inch,
}

impl StepLengthUnit {
    /// Returns the scale factor multiplying values in `self` to millimetres.
    #[inline]
    pub const fn scale_to_mm(self) -> f64 {
        match self {
            Self::Millimetre => 1.0,
            Self::Metre => 1000.0,
            Self::Inch => 25.4,
        }
    }

    /// Returns the scale factor multiplying millimetre values into `self`.
    #[inline]
    pub const fn from_mm_scale(self) -> f64 {
        match self {
            Self::Millimetre => 1.0,
            Self::Metre => 0.001,
            Self::Inch => 1.0 / 25.4,
        }
    }

    /// Returns the exact conversion scale from `self` into `target`.
    #[inline]
    pub fn conversion_factor(self, target: Self) -> f64 {
        if self == target {
            1.0
        } else {
            self.scale_to_mm() * target.from_mm_scale()
        }
    }
}

/// Normalized linear RGB color (`0.0..=1.0` per channel).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StepRgb {
    /// Red channel intensity in `[0.0, 1.0]`.
    pub r: f64,
    /// Green channel intensity in `[0.0, 1.0]`.
    pub g: f64,
    /// Blue channel intensity in `[0.0, 1.0]`.
    pub b: f64,
}

impl StepRgb {
    /// Constructs a [`StepRgb`] color clamped to `[0.0, 1.0]`.
    #[inline]
    pub fn new(r: f64, g: f64, b: f64) -> Self {
        Self {
            r: r.clamp(0.0, 1.0),
            g: g.clamp(0.0, 1.0),
            b: b.clamp(0.0, 1.0),
        }
    }
}

/// Rigid 3D homogeneous transformation matrix (`row-major 4x4 SE(3)`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StepPlacement {
    /// Homogeneous 4x4 transform matrix in row-major `[row][col]` order.
    pub matrix: [[f64; 4]; 4],
}

impl Default for StepPlacement {
    #[inline]
    fn default() -> Self {
        Self::identity()
    }
}

impl StepPlacement {
    /// Returns the 4x4 identity placement.
    #[inline]
    pub const fn identity() -> Self {
        Self {
            matrix: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Builds a right-handed [`StepPlacement`] from an origin, local Z `z_axis`, and local X `x_axis`.
    ///
    /// Performs Gram-Schmidt orthonormalization on `(z_axis, x_axis)` with safe fallbacks for
    /// degenerate or collinear inputs.
    pub fn from_axis2(origin: [f64; 3], z_axis: [f64; 3], x_axis: [f64; 3]) -> Self {
        let z = normalize_or_default(z_axis, [0.0, 0.0, 1.0]);
        let x_proj = sub3(x_axis, scale3(z, dot3(x_axis, z)));
        let fallback_x = if z[0].abs() < 0.9 {
            cross3([1.0, 0.0, 0.0], z)
        } else {
            cross3([0.0, 1.0, 0.0], z)
        };
        let x = normalize_or_default(x_proj, normalize_or_default(fallback_x, [1.0, 0.0, 0.0]));
        let y = normalize_or_default(cross3(z, x), [0.0, 1.0, 0.0]);
        let tx = if origin[0].is_finite() {
            origin[0]
        } else {
            0.0
        };
        let ty = if origin[1].is_finite() {
            origin[1]
        } else {
            0.0
        };
        let tz = if origin[2].is_finite() {
            origin[2]
        } else {
            0.0
        };
        Self {
            matrix: [
                [x[0], y[0], z[0], tx],
                [x[1], y[1], z[1], ty],
                [x[2], y[2], z[2], tz],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Applies the rigid transform to a 3D point.
    #[inline]
    pub fn apply_point(&self, p: [f64; 3]) -> [f64; 3] {
        let m = &self.matrix;
        [
            m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
            m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
            m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
        ]
    }

    /// Applies the linear 3x3 rotation part to a 3D direction vector.
    #[inline]
    pub fn apply_dir(&self, d: [f64; 3]) -> [f64; 3] {
        let m = &self.matrix;
        [
            m[0][0] * d[0] + m[0][1] * d[1] + m[0][2] * d[2],
            m[1][0] * d[0] + m[1][1] * d[1] + m[1][2] * d[2],
            m[2][0] * d[0] + m[2][1] * d[1] + m[2][2] * d[2],
        ]
    }

    /// Returns the composed placement `self * rhs` so `(self.compose(&rhs)).apply_point(p) == self.apply_point(rhs.apply_point(p))`.
    pub fn compose(&self, rhs: &Self) -> Self {
        let a = &self.matrix;
        let b = &rhs.matrix;
        let mut out = [[0.0; 4]; 4];
        for (i, out_row) in out.iter_mut().enumerate() {
            for (j, slot) in out_row.iter_mut().enumerate() {
                *slot =
                    a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] + a[i][3] * b[3][j];
            }
        }
        Self { matrix: out }
    }

    /// Returns the inverse rigid placement assuming an orthonormal upper-left 3x3 rotation block.
    pub fn inverse_rigid(&self) -> Self {
        let m = &self.matrix;
        let r_t = [
            [m[0][0], m[1][0], m[2][0]],
            [m[0][1], m[1][1], m[2][1]],
            [m[0][2], m[1][2], m[2][2]],
        ];
        let t = [m[0][3], m[1][3], m[2][3]];
        let inv_t = [
            -(r_t[0][0] * t[0] + r_t[0][1] * t[1] + r_t[0][2] * t[2]),
            -(r_t[1][0] * t[0] + r_t[1][1] * t[1] + r_t[1][2] * t[2]),
            -(r_t[2][0] * t[0] + r_t[2][1] * t[1] + r_t[2][2] * t[2]),
        ];
        Self {
            matrix: [
                [r_t[0][0], r_t[0][1], r_t[0][2], inv_t[0]],
                [r_t[1][0], r_t[1][1], r_t[1][2], inv_t[1]],
                [r_t[2][0], r_t[2][1], r_t[2][2], inv_t[2]],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Extracts `(origin, z_axis, x_axis)` suitable for emitting a STEP `AXIS2_PLACEMENT_3D`.
    #[inline]
    pub fn to_axis2(&self) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let m = &self.matrix;
        let origin = [m[0][3], m[1][3], m[2][3]];
        let x_axis = normalize_or_default([m[0][0], m[1][0], m[2][0]], [1.0, 0.0, 0.0]);
        let z_axis = normalize_or_default([m[0][2], m[1][2], m[2][2]], [0.0, 0.0, 1.0]);
        (origin, z_axis, x_axis)
    }

    /// Returns a copy with translation scaled by `factor` (used for unit conversion).
    #[inline]
    pub fn with_scaled_translation(&self, factor: f64) -> Self {
        let mut out = *self;
        out.matrix[0][3] *= factor;
        out.matrix[1][3] *= factor;
        out.matrix[2][3] *= factor;
        out
    }

    /// Returns `true` when every matrix entry matches identity within `tol`.
    pub fn is_identity(&self, tol: f64) -> bool {
        let id = Self::identity().matrix;
        self.matrix
            .iter()
            .flatten()
            .zip(id.iter().flatten())
            .all(|(a, b)| (a - b).abs() <= tol)
    }
}

/// Topological classification of an imported or exported STEP body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepBodyKind {
    /// Watertight closed B-Rep solid (`MANIFOLD_SOLID_BREP` / `BREP_WITH_VOIDS`).
    ClosedSolid(SolidId),
    /// Open or unclosed surface shell (`OPEN_SHELL` / `SHELL_BASED_SURFACE_MODEL`).
    OpenSurface(ShellId),
}

/// Named topological body with optional RGB styling and placement.
#[derive(Debug, Clone, PartialEq)]
pub struct StepBody {
    /// Body or part display name.
    pub name: String,
    /// Underlying solid or open shell handle inside [`StepDocument::model`].
    pub kind: StepBodyKind,
    /// Optional body-level RGB color from `STYLED_ITEM`.
    pub color: Option<StepRgb>,
    /// Optional per-face RGB overrides keyed deterministically by [`FaceId`].
    pub face_colors: BTreeMap<FaceId, StepRgb>,
    /// Rigid placement transform in assembly coordinates.
    pub placement: StepPlacement,
}

/// Hierarchical STEP assembly node referencing an optional body index and child occurrences.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepAssemblyNode {
    /// Occurrence or product name.
    pub name: String,
    /// Optional index into [`StepDocument::bodies`] for leaf/part instances.
    pub body_index: Option<usize>,
    /// Placement relative to parent node (or root assembly).
    pub placement: StepPlacement,
    /// Nested child assembly nodes.
    pub children: Vec<StepAssemblyNode>,
}

/// Semantic AP242 Product Manufacturing Information (PMI) / GD&T entity classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StepPmiKind {
    /// Geometric tolerance (`GEOMETRIC_TOLERANCE` and AP242 tolerance subtypes).
    GeometricTolerance,
    /// Datum feature identifier (`DATUM_FEATURE`, `DATUM`).
    DatumFeature,
    /// Dimensional size callout (`DIMENSIONAL_SIZE`, `DIMENSIONAL_LOCATION`).
    DimensionalSize,
    /// Draughting / presentation callout (`DRAUGHTING_CALLOUT`, `ANNOTATION_TEXT`).
    DraughtingCallout,
}

/// Structured AP242 semantic PMI / GD&T annotation preserved across STEP import and export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepPmiAnnotation {
    /// Semantic PMI category.
    pub kind: StepPmiKind,
    /// STEP Part-21 entity type name (for example `"FLATNESS_TOLERANCE"` or `"DATUM_FEATURE"`).
    pub entity_type: String,
    /// Primary label, name, or datum identifier (for example `"A"` or `"WIDTH"`).
    pub name: String,
    /// Optional textual description or callout text.
    pub description: String,
    /// Optional numeric magnitude (tolerance zone or nominal size) in active length units.
    pub value: Option<f64>,
    /// Referenced datum letters or identifiers (for example `["A", "B"]`).
    pub datum_refs: Vec<String>,
    /// Zero-based indices into the exported `ADVANCED_FACE` list referencing anchor faces.
    #[serde(default)]
    pub face_indices: Vec<usize>,
    /// Optional material condition modifier (`"MMC"`, `"LMC"`, or `"RFS"`).
    #[serde(default)]
    pub modifier: Option<String>,
}

/// Opaque non-geometric STEP metadata chunk preserved across Part-21 import and export.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
pub struct StepOpaqueMetadata {
    /// Metadata classification (`"comment"`, `"header_record"`, or custom key).
    pub kind: String,
    /// Raw or decoded Part-21 metadata payload text.
    pub content: String,
}

/// Complete imported STEP document containing geometry, topology, assembly tree, PMI, and report.
#[derive(Debug, Clone)]
pub struct StepDocument {
    /// Detected STEP application protocol (`Ap214` or `Ap242`).
    pub protocol: StepProtocol,
    /// Primary length unit declared by the source STEP file.
    pub source_unit: StepLengthUnit,
    /// B-Rep arena storing all imported solids, shells, faces, edges, and vertices.
    pub model: BrepModel,
    /// Imported closed solids and open surface shells.
    pub bodies: Vec<StepBody>,
    /// Hierarchical assembly tree (empty or flat when single-part).
    pub assembly: Vec<StepAssemblyNode>,
    /// Preserved AP242 semantic PMI / GD&T annotations decoded from the STEP file.
    pub pmi_annotations: Vec<StepPmiAnnotation>,
    /// Opaque non-geometric metadata preserved across Part-21 import and export.
    pub opaque_metadata: Vec<StepOpaqueMetadata>,
    /// Summary of entity counts, healing repairs, and non-fatal warnings.
    pub report: StepImportReport,
}

/// Alias for [`StepDocument`] returned by [`crate::import::import_step`].
pub type StepImportResult = StepDocument;

/// Configuration options controlling STEP import and vendor geometry healing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepImportConfig {
    /// Enables tolerant vertex/edge/pcurve/normal healing and sewing.
    pub heal: bool,
    /// Maximum vertex/edge gap tolerance in millimetres used during sewing.
    pub sew_max_tolerance_mm: f64,
    /// Minimum working tolerance floor in millimetres.
    pub min_tolerance_mm: f64,
    /// Enables detection and removal of degenerate sliver faces below `sliver_area_tol_mm2`.
    pub remove_slivers: bool,
    /// Minimum face area threshold in `mm^2` below which faces are treated as slivers.
    pub sliver_area_tol_mm2: f64,
    /// Target length unit into which imported coordinates are scaled.
    pub target_unit: StepLengthUnit,
}

impl Default for StepImportConfig {
    #[inline]
    fn default() -> Self {
        Self {
            heal: true,
            sew_max_tolerance_mm: 0.05,
            min_tolerance_mm: 1e-7,
            remove_slivers: true,
            sliver_area_tol_mm2: 1e-8,
            target_unit: StepLengthUnit::Millimetre,
        }
    }
}

/// Summary report emitted by [`crate::import::import_step`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct StepImportReport {
    /// Total Part-21 entity instances parsed from `DATA;`.
    pub entity_count: usize,
    /// Number of closed manifold solids produced.
    pub closed_solids: usize,
    /// Number of open/unclosed surface shells preserved.
    pub open_surfaces: usize,
    /// Number of duplicate/gapped vertices merged during healing.
    pub merged_vertices: usize,
    /// Number of duplicate/gapped edges merged during healing.
    pub merged_edges: usize,
    /// Number of edges split at T-junctions during healing.
    pub split_edges: usize,
    /// Number of faces reoriented during shell sewing.
    pub flipped_faces: usize,
    /// Number of degenerate/sliver faces removed.
    pub removed_slivers: usize,
    /// Number of missing or out-of-sync 2D pcurves rebuilt.
    pub repaired_pcurves: usize,
    /// Non-fatal warnings recorded for partial, open, or repaired vendor geometry.
    pub warnings: Vec<String>,
}

/// Configuration options controlling STEP AP214/AP242 export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepExportConfig {
    /// Target STEP application protocol (`Ap214` or `Ap242`).
    pub protocol: StepProtocol,
    /// Length unit written into the STEP unit context (inputs are assumed in millimetres).
    pub unit: StepLengthUnit,
    /// Model name recorded in `FILE_NAME` and root product.
    pub name: String,
    /// Author recorded in `FILE_NAME`.
    pub author: String,
    /// Organization recorded in `FILE_NAME`.
    pub organization: String,
    /// Optional AP242 semantic PMI / GD&T annotations emitted when `protocol == StepProtocol::Ap242`.
    pub pmi_annotations: Vec<StepPmiAnnotation>,
    /// Opaque metadata chunks re-emitted deterministically during STEP export.
    #[serde(default)]
    pub opaque_metadata: Vec<StepOpaqueMetadata>,
}

impl Default for StepExportConfig {
    #[inline]
    fn default() -> Self {
        Self {
            protocol: StepProtocol::Ap242,
            unit: StepLengthUnit::Millimetre,
            name: "calibr_model".to_string(),
            author: "calibr".to_string(),
            organization: "calibr".to_string(),
            pmi_annotations: Vec::new(),
            opaque_metadata: Vec::new(),
        }
    }
}
