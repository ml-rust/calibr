//! Shared data model types for mesh, vector, and URDF interchange.

use std::collections::BTreeMap;

use cadr::brep::{BrepModel, FaceId, SolidId, TessellatedMesh, TessellationLod, tessellate_solid};
use serde::{Deserialize, Serialize};

use crate::error::IoError;
use crate::math::{cross3, dot3, norm3, normalize_or_default, sub3};

/// Interchange formats supported by Calibr.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ExportFormat {
    /// ISO 10303-21 STEP B-Rep.
    Step,
    /// Binary or ASCII STL triangle mesh.
    Stl,
    /// 3MF manufacturing package.
    ThreeMf,
    /// Wavefront OBJ triangle mesh.
    Obj,
    /// glTF 2.0 binary scene (`.glb`).
    Glb,
    /// True-arc ASCII DXF.
    Dxf,
    /// True-arc SVG 2D vector drawing.
    Svg,
    /// Unified Robot Description Format (`.urdf`) with companion meshes.
    Urdf,
}

/// Linear length units used across mesh, 2D vector, and robotics interchange formats.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum IoUnit {
    /// Millimetres (`1.0 mm`).
    #[default]
    Millimetre,
    /// Metres (`1000.0 mm`).
    Metre,
    /// International inches (`25.4 mm`).
    Inch,
}

impl IoUnit {
    /// Returns the scale factor multiplying coordinates in `self` to millimetres.
    #[inline]
    #[must_use]
    pub const fn scale_to_mm(self) -> f64 {
        match self {
            Self::Millimetre => 1.0,
            Self::Metre => 1000.0,
            Self::Inch => 25.4,
        }
    }

    /// Returns the scale factor multiplying coordinates in `self` to metres.
    #[inline]
    #[must_use]
    pub const fn scale_to_m(self) -> f64 {
        match self {
            Self::Millimetre => 0.001,
            Self::Metre => 1.0,
            Self::Inch => 0.0254,
        }
    }

    /// Returns the scale factor converting values in `self` into `target`.
    #[inline]
    #[must_use]
    pub fn conversion_factor(self, target: Self) -> f64 {
        if self == target {
            1.0
        } else {
            self.scale_to_mm() / target.scale_to_mm()
        }
    }
}

/// Normalized linear RGBA color in `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IoColorRgba {
    /// Red channel intensity in `[0.0, 1.0]`.
    pub r: f32,
    /// Green channel intensity in `[0.0, 1.0]`.
    pub g: f32,
    /// Blue channel intensity in `[0.0, 1.0]`.
    pub b: f32,
    /// Alpha opacity in `[0.0, 1.0]`.
    pub a: f32,
}

impl Default for IoColorRgba {
    #[inline]
    fn default() -> Self {
        Self {
            r: 0.8,
            g: 0.8,
            b: 0.8,
            a: 1.0,
        }
    }
}

impl IoColorRgba {
    /// Constructs an [`IoColorRgba`] clamping finite channel values to `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self {
            r: sanitize_unit_f32(r, 0.0),
            g: sanitize_unit_f32(g, 0.0),
            b: sanitize_unit_f32(b, 0.0),
            a: sanitize_unit_f32(a, 1.0),
        }
    }

    /// Constructs an opaque [`IoColorRgba`] from RGB channels in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn rgb(r: f32, g: f32, b: f32) -> Self {
        Self::new(r, g, b, 1.0)
    }
}

#[inline]
fn sanitize_unit_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        fallback
    }
}

/// Physically based metallic-roughness surface material for glTF 2.0 and mesh interchange.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PbrMaterial {
    /// Human-readable material name.
    pub name: String,
    /// Linear RGBA base color factor `[r, g, b, a]` in `[0.0, 1.0]`.
    pub base_color_factor: [f32; 4],
    /// Metallic factor in `[0.0, 1.0]`.
    pub metallic_factor: f32,
    /// Perceptual roughness factor in `[0.0, 1.0]`.
    pub roughness_factor: f32,
    /// Linear RGB emissive radiance factor `[r, g, b]` (`>= 0.0`).
    pub emissive_factor: [f32; 3],
    /// Renders both front and back faces without culling when `true`.
    pub double_sided: bool,
}

/// Preserved foreign format metadata entries across import and export.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ForeignMetadata {
    /// Source interchange format identifier (for example `"gltf"`).
    pub format: String,
    /// Preserved metadata key-value entries keyed deterministically by name.
    pub entries: BTreeMap<String, String>,
}

impl Default for PbrMaterial {
    #[inline]
    fn default() -> Self {
        Self {
            name: "default".to_string(),
            base_color_factor: [0.8, 0.8, 0.8, 1.0],
            metallic_factor: 0.0,
            roughness_factor: 0.6,
            emissive_factor: [0.0, 0.0, 0.0],
            double_sided: false,
        }
    }
}

impl PbrMaterial {
    /// Validates that all material scalar factors are finite and within valid PBR ranges.
    pub fn validate(&self) -> Result<(), IoError> {
        if self
            .base_color_factor
            .iter()
            .any(|&c| !c.is_finite() || !(0.0..=1.0).contains(&c))
        {
            return Err(IoError::InvalidInput(format!(
                "material '{}' base_color_factor channels must be finite and in [0.0, 1.0]",
                self.name
            )));
        }
        if !self.metallic_factor.is_finite() || !(0.0..=1.0).contains(&self.metallic_factor) {
            return Err(IoError::InvalidInput(format!(
                "material '{}' metallic_factor must be finite and in [0.0, 1.0]",
                self.name
            )));
        }
        if !self.roughness_factor.is_finite() || !(0.0..=1.0).contains(&self.roughness_factor) {
            return Err(IoError::InvalidInput(format!(
                "material '{}' roughness_factor must be finite and in [0.0, 1.0]",
                self.name
            )));
        }
        if self
            .emissive_factor
            .iter()
            .any(|&c| !c.is_finite() || c < 0.0)
        {
            return Err(IoError::InvalidInput(format!(
                "material '{}' emissive_factor channels must be finite and >= 0.0",
                self.name
            )));
        }
        Ok(())
    }
}

/// Interchange triangle mesh with optional vertex normals, UVs, B-Rep face provenance, and PBR material.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IoMesh {
    /// Mesh or object name.
    pub name: String,
    /// Vertex positions `[x, y, z]`.
    pub positions: Vec<[f64; 3]>,
    /// Optional per-vertex normals aligned 1-to-1 with `positions`.
    pub normals: Option<Vec<[f64; 3]>>,
    /// Counter-clockwise outward triangle vertex triplets indexing `positions`.
    pub triangles: Vec<[usize; 3]>,
    /// Optional source [`FaceId`] per triangle (`triangles.len()` entries when populated).
    #[serde(skip)]
    pub triangle_faces: Vec<FaceId>,
    /// Optional uniform PBR/display RGBA color.
    #[serde(default)]
    pub color: Option<IoColorRgba>,
    /// Optional per-vertex texture coordinates (`TEXCOORD_0`) aligned 1-to-1 with `positions`.
    #[serde(default)]
    pub uvs: Vec<[f32; 2]>,
    /// Optional full PBR metallic-roughness material definition.
    #[serde(default)]
    pub material: Option<PbrMaterial>,
    /// Optional opaque foreign metadata preserved across format round-trips.
    #[serde(default)]
    pub foreign_metadata: Option<ForeignMetadata>,
}

impl IoMesh {
    /// Builds an [`IoMesh`] from a `cadr` watertight [`TessellatedMesh`].
    pub fn from_tessellated(
        name: impl Into<String>,
        mesh: &TessellatedMesh,
        color: Option<IoColorRgba>,
    ) -> Self {
        let mut norm_acc = vec![[0.0_f64; 3]; mesh.welded_positions.len()];
        for (tri, nrm_tri) in mesh.welded_triangles.iter().zip(mesh.face_normals.iter()) {
            let (Some(&pa), Some(&pb), Some(&pc)) = (
                mesh.welded_positions.get(tri[0]),
                mesh.welded_positions.get(tri[1]),
                mesh.welded_positions.get(tri[2]),
            ) else {
                continue;
            };
            let area_x2 = norm3(cross3(sub3(pb, pa), sub3(pc, pa)));
            let w = if area_x2.is_finite() && area_x2 > 1e-24 {
                area_x2
            } else {
                1.0
            };
            for (&vi, &cn) in tri.iter().zip(nrm_tri.iter()) {
                if let Some(acc) = norm_acc.get_mut(vi) {
                    acc[0] += cn[0] * w;
                    acc[1] += cn[1] * w;
                    acc[2] += cn[2] * w;
                }
            }
        }
        let normals: Vec<[f64; 3]> = norm_acc
            .into_iter()
            .map(|v| normalize_or_default(v, [0.0, 0.0, 1.0]))
            .collect();

        Self {
            name: name.into(),
            positions: mesh.welded_positions.clone(),
            normals: Some(normals),
            triangles: mesh.welded_triangles.clone(),
            triangle_faces: mesh.triangle_faces.clone(),
            color,
            uvs: Vec::new(),
            material: None,
            foreign_metadata: None,
        }
    }

    /// Tessellates `solid` in `model` at `lod` and converts it into an [`IoMesh`].
    pub fn from_solid(
        name: impl Into<String>,
        model: &BrepModel,
        solid: SolidId,
        lod: TessellationLod,
        color: Option<IoColorRgba>,
    ) -> Result<Self, IoError> {
        let tess = tessellate_solid(model, solid, lod)?;
        Ok(Self::from_tessellated(name, &tess, color))
    }

    /// Computes shift-invariant signed enclosed volume via the Divergence Theorem.
    #[must_use]
    pub fn signed_volume(&self) -> f64 {
        let Some(&anchor) = self.positions.first() else {
            return 0.0;
        };
        let mut sum = 0.0_f64;
        for &[ia, ib, ic] in &self.triangles {
            let (Some(&pa), Some(&pb), Some(&pc)) = (
                self.positions.get(ia),
                self.positions.get(ib),
                self.positions.get(ic),
            ) else {
                continue;
            };
            let a = sub3(pa, anchor);
            let b = sub3(pb, anchor);
            let c = sub3(pc, anchor);
            sum += dot3(a, cross3(b, c));
        }
        sum / 6.0
    }

    /// Computes total surface area across all triangles.
    #[must_use]
    pub fn surface_area(&self) -> f64 {
        let mut sum = 0.0_f64;
        for &[ia, ib, ic] in &self.triangles {
            let (Some(&pa), Some(&pb), Some(&pc)) = (
                self.positions.get(ia),
                self.positions.get(ib),
                self.positions.get(ic),
            ) else {
                continue;
            };
            sum += 0.5 * norm3(cross3(sub3(pb, pa), sub3(pc, pa)));
        }
        sum
    }

    /// Returns the tight axis-aligned bounding box `(min, max)` of `positions`, or `None` if empty or non-finite.
    #[must_use]
    pub fn bounding_box(&self) -> Option<([f64; 3], [f64; 3])> {
        let first = self.positions.first()?;
        if !first[0].is_finite() || !first[1].is_finite() || !first[2].is_finite() {
            return None;
        }
        let mut min = *first;
        let mut max = *first;
        for &p in &self.positions[1..] {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return None;
            }
            for k in 0..3 {
                if p[k] < min[k] {
                    min[k] = p[k];
                }
                if p[k] > max[k] {
                    max[k] = p[k];
                }
            }
        }
        Some((min, max))
    }

    /// Validates vertex finiteness, optional normal alignment, triangle bounds, face map length, and color range.
    pub fn validate(&self) -> Result<(), IoError> {
        let n_verts = self.positions.len();
        for (idx, &p) in self.positions.iter().enumerate() {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(IoError::InvalidInput(format!(
                    "mesh '{}' vertex {idx} has non-finite coordinates",
                    self.name
                )));
            }
        }

        if let Some(normals) = &self.normals {
            if normals.len() != n_verts {
                return Err(IoError::InvalidInput(format!(
                    "mesh '{}' normals count ({}) does not match positions count ({n_verts})",
                    self.name,
                    normals.len()
                )));
            }
            for (idx, &n) in normals.iter().enumerate() {
                let len_sq = dot3(n, n);
                if !n[0].is_finite()
                    || !n[1].is_finite()
                    || !n[2].is_finite()
                    || !len_sq.is_finite()
                    || len_sq <= 1e-30
                {
                    return Err(IoError::InvalidInput(format!(
                        "mesh '{}' normal {idx} is zero or non-finite",
                        self.name
                    )));
                }
            }
        }

        for (t_idx, &[a, b, c]) in self.triangles.iter().enumerate() {
            if a >= n_verts || b >= n_verts || c >= n_verts {
                return Err(IoError::InvalidInput(format!(
                    "mesh '{}' triangle {t_idx} index [{a}, {b}, {c}] out of bounds for {n_verts} vertices",
                    self.name
                )));
            }
            if a == b || b == c || c == a {
                return Err(IoError::InvalidInput(format!(
                    "mesh '{}' triangle {t_idx} contains repeated vertex indices [{a}, {b}, {c}]",
                    self.name
                )));
            }
        }

        if !self.triangle_faces.is_empty() && self.triangle_faces.len() != self.triangles.len() {
            return Err(IoError::InvalidInput(format!(
                "mesh '{}' triangle_faces count ({}) does not match triangles count ({})",
                self.name,
                self.triangle_faces.len(),
                self.triangles.len()
            )));
        }

        if let Some(color) = self.color {
            let channels = [color.r, color.g, color.b, color.a];
            if channels
                .iter()
                .any(|&c| !c.is_finite() || !(0.0..=1.0).contains(&c))
            {
                return Err(IoError::InvalidInput(format!(
                    "mesh '{}' color channels must be finite and in [0.0, 1.0]",
                    self.name
                )));
            }
        }

        if !self.uvs.is_empty() {
            if self.uvs.len() != n_verts {
                return Err(IoError::InvalidInput(format!(
                    "mesh '{}' uvs count ({}) does not match positions count ({n_verts})",
                    self.name,
                    self.uvs.len()
                )));
            }
            for (idx, &uv) in self.uvs.iter().enumerate() {
                if !uv[0].is_finite() || !uv[1].is_finite() {
                    return Err(IoError::InvalidInput(format!(
                        "mesh '{}' uv {idx} has non-finite coordinates",
                        self.name
                    )));
                }
            }
        }

        if let Some(mat) = &self.material {
            mat.validate()?;
        }

        Ok(())
    }
}
