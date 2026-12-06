//! Multi-body CAD scene state, engineering materials, shading modes, diff tags, and selection.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{
    BrepModel, EdgeId, FaceId, RenderMeshF32, SolidId, TessellatedMesh, TessellationLod, VertexId,
};
use calibr_model::BodyId;
use serde::{Deserialize, Serialize};

use crate::camera::OrbitCamera;
use crate::error::ViewError;
use crate::section::SectionSet;
use crate::theme::ThemeMode;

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
        }
    }
}

impl Default for DisplayMaterial {
    #[inline]
    fn default() -> Self {
        Self::aluminum()
    }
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
    /// Visibility toggle.
    pub visible: bool,
    /// Fastener flag allowing section views to skip cutting standard hardware.
    pub is_fastener: bool,
    /// Unmatched free boundary edges (`(a, b)`) highlighted on open surfaces.
    pub open_boundary_edges: Vec<([f64; 3], [f64; 3])>,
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
    /// Toggles the RGB coordinate axis triad.
    pub show_triad: bool,
    /// Mold/tooling pull vector used by [`ShadingMode::DraftAngle`].
    pub draft_pull_dir: [f64; 3],
    /// Sensitivity multiplier for [`ShadingMode::Curvature`].
    pub curvature_scale: f64,
    /// Stripe frequency for [`ShadingMode::Zebra`].
    pub zebra_freq: u32,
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
            show_triad: true,
            draft_pull_dir: [0.0, 0.0, 1.0],
            curvature_scale: 1.0,
            zebra_freq: 12,
        }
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

    /// Inserts an already-tessellated `mesh` (closed solid or open surface) as body `id`.
    pub fn add_mesh(
        &mut self,
        id: BodyId,
        name: impl Into<String>,
        mesh: TessellatedMesh,
        material: DisplayMaterial,
        is_fastener: bool,
    ) -> Result<(), ViewError> {
        let render_mesh = mesh.to_render_buffers(self.camera.eye);
        let open_boundary_edges = detect_open_boundary_edges(&mesh);
        self.bodies.insert(
            id,
            SceneBody {
                id,
                name: name.into(),
                mesh,
                render_mesh,
                material,
                diff_tag: DiffTag::Unchanged,
                visible: true,
                is_fastener,
                open_boundary_edges,
            },
        );
        Ok(())
    }

    /// Removes body `id` from the scene if present.
    pub fn remove_body(&mut self, id: BodyId) -> Option<SceneBody> {
        self.selection.selected_bodies.remove(&id);
        self.selection.selected_faces.retain(|&(bid, _)| bid != id);
        self.selection.selected_edges.retain(|&(bid, _)| bid != id);
        if self.hover.body_id == Some(id) {
            self.hover = HoverState::default();
        }
        self.bodies.remove(&id)
    }

    /// Computes the combined axis-aligned bounding box `([min], [max])` of all visible bodies.
    pub fn bounding_box(&self) -> Option<([f64; 3], [f64; 3])> {
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        let mut any = false;

        for body in self.bodies.values() {
            if !body.visible {
                continue;
            }
            for &p in &body.mesh.welded_positions {
                any = true;
                for k in 0..3 {
                    bmin[k] = bmin[k].min(p[k]);
                    bmax[k] = bmax[k].max(p[k]);
                }
            }
        }

        if any && bmin[0].is_finite() && bmax[0].is_finite() {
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
        }
    }
}

/// Detects unmatched half-edges `(a, b)` lacking a reversed twin `(b, a)` in `mesh`.
fn detect_open_boundary_edges(mesh: &TessellatedMesh) -> Vec<([f64; 3], [f64; 3])> {
    let mut directed_counts: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for &[a, b, c] in &mesh.welded_triangles {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if u != v {
                *directed_counts.entry((u, v)).or_insert(0) += 1;
            }
        }
    }

    let mut out = Vec::new();
    for (&(u, v), &cnt) in &directed_counts {
        if cnt > 0 && !directed_counts.contains_key(&(v, u)) {
            out.push((mesh.welded_positions[u], mesh.welded_positions[v]));
        }
    }
    out
}
