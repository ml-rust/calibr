//! Multi-body CAD scene state, engineering materials, shading modes, diff tags, and selection.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{
    BrepModel, EdgeId, FaceId, RenderMeshF32, SolidId, TessellatedEdge, TessellatedMesh,
    TessellationLod, VertexId,
};
use calibr_model::BodyId;
use serde::{Deserialize, Serialize};

use crate::camera::OrbitCamera;
use crate::error::ViewError;
use crate::pbr::HdriEnvironment;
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
    /// View-local axis-aligned bounds `(min_xy, max_xy)` in mm.
    pub bounds_mm: ([f64; 2], [f64; 2]),
    /// Engineering dimension annotations in view-local mm.
    pub dimensions: Vec<DrawingDim2d>,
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
    /// Draws third-angle projection symbol when `true`.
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
    /// Smooth same-face periodic UV seam edges omitted from display edges.
    pub seam_edges: BTreeSet<EdgeId>,
    /// Optional per-vertex scalar field (parallel to `mesh.welded_positions`) for FEA contour shading.
    pub vertex_scalars: Option<Vec<f32>>,
}

impl SceneBody {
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
    /// Active procedural HDRI environment used by [`ShadingMode::RealisticPbr`].
    pub hdri_env: HdriEnvironment,
    /// Enables screen-space depth ambient occlusion post-pass.
    pub enable_ssao: bool,
    /// Enables soft directional ground-plane shadow attenuation on the `z = 0` plane.
    pub enable_ground_shadow: bool,
    /// Optional FEA scalar contour colorbar legend.
    pub scalar_legend: Option<ScalarColorbar>,
    /// Optional 2D orthographic multi-view engineering drawing sheet rendered in paper space.
    pub drawing_sheet: Option<DrawingSheetRender>,
    /// Optional 3D world-space overlay line segments (sketch, measure, load arrows, supports).
    pub overlays: Vec<OverlayLine3d>,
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
            hdri_env: HdriEnvironment::StudioSoftbox,
            enable_ssao: false,
            enable_ground_shadow: false,
            scalar_legend: None,
            drawing_sheet: None,
            overlays: Vec::new(),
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
        let seam_edges = detect_seam_edges(&mesh);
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
                seam_edges,
                vertex_scalars: None,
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
            let dot_u = n0_u[0] * n1_u[0] + n0_u[1] * n1_u[1] + n0_u[2] * n1_u[2];
            let dot_v = n0_v[0] * n1_v[0] + n0_v[1] * n1_v[1] + n0_v[2] * n1_v[2];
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
}
