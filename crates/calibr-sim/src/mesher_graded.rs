//! Analysis-only B-Rep UV patch imprinting, Lipschitz-graded spatial sizing fields,
//! graded surface refinement, and adaptive octree interior point seeding.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::{PI, TAU};

use cadr::brep::{
    BrepError, BrepModel, Curve, Curve2d, EdgeId, FaceId, SewConfig, SolidId, Surface, TriangleBvh,
    TrimCurveInput, TrimmedEdgeSegment, TrimmedRegion2d, sew_faces, split_face_in_uv,
};

use super::{
    ElementOrder, TetMesh, generate_tet_mesh_from_solid_with_sizing, lawson_flip_planar,
    orient_planar_tri, recovery::push_quad_split, sorted_edge_key, winding_number,
};
use crate::error::{SimError, add3, cross3, dot3, norm_sq3, norm3, scale3, sub3};

const DEFAULT_LIPSCHITZ_GROWTH: f64 = 1.35;

/// Localized geometric sub-region on a host B-Rep face for imprinting and local mesh refinement.
#[derive(Debug, Clone, PartialEq)]
pub enum LocalizedRegionSpec {
    /// Circular patch of diameter `diameter_mm` centered near `center_mm` on `face`.
    CircularPatch {
        /// Host B-Rep face handle.
        face: FaceId,
        /// Patch center `[x, y, z]` in millimeters.
        center_mm: [f64; 3],
        /// Patch diameter in millimeters (`> 0`).
        diameter_mm: f64,
    },
    /// Oriented rectangular patch of size `width_mm x height_mm` centered near `center_mm` on `face`.
    RectPatch {
        /// Host B-Rep face handle.
        face: FaceId,
        /// Patch center `[x, y, z]` in millimeters.
        center_mm: [f64; 3],
        /// Full width along `tangent_u` in millimeters (`> 0`).
        width_mm: f64,
        /// Full height perpendicular to `tangent_u` on the face in millimeters (`> 0`).
        height_mm: f64,
        /// Preferred in-plane U direction vector.
        tangent_u: [f64; 3],
    },
}

impl LocalizedRegionSpec {
    /// Returns the host [`FaceId`] targeted by this region.
    #[must_use]
    pub const fn host_face(&self) -> FaceId {
        match self {
            Self::CircularPatch { face, .. } | Self::RectPatch { face, .. } => *face,
        }
    }

    /// Returns the 3D center coordinate in millimeters.
    #[must_use]
    pub const fn center_mm(&self) -> [f64; 3] {
        match self {
            Self::CircularPatch { center_mm, .. } | Self::RectPatch { center_mm, .. } => *center_mm,
        }
    }

    /// Validates positive finite dimensions.
    pub fn validate(&self) -> Result<(), SimError> {
        match self {
            Self::CircularPatch {
                center_mm,
                diameter_mm,
                ..
            } => {
                if !center_mm.iter().all(|v| v.is_finite()) {
                    return Err(SimError::InvalidParameter(
                        "CircularPatch center_mm must be finite".to_string(),
                    ));
                }
                if !diameter_mm.is_finite() || *diameter_mm <= 0.0 {
                    return Err(SimError::InvalidParameter(format!(
                        "CircularPatch diameter_mm must be finite and > 0, got {diameter_mm}"
                    )));
                }
            }
            Self::RectPatch {
                center_mm,
                width_mm,
                height_mm,
                tangent_u,
                ..
            } => {
                if !center_mm.iter().all(|v| v.is_finite())
                    || !tangent_u.iter().all(|v| v.is_finite())
                {
                    return Err(SimError::InvalidParameter(
                        "RectPatch center_mm and tangent_u must be finite".to_string(),
                    ));
                }
                if !width_mm.is_finite() || *width_mm <= 0.0 {
                    return Err(SimError::InvalidParameter(format!(
                        "RectPatch width_mm must be finite and > 0, got {width_mm}"
                    )));
                }
                if !height_mm.is_finite() || *height_mm <= 0.0 {
                    return Err(SimError::InvalidParameter(format!(
                        "RectPatch height_mm must be finite and > 0, got {height_mm}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Checks whether 3D point `p` lies inside the region footprint on `surface`.
    fn contains_point(&self, surface: &Surface, p: [f64; 3], tol_mm: f64) -> bool {
        match self {
            Self::CircularPatch {
                center_mm,
                diameter_mm,
                ..
            } => {
                let c = project_point_onto_surface(surface, *center_mm).unwrap_or(*center_mm);
                let r = 0.5 * diameter_mm + tol_mm;
                norm3(sub3(p, c)) <= r
            }
            Self::RectPatch {
                center_mm,
                width_mm,
                height_mm,
                tangent_u,
                ..
            } => {
                let Ok(frame) = surface_tangent_frame(surface, *center_mm, Some(*tangent_u)) else {
                    return false;
                };
                let rel = sub3(p, frame.center);
                let du = dot3(rel, frame.u).abs();
                let dv = dot3(rel, frame.v).abs();
                du <= 0.5 * width_mm + tol_mm && dv <= 0.5 * height_mm + tol_mm
            }
        }
    }
}

/// 3D geometric region used by [`MeshControlSpec`].
#[derive(Debug, Clone, PartialEq)]
pub enum MeshControlRegion {
    /// Spherical refinement core centered at `center_mm` with radius `radius_mm`.
    Sphere {
        /// Sphere center in millimeters.
        center_mm: [f64; 3],
        /// Sphere radius in millimeters (`>= 0`).
        radius_mm: f64,
    },
    /// Axis-aligned refinement box `[min_mm, max_mm]`.
    Box {
        /// Minimum corner in millimeters.
        min_mm: [f64; 3],
        /// Maximum corner in millimeters.
        max_mm: [f64; 3],
    },
    /// Oriented refinement box with orthonormal `axes` and `half_extents_mm`.
    OrientedBox {
        /// Box center in millimeters.
        center_mm: [f64; 3],
        /// Half-extents along `[axes[0], axes[1], axes[2]]` in millimeters (`>= 0`).
        half_extents_mm: [f64; 3],
        /// Orthonormal local frame axes.
        axes: [[f64; 3]; 3],
    },
}

impl MeshControlRegion {
    /// Distance outside this region (`0.0` inside).
    fn distance_outside(&self, p: [f64; 3]) -> f64 {
        match self {
            Self::Sphere {
                center_mm,
                radius_mm,
            } => (norm3(sub3(p, *center_mm)) - *radius_mm).max(0.0),
            Self::Box { min_mm, max_mm } => {
                let mut sq = 0.0_f64;
                for d in 0..3 {
                    let lo = min_mm[d].min(max_mm[d]);
                    let hi = min_mm[d].max(max_mm[d]);
                    let ex = if p[d] < lo {
                        lo - p[d]
                    } else if p[d] > hi {
                        p[d] - hi
                    } else {
                        0.0
                    };
                    sq += ex * ex;
                }
                sq.sqrt()
            }
            Self::OrientedBox {
                center_mm,
                half_extents_mm,
                axes,
            } => {
                let rel = sub3(p, *center_mm);
                let mut sq = 0.0_f64;
                for i in 0..3 {
                    let coord = dot3(rel, axes[i]).abs();
                    let ex = (coord - half_extents_mm[i]).max(0.0);
                    sq += ex * ex;
                }
                sq.sqrt()
            }
        }
    }
}

/// Explicit local element-size control with Lipschitz gradation rate.
#[derive(Debug, Clone, PartialEq)]
pub struct MeshControlSpec {
    /// 3D region where `element_size_mm` applies.
    pub region: MeshControlRegion,
    /// Target local element edge length in millimeters (`> 0`).
    pub element_size_mm: f64,
    /// Geometric Lipschitz gradation rate (`> 1.0`, default `1.35`).
    pub growth_rate: f64,
}

impl MeshControlSpec {
    /// Creates a spherical mesh control with default growth rate `1.35`.
    #[must_use]
    pub const fn sphere(center_mm: [f64; 3], radius_mm: f64, element_size_mm: f64) -> Self {
        Self {
            region: MeshControlRegion::Sphere {
                center_mm,
                radius_mm,
            },
            element_size_mm,
            growth_rate: DEFAULT_LIPSCHITZ_GROWTH,
        }
    }

    /// Creates an axis-aligned box mesh control with default growth rate `1.35`.
    #[must_use]
    pub const fn box_region(min_mm: [f64; 3], max_mm: [f64; 3], element_size_mm: f64) -> Self {
        Self {
            region: MeshControlRegion::Box { min_mm, max_mm },
            element_size_mm,
            growth_rate: DEFAULT_LIPSCHITZ_GROWTH,
        }
    }

    /// Returns this control with an explicit Lipschitz growth rate (`> 1.0`).
    #[must_use]
    pub const fn with_growth_rate(mut self, growth_rate: f64) -> Self {
        self.growth_rate = growth_rate;
        self
    }

    /// Validates positive finite sizing parameters.
    pub fn validate(&self) -> Result<(), SimError> {
        if !self.element_size_mm.is_finite() || self.element_size_mm <= 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "MeshControlSpec element_size_mm must be finite and > 0, got {}",
                self.element_size_mm
            )));
        }
        if !self.growth_rate.is_finite() || self.growth_rate <= 1.0 {
            return Err(SimError::InvalidParameter(format!(
                "MeshControlSpec growth_rate must be finite and > 1.0, got {}",
                self.growth_rate
            )));
        }
        match &self.region {
            MeshControlRegion::Sphere {
                center_mm,
                radius_mm,
            } => {
                if !center_mm.iter().all(|v| v.is_finite())
                    || !radius_mm.is_finite()
                    || *radius_mm < 0.0
                {
                    return Err(SimError::InvalidParameter(
                        "MeshControlRegion::Sphere requires finite center and radius >= 0"
                            .to_string(),
                    ));
                }
            }
            MeshControlRegion::Box { min_mm, max_mm } => {
                if !min_mm.iter().all(|v| v.is_finite()) || !max_mm.iter().all(|v| v.is_finite()) {
                    return Err(SimError::InvalidParameter(
                        "MeshControlRegion::Box requires finite coordinates".to_string(),
                    ));
                }
            }
            MeshControlRegion::OrientedBox {
                center_mm,
                half_extents_mm,
                axes,
            } => {
                if !center_mm.iter().all(|v| v.is_finite())
                    || !half_extents_mm.iter().all(|v| v.is_finite() && *v >= 0.0)
                    || !axes.iter().flatten().all(|v| v.is_finite())
                {
                    return Err(SimError::InvalidParameter(
                        "MeshControlRegion::OrientedBox requires finite coordinates and non-negative extents".to_string(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Single refinement source inside [`MeshSizingField`].
#[derive(Debug, Clone, PartialEq)]
pub struct SizingSource {
    /// Region where `h_local` holds.
    pub region: MeshControlRegion,
    /// Target local edge length in millimeters.
    pub h_local: f64,
    /// Lipschitz growth rate (`> 1.0`).
    pub growth_rate: f64,
}

/// Spatial sizing field `h(x, y, z)` combining global baseline edge length and Lipschitz-graded
/// refinement sources (`g = 1.35`).
#[derive(Debug, Clone, PartialEq)]
pub struct MeshSizingField {
    /// Global maximum target element edge length in millimeters.
    pub h_global: f64,
    /// Local refinement sources.
    pub sources: Vec<SizingSource>,
}

impl MeshSizingField {
    /// Creates a uniform sizing field with constant edge size `h_global`.
    pub fn uniform(h_global: f64) -> Result<Self, SimError> {
        if !h_global.is_finite() || h_global <= 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "default_edge_mm must be finite and positive, got {h_global}"
            )));
        }
        Ok(Self {
            h_global,
            sources: Vec::new(),
        })
    }

    /// Builds a Lipschitz-graded sizing field (`g = 1.35`) from `regions` and explicit `controls`.
    pub fn from_regions_and_controls(
        model: &BrepModel,
        h_global: f64,
        regions: &[LocalizedRegionSpec],
        controls: &[MeshControlSpec],
    ) -> Result<Self, SimError> {
        let mut field = Self::uniform(h_global)?;
        for reg in regions {
            reg.validate()?;
            match reg {
                LocalizedRegionSpec::CircularPatch {
                    face,
                    center_mm,
                    diameter_mm,
                } => {
                    let center = model
                        .faces
                        .get(*face)
                        .and_then(|f| project_point_onto_surface(&f.surface, *center_mm).ok())
                        .unwrap_or(*center_mm);
                    let h_local = (diameter_mm / 9.5).min(h_global).max(1e-3);
                    field.sources.push(SizingSource {
                        region: MeshControlRegion::Sphere {
                            center_mm: center,
                            radius_mm: 0.55 * diameter_mm,
                        },
                        h_local,
                        growth_rate: DEFAULT_LIPSCHITZ_GROWTH,
                    });
                }
                LocalizedRegionSpec::RectPatch {
                    face,
                    center_mm,
                    width_mm,
                    height_mm,
                    tangent_u,
                } => {
                    let min_side = width_mm.min(*height_mm);
                    let h_local = (min_side / 8.0).min(h_global).max(1e-3);
                    let region = if let Some(f) = model.faces.get(*face)
                        && let Ok(frame) =
                            surface_tangent_frame(&f.surface, *center_mm, Some(*tangent_u))
                    {
                        MeshControlRegion::OrientedBox {
                            center_mm: frame.center,
                            half_extents_mm: [0.55 * width_mm, 0.55 * height_mm, 0.25 * min_side],
                            axes: [frame.u, frame.v, frame.n],
                        }
                    } else {
                        MeshControlRegion::Sphere {
                            center_mm: *center_mm,
                            radius_mm: 0.55 * width_mm.hypot(*height_mm),
                        }
                    };
                    field.sources.push(SizingSource {
                        region,
                        h_local,
                        growth_rate: DEFAULT_LIPSCHITZ_GROWTH,
                    });
                }
            }
        }
        for ctrl in controls {
            ctrl.validate()?;
            field.sources.push(SizingSource {
                region: ctrl.region.clone(),
                h_local: ctrl.element_size_mm.min(h_global),
                growth_rate: ctrl.growth_rate,
            });
        }
        Ok(field)
    }

    /// Evaluates the Lipschitz-graded target element size `h(p)` in millimeters at `p`.
    #[must_use]
    pub fn h(&self, p: [f64; 3]) -> f64 {
        let mut h_val = self.h_global;
        for src in &self.sources {
            let dist = src.region.distance_outside(p);
            let h_src = src.h_local + (src.growth_rate - 1.0) * dist;
            if h_src < h_val {
                h_val = h_src;
            }
        }
        h_val.max(1e-4)
    }

    /// Evaluates a tight lower bound on `h(x)` over the axis-aligned cube `[orig, orig + w]`.
    #[must_use]
    pub fn h_min_in_cube(&self, orig: [f64; 3], w: f64) -> f64 {
        let mut h_val = self.h_global;
        let max_c = [orig[0] + w, orig[1] + w, orig[2] + w];
        for src in &self.sources {
            let d_aabb = match &src.region {
                MeshControlRegion::Sphere {
                    center_mm,
                    radius_mm,
                } => {
                    let mut sq = 0.0_f64;
                    for d in 0..3 {
                        let c = center_mm[d].clamp(orig[d], max_c[d]);
                        let diff = center_mm[d] - c;
                        sq += diff * diff;
                    }
                    (sq.sqrt() - *radius_mm).max(0.0)
                }
                MeshControlRegion::Box { min_mm, max_mm } => {
                    let mut sq = 0.0_f64;
                    for d in 0..3 {
                        let lo = min_mm[d].min(max_mm[d]);
                        let hi = min_mm[d].max(max_mm[d]);
                        let gap = if max_c[d] < lo {
                            lo - max_c[d]
                        } else if orig[d] > hi {
                            orig[d] - hi
                        } else {
                            0.0
                        };
                        sq += gap * gap;
                    }
                    sq.sqrt()
                }
                MeshControlRegion::OrientedBox { .. } => {
                    let center = [orig[0] + 0.5 * w, orig[1] + 0.5 * w, orig[2] + 0.5 * w];
                    let half_diag = 0.866_025_403_784_438_6 * w;
                    (src.region.distance_outside(center) - half_diag).max(0.0)
                }
            };
            let h_src = src.h_local + (src.growth_rate - 1.0) * d_aabb;
            if h_src < h_val {
                h_val = h_src;
            }
        }
        h_val.max(1e-4)
    }

    /// Returns the smallest target edge length across all active sizing sources.
    #[must_use]
    pub fn h_min(&self) -> f64 {
        self.sources
            .iter()
            .map(|s| s.h_local)
            .fold(self.h_global, f64::min)
            .max(1e-4)
    }
}

/// Mapping from input [`LocalizedRegionSpec`]s and host [`FaceId`]s onto imprinted faces,
/// triangles, and nodes in the generated [`TetMesh`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AnalysisImprintMap {
    /// Input region index -> imprinted [`FaceId`]s (empty when classified via footprint fallback).
    pub region_faces: BTreeMap<usize, Vec<FaceId>>,
    /// Input region index -> outward surface corner triangles `[n0, n1, n2]`.
    pub region_tris: BTreeMap<usize, Vec<[usize; 3]>>,
    /// Input region index -> all surface nodes (corners and `Tet10` midsides) inside the region.
    pub region_nodes: BTreeMap<usize, BTreeSet<usize>>,
    /// Original [`FaceId`] -> resulting [`FaceId`]s in the analysis mesh (identity when unsplit).
    pub host_face_subfaces: BTreeMap<FaceId, Vec<FaceId>>,
    /// Input region index -> `true` if B-Rep UV imprinting succeeded, `false` for footprint fallback.
    pub region_used_brep_imprint: BTreeMap<usize, bool>,
    /// Input region specifications keyed by region index for downstream target resolution.
    pub regions: Vec<LocalizedRegionSpec>,
    /// Surface geometry and orientation per analysis [`FaceId`].
    pub face_surfaces: BTreeMap<FaceId, (Surface, bool)>,
}

impl AnalysisImprintMap {
    /// Returns all analysis [`FaceId`]s belonging to `orig_face` (including imprinted children).
    #[must_use]
    pub fn subfaces_for_face(&self, orig_face: FaceId) -> Vec<FaceId> {
        self.host_face_subfaces
            .get(&orig_face)
            .cloned()
            .unwrap_or_else(|| vec![orig_face])
    }

    /// Finds the recorded region index matching `spec`, if any.
    #[must_use]
    pub fn find_region_index(&self, spec: &LocalizedRegionSpec) -> Option<usize> {
        self.regions.iter().position(|r| r == spec)
    }
}

/// Generates a watertight conforming `Tet4` or `Tet10` mesh with analysis-only B-Rep UV patch
/// imprinting (with triangle-in-footprint / sub-triangulation fallback) and Lipschitz-graded
/// surface and octree interior refinement.
pub fn generate_tet_mesh_with_controls(
    model: &BrepModel,
    solid: SolidId,
    default_edge_mm: f64,
    order: ElementOrder,
    regions: &[LocalizedRegionSpec],
    controls: &[MeshControlSpec],
) -> Result<(TetMesh, AnalysisImprintMap), SimError> {
    let sizing =
        MeshSizingField::from_regions_and_controls(model, default_edge_mm, regions, controls)?;
    let (imp_model, imp_solid, stage) = imprint_regions_ephemeral(model, solid, regions)?;
    generate_tet_mesh_from_solid_with_sizing(&imp_model, imp_solid, order, &sizing, Some(stage))
}

pub(crate) struct ImprintStage {
    pub(crate) regions: Vec<LocalizedRegionSpec>,
    pub(crate) region_faces: BTreeMap<usize, Vec<FaceId>>,
    pub(crate) host_face_subfaces: BTreeMap<FaceId, Vec<FaceId>>,
    pub(crate) region_used_brep_imprint: BTreeMap<usize, bool>,
    pub(crate) fallback_regions: Vec<usize>,
}

fn collect_solid_face_ids(model: &BrepModel, solid: SolidId) -> Result<Vec<FaceId>, BrepError> {
    let solid_obj = model
        .solids
        .get(solid)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing solid {solid:?}")))?;
    let mut faces = Vec::new();
    let mut shell_ids = Vec::with_capacity(1 + solid_obj.inner_shells.len());
    shell_ids.push(solid_obj.outer_shell);
    shell_ids.extend_from_slice(&solid_obj.inner_shells);
    for sh_id in shell_ids {
        let shell = model
            .shells
            .get(sh_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing shell {sh_id:?}")))?;
        faces.extend_from_slice(&shell.faces);
    }
    Ok(faces)
}

fn imprint_regions_ephemeral(
    model: &BrepModel,
    solid: SolidId,
    regions: &[LocalizedRegionSpec],
) -> Result<(BrepModel, SolidId, ImprintStage), SimError> {
    match model.check_manifold_and_euler(solid) {
        Ok(_) => {}
        Err(
            e @ (BrepError::OpenShell(_)
            | BrepError::NonManifoldEdge(_)
            | BrepError::EulerMismatch(_)),
        ) => return Err(SimError::NonWatertight(e.to_string())),
        Err(other) => return Err(SimError::Brep(other)),
    }

    let solid_faces = collect_solid_face_ids(model, solid)?;
    let mut host_face_subfaces: BTreeMap<FaceId, Vec<FaceId>> = BTreeMap::new();
    for fid in solid_faces {
        host_face_subfaces.insert(fid, vec![fid]);
    }

    if regions.is_empty() {
        return Ok((
            model.clone(),
            solid,
            ImprintStage {
                regions: Vec::new(),
                region_faces: BTreeMap::new(),
                host_face_subfaces,
                region_used_brep_imprint: BTreeMap::new(),
                fallback_regions: Vec::new(),
            },
        ));
    }

    let mut work_model = model.clone();
    let mut work_solid = solid;
    let mut region_faces: BTreeMap<usize, Vec<FaceId>> = BTreeMap::new();
    let mut region_used_brep_imprint: BTreeMap<usize, bool> = BTreeMap::new();
    let mut fallback_regions = Vec::new();

    for (r_idx, region) in regions.iter().enumerate() {
        let host_orig = region.host_face();
        let snapshot_model = work_model.clone();
        let snapshot_solid = work_solid;
        let snapshot_host = host_face_subfaces.clone();
        let snapshot_reg = region_faces.clone();

        match try_imprint_single_region(
            &mut work_model,
            &mut work_solid,
            &mut host_face_subfaces,
            &mut region_faces,
            host_orig,
            region,
        ) {
            Ok(patch_fids) if !patch_fids.is_empty() => {
                region_faces.insert(r_idx, patch_fids);
                region_used_brep_imprint.insert(r_idx, true);
            }
            Ok(_) | Err(_) => {
                work_model = snapshot_model;
                work_solid = snapshot_solid;
                host_face_subfaces = snapshot_host;
                region_faces = snapshot_reg;
                region_faces.insert(r_idx, Vec::new());
                region_used_brep_imprint.insert(r_idx, false);
                fallback_regions.push(r_idx);
            }
        }
    }

    Ok((
        work_model,
        work_solid,
        ImprintStage {
            regions: regions.to_vec(),
            region_faces,
            host_face_subfaces,
            region_used_brep_imprint,
            fallback_regions,
        },
    ))
}

fn try_imprint_single_region(
    model: &mut BrepModel,
    solid: &mut SolidId,
    host_face_subfaces: &mut BTreeMap<FaceId, Vec<FaceId>>,
    prior_region_faces: &mut BTreeMap<usize, Vec<FaceId>>,
    host_orig: FaceId,
    region: &LocalizedRegionSpec,
) -> Result<Vec<FaceId>, BrepError> {
    let candidates = host_face_subfaces
        .get(&host_orig)
        .cloned()
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing host face {host_orig:?}")))?;

    let mut patch_fids = Vec::new();
    for cand_fid in candidates {
        let (surface, sense, outer_shell_id) = {
            let face = model
                .faces
                .get(cand_fid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {cand_fid:?}")))?;
            (face.surface.clone(), face.sense, face.shell)
        };

        // UV trim imprinting is exact for planar faces; curved borders fall back gracefully.
        if !matches!(surface, Surface::Plane { .. }) {
            return Err(BrepError::UnsupportedSurface(
                "non-planar patch uses surface triangle sub-triangulation fallback".to_string(),
            ));
        }

        let Some(trim_curves) = build_patch_trim_curves(&surface, sense, region)? else {
            continue;
        };

        let regions_2d = split_face_in_uv(model, cand_fid, &trim_curves)?;
        if regions_2d.len() < 2 {
            // Check if the entire subface is already inside the patch.
            if let Some(reg) = regions_2d.first()
                && let Ok(p) = surface.try_eval(reg.interior_uv[0], reg.interior_uv[1])
                && region.contains_point(&surface, p, 1e-6)
            {
                patch_fids.push(cand_fid);
            }
            continue;
        }

        let solid_obj = model
            .solids
            .get(*solid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing solid {solid:?}")))?;
        if outer_shell_id != solid_obj.outer_shell {
            return Err(BrepError::DegenerateTopology(
                "patch imprinting on void inner shell falls back to triangle footprint".to_string(),
            ));
        }
        let inner_shells = solid_obj.inner_shells.clone();
        let shell_faces = model
            .shells
            .get(outer_shell_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing shell {outer_shell_id:?}")))?
            .faces
            .clone();

        unlink_face_coedges(model, cand_fid)?;

        let mut new_sub_fids = Vec::with_capacity(regions_2d.len());
        let mut inside_flags = Vec::with_capacity(regions_2d.len());
        for reg in &regions_2d {
            let sub_fid =
                build_face_from_trimmed_region(model, outer_shell_id, surface.clone(), sense, reg)?;
            let p_int = surface.try_eval(reg.interior_uv[0], reg.interior_uv[1])?;
            let is_inside = region.contains_point(&surface, p_int, 1e-6);
            new_sub_fids.push(sub_fid);
            inside_flags.push(is_inside);
        }

        if !inside_flags.iter().any(|&f| f) {
            return Err(BrepError::DegenerateTopology(
                "split_face_in_uv produced no interior patch region".to_string(),
            ));
        }

        let mut surviving_faces = Vec::with_capacity(shell_faces.len() + new_sub_fids.len());
        for fid in shell_faces {
            if fid != cand_fid {
                surviving_faces.push(fid);
            }
        }
        surviving_faces.extend_from_slice(&new_sub_fids);

        let sew = sew_faces(model, &surviving_faces, &SewConfig::default())?;
        if sew.solids.len() != 1 || !sew.free_edges.is_empty() || !sew.non_manifold_edges.is_empty()
        {
            return Err(BrepError::DegenerateTopology(
                "sewing after patch imprint did not produce a single closed manifold solid"
                    .to_string(),
            ));
        }
        let new_solid = sew.solids[0];
        if !inner_shells.is_empty()
            && let Some(s_mut) = model.solids.get_mut(new_solid)
        {
            s_mut.inner_shells = inner_shells;
        }
        model.check_manifold_and_euler(new_solid)?;
        *solid = new_solid;

        replace_face_in_map(host_face_subfaces, cand_fid, &new_sub_fids);
        replace_face_in_prior_regions(prior_region_faces, cand_fid, &new_sub_fids, &inside_flags);
        for (&sub_fid, &is_inside) in new_sub_fids.iter().zip(inside_flags.iter()) {
            if is_inside {
                patch_fids.push(sub_fid);
            }
        }
    }

    Ok(patch_fids)
}

fn replace_face_in_map(
    map: &mut BTreeMap<FaceId, Vec<FaceId>>,
    old_fid: FaceId,
    new_fids: &[FaceId],
) {
    for list in map.values_mut() {
        if let Some(pos) = list.iter().position(|&f| f == old_fid) {
            list.remove(pos);
            for (offset, &nf) in new_fids.iter().enumerate() {
                list.insert(pos + offset, nf);
            }
        }
    }
}

fn replace_face_in_prior_regions(
    prior: &mut BTreeMap<usize, Vec<FaceId>>,
    old_fid: FaceId,
    new_fids: &[FaceId],
    _inside_flags: &[bool],
) {
    for list in prior.values_mut() {
        if let Some(pos) = list.iter().position(|&f| f == old_fid) {
            list.remove(pos);
            for (offset, &nf) in new_fids.iter().enumerate() {
                list.insert(pos + offset, nf);
            }
        }
    }
}

fn build_patch_trim_curves(
    surface: &Surface,
    sense: bool,
    region: &LocalizedRegionSpec,
) -> Result<Option<Vec<TrimCurveInput>>, BrepError> {
    match region {
        LocalizedRegionSpec::CircularPatch {
            center_mm,
            diameter_mm,
            ..
        } => {
            let (u0, v0) = surface.uv_project(*center_mm)?;
            let c_proj = surface.try_eval(u0, v0)?;
            let n_raw = surface.try_normal(u0, v0)?;
            let n = if sense { n_raw } else { scale3(n_raw, -1.0) };
            let frame = surface_tangent_frame(surface, c_proj, None)
                .map_err(|e| BrepError::DegenerateTopology(e.to_string()))?;
            let radius = 0.5 * diameter_mm;
            let circ = Curve::circle(c_proj, n, Some(frame.u), radius)?;
            Ok(Some(vec![
                TrimCurveInput {
                    curve3d: circ.clone(),
                    t_range: (0.0, PI),
                    pcurve_hint: None,
                },
                TrimCurveInput {
                    curve3d: circ,
                    t_range: (PI, TAU),
                    pcurve_hint: None,
                },
            ]))
        }
        LocalizedRegionSpec::RectPatch {
            center_mm,
            width_mm,
            height_mm,
            tangent_u,
            ..
        } => {
            let frame = surface_tangent_frame(surface, *center_mm, Some(*tangent_u))
                .map_err(|e| BrepError::DegenerateTopology(e.to_string()))?;
            let hw = 0.5 * width_mm;
            let hh = 0.5 * height_mm;
            let corners = [
                sub3(sub3(frame.center, scale3(frame.u, hw)), scale3(frame.v, hh)),
                sub3(add3(frame.center, scale3(frame.u, hw)), scale3(frame.v, hh)),
                add3(add3(frame.center, scale3(frame.u, hw)), scale3(frame.v, hh)),
                add3(sub3(frame.center, scale3(frame.u, hw)), scale3(frame.v, hh)),
            ];
            let mut trims = Vec::with_capacity(4);
            for i in 0..4 {
                let p0 = corners[i];
                let p1 = corners[(i + 1) % 4];
                let diff = sub3(p1, p0);
                let len = norm3(diff);
                if len <= 1e-12 {
                    return Ok(None);
                }
                let dir = scale3(diff, len.recip());
                trims.push(TrimCurveInput {
                    curve3d: Curve::Line { origin: p0, dir },
                    t_range: (0.0, len),
                    pcurve_hint: None,
                });
            }
            Ok(Some(trims))
        }
    }
}

fn unlink_face_coedges(model: &mut BrepModel, face_id: FaceId) -> Result<(), BrepError> {
    let face = model
        .faces
        .get(face_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;
    let mut loop_ids = Vec::with_capacity(1 + face.inner_loops.len());
    loop_ids.push(face.outer_loop);
    loop_ids.extend_from_slice(&face.inner_loops);

    let mut coedges = Vec::new();
    for lid in loop_ids {
        let start = model
            .loops
            .get(lid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing loop {lid:?}")))?
            .coedge;
        let mut cur = start;
        loop {
            coedges.push(cur);
            cur = model
                .coedges
                .get(cur)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {cur:?}")))?
                .next;
            if cur == start {
                break;
            }
        }
    }
    for ce in coedges {
        model.unlink_radial(ce)?;
    }
    Ok(())
}

fn build_face_from_trimmed_region(
    model: &mut BrepModel,
    shell_id: cadr::brep::ShellId,
    surface: Surface,
    sense: bool,
    region: &TrimmedRegion2d,
) -> Result<FaceId, BrepError> {
    let outer_coedges = build_loop_from_trimmed_segments(model, &region.outer)?;
    let mut inner_loops = Vec::with_capacity(region.inners.len());
    for inner in &region.inners {
        inner_loops.push(build_loop_from_trimmed_segments(model, inner)?);
    }
    model.add_face_with_loops(shell_id, surface, sense, &outer_coedges, &inner_loops)
}

fn build_loop_from_trimmed_segments(
    model: &mut BrepModel,
    segs: &[TrimmedEdgeSegment],
) -> Result<Vec<(EdgeId, bool, Option<Curve2d>)>, BrepError> {
    let active: Vec<&TrimmedEdgeSegment> = segs
        .iter()
        .filter(|s| !s.is_virtual_pole && s.curve3d.is_some())
        .collect();
    if active.is_empty() {
        return Err(BrepError::DegenerateTopology(
            "trimmed region loop has no non-degenerate 3D edge segments".to_string(),
        ));
    }
    let mut verts = Vec::with_capacity(active.len());
    for seg in &active {
        verts.push(model.add_vertex(seg.start_p3)?);
    }
    let n = active.len();
    let mut coedges = Vec::with_capacity(n);
    for i in 0..n {
        let seg = active[i];
        let v_start = verts[i];
        let v_end = verts[(i + 1) % n];
        let curve = seg.curve3d.clone().ok_or_else(|| {
            BrepError::DegenerateTopology("missing 3D curve on trimmed segment".to_string())
        })?;
        let (e_start, e_end) = if seg.sense {
            (v_start, v_end)
        } else {
            (v_end, v_start)
        };
        let eid = model.add_edge(e_start, e_end, curve, seg.t_range);
        coedges.push((eid, seg.sense, Some(seg.pcurve.clone())));
    }
    Ok(coedges)
}

pub(crate) fn project_point_onto_surface(
    surface: &Surface,
    p: [f64; 3],
) -> Result<[f64; 3], SimError> {
    let (u, v) = surface.uv_project(p)?;
    Ok(surface.try_eval(u, v)?)
}

pub(crate) struct SurfaceTangentFrame {
    pub(crate) center: [f64; 3],
    pub(crate) u: [f64; 3],
    pub(crate) v: [f64; 3],
    pub(crate) n: [f64; 3],
}

pub(crate) fn surface_tangent_frame(
    surface: &Surface,
    center: [f64; 3],
    u_hint: Option<[f64; 3]>,
) -> Result<SurfaceTangentFrame, SimError> {
    let (u0, v0) = surface.uv_project(center)?;
    let c_proj = surface.try_eval(u0, v0)?;
    let n_raw = surface.try_normal(u0, v0)?;
    let n_len = norm3(n_raw);
    if !n_len.is_finite() || n_len <= 1e-15 {
        return Err(SimError::MeshQuality(
            "degenerate surface normal at patch center".to_string(),
        ));
    }
    let e_n = scale3(n_raw, n_len.recip());

    let mut u_cand = u_hint.unwrap_or([1.0, 0.0, 0.0]);
    u_cand = sub3(u_cand, scale3(e_n, dot3(u_cand, e_n)));
    if norm3(u_cand) <= 1e-12 {
        u_cand = if e_n[0].abs() < 0.9 {
            sub3([1.0, 0.0, 0.0], scale3(e_n, e_n[0]))
        } else {
            sub3([0.0, 1.0, 0.0], scale3(e_n, e_n[1]))
        };
    }
    let u_len = norm3(u_cand);
    let e_u = scale3(u_cand, u_len.recip());
    let e_v = cross3(e_n, e_u);
    Ok(SurfaceTangentFrame {
        center: c_proj,
        u: e_u,
        v: e_v,
        n: e_n,
    })
}

pub(crate) fn insert_edge_splits_into_chains(
    edge_chains: &mut BTreeMap<EdgeId, Vec<usize>>,
    split_map: &BTreeMap<(usize, usize), usize>,
) {
    if split_map.is_empty() {
        return;
    }
    for chain in edge_chains.values_mut() {
        if chain.len() < 2 {
            continue;
        }
        let mut updated = Vec::with_capacity(chain.len() * 2);
        updated.push(chain[0]);
        for w in chain.windows(2) {
            if let Some(&m) = split_map.get(&sorted_edge_key(w[0], w[1])) {
                updated.push(m);
            }
            updated.push(w[1]);
        }
        *chain = updated;
    }
}

pub(crate) fn split_surface_tris_conformal(
    pts: &[[f64; 3]],
    surf_tris: &mut Vec<([usize; 3], FaceId)>,
    split_map: &BTreeMap<(usize, usize), usize>,
    centroid_splits: &BTreeMap<usize, usize>,
) {
    if split_map.is_empty() && centroid_splits.is_empty() {
        return;
    }
    let old_surf = std::mem::take(surf_tris);
    let mut new_surf =
        Vec::with_capacity(old_surf.len() + split_map.len() * 2 + centroid_splits.len() * 2);

    for (idx, (tri, fid)) in old_surf.into_iter().enumerate() {
        let [v0, v1, v2] = tri;
        let m01 = split_map.get(&sorted_edge_key(v0, v1)).copied();
        let m12 = split_map.get(&sorted_edge_key(v1, v2)).copied();
        let m20 = split_map.get(&sorted_edge_key(v2, v0)).copied();

        if let Some(&c_idx) = centroid_splits.get(&idx) {
            for (ea, eb, m_opt) in [(v0, v1, m01), (v1, v2, m12), (v2, v0, m20)] {
                if let Some(m) = m_opt {
                    new_surf.push(([ea, m, c_idx], fid));
                    new_surf.push(([m, eb, c_idx], fid));
                } else {
                    new_surf.push(([ea, eb, c_idx], fid));
                }
            }
            continue;
        }

        match (m01, m12, m20) {
            (None, None, None) => new_surf.push((tri, fid)),
            (Some(m), None, None) => {
                new_surf.push(([v0, m, v2], fid));
                new_surf.push(([m, v1, v2], fid));
            }
            (None, Some(m), None) => {
                new_surf.push(([v1, m, v0], fid));
                new_surf.push(([m, v2, v0], fid));
            }
            (None, None, Some(m)) => {
                new_surf.push(([v2, m, v1], fid));
                new_surf.push(([m, v0, v1], fid));
            }
            (Some(mab), None, Some(mca)) => {
                push_quad_split(pts, &mut new_surf, [v0, v1, v2], mab, mca, fid);
            }
            (Some(mab), Some(m12_v), None) => {
                push_quad_split(pts, &mut new_surf, [v1, v2, v0], m12_v, mab, fid);
            }
            (None, Some(m12_v), Some(mca)) => {
                push_quad_split(pts, &mut new_surf, [v2, v0, v1], mca, m12_v, fid);
            }
            (Some(ma), Some(mb), Some(mc)) => {
                new_surf.push(([v0, ma, mc], fid));
                new_surf.push(([ma, v1, mb], fid));
                new_surf.push(([mb, v2, mc], fid));
                new_surf.push(([ma, mb, mc], fid));
            }
        }
    }
    *surf_tris = new_surf;
}

fn project_surface_midpoint(
    model: &BrepModel,
    brep_edge: Option<EdgeId>,
    face_id: FaceId,
    pa: [f64; 3],
    pb: [f64; 3],
) -> [f64; 3] {
    let mid = [
        0.5 * (pa[0] + pb[0]),
        0.5 * (pa[1] + pb[1]),
        0.5 * (pa[2] + pb[2]),
    ];
    let edge_len = norm3(sub3(pb, pa));
    if let Some(eid) = brep_edge
        && let Some(edge) = model.edges.get(eid)
        && !matches!(edge.curve, Curve::Line { .. })
        && let Ok((t_proj, q)) = edge.curve.project(mid)
    {
        let (t0, t1) = edge.t_range;
        let in_range = if matches!(edge.curve, Curve::Circle { .. } | Curve::Ellipse { .. }) {
            let mut t_wrapped = t_proj;
            while t_wrapped < t0 - 1e-6 {
                t_wrapped += TAU;
            }
            while t_wrapped > t1 + 1e-6 {
                t_wrapped -= TAU;
            }
            t_wrapped >= t0 - 1e-6 && t_wrapped <= t1 + 1e-6
        } else {
            t_proj >= t0 - 1e-6 && t_proj <= t1 + 1e-6
        };
        if in_range && norm3(sub3(q, mid)) <= 0.3 * edge_len {
            return q;
        }
    }
    if let Some(face) = model.faces.get(face_id) {
        match face.surface {
            Surface::Plane { origin, .. } => {
                let n = face.face_normal_at(0.0, 0.0);
                let n_len = norm3(n);
                if n_len > 0.0 {
                    let n_unit = scale3(n, n_len.recip());
                    return sub3(mid, scale3(n_unit, dot3(sub3(mid, origin), n_unit)));
                }
            }
            _ => {
                if let Ok((u, v)) = face.surface.uv_project(mid)
                    && let Ok(q) = face.surface.try_eval(u, v)
                    && norm3(sub3(q, mid)) <= 0.3 * edge_len
                {
                    return q;
                }
            }
        }
    }
    mid
}

/// Refines surface triangles globally against `sizing`, projecting midpoints onto exact B-Rep
/// curves and surfaces, keeping B-Rep `edge_chains` synchronized, and applying constrained Lawson
/// edge flips on planar faces.
pub(crate) fn refine_surface_triangles_graded(
    model: &BrepModel,
    pts: &mut Vec<[f64; 3]>,
    surf_tris: &mut Vec<([usize; 3], FaceId)>,
    edge_chains: &mut BTreeMap<EdgeId, Vec<usize>>,
    sizing: &MeshSizingField,
    fallback_footprints: &[(Vec<FaceId>, &LocalizedRegionSpec)],
) -> Result<(), SimError> {
    const MAX_PASSES: usize = 10;
    const MAX_SURFACE_PTS: usize = 45_000;

    let mut brep_edge_by_pair: BTreeMap<(usize, usize), EdgeId> = BTreeMap::new();
    for (&eid, chain) in edge_chains.iter() {
        for w in chain.windows(2) {
            brep_edge_by_pair.insert(sorted_edge_key(w[0], w[1]), eid);
        }
    }

    for pass in 0..MAX_PASSES {
        if pts.len() >= MAX_SURFACE_PTS {
            break;
        }

        let mut edge_faces: BTreeMap<(usize, usize), FaceId> = BTreeMap::new();
        for &(tri, fid) in surf_tris.iter() {
            for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                edge_faces.entry(sorted_edge_key(a, b)).or_insert(fid);
            }
        }

        let mut split_map: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        for (&key, &fid) in &edge_faces {
            if pts.len() >= MAX_SURFACE_PTS {
                break;
            }
            let pa = pts[key.0];
            let pb = pts[key.1];
            let len = norm3(sub3(pb, pa));
            let mid_raw = [
                0.5 * (pa[0] + pb[0]),
                0.5 * (pa[1] + pb[1]),
                0.5 * (pa[2] + pb[2]),
            ];
            let h_target = sizing.h(mid_raw);
            let mut should_split = len > 1.35 * h_target;

            // Extra boundary-hugging refinement on fallback footprints whose edge straddles perimeter.
            if !should_split
                && pass < 4
                && len > 0.55 * h_target
                && !fallback_footprints.is_empty()
                && let Some(face) = model.faces.get(fid)
            {
                for (subfids, region) in fallback_footprints {
                    if subfids.contains(&fid)
                        && region.contains_point(&face.surface, pa, 1e-6)
                            != region.contains_point(&face.surface, pb, 1e-6)
                    {
                        should_split = true;
                        break;
                    }
                }
            }

            if should_split && len > 1e-3 {
                let brep_eid = brep_edge_by_pair.get(&key).copied();
                let mid = project_surface_midpoint(model, brep_eid, fid, pa, pb);
                let m_idx = pts.len();
                pts.push(mid);
                split_map.insert(key, m_idx);
                if let Some(eid) = brep_eid {
                    brep_edge_by_pair.insert(sorted_edge_key(key.0, m_idx), eid);
                    brep_edge_by_pair.insert(sorted_edge_key(m_idx, key.1), eid);
                }
            }
        }

        let mut centroid_splits: BTreeMap<usize, usize> = BTreeMap::new();
        if split_map.is_empty() {
            for (ti, &(tri, fid)) in surf_tris.iter().enumerate() {
                if pts.len() >= MAX_SURFACE_PTS {
                    break;
                }
                let p0 = pts[tri[0]];
                let p1 = pts[tri[1]];
                let p2 = pts[tri[2]];
                let c_raw = [
                    (p0[0] + p1[0] + p2[0]) / 3.0,
                    (p0[1] + p1[1] + p2[1]) / 3.0,
                    (p0[2] + p1[2] + p2[2]) / 3.0,
                ];
                let h_target = sizing.h(c_raw);
                let area = 0.5 * norm3(cross3(sub3(p1, p0), sub3(p2, p0)));
                let max_e = norm3(sub3(p1, p0))
                    .max(norm3(sub3(p2, p1)))
                    .max(norm3(sub3(p0, p2)));
                let h_min_tri = 2.0 * area / max_e.max(1e-12);
                if area > 0.75 * h_target * h_target && h_min_tri > 0.35 * h_target {
                    let c_proj = model
                        .faces
                        .get(fid)
                        .map(|f| match f.surface {
                            Surface::Plane { origin, .. } => {
                                let n = f.face_normal_at(0.0, 0.0);
                                let n_len = norm3(n);
                                if n_len > 0.0 {
                                    let n_unit = scale3(n, n_len.recip());
                                    sub3(c_raw, scale3(n_unit, dot3(sub3(c_raw, origin), n_unit)))
                                } else {
                                    c_raw
                                }
                            }
                            _ => project_point_onto_surface(&f.surface, c_raw).unwrap_or(c_raw),
                        })
                        .unwrap_or(c_raw);
                    let c_idx = pts.len();
                    pts.push(c_proj);
                    centroid_splits.insert(ti, c_idx);
                }
            }
        }

        if split_map.is_empty() && centroid_splits.is_empty() {
            break;
        }

        insert_edge_splits_into_chains(edge_chains, &split_map);
        split_surface_tris_conformal(pts, surf_tris, &split_map, &centroid_splits);
        apply_planar_lawson_per_face(model, pts, surf_tris)?;
    }

    apply_planar_lawson_per_face(model, pts, surf_tris)?;
    Ok(())
}

fn apply_planar_lawson_per_face(
    model: &BrepModel,
    pts: &[[f64; 3]],
    surf_tris: &mut Vec<([usize; 3], FaceId)>,
) -> Result<(), SimError> {
    let mut by_face: BTreeMap<FaceId, Vec<[usize; 3]>> = BTreeMap::new();
    for &(tri, fid) in surf_tris.iter() {
        by_face.entry(fid).or_default().push(tri);
    }

    let mut out = Vec::with_capacity(surf_tris.len());
    for (fid, mut tris) in by_face {
        let Some(face) = model.faces.get(fid) else {
            return Err(SimError::Brep(BrepError::InvalidEntityId(format!(
                "missing face {fid:?}"
            ))));
        };
        if let Surface::Plane {
            origin,
            u_axis,
            v_axis,
            ..
        } = face.surface
        {
            let face_normal = face.face_normal_at(0.0, 0.0);
            for tri in &mut tris {
                *tri = orient_planar_tri(pts, face_normal, *tri);
            }
            let proj_2d = |p: [f64; 3]| -> [f64; 2] {
                let d = sub3(p, origin);
                [dot3(d, u_axis), dot3(d, v_axis)]
            };
            lawson_flip_planar(pts, &mut tris, proj_2d)?;
            for tri in &mut tris {
                *tri = orient_planar_tri(pts, face_normal, *tri);
            }
        }
        for tri in tris {
            out.push((tri, fid));
        }
    }
    *surf_tris = out;
    Ok(())
}

/// Generates Lipschitz-graded interior points inside the closed surface membrane using an
/// adaptive octree sizing grid and minimum-clearance filtering.
pub(crate) fn generate_interior_points_graded(
    pts: &[[f64; 3]],
    surf_tris: &[([usize; 3], FaceId)],
    sizing: &MeshSizingField,
) -> Vec<[f64; 3]> {
    if pts.is_empty() || surf_tris.is_empty() {
        return Vec::new();
    }

    let (mut bmin, mut bmax) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for &p in pts {
        for d in 0..3 {
            bmin[d] = bmin[d].min(p[d]);
            bmax[d] = bmax[d].max(p[d]);
        }
    }
    let dx = (bmax[0] - bmin[0]).max(1e-6);
    let dy = (bmax[1] - bmin[1]).max(1e-6);
    let dz = (bmax[2] - bmin[2]).max(1e-6);

    let raw_tris: Vec<[usize; 3]> = surf_tris.iter().map(|&(tri, _)| tri).collect();
    let bvh = TriangleBvh::from_mesh(pts, &raw_tris);

    // Uniform-sizing fast path mirrors the regular Cartesian seeding when no refinement sources exist.
    let mut interior_pts = if sizing.sources.is_empty() {
        generate_uniform_interior_grid(pts, surf_tris, &bvh, bmin, [dx, dy, dz], sizing.h_global)
    } else {
        generate_octree_interior_points(pts, surf_tris, &bvh, bmin, [dx, dy, dz], sizing)
    };

    seed_medial_interior_points(pts, surf_tris, &bvh, sizing, &mut interior_pts);
    interior_pts
}

fn generate_octree_interior_points(
    pts: &[[f64; 3]],
    surf_tris: &[([usize; 3], FaceId)],
    bvh: &TriangleBvh,
    bmin: [f64; 3],
    dims: [f64; 3],
    sizing: &MeshSizingField,
) -> Vec<[f64; 3]> {
    let [dx, dy, dz] = dims;
    let bmax = [bmin[0] + dx, bmin[1] + dy, bmin[2] + dz];
    let root_w = dx.max(dy).max(dz);
    let h_min = sizing.h_min();
    const MAX_OCTREE_DEPTH: u8 = 9;
    const MAX_CANDIDATES: usize = 32_768;

    let mut queue: VecDeque<([f64; 3], f64, u8)> = VecDeque::new();
    queue.push_back((bmin, root_w, 0));
    let mut leaf_candidates: Vec<(f64, [f64; 3])> = Vec::new();

    while let Some((orig, w, depth)) = queue.pop_front() {
        if orig[0] >= bmax[0] || orig[1] >= bmax[1] || orig[2] >= bmax[2] {
            continue;
        }
        let center = [orig[0] + 0.5 * w, orig[1] + 0.5 * w, orig[2] + 0.5 * w];
        let half_diag = 0.866_025_403_784_438_6 * w;

        let surf_dist = bvh
            .point_distance_sq(center)
            .map_or(f64::INFINITY, |hit| hit.distance_sq.sqrt());
        if surf_dist > half_diag && winding_number(center, pts, surf_tris) <= 0.5 {
            continue;
        }

        let h_center = sizing.h(center);
        let h_oct_min = sizing.h_min_in_cube(orig, w);
        let can_subdivide = depth < MAX_OCTREE_DEPTH
            && w > 1.20 * h_oct_min
            && queue.len() + leaf_candidates.len() < MAX_CANDIDATES;

        if can_subdivide {
            let hw = 0.5 * w;
            for kz in 0..2 {
                for ky in 0..2 {
                    for kx in 0..2 {
                        let child_orig = [
                            orig[0] + (kx as f64) * hw,
                            orig[1] + (ky as f64) * hw,
                            orig[2] + (kz as f64) * hw,
                        ];
                        if child_orig[0] < bmax[0]
                            && child_orig[1] < bmax[1]
                            && child_orig[2] < bmax[2]
                        {
                            queue.push_back((child_orig, hw, depth + 1));
                        }
                    }
                }
            }
        } else if center[0] > bmin[0]
            && center[0] < bmax[0]
            && center[1] > bmin[1]
            && center[1] < bmax[1]
            && center[2] > bmin[2]
            && center[2] < bmax[2]
            && surf_dist >= 0.60 * h_center
            && winding_number(center, pts, surf_tris) > 0.5
        {
            leaf_candidates.push((h_center, center));
        }
    }

    // Sort finest spacing first, then deterministic spatial coordinates, and enforce clearance.
    leaf_candidates.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1[2].total_cmp(&b.1[2]))
            .then_with(|| a.1[1].total_cmp(&b.1[1]))
            .then_with(|| a.1[0].total_cmp(&b.1[0]))
    });

    let cell_size = (0.5 * sizing.h_global).max(h_min);
    let inv_cell = cell_size.recip();
    let mut grid: BTreeMap<(i64, i64, i64), Vec<usize>> = BTreeMap::new();
    let mut accepted: Vec<[f64; 3]> = Vec::new();

    for (h_p, p) in leaf_candidates {
        let min_sep = 0.85 * h_p;
        let min_sep_sq = min_sep * min_sep;
        let gx = (p[0] * inv_cell).floor() as i64;
        let gy = (p[1] * inv_cell).floor() as i64;
        let gz = (p[2] * inv_cell).floor() as i64;
        let reach = ((min_sep * inv_cell).ceil() as i64).max(1);

        let mut collides = false;
        'search: for iz in (gz - reach)..=(gz + reach) {
            for iy in (gy - reach)..=(gy + reach) {
                for ix in (gx - reach)..=(gx + reach) {
                    if let Some(bucket) = grid.get(&(ix, iy, iz)) {
                        for &other_idx in bucket {
                            if norm_sq3(sub3(p, accepted[other_idx])) < min_sep_sq {
                                collides = true;
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        if !collides {
            let idx = accepted.len();
            accepted.push(p);
            grid.entry((gx, gy, gz)).or_default().push(idx);
        }
    }

    accepted
}

/// Seeds thickness-aware medial interior points by casting inward rays from strided surface
/// triangles so thin slabs, flanges, webs, ribs, and counterbore ligaments receive well-spaced
/// interior vertices even at coarse `target_edge_mm`.
pub(crate) fn seed_medial_interior_points(
    pts: &[[f64; 3]],
    surf_tris: &[([usize; 3], FaceId)],
    bvh: &TriangleBvh,
    sizing: &MeshSizingField,
    interior_pts: &mut Vec<[f64; 3]>,
) {
    const MAX_SEED_SAMPLES: usize = 4096;
    const MAX_MEDIAL_PTS: usize = 16_384;

    if surf_tris.is_empty() {
        return;
    }

    let stride = (surf_tris.len() / MAX_SEED_SAMPLES).max(1);
    let mut candidates: Vec<(f64, f64, [f64; 3])> = Vec::new();

    for ti in (0..surf_tris.len()).step_by(stride) {
        let (tri, _) = surf_tris[ti];
        let p0 = pts[tri[0]];
        let p1 = pts[tri[1]];
        let p2 = pts[tri[2]];
        let n_raw = cross3(sub3(p1, p0), sub3(p2, p0));
        let n_len = norm3(n_raw);
        if !n_len.is_finite() || n_len <= 1e-12 {
            continue;
        }
        let face_normal = scale3(n_raw, n_len.recip());
        let inward_dir = scale3(face_normal, -1.0);
        let centroid = [
            (p0[0] + p1[0] + p2[0]) / 3.0,
            (p0[1] + p1[1] + p2[1]) / 3.0,
            (p0[2] + p1[2] + p2[2]) / 3.0,
        ];
        let target_edge = sizing.h(centroid);
        let max_ray_t = 2.2 * target_edge;
        let tri_scale = norm3(sub3(p1, p0))
            .max(norm3(sub3(p2, p1)))
            .max(norm3(sub3(p0, p2)));
        let t_min = (1e-4 * tri_scale).max(1e-5);
        if t_min >= max_ray_t {
            continue;
        }

        let Some(hit) = bvh.ray_intersect(centroid, inward_dir, t_min, max_ray_t) else {
            continue;
        };
        let local_thickness = hit.t;
        if !local_thickness.is_finite() || local_thickness <= 1e-3 || local_thickness >= max_ray_t {
            continue;
        }

        let cand = add3(centroid, scale3(inward_dir, 0.5 * local_thickness));
        let min_clear = (0.22 * local_thickness).min(0.28 * target_edge);
        let min_clear_sq = min_clear * min_clear;
        let Some(closest) = bvh.point_distance_sq(cand) else {
            continue;
        };
        if closest.distance_sq < min_clear_sq {
            continue;
        }
        if winding_number(cand, pts, surf_tris) <= 0.5 {
            continue;
        }
        candidates.push((local_thickness, target_edge, cand));
    }

    if candidates.is_empty() {
        return;
    }

    // Prioritize thinnest features first in deterministic spatial order.
    candidates.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.2[2].total_cmp(&b.2[2]))
            .then_with(|| a.2[1].total_cmp(&b.2[1]))
            .then_with(|| a.2[0].total_cmp(&b.2[0]))
    });

    let h_min_cand = candidates
        .iter()
        .map(|c| c.0.min(c.1))
        .fold(sizing.h_global, f64::min)
        .max(1e-3);
    let cell_size = (0.5 * sizing.h_global).max(h_min_cand);
    let inv_cell = cell_size.recip();

    let mut grid: BTreeMap<(i64, i64, i64), Vec<usize>> = BTreeMap::new();
    for (idx, &p) in interior_pts.iter().enumerate() {
        let gx = (p[0] * inv_cell).floor() as i64;
        let gy = (p[1] * inv_cell).floor() as i64;
        let gz = (p[2] * inv_cell).floor() as i64;
        grid.entry((gx, gy, gz)).or_default().push(idx);
    }

    let mut added = 0usize;
    for (local_thickness, target_edge, p) in candidates {
        if added >= MAX_MEDIAL_PTS {
            break;
        }
        let effective_h = local_thickness.min(target_edge);
        let min_sep = 0.55 * effective_h;
        let min_sep_sq = min_sep * min_sep;
        let gx = (p[0] * inv_cell).floor() as i64;
        let gy = (p[1] * inv_cell).floor() as i64;
        let gz = (p[2] * inv_cell).floor() as i64;
        let reach = ((min_sep * inv_cell).ceil() as i64).clamp(1, 2);

        let mut collides = false;
        'search: for iz in (gz - reach)..=(gz + reach) {
            for iy in (gy - reach)..=(gy + reach) {
                for ix in (gx - reach)..=(gx + reach) {
                    if let Some(bucket) = grid.get(&(ix, iy, iz)) {
                        for &other_idx in bucket {
                            if norm_sq3(sub3(p, interior_pts[other_idx])) < min_sep_sq {
                                collides = true;
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        if !collides {
            let idx = interior_pts.len();
            interior_pts.push(p);
            grid.entry((gx, gy, gz)).or_default().push(idx);
            added += 1;
        }
    }
}

fn generate_uniform_interior_grid(
    pts: &[[f64; 3]],
    surf_tris: &[([usize; 3], FaceId)],
    bvh: &TriangleBvh,
    bmin: [f64; 3],
    dims: [f64; 3],
    target_edge_mm: f64,
) -> Vec<[f64; 3]> {
    const MAX_AXIS_DIVS: f64 = 128.0;
    const MAX_INTERIOR_GRID_BUDGET: f64 = 65_536.0;
    let [dx, dy, dz] = dims;

    let mut nx_f = (dx / target_edge_mm).round().clamp(1.0, MAX_AXIS_DIVS);
    let mut ny_f = (dy / target_edge_mm).round().clamp(1.0, MAX_AXIS_DIVS);
    let mut nz_f = (dz / target_edge_mm).round().clamp(1.0, MAX_AXIS_DIVS);
    let total_cells = nx_f * ny_f * nz_f;
    if total_cells > MAX_INTERIOR_GRID_BUDGET {
        let scale = (MAX_INTERIOR_GRID_BUDGET / total_cells).cbrt();
        nx_f = (nx_f * scale).floor().clamp(1.0, MAX_AXIS_DIVS);
        ny_f = (ny_f * scale).floor().clamp(1.0, MAX_AXIS_DIVS);
        nz_f = (nz_f * scale).floor().clamp(1.0, MAX_AXIS_DIVS);
    }
    let nx = nx_f as usize;
    let ny = ny_f as usize;
    let nz = nz_f as usize;
    if nx <= 1 || ny <= 1 || nz <= 1 {
        return Vec::new();
    }

    let min_clearance_sq = (0.32 * target_edge_mm) * (0.32 * target_edge_mm);

    let eval_grid_point = |iz: usize, iy: usize, ix: usize| -> Option<[f64; 3]> {
        let z = bmin[2] + dz * (iz as f64) / (nz as f64);
        let y = bmin[1] + dy * (iy as f64) / (ny as f64);
        let x = bmin[0] + dx * (ix as f64) / (nx as f64);
        let p = [x, y, z];

        let too_close = bvh
            .point_distance_sq(p)
            .is_some_and(|hit| hit.distance_sq < min_clearance_sq);
        (!too_close && winding_number(p, pts, surf_tris) > 0.5).then_some(p)
    };

    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        let cz = nz - 1;
        let cy = ny - 1;
        let cx = nx - 1;
        let stride_z = cy * cx;
        let total = cz * stride_z;
        (0..total)
            .into_par_iter()
            .filter_map(|flat_idx| {
                let iz = 1 + flat_idx / stride_z;
                let rem = flat_idx % stride_z;
                let iy = 1 + rem / cx;
                let ix = 1 + rem % cx;
                eval_grid_point(iz, iy, ix)
            })
            .collect()
    }
    #[cfg(not(feature = "rayon"))]
    {
        let mut interior = Vec::new();
        for iz in 1..nz {
            for iy in 1..ny {
                for ix in 1..nx {
                    if let Some(p) = eval_grid_point(iz, iy, ix) {
                        interior.push(p);
                    }
                }
            }
        }
        interior
    }
}

pub(crate) fn finalize_imprint_map(
    model: &BrepModel,
    stage: ImprintStage,
    mesh: &TetMesh,
    edge_mids: &BTreeMap<(usize, usize), usize>,
) -> AnalysisImprintMap {
    let mut region_tris: BTreeMap<usize, Vec<[usize; 3]>> = BTreeMap::new();
    let mut region_nodes: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();

    for (r_idx, reg) in stage.regions.iter().enumerate() {
        let used_brep = stage
            .region_used_brep_imprint
            .get(&r_idx)
            .copied()
            .unwrap_or(false);
        let mut tris_out = Vec::new();
        let mut nodes_out = BTreeSet::new();

        if used_brep {
            if let Some(fids) = stage.region_faces.get(&r_idx) {
                for &fid in fids {
                    if let Some(f_tris) = mesh.boundary_face_tris.get(&fid) {
                        tris_out.extend_from_slice(f_tris);
                    }
                    if let Some(f_nodes) = mesh.boundary_face_nodes.get(&fid) {
                        nodes_out.extend(f_nodes.iter().copied());
                    }
                }
            }
        } else {
            let subfids = stage
                .host_face_subfaces
                .get(&reg.host_face())
                .cloned()
                .unwrap_or_else(|| vec![reg.host_face()]);
            for fid in subfids {
                let Some(face) = model.faces.get(fid) else {
                    continue;
                };
                let Some(f_tris) = mesh.boundary_face_tris.get(&fid) else {
                    continue;
                };
                for &tri in f_tris {
                    let p0 = mesh.nodes[tri[0]];
                    let p1 = mesh.nodes[tri[1]];
                    let p2 = mesh.nodes[tri[2]];
                    let centroid = [
                        (p0[0] + p1[0] + p2[0]) / 3.0,
                        (p0[1] + p1[1] + p2[1]) / 3.0,
                        (p0[2] + p1[2] + p2[2]) / 3.0,
                    ];
                    if reg.contains_point(&face.surface, centroid, 1e-6) {
                        tris_out.push(tri);
                        nodes_out.extend(tri);
                        if matches!(
                            mesh.order,
                            ElementOrder::Tet10Straight | ElementOrder::Tet10Curved
                        ) {
                            for e in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                                if let Some(&mid) = edge_mids.get(&sorted_edge_key(e.0, e.1)) {
                                    nodes_out.insert(mid);
                                }
                            }
                        }
                    }
                }
            }
        }

        region_tris.insert(r_idx, tris_out);
        region_nodes.insert(r_idx, nodes_out);
    }

    let mut face_surfaces = BTreeMap::new();
    for fid in mesh.boundary_face_tris.keys() {
        if let Some(face) = model.faces.get(*fid) {
            face_surfaces.insert(*fid, (face.surface.clone(), face.sense));
        }
    }

    AnalysisImprintMap {
        region_faces: stage.region_faces,
        region_tris,
        region_nodes,
        host_face_subfaces: stage.host_face_subfaces,
        region_used_brep_imprint: stage.region_used_brep_imprint,
        regions: stage.regions,
        face_surfaces,
    }
}
