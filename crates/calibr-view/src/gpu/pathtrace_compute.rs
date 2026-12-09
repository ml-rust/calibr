//! Capability-probed WGSL compute path tracer with TDR-safe tiled dispatch and SAH BVH.
//!
//! Devices without compute shader or 4-storage-buffer support (such as WebGL2/GLES downlevel
//! adapters) return `Ok(None)` from [`WgpuPathTracer::try_new`] so callers automatically fall back
//! to CPU [`crate::pathtrace::ProgressivePathTracer`].

use std::future::Future;
use std::num::NonZeroU64;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use bytemuck::{Pod, Zeroable};

use crate::camera::{ProjectionMode, cross3, norm3, normalize_or, sub3};
use crate::pathtrace::{PathTraceConfig, PathTraceEnv};
use crate::pbr::{HdriEnvironment, aces_tonemap};
use crate::scene::{CadScene, DisplayMaterial};
use crate::theme::{ThemeMode, linear_to_srgb_chan};

/// Progressive BVH path-tracing WGSL compute shader source (`@workgroup_size(8, 8, 1)`).
pub const PATHTRACE_COMPUTE_WGSL_SHADER: &str = include_str!("pathtrace.wgsl");

const GPU_BVH_SAH_BINS: usize = 12;
const GPU_BVH_LEAF_MAX_PRIMS: usize = 4;
const GPU_BVH_FORCE_SPLIT_LIMIT: usize = 16;
const GPU_BVH_MAX_DEPTH: usize = 30;
const MAX_TILE_DIM_PX: u32 = 64;
const WORKGROUP_EDGE_PX: u32 = 8;

/// Returns `true` when `limits` supports the WGSL compute path-tracing shader.
///
/// Requires at least `256` compute workgroups per dimension, `64` invocations per workgroup
/// (`8x8`), and `4` storage buffers per shader stage (`bvh_nodes`, `bvh_tris`, `materials`,
/// `accum_buf`). Returns `false` on WebGL2/GLES downlevel adapters where compute is unavailable
/// (`max_compute_workgroups_per_dimension == 0`), triggering CPU [`crate::pathtrace::ProgressivePathTracer`] fallback.
#[inline]
#[must_use]
pub const fn adapter_supports_compute_pathtrace(limits: &wgpu::Limits) -> bool {
    limits.max_compute_workgroups_per_dimension >= 256
        && limits.max_compute_invocations_per_workgroup >= 64
        && limits.max_storage_buffers_per_shader_stage >= 4
}

/// Tiled dispatch grid plan keeping each GPU compute submission strictly bounded against OS TDR resets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeTilePlan {
    /// Edge length of each square tile in pixels (`1..=64`).
    pub tile_size: u32,
    /// Number of tile columns covering the viewport width.
    pub tiles_x: u32,
    /// Number of tile rows covering the viewport height.
    pub tiles_y: u32,
    /// Maximum number of tiles batched into a single compute dispatch submission (`<= 4096` pixels total).
    pub max_tiles_per_dispatch: u32,
}

impl ComputeTilePlan {
    /// Returns the total number of tiles covering the viewport (`tiles_x * tiles_y`).
    #[inline]
    #[must_use]
    pub const fn total_tiles(&self) -> u32 {
        self.tiles_x.saturating_mul(self.tiles_y)
    }

    /// Returns `(origin_x, origin_y, tile_w, tile_h)` for tile `(tx, ty)` clipped to `width x height`.
    #[inline]
    #[must_use]
    pub const fn tile_rect(
        &self,
        tx: u32,
        ty: u32,
        width: u32,
        height: u32,
    ) -> (u32, u32, u32, u32) {
        let ox = tx.saturating_mul(self.tile_size);
        let oy = ty.saturating_mul(self.tile_size);
        let tw = width.saturating_sub(ox);
        let th = height.saturating_sub(oy);
        let cw = if tw < self.tile_size {
            tw
        } else {
            self.tile_size
        };
        let ch = if th < self.tile_size {
            th
        } else {
            self.tile_size
        };
        (ox, oy, cw, ch)
    }
}

/// Computes a TDR-safe tile dispatch plan covering `width x height` with tiles bounded to `<= 64x64`.
///
/// Clamps `tile_size` into `1..=64` (defaulting `0` to `64`) and bounds `max_tiles_per_dispatch`
/// so each submission executes at most `64x64 = 4096` pixels (`<= 64` `8x8` workgroups), keeping
/// per-dispatch execution well under Windows' 2-second WDDM TDR threshold.
#[inline]
#[must_use]
pub fn plan_tdr_safe_tiles(width: u32, height: u32, tile_size: u32) -> ComputeTilePlan {
    let clamped_tile = if tile_size == 0 || tile_size > MAX_TILE_DIM_PX {
        MAX_TILE_DIM_PX
    } else {
        tile_size
    };
    if width == 0 || height == 0 {
        return ComputeTilePlan {
            tile_size: clamped_tile,
            tiles_x: 0,
            tiles_y: 0,
            max_tiles_per_dispatch: 1,
        };
    }
    let tiles_x = width.div_ceil(clamped_tile);
    let tiles_y = height.div_ceil(clamped_tile);
    let tile_pixels = clamped_tile.saturating_mul(clamped_tile).max(1);
    let max_tiles_per_dispatch = (4096 / tile_pixels).clamp(1, 64);
    ComputeTilePlan {
        tile_size: clamped_tile,
        tiles_x,
        tiles_y,
        max_tiles_per_dispatch,
    }
}

/// Flat-array SAH BVH node matching WGSL `GpuBvhNode` (`32` bytes, 16-byte aligned).
///
/// Interior nodes (`prim_count == 0`) have their left child at `node_idx + 1` and right child at
/// `first_or_second`. Leaf nodes (`prim_count > 0`) reference `bvh_tris[first_or_second .. +prim_count]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuBvhNode {
    /// Minimum corner `[x, y, z]` of the node AABB in RTE coordinates.
    pub aabb_min: [f32; 3],
    /// Right child node index (`prim_count == 0`) or first triangle index (`prim_count > 0`).
    pub first_or_second: u32,
    /// Maximum corner `[x, y, z]` of the node AABB in RTE coordinates.
    pub aabb_max: [f32; 3],
    /// Number of triangles in a leaf node, or `0` for an interior node.
    pub prim_count: u32,
}

const _: () = assert!(std::mem::size_of::<GpuBvhNode>() == 32);
const _: () = assert!(std::mem::size_of::<GpuBvhNode>().is_multiple_of(16));

/// Packed scene triangle with per-corner smooth shading normals matching WGSL `GpuBvhTri` (`96` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuBvhTri {
    /// Triangle corner 0 position in RTE coordinates.
    pub p0: [f32; 3],
    /// Index into the [`GpuPtMaterial`] storage buffer.
    pub material_id: u32,
    /// Triangle corner 1 position in RTE coordinates.
    pub p1: [f32; 3],
    /// Padding for 16-byte WGSL storage alignment.
    pub pad0: u32,
    /// Triangle corner 2 position in RTE coordinates.
    pub p2: [f32; 3],
    /// Padding for 16-byte WGSL storage alignment.
    pub pad1: u32,
    /// Smooth shading normal at corner 0.
    pub n0: [f32; 3],
    /// Padding for 16-byte WGSL storage alignment.
    pub pad2: u32,
    /// Smooth shading normal at corner 1.
    pub n1: [f32; 3],
    /// Padding for 16-byte WGSL storage alignment.
    pub pad3: u32,
    /// Smooth shading normal at corner 2.
    pub n2: [f32; 3],
    /// Padding for 16-byte WGSL storage alignment.
    pub pad4: u32,
}

const _: () = assert!(std::mem::size_of::<GpuBvhTri>() == 96);
const _: () = assert!(std::mem::size_of::<GpuBvhTri>().is_multiple_of(16));

/// Physically based material parameters matching WGSL `GpuPtMaterial` (`48` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuPtMaterial {
    /// `[base_r, base_g, base_b, metallic]`.
    pub base_color_metallic: [f32; 4],
    /// `[roughness, ior, transmission, clearcoat]`.
    pub pbr_params: [f32; 4],
    /// `[clearcoat_roughness, anisotropy, opacity, 0.0]`.
    pub coat_aniso_pad: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuPtMaterial>() == 48);
const _: () = assert!(std::mem::size_of::<GpuPtMaterial>().is_multiple_of(16));

impl GpuPtMaterial {
    /// Converts a [`DisplayMaterial`] into its 48-byte GPU path-tracing layout.
    #[inline]
    #[must_use]
    pub fn from_display_material(m: &DisplayMaterial) -> Self {
        Self {
            base_color_metallic: [
                sanitize_unit_f32(m.base_rgb[0], 0.0),
                sanitize_unit_f32(m.base_rgb[1], 0.0),
                sanitize_unit_f32(m.base_rgb[2], 0.0),
                sanitize_unit_f32(m.metallic, 0.0),
            ],
            pbr_params: [
                sanitize_range_f32(m.roughness, 0.02, 1.0, 0.5),
                if m.ior.is_finite() && m.ior > 1.0 {
                    m.ior
                } else {
                    1.5
                },
                sanitize_unit_f32(m.transmission, 0.0),
                sanitize_unit_f32(m.clearcoat, 0.0),
            ],
            coat_aniso_pad: [
                sanitize_range_f32(m.clearcoat_roughness, 0.02, 1.0, 0.1),
                sanitize_range_f32(m.anisotropy, -0.95, 0.95, 0.0),
                sanitize_unit_f32(m.opacity, 1.0),
                0.0,
            ],
        }
    }
}

/// Camera, tile dispatch, sample index, and environment uniform block matching WGSL `GpuPtCameraUniform` (`128` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuPtCameraUniform {
    /// `[eye_rte_x, eye_rte_y, eye_rte_z, tan_half_fov_or_ortho_hh]`.
    pub eye_fov: [f32; 4],
    /// `[right_x, right_y, right_z, aspect]`.
    pub right_aspect: [f32; 4],
    /// `[up_x, up_y, up_z, aperture_radius]`.
    pub up_lens: [f32; 4],
    /// `[forward_x, forward_y, forward_z, focus_dist]`.
    pub forward_focus: [f32; 4],
    /// `[width, height, tile_origin_x, tile_origin_y]`.
    pub dims_tile: [u32; 4],
    /// `[sample_index, max_bounces, env_mode, flags]`.
    pub trace_params: [u32; 4],
    /// `[white_furnace_intensity, hdri_rotation_rad, clamp_radiance, ground_z_rte]`.
    pub env_params: [f32; 4],
    /// `[node_count, tri_count, tile_width, tile_height]`.
    pub scene_counts: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuPtCameraUniform>() == 128);
const _: () = assert!(std::mem::size_of::<GpuPtCameraUniform>().is_multiple_of(16));

impl GpuPtCameraUniform {
    /// Packs camera, tile rectangle, sample index, and environment settings into a 128-byte uniform block.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn from_scene_state(
        scene: &CadScene,
        config: &PathTraceConfig,
        rte_origin: [f64; 3],
        tile_origin: [u32; 2],
        tile_size_xy: [u32; 2],
        sample_index: u32,
        node_count: u32,
        tri_count: u32,
    ) -> Self {
        let (right, up, forward) = scene.camera.basis();
        let aspect = if config.width > 0 && config.height > 0 {
            (config.width as f64) / (config.height as f64)
        } else {
            1.0
        };
        let is_ortho = scene.camera.projection == ProjectionMode::Orthographic;
        let fov_or_hh = if is_ortho {
            scene.camera.ortho_half_height.max(1e-6) as f32
        } else {
            (0.5 * scene.camera.fov_y).tan().max(1e-6) as f32
        };
        let aperture_radius =
            if !is_ortho && scene.camera.f_stop.is_finite() && scene.camera.f_stop > 0.0 {
                let focal_mm = if scene.camera.focal_length_mm.is_finite()
                    && scene.camera.focal_length_mm > 0.0
                {
                    scene.camera.focal_length_mm
                } else {
                    50.0
                };
                ((focal_mm / scene.camera.f_stop) * 0.5) as f32
            } else {
                0.0
            };
        let focus_dist =
            if scene.camera.focus_distance_mm.is_finite() && scene.camera.focus_distance_mm > 0.0 {
                scene.camera.focus_distance_mm as f32
            } else {
                norm3(sub3(scene.camera.target, scene.camera.eye)).max(1e-3) as f32
            };

        let (env_mode, white_intensity) = match config.environment {
            PathTraceEnv::SceneHdri => (0_u32, 0.0_f32),
            PathTraceEnv::UniformWhite(intensity) => (
                1_u32,
                if intensity.is_finite() && intensity > 0.0 {
                    intensity
                } else {
                    0.0
                },
            ),
        };
        let hdri_id = match scene.hdri_env {
            HdriEnvironment::StudioSoftbox => 0_u32,
            HdriEnvironment::Warehouse => 1_u32,
            HdriEnvironment::OvercastOutdoor => 2_u32,
            HdriEnvironment::HighContrastLab => 3_u32,
        };
        let ground_z = scene
            .bounding_box()
            .map(|(bmin, _)| (bmin[2] - 1e-4 - rte_origin[2]) as f32);

        let mut flags = 0_u32;
        if is_ortho {
            flags |= 1 << 0;
        }
        if config.enable_ground_plane && ground_z.is_some() {
            flags |= 1 << 1;
        }
        flags |= (hdri_id & 0x3) << 2;
        if scene.theme == ThemeMode::Dark {
            flags |= 1 << 4;
        }

        let rot = if config.hdri_rotation_rad.is_finite() {
            config.hdri_rotation_rad
        } else {
            0.0
        };
        let clamp_rad = if config.clamp_radiance.is_finite() && config.clamp_radiance > 0.0 {
            config.clamp_radiance
        } else {
            0.0
        };

        Self {
            eye_fov: [
                (scene.camera.eye[0] - rte_origin[0]) as f32,
                (scene.camera.eye[1] - rte_origin[1]) as f32,
                (scene.camera.eye[2] - rte_origin[2]) as f32,
                fov_or_hh,
            ],
            right_aspect: [
                right[0] as f32,
                right[1] as f32,
                right[2] as f32,
                aspect as f32,
            ],
            up_lens: [up[0] as f32, up[1] as f32, up[2] as f32, aperture_radius],
            forward_focus: [
                forward[0] as f32,
                forward[1] as f32,
                forward[2] as f32,
                focus_dist,
            ],
            dims_tile: [config.width, config.height, tile_origin[0], tile_origin[1]],
            trace_params: [sample_index, config.max_bounces.max(1), env_mode, flags],
            env_params: [white_intensity, rot, clamp_rad, ground_z.unwrap_or(0.0)],
            scene_counts: [node_count, tri_count, tile_size_xy[0], tile_size_xy[1]],
        }
    }
}

/// Builds packed GPU SAH BVH nodes, triangles, and materials from all visible bodies in `scene`
/// relative to `rte_origin`.
#[must_use]
pub fn build_gpu_bvh(
    scene: &CadScene,
    rte_origin: [f64; 3],
) -> (Vec<GpuBvhNode>, Vec<GpuBvhTri>, Vec<GpuPtMaterial>) {
    let mut materials = Vec::new();
    let mut build_tris = Vec::new();

    for body in scene.bodies.values() {
        if !body.visible {
            continue;
        }
        let Ok(mat_id) = u32::try_from(materials.len()) else {
            break;
        };
        materials.push(GpuPtMaterial::from_display_material(&body.material));

        for (tri_idx, &[ia, ib, ic]) in body.mesh.welded_triangles.iter().enumerate() {
            let (Some(&p0), Some(&p1), Some(&p2)) = (
                body.mesh.welded_positions.get(ia),
                body.mesh.welded_positions.get(ib),
                body.mesh.welded_positions.get(ic),
            ) else {
                continue;
            };
            if !p0.iter().all(|v| v.is_finite())
                || !p1.iter().all(|v| v.is_finite())
                || !p2.iter().all(|v| v.is_finite())
            {
                continue;
            }
            let q0 = [
                (p0[0] - rte_origin[0]) as f32,
                (p0[1] - rte_origin[1]) as f32,
                (p0[2] - rte_origin[2]) as f32,
            ];
            let q1 = [
                (p1[0] - rte_origin[0]) as f32,
                (p1[1] - rte_origin[1]) as f32,
                (p1[2] - rte_origin[2]) as f32,
            ];
            let q2 = [
                (p2[0] - rte_origin[0]) as f32,
                (p2[1] - rte_origin[1]) as f32,
                (p2[2] - rte_origin[2]) as f32,
            ];
            let geo_n = normalize_or(cross3(sub3(p1, p0), sub3(p2, p0)), [0.0, 0.0, 1.0]);
            let corner_normals = body
                .mesh
                .face_normals
                .get(tri_idx)
                .copied()
                .unwrap_or([geo_n; 3]);
            let n0 = normalize_f32_or(corner_normals[0], geo_n);
            let n1 = normalize_f32_or(corner_normals[1], geo_n);
            let n2 = normalize_f32_or(corner_normals[2], geo_n);

            let aabb_min = [
                q0[0].min(q1[0]).min(q2[0]),
                q0[1].min(q1[1]).min(q2[1]),
                q0[2].min(q1[2]).min(q2[2]),
            ];
            let aabb_max = [
                q0[0].max(q1[0]).max(q2[0]),
                q0[1].max(q1[1]).max(q2[1]),
                q0[2].max(q1[2]).max(q2[2]),
            ];
            let centroid = [
                (q0[0] + q1[0] + q2[0]) / 3.0,
                (q0[1] + q1[1] + q2[1]) / 3.0,
                (q0[2] + q1[2] + q2[2]) / 3.0,
            ];
            build_tris.push(BuildTri {
                tri: GpuBvhTri {
                    p0: q0,
                    material_id: mat_id,
                    p1: q1,
                    pad0: 0,
                    p2: q2,
                    pad1: 0,
                    n0,
                    pad2: 0,
                    n1,
                    pad3: 0,
                    n2,
                    pad4: 0,
                },
                aabb_min,
                aabb_max,
                centroid,
            });
        }
    }

    let prim_count = build_tris.len();
    let mut nodes = Vec::with_capacity(prim_count.saturating_mul(2));
    if prim_count > 0 {
        build_gpu_bvh_recursive(&mut build_tris, 0, prim_count, 0, &mut nodes);
    }
    let tris = build_tris.into_iter().map(|t| t.tri).collect();
    (nodes, tris, materials)
}

struct BuildTri {
    tri: GpuBvhTri,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    centroid: [f32; 3],
}

fn build_gpu_bvh_recursive(
    prims: &mut [BuildTri],
    start: usize,
    end: usize,
    depth: usize,
    nodes: &mut Vec<GpuBvhNode>,
) -> usize {
    let count = end - start;
    let mut aabb_min = [f32::INFINITY; 3];
    let mut aabb_max = [f32::NEG_INFINITY; 3];
    let mut c_min = [f32::INFINITY; 3];
    let mut c_max = [f32::NEG_INFINITY; 3];
    for p in &prims[start..end] {
        for k in 0..3 {
            aabb_min[k] = aabb_min[k].min(p.aabb_min[k]);
            aabb_max[k] = aabb_max[k].max(p.aabb_max[k]);
            c_min[k] = c_min[k].min(p.centroid[k]);
            c_max[k] = c_max[k].max(p.centroid[k]);
        }
    }

    let node_idx = nodes.len();
    nodes.push(GpuBvhNode {
        aabb_min,
        first_or_second: u32::try_from(start).unwrap_or(u32::MAX),
        aabb_max,
        prim_count: u32::try_from(count).unwrap_or(u32::MAX),
    });

    if count <= GPU_BVH_LEAF_MAX_PRIMS || depth >= GPU_BVH_MAX_DEPTH {
        return node_idx;
    }

    let parent_area = aabb_surface_area(aabb_min, aabb_max).max(1e-18);
    let mut best_axis: Option<usize> = None;
    let mut best_split = 0.0_f32;
    let mut best_cost = f32::INFINITY;

    for axis in 0..3 {
        let span = c_max[axis] - c_min[axis];
        if span <= 1e-6 {
            continue;
        }
        let mut bin_counts = [0usize; GPU_BVH_SAH_BINS];
        let mut bin_min = [[f32::INFINITY; 3]; GPU_BVH_SAH_BINS];
        let mut bin_max = [[f32::NEG_INFINITY; 3]; GPU_BVH_SAH_BINS];

        for p in &prims[start..end] {
            let norm = ((p.centroid[axis] - c_min[axis]) / span).clamp(0.0, 0.999_999);
            let bin = ((norm * (GPU_BVH_SAH_BINS as f32)) as usize).min(GPU_BVH_SAH_BINS - 1);
            bin_counts[bin] += 1;
            for k in 0..3 {
                bin_min[bin][k] = bin_min[bin][k].min(p.aabb_min[k]);
                bin_max[bin][k] = bin_max[bin][k].max(p.aabb_max[k]);
            }
        }

        let mut left_area = [0.0_f32; GPU_BVH_SAH_BINS - 1];
        let mut left_cnt = [0usize; GPU_BVH_SAH_BINS - 1];
        let mut acc_min = [f32::INFINITY; 3];
        let mut acc_max = [f32::NEG_INFINITY; 3];
        let mut acc_n = 0usize;
        for b in 0..(GPU_BVH_SAH_BINS - 1) {
            if bin_counts[b] > 0 {
                for k in 0..3 {
                    acc_min[k] = acc_min[k].min(bin_min[b][k]);
                    acc_max[k] = acc_max[k].max(bin_max[b][k]);
                }
            }
            acc_n += bin_counts[b];
            left_area[b] = if acc_n > 0 {
                aabb_surface_area(acc_min, acc_max)
            } else {
                0.0
            };
            left_cnt[b] = acc_n;
        }

        acc_min = [f32::INFINITY; 3];
        acc_max = [f32::NEG_INFINITY; 3];
        acc_n = 0;
        for b in (1..GPU_BVH_SAH_BINS).rev() {
            if bin_counts[b] > 0 {
                for k in 0..3 {
                    acc_min[k] = acc_min[k].min(bin_min[b][k]);
                    acc_max[k] = acc_max[k].max(bin_max[b][k]);
                }
            }
            acc_n += bin_counts[b];
            let l_n = left_cnt[b - 1];
            if l_n == 0 || acc_n == 0 {
                continue;
            }
            let r_area = aabb_surface_area(acc_min, acc_max);
            let cost =
                0.125 + (left_area[b - 1] * (l_n as f32) + r_area * (acc_n as f32)) / parent_area;
            if cost < best_cost {
                best_cost = cost;
                best_axis = Some(axis);
                best_split = c_min[axis] + span * ((b as f32) / (GPU_BVH_SAH_BINS as f32));
            }
        }
    }

    let mut mid: Option<usize> = None;
    if let Some(axis) = best_axis {
        if best_cost < (count as f32) || count > GPU_BVH_FORCE_SPLIT_LIMIT {
            let part = partition_slice(&mut prims[start..end], |p| p.centroid[axis] < best_split);
            if part > 0 && part < count {
                mid = Some(start + part);
            }
        }
    } else if count > GPU_BVH_FORCE_SPLIT_LIMIT {
        mid = Some(start + count / 2);
    }

    let Some(mid_idx) = mid else {
        return node_idx;
    };

    let _left_idx = build_gpu_bvh_recursive(prims, start, mid_idx, depth + 1, nodes);
    let right_idx = build_gpu_bvh_recursive(prims, mid_idx, end, depth + 1, nodes);
    nodes[node_idx].first_or_second = u32::try_from(right_idx).unwrap_or(u32::MAX);
    nodes[node_idx].prim_count = 0;
    node_idx
}

#[inline]
fn aabb_surface_area(bmin: [f32; 3], bmax: [f32; 3]) -> f32 {
    let dx = (bmax[0] - bmin[0]).max(0.0);
    let dy = (bmax[1] - bmin[1]).max(0.0);
    let dz = (bmax[2] - bmin[2]).max(0.0);
    2.0 * (dx * dy + dy * dz + dz * dx)
}

fn partition_slice<T, F>(slice: &mut [T], mut pred: F) -> usize
where
    F: FnMut(&T) -> bool,
{
    let mut left = 0usize;
    let mut right = slice.len();
    while left < right {
        if pred(&slice[left]) {
            left += 1;
        } else {
            right -= 1;
            slice.swap(left, right);
        }
    }
    left
}

#[inline]
fn sanitize_unit_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        fallback
    }
}

#[inline]
fn sanitize_range_f32(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

#[inline]
fn normalize_f32_or(v: [f64; 3], fallback: [f64; 3]) -> [f32; 3] {
    let u = normalize_or(v, fallback);
    [u[0] as f32, u[1] as f32, u[2] as f32]
}

/// Capability-probed GPU compute progressive BVH path tracer over `wgpu`.
///
/// Uses tiled compute dispatches (`<= 64x64` pixels per submission) so multi-bounce Monte Carlo
/// integration never triggers Windows WDDM 2-second TDR timeouts.
pub struct WgpuPathTracer {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    camera_buffer: wgpu::Buffer,
    bvh_node_buffer: wgpu::Buffer,
    bvh_tri_buffer: wgpu::Buffer,
    material_buffer: wgpu::Buffer,
    accum_buffer: wgpu::Buffer,
    staging_buffer: wgpu::Buffer,
    width: u32,
    height: u32,
    samples_accumulated: u32,
    node_count: u32,
    tri_count: u32,
    rte_origin: [f64; 3],
    tile_plan: ComputeTilePlan,
}

impl WgpuPathTracer {
    /// Creates a GPU compute path tracer for `scene` and viewport `width x height`.
    ///
    /// Returns `Ok(None)` when `!adapter_supports_compute_pathtrace(limits)`, signaling callers
    /// to fall back to CPU [`crate::pathtrace::ProgressivePathTracer`].
    pub fn try_new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        limits: &wgpu::Limits,
        scene: &CadScene,
        width: u32,
        height: u32,
    ) -> Result<Option<Self>, String> {
        if !adapter_supports_compute_pathtrace(limits) {
            return Ok(None);
        }
        if width == 0 || height == 0 {
            return Err(format!("invalid viewport dimensions: {width}x{height}"));
        }
        scene.camera.validate().map_err(|e| e.to_string())?;

        let pixel_count = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| format!("viewport pixel count overflow: {width}x{height}"))?;
        let accum_bytes = (pixel_count as u64)
            .checked_mul(16)
            .ok_or_else(|| format!("accumulation buffer size overflow: {width}x{height}"))?;
        if accum_bytes > limits.max_storage_buffer_binding_size
            || accum_bytes > limits.max_buffer_size
        {
            return Err(format!(
                "accumulation buffer ({accum_bytes} bytes) exceeds adapter storage limit ({})",
                limits.max_storage_buffer_binding_size
            ));
        }

        let rte_origin = scene.bounding_box().map_or([0.0; 3], |(bmin, bmax)| {
            [
                0.5 * (bmin[0] + bmax[0]),
                0.5 * (bmin[1] + bmax[1]),
                0.5 * (bmin[2] + bmax[2]),
            ]
        });
        let (nodes, tris, materials) = build_gpu_bvh(scene, rte_origin);
        let node_count = u32::try_from(nodes.len())
            .map_err(|_| format!("BVH node count {} exceeds u32", nodes.len()))?;
        let tri_count = u32::try_from(tris.len())
            .map_err(|_| format!("BVH triangle count {} exceeds u32", tris.len()))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("calibr_pathtrace_compute_shader"),
            source: wgpu::ShaderSource::Wgsl(PATHTRACE_COMPUTE_WGSL_SHADER.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("calibr_pathtrace_compute_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<GpuPtCameraUniform>() as u64,
                        ),
                    },
                    count: None,
                },
                storage_bgl_entry(1, true, std::mem::size_of::<GpuBvhNode>() as u64),
                storage_bgl_entry(2, true, std::mem::size_of::<GpuBvhTri>() as u64),
                storage_bgl_entry(3, true, std::mem::size_of::<GpuPtMaterial>() as u64),
                storage_bgl_entry(4, false, 16),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("calibr_pathtrace_compute_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("calibr_pathtrace_compute_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_pathtrace"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("calibr_pt_camera_uniform"),
            size: std::mem::size_of::<GpuPtCameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let zero_node = GpuBvhNode::zeroed();
        let zero_tri = GpuBvhTri::zeroed();
        let zero_mat = GpuPtMaterial::zeroed();
        let bvh_node_buffer = create_storage_buffer_checked(
            device,
            queue,
            limits,
            "calibr_pt_bvh_nodes",
            if nodes.is_empty() {
                bytemuck::bytes_of(&zero_node)
            } else {
                bytemuck::cast_slice(&nodes)
            },
        )?;
        let bvh_tri_buffer = create_storage_buffer_checked(
            device,
            queue,
            limits,
            "calibr_pt_bvh_tris",
            if tris.is_empty() {
                bytemuck::bytes_of(&zero_tri)
            } else {
                bytemuck::cast_slice(&tris)
            },
        )?;
        let material_buffer = create_storage_buffer_checked(
            device,
            queue,
            limits,
            "calibr_pt_materials",
            if materials.is_empty() {
                bytemuck::bytes_of(&zero_mat)
            } else {
                bytemuck::cast_slice(&materials)
            },
        )?;

        let accum_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("calibr_pt_accum_hdr"),
            size: accum_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("calibr_pt_accum_staging"),
            size: accum_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = build_bind_group(
            device,
            &bind_group_layout,
            &camera_buffer,
            &bvh_node_buffer,
            &bvh_tri_buffer,
            &material_buffer,
            &accum_buffer,
        );

        let tile_plan = plan_tdr_safe_tiles(width, height, MAX_TILE_DIM_PX);

        Ok(Some(Self {
            pipeline,
            bind_group_layout,
            bind_group,
            camera_buffer,
            bvh_node_buffer,
            bvh_tri_buffer,
            material_buffer,
            accum_buffer,
            staging_buffer,
            width,
            height,
            samples_accumulated: 0,
            node_count,
            tri_count,
            rte_origin,
            tile_plan,
        }))
    }

    /// Rebuilds the GPU BVH and material buffers from `scene` and resets accumulation to zero.
    pub fn rebuild_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        limits: &wgpu::Limits,
        scene: &CadScene,
    ) -> Result<(), String> {
        scene.camera.validate().map_err(|e| e.to_string())?;
        let rte_origin = scene.bounding_box().map_or([0.0; 3], |(bmin, bmax)| {
            [
                0.5 * (bmin[0] + bmax[0]),
                0.5 * (bmin[1] + bmax[1]),
                0.5 * (bmin[2] + bmax[2]),
            ]
        });
        let (nodes, tris, materials) = build_gpu_bvh(scene, rte_origin);
        let node_count = u32::try_from(nodes.len())
            .map_err(|_| format!("BVH node count {} exceeds u32", nodes.len()))?;
        let tri_count = u32::try_from(tris.len())
            .map_err(|_| format!("BVH triangle count {} exceeds u32", tris.len()))?;

        let zero_node = GpuBvhNode::zeroed();
        let zero_tri = GpuBvhTri::zeroed();
        let zero_mat = GpuPtMaterial::zeroed();
        self.bvh_node_buffer = create_storage_buffer_checked(
            device,
            queue,
            limits,
            "calibr_pt_bvh_nodes",
            if nodes.is_empty() {
                bytemuck::bytes_of(&zero_node)
            } else {
                bytemuck::cast_slice(&nodes)
            },
        )?;
        self.bvh_tri_buffer = create_storage_buffer_checked(
            device,
            queue,
            limits,
            "calibr_pt_bvh_tris",
            if tris.is_empty() {
                bytemuck::bytes_of(&zero_tri)
            } else {
                bytemuck::cast_slice(&tris)
            },
        )?;
        self.material_buffer = create_storage_buffer_checked(
            device,
            queue,
            limits,
            "calibr_pt_materials",
            if materials.is_empty() {
                bytemuck::bytes_of(&zero_mat)
            } else {
                bytemuck::cast_slice(&materials)
            },
        )?;

        self.bind_group = build_bind_group(
            device,
            &self.bind_group_layout,
            &self.camera_buffer,
            &self.bvh_node_buffer,
            &self.bvh_tri_buffer,
            &self.material_buffer,
            &self.accum_buffer,
        );
        self.rte_origin = rte_origin;
        self.node_count = node_count;
        self.tri_count = tri_count;
        self.samples_accumulated = 0;
        Ok(())
    }

    /// Resets the accumulated sample count to zero (the next `sample_index == 0` pass overwrites HDR data).
    #[inline]
    pub fn reset(&mut self) {
        self.samples_accumulated = 0;
    }

    /// Updates the TDR-safe tile size (`1..=64` pixels) used by [`Self::dispatch_tile_pass`].
    #[inline]
    pub fn set_tile_size(&mut self, tile_size: u32) {
        self.tile_plan = plan_tdr_safe_tiles(self.width, self.height, tile_size);
    }

    /// Returns the viewport width in pixels.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Returns the viewport height in pixels.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Returns the number of completed samples per pixel accumulated on the GPU.
    #[inline]
    #[must_use]
    pub const fn samples_accumulated(&self) -> u32 {
        self.samples_accumulated
    }

    /// Returns the active TDR-safe [`ComputeTilePlan`].
    #[inline]
    #[must_use]
    pub const fn tile_plan(&self) -> ComputeTilePlan {
        self.tile_plan
    }

    /// Dispatches `config.samples_per_pass` progressive path-tracing samples across all TDR-safe
    /// tiles (`<= 64x64` pixels per submission) and returns the updated accumulated sample count.
    pub fn dispatch_tile_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &CadScene,
        config: &PathTraceConfig,
    ) -> Result<u32, String> {
        scene.camera.validate().map_err(|e| e.to_string())?;
        if config.width != self.width || config.height != self.height {
            return Err(format!(
                "path-tracer viewport mismatch: initialized for {}x{}, received {}x{}",
                self.width, self.height, config.width, config.height
            ));
        }
        if config.samples_per_pass == 0 {
            return Ok(self.samples_accumulated);
        }

        let plan = self.tile_plan;
        for _ in 0..config.samples_per_pass {
            let sample_index = self.samples_accumulated;
            for ty in 0..plan.tiles_y {
                for tx in 0..plan.tiles_x {
                    let (ox, oy, tw, th) = plan.tile_rect(tx, ty, self.width, self.height);
                    if tw == 0 || th == 0 {
                        continue;
                    }
                    let uniform = GpuPtCameraUniform::from_scene_state(
                        scene,
                        config,
                        self.rte_origin,
                        [ox, oy],
                        [tw, th],
                        sample_index,
                        self.node_count,
                        self.tri_count,
                    );
                    queue.write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&uniform));

                    let mut encoder =
                        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("calibr_pt_tile_encoder"),
                        });
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("calibr_pt_tile_pass"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.pipeline);
                        pass.set_bind_group(0, Some(&self.bind_group), &[]);
                        pass.dispatch_workgroups(
                            tw.div_ceil(WORKGROUP_EDGE_PX),
                            th.div_ceil(WORKGROUP_EDGE_PX),
                            1,
                        );
                    }
                    queue.submit(std::iter::once(encoder.finish()));
                }
            }
            self.samples_accumulated = self.samples_accumulated.saturating_add(1);
        }

        Ok(self.samples_accumulated)
    }

    /// Reads back accumulated GPU linear HDR radiance and resolves it to tightly packed `RGBA8`
    /// pixels with `exposure`, ACES filmic tone mapping, and sRGB gamma encoding.
    ///
    /// On `wasm32`, synchronous blocking readback is unsupported; use [`Self::resolve_rgba8_async`].
    pub fn resolve_rgba8(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        exposure: f32,
    ) -> Result<Vec<u8>, String> {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (device, queue, exposure);
            Err(
                "synchronous resolve_rgba8 is not supported on wasm32; use resolve_rgba8_async"
                    .to_string(),
            )
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let pixel_count = (self.width as usize)
                .checked_mul(self.height as usize)
                .ok_or_else(|| "viewport pixel count overflow".to_string())?;
            let byte_len = (pixel_count as u64)
                .checked_mul(16)
                .ok_or_else(|| "staging buffer byte size overflow".to_string())?;

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("calibr_pt_readback_encoder"),
            });
            encoder.copy_buffer_to_buffer(&self.accum_buffer, 0, &self.staging_buffer, 0, byte_len);
            queue.submit(std::iter::once(encoder.finish()));

            let slice = self.staging_buffer.slice(..byte_len);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res.map_err(|e| format!("map_async failed: {e}")));
            });

            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(std::time::Duration::from_secs(60)),
                })
                .map_err(|e| format!("GPU poll failed during path-trace readback: {e}"))?;

            let map_res = rx
                .recv()
                .map_err(|_| "map_async callback dropped during path-trace readback".to_string())?;
            map_res?;

            let rgba = {
                let data = slice
                    .get_mapped_range()
                    .map_err(|e| format!("get_mapped_range failed: {e}"))?;
                let samples: &[[f32; 4]] = bytemuck::try_cast_slice(&data)
                    .map_err(|e| format!("mapped HDR buffer alignment/size error: {e}"))?;
                resolve_hdr_samples_to_rgba8(samples, self.samples_accumulated, exposure)
            };
            self.staging_buffer.unmap();
            Ok(rgba)
        }
    }

    /// Asynchronously reads back accumulated GPU linear HDR radiance and resolves it to `RGBA8`
    /// pixels with `exposure`, ACES filmic tone mapping, and sRGB gamma encoding (`wasm32`-safe).
    pub async fn resolve_rgba8_async(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        exposure: f32,
    ) -> Result<Vec<u8>, String> {
        let pixel_count = (self.width as usize)
            .checked_mul(self.height as usize)
            .ok_or_else(|| "viewport pixel count overflow".to_string())?;
        let byte_len = (pixel_count as u64)
            .checked_mul(16)
            .ok_or_else(|| "staging buffer byte size overflow".to_string())?;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("calibr_pt_readback_async_encoder"),
        });
        encoder.copy_buffer_to_buffer(&self.accum_buffer, 0, &self.staging_buffer, 0, byte_len);
        queue.submit(std::iter::once(encoder.finish()));

        let state = Arc::new(Mutex::new(MapWaitState {
            result: None,
            waker: None,
        }));
        let cb_state = Arc::clone(&state);
        let slice = self.staging_buffer.slice(..byte_len);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let formatted = res.map_err(|e| format!("map_async failed: {e}"));
            if let Ok(mut guard) = cb_state.lock() {
                guard.result = Some(formatted);
                if let Some(waker) = guard.waker.take() {
                    waker.wake();
                }
            }
        });

        #[cfg(not(target_arch = "wasm32"))]
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(60)),
            })
            .map_err(|e| format!("GPU poll failed during async path-trace readback: {e}"))?;

        #[cfg(target_arch = "wasm32")]
        let _ = device;

        MapFuture { state }.await?;

        let rgba = {
            let data = slice
                .get_mapped_range()
                .map_err(|e| format!("get_mapped_range failed: {e}"))?;
            let samples: &[[f32; 4]] = bytemuck::try_cast_slice(&data)
                .map_err(|e| format!("mapped HDR buffer alignment/size error: {e}"))?;
            resolve_hdr_samples_to_rgba8(samples, self.samples_accumulated, exposure)
        };
        self.staging_buffer.unmap();
        Ok(rgba)
    }
}

struct MapWaitState {
    result: Option<Result<(), String>>,
    waker: Option<Waker>,
}

struct MapFuture {
    state: Arc<Mutex<MapWaitState>>,
}

impl Future for MapFuture {
    type Output = Result<(), String>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let Ok(mut guard) = self.state.lock() else {
            return Poll::Ready(Err("buffer mapping mutex poisoned".to_string()));
        };
        if let Some(res) = guard.result.take() {
            Poll::Ready(res)
        } else {
            guard.waker = Some(cx.waker().clone());
            Poll::Pending
        }
    }
}

fn storage_bgl_entry(binding: u32, read_only: bool, min_bytes: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(min_bytes),
        },
        count: None,
    }
}

fn create_storage_buffer_checked(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    limits: &wgpu::Limits,
    label: &str,
    data: &[u8],
) -> Result<wgpu::Buffer, String> {
    let aligned = (data.len().max(16) as u64).div_ceil(16) * 16;
    if aligned > limits.max_storage_buffer_binding_size || aligned > limits.max_buffer_size {
        return Err(format!(
            "storage buffer `{label}` ({aligned} bytes) exceeds adapter limits ({})",
            limits.max_storage_buffer_binding_size
        ));
    }
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: aligned,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !data.is_empty() {
        queue.write_buffer(&buffer, 0, data);
    }
    Ok(buffer)
}

fn build_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    camera_buffer: &wgpu::Buffer,
    bvh_node_buffer: &wgpu::Buffer,
    bvh_tri_buffer: &wgpu::Buffer,
    material_buffer: &wgpu::Buffer,
    accum_buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("calibr_pathtrace_compute_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: bvh_node_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: bvh_tri_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: material_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: accum_buffer.as_entire_binding(),
            },
        ],
    })
}

fn resolve_hdr_samples_to_rgba8(
    samples: &[[f32; 4]],
    fallback_samples: u32,
    exposure: f32,
) -> Vec<u8> {
    let exp_mul = if exposure.is_finite() && exposure > 0.0 {
        exposure
    } else {
        1.0
    };
    let mut rgba = Vec::with_capacity(samples.len().saturating_mul(4));
    for &px in samples {
        let count = if px[3].is_finite() && px[3] > 0.0 {
            px[3]
        } else if fallback_samples > 0 {
            fallback_samples as f32
        } else {
            0.0
        };
        let inv = if count > 0.0 { 1.0 / count } else { 0.0 };
        let lin = [
            (if px[0].is_finite() { px[0] } else { 0.0 }) * inv * exp_mul,
            (if px[1].is_finite() { px[1] } else { 0.0 }) * inv * exp_mul,
            (if px[2].is_finite() { px[2] } else { 0.0 }) * inv * exp_mul,
        ];
        let mapped = aces_tonemap(lin);
        rgba.push((linear_to_srgb_chan(mapped[0]) * 255.0 + 0.5) as u8);
        rgba.push((linear_to_srgb_chan(mapped[1]) * 255.0 + 0.5) as u8);
        rgba.push((linear_to_srgb_chan(mapped[2]) * 255.0 + 0.5) as u8);
        rgba.push(255);
    }
    rgba
}

#[cfg(test)]
mod tests {
    use cadr::brep::{BrepModel, TessellationLod};
    use calibr_model::BodyId;

    use super::*;
    use crate::error::ViewError;
    use crate::scene::DisplayMaterial;

    #[test]
    fn pathtrace_wgsl_shader_parses_and_validates_with_naga() -> Result<(), String> {
        let module =
            wgpu::naga::front::wgsl::parse_str(PATHTRACE_COMPUTE_WGSL_SHADER).map_err(|e| {
                format!(
                    "pathtrace.wgsl parse error: {}",
                    e.emit_to_string(PATHTRACE_COMPUTE_WGSL_SHADER)
                )
            })?;

        for caps in [
            wgpu::naga::valid::Capabilities::all(),
            wgpu::naga::valid::Capabilities::empty(),
        ] {
            let mut validator =
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), caps);
            validator
                .validate(&module)
                .map_err(|e| format!("pathtrace.wgsl validation error ({caps:?}): {e:?}"))?;
        }

        let cs = module
            .entry_points
            .iter()
            .find(|ep| ep.name == "cs_pathtrace")
            .ok_or_else(|| "missing cs_pathtrace compute entry point".to_string())?;
        assert_eq!(cs.stage, wgpu::naga::ShaderStage::Compute);
        assert_eq!(cs.workgroup_size, [8, 8, 1]);
        Ok(())
    }

    #[test]
    fn adapter_supports_compute_pathtrace_probes_limits() {
        assert!(!adapter_supports_compute_pathtrace(
            &wgpu::Limits::downlevel_webgl2_defaults()
        ));
        assert!(adapter_supports_compute_pathtrace(&wgpu::Limits::default()));

        let low_groups = wgpu::Limits {
            max_compute_workgroups_per_dimension: 255,
            ..wgpu::Limits::default()
        };
        assert!(!adapter_supports_compute_pathtrace(&low_groups));

        let low_invocations = wgpu::Limits {
            max_compute_invocations_per_workgroup: 63,
            ..wgpu::Limits::default()
        };
        assert!(!adapter_supports_compute_pathtrace(&low_invocations));

        let low_storage = wgpu::Limits {
            max_storage_buffers_per_shader_stage: 3,
            ..wgpu::Limits::default()
        };
        assert!(!adapter_supports_compute_pathtrace(&low_storage));

        let exact_floor = wgpu::Limits {
            max_compute_workgroups_per_dimension: 256,
            max_compute_invocations_per_workgroup: 64,
            max_storage_buffers_per_shader_stage: 4,
            ..wgpu::Limits::default()
        };
        assert!(adapter_supports_compute_pathtrace(&exact_floor));
    }

    #[test]
    fn plan_tdr_safe_tiles_1080p_covers_every_pixel_once() {
        let plan = plan_tdr_safe_tiles(1920, 1080, 64);
        assert_eq!(plan.tile_size, 64);
        assert_eq!(plan.tiles_x, 30);
        assert_eq!(plan.tiles_y, 17);
        assert_eq!(plan.max_tiles_per_dispatch, 1);

        let mut coverage = vec![0_u32; 1920 * 1080];
        for ty in 0..plan.tiles_y {
            for tx in 0..plan.tiles_x {
                let (ox, oy, tw, th) = plan.tile_rect(tx, ty, 1920, 1080);
                assert!(tw > 0 && tw <= 64);
                assert!(th > 0 && th <= 64);
                let wg_x = tw.div_ceil(WORKGROUP_EDGE_PX);
                let wg_y = th.div_ceil(WORKGROUP_EDGE_PX);
                assert!(wg_x * wg_y <= 64, "per-tile workgroups exceed 64");
                for dy in 0..th {
                    for dx in 0..tw {
                        let px = (ox + dx) as usize;
                        let py = (oy + dy) as usize;
                        coverage[py * 1920 + px] += 1;
                    }
                }
            }
        }
        assert!(
            coverage.iter().all(|&hits| hits == 1),
            "every pixel in 1920x1080 must be covered exactly once"
        );

        let oversized = plan_tdr_safe_tiles(1920, 1080, 256);
        assert_eq!(oversized.tile_size, 64);
        assert_eq!(oversized.max_tiles_per_dispatch, 1);

        let empty = plan_tdr_safe_tiles(0, 1080, 64);
        assert_eq!(empty.total_tiles(), 0);
    }

    #[test]
    fn gpu_pathtrace_structs_sizes_and_16_byte_alignment() {
        assert_eq!(std::mem::size_of::<GpuBvhNode>(), 32);
        assert!(std::mem::size_of::<GpuBvhNode>().is_multiple_of(16));
        assert_eq!(std::mem::size_of::<GpuBvhTri>(), 96);
        assert!(std::mem::size_of::<GpuBvhTri>().is_multiple_of(16));
        assert_eq!(std::mem::size_of::<GpuPtMaterial>(), 48);
        assert!(std::mem::size_of::<GpuPtMaterial>().is_multiple_of(16));
        assert_eq!(std::mem::size_of::<GpuPtCameraUniform>(), 128);
        assert!(std::mem::size_of::<GpuPtCameraUniform>().is_multiple_of(16));

        let node = GpuBvhNode {
            aabb_min: [-1.0, -2.0, -3.0],
            first_or_second: 1,
            aabb_max: [1.0, 2.0, 3.0],
            prim_count: 4,
        };
        assert_eq!(bytemuck::bytes_of(&node).len(), 32);

        let tri = GpuBvhTri {
            p0: [0.0, 0.0, 0.0],
            material_id: 0,
            p1: [1.0, 0.0, 0.0],
            pad0: 0,
            p2: [0.0, 1.0, 0.0],
            pad1: 0,
            n0: [0.0, 0.0, 1.0],
            pad2: 0,
            n1: [0.0, 0.0, 1.0],
            pad3: 0,
            n2: [0.0, 0.0, 1.0],
            pad4: 0,
        };
        assert_eq!(bytemuck::bytes_of(&tri).len(), 96);

        let mat = GpuPtMaterial::from_display_material(&DisplayMaterial::car_paint_red());
        assert_eq!(bytemuck::bytes_of(&mat).len(), 48);

        let scene = CadScene::new();
        let cfg = PathTraceConfig::default();
        let cam_u =
            GpuPtCameraUniform::from_scene_state(&scene, &cfg, [0.0; 3], [0, 0], [64, 64], 0, 1, 2);
        assert_eq!(bytemuck::bytes_of(&cam_u).len(), 128);
    }

    #[test]
    fn gpu_bvh_builder_packs_box_mesh_and_resolves_hdr() -> Result<(), ViewError> {
        let mut model = BrepModel::new();
        let solid = model.make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
        let mut scene = CadScene::new();
        scene.add_solid(
            BodyId(1),
            "Box",
            &model,
            solid,
            TessellationLod::Fine,
            DisplayMaterial::aluminum(),
        )?;

        let (nodes, tris, mats) = build_gpu_bvh(&scene, [5.0, 5.0, 5.0]);
        assert!(!nodes.is_empty());
        assert_eq!(tris.len(), 12);
        assert_eq!(mats.len(), 1);

        let total_leaf_tris: u32 = nodes.iter().map(|n| n.prim_count).sum();
        assert_eq!(total_leaf_tris as usize, tris.len());

        let rgba =
            resolve_hdr_samples_to_rgba8(&[[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], 0, 1.0);
        assert_eq!(rgba.len(), 8);
        assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);
        assert_eq!(rgba[7], 255);
        assert!(rgba[4] > 180);
        Ok(())
    }
}
