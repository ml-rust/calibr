//! 3D print pre-flight geometric verification: build-plate grounding, floating-part detection,
//! disconnected island connectivity, overhang angle analysis, and open-surface boundary reporting.

use std::collections::BTreeMap;

use calibr_model::BodyId;
use serde::{Deserialize, Serialize};

use crate::error::{cross3, dot3, norm_sq3, norm3, sub3};

/// Maximum number of representative overhang triangle centroids retained per body for 3D overlays.
const MAX_OVERHANG_CENTROIDS: usize = 256;

const fn default_bed_size_xy_mm() -> [f64; 2] {
    [250.0, 250.0]
}

const fn default_max_z_mm() -> f64 {
    250.0
}

const fn default_min_wall_thickness_mm() -> f64 {
    0.8
}

/// Configuration thresholds for 3D print pre-flight geometric verification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PrintPreflightConfig {
    /// Maximum printable overhang angle measured from vertical `+Z` in degrees (default `45.0`).
    ///
    /// A vertical wall has `0°` overhang (`normal.z == 0`), a `45°` downward-facing chamfer has
    /// `normal.z == -sin(45°)`, and a horizontal ceiling facing straight down has `90°` overhang
    /// (`normal.z == -1`).
    pub max_overhang_deg: f64,
    /// Build plate elevation along world `Z` in millimeters (default `0.0`).
    pub build_plate_z_mm: f64,
    /// Vertical contact tolerance above `build_plate_z_mm` for bed grounding and bed-face exclusion (default `0.1`).
    pub bed_contact_tol_mm: f64,
    /// Maximum surface proximity in millimeters for two bodies to belong to the same connected component (default `0.1`).
    pub island_contact_tol_mm: f64,
    /// Build plate footprint `[X, Y]` dimensions in millimeters (default `[250.0, 250.0]`).
    #[serde(default = "default_bed_size_xy_mm")]
    pub bed_size_xy_mm: [f64; 2],
    /// Maximum printable build height along `+Z` above `build_plate_z_mm` in millimeters (default `250.0`).
    #[serde(default = "default_max_z_mm")]
    pub max_z_mm: f64,
    /// Minimum printable wall thickness in millimeters checked via inward opposite-normal ray casting (default `0.8`).
    #[serde(default = "default_min_wall_thickness_mm")]
    pub min_wall_thickness_mm: f64,
}

impl Default for PrintPreflightConfig {
    #[inline]
    fn default() -> Self {
        Self {
            max_overhang_deg: 45.0,
            build_plate_z_mm: 0.0,
            bed_contact_tol_mm: 0.1,
            island_contact_tol_mm: 0.1,
            bed_size_xy_mm: default_bed_size_xy_mm(),
            max_z_mm: default_max_z_mm(),
            min_wall_thickness_mm: default_min_wall_thickness_mm(),
        }
    }
}

/// Tessellated body mesh input for 3D print pre-flight analysis.
#[derive(Debug, Clone, Copy)]
pub struct PrintBodyInput<'a> {
    /// Stable body identifier.
    pub body_id: BodyId,
    /// Human-readable body name.
    pub name: &'a str,
    /// World-space vertex positions `[x, y, z]` in millimeters.
    pub positions: &'a [[f64; 3]],
    /// Triangle vertex index triples `[i0, i1, i2]` with outward counter-clockwise winding.
    pub indices: &'a [[u32; 3]],
    /// `true` when the body is an unclosed sheet or surface shell.
    pub is_open_surface: bool,
    /// Count of unmatched free boundary edges on the body.
    pub open_boundary_edge_count: usize,
}

/// Per-body 3D print pre-flight diagnostic finding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyPreflightFinding {
    /// Stable body identifier.
    pub body_id: BodyId,
    /// Human-readable body name.
    pub name: String,
    /// Minimum world `Z` coordinate of the body in millimeters.
    pub min_z_mm: f64,
    /// Maximum world `Z` coordinate of the body in millimeters.
    pub max_z_mm: f64,
    /// Axis-aligned bounding box minimum corner `[x, y, z]` in millimeters.
    pub bbox_min_mm: [f64; 3],
    /// Axis-aligned bounding box maximum corner `[x, y, z]` in millimeters.
    pub bbox_max_mm: [f64; 3],
    /// `true` when `min_z_mm > build_plate_z_mm + bed_contact_tol_mm`.
    pub floating_above_bed: bool,
    /// `true` when multiple bodies exist and this body is disconnected from the primary grounded component.
    pub disconnected_island: bool,
    /// Count of downward-facing triangles exceeding `max_overhang_deg` above the build plate.
    pub overhang_triangle_count: usize,
    /// Total surface area of flagged overhang triangles in `mm^2`.
    pub overhang_area_mm2: f64,
    /// Representative 3D centroids (capped at 256) of flagged overhang triangles in millimeters.
    pub overhang_centroids_mm: Vec<[f64; 3]>,
    /// `true` when the body is an open surface or has unmatched free boundary edges.
    pub is_open_surface: bool,
    /// Count of unmatched free boundary edges on the body.
    pub open_boundary_edge_count: usize,
    /// Vertical `Z` shift (`build_plate_z_mm - min_z_mm`) to drop a floating body to the build plate, or `0.0`.
    pub drop_to_bed_dz_mm: f64,
    /// `true` when this body's dimensions exceed `[bed_size_xy_mm[0], bed_size_xy_mm[1], max_z_mm]`.
    pub exceeds_build_volume: bool,
    /// Excess dimensions `[over_x_mm, over_y_mm, over_z_mm]` beyond the build volume (`0.0` when within bounds).
    pub exceeded_dimensions_mm: [f64; 3],
    /// Count of surface triangles whose inward opposite-wall distance is below `min_wall_thickness_mm`.
    pub thin_wall_triangle_count: usize,
    /// Minimum measured wall thickness in millimeters across thin-wall hits on this body.
    pub min_measured_wall_mm: Option<f64>,
    /// Representative 3D centroids (capped at 256) of flagged thin-wall triangles in millimeters.
    pub thin_wall_centroids_mm: Vec<[f64; 3]>,
}

/// Complete scene-wide 3D print pre-flight verification report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrintPreflightReport {
    /// `true` iff all grounding, island, open-surface, overhang, build-volume, and thin-wall checks pass.
    pub ready_to_print: bool,
    /// Per-body pre-flight findings in deterministic input order.
    pub bodies: Vec<BodyPreflightFinding>,
    /// Count of bodies floating above the build plate.
    pub floating_body_count: usize,
    /// Count of bodies disconnected from the primary grounded component.
    pub disconnected_island_count: usize,
    /// Count of open-surface bodies with free boundary edges.
    pub open_surface_count: usize,
    /// Total count of flagged overhang triangles across all bodies.
    pub total_overhang_triangles: usize,
    /// Total surface area of flagged overhang triangles in `mm^2` across all bodies.
    pub total_overhang_area_mm2: f64,
    /// Count of individual bodies exceeding the configured build volume.
    pub build_volume_exceeded_count: usize,
    /// `true` when the combined scene bounding box exceeds the configured build volume.
    pub scene_exceeds_build_volume: bool,
    /// Combined scene excess dimensions `[over_x_mm, over_y_mm, over_z_mm]` beyond the build volume.
    pub scene_exceeded_dimensions_mm: [f64; 3],
    /// Total count of flagged thin-wall triangles across all bodies.
    pub total_thin_wall_triangles: usize,
    /// Minimum measured wall thickness in millimeters across all thin-wall hits.
    pub min_wall_thickness_mm: Option<f64>,
}

/// Runs deterministic 3D print pre-flight verification across all `inputs` under `config`.
///
/// Checks build-plate grounding, floating bodies, multi-body island connectivity via exact
/// surface proximity, downward overhang angles above `config.max_overhang_deg` (excluding faces
/// resting on the build plate), and open boundary edges.
#[must_use]
pub fn analyze_print_preflight(
    inputs: &[PrintBodyInput<'_>],
    config: &PrintPreflightConfig,
) -> PrintPreflightReport {
    let max_overhang_deg = if config.max_overhang_deg.is_finite() {
        config.max_overhang_deg.clamp(0.0, 90.0)
    } else {
        45.0
    };
    let build_plate_z = if config.build_plate_z_mm.is_finite() {
        config.build_plate_z_mm
    } else {
        0.0
    };
    let bed_tol = if config.bed_contact_tol_mm.is_finite() && config.bed_contact_tol_mm >= 0.0 {
        config.bed_contact_tol_mm
    } else {
        0.1
    };
    let island_tol =
        if config.island_contact_tol_mm.is_finite() && config.island_contact_tol_mm >= 0.0 {
            config.island_contact_tol_mm
        } else {
            0.1
        };
    let bed_x = if config.bed_size_xy_mm[0].is_finite() && config.bed_size_xy_mm[0] > 0.0 {
        config.bed_size_xy_mm[0]
    } else {
        250.0
    };
    let bed_y = if config.bed_size_xy_mm[1].is_finite() && config.bed_size_xy_mm[1] > 0.0 {
        config.bed_size_xy_mm[1]
    } else {
        250.0
    };
    let max_z_limit = if config.max_z_mm.is_finite() && config.max_z_mm > 0.0 {
        config.max_z_mm
    } else {
        250.0
    };
    let min_wall_limit =
        if config.min_wall_thickness_mm.is_finite() && config.min_wall_thickness_mm >= 0.0 {
            config.min_wall_thickness_mm
        } else {
            0.8
        };

    let n = inputs.len();
    let mut findings = Vec::with_capacity(n);
    let mut body_volumes = Vec::with_capacity(n);
    let mut body_areas = Vec::with_capacity(n);
    let mut body_has_verts = Vec::with_capacity(n);
    let mut scene_min = [f64::INFINITY; 3];
    let mut scene_max = [f64::NEG_INFINITY; 3];
    let mut any_scene_verts = false;

    for input in inputs {
        let (has_verts, bbox_min_mm, bbox_max_mm) = compute_aabb(input.positions, build_plate_z);
        let min_z_mm = bbox_min_mm[2];
        let max_z_mm = bbox_max_mm[2];
        let floating_above_bed = has_verts && min_z_mm > build_plate_z + bed_tol;
        let drop_to_bed_dz_mm = if floating_above_bed {
            let dz = build_plate_z - min_z_mm;
            if dz.is_finite() { dz } else { 0.0 }
        } else {
            0.0
        };

        let mut total_area = 0.0_f64;
        let mut overhang_triangle_count = 0_usize;
        let mut overhang_area_mm2 = 0.0_f64;
        let mut all_overhang_centroids: Vec<[f64; 3]> = Vec::new();

        for &[i0, i1, i2] in input.indices {
            let (Some(&p0), Some(&p1), Some(&p2)) = (
                input.positions.get(i0 as usize),
                input.positions.get(i1 as usize),
                input.positions.get(i2 as usize),
            ) else {
                continue;
            };
            if !(is_finite_vec3(p0) && is_finite_vec3(p1) && is_finite_vec3(p2)) {
                continue;
            }
            let n_raw = cross3(sub3(p1, p0), sub3(p2, p0));
            let n_len = norm3(n_raw);
            if !n_len.is_finite() || n_len <= 1e-15 {
                continue;
            }
            let area = 0.5 * n_len;
            total_area += area;

            let nz = n_raw[2] / n_len;
            let tri_max_z = p0[2].max(p1[2]).max(p2[2]);
            if nz < -1e-6 && tri_max_z > build_plate_z + bed_tol {
                let overhang_deg = (-nz).clamp(0.0, 1.0).asin().to_degrees();
                if overhang_deg > max_overhang_deg + 1e-9 {
                    overhang_triangle_count += 1;
                    overhang_area_mm2 += area;
                    all_overhang_centroids.push([
                        (p0[0] + p1[0] + p2[0]) / 3.0,
                        (p0[1] + p1[1] + p2[1]) / 3.0,
                        (p0[2] + p1[2] + p2[2]) / 3.0,
                    ]);
                }
            }
        }

        let overhang_centroids_mm =
            downsample_centroids(all_overhang_centroids, MAX_OVERHANG_CENTROIDS);
        let is_open_surface = input.is_open_surface || input.open_boundary_edge_count > 0;
        let bbox_vol = (bbox_max_mm[0] - bbox_min_mm[0]).max(0.0)
            * (bbox_max_mm[1] - bbox_min_mm[1]).max(0.0)
            * (bbox_max_mm[2] - bbox_min_mm[2]).max(0.0);

        if has_verts {
            any_scene_verts = true;
            for k in 0..3 {
                scene_min[k] = scene_min[k].min(bbox_min_mm[k]);
                scene_max[k] = scene_max[k].max(bbox_max_mm[k]);
            }
        }
        let exceeded_dimensions_mm = if has_verts {
            compute_build_volume_excess(
                bbox_min_mm,
                bbox_max_mm,
                build_plate_z,
                [bed_x, bed_y],
                max_z_limit,
            )
        } else {
            [0.0; 3]
        };
        let exceeds_build_volume = exceeded_dimensions_mm.iter().any(|&v| v > 0.0);

        let (thin_wall_triangle_count, min_measured_wall_mm, thin_wall_centroids_mm) =
            if !is_open_surface && min_wall_limit > 0.0 {
                detect_thin_walls(input.positions, input.indices, min_wall_limit)
            } else {
                (0, None, Vec::new())
            };

        body_volumes.push(bbox_vol);
        body_areas.push(total_area);
        body_has_verts.push(has_verts);

        findings.push(BodyPreflightFinding {
            body_id: input.body_id,
            name: input.name.to_owned(),
            min_z_mm,
            max_z_mm,
            bbox_min_mm,
            bbox_max_mm,
            floating_above_bed,
            disconnected_island: false,
            overhang_triangle_count,
            overhang_area_mm2,
            overhang_centroids_mm,
            is_open_surface,
            open_boundary_edge_count: input.open_boundary_edge_count,
            drop_to_bed_dz_mm,
            exceeds_build_volume,
            exceeded_dimensions_mm,
            thin_wall_triangle_count,
            min_measured_wall_mm,
            thin_wall_centroids_mm,
        });
    }

    // Multi-body contact graph & disconnected island detection.
    if n >= 2 {
        let mut uf = UnionFind::new(n);
        let tol_sq = island_tol * island_tol;
        for a in 0..n {
            if !body_has_verts[a] {
                continue;
            }
            for b in (a + 1)..n {
                if !body_has_verts[b] {
                    continue;
                }
                if !aabbs_within_tol(
                    findings[a].bbox_min_mm,
                    findings[a].bbox_max_mm,
                    findings[b].bbox_min_mm,
                    findings[b].bbox_max_mm,
                    island_tol,
                ) {
                    continue;
                }
                if bodies_in_contact(
                    &inputs[a],
                    findings[a].bbox_min_mm,
                    findings[a].bbox_max_mm,
                    &inputs[b],
                    findings[b].bbox_min_mm,
                    findings[b].bbox_max_mm,
                    island_tol,
                    tol_sq,
                ) {
                    uf.union(a, b);
                }
            }
        }

        let mut components: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for i in 0..n {
            let root = uf.find(i);
            components.entry(root).or_default().push(i);
        }

        if components.len() >= 2 {
            let mut primary_grounded: Option<(usize, f64, f64)> = None;
            let mut primary_any: Option<(usize, f64, f64)> = None;

            for (&root, members) in &components {
                let grounded = members.iter().any(|&idx| !findings[idx].floating_above_bed);
                let vol_sum: f64 = members.iter().map(|&idx| body_volumes[idx]).sum();
                let area_sum: f64 = members.iter().map(|&idx| body_areas[idx]).sum();

                if is_better_component(primary_any, vol_sum, area_sum) {
                    primary_any = Some((root, vol_sum, area_sum));
                }
                if grounded && is_better_component(primary_grounded, vol_sum, area_sum) {
                    primary_grounded = Some((root, vol_sum, area_sum));
                }
            }

            let primary_root = primary_grounded.or(primary_any).map(|(r, _, _)| r);
            if let Some(root) = primary_root {
                for (i, finding) in findings.iter_mut().enumerate() {
                    if uf.find(i) != root {
                        finding.disconnected_island = true;
                    }
                }
            }
        }
    }

    let floating_body_count = findings.iter().filter(|f| f.floating_above_bed).count();
    let disconnected_island_count = findings.iter().filter(|f| f.disconnected_island).count();
    let open_surface_count = findings.iter().filter(|f| f.is_open_surface).count();
    let total_overhang_triangles: usize = findings.iter().map(|f| f.overhang_triangle_count).sum();
    let total_overhang_area_mm2: f64 = findings.iter().map(|f| f.overhang_area_mm2).sum();
    let build_volume_exceeded_count = findings.iter().filter(|f| f.exceeds_build_volume).count();
    let scene_exceeded_dimensions_mm = if any_scene_verts {
        compute_build_volume_excess(
            scene_min,
            scene_max,
            build_plate_z,
            [bed_x, bed_y],
            max_z_limit,
        )
    } else {
        [0.0; 3]
    };
    let scene_exceeds_build_volume = scene_exceeded_dimensions_mm.iter().any(|&v| v > 0.0);
    let total_thin_wall_triangles: usize =
        findings.iter().map(|f| f.thin_wall_triangle_count).sum();
    let min_wall_thickness_mm = findings
        .iter()
        .filter_map(|f| f.min_measured_wall_mm)
        .reduce(f64::min);
    let ready_to_print = floating_body_count == 0
        && disconnected_island_count == 0
        && open_surface_count == 0
        && total_overhang_triangles == 0
        && build_volume_exceeded_count == 0
        && !scene_exceeds_build_volume
        && total_thin_wall_triangles == 0;

    PrintPreflightReport {
        ready_to_print,
        bodies: findings,
        floating_body_count,
        disconnected_island_count,
        open_surface_count,
        total_overhang_triangles,
        total_overhang_area_mm2,
        build_volume_exceeded_count,
        scene_exceeds_build_volume,
        scene_exceeded_dimensions_mm,
        total_thin_wall_triangles,
        min_wall_thickness_mm,
    }
}

fn compute_build_volume_excess(
    bmin: [f64; 3],
    bmax: [f64; 3],
    build_plate_z: f64,
    bed_xy: [f64; 2],
    max_z: f64,
) -> [f64; 3] {
    let dx = (bmax[0] - bmin[0]).max(0.0);
    let dy = (bmax[1] - bmin[1]).max(0.0);
    let dz = (bmax[2] - build_plate_z).max(bmax[2] - bmin[2]).max(0.0);
    let tol = 1e-6;
    [
        if dx > bed_xy[0] + tol {
            dx - bed_xy[0]
        } else {
            0.0
        },
        if dy > bed_xy[1] + tol {
            dy - bed_xy[1]
        } else {
            0.0
        },
        if dz > max_z + tol { dz - max_z } else { 0.0 },
    ]
}

struct ThinWallTri {
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
    normal: [f64; 3],
    centroid: [f64; 3],
    bmin: [f64; 3],
    bmax: [f64; 3],
}

fn detect_thin_walls(
    positions: &[[f64; 3]],
    indices: &[[u32; 3]],
    min_wall_mm: f64,
) -> (usize, Option<f64>, Vec<[f64; 3]>) {
    let mut tris = Vec::with_capacity(indices.len());
    for &[i0, i1, i2] in indices {
        let (Some(&v0), Some(&v1), Some(&v2)) = (
            positions.get(i0 as usize),
            positions.get(i1 as usize),
            positions.get(i2 as usize),
        ) else {
            continue;
        };
        if !(is_finite_vec3(v0) && is_finite_vec3(v1) && is_finite_vec3(v2)) {
            continue;
        }
        let n_raw = cross3(sub3(v1, v0), sub3(v2, v0));
        let n_len = norm3(n_raw);
        if !n_len.is_finite() || n_len <= 1e-12 {
            continue;
        }
        let inv = n_len.recip();
        let normal = [n_raw[0] * inv, n_raw[1] * inv, n_raw[2] * inv];
        let centroid = [
            (v0[0] + v1[0] + v2[0]) / 3.0,
            (v0[1] + v1[1] + v2[1]) / 3.0,
            (v0[2] + v1[2] + v2[2]) / 3.0,
        ];
        let bmin = [
            v0[0].min(v1[0]).min(v2[0]),
            v0[1].min(v1[1]).min(v2[1]),
            v0[2].min(v1[2]).min(v2[2]),
        ];
        let bmax = [
            v0[0].max(v1[0]).max(v2[0]),
            v0[1].max(v1[1]).max(v2[1]),
            v0[2].max(v1[2]).max(v2[2]),
        ];
        tris.push(ThinWallTri {
            v0,
            v1,
            v2,
            normal,
            centroid,
            bmin,
            bmax,
        });
    }

    let mut count = 0_usize;
    let mut min_dist: Option<f64> = None;
    let mut centroids = Vec::new();
    let eps = 1e-5;

    for (i, ti) in tris.iter().enumerate() {
        let dir = [-ti.normal[0], -ti.normal[1], -ti.normal[2]];
        let end = [
            ti.centroid[0] + dir[0] * min_wall_mm,
            ti.centroid[1] + dir[1] * min_wall_mm,
            ti.centroid[2] + dir[2] * min_wall_mm,
        ];
        let ray_min = [
            ti.centroid[0].min(end[0]) - eps,
            ti.centroid[1].min(end[1]) - eps,
            ti.centroid[2].min(end[2]) - eps,
        ];
        let ray_max = [
            ti.centroid[0].max(end[0]) + eps,
            ti.centroid[1].max(end[1]) + eps,
            ti.centroid[2].max(end[2]) + eps,
        ];

        let mut best_t: Option<f64> = None;
        for (j, tj) in tris.iter().enumerate() {
            if i == j || dot3(ti.normal, tj.normal) > -0.5 {
                continue;
            }
            if !aabbs_within_tol(ray_min, ray_max, tj.bmin, tj.bmax, eps) {
                continue;
            }
            if let Some(t) = ray_triangle_hit(ti.centroid, dir, tj.v0, tj.v1, tj.v2)
                && t > 1e-6
                && t < min_wall_mm - 1e-6
                && best_t.is_none_or(|prev| t < prev)
            {
                best_t = Some(t);
            }
        }

        if let Some(t) = best_t {
            count += 1;
            min_dist = Some(min_dist.map_or(t, |m| m.min(t)));
            centroids.push(ti.centroid);
        }
    }

    (
        count,
        min_dist,
        downsample_centroids(centroids, MAX_OVERHANG_CENTROIDS),
    )
}

fn ray_triangle_hit(
    origin: [f64; 3],
    dir: [f64; 3],
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
) -> Option<f64> {
    let e1 = sub3(v1, v0);
    let e2 = sub3(v2, v0);
    let h = cross3(dir, e2);
    let a = dot3(e1, h);
    if !a.is_finite() || a.abs() <= 1e-12 {
        return None;
    }
    let f = a.recip();
    let s = sub3(origin, v0);
    let u = f * dot3(s, h);
    if !(-1e-6..=1.0 + 1e-6).contains(&u) {
        return None;
    }
    let q = cross3(s, e1);
    let v = f * dot3(dir, q);
    if v < -1e-6 || u + v > 1.0 + 1e-6 {
        return None;
    }
    let t = f * dot3(e2, q);
    (t.is_finite() && t > 1e-6).then_some(t)
}

#[inline]
fn is_finite_vec3(p: [f64; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

fn compute_aabb(positions: &[[f64; 3]], fallback_z: f64) -> (bool, [f64; 3], [f64; 3]) {
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut any = false;
    for &p in positions {
        if is_finite_vec3(p) {
            any = true;
            for k in 0..3 {
                bmin[k] = bmin[k].min(p[k]);
                bmax[k] = bmax[k].max(p[k]);
            }
        }
    }
    if any && is_finite_vec3(bmin) && is_finite_vec3(bmax) {
        (true, bmin, bmax)
    } else {
        (false, [0.0, 0.0, fallback_z], [0.0, 0.0, fallback_z])
    }
}

fn downsample_centroids(mut pts: Vec<[f64; 3]>, cap: usize) -> Vec<[f64; 3]> {
    if pts.len() <= cap {
        return pts;
    }
    if cap == 0 {
        pts.clear();
        return pts;
    }
    let len = pts.len();
    let mut out = Vec::with_capacity(cap);
    for k in 0..cap {
        let idx = ((k as u128 * len as u128) / (cap as u128)) as usize;
        out.push(pts[idx]);
    }
    out
}

#[inline]
fn is_better_component(current: Option<(usize, f64, f64)>, vol: f64, area: f64) -> bool {
    match current {
        None => true,
        Some((_, cur_vol, cur_area)) => {
            vol > cur_vol + 1e-9 || ((vol - cur_vol).abs() <= 1e-9 && area > cur_area + 1e-9)
        }
    }
}

#[inline]
fn aabbs_within_tol(
    a_min: [f64; 3],
    a_max: [f64; 3],
    b_min: [f64; 3],
    b_max: [f64; 3],
    tol: f64,
) -> bool {
    for k in 0..3 {
        if a_max[k] + tol < b_min[k] || b_max[k] + tol < a_min[k] {
            return false;
        }
    }
    true
}

#[inline]
fn point_in_expanded_aabb(p: [f64; 3], bmin: [f64; 3], bmax: [f64; 3], tol: f64) -> bool {
    p[0] >= bmin[0] - tol
        && p[0] <= bmax[0] + tol
        && p[1] >= bmin[1] - tol
        && p[1] <= bmax[1] + tol
        && p[2] >= bmin[2] - tol
        && p[2] <= bmax[2] + tol
}

#[allow(clippy::too_many_arguments)]
fn bodies_in_contact(
    a: &PrintBodyInput<'_>,
    a_min: [f64; 3],
    a_max: [f64; 3],
    b: &PrintBodyInput<'_>,
    b_min: [f64; 3],
    b_max: [f64; 3],
    tol: f64,
    tol_sq: f64,
) -> bool {
    let overlap_min = [
        a_min[0].max(b_min[0]) - tol,
        a_min[1].max(b_min[1]) - tol,
        a_min[2].max(b_min[2]) - tol,
    ];
    let overlap_max = [
        a_max[0].min(b_max[0]) + tol,
        a_max[1].min(b_max[1]) + tol,
        a_max[2].min(b_max[2]) + tol,
    ];

    let a_tris = collect_overlap_triangles(a, overlap_min, overlap_max, tol);
    let b_tris = collect_overlap_triangles(b, overlap_min, overlap_max, tol);

    // Check vertices of A against triangles of B inside the overlap region.
    if any_vertex_near_tris(a.positions, &b_tris, overlap_min, overlap_max, tol, tol_sq) {
        return true;
    }

    // Symmetrically check vertices of B against triangles of A inside the overlap region.
    if any_vertex_near_tris(b.positions, &a_tris, overlap_min, overlap_max, tol, tol_sq) {
        return true;
    }

    // Fallback when meshes lack triangle indices: vertex-to-vertex proximity within overlap region.
    if a_tris.is_empty() && b_tris.is_empty() {
        for &pa in a.positions {
            if !is_finite_vec3(pa) || !point_in_expanded_aabb(pa, overlap_min, overlap_max, 0.0) {
                continue;
            }
            for &pb in b.positions {
                if is_finite_vec3(pb)
                    && point_in_expanded_aabb(pb, overlap_min, overlap_max, 0.0)
                    && norm_sq3(sub3(pa, pb)) <= tol_sq
                {
                    return true;
                }
            }
        }
    }

    false
}

fn any_vertex_near_tris(
    positions: &[[f64; 3]],
    tris: &[OverlapTri],
    overlap_min: [f64; 3],
    overlap_max: [f64; 3],
    tol: f64,
    tol_sq: f64,
) -> bool {
    if tris.is_empty() {
        return false;
    }
    for &p in positions {
        if !is_finite_vec3(p) || !point_in_expanded_aabb(p, overlap_min, overlap_max, 0.0) {
            continue;
        }
        for &(v0, v1, v2, tmin, tmax) in tris {
            if point_in_expanded_aabb(p, tmin, tmax, tol)
                && point_to_triangle_dist_sq(p, v0, v1, v2) <= tol_sq
            {
                return true;
            }
        }
    }
    false
}

type OverlapTri = ([f64; 3], [f64; 3], [f64; 3], [f64; 3], [f64; 3]);

fn collect_overlap_triangles(
    body: &PrintBodyInput<'_>,
    overlap_min: [f64; 3],
    overlap_max: [f64; 3],
    tol: f64,
) -> Vec<OverlapTri> {
    let mut tris = Vec::new();
    for &[i0, i1, i2] in body.indices {
        let (Some(&v0), Some(&v1), Some(&v2)) = (
            body.positions.get(i0 as usize),
            body.positions.get(i1 as usize),
            body.positions.get(i2 as usize),
        ) else {
            continue;
        };
        if !(is_finite_vec3(v0) && is_finite_vec3(v1) && is_finite_vec3(v2)) {
            continue;
        }
        let tmin = [
            v0[0].min(v1[0]).min(v2[0]),
            v0[1].min(v1[1]).min(v2[1]),
            v0[2].min(v1[2]).min(v2[2]),
        ];
        let tmax = [
            v0[0].max(v1[0]).max(v2[0]),
            v0[1].max(v1[1]).max(v2[1]),
            v0[2].max(v1[2]).max(v2[2]),
        ];
        if aabbs_within_tol(tmin, tmax, overlap_min, overlap_max, tol) {
            tris.push((v0, v1, v2, tmin, tmax));
        }
    }
    tris
}

/// Exact squared Euclidean distance from point `p` to triangle `(a, b, c)` via Voronoi region projection.
fn point_to_triangle_dist_sq(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return norm_sq3(ap);
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return norm_sq3(bp);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom.abs() > 1e-30 { d1 / denom } else { 0.0 };
        let closest = [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]];
        return norm_sq3(sub3(p, closest));
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return norm_sq3(cp);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom.abs() > 1e-30 { d2 / denom } else { 0.0 };
        let closest = [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]];
        return norm_sq3(sub3(p, closest));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom.abs() > 1e-30 {
            (d4 - d3) / denom
        } else {
            0.0
        };
        let bc = sub3(c, b);
        let closest = [b[0] + w * bc[0], b[1] + w * bc[1], b[2] + w * bc[2]];
        return norm_sq3(sub3(p, closest));
    }

    let denom_sum = va + vb + vc;
    if denom_sum.abs() <= 1e-30 {
        return norm_sq3(ap);
    }
    let inv = denom_sum.recip();
    let v = vb * inv;
    let w = vc * inv;
    let closest = [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ];
    norm_sq3(sub3(p, closest))
}

struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[rb] = ra;
            self.rank[ra] = self.rank[ra].saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_box_mesh(bmin: [f64; 3], bmax: [f64; 3]) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let [x0, y0, z0] = bmin;
        let [x1, y1, z1] = bmax;
        let positions = vec![
            [x0, y0, z0], // 0
            [x1, y0, z0], // 1
            [x1, y1, z0], // 2
            [x0, y1, z0], // 3
            [x0, y0, z1], // 4
            [x1, y0, z1], // 5
            [x1, y1, z1], // 6
            [x0, y1, z1], // 7
        ];
        // Outward CCW winding on all 6 faces.
        let indices = vec![
            [0, 2, 1],
            [0, 3, 2], // -Z bottom
            [4, 5, 6],
            [4, 6, 7], // +Z top
            [0, 1, 5],
            [0, 5, 4], // -Y front
            [2, 3, 7],
            [2, 7, 6], // +Y back
            [0, 4, 7],
            [0, 7, 3], // -X left
            [1, 2, 6],
            [1, 6, 5], // +X right
        ];
        (positions, indices)
    }

    #[test]
    fn stacked_boxes_with_z_gap_flags_floating_and_exact_drop_delta() {
        let (low_pos, low_idx) = make_box_mesh([0.0, 0.0, 0.0], [20.0, 20.0, 20.0]);
        let (up_pos, up_idx) = make_box_mesh([0.0, 0.0, 20.5], [20.0, 20.0, 40.5]);

        let inputs = [
            PrintBodyInput {
                body_id: BodyId(1),
                name: "Lower Box",
                positions: &low_pos,
                indices: &low_idx,
                is_open_surface: false,
                open_boundary_edge_count: 0,
            },
            PrintBodyInput {
                body_id: BodyId(2),
                name: "Upper Box",
                positions: &up_pos,
                indices: &up_idx,
                is_open_surface: false,
                open_boundary_edge_count: 0,
            },
        ];

        let report = analyze_print_preflight(&inputs, &PrintPreflightConfig::default());
        assert!(!report.ready_to_print);
        assert_eq!(report.floating_body_count, 1);
        assert_eq!(report.disconnected_island_count, 1);
        assert_eq!(report.bodies.len(), 2);

        let lower = &report.bodies[0];
        assert!(!lower.floating_above_bed);
        assert!(!lower.disconnected_island);
        assert!((lower.drop_to_bed_dz_mm - 0.0).abs() < 1e-12);

        let upper = &report.bodies[1];
        assert!(upper.floating_above_bed);
        assert!(upper.disconnected_island);
        assert!(
            (upper.drop_to_bed_dz_mm - (-20.5)).abs() < 1e-9,
            "expected drop_to_bed_dz_mm = -20.5, got {}",
            upper.drop_to_bed_dz_mm
        );
    }

    #[test]
    fn disconnected_island_on_build_plate_is_flagged() {
        let (primary_pos, primary_idx) = make_box_mesh([0.0, 0.0, 0.0], [30.0, 20.0, 20.0]);
        let (island_pos, island_idx) = make_box_mesh([40.0, 0.0, 0.0], [50.0, 10.0, 10.0]);

        let inputs = [
            PrintBodyInput {
                body_id: BodyId(1),
                name: "Primary",
                positions: &primary_pos,
                indices: &primary_idx,
                is_open_surface: false,
                open_boundary_edge_count: 0,
            },
            PrintBodyInput {
                body_id: BodyId(2),
                name: "Island",
                positions: &island_pos,
                indices: &island_idx,
                is_open_surface: false,
                open_boundary_edge_count: 0,
            },
        ];

        let report = analyze_print_preflight(&inputs, &PrintPreflightConfig::default());
        assert!(!report.ready_to_print);
        assert_eq!(report.floating_body_count, 0);
        assert_eq!(report.disconnected_island_count, 1);

        assert!(!report.bodies[0].floating_above_bed);
        assert!(!report.bodies[0].disconnected_island);

        assert!(!report.bodies[1].floating_above_bed);
        assert!(report.bodies[1].disconnected_island);
    }

    #[test]
    fn overhang_angle_distinguishes_bed_face_45deg_chamfer_and_60deg_overhang() {
        // 1. Flat bed face at z == 0 (normal = [0, 0, -1]): must NOT be flagged as overhang.
        let (box_pos, box_idx) = make_box_mesh([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
        let bed_report = analyze_print_preflight(
            &[PrintBodyInput {
                body_id: BodyId(1),
                name: "BedBox",
                positions: &box_pos,
                indices: &box_idx,
                is_open_surface: false,
                open_boundary_edge_count: 0,
            }],
            &PrintPreflightConfig::default(),
        );
        assert!(bed_report.ready_to_print);
        assert_eq!(bed_report.total_overhang_triangles, 0);
        assert!(bed_report.total_overhang_area_mm2.abs() < 1e-12);

        // 2. Exact 45-degree downward-facing chamfer above build plate: must NOT be flagged at 45 deg limit.
        // Quad from (0,0,5)->(10,0,15)->(10,10,15)->(0,10,5), outward normal (+1/sqrt(2), 0, -1/sqrt(2)).
        let chamfer_pos = vec![
            [0.0, 0.0, 5.0],
            [10.0, 0.0, 15.0],
            [10.0, 10.0, 15.0],
            [0.0, 10.0, 5.0],
            [0.0, 0.0, 0.0], // anchor on bed so body is grounded
        ];
        let chamfer_idx = vec![[0, 2, 1], [0, 3, 2]];
        let chamfer_report = analyze_print_preflight(
            &[PrintBodyInput {
                body_id: BodyId(2),
                name: "Chamfer45",
                positions: &chamfer_pos,
                indices: &chamfer_idx,
                is_open_surface: false,
                open_boundary_edge_count: 0,
            }],
            &PrintPreflightConfig::default(),
        );
        assert_eq!(chamfer_report.total_overhang_triangles, 0);
        assert!(chamfer_report.total_overhang_area_mm2.abs() < 1e-12);

        // 3. Exact 60-degree downward-facing overhang above build plate:
        // dz = 5.0, dx = 5.0 * sqrt(3), dy = 10.0 => slant length = 10.0, exact area = 100.0 mm^2.
        // Outward normal = (+0.5, 0, -sqrt(3)/2) => asin(sqrt(3)/2) = 60.0 deg > 45.0 deg.
        let dx = 5.0 * 3.0_f64.sqrt();
        let overhang_pos = vec![
            [0.0, 0.0, 5.0],
            [dx, 0.0, 10.0],
            [dx, 10.0, 10.0],
            [0.0, 10.0, 5.0],
            [0.0, 0.0, 0.0], // anchor on bed
        ];
        let overhang_idx = vec![[0, 2, 1], [0, 3, 2]];
        let overhang_report = analyze_print_preflight(
            &[PrintBodyInput {
                body_id: BodyId(3),
                name: "Overhang60",
                positions: &overhang_pos,
                indices: &overhang_idx,
                is_open_surface: false,
                open_boundary_edge_count: 0,
            }],
            &PrintPreflightConfig::default(),
        );
        assert!(!overhang_report.ready_to_print);
        assert_eq!(overhang_report.total_overhang_triangles, 2);
        assert!(
            (overhang_report.total_overhang_area_mm2 - 100.0).abs() < 1e-6,
            "expected exact overhang area 100.0 mm^2, got {}",
            overhang_report.total_overhang_area_mm2
        );
        assert_eq!(overhang_report.bodies[0].overhang_centroids_mm.len(), 2);
    }

    #[test]
    fn open_surface_with_four_boundary_edges_is_flagged() {
        let quad_pos = vec![
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 10.0, 0.0],
            [0.0, 10.0, 0.0],
        ];
        let quad_idx = vec![[0, 1, 2], [0, 2, 3]];
        let report = analyze_print_preflight(
            &[PrintBodyInput {
                body_id: BodyId(7),
                name: "OpenSheet",
                positions: &quad_pos,
                indices: &quad_idx,
                is_open_surface: true,
                open_boundary_edge_count: 4,
            }],
            &PrintPreflightConfig::default(),
        );
        assert!(!report.ready_to_print);
        assert_eq!(report.open_surface_count, 1);
        assert!(report.bodies[0].is_open_surface);
        assert_eq!(report.bodies[0].open_boundary_edge_count, 4);
    }

    #[test]
    fn build_volume_overflow_reports_violating_dimensions() {
        let (pos, idx) = make_box_mesh([0.0, 0.0, 0.0], [280.0, 260.0, 300.0]);
        let cfg = PrintPreflightConfig {
            bed_size_xy_mm: [250.0, 220.0],
            max_z_mm: 240.0,
            ..PrintPreflightConfig::default()
        };
        let report = analyze_print_preflight(
            &[PrintBodyInput {
                body_id: BodyId(10),
                name: "OversizedPart",
                positions: &pos,
                indices: &idx,
                is_open_surface: false,
                open_boundary_edge_count: 0,
            }],
            &cfg,
        );
        assert!(!report.ready_to_print);
        assert_eq!(report.build_volume_exceeded_count, 1);
        assert!(report.scene_exceeds_build_volume);
        assert!((report.scene_exceeded_dimensions_mm[0] - 30.0).abs() < 1e-6);
        assert!((report.scene_exceeded_dimensions_mm[1] - 40.0).abs() < 1e-6);
        assert!((report.scene_exceeded_dimensions_mm[2] - 60.0).abs() < 1e-6);
        assert!(report.bodies[0].exceeds_build_volume);
        assert!((report.bodies[0].exceeded_dimensions_mm[0] - 30.0).abs() < 1e-6);
    }

    #[test]
    fn thin_wall_detection_flags_sub_threshold_wall_and_passes_thick_wall() {
        let (thin_pos, thin_idx) = make_box_mesh([0.0, 0.0, 0.0], [20.0, 0.4, 20.0]);
        let cfg = PrintPreflightConfig {
            min_wall_thickness_mm: 0.8,
            ..PrintPreflightConfig::default()
        };
        let thin_report = analyze_print_preflight(
            &[PrintBodyInput {
                body_id: BodyId(11),
                name: "ThinWall",
                positions: &thin_pos,
                indices: &thin_idx,
                is_open_surface: false,
                open_boundary_edge_count: 0,
            }],
            &cfg,
        );
        assert!(!thin_report.ready_to_print);
        assert!(thin_report.total_thin_wall_triangles >= 2);
        assert!(
            thin_report
                .min_wall_thickness_mm
                .is_some_and(|w| (w - 0.4).abs() < 1e-6),
            "expected measured thin wall ~0.4 mm, got {:?}",
            thin_report.min_wall_thickness_mm
        );
        assert!(!thin_report.bodies[0].thin_wall_centroids_mm.is_empty());

        let (thick_pos, thick_idx) = make_box_mesh([0.0, 0.0, 0.0], [20.0, 4.0, 20.0]);
        let thick_report = analyze_print_preflight(
            &[PrintBodyInput {
                body_id: BodyId(12),
                name: "ThickWall",
                positions: &thick_pos,
                indices: &thick_idx,
                is_open_surface: false,
                open_boundary_edge_count: 0,
            }],
            &cfg,
        );
        assert!(thick_report.ready_to_print);
        assert_eq!(thick_report.total_thin_wall_triangles, 0);
        assert_eq!(thick_report.min_wall_thickness_mm, None);
    }
}
