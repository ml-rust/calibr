//! Live vectorized `numr` GPU/CPU Design-for-Manufacturing (DFM) linter over raw B-Rep solids.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{
    BrepError, BrepModel, FaceId, SolidId, Surface, TessellatedMesh, TessellationLod, TriangleBvh,
    tessellate_solid,
};
use numr::dtype::DType;
use numr::ops::{
    BinaryOps, CompareOps, DistanceMetric, DistanceOps, MatmulOps, ReduceOps, ScalarOps, TensorOps,
};
use numr::runtime::{Runtime, RuntimeClient};
use serde::{Deserialize, Serialize};

use crate::error::{
    SimError, add3, check_float_dtype, cross3, dot3, norm3, scale3, solid_angle_winding, sub3,
    tensor_from_f64, tensor_to_f64,
};

/// Configuration limits for live B-Rep manufacturability checks.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DfmConfig {
    /// Minimum allowed internal concave fillet or corner radius in millimeters (`> 0`).
    pub min_internal_radius_mm: f64,
    /// Maximum allowed pocket depth-to-width or hole length-to-diameter ratio (`> 0`).
    pub max_pocket_ld_ratio: f64,
    /// Minimum allowed solid wall thickness between opposing faces in millimeters (`> 0`).
    pub min_wall_mm: f64,
    /// Minimum required wall draft angle in degrees relative to `pull_direction` (`>= 0`).
    pub min_draft_deg: f64,
    /// Primary tooling / mold pull direction vector `[dx, dy, dz]` (points toward tool side).
    pub pull_direction: [f64; 3],
    /// When `true`, allows multi-axis undercuts without flagging 3-axis tool-access obstruction.
    pub five_axis: bool,
}

impl Default for DfmConfig {
    fn default() -> Self {
        Self {
            min_internal_radius_mm: 1.0,
            max_pocket_ld_ratio: 4.0,
            min_wall_mm: 1.5,
            min_draft_deg: 1.0,
            pull_direction: [0.0, 0.0, 1.0],
            five_axis: false,
        }
    }
}

/// Classification of a detected manufacturability violation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DfmFindingKind {
    /// Concave internal corner or cylindrical radius falls below minimum tool radius.
    SmallInternalRadius,
    /// Pocket or hole aspect ratio `L / D` exceeds tooling reach / stiffness limit.
    DeepPocketLd,
    /// Opposing walls fall below minimum structural wall thickness.
    ThinWall,
    /// Side wall draft angle relative to `pull_direction` falls below minimum threshold.
    InsufficientDraft,
    /// Face lies in shadow/overhang relative to `pull_direction` for 3-axis machining.
    UndercutToolAccess,
}

/// Single DFM finding associated with a specific B-Rep [`FaceId`].
#[derive(Debug, Clone, PartialEq)]
pub struct DfmFinding {
    /// Violation category.
    pub kind: DfmFindingKind,
    /// Offending B-Rep face identifier.
    pub face: FaceId,
    /// Measured geometric metric (radius mm, L/D ratio, wall mm, draft deg, or overhang cos).
    pub measured: f64,
    /// Configured limit threshold that was violated.
    pub limit: f64,
    /// Human-readable actionable diagnostic message.
    pub message: String,
}

/// Complete manufacturability lint report for a solid body.
#[derive(Debug, Clone, PartialEq)]
pub struct DfmReport {
    /// Deterministic list of detected manufacturability findings.
    pub findings: Vec<DfmFinding>,
    /// `true` when zero findings were triggered.
    pub passed: bool,
    /// Total number of B-Rep faces inspected on the solid.
    pub faces_checked: usize,
}

/// Runs vectorized `numr::Tensor<R>` DFM checks (thin wall, draft angle, tool access) and exact
/// B-Rep surface curvature inspection (`Cylinder`, `Torus`, `Nurbs`) across all faces of `solid`.
pub fn run_dfm_check<R>(
    model: &BrepModel,
    solid: SolidId,
    cfg: &DfmConfig,
    client: &R::Client,
    dtype: DType,
) -> Result<DfmReport, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + CompareOps<R>,
{
    check_float_dtype::<R>(dtype)?;
    validate_dfm_config(cfg)?;

    match model.check_manifold_and_euler(solid) {
        Ok(_) => {}
        Err(
            e @ (BrepError::OpenShell(_)
            | BrepError::NonManifoldEdge(_)
            | BrepError::EulerMismatch(_)),
        ) => {
            return Err(SimError::NonWatertight(e.to_string()));
        }
        Err(other) => return Err(SimError::Brep(other)),
    }

    let solid_ref = model.solids.get(solid).ok_or_else(|| {
        SimError::Brep(BrepError::InvalidEntityId(format!(
            "missing solid {solid:?}"
        )))
    })?;
    let mut face_ids = Vec::new();
    for &sh_id in std::iter::once(&solid_ref.outer_shell).chain(solid_ref.inner_shells.iter()) {
        if let Some(sh) = model.shells.get(sh_id) {
            face_ids.extend(sh.faces.iter().copied());
        }
    }
    let faces_checked = face_ids.len();

    let pull_len = norm3(cfg.pull_direction);
    let pull_dir = scale3(cfg.pull_direction, pull_len.recip());

    let tess = tessellate_solid(model, solid, TessellationLod::Drag)?;
    let pts = &tess.welded_positions;
    let tris = &tess.welded_triangles;
    let tri_faces = &tess.triangle_faces;
    if pts.is_empty() || tris.is_empty() {
        return Err(SimError::Dfm(
            "tessellated solid produced no triangles for DFM inspection".to_string(),
        ));
    }

    // Group triangles per FaceId and compute axial extent along pull_direction.
    let mut face_tris: BTreeMap<FaceId, Vec<[usize; 3]>> = BTreeMap::new();
    let mut d_min = f64::INFINITY;
    let mut d_max = f64::NEG_INFINITY;
    for &p in pts {
        let proj = dot3(p, pull_dir);
        d_min = d_min.min(proj);
        d_max = d_max.max(proj);
    }
    for (&tri, &fid) in tris.iter().zip(tri_faces.iter()) {
        face_tris.entry(fid).or_default().push(tri);
    }

    let mut findings = Vec::new();

    // 1. Exact internal radius and cylindrical pocket L/D checks on B-Rep analytic/NURBS surfaces.
    for &fid in &face_ids {
        let Some(face) = model.faces.get(fid) else {
            continue;
        };
        let tris_f = face_tris.get(&fid).map(Vec::as_slice).unwrap_or(&[]);

        match &face.surface {
            Surface::Cylinder { radius, axis, .. } if !face.sense => {
                if *radius < cfg.min_internal_radius_mm {
                    findings.push(DfmFinding {
                        kind: DfmFindingKind::SmallInternalRadius,
                        face: fid,
                        measured: *radius,
                        limit: cfg.min_internal_radius_mm,
                        message: format!(
                            "internal concave radius {radius:.3} mm is below limit {:.3} mm",
                            cfg.min_internal_radius_mm
                        ),
                    });
                }

                // Estimate axial length along cylinder axis from face vertices.
                let mut a_min = f64::INFINITY;
                let mut a_max = f64::NEG_INFINITY;
                for &tri in tris_f {
                    for &vi in &tri {
                        let proj = dot3(pts[vi], *axis);
                        a_min = a_min.min(proj);
                        a_max = a_max.max(proj);
                    }
                }
                let span = a_max - a_min;
                let diam = 2.0 * *radius;
                if span.is_finite() && span > 0.0 && diam > 0.0 {
                    let ld = span / diam;
                    if ld > cfg.max_pocket_ld_ratio {
                        findings.push(DfmFinding {
                            kind: DfmFindingKind::DeepPocketLd,
                            face: fid,
                            measured: ld,
                            limit: cfg.max_pocket_ld_ratio,
                            message: format!(
                                "cylindrical pocket L/D ratio {ld:.2} exceeds limit {:.2}",
                                cfg.max_pocket_ld_ratio
                            ),
                        });
                    }
                }
            }
            Surface::Torus { minor_radius, .. } if !face.sense => {
                if *minor_radius < cfg.min_internal_radius_mm {
                    findings.push(DfmFinding {
                        kind: DfmFindingKind::SmallInternalRadius,
                        face: fid,
                        measured: *minor_radius,
                        limit: cfg.min_internal_radius_mm,
                        message: format!(
                            "internal toroidal fillet radius {minor_radius:.3} mm is below limit {:.3} mm",
                            cfg.min_internal_radius_mm
                        ),
                    });
                }
            }
            Surface::Nurbs(ns) => {
                let (u0, u1) = ns.domain_u();
                let (v0, v1) = ns.domain_v();
                if let Some(r_conc) = nurbs_grid_min_concave_radius(face, u0, u1, v0, v1, 5, 5)
                    && r_conc < cfg.min_internal_radius_mm
                {
                    findings.push(DfmFinding {
                        kind: DfmFindingKind::SmallInternalRadius,
                        face: fid,
                        measured: r_conc,
                        limit: cfg.min_internal_radius_mm,
                        message: format!(
                            "NURBS internal radius {r_conc:.3} mm is below limit {:.3} mm",
                            cfg.min_internal_radius_mm
                        ),
                    });
                }
            }
            _ => {}
        }
    }

    // 2. Build adaptive area-weighted sample set across all faces (up to 2,048 points).
    const MAX_DFM_SAMPLES: usize = 2_048;
    let (sample_pts, sample_normals, sample_faces) =
        collect_face_samples(&face_ids, &face_tris, pts, MAX_DFM_SAMPLES);
    let m = sample_pts.len();
    if m == 0 {
        return Ok(DfmReport {
            passed: findings.is_empty(),
            findings,
            faces_checked,
        });
    }

    let device = client.device();
    let p_flat: Vec<f64> = sample_pts.iter().flat_map(|p| *p).collect();
    let n_flat: Vec<f64> = sample_normals.iter().flat_map(|n| *n).collect();

    let p_t = tensor_from_f64::<R>(&p_flat, &[m, 3], dtype, device)?;
    let n_t = tensor_from_f64::<R>(&n_flat, &[m, 3], dtype, device)?;
    let pull_t = tensor_from_f64::<R>(&pull_dir, &[3, 1], dtype, device)?;

    // Vectorized draft alignment: pull_dots = N @ d  ([M, 1]).
    let pull_dots_t = client.matmul(&n_t.contiguous()?, &pull_t.contiguous()?)?;
    let pull_dots = tensor_to_f64(&pull_dots_t)?;

    // Vectorized pairwise Euclidean distances & opposing normal products ([M, M]).
    let dist_t = client.cdist(
        &p_t.contiguous()?,
        &p_t.contiguous()?,
        DistanceMetric::Euclidean,
    )?;
    let n_dot_t = client.matmul(&n_t.contiguous()?, &n_t.t()?.contiguous()?)?;
    let pn_t = client.matmul(&n_t.contiguous()?, &p_t.t()?.contiguous()?)?;
    let p_dot_n_t = client.sum(&client.mul(&p_t, &n_t)?, &[1], true)?;
    // delta_n[i, j] = (P[j] - P[i]) . N[i]; strictly negative when sample j lies inside solid behind i.
    let delta_n_t = client.sub(&pn_t, &p_dot_n_t)?;

    // Vectorized mask on R filtering candidate opposing wall pairs within perpendicular thickness threshold.
    let neg_delta_n_t = client.mul_scalar(&delta_n_t, -1.0)?;
    let min_dist_t = tensor_from_f64::<R>(&vec![1e-3_f64; m * m], &[m, m], dtype, device)?;
    let max_dist_t = tensor_from_f64::<R>(&vec![cfg.min_wall_mm; m * m], &[m, m], dtype, device)?;
    let opp_thresh_t = tensor_from_f64::<R>(&vec![-0.7_f64; m * m], &[m, m], dtype, device)?;

    let m_gt = client.gt(&neg_delta_n_t, &min_dist_t)?;
    let m_lt = client.lt(&neg_delta_n_t, &max_dist_t)?;
    let m_opp = client.lt(&n_dot_t, &opp_thresh_t)?;
    let wall_mask_t = client.mul(&client.mul(&m_gt, &m_lt)?, &m_opp)?;

    let wall_mask = tensor_to_f64(&wall_mask_t)?;
    let dists = tensor_to_f64(&dist_t)?;
    let n_dots = tensor_to_f64(&n_dot_t)?;
    let neg_delta_n = tensor_to_f64(&neg_delta_n_t)?;

    // Aggregate per-face minimum wall thickness verified inside the solid.
    let mesh_bvh = TriangleBvh::from_mesh(pts, tris);
    let face_bvhs: BTreeMap<FaceId, TriangleBvh> = face_tris
        .iter()
        .map(|(&fid, tris_f)| (fid, TriangleBvh::from_mesh(pts, tris_f)))
        .collect();
    let mut min_wall_per_face: BTreeMap<FaceId, f64> = BTreeMap::new();
    for i in 0..m {
        let row_off = i * m;
        for j in 0..m {
            if wall_mask[row_off + j] <= 0.5 || sample_faces[i] == sample_faces[j] {
                continue;
            }
            let d = dists[row_off + j];
            let t_perp = neg_delta_n[row_off + j];
            let n_dot = n_dots[row_off + j];
            let fid_j = sample_faces[j];

            let measured_opt = if d > 1e-3 && d < cfg.min_wall_mm && t_perp >= 0.65 * d {
                let mid = scale3(
                    [
                        sample_pts[i][0] + sample_pts[j][0],
                        sample_pts[i][1] + sample_pts[j][1],
                        sample_pts[i][2] + sample_pts[j][2],
                    ],
                    0.5,
                );
                (solid_angle_winding(mid, pts, tris.iter().copied()) > 0.5).then_some(d)
            } else if n_dot < -0.95 && t_perp > 1e-3 && t_perp < cfg.min_wall_mm {
                // Parallel opposing planar/wall overlap even when surface triangles are wide.
                let p_hit = sub3(sample_pts[i], scale3(sample_normals[i], t_perp));
                let hit_on_j = face_bvhs
                    .get(&fid_j)
                    .and_then(|bvh_j| bvh_j.point_distance_sq(p_hit))
                    .is_some_and(|closest| closest.distance_sq <= 1e-4);
                let mid = sub3(sample_pts[i], scale3(sample_normals[i], 0.5 * t_perp));
                (hit_on_j && solid_angle_winding(mid, pts, tris.iter().copied()) > 0.5)
                    .then_some(t_perp)
            } else {
                None
            };

            if let Some(measured_t) = measured_opt {
                let fid = sample_faces[i];
                min_wall_per_face
                    .entry(fid)
                    .and_modify(|cur| *cur = cur.min(measured_t))
                    .or_insert(measured_t);
            }
        }
    }

    for (fid, measured) in min_wall_per_face {
        if measured < cfg.min_wall_mm {
            findings.push(DfmFinding {
                kind: DfmFindingKind::ThinWall,
                face: fid,
                measured,
                limit: cfg.min_wall_mm,
                message: format!(
                    "solid wall thickness {measured:.3} mm is below minimum {:.3} mm",
                    cfg.min_wall_mm
                ),
            });
        }
    }

    // 3. Aggregate per-face draft angles and 3-axis tool-access checks.
    let tol_z = 1e-3 * (d_max - d_min).max(1.0);
    let mut draft_per_face: BTreeMap<FaceId, f64> = BTreeMap::new();
    let mut undercut_per_face: BTreeMap<FaceId, f64> = BTreeMap::new();

    for i in 0..m {
        let fid = sample_faces[i];
        let nd = pull_dots[i];
        let p = sample_pts[i];
        let proj = dot3(p, pull_dir);

        // Side/angled walls (not horizontal caps/floors).
        if nd.abs() < 0.985 {
            let draft_deg = nd.abs().clamp(0.0, 1.0).asin().to_degrees();
            if draft_deg + 1e-6 < cfg.min_draft_deg {
                draft_per_face
                    .entry(fid)
                    .and_modify(|cur| *cur = cur.min(draft_deg))
                    .or_insert(draft_deg);
            }
        }

        if !cfg.five_axis {
            let is_bottom_base = nd <= -0.985 && (proj - d_min).abs() <= tol_z;
            if !is_bottom_base
                && (nd < -1e-3
                    || ray_hits_overhang(
                        p,
                        sample_normals[i],
                        fid,
                        pull_dir,
                        pts,
                        tris,
                        tri_faces,
                        &mesh_bvh,
                    ))
            {
                undercut_per_face
                    .entry(fid)
                    .and_modify(|cur| *cur = cur.min(nd))
                    .or_insert(nd);
            }
        }
    }

    for (fid, measured) in draft_per_face {
        findings.push(DfmFinding {
            kind: DfmFindingKind::InsufficientDraft,
            face: fid,
            measured,
            limit: cfg.min_draft_deg,
            message: format!(
                "wall draft angle {measured:.2} deg is below minimum {:.2} deg",
                cfg.min_draft_deg
            ),
        });
    }

    for (fid, measured) in undercut_per_face {
        findings.push(DfmFinding {
            kind: DfmFindingKind::UndercutToolAccess,
            face: fid,
            measured,
            limit: 0.0,
            message: format!(
                "face is inaccessible or shadowed along 3-axis pull direction (cos = {measured:.3})"
            ),
        });
    }

    // 4. Planar recessed pocket depth-to-width check.
    for &fid in &face_ids {
        let Some(face) = model.faces.get(fid) else {
            continue;
        };
        if !matches!(face.surface, Surface::Plane { .. }) {
            continue;
        }
        let n = face.face_normal_at(0.0, 0.0);
        if dot3(n, pull_dir) < 0.9 {
            continue;
        }
        let Some(tris_f) = face_tris.get(&fid) else {
            continue;
        };
        let Some(&first_tri) = tris_f.first() else {
            continue;
        };
        let floor_d = dot3(pts[first_tri[0]], pull_dir);
        let depth = d_max - floor_d;
        if depth <= tol_z {
            continue;
        }

        // Compute planar face bounding width perpendicular to pull_dir.
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for &tri in tris_f {
            for &vi in &tri {
                let v = pts[vi];
                let p = sub3(v, scale3(pull_dir, dot3(v, pull_dir)));
                for d_idx in 0..3 {
                    lo[d_idx] = lo[d_idx].min(p[d_idx]);
                    hi[d_idx] = hi[d_idx].max(p[d_idx]);
                }
            }
        }
        let mut max_span = 0.0_f64;
        let mut min_span = f64::INFINITY;
        for d_idx in 0..3 {
            let s = hi[d_idx] - lo[d_idx];
            if s > 1e-4 {
                max_span = max_span.max(s);
                min_span = min_span.min(s);
            }
        }
        let eff_w = if min_span.is_finite() {
            min_span
        } else {
            max_span
        };
        if eff_w > 1e-4 {
            let ld = depth / eff_w;
            if ld > cfg.max_pocket_ld_ratio {
                findings.push(DfmFinding {
                    kind: DfmFindingKind::DeepPocketLd,
                    face: fid,
                    measured: ld,
                    limit: cfg.max_pocket_ld_ratio,
                    message: format!(
                        "recessed pocket L/D ratio {ld:.2} exceeds limit {:.2}",
                        cfg.max_pocket_ld_ratio
                    ),
                });
            }
        }
    }

    findings.sort_by(|a, b| a.face.cmp(&b.face).then_with(|| a.kind.cmp(&b.kind)));

    Ok(DfmReport {
        passed: findings.is_empty(),
        findings,
        faces_checked,
    })
}

fn validate_dfm_config(cfg: &DfmConfig) -> Result<(), SimError> {
    if !cfg.min_internal_radius_mm.is_finite() || cfg.min_internal_radius_mm <= 0.0 {
        return Err(SimError::InvalidParameter(
            "min_internal_radius_mm must be finite and > 0".to_string(),
        ));
    }
    if !cfg.max_pocket_ld_ratio.is_finite() || cfg.max_pocket_ld_ratio <= 0.0 {
        return Err(SimError::InvalidParameter(
            "max_pocket_ld_ratio must be finite and > 0".to_string(),
        ));
    }
    if !cfg.min_wall_mm.is_finite() || cfg.min_wall_mm <= 0.0 {
        return Err(SimError::InvalidParameter(
            "min_wall_mm must be finite and > 0".to_string(),
        ));
    }
    if !cfg.min_draft_deg.is_finite() || cfg.min_draft_deg < 0.0 || cfg.min_draft_deg >= 90.0 {
        return Err(SimError::InvalidParameter(
            "min_draft_deg must be finite and in [0, 90)".to_string(),
        ));
    }
    if norm3(cfg.pull_direction) <= 1e-12 {
        return Err(SimError::InvalidParameter(
            "pull_direction must have non-zero norm".to_string(),
        ));
    }
    Ok(())
}

fn collect_face_samples(
    face_ids: &[FaceId],
    face_tris: &BTreeMap<FaceId, Vec<[usize; 3]>>,
    pts: &[[f64; 3]],
    max_total: usize,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<FaceId>) {
    struct FaceTriSample {
        centroid: [f64; 3],
        normal: [f64; 3],
        cum_area: f64,
    }
    struct FaceBucket {
        fid: FaceId,
        total_area: f64,
        tris: Vec<FaceTriSample>,
    }

    let mut buckets: Vec<FaceBucket> = Vec::with_capacity(face_ids.len());
    let mut total_area_all = 0.0_f64;
    let mut total_valid_tris = 0usize;

    for &fid in face_ids {
        let Some(tris) = face_tris.get(&fid) else {
            continue;
        };
        let mut face_samples = Vec::with_capacity(tris.len());
        let mut cum_area = 0.0_f64;
        for &tri in tris {
            let p0 = pts[tri[0]];
            let p1 = pts[tri[1]];
            let p2 = pts[tri[2]];
            let n_raw = cross3(sub3(p1, p0), sub3(p2, p0));
            let n_len = norm3(n_raw);
            if n_len <= 1e-15 {
                continue;
            }
            let area = 0.5 * n_len;
            cum_area += area;
            let n = scale3(n_raw, n_len.recip());
            let c = [
                (p0[0] + p1[0] + p2[0]) / 3.0,
                (p0[1] + p1[1] + p2[1]) / 3.0,
                (p0[2] + p1[2] + p2[2]) / 3.0,
            ];
            face_samples.push(FaceTriSample {
                centroid: c,
                normal: n,
                cum_area,
            });
        }
        if !face_samples.is_empty() {
            total_area_all += cum_area;
            total_valid_tris += face_samples.len();
            buckets.push(FaceBucket {
                fid,
                total_area: cum_area,
                tris: face_samples,
            });
        }
    }

    if buckets.is_empty() || max_total == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    let target_total = total_valid_tris.min(max_total);
    let mut quotas = vec![0usize; buckets.len()];
    let mut assigned = 0usize;

    // Guarantee at least one sample per non-empty face when budget allows.
    for (i, q) in quotas.iter_mut().enumerate() {
        if assigned < target_total && !buckets[i].tris.is_empty() {
            *q = 1;
            assigned += 1;
        }
    }

    // Distribute remaining sample budget proportionally to face surface area.
    let remaining = target_total.saturating_sub(assigned);
    if remaining > 0 && total_area_all > 0.0 {
        for (i, bucket) in buckets.iter().enumerate() {
            let cap = bucket.tris.len();
            if quotas[i] >= cap {
                continue;
            }
            let share =
                ((remaining as f64) * (bucket.total_area / total_area_all)).round() as usize;
            let add = share.min(cap - quotas[i]).min(target_total - assigned);
            quotas[i] += add;
            assigned += add;
        }
        // Assign any rounding remainder to faces with spare triangles in deterministic order.
        for (i, bucket) in buckets.iter().enumerate() {
            if assigned >= target_total {
                break;
            }
            let spare = bucket.tris.len().saturating_sub(quotas[i]);
            if spare > 0 {
                let add = spare.min(target_total - assigned);
                quotas[i] += add;
                assigned += add;
            }
        }
    }

    let mut sample_pts = Vec::with_capacity(assigned);
    let mut sample_normals = Vec::with_capacity(assigned);
    let mut sample_faces = Vec::with_capacity(assigned);

    for (bucket, &quota) in buckets.iter().zip(quotas.iter()) {
        if quota == 0 {
            continue;
        }
        if quota >= bucket.tris.len() {
            for s in &bucket.tris {
                sample_pts.push(s.centroid);
                sample_normals.push(s.normal);
                sample_faces.push(bucket.fid);
            }
            continue;
        }
        // Deterministic area-weighted stratified quantile sampling over the face's triangles.
        let mut cursor = 0usize;
        for k in 0..quota {
            let target_a = bucket.total_area * ((k as f64 + 0.5) / (quota as f64));
            while cursor + 1 < bucket.tris.len() && bucket.tris[cursor].cum_area < target_a {
                cursor += 1;
            }
            let s = &bucket.tris[cursor];
            sample_pts.push(s.centroid);
            sample_normals.push(s.normal);
            sample_faces.push(bucket.fid);
            if cursor + 1 < bucket.tris.len() {
                cursor += 1;
            }
        }
    }

    (sample_pts, sample_normals, sample_faces)
}

fn nurbs_grid_min_concave_radius(
    face: &cadr::brep::Face,
    u0: f64,
    u1: f64,
    v0: f64,
    v1: f64,
    nu: usize,
    nv: usize,
) -> Option<f64> {
    let nu = nu.max(5);
    let nv = nv.max(5);
    let mut min_r: Option<f64> = None;
    for iu in 0..nu {
        let su = 0.05 + 0.90 * (iu as f64) / ((nu - 1) as f64);
        let u = u0 + su * (u1 - u0);
        for iv in 0..nv {
            let sv = 0.05 + 0.90 * (iv as f64) / ((nv - 1) as f64);
            let v = v0 + sv * (v1 - v0);
            if let Some(r) = nurbs_min_concave_radius(face, u, v) {
                min_r = Some(min_r.map_or(r, |cur| cur.min(r)));
            }
        }
    }
    min_r
}

fn nurbs_min_concave_radius(face: &cadr::brep::Face, u: f64, v: f64) -> Option<f64> {
    let d = face.surface.derivatives(u, v).ok()?;
    let n_cross = cross3(d.du, d.dv);
    let n_len = norm3(n_cross);
    if !n_len.is_finite() || n_len <= 1e-12 {
        return None;
    }
    let sign = if face.sense { 1.0 } else { -1.0 };
    let n = scale3(n_cross, sign / n_len);

    // Shape operator determinant & trace give principal normal curvatures k1, k2.
    let e_1 = dot3(d.du, d.du);
    let f_1 = dot3(d.du, d.dv);
    let g_1 = dot3(d.dv, d.dv);
    let det1 = e_1 * g_1 - f_1 * f_1;
    if det1 <= 1e-18 {
        return None;
    }

    let l_2 = dot3(d.duu, n);
    let m_2 = dot3(d.duv, n);
    let n_2 = dot3(d.dvv, n);

    let mean_k = 0.5 * (e_1 * n_2 - 2.0 * f_1 * m_2 + g_1 * l_2) / det1;
    let gauss_k = (l_2 * n_2 - m_2 * m_2) / det1;
    let disc = (mean_k * mean_k - gauss_k).max(0.0).sqrt();
    let max_pos_k = (mean_k + disc).max(mean_k - disc);
    if max_pos_k > 1e-6 {
        Some(max_pos_k.recip())
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn ray_hits_overhang(
    origin: [f64; 3],
    origin_normal: [f64; 3],
    origin_face: FaceId,
    dir: [f64; 3],
    pts: &[[f64; 3]],
    tris: &[[usize; 3]],
    tri_faces: &[FaceId],
    bvh: &TriangleBvh,
) -> bool {
    let start = [
        origin[0] + 1e-3 * dir[0] + 1e-3 * origin_normal[0],
        origin[1] + 1e-3 * dir[1] + 1e-3 * origin_normal[1],
        origin[2] + 1e-3 * dir[2] + 1e-3 * origin_normal[2],
    ];
    for hit in bvh.ray_intersect_all(start, dir, 1e-3, f64::INFINITY, 1e-12, 0.0) {
        let ti = hit.triangle_index;
        if tri_faces[ti] == origin_face {
            continue;
        }
        let [i0, i1, i2] = tris[ti];
        let tri_n = cross3(sub3(pts[i1], pts[i0]), sub3(pts[i2], pts[i0]));
        let tri_n_len = norm3(tri_n);
        if tri_n_len > 1e-15 && dot3(tri_n, dir) < -1e-4 * tri_n_len {
            return true;
        }
    }
    false
}

/// Mold tooling visibility and draft classification for a surface mesh triangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MoldFaceZone {
    /// Triangle faces `+pull_dir` with sufficient draft (`draft_deg >= min_draft_deg`) and is not occluded from both pull directions.
    Core,
    /// Triangle faces `-pull_dir` with sufficient draft (`draft_deg <= -min_draft_deg`) and is not occluded from both pull directions.
    Cavity,
    /// Triangle is not occluded from both pull directions, but its draft angle falls below `min_draft_deg`.
    MarginalDraft,
    /// Triangle is occluded along both `+pull_dir` and `-pull_dir`, requiring side actions or lifters.
    Undercut,
}

/// Ordered 3D polyline representing a mold parting-line boundary between core-side and cavity-side faces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartingLineLoop {
    /// Ordered 3D coordinates `[x, y, z]` in millimeters along the parting-line chain.
    pub points_mm: Vec<[f64; 3]>,
    /// `true` when the polyline forms a closed loop (`points_mm.first() == points_mm.last()`).
    pub is_closed: bool,
}

/// Complete two-half mold tooling analysis report for a tessellated solid mesh.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoldToolingReport {
    /// Unit mold pull direction vector `[dx, dy, dz]` (core pull is `+pull_direction`, cavity pull is `-pull_direction`).
    pub pull_direction: [f64; 3],
    /// Minimum required wall draft angle in degrees.
    pub min_draft_deg: f64,
    /// Per-triangle [`MoldFaceZone`] classification matching `mesh.welded_triangles`.
    pub triangle_zones: Vec<MoldFaceZone>,
    /// Total surface area classified as [`MoldFaceZone::Core`] in square millimeters.
    pub core_area_mm2: f64,
    /// Total surface area classified as [`MoldFaceZone::Cavity`] in square millimeters.
    pub cavity_area_mm2: f64,
    /// Total surface area classified as [`MoldFaceZone::MarginalDraft`] in square millimeters.
    pub marginal_draft_area_mm2: f64,
    /// Total surface area classified as [`MoldFaceZone::Undercut`] in square millimeters.
    pub undercut_area_mm2: f64,
    /// Number of triangles classified as [`MoldFaceZone::Undercut`].
    pub undercut_triangle_count: usize,
    /// Deterministically extracted parting-line polylines along sign transitions of `n · pull_direction`.
    pub parting_lines: Vec<PartingLineLoop>,
    /// `true` when the mesh has zero undercut triangles and zero marginal-draft surface area.
    pub tooling_ready: bool,
}

/// Analyzes two-half mold tooling visibility along `±pull_dir`, classifies every triangle into
/// [`MoldFaceZone`], and extracts deterministic [`PartingLineLoop`] polylines.
pub fn analyze_mold_tooling(
    mesh: &TessellatedMesh,
    pull_dir: [f64; 3],
    min_draft_deg: f64,
) -> Result<MoldToolingReport, SimError> {
    if !pull_dir.iter().all(|v| v.is_finite()) {
        return Err(SimError::InvalidParameter(
            "pull_dir components must be finite".to_string(),
        ));
    }
    let pull_len = norm3(pull_dir);
    if !pull_len.is_finite() || pull_len <= 1e-12 {
        return Err(SimError::InvalidParameter(
            "pull_dir must have non-zero norm".to_string(),
        ));
    }
    if !min_draft_deg.is_finite() || !(0.0..90.0).contains(&min_draft_deg) {
        return Err(SimError::InvalidParameter(
            "min_draft_deg must be finite and in [0, 90)".to_string(),
        ));
    }

    let pts = &mesh.welded_positions;
    let tris = &mesh.welded_triangles;
    if pts.is_empty() || tris.is_empty() {
        return Err(SimError::InvalidParameter(
            "mesh must contain at least one vertex and one triangle".to_string(),
        ));
    }
    for (ti, &[i0, i1, i2]) in tris.iter().enumerate() {
        if i0 >= pts.len() || i1 >= pts.len() || i2 >= pts.len() {
            return Err(SimError::InvalidParameter(format!(
                "triangle {ti} references out-of-bounds vertex index (vertices = {})",
                pts.len()
            )));
        }
    }

    let pull = scale3(pull_dir, pull_len.recip());
    let neg_pull = scale3(pull, -1.0);
    let bvh = TriangleBvh::from_mesh(pts, tris);

    const RAY_ORIGIN_EPS: f64 = 1e-5;
    const SELF_HIT_T_MIN: f64 = 1e-4;

    let mut triangle_zones = Vec::with_capacity(tris.len());
    let mut tri_dots = Vec::with_capacity(tris.len());
    let mut core_area_mm2 = 0.0_f64;
    let mut cavity_area_mm2 = 0.0_f64;
    let mut marginal_draft_area_mm2 = 0.0_f64;
    let mut undercut_area_mm2 = 0.0_f64;
    let mut undercut_triangle_count = 0usize;

    for (ti, &[i0, i1, i2]) in tris.iter().enumerate() {
        let p0 = pts[i0];
        let p1 = pts[i1];
        let p2 = pts[i2];
        let n_raw = cross3(sub3(p1, p0), sub3(p2, p0));
        let n_len = norm3(n_raw);
        if !n_len.is_finite() || n_len <= 1e-15 {
            triangle_zones.push(MoldFaceZone::MarginalDraft);
            tri_dots.push(0.0);
            continue;
        }

        let area = 0.5 * n_len;
        let normal = scale3(n_raw, n_len.recip());
        let centroid = [
            (p0[0] + p1[0] + p2[0]) / 3.0,
            (p0[1] + p1[1] + p2[1]) / 3.0,
            (p0[2] + p1[2] + p2[2]) / 3.0,
        ];
        let dot = dot3(normal, pull);
        let draft_deg = dot.clamp(-1.0, 1.0).asin().to_degrees();
        tri_dots.push(dot);

        let origin = add3(centroid, scale3(normal, RAY_ORIGIN_EPS));
        let occluded_pos = bvh
            .ray_intersect_all(origin, pull, SELF_HIT_T_MIN, f64::INFINITY, 1e-12, 0.0)
            .into_iter()
            .any(|hit| hit.triangle_index != ti);
        let occluded_neg = bvh
            .ray_intersect_all(origin, neg_pull, SELF_HIT_T_MIN, f64::INFINITY, 1e-12, 0.0)
            .into_iter()
            .any(|hit| hit.triangle_index != ti);

        let zone = if occluded_pos && occluded_neg {
            MoldFaceZone::Undercut
        } else if draft_deg >= min_draft_deg {
            MoldFaceZone::Core
        } else if draft_deg <= -min_draft_deg {
            MoldFaceZone::Cavity
        } else {
            MoldFaceZone::MarginalDraft
        };

        match zone {
            MoldFaceZone::Core => core_area_mm2 += area,
            MoldFaceZone::Cavity => cavity_area_mm2 += area,
            MoldFaceZone::MarginalDraft => marginal_draft_area_mm2 += area,
            MoldFaceZone::Undercut => {
                undercut_area_mm2 += area;
                undercut_triangle_count += 1;
            }
        }
        triangle_zones.push(zone);
    }

    let parting_lines = extract_parting_lines(pts, tris, &tri_dots);
    let tooling_ready = undercut_triangle_count == 0 && marginal_draft_area_mm2 == 0.0;

    Ok(MoldToolingReport {
        pull_direction: pull,
        min_draft_deg,
        triangle_zones,
        core_area_mm2,
        cavity_area_mm2,
        marginal_draft_area_mm2,
        undercut_area_mm2,
        undercut_triangle_count,
        parting_lines,
        tooling_ready,
    })
}

#[inline]
fn canonical_edge(a: usize, b: usize) -> (usize, usize) {
    if a <= b { (a, b) } else { (b, a) }
}

fn extract_parting_lines(
    pts: &[[f64; 3]],
    tris: &[[usize; 3]],
    tri_dots: &[f64],
) -> Vec<PartingLineLoop> {
    let mut edge_tris: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (ti, &[i0, i1, i2]) in tris.iter().enumerate() {
        for (a, b) in [(i0, i1), (i1, i2), (i2, i0)] {
            if a != b {
                edge_tris.entry(canonical_edge(a, b)).or_default().push(ti);
            }
        }
    }

    let mut remaining: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut adj: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for (edge, incident) in edge_tris {
        if incident.len() < 2 {
            continue;
        }
        let has_core_side = incident.iter().any(|&ti| tri_dots[ti] >= 0.0);
        let has_cavity_side = incident.iter().any(|&ti| tri_dots[ti] < 0.0);
        if has_core_side && has_cavity_side {
            remaining.insert(edge);
            adj.entry(edge.0).or_default().insert(edge.1);
            adj.entry(edge.1).or_default().insert(edge.0);
        }
    }

    let mut loops = Vec::new();

    // 1. Chain open paths starting from degree-1 vertices in deterministic vertex order.
    let all_vertices: Vec<usize> = adj.keys().copied().collect();
    for &start in &all_vertices {
        let rem_deg = adj.get(&start).map_or(0, |nbrs| {
            nbrs.iter()
                .filter(|&&n| remaining.contains(&canonical_edge(start, n)))
                .count()
        });
        if rem_deg != 1 {
            continue;
        }
        let mut verts = vec![start];
        let mut cur = start;
        while let Some(next) = next_unvisited_neighbor(cur, &adj, &remaining) {
            remaining.remove(&canonical_edge(cur, next));
            verts.push(next);
            cur = next;
        }
        if verts.len() >= 2 {
            let is_closed = verts.len() >= 4 && verts.first() == verts.last();
            let points_mm = verts.into_iter().map(|vi| pts[vi]).collect();
            loops.push(PartingLineLoop {
                points_mm,
                is_closed,
            });
        }
    }

    // 2. Chain all remaining cycles and branched segments deterministically.
    while let Some(&(u, v)) = remaining.iter().next() {
        remaining.remove(&(u, v));
        let mut verts = vec![u, v];
        let mut cur = v;
        while let Some(next) = next_unvisited_neighbor(cur, &adj, &remaining) {
            remaining.remove(&canonical_edge(cur, next));
            verts.push(next);
            cur = next;
            if cur == u {
                break;
            }
        }
        // If not closed, extend backward from the start vertex if unvisited edges remain.
        if verts.first() != verts.last() {
            verts.reverse();
            let mut cur_back = verts[verts.len() - 1];
            while let Some(prev) = next_unvisited_neighbor(cur_back, &adj, &remaining) {
                remaining.remove(&canonical_edge(cur_back, prev));
                verts.push(prev);
                cur_back = prev;
                if verts.first() == verts.last() {
                    break;
                }
            }
            verts.reverse();
        }
        let is_closed = verts.len() >= 4 && verts.first() == verts.last();
        let points_mm = verts.into_iter().map(|vi| pts[vi]).collect();
        loops.push(PartingLineLoop {
            points_mm,
            is_closed,
        });
    }

    loops
}

fn next_unvisited_neighbor(
    vertex: usize,
    adj: &BTreeMap<usize, BTreeSet<usize>>,
    remaining: &BTreeSet<(usize, usize)>,
) -> Option<usize> {
    adj.get(&vertex)?
        .iter()
        .copied()
        .find(|&nbr| remaining.contains(&canonical_edge(vertex, nbr)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_mesh(
        welded_positions: Vec<[f64; 3]>,
        welded_triangles: Vec<[usize; 3]>,
    ) -> TessellatedMesh {
        let face_normals = welded_triangles
            .iter()
            .map(|&[i0, i1, i2]| {
                let p0 = welded_positions[i0];
                let p1 = welded_positions[i1];
                let p2 = welded_positions[i2];
                let n = cross3(sub3(p1, p0), sub3(p2, p0));
                let len = norm3(n);
                let unit = if len > 1e-15 {
                    scale3(n, len.recip())
                } else {
                    [0.0, 0.0, 1.0]
                };
                [unit, unit, unit]
            })
            .collect();
        TessellatedMesh {
            welded_positions,
            welded_triangles,
            face_normals,
            triangle_faces: Vec::new(),
            edges: Vec::new(),
            vertices: BTreeMap::new(),
        }
    }

    fn make_drafted_frustum_mesh(half_base: f64, height: f64, draft_deg: f64) -> TessellatedMesh {
        let inset = height * draft_deg.to_radians().tan();
        let half_top = half_base - inset;
        let positions = vec![
            // Bottom ring (z = 0), CCW from +Z
            [-half_base, -half_base, 0.0],
            [half_base, -half_base, 0.0],
            [half_base, half_base, 0.0],
            [-half_base, half_base, 0.0],
            // Top ring (z = height), CCW from +Z
            [-half_top, -half_top, height],
            [half_top, -half_top, height],
            [half_top, half_top, height],
            [-half_top, half_top, height],
        ];
        let triangles = vec![
            // Bottom face (outward normal -Z)
            [0, 2, 1],
            [0, 3, 2],
            // Top face (outward normal +Z)
            [4, 5, 6],
            [4, 6, 7],
            // -Y side wall
            [0, 1, 5],
            [0, 5, 4],
            // +X side wall
            [1, 2, 6],
            [1, 6, 5],
            // +Y side wall
            [2, 3, 7],
            [2, 7, 6],
            // -X side wall
            [3, 0, 4],
            [3, 4, 7],
        ];
        make_test_mesh(positions, triangles)
    }

    fn make_box_with_side_slot_mesh() -> TessellatedMesh {
        // Watertight 20x20x20 mm box with a horizontal through-slot cut into the +X wall:
        // x in [14, 20], z in [6, 14], y in [0, 20].
        let profile_xz: [[f64; 2]; 8] = [
            [0.0, 0.0],
            [20.0, 0.0],
            [20.0, 6.0],
            [14.0, 6.0],
            [14.0, 14.0],
            [20.0, 14.0],
            [20.0, 20.0],
            [0.0, 20.0],
        ];
        let mut positions = Vec::with_capacity(16);
        for &[x, z] in &profile_xz {
            positions.push([x, 0.0, z]);
        }
        for &[x, z] in &profile_xz {
            positions.push([x, 20.0, z]);
        }

        let mut triangles = Vec::new();
        // Perimeter quads (edge 0 is bottom face, edges 2/3/4 are slot floor/back/ceiling).
        for k in 0..8 {
            let kn = (k + 1) % 8;
            let a0 = k;
            let a1 = kn;
            let b0 = k + 8;
            let b1 = kn + 8;
            triangles.push([a0, b0, b1]);
            triangles.push([a0, b1, a1]);
        }

        // Conforming triangulation of the C-shaped end caps (no T-junctions).
        let cap_tris: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 3],
            [0, 3, 4],
            [0, 4, 7],
            [4, 5, 6],
            [4, 6, 7],
        ];
        // Front cap (y = 0, outward normal -Y)
        for &[i0, i1, i2] in &cap_tris {
            triangles.push([i0, i1, i2]);
        }
        // Back cap (y = 20, outward normal +Y)
        for &[i0, i1, i2] in &cap_tris {
            triangles.push([i0 + 8, i2 + 8, i1 + 8]);
        }

        make_test_mesh(positions, triangles)
    }

    #[test]
    fn mold_tooling_detects_side_undercut_without_cavity_false_positives_and_extracts_parting_line()
    -> Result<(), SimError> {
        // 1. Clean 3-degree drafted frustum pulled along +Z.
        let frustum = make_drafted_frustum_mesh(20.0, 20.0, 3.0);
        let frustum_report = analyze_mold_tooling(&frustum, [0.0, 0.0, 1.0], 1.0)?;

        assert_eq!(frustum_report.undercut_triangle_count, 0);
        assert_eq!(frustum_report.undercut_area_mm2, 0.0);
        assert_eq!(frustum_report.marginal_draft_area_mm2, 0.0);
        assert!(frustum_report.core_area_mm2 > 0.0);
        assert!(
            (frustum_report.cavity_area_mm2 - 1600.0).abs() < 1e-6,
            "expected bottom cavity area 1600 mm^2, got {}",
            frustum_report.cavity_area_mm2
        );
        assert!(frustum_report.tooling_ready);
        assert_eq!(frustum_report.parting_lines.len(), 1);
        assert!(frustum_report.parting_lines[0].is_closed);
        assert_eq!(frustum_report.parting_lines[0].points_mm.len(), 5);
        for p in &frustum_report.parting_lines[0].points_mm {
            assert!(p[2].abs() < 1e-9, "parting line must lie on z = 0 base");
        }

        // 2. Box with a horizontal side recess/slot cut into the +X wall.
        let slotted = make_box_with_side_slot_mesh();
        let slotted_report = analyze_mold_tooling(&slotted, [0.0, 0.0, 1.0], 1.0)?;

        assert!(slotted_report.undercut_triangle_count > 0);
        assert_eq!(slotted_report.undercut_triangle_count, 6);
        assert!(
            (slotted_report.undercut_area_mm2 - 400.0).abs() < 1e-6,
            "expected slot undercut area 400 mm^2, got {}",
            slotted_report.undercut_area_mm2
        );
        assert!(!slotted_report.tooling_ready);

        // Bottom cavity face triangles (indices 0 and 1) must be Cavity, never false-positive Undercut.
        assert_eq!(slotted_report.triangle_zones[0], MoldFaceZone::Cavity);
        assert_eq!(slotted_report.triangle_zones[1], MoldFaceZone::Cavity);
        assert!(
            (slotted_report.cavity_area_mm2 - 400.0).abs() < 1e-6,
            "expected bottom cavity area 400 mm^2, got {}",
            slotted_report.cavity_area_mm2
        );
        Ok(())
    }
}
