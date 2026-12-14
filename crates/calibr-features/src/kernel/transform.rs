//! Exact and floating KernelTransform operations and B-Rep solid transformation.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4, TAU};

use cadr::brep::{
    BrepError, BrepModel, CoEdge, Curve, Curve2d, DEFAULT_EXACT_TOL, Edge, EdgeEvolution, EdgeId,
    EdgeSignature, EntityKind, EvolutionHistory, EvolutionKind, Face, FaceEvolution, FaceId,
    FaceSignature, LocalRole, Loop, OriginFeature, PersistentRef, Shell, ShellId, Solid, Surface,
    TopoTag, Vertex, VertexEvolution, VertexId, VertexSignature,
};
use cadr::nurbs::{NurbsCurve, NurbsCurve2d, NurbsSurface};
use cadr::predicates::{ExactPlane, ExactRational};

use crate::error::FeatureError;

use super::helpers::{check_finite3, cross3, dot3, neg3, norm3, normalize3};
use super::solid::{AXIS_DEGEN_TOL, ISO_TOL, KernelSolid, SolidAdjacency};

/// 4x4 row-major affine spatial transform for solid copying, patterns, and mirrors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KernelTransform {
    pub(super) matrix: [[f64; 4]; 4],
}

impl Default for KernelTransform {
    fn default() -> Self {
        Self::identity()
    }
}

impl KernelTransform {
    /// Returns the 4x4 identity transform.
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

    /// Returns a pure translation transform by `delta` (`[dx, dy, dz]`).
    #[inline]
    pub const fn translation(delta: [f64; 3]) -> Self {
        Self {
            matrix: [
                [1.0, 0.0, 0.0, delta[0]],
                [0.0, 1.0, 0.0, delta[1]],
                [0.0, 0.0, 1.0, delta[2]],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Constructs a rigid rotation by `angle` radians around `(origin, axis)`.
    pub fn rotation_axis_angle(
        origin: [f64; 3],
        axis: [f64; 3],
        angle: f64,
    ) -> Result<Self, FeatureError> {
        check_finite3(origin, "rotation origin")?;
        let u = normalize3(axis, "rotation axis")?;
        if !angle.is_finite() {
            return Err(FeatureError::InvalidParameter(format!(
                "rotation angle must be finite, got {angle}"
            )));
        }
        let (s, c) = clean_sin_cos(angle);
        let ic = 1.0 - c;
        let [ux, uy, uz] = u;

        let r00 = snap_unit_component(c + ux * ux * ic);
        let r01 = snap_unit_component(ux * uy * ic - uz * s);
        let r02 = snap_unit_component(ux * uz * ic + uy * s);

        let r10 = snap_unit_component(uy * ux * ic + uz * s);
        let r11 = snap_unit_component(c + uy * uy * ic);
        let r12 = snap_unit_component(uy * uz * ic - ux * s);

        let r20 = snap_unit_component(uz * ux * ic - uy * s);
        let r21 = snap_unit_component(uz * uy * ic + ux * s);
        let r22 = snap_unit_component(c + uz * uz * ic);

        let tx =
            snap_zero_component(origin[0] - (r00 * origin[0] + r01 * origin[1] + r02 * origin[2]));
        let ty =
            snap_zero_component(origin[1] - (r10 * origin[0] + r11 * origin[1] + r12 * origin[2]));
        let tz =
            snap_zero_component(origin[2] - (r20 * origin[0] + r21 * origin[1] + r22 * origin[2]));

        Ok(Self {
            matrix: [
                [r00, r01, r02, tx],
                [r10, r11, r12, ty],
                [r20, r21, r22, tz],
                [0.0, 0.0, 0.0, 1.0],
            ],
        })
    }

    /// Constructs a Householder reflection across the plane through `origin` with `normal`.
    pub fn mirror_plane(origin: [f64; 3], normal: [f64; 3]) -> Result<Self, FeatureError> {
        check_finite3(origin, "mirror plane origin")?;
        let n = normalize3(normal, "mirror plane normal")?;
        let [nx, ny, nz] = n;
        let d = dot3(n, origin);

        let m00 = snap_unit_component(1.0 - 2.0 * nx * nx);
        let m01 = snap_unit_component(-2.0 * nx * ny);
        let m02 = snap_unit_component(-2.0 * nx * nz);

        let m10 = snap_unit_component(-2.0 * ny * nx);
        let m11 = snap_unit_component(1.0 - 2.0 * ny * ny);
        let m12 = snap_unit_component(-2.0 * ny * nz);

        let m20 = snap_unit_component(-2.0 * nz * nx);
        let m21 = snap_unit_component(-2.0 * nz * ny);
        let m22 = snap_unit_component(1.0 - 2.0 * nz * nz);

        Ok(Self {
            matrix: [
                [m00, m01, m02, snap_zero_component(2.0 * d * nx)],
                [m10, m11, m12, snap_zero_component(2.0 * d * ny)],
                [m20, m21, m22, snap_zero_component(2.0 * d * nz)],
                [0.0, 0.0, 0.0, 1.0],
            ],
        })
    }

    /// Wraps an explicit 4x4 row-major affine matrix (with bottom row `[0, 0, 0, 1]`).
    pub fn from_matrix(matrix: [[f64; 4]; 4]) -> Result<Self, FeatureError> {
        for row in &matrix {
            for &v in row {
                if !v.is_finite() {
                    return Err(FeatureError::InvalidParameter(
                        "transform matrix contains non-finite value".to_string(),
                    ));
                }
            }
        }
        Ok(Self { matrix })
    }

    /// Returns the underlying 4x4 row-major matrix.
    #[inline]
    pub const fn matrix(&self) -> &[[f64; 4]; 4] {
        &self.matrix
    }

    /// Composes `self` after `rhs` (`x -> self(rhs(x))`).
    pub fn compose(&self, rhs: &Self) -> Self {
        let mut out = [[0.0_f64; 4]; 4];
        for (i, out_row) in out.iter_mut().enumerate() {
            for (j, cell) in out_row.iter_mut().enumerate() {
                *cell = self.matrix[i][0] * rhs.matrix[0][j]
                    + self.matrix[i][1] * rhs.matrix[1][j]
                    + self.matrix[i][2] * rhs.matrix[2][j]
                    + self.matrix[i][3] * rhs.matrix[3][j];
            }
        }
        Self { matrix: out }
    }

    /// Returns the determinant of the upper-left 3x3 linear submatrix.
    pub fn determinant(&self) -> f64 {
        let m = &self.matrix;
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }

    /// Transforms a 3D point `p` (`A * p + t`).
    #[inline]
    pub fn apply_point(&self, p: [f64; 3]) -> [f64; 3] {
        let m = &self.matrix;
        [
            m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
            m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
            m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
        ]
    }

    /// Transforms a 3D free vector `v` (`A * v`).
    #[inline]
    pub fn apply_vector(&self, v: [f64; 3]) -> [f64; 3] {
        let m = &self.matrix;
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    }

    /// Transforms and normalizes a surface normal vector via `(A^{-T}) * n`.
    pub fn apply_normal(&self, n: [f64; 3]) -> [f64; 3] {
        let m = &self.matrix;
        let det = self.determinant();
        if det.abs() <= AXIS_DEGEN_TOL {
            return [0.0, 0.0, 0.0];
        }
        // Cofactor matrix of upper-left 3x3 A divided by det equals A^{-T}.
        let c00 = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / det;
        let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]) / det;
        let c02 = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / det;

        let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]) / det;
        let c11 = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / det;
        let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]) / det;

        let c20 = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / det;
        let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]) / det;
        let c22 = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / det;

        let raw = [
            c00 * n[0] + c01 * n[1] + c02 * n[2],
            c10 * n[0] + c11 * n[1] + c12 * n[2],
            c20 * n[0] + c21 * n[1] + c22 * n[2],
        ];
        let len = norm3(raw);
        if len > AXIS_DEGEN_TOL && len.is_finite() {
            [raw[0] / len, raw[1] / len, raw[2] / len]
        } else {
            [0.0, 0.0, 0.0]
        }
    }

    fn isotropic_scale(&self) -> Result<f64, FeatureError> {
        let c0 = [self.matrix[0][0], self.matrix[1][0], self.matrix[2][0]];
        let c1 = [self.matrix[0][1], self.matrix[1][1], self.matrix[2][1]];
        let c2 = [self.matrix[0][2], self.matrix[1][2], self.matrix[2][2]];
        let s0 = norm3(c0);
        let s1 = norm3(c1);
        let s2 = norm3(c2);
        if s0 <= AXIS_DEGEN_TOL || !s0.is_finite() || !s1.is_finite() || !s2.is_finite() {
            return Err(FeatureError::InvalidParameter(
                "singular or non-finite transform matrix".to_string(),
            ));
        }
        let max_s = s0.max(s1).max(s2);
        if (s0 - s1).abs() > ISO_TOL * max_s || (s0 - s2).abs() > ISO_TOL * max_s {
            return Err(FeatureError::InvalidParameter(
                "non-uniform scaling cannot preserve analytic B-Rep surfaces".to_string(),
            ));
        }
        let d01 = dot3(c0, c1) / (s0 * s1);
        let d02 = dot3(c0, c2) / (s0 * s2);
        let d12 = dot3(c1, c2) / (s1 * s2);
        if d01.abs() > ISO_TOL || d02.abs() > ISO_TOL || d12.abs() > ISO_TOL {
            return Err(FeatureError::InvalidParameter(
                "sheared affine transform cannot preserve analytic B-Rep surfaces".to_string(),
            ));
        }
        let s = (s0 + s1 + s2) / 3.0;
        Ok(if (s - 1.0).abs() <= 1e-12 { 1.0 } else { s })
    }
}

fn clean_sin_cos(angle: f64) -> (f64, f64) {
    let o_f = (angle / FRAC_PI_4).round();
    if (angle - o_f * FRAC_PI_4).abs() <= 1e-12 {
        return match (o_f as i64).rem_euclid(8) {
            0 => (0.0, 1.0),
            1 => (FRAC_1_SQRT_2, FRAC_1_SQRT_2),
            2 => (1.0, 0.0),
            3 => (FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
            4 => (0.0, -1.0),
            5 => (-FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
            6 => (-1.0, 0.0),
            _ => (-FRAC_1_SQRT_2, FRAC_1_SQRT_2),
        };
    }

    let wrapped = angle.rem_euclid(TAU);
    let q = (wrapped / FRAC_PI_2).floor() as i64;
    let local = (wrapped - (q as f64) * FRAC_PI_2).clamp(0.0, FRAC_PI_2);
    let (s0, c0) = local.sin_cos();
    match q.rem_euclid(4) {
        0 => (s0, c0),
        1 => (c0, -s0),
        2 => (-s0, -c0),
        _ => (-c0, s0),
    }
}

#[inline]
fn snap_zero_component(x: f64) -> f64 {
    if x.abs() <= 1e-13 { 0.0 } else { x }
}

#[inline]
fn snap_unit_component(x: f64) -> f64 {
    if x.abs() <= 1e-13 {
        0.0
    } else if (x - 1.0).abs() <= 1e-13 {
        1.0
    } else if (x + 1.0).abs() <= 1e-13 {
        -1.0
    } else {
        x
    }
}

/// Exact rational representation of a 3D affine transform for vertex/plane preservation.
struct ExactAffine {
    a: [[ExactRational; 3]; 3],
    t: [ExactRational; 3],
    a_inv_t: [[ExactRational; 3]; 3],
}

impl ExactAffine {
    fn from_transform(xform: &KernelTransform) -> Result<Self, FeatureError> {
        let m = xform.matrix();
        let a = [
            [
                ExactRational::from_f64(m[0][0]).map_err(BrepError::from)?,
                ExactRational::from_f64(m[0][1]).map_err(BrepError::from)?,
                ExactRational::from_f64(m[0][2]).map_err(BrepError::from)?,
            ],
            [
                ExactRational::from_f64(m[1][0]).map_err(BrepError::from)?,
                ExactRational::from_f64(m[1][1]).map_err(BrepError::from)?,
                ExactRational::from_f64(m[1][2]).map_err(BrepError::from)?,
            ],
            [
                ExactRational::from_f64(m[2][0]).map_err(BrepError::from)?,
                ExactRational::from_f64(m[2][1]).map_err(BrepError::from)?,
                ExactRational::from_f64(m[2][2]).map_err(BrepError::from)?,
            ],
        ];
        let t = [
            ExactRational::from_f64(m[0][3]).map_err(BrepError::from)?,
            ExactRational::from_f64(m[1][3]).map_err(BrepError::from)?,
            ExactRational::from_f64(m[2][3]).map_err(BrepError::from)?,
        ];

        let c00 = &(&a[1][1] * &a[2][2]) - &(&a[1][2] * &a[2][1]);
        let c01 = -(&(&a[1][0] * &a[2][2]) - &(&a[1][2] * &a[2][0]));
        let c02 = &(&a[1][0] * &a[2][1]) - &(&a[1][1] * &a[2][0]);
        let det = &(&(&a[0][0] * &c00) + &(&a[0][1] * &c01)) + &(&a[0][2] * &c02);
        if det.is_zero() {
            return Err(FeatureError::InvalidParameter(
                "transform matrix has zero exact determinant".to_string(),
            ));
        }

        let c10 = -(&(&a[0][1] * &a[2][2]) - &(&a[0][2] * &a[2][1]));
        let c11 = &(&a[0][0] * &a[2][2]) - &(&a[0][2] * &a[2][0]);
        let c12 = -(&(&a[0][0] * &a[2][1]) - &(&a[0][1] * &a[2][0]));

        let c20 = &(&a[0][1] * &a[1][2]) - &(&a[0][2] * &a[1][1]);
        let c21 = -(&(&a[0][0] * &a[1][2]) - &(&a[0][2] * &a[1][0]));
        let c22 = &(&a[0][0] * &a[1][1]) - &(&a[0][1] * &a[1][0]);

        let a_inv_t = [
            [
                c00.checked_div(&det).map_err(BrepError::from)?,
                c01.checked_div(&det).map_err(BrepError::from)?,
                c02.checked_div(&det).map_err(BrepError::from)?,
            ],
            [
                c10.checked_div(&det).map_err(BrepError::from)?,
                c11.checked_div(&det).map_err(BrepError::from)?,
                c12.checked_div(&det).map_err(BrepError::from)?,
            ],
            [
                c20.checked_div(&det).map_err(BrepError::from)?,
                c21.checked_div(&det).map_err(BrepError::from)?,
                c22.checked_div(&det).map_err(BrepError::from)?,
            ],
        ];

        Ok(Self { a, t, a_inv_t })
    }

    fn apply_point(&self, p: &[ExactRational; 3]) -> [ExactRational; 3] {
        [
            &(&(&self.a[0][0] * &p[0]) + &(&self.a[0][1] * &p[1]))
                + &(&(&self.a[0][2] * &p[2]) + &self.t[0]),
            &(&(&self.a[1][0] * &p[0]) + &(&self.a[1][1] * &p[1]))
                + &(&(&self.a[1][2] * &p[2]) + &self.t[1]),
            &(&(&self.a[2][0] * &p[0]) + &(&self.a[2][1] * &p[1]))
                + &(&(&self.a[2][2] * &p[2]) + &self.t[2]),
        ]
    }

    fn apply_plane(&self, plane: &ExactPlane, align_normal: [f64; 3]) -> ExactPlane {
        let mut normal = [
            &(&(&self.a_inv_t[0][0] * &plane.normal[0])
                + &(&self.a_inv_t[0][1] * &plane.normal[1]))
                + &(&self.a_inv_t[0][2] * &plane.normal[2]),
            &(&(&self.a_inv_t[1][0] * &plane.normal[0])
                + &(&self.a_inv_t[1][1] * &plane.normal[1]))
                + &(&self.a_inv_t[1][2] * &plane.normal[2]),
            &(&(&self.a_inv_t[2][0] * &plane.normal[0])
                + &(&self.a_inv_t[2][1] * &plane.normal[1]))
                + &(&self.a_inv_t[2][2] * &plane.normal[2]),
        ];
        let shift =
            &(&(&normal[0] * &self.t[0]) + &(&normal[1] * &self.t[1])) + &(&normal[2] * &self.t[2]);
        let mut d = &plane.d - &shift;

        let n_f64 = [
            normal[0].to_f64_nearest(),
            normal[1].to_f64_nearest(),
            normal[2].to_f64_nearest(),
        ];
        if dot3(n_f64, align_normal) < 0.0 {
            normal = [-&normal[0], -&normal[1], -&normal[2]];
            d = -d;
        }
        ExactPlane { normal, d }
    }
}

/// Deep-copies all entities reachable from `src.solid` into a fresh [`BrepModel`], applying
/// `xform`, preserving/recomputing exact rational planes, flipping planar/NURBS `Face.sense`
/// and reversing loops on negative-determinant mirrors, emitting [`EvolutionHistory`] with
/// [`PersistentRef`] provenance, and validating manifold/Euler invariants.
pub fn transform_solid(
    src: &KernelSolid,
    xform: &KernelTransform,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let old_solid = src
        .model
        .solids
        .get(src.solid)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing solid {:?}", src.solid)))?;

    let scale = xform.isotropic_scale()?;
    let det = xform.determinant();
    if !det.is_finite() || det.abs() <= AXIS_DEGEN_TOL {
        return Err(FeatureError::InvalidParameter(
            "transform determinant must be finite and non-zero".to_string(),
        ));
    }
    let is_mirror = det < 0.0;
    let exact_xform = ExactAffine::from_transform(xform)?;

    let old_shells: Vec<ShellId> = std::iter::once(old_solid.outer_shell)
        .chain(old_solid.inner_shells.iter().copied())
        .collect();
    let old_faces = src.face_ids();
    let old_edges = src.edge_ids();
    let old_verts = src.vertex_ids();

    if old_faces.is_empty() || old_edges.is_empty() || old_verts.is_empty() {
        return Err(FeatureError::NonManifold(
            "cannot transform empty solid".to_string(),
        ));
    }

    let mut dst = BrepModel::new();
    let mut v_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();
    let mut e_map: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();
    let mut f_map: BTreeMap<FaceId, FaceId> = BTreeMap::new();
    let mut sh_map: BTreeMap<ShellId, ShellId> = BTreeMap::new();

    for old_vid in old_verts {
        let old_v = src
            .model
            .vertices
            .get(old_vid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {old_vid:?}")))?;
        let new_pt = xform.apply_point(old_v.point);
        check_finite3(new_pt, "transformed vertex")?;
        let new_exact = old_v.exact.as_ref().map(|ex| exact_xform.apply_point(ex));
        let new_vid = dst.vertices.insert(Vertex {
            point: new_pt,
            exact: new_exact,
        });
        let tol = src.model.vertex_tolerance(old_vid);
        if tol > DEFAULT_EXACT_TOL {
            dst.set_vertex_tolerance(new_vid, tol * scale)?;
        }
        v_map.insert(old_vid, new_vid);
    }

    for old_eid in old_edges {
        let old_e = src
            .model
            .edges
            .get(old_eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {old_eid:?}")))?;
        let new_start = *v_map
            .get(&old_e.start)
            .ok_or_else(|| BrepError::InvalidEntityId("missing mapped start vertex".to_string()))?;
        let new_end = *v_map
            .get(&old_e.end)
            .ok_or_else(|| BrepError::InvalidEntityId("missing mapped end vertex".to_string()))?;
        let (new_curve, new_t_range) =
            transform_curve(&old_e.curve, old_e.t_range, xform, scale, is_mirror)?;
        let new_eid = dst.edges.insert(Edge {
            start: new_start,
            end: new_end,
            curve: new_curve,
            t_range: new_t_range,
            radial_head: None,
        });
        let tol = src.model.edge_tolerance(old_eid);
        if tol > DEFAULT_EXACT_TOL {
            dst.set_edge_tolerance(new_eid, tol * scale)?;
        }
        e_map.insert(old_eid, new_eid);
    }

    let new_solid = dst.solids.insert(Solid {
        outer_shell: old_solid.outer_shell,
        inner_shells: Vec::new(),
    });
    for &old_sh_id in &old_shells {
        let new_sh_id = dst.shells.insert(Shell {
            solid: new_solid,
            faces: Vec::new(),
        });
        sh_map.insert(old_sh_id, new_sh_id);
    }
    let new_outer_sh = *sh_map
        .get(&old_solid.outer_shell)
        .ok_or_else(|| BrepError::InvalidEntityId("missing mapped outer shell".to_string()))?;
    let mut new_inner_shs = Vec::with_capacity(old_solid.inner_shells.len());
    for &old_in in &old_solid.inner_shells {
        let mapped = *sh_map
            .get(&old_in)
            .ok_or_else(|| BrepError::InvalidEntityId("missing mapped inner shell".to_string()))?;
        new_inner_shs.push(mapped);
    }
    if let Some(sol) = dst.solids.get_mut(new_solid) {
        sol.outer_shell = new_outer_sh;
        sol.inner_shells = new_inner_shs;
    }

    for &old_sh_id in &old_shells {
        let old_sh =
            src.model.shells.get(old_sh_id).ok_or_else(|| {
                BrepError::InvalidEntityId(format!("missing shell {old_sh_id:?}"))
            })?;
        let new_sh_id = *sh_map
            .get(&old_sh_id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing mapped shell".to_string()))?;
        let mut new_sh_faces = Vec::with_capacity(old_sh.faces.len());

        for &old_fid in &old_sh.faces {
            let old_face =
                src.model.faces.get(old_fid).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing face {old_fid:?}"))
                })?;

            let (new_surf, new_sense, negate_pcurve_u) =
                transform_surface(&old_face.surface, old_face.sense, xform, scale, is_mirror)?;

            let new_exact_plane = match (&new_surf, &old_face.exact_plane) {
                (Surface::Plane { normal, .. }, Some(ep)) => {
                    Some(exact_xform.apply_plane(ep, *normal))
                }
                _ => None,
            };

            let new_fid = dst.faces.insert(Face {
                shell: new_sh_id,
                surface: new_surf,
                exact_plane: new_exact_plane,
                outer_loop: old_face.outer_loop,
                inner_loops: Vec::new(),
                sense: new_sense,
            });

            let loop_ctx = LoopTransformCtx {
                edge_map: &e_map,
                is_mirror,
                is_plane: matches!(old_face.surface, Surface::Plane { .. }),
                negate_pcurve_u,
                scale,
            };
            let new_outer_lid = copy_transformed_loop(
                &src.model,
                &mut dst,
                old_face.outer_loop,
                new_fid,
                true,
                &loop_ctx,
            )?;
            let mut new_inner_lids = Vec::with_capacity(old_face.inner_loops.len());
            for &old_in_lid in &old_face.inner_loops {
                new_inner_lids.push(copy_transformed_loop(
                    &src.model, &mut dst, old_in_lid, new_fid, false, &loop_ctx,
                )?);
            }
            if let Some(f) = dst.faces.get_mut(new_fid) {
                f.outer_loop = new_outer_lid;
                f.inner_loops = new_inner_lids;
            }
            let f_tol = src.model.face_tolerance(old_fid);
            if f_tol > DEFAULT_EXACT_TOL {
                dst.set_face_tolerance(new_fid, f_tol * scale)?;
            }
            f_map.insert(old_fid, new_fid);
            new_sh_faces.push(new_fid);
        }

        if let Some(sh) = dst.shells.get_mut(new_sh_id) {
            sh.faces = new_sh_faces;
        }
    }

    let out = KernelSolid::new(dst, new_solid)?;
    out.validate()?;
    let hist = build_transform_history(src, &out, &f_map, &e_map, &v_map, origin)?;
    Ok((out, hist))
}

struct LoopTransformCtx<'a> {
    edge_map: &'a BTreeMap<EdgeId, EdgeId>,
    is_mirror: bool,
    is_plane: bool,
    negate_pcurve_u: bool,
    scale: f64,
}

struct TransformedCoEdgeSpec {
    edge: EdgeId,
    sense: bool,
    pcurve: Option<Curve2d>,
}

fn copy_transformed_loop(
    src_model: &BrepModel,
    dst_model: &mut BrepModel,
    old_lid: cadr::brep::LoopId,
    new_fid: FaceId,
    is_outer: bool,
    ctx: &LoopTransformCtx<'_>,
) -> Result<cadr::brep::LoopId, FeatureError> {
    let old_ces = src_model.loop_coedges(old_lid)?;
    let Some(&placeholder_ce) = old_ces.first() else {
        return Err(FeatureError::NonManifold(format!(
            "cannot transform empty loop {old_lid:?}"
        )));
    };

    let mut specs = Vec::with_capacity(old_ces.len());
    for old_ce_id in old_ces {
        let old_ce = src_model
            .coedges
            .get(old_ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {old_ce_id:?}")))?;
        let old_edge = src_model
            .edges
            .get(old_ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", old_ce.edge)))?;
        let new_eid = *ctx
            .edge_map
            .get(&old_ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId("missing mapped edge".to_string()))?;
        let new_sense = if ctx.is_mirror {
            !old_ce.sense
        } else {
            old_ce.sense
        };
        let is_line_3d = matches!(old_edge.curve, Curve::Line { .. });
        let drop_synthetic_planar_nurbs = ctx.is_mirror
            && ctx.is_plane
            && matches!(old_edge.curve, Curve::Line { .. } | Curve::Circle { .. })
            && matches!(old_ce.pcurve, Some(Curve2d::Nurbs(_)));
        let new_pcurve = if drop_synthetic_planar_nurbs {
            None
        } else {
            match &old_ce.pcurve {
                Some(pc) => Some(transform_pcurve(
                    pc,
                    old_edge.t_range,
                    ctx.negate_pcurve_u,
                    if is_line_3d { ctx.scale } else { 1.0 },
                )?),
                None => None,
            }
        };
        specs.push(TransformedCoEdgeSpec {
            edge: new_eid,
            sense: new_sense,
            pcurve: new_pcurve,
        });
    }

    if ctx.is_mirror {
        specs.reverse();
    }

    let mut inserted = Vec::with_capacity(specs.len());
    for spec in specs {
        let ce_id = dst_model.coedges.insert(CoEdge {
            edge: spec.edge,
            face_loop: old_lid,
            sense: spec.sense,
            pcurve: spec.pcurve,
            next: placeholder_ce,
            prev: placeholder_ce,
            radial_next: placeholder_ce,
            radial_prev: placeholder_ce,
        });
        if let Some(ce) = dst_model.coedges.get_mut(ce_id) {
            ce.radial_next = ce_id;
            ce.radial_prev = ce_id;
        }
        inserted.push((spec.edge, ce_id));
    }

    let new_lid = dst_model.loops.insert(Loop {
        face: new_fid,
        coedge: inserted[0].1,
        is_outer,
    });

    let n = inserted.len();
    for i in 0..n {
        let (new_eid, cur) = inserted[i];
        let next = inserted[(i + 1) % n].1;
        let prev = inserted[(i + n - 1) % n].1;
        if let Some(ce) = dst_model.coedges.get_mut(cur) {
            ce.face_loop = new_lid;
            ce.next = next;
            ce.prev = prev;
        }
        dst_model.link_radial(new_eid, cur)?;
    }

    Ok(new_lid)
}

fn transform_curve(
    curve: &Curve,
    t_range: (f64, f64),
    xform: &KernelTransform,
    scale: f64,
    is_mirror: bool,
) -> Result<(Curve, (f64, f64)), FeatureError> {
    match curve {
        Curve::Line { origin, dir } => {
            let new_origin = xform.apply_point(*origin);
            let new_dir = xform.apply_vector(*dir);
            let c = Curve::line(new_origin, new_dir)?;
            let new_range = (t_range.0 * scale, t_range.1 * scale);
            Ok((c, new_range))
        }
        Curve::Circle {
            center,
            axis,
            ref_dir,
            radius,
        } => {
            let new_center = xform.apply_point(*center);
            let new_ref = xform.apply_vector(*ref_dir);
            let raw_axis = xform.apply_vector(*axis);
            let new_axis = if is_mirror { neg3(raw_axis) } else { raw_axis };
            let c = Curve::circle(new_center, new_axis, Some(new_ref), *radius * scale)?;
            Ok((c, t_range))
        }
        Curve::Ellipse {
            center,
            axis,
            major_dir,
            major_radius,
            minor_radius,
        } => {
            let new_center = xform.apply_point(*center);
            let new_major = xform.apply_vector(*major_dir);
            let raw_axis = xform.apply_vector(*axis);
            let new_axis = if is_mirror { neg3(raw_axis) } else { raw_axis };
            let c = Curve::ellipse(
                new_center,
                new_axis,
                new_major,
                *major_radius * scale,
                *minor_radius * scale,
            )?;
            Ok((c, t_range))
        }
        Curve::Nurbs(nc) => {
            let new_ctrl: Vec<[f64; 4]> = nc
                .control_points()
                .iter()
                .map(|&[wx, wy, wz, w]| {
                    let p = xform.apply_point([wx / w, wy / w, wz / w]);
                    [p[0] * w, p[1] * w, p[2] * w, w]
                })
                .collect();
            let c = NurbsCurve::new(nc.degree(), nc.knots().to_vec(), new_ctrl)
                .map_err(BrepError::from)?;
            Ok((Curve::Nurbs(c), t_range))
        }
    }
}

fn transform_surface(
    surface: &Surface,
    old_sense: bool,
    xform: &KernelTransform,
    scale: f64,
    is_mirror: bool,
) -> Result<(Surface, bool, bool), FeatureError> {
    match surface {
        Surface::Plane {
            origin,
            u_axis,
            v_axis,
            ..
        } => {
            let new_origin = xform.apply_point(*origin);
            let new_u = normalize3(xform.apply_vector(*u_axis), "transformed plane u_axis")?;
            let raw_v = normalize3(xform.apply_vector(*v_axis), "transformed plane v_axis")?;
            let new_n = normalize3(cross3(new_u, raw_v), "transformed plane normal")?;
            let new_v = normalize3(cross3(new_n, new_u), "transformed plane v_axis")?;
            let surf = Surface::Plane {
                origin: new_origin,
                normal: new_n,
                u_axis: new_u,
                v_axis: new_v,
            };
            let new_sense = if is_mirror { !old_sense } else { old_sense };
            Ok((surf, new_sense, false))
        }
        Surface::Cylinder {
            origin,
            axis,
            ref_dir,
            radius,
        } => {
            let surf = Surface::cylinder(
                xform.apply_point(*origin),
                xform.apply_vector(*axis),
                Some(xform.apply_vector(*ref_dir)),
                *radius * scale,
            )?;
            Ok((surf, old_sense, is_mirror))
        }
        Surface::Cone {
            apex,
            axis,
            ref_dir,
            half_angle,
        } => {
            let surf = Surface::cone(
                xform.apply_point(*apex),
                xform.apply_vector(*axis),
                Some(xform.apply_vector(*ref_dir)),
                *half_angle,
            )?;
            Ok((surf, old_sense, is_mirror))
        }
        Surface::Sphere {
            center,
            axis,
            ref_dir,
            radius,
        } => {
            let surf = Surface::sphere(
                xform.apply_point(*center),
                xform.apply_vector(*axis),
                Some(xform.apply_vector(*ref_dir)),
                *radius * scale,
            )?;
            Ok((surf, old_sense, is_mirror))
        }
        Surface::Torus {
            center,
            axis,
            ref_dir,
            major_radius,
            minor_radius,
        } => {
            let surf = Surface::torus(
                xform.apply_point(*center),
                xform.apply_vector(*axis),
                Some(xform.apply_vector(*ref_dir)),
                *major_radius * scale,
                *minor_radius * scale,
            )?;
            Ok((surf, old_sense, is_mirror))
        }
        Surface::Nurbs(ns) => {
            let new_ctrl: Vec<[f64; 4]> = ns
                .control_points()
                .iter()
                .map(|&[wx, wy, wz, w]| {
                    let p = xform.apply_point([wx / w, wy / w, wz / w]);
                    [p[0] * w, p[1] * w, p[2] * w, w]
                })
                .collect();
            let new_ns = NurbsSurface::new(
                ns.degree_u(),
                ns.degree_v(),
                ns.knots_u().to_vec(),
                ns.knots_v().to_vec(),
                ns.num_u(),
                ns.num_v(),
                new_ctrl,
            )
            .map_err(BrepError::from)?;
            let new_sense = if is_mirror { !old_sense } else { old_sense };
            Ok((Surface::Nurbs(new_ns), new_sense, false))
        }
    }
}

fn transform_pcurve(
    pc: &Curve2d,
    t_range: (f64, f64),
    negate_u: bool,
    t_scale: f64,
) -> Result<Curve2d, FeatureError> {
    let inv_t = 1.0 / t_scale;
    match pc {
        Curve2d::Line { origin, dir } => {
            let new_origin = if negate_u {
                [-origin[0], origin[1]]
            } else {
                *origin
            };
            let raw_dir = if negate_u { [-dir[0], dir[1]] } else { *dir };
            Ok(Curve2d::line(
                new_origin,
                [raw_dir[0] * inv_t, raw_dir[1] * inv_t],
            )?)
        }
        Curve2d::Circle { center, radius } => {
            if !negate_u {
                return Ok(Curve2d::circle(*center, *radius)?);
            }
            let (t0, t1) = t_range;
            let span = t1 - t0;
            if !span.is_finite() || span <= 0.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "invalid 2D circle pcurve t_range {t_range:?}"
                )));
            }
            let narcs = (span / FRAC_PI_2).ceil().max(1.0) as usize;
            let dtheta = -span / (narcs as f64);
            let start_ang = std::f64::consts::PI - t0;
            let wm = (0.5 * dtheta).cos();
            let c_mir = [-center[0], center[1]];

            let mut knots = Vec::with_capacity(2 * narcs + 4);
            knots.extend([t0, t0, t0]);
            for i in 1..narcs {
                let u = t0 + span * ((i as f64) / (narcs as f64));
                knots.push(u);
                knots.push(u);
            }
            knots.extend([t1, t1, t1]);

            let mut ctrl = Vec::with_capacity(2 * narcs + 1);
            for i in 0..=narcs {
                let theta = start_ang + (i as f64) * dtheta;
                let (s, c) = theta.sin_cos();
                ctrl.push([c_mir[0] + radius * c, c_mir[1] + radius * s, 1.0]);
                if i < narcs {
                    let tm = start_ang + ((i as f64) + 0.5) * dtheta;
                    let (sm, cm) = tm.sin_cos();
                    ctrl.push([wm * c_mir[0] + radius * cm, wm * c_mir[1] + radius * sm, wm]);
                }
            }
            let nc2 = NurbsCurve2d::new(2, knots, ctrl).map_err(BrepError::from)?;
            Ok(Curve2d::Nurbs(nc2))
        }
        Curve2d::Nurbs(nc) => {
            let new_knots: Vec<f64> = if (t_scale - 1.0).abs() <= 1e-12 {
                nc.knots().to_vec()
            } else {
                nc.knots().iter().map(|&k| k * t_scale).collect()
            };
            let new_ctrl: Vec<[f64; 3]> = nc
                .control_points()
                .iter()
                .map(|&[wu, wv, w]| if negate_u { [-wu, wv, w] } else { [wu, wv, w] })
                .collect();
            let nc2 =
                NurbsCurve2d::new(nc.degree(), new_knots, new_ctrl).map_err(BrepError::from)?;
            Ok(Curve2d::Nurbs(nc2))
        }
    }
}

pub(super) fn collect_adjacency(solid: &KernelSolid) -> Result<SolidAdjacency, FeatureError> {
    let mut face_adj: BTreeMap<FaceId, BTreeSet<FaceId>> = BTreeMap::new();
    let mut edge_faces: BTreeMap<EdgeId, BTreeSet<FaceId>> = BTreeMap::new();
    let mut vertex_edges: BTreeMap<VertexId, BTreeSet<EdgeId>> = BTreeMap::new();
    let mut vertex_faces: BTreeMap<VertexId, BTreeSet<FaceId>> = BTreeMap::new();

    for fid in solid.face_ids() {
        let face = solid
            .model
            .faces
            .get(fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
        for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
            for ce_id in solid.model.loop_coedges(lid)? {
                let ce = solid.model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                edge_faces.entry(ce.edge).or_default().insert(fid);
                let edge = solid.model.edges.get(ce.edge).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge))
                })?;
                for vid in [edge.start, edge.end] {
                    vertex_edges.entry(vid).or_default().insert(ce.edge);
                    vertex_faces.entry(vid).or_default().insert(fid);
                }
            }
        }
    }

    for fids in edge_faces.values() {
        for &fa in fids {
            for &fb in fids {
                if fa != fb {
                    face_adj.entry(fa).or_default().insert(fb);
                }
            }
        }
    }

    Ok(SolidAdjacency {
        face_adj,
        edge_faces,
        vertex_edges,
        vertex_faces,
    })
}

pub(super) fn is_orthogonal_plane_cylinder(s1: &Surface, s2: &Surface) -> bool {
    match (s1, s2) {
        (Surface::Plane { normal, .. }, Surface::Cylinder { axis, .. })
        | (Surface::Cylinder { axis, .. }, Surface::Plane { normal, .. }) => {
            dot3(*normal, *axis).abs() > 1.0 - 1e-8
        }
        _ => false,
    }
}

pub(super) fn prune_partial_blend_vertices(
    pp_candidates: &mut BTreeSet<EdgeId>,
    pp_endpoints: &BTreeMap<EdgeId, (VertexId, VertexId)>,
    adj: &SolidAdjacency,
) {
    loop {
        let mut bad_verts: BTreeSet<VertexId> = BTreeSet::new();
        let mut vert_selected_deg: BTreeMap<VertexId, usize> = BTreeMap::new();
        for (&vid, v_edges) in &adj.vertex_edges {
            let k = v_edges.iter().filter(|e| pp_candidates.contains(e)).count();
            vert_selected_deg.insert(vid, k);
            if k > 1 && k < v_edges.len() {
                bad_verts.insert(vid);
            }
        }
        if bad_verts.is_empty() {
            break;
        }

        // Deterministically pick one edge to drop: prefer edges whose BOTH endpoints are
        // partial-blend violations (preserving intact `k == valence` corners), then edges whose
        // other endpoint has `k <= 1`, breaking ties by `EdgeId`.
        let mut drop_choice: Option<(u8, EdgeId)> = None;
        for &eid in pp_candidates.iter() {
            let Some(&(va, vb)) = pp_endpoints.get(&eid) else {
                continue;
            };
            let a_bad = bad_verts.contains(&va);
            let b_bad = bad_verts.contains(&vb);
            if !a_bad && !b_bad {
                continue;
            }
            let priority = if a_bad && b_bad {
                0_u8
            } else {
                let other_v = if a_bad { vb } else { va };
                let other_k = vert_selected_deg.get(&other_v).copied().unwrap_or(0);
                if other_k <= 1 { 1_u8 } else { 2_u8 }
            };
            if drop_choice.is_none_or(|(best_p, best_e)| (priority, eid) < (best_p, best_e)) {
                drop_choice = Some((priority, eid));
            }
        }
        if let Some((_, drop_eid)) = drop_choice {
            pp_candidates.remove(&drop_eid);
        } else {
            break;
        }
    }
}

pub(super) fn build_transform_history(
    src: &KernelSolid,
    dst: &KernelSolid,
    f_map: &BTreeMap<FaceId, FaceId>,
    e_map: &BTreeMap<EdgeId, EdgeId>,
    v_map: &BTreeMap<VertexId, VertexId>,
    origin: OriginFeature,
) -> Result<EvolutionHistory, FeatureError> {
    let mut hist = EvolutionHistory::new();
    let adj = collect_adjacency(dst)?;

    let mut new_face_refs: BTreeMap<FaceId, PersistentRef> = BTreeMap::new();
    for (idx, (&old_fid, &new_fid)) in f_map.iter().enumerate() {
        let idx_u32 = u32::try_from(idx)
            .map_err(|_| FeatureError::InvalidParameter("face count overflows u32".to_string()))?;
        let pref =
            PersistentRef::root(origin, EntityKind::Face, LocalRole::Body { index: idx_u32 });
        new_face_refs.insert(new_fid, pref);
        let old_sig = FaceSignature::from_model(&src.model, old_fid)?;
        let new_sig = FaceSignature::from_model(&dst.model, new_fid)?;
        let tag = TopoTag::from_face(0, old_fid);
        hist.push_face(FaceEvolution {
            source: tag,
            kind: EvolutionKind::Modified,
            results: vec![new_fid],
            signature: Some(old_sig),
        });
        hist.record_face_signature(new_fid, new_sig);
        hist.record_face_source_ref(tag, pref);
        hist.record_face_result_ref(new_fid, pref);
    }

    for &new_fid in f_map.values() {
        if let Some(nbs) = adj.face_adj.get(&new_fid) {
            let adj_refs: BTreeSet<PersistentRef> = nbs
                .iter()
                .filter_map(|nb| new_face_refs.get(nb).copied())
                .collect();
            if !adj_refs.is_empty() {
                hist.record_face_adjacency(new_fid, adj_refs);
            }
        }
    }

    let mut new_edge_refs: BTreeMap<EdgeId, PersistentRef> = BTreeMap::new();
    for (idx, (&old_eid, &new_eid)) in e_map.iter().enumerate() {
        let idx_u32 = u32::try_from(idx)
            .map_err(|_| FeatureError::InvalidParameter("edge count overflows u32".to_string()))?;
        let pref =
            PersistentRef::root(origin, EntityKind::Edge, LocalRole::Body { index: idx_u32 });
        new_edge_refs.insert(new_eid, pref);
        let old_sig = EdgeSignature::from_model(&src.model, 0, old_eid)?;
        let mut new_sig = EdgeSignature::from_model(&dst.model, 0, new_eid)?;
        let adj_refs: BTreeSet<PersistentRef> = adj
            .edge_faces
            .get(&new_eid)
            .into_iter()
            .flat_map(|s| s.iter())
            .filter_map(|fid| new_face_refs.get(fid).copied())
            .collect();
        new_sig.adjacent_face_refs = adj_refs.clone();
        new_sig.canonicalize();
        let tag = TopoTag::from_edge(0, old_eid);
        hist.push_edge(EdgeEvolution {
            source: tag,
            kind: EvolutionKind::Modified,
            results: vec![new_eid],
            signature: Some(old_sig),
        });
        hist.record_edge_signature(new_eid, new_sig);
        hist.record_edge_source_ref(tag, pref);
        hist.record_edge_result_ref(new_eid, pref);
        if !adj_refs.is_empty() {
            hist.record_edge_adjacency(new_eid, adj_refs);
        }
    }

    for (idx, (&old_vid, &new_vid)) in v_map.iter().enumerate() {
        let idx_u32 = u32::try_from(idx).map_err(|_| {
            FeatureError::InvalidParameter("vertex count overflows u32".to_string())
        })?;
        let pref = PersistentRef::root(
            origin,
            EntityKind::Vertex,
            LocalRole::Body { index: idx_u32 },
        );
        let old_sig = VertexSignature::from_model(&src.model, 0, old_vid)?;
        let mut new_sig = VertexSignature::from_model(&dst.model, 0, new_vid)?;
        let inc_e: BTreeSet<PersistentRef> = adj
            .vertex_edges
            .get(&new_vid)
            .into_iter()
            .flat_map(|s| s.iter())
            .filter_map(|eid| new_edge_refs.get(eid).copied())
            .collect();
        let inc_f: BTreeSet<PersistentRef> = adj
            .vertex_faces
            .get(&new_vid)
            .into_iter()
            .flat_map(|s| s.iter())
            .filter_map(|fid| new_face_refs.get(fid).copied())
            .collect();
        new_sig.incident_edge_refs = inc_e.clone();
        new_sig.incident_face_refs = inc_f.clone();
        let tag = TopoTag::from_vertex(0, old_vid);
        hist.push_vertex(VertexEvolution {
            source: tag,
            kind: EvolutionKind::Modified,
            results: vec![new_vid],
            signature: Some(old_sig),
        });
        hist.record_vertex_signature(new_vid, new_sig);
        hist.record_vertex_source_ref(tag, pref);
        hist.record_vertex_result_ref(new_vid, pref);
        let adj_refs: BTreeSet<PersistentRef> = inc_e.into_iter().chain(inc_f).collect();
        if !adj_refs.is_empty() {
            hist.record_vertex_adjacency(new_vid, adj_refs);
        }
    }

    Ok(hist)
}
