//! Extrude, revolve, analytical primitives, text3d, holes, drafted extrude, and profile helpers.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_PI_4, PI, TAU};

use cadr::brep::{
    BooleanOp, BrepModel, EvolutionHistory, ExtrudeConfig, HoleKind, HoleSpec, OriginFeature,
    Profile2d, ProfileLoop2d, ProfileSegment2d, RevolveConfig, TessellationLod, TriangleBvh,
    extrude_profile, hole_feature, make_cone, make_sphere, make_torus, revolve_profile,
};
use calibr_model::BodyId;

use crate::error::FeatureError;
use crate::spec::{
    ConeSpec, DraftSpec, FarSideSeatSpec, NurbsSectionSpec, PrismSpec, SphereSpec, Text3dSpec,
    TorusSpec, WedgeSpec,
};

use super::booleans::{kernel_boolean, kernel_draft};
use super::helpers::{
    HistoryRoleKind, add3, check_finite3, cross3, dot3, enrich_step_history, neg3, norm3,
    normalize3, orthonormal_basis_from_normal, scale3, sub3,
};
use super::solid::KernelSolid;
use super::transform::{KernelTransform, transform_solid};

/// Extrudes a closed 2D [`Profile2d`] into a validated [`KernelSolid`] and [`EvolutionHistory`].
pub fn kernel_extrude(
    profile: &Profile2d,
    config: ExtrudeConfig,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mut model = BrepModel::new();
    let (solid, hist) = extrude_profile(&mut model, profile, config)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
}

/// Revolves a coplanar 2D [`Profile2d`] into a validated [`KernelSolid`] and [`EvolutionHistory`].
pub fn kernel_revolve(
    profile: &Profile2d,
    config: RevolveConfig,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mut model = BrepModel::new();
    let (solid, hist) = revolve_profile(&mut model, profile, config)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
}

fn align_z_axis_to(
    axis: [f64; 3],
    target_origin: [f64; 3],
) -> Result<KernelTransform, FeatureError> {
    check_finite3(target_origin, "primitive origin")?;
    let a = normalize3(axis, "primitive axis")?;
    let rot = if a[0].abs() <= 1e-12 && a[1].abs() <= 1e-12 {
        if a[2] >= 0.0 {
            KernelTransform::identity()
        } else {
            KernelTransform::rotation_axis_angle(
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                std::f64::consts::PI,
            )?
        }
    } else {
        let rot_axis = cross3([0.0, 0.0, 1.0], a);
        let angle = a[2].clamp(-1.0, 1.0).acos();
        KernelTransform::rotation_axis_angle([0.0, 0.0, 0.0], rot_axis, angle)?
    };
    Ok(KernelTransform::translation(target_origin).compose(&rot))
}

fn is_identity_transform(xform: &KernelTransform) -> bool {
    let m = xform.matrix();
    let id = KernelTransform::identity();
    let im = id.matrix();
    for i in 0..4 {
        for j in 0..4 {
            if (m[i][j] - im[i][j]).abs() > 1e-12 {
                return false;
            }
        }
    }
    true
}

fn finalize_primitive_solid(
    base: KernelSolid,
    xform: &KernelTransform,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let (ks, mut hist) = if is_identity_transform(xform) {
        (base, EvolutionHistory::new())
    } else {
        transform_solid(&base, xform, origin)?
    };
    enrich_step_history(
        None,
        None,
        &ks,
        origin,
        HistoryRoleKind::Primitive,
        &mut hist,
    )?;
    ks.validate()?;
    Ok((ks, hist))
}

/// Constructs a validated analytic sphere solid from `spec`.
pub fn kernel_sphere(
    spec: &SphereSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    check_finite3(spec.center, "sphere center")?;
    if !spec.radius.is_finite() || spec.radius <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "sphere radius must be finite and positive, got {}",
            spec.radius
        )));
    }
    let (model, solid) = make_sphere(spec.radius)?;
    let base = KernelSolid::new(model, solid)?;
    let xform = KernelTransform::translation(spec.center);
    finalize_primitive_solid(base, &xform, origin)
}

/// Constructs a validated analytic cone or circular frustum solid from `spec`.
pub fn kernel_cone(
    spec: &ConeSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    check_finite3(spec.base_center, "cone base_center")?;
    let axis_hat = normalize3(spec.axis, "cone axis")?;
    if !spec.height.is_finite()
        || spec.height <= 0.0
        || !spec.bottom_radius.is_finite()
        || !spec.top_radius.is_finite()
        || spec.bottom_radius < 0.0
        || spec.top_radius < 0.0
        || (spec.bottom_radius <= 0.0 && spec.top_radius <= 0.0)
    {
        return Err(FeatureError::InvalidParameter(format!(
            "invalid cone parameters: bottom_radius={}, top_radius={}, height={}",
            spec.bottom_radius, spec.top_radius, spec.height
        )));
    }

    if spec.top_radius <= 1e-12 {
        let (model, solid) = make_cone(spec.bottom_radius, spec.height)?;
        let base = KernelSolid::new(model, solid)?;
        let xform = align_z_axis_to(axis_hat, spec.base_center)?;
        finalize_primitive_solid(base, &xform, origin)
    } else if spec.bottom_radius <= 1e-12 {
        let (model, solid) = make_cone(spec.top_radius, spec.height)?;
        let base = KernelSolid::new(model, solid)?;
        let top_center = [
            spec.base_center[0] + spec.height * axis_hat[0],
            spec.base_center[1] + spec.height * axis_hat[1],
            spec.base_center[2] + spec.height * axis_hat[2],
        ];
        let xform = align_z_axis_to(neg3(axis_hat), top_center)?;
        finalize_primitive_solid(base, &xform, origin)
    } else if (spec.bottom_radius - spec.top_radius).abs() <= 1e-12 {
        let (u_axis, v_axis) = orthonormal_basis_from_normal(axis_hat)?;
        let loop_outer = ProfileLoop2d::from_segments(vec![ProfileSegment2d::Circle {
            center: [0.0, 0.0],
            radius: spec.bottom_radius,
            ccw: true,
        }])?;
        let profile = Profile2d::new(spec.base_center, u_axis, v_axis, loop_outer, Vec::new())?;
        kernel_extrude(&profile, ExtrudeConfig::new(spec.height, false, origin))
    } else {
        let loop_outer = ProfileLoop2d::from_segments(vec![
            ProfileSegment2d::Line {
                start: [0.0, 0.0],
                end: [spec.bottom_radius, 0.0],
            },
            ProfileSegment2d::Line {
                start: [spec.bottom_radius, 0.0],
                end: [spec.top_radius, spec.height],
            },
            ProfileSegment2d::Line {
                start: [spec.top_radius, spec.height],
                end: [0.0, spec.height],
            },
            ProfileSegment2d::Line {
                start: [0.0, spec.height],
                end: [0.0, 0.0],
            },
        ])?;
        let profile = Profile2d::new(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            loop_outer,
            Vec::new(),
        )?;
        let (base, rev_hist) = kernel_revolve(
            &profile,
            RevolveConfig::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], TAU, origin),
        )?;
        let xform = align_z_axis_to(axis_hat, spec.base_center)?;
        if is_identity_transform(&xform) {
            Ok((base, rev_hist))
        } else {
            finalize_primitive_solid(base, &xform, origin)
        }
    }
}

/// Constructs a validated analytic torus solid from `spec`.
pub fn kernel_torus(
    spec: &TorusSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    check_finite3(spec.center, "torus center")?;
    let axis_hat = normalize3(spec.axis, "torus axis")?;
    if !spec.major_radius.is_finite()
        || !spec.minor_radius.is_finite()
        || spec.minor_radius <= 0.0
        || spec.major_radius <= spec.minor_radius
    {
        return Err(FeatureError::InvalidParameter(format!(
            "torus requires 0 < minor_radius < major_radius, got R={}, r={}",
            spec.major_radius, spec.minor_radius
        )));
    }
    let (model, solid) = make_torus(spec.major_radius, spec.minor_radius)?;
    let base = KernelSolid::new(model, solid)?;
    let xform = align_z_axis_to(axis_hat, spec.center)?;
    finalize_primitive_solid(base, &xform, origin)
}

/// Constructs a validated right-triangular wedge solid from `spec`.
pub fn kernel_wedge(
    spec: &WedgeSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    check_finite3(spec.origin, "wedge origin")?;
    if !spec.size_x.is_finite()
        || !spec.size_y.is_finite()
        || !spec.size_z.is_finite()
        || spec.size_x <= 0.0
        || spec.size_y <= 0.0
        || spec.size_z <= 0.0
    {
        return Err(FeatureError::InvalidParameter(format!(
            "wedge requires finite positive extents, got ({}, {}, {})",
            spec.size_x, spec.size_y, spec.size_z
        )));
    }
    // Plane with u = +Z, v = +X gives normal u x v = +Y; extrude along +Y by size_y.
    let loop_outer = ProfileLoop2d::from_segments(vec![
        ProfileSegment2d::Line {
            start: [0.0, 0.0],
            end: [spec.size_z, 0.0],
        },
        ProfileSegment2d::Line {
            start: [spec.size_z, 0.0],
            end: [0.0, spec.size_x],
        },
        ProfileSegment2d::Line {
            start: [0.0, spec.size_x],
            end: [0.0, 0.0],
        },
    ])?;
    let profile = Profile2d::new(
        spec.origin,
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        loop_outer,
        Vec::new(),
    )?;
    kernel_extrude(&profile, ExtrudeConfig::new(spec.size_y, false, origin))
}

/// Constructs a validated regular polygonal prism solid from `spec`.
pub fn kernel_prism(
    spec: &PrismSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    check_finite3(spec.center, "prism center")?;
    if spec.sides < 3
        || !spec.radius.is_finite()
        || spec.radius <= 0.0
        || !spec.height.is_finite()
        || spec.height <= 0.0
    {
        return Err(FeatureError::InvalidParameter(format!(
            "prism requires sides >= 3, radius > 0, height > 0, got sides={}, radius={}, height={}",
            spec.sides, spec.radius, spec.height
        )));
    }
    let mut pts = Vec::with_capacity(spec.sides);
    for idx in 0..spec.sides {
        let theta = TAU * (idx as f64) / (spec.sides as f64);
        pts.push([spec.radius * theta.cos(), spec.radius * theta.sin()]);
    }
    let mut segs = Vec::with_capacity(spec.sides);
    for idx in 0..spec.sides {
        segs.push(ProfileSegment2d::Line {
            start: pts[idx],
            end: pts[(idx + 1) % spec.sides],
        });
    }
    let loop_outer = ProfileLoop2d::from_segments(segs)?;
    let profile = Profile2d::new(
        spec.center,
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        loop_outer,
        Vec::new(),
    )?;
    kernel_extrude(&profile, ExtrudeConfig::new(spec.height, false, origin))
}

/// Computes the exact analytical volume in `mm^3` for [`Text3dSpec`] with `text`, `height_mm`,
/// and `depth_mm`.
pub fn text3d_analytical_volume(
    text: &str,
    height_mm: f64,
    depth_mm: f64,
) -> Result<f64, FeatureError> {
    if !height_mm.is_finite() || height_mm <= 0.0 || !depth_mm.is_finite() || depth_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "text3d requires finite positive height_mm ({height_mm}) and depth_mm ({depth_mm})"
        )));
    }
    let (cells, cell_size) = build_text3d_grid(text, height_mm)?;
    Ok((cells.len() as f64) * cell_size * cell_size * depth_mm)
}

/// Constructs a validated 3D extruded geometric block-letter solid from `spec`.
pub fn kernel_text3d(
    spec: &Text3dSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    check_finite3(spec.origin, "text3d origin")?;
    if !spec.height_mm.is_finite()
        || spec.height_mm <= 0.0
        || !spec.depth_mm.is_finite()
        || spec.depth_mm <= 0.0
    {
        return Err(FeatureError::InvalidParameter(format!(
            "text3d requires finite positive height_mm ({}) and depth_mm ({})",
            spec.height_mm, spec.depth_mm
        )));
    }
    let (cells, cell_size) = build_text3d_grid(&spec.text, spec.height_mm)?;
    let (outer, holes) = extract_grid_profile_loops(&cells, cell_size)?;
    let profile = Profile2d::new(spec.origin, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], outer, holes)?;
    kernel_extrude(&profile, ExtrudeConfig::new(spec.depth_mm, false, origin))
}

fn build_text3d_grid(
    text: &str,
    height_mm: f64,
) -> Result<(BTreeSet<(i32, i32)>, f64), FeatureError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(FeatureError::InvalidParameter(
            "text3d string must contain at least one non-whitespace character".to_string(),
        ));
    }

    let chars: Vec<char> = trimmed.chars().collect();
    let non_space_count = chars.iter().filter(|c| !c.is_whitespace()).count();
    if non_space_count == 0 {
        return Err(FeatureError::InvalidParameter(
            "text3d string must contain at least one non-whitespace character".to_string(),
        ));
    }

    let add_baseline = non_space_count > 1;
    let total_rows = if add_baseline { 8.0 } else { 7.0 };
    let y_offset: i32 = if add_baseline { 1 } else { 0 };
    let cell_size = height_mm / total_rows;

    let mut cells: BTreeSet<(i32, i32)> = BTreeSet::new();
    let mut cursor_x: i32 = 0;

    for (idx, ch) in chars.iter().copied().enumerate() {
        if ch.is_whitespace() {
            cursor_x += 3;
            continue;
        }
        let bitmap = block_glyph_5x7(ch)?;
        for (row_idx, row_str) in bitmap.iter().enumerate() {
            let gy = (6 - row_idx as i32) + y_offset;
            for (col_idx, b) in row_str.bytes().enumerate() {
                if b == b'#' {
                    cells.insert((cursor_x + col_idx as i32, gy));
                }
            }
        }
        cursor_x += 5;
        if idx + 1 < chars.len() && !chars[idx + 1].is_whitespace() {
            cursor_x += 1;
        }
    }

    if add_baseline {
        for gx in 0..cursor_x {
            cells.insert((gx, 0));
        }
    }

    Ok((cells, cell_size))
}

fn block_glyph_5x7(ch: char) -> Result<[&'static str; 7], FeatureError> {
    // Strictly 4-connected 5x7 orthogonal block glyphs (zero diagonal-only pinch vertices)
    // with bottom-row contact so multi-character strings connect cleanly to row 0.
    let upper = ch.to_ascii_uppercase();
    let glyph = match upper {
        'A' => [
            "#####", "#...#", "#...#", "#####", "#...#", "#...#", "#...#",
        ],
        'B' => [
            "####.", "#..##", "#..##", "####.", "#..##", "#..##", "####.",
        ],
        'C' => [
            "#####", "#....", "#....", "#....", "#....", "#....", "#####",
        ],
        'D' => [
            "####.", "#..##", "#...#", "#...#", "#...#", "#..##", "####.",
        ],
        'E' => [
            "#####", "#....", "#....", "####.", "#....", "#....", "#####",
        ],
        'F' => [
            "#####", "#....", "#....", "####.", "#....", "#....", "#....",
        ],
        'G' => [
            "#####", "#....", "#....", "#.###", "#...#", "#...#", "#####",
        ],
        'H' => [
            "#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#",
        ],
        'I' => [
            "#####", "..#..", "..#..", "..#..", "..#..", "..#..", "#####",
        ],
        'J' => [
            "#####", "...#.", "...#.", "...#.", "#..#.", "#..#.", "####.",
        ],
        'K' => [
            "#..##", "#..#.", "####.", "###..", "####.", "#..#.", "#..##",
        ],
        'L' => [
            "#....", "#....", "#....", "#....", "#....", "#....", "#####",
        ],
        'M' => [
            "##.##", "#####", "#.#.#", "#.#.#", "#...#", "#...#", "#...#",
        ],
        'N' => [
            "##..#", "###.#", "#####", "#.###", "#..##", "#...#", "#...#",
        ],
        'O' => [
            "#####", "#...#", "#...#", "#...#", "#...#", "#...#", "#####",
        ],
        'P' => [
            "#####", "#...#", "#...#", "#####", "#....", "#....", "#....",
        ],
        'Q' => [
            "#####", "#...#", "#...#", "#...#", "#..##", "#..##", "#####",
        ],
        'R' => [
            "#####", "#...#", "#...#", "#####", "###..", "####.", "#..##",
        ],
        'S' => [
            "#####", "#....", "#....", "#####", "....#", "....#", "#####",
        ],
        'T' => [
            "#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#..",
        ],
        'U' => [
            "#...#", "#...#", "#...#", "#...#", "#...#", "#...#", "#####",
        ],
        'V' => [
            "#...#", "#...#", "#...#", "##.##", ".###.", ".###.", "..#..",
        ],
        'W' => [
            "#...#", "#...#", "#...#", "#.#.#", "#.#.#", "#####", "##.##",
        ],
        'X' => [
            "##.##", ".###.", "..#..", ".###.", "##.##", "#...#", "#...#",
        ],
        'Y' => [
            "#...#", "#...#", "##.##", ".###.", "..#..", "..#..", "..#..",
        ],
        'Z' => [
            "#####", "...##", "..###", ".###.", "###..", "##...", "#####",
        ],
        '0' => [
            "#####", "#...#", "#...#", "#...#", "#...#", "#...#", "#####",
        ],
        '1' => [
            ".##..", "..#..", "..#..", "..#..", "..#..", "..#..", "#####",
        ],
        '2' => [
            "#####", "....#", "....#", "#####", "#....", "#....", "#####",
        ],
        '3' => [
            "#####", "....#", "....#", "#####", "....#", "....#", "#####",
        ],
        '4' => [
            "#...#", "#...#", "#...#", "#####", "....#", "....#", "....#",
        ],
        '5' => [
            "#####", "#....", "#....", "#####", "....#", "....#", "#####",
        ],
        '6' => [
            "#####", "#....", "#....", "#####", "#...#", "#...#", "#####",
        ],
        '7' => [
            "#####", "....#", "....#", "...##", "...#.", "...#.", "...#.",
        ],
        '8' => [
            "#####", "#...#", "#...#", "#####", "#...#", "#...#", "#####",
        ],
        '9' => [
            "#####", "#...#", "#...#", "#####", "....#", "....#", "#####",
        ],
        '_' => [
            ".....", ".....", ".....", ".....", ".....", ".....", "#####",
        ],
        '.' => [
            ".....", ".....", ".....", ".....", ".....", ".##..", ".##..",
        ],
        '!' => [
            "..#..", "..#..", "..#..", "..#..", "..#..", "..#..", "..#..",
        ],
        other => {
            return Err(FeatureError::InvalidParameter(format!(
                "unsupported text3d glyph `{other}` (supported: A-Z, 0-9, space, `_`, `.`, `!`)"
            )));
        }
    };
    Ok(glyph)
}

fn extract_grid_profile_loops(
    cells: &BTreeSet<(i32, i32)>,
    cell_size: f64,
) -> Result<(ProfileLoop2d, Vec<ProfileLoop2d>), FeatureError> {
    let mut next_edge: BTreeMap<(i32, i32), (i32, i32)> = BTreeMap::new();
    for &(x, y) in cells {
        let edges = [
            ((x, y - 1), (x, y), (x + 1, y)),
            ((x + 1, y), (x + 1, y), (x + 1, y + 1)),
            ((x, y + 1), (x + 1, y + 1), (x, y + 1)),
            ((x - 1, y), (x, y + 1), (x, y)),
        ];
        for (neighbor, start, end) in edges {
            if !cells.contains(&neighbor) && next_edge.insert(start, end).is_some() {
                return Err(FeatureError::NonManifold(format!(
                    "non-manifold pinch vertex at grid point {start:?} in text3d profile"
                )));
            }
        }
    }

    let mut visited: BTreeSet<(i32, i32)> = BTreeSet::new();
    let mut outer_loop: Option<ProfileLoop2d> = None;
    let mut hole_loops: Vec<ProfileLoop2d> = Vec::new();

    for &start in next_edge.keys() {
        if visited.contains(&start) {
            continue;
        }
        let mut raw_pts: Vec<(i32, i32)> = Vec::new();
        let mut cur = start;
        loop {
            if !visited.insert(cur) {
                return Err(FeatureError::NonManifold(
                    "self-intersecting boundary loop in text3d profile".to_string(),
                ));
            }
            raw_pts.push(cur);
            cur = *next_edge.get(&cur).ok_or_else(|| {
                FeatureError::NonManifold("open boundary loop in text3d profile".to_string())
            })?;
            if cur == start {
                break;
            }
        }

        // Collapse collinear intermediate vertices.
        let n = raw_pts.len();
        let mut corners: Vec<(i32, i32)> = Vec::with_capacity(n);
        for i in 0..n {
            let prev = raw_pts[(i + n - 1) % n];
            let curr = raw_pts[i];
            let next = raw_pts[(i + 1) % n];
            let d1 = (curr.0 - prev.0, curr.1 - prev.1);
            let d2 = (next.0 - curr.0, next.1 - curr.1);
            if d1.0 * d2.1 - d1.1 * d2.0 != 0 {
                corners.push(curr);
            }
        }
        if corners.len() < 3 {
            return Err(FeatureError::NonManifold(
                "degenerate boundary loop in text3d profile".to_string(),
            ));
        }

        let mut signed_area2: i64 = 0;
        for i in 0..corners.len() {
            let a = corners[i];
            let b = corners[(i + 1) % corners.len()];
            signed_area2 += i64::from(a.0) * i64::from(b.1) - i64::from(b.0) * i64::from(a.1);
        }

        let mut segs = Vec::with_capacity(corners.len());
        for i in 0..corners.len() {
            let a = corners[i];
            let b = corners[(i + 1) % corners.len()];
            segs.push(ProfileSegment2d::Line {
                start: [f64::from(a.0) * cell_size, f64::from(a.1) * cell_size],
                end: [f64::from(b.0) * cell_size, f64::from(b.1) * cell_size],
            });
        }
        let ploop = ProfileLoop2d::from_segments(segs)?;
        if signed_area2 > 0 {
            if outer_loop.is_some() {
                return Err(FeatureError::NonManifold(
                    "disconnected outer loops in text3d profile".to_string(),
                ));
            }
            outer_loop = Some(ploop);
        } else {
            hole_loops.push(ploop);
        }
    }

    let outer = outer_loop.ok_or_else(|| {
        FeatureError::NonManifold("missing outer boundary loop in text3d profile".to_string())
    })?;
    Ok((outer, hole_loops))
}

/// Cuts a simple, drilled, counterbored, or countersunk hole defined by `spec` into `target`.
pub fn kernel_hole(
    target: &KernelSolid,
    spec: HoleSpec,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let (model, solid, hist) = hole_feature(&target.model, target.solid, spec)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
}

fn hole_axial_bounds(
    target: &KernelSolid,
    entry_point: [f64; 3],
    d_unit: [f64; 3],
    outer_diam: f64,
    csink_overhang_cap: Option<f64>,
) -> Result<(f64, f64), FeatureError> {
    let (bmin, bmax) = target.bounding_box()?;
    let mut proj_min = f64::INFINITY;
    let mut proj_max = f64::NEG_INFINITY;
    for ix in [bmin[0], bmax[0]] {
        for iy in [bmin[1], bmax[1]] {
            for iz in [bmin[2], bmax[2]] {
                let s = dot3(sub3([ix, iy, iz], entry_point), d_unit);
                proj_min = proj_min.min(s);
                proj_max = proj_max.max(s);
            }
        }
    }
    if !proj_max.is_finite() || proj_max <= 1e-6 {
        return Err(FeatureError::InvalidParameter(
            "hole direction does not enter target solid bounding box".to_string(),
        ));
    }
    let span = (proj_max - proj_min).max(outer_diam).max(1.0);
    let overhang = csink_overhang_cap.unwrap_or_else(|| (0.15 * span).clamp(0.05, 1.0));
    let exit_margin = (0.25 * span).clamp(0.1, 2.0);
    Ok((overhang, proj_max + exit_margin))
}

/// Builds the standalone revolved analytic cutter solid for a [`HoleSpec`] against `target`.
pub(crate) fn build_hole_cutter_solid(
    target: &KernelSolid,
    spec: HoleSpec,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    target.validate()?;
    check_finite3(spec.entry_point, "hole entry_point")?;
    let d_unit = normalize3(spec.direction, "hole direction")?;

    let (outer_diam, csink_overhang_cap) = match spec.kind {
        HoleKind::Simple {
            diameter,
            depth,
            tip_angle,
        } => {
            if !diameter.is_finite() || diameter <= 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "hole diameter must be finite and positive, got {diameter}"
                )));
            }
            if let Some(d) = depth
                && (!d.is_finite() || d <= 1e-6)
            {
                return Err(FeatureError::InvalidParameter(format!(
                    "hole depth must be finite and positive, got {d}"
                )));
            }
            if let Some(alpha) = tip_angle {
                if depth.is_none() {
                    return Err(FeatureError::InvalidParameter(
                        "through-hole cannot specify tip_angle".to_string(),
                    ));
                }
                if !alpha.is_finite() || alpha <= 1e-6 || alpha >= PI - 1e-6 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "hole tip_angle must be finite in (0, PI), got {alpha}"
                    )));
                }
            }
            (diameter, None)
        }
        HoleKind::Counterbore {
            diameter,
            depth,
            cbore_diameter,
            cbore_depth,
        } => {
            if !diameter.is_finite()
                || diameter <= 1e-6
                || !cbore_diameter.is_finite()
                || cbore_diameter <= diameter + 1e-6
            {
                return Err(FeatureError::InvalidParameter(format!(
                    "counterbore diameter ({cbore_diameter}) must exceed bore diameter ({diameter})"
                )));
            }
            if !cbore_depth.is_finite() || cbore_depth <= 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "counterbore depth must be finite and positive, got {cbore_depth}"
                )));
            }
            if let Some(d) = depth
                && (!d.is_finite() || d <= cbore_depth + 1e-6)
            {
                return Err(FeatureError::InvalidParameter(format!(
                    "counterbore total depth ({d}) must exceed cbore_depth ({cbore_depth})"
                )));
            }
            (cbore_diameter, None)
        }
        HoleKind::Countersink {
            diameter,
            depth,
            csink_diameter,
            csink_angle,
        } => {
            if !diameter.is_finite()
                || diameter <= 1e-6
                || !csink_diameter.is_finite()
                || csink_diameter <= diameter + 1e-6
            {
                return Err(FeatureError::InvalidParameter(format!(
                    "countersink diameter ({csink_diameter}) must exceed bore diameter ({diameter})"
                )));
            }
            if !csink_angle.is_finite() || csink_angle <= 1e-6 || csink_angle >= PI - 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "countersink angle must be finite in (0, PI), got {csink_angle}"
                )));
            }
            let half_tan = (0.5 * csink_angle).tan();
            let h_csink = 0.5 * (csink_diameter - diameter) / half_tan;
            if !h_csink.is_finite() || h_csink <= 1e-6 {
                return Err(FeatureError::InvalidParameter(
                    "countersink cone axial height is degenerate".to_string(),
                ));
            }
            if let Some(d) = depth
                && (!d.is_finite() || d <= h_csink + 1e-6)
            {
                return Err(FeatureError::InvalidParameter(format!(
                    "countersink total depth ({d}) must exceed countersink height ({h_csink:.6})"
                )));
            }
            let oh = (0.15 * csink_diameter / half_tan.max(0.25)).clamp(0.02, 0.5 * csink_diameter);
            (csink_diameter, Some(oh))
        }
    };

    let (oh, z_through) = hole_axial_bounds(
        target,
        spec.entry_point,
        d_unit,
        outer_diam,
        csink_overhang_cap,
    )?;

    let pts: Vec<[f64; 2]> = match spec.kind {
        HoleKind::Simple {
            diameter,
            depth,
            tip_angle: None,
        } => {
            let r = 0.5 * diameter;
            let z_end = depth.unwrap_or(z_through);
            vec![[0.0, -oh], [r, -oh], [r, z_end], [0.0, z_end]]
        }
        HoleKind::Simple {
            diameter,
            depth: Some(d),
            tip_angle: Some(alpha),
        } => {
            let r = 0.5 * diameter;
            let h_tip = r / (0.5 * alpha).tan();
            vec![[0.0, -oh], [r, -oh], [r, d], [0.0, d + h_tip]]
        }
        HoleKind::Simple {
            depth: None,
            tip_angle: Some(_),
            ..
        } => {
            return Err(FeatureError::InvalidParameter(
                "through-hole cannot specify tip_angle".to_string(),
            ));
        }
        HoleKind::Counterbore {
            diameter,
            depth,
            cbore_diameter,
            cbore_depth,
        } => {
            let r = 0.5 * diameter;
            let r_cb = 0.5 * cbore_diameter;
            let z_end = depth.unwrap_or_else(|| z_through.max(cbore_depth + 0.5));
            vec![
                [0.0, -oh],
                [r_cb, -oh],
                [r_cb, cbore_depth],
                [r, cbore_depth],
                [r, z_end],
                [0.0, z_end],
            ]
        }
        HoleKind::Countersink {
            diameter,
            depth,
            csink_diameter,
            csink_angle,
        } => {
            let r = 0.5 * diameter;
            let r_cs = 0.5 * csink_diameter;
            let half_tan = (0.5 * csink_angle).tan();
            let h_csink = (r_cs - r) / half_tan;
            let r_top = r_cs + oh * half_tan;
            let z_end = depth.unwrap_or_else(|| z_through.max(h_csink + 0.5));
            vec![
                [0.0, -oh],
                [r_top, -oh],
                [r, h_csink],
                [r, z_end],
                [0.0, z_end],
            ]
        }
    };

    let (r_dir, _) = orthonormal_basis_from_normal(d_unit)?;
    let loop_2d = ProfileLoop2d::polygon(&pts)?;
    let prof = Profile2d::new(spec.entry_point, r_dir, d_unit, loop_2d, Vec::new())?;
    kernel_revolve(
        &prof,
        RevolveConfig::new(spec.entry_point, d_unit, TAU, spec.origin),
    )
}

/// Builds the standalone teardrop cutter solid for `target`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_teardrop_cutter_solid(
    target: &KernelSolid,
    entry_point: [f64; 3],
    direction: [f64; 3],
    diameter_mm: f64,
    depth_mm: Option<f64>,
    overhang_angle_deg: f64,
    up_axis: [f64; 3],
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    target.validate()?;
    check_finite3(entry_point, "teardrop hole entry_point")?;
    let d_unit = normalize3(direction, "teardrop hole direction")?;
    check_finite3(up_axis, "teardrop up_axis")?;
    if !diameter_mm.is_finite() || diameter_mm <= 1e-6 {
        return Err(FeatureError::InvalidParameter(format!(
            "teardrop hole diameter_mm must be finite and positive, got {diameter_mm}"
        )));
    }
    if let Some(d) = depth_mm
        && (!d.is_finite() || d <= 1e-6)
    {
        return Err(FeatureError::InvalidParameter(format!(
            "teardrop hole depth_mm must be finite and positive, got {d}"
        )));
    }
    if !overhang_angle_deg.is_finite()
        || overhang_angle_deg <= 1e-3
        || overhang_angle_deg >= 90.0 - 1e-3
    {
        return Err(FeatureError::InvalidParameter(format!(
            "teardrop hole overhang_angle_deg must be finite in (0, 90), got {overhang_angle_deg}"
        )));
    }

    let v_proj = sub3(up_axis, scale3(d_unit, dot3(up_axis, d_unit)));
    let v_axis = normalize3(v_proj, "teardrop up_axis projection onto entry plane")?;
    let u_axis = normalize3(cross3(v_axis, d_unit), "teardrop entry plane u_axis")?;

    let r = 0.5 * diameter_mm;
    let alpha = overhang_angle_deg.to_radians();
    let (sin_a, cos_a) = alpha.sin_cos();
    let p_left = [-r * cos_a, r * sin_a];
    let p_right = [r * cos_a, r * sin_a];
    let y_peak = r / sin_a;
    let p_peak = [0.0, y_peak];

    let outer = ProfileLoop2d::from_segments(vec![
        ProfileSegment2d::Arc {
            center: [0.0, 0.0],
            radius: r,
            start_angle: PI - alpha,
            sweep: PI + 2.0 * alpha,
        },
        ProfileSegment2d::Line {
            start: p_right,
            end: p_peak,
        },
        ProfileSegment2d::Line {
            start: p_peak,
            end: p_left,
        },
    ])?;

    let (bmin, bmax) = target.bounding_box()?;
    let mut proj_min = f64::INFINITY;
    let mut proj_max = f64::NEG_INFINITY;
    for ix in [bmin[0], bmax[0]] {
        for iy in [bmin[1], bmax[1]] {
            for iz in [bmin[2], bmax[2]] {
                let s = dot3(sub3([ix, iy, iz], entry_point), d_unit);
                proj_min = proj_min.min(s);
                proj_max = proj_max.max(s);
            }
        }
    }
    if !proj_max.is_finite() || proj_max <= 1e-6 {
        return Err(FeatureError::InvalidParameter(
            "teardrop hole direction does not enter target solid bounding box".to_string(),
        ));
    }

    let span = (proj_max - proj_min)
        .max(diameter_mm.max(2.0 * y_peak))
        .max(1.0);
    let overhang = (0.15 * span).clamp(0.05, 1.0);
    let z_end = match depth_mm {
        Some(d) => d,
        None => proj_max + (0.25 * span).clamp(0.1, 2.0),
    };
    let cutter_origin = add3(entry_point, scale3(d_unit, -overhang));
    let profile = Profile2d::new(cutter_origin, u_axis, v_axis, outer, Vec::new())?;
    kernel_extrude(
        &profile,
        ExtrudeConfig::new(z_end + overhang, false, origin),
    )
}

/// Cuts a self-supporting teardrop hole along `direction` (with roof peak aligned toward
/// `up_axis` projected onto the hole entry plane) from `target`.
#[allow(clippy::too_many_arguments)]
pub fn kernel_teardrop_hole(
    target: &KernelSolid,
    entry_point: [f64; 3],
    direction: [f64; 3],
    diameter_mm: f64,
    depth_mm: Option<f64>,
    overhang_angle_deg: f64,
    up_axis: [f64; 3],
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let (cutter_solid, _) = build_teardrop_cutter_solid(
        target,
        entry_point,
        direction,
        diameter_mm,
        depth_mm,
        overhang_angle_deg,
        up_axis,
        origin,
    )?;
    let (out_solid, hist) = kernel_boolean(target, &cutter_solid, BooleanOp::Difference)?;
    let any_cutter_survived = hist
        .faces
        .iter()
        .any(|fe| fe.source.source == 1 && !fe.results.is_empty());
    if !any_cutter_survived {
        return Err(FeatureError::InvalidParameter(
            "teardrop hole cutter does not intersect target solid".to_string(),
        ));
    }
    out_solid.validate()?;
    Ok((out_solid, hist))
}

fn resolve_far_side_seat_exit(
    base_before_hole: &KernelSolid,
    entry_point: [f64; 3],
    direction: [f64; 3],
    bore_diameter_mm: f64,
    front_seat_depth_mm: f64,
    seat: FarSideSeatSpec,
) -> Result<([f64; 3], [f64; 3]), FeatureError> {
    check_finite3(entry_point, "far-side hole entry_point")?;
    let d_unit = normalize3(direction, "far-side hole direction")?;
    let (bmin, bmax) = base_before_hole.bounding_box()?;
    let diag = norm3(sub3(bmax, bmin));
    if !diag.is_finite() || diag <= 1e-6 {
        return Err(FeatureError::InvalidParameter(
            "target solid bounding box is degenerate for far-side hole".to_string(),
        ));
    }

    let mesh = base_before_hole
        .model
        .tessellate_solid(base_before_hole.solid, TessellationLod::Fine)?;
    let bvh = TriangleBvh::from_mesh(&mesh.welded_positions, &mesh.welded_triangles);
    let hits = bvh.ray_intersect_all(entry_point, d_unit, -1e-4, diag + 10.0, 1e-6, 1e-6);

    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    for h in &hits {
        t_min = t_min.min(h.t);
        t_max = t_max.max(h.t);
    }
    if !t_max.is_finite() || t_max <= 1e-3 {
        return Err(FeatureError::InvalidParameter(
            "far-side hole ray failed to hit an exit face along hole direction".to_string(),
        ));
    }
    let t_enter = t_min.max(0.0);
    let axis_span = t_max - t_enter;
    if axis_span <= 1e-3 {
        return Err(FeatureError::InvalidParameter(format!(
            "far-side hole solid thickness ({axis_span}) along axis is too small"
        )));
    }
    let exit_point = add3(entry_point, scale3(d_unit, t_max));
    let inward_dir = neg3(d_unit);

    match seat {
        FarSideSeatSpec::Counterbore {
            diameter_mm,
            depth_mm,
        } => {
            if !diameter_mm.is_finite() || diameter_mm <= bore_diameter_mm + 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "far_side_counterbore diameter ({diameter_mm}) must exceed bore diameter ({bore_diameter_mm})"
                )));
            }
            if !depth_mm.is_finite() || depth_mm <= 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "far_side_counterbore depth ({depth_mm}) must be positive"
                )));
            }
            if depth_mm + front_seat_depth_mm >= axis_span - 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "far_side_counterbore depth ({depth_mm}) plus front seat ({front_seat_depth_mm}) exceeds plate thickness ({axis_span})"
                )));
            }
        }
        FarSideSeatSpec::Countersink {
            diameter_mm,
            angle_deg,
        } => {
            if !diameter_mm.is_finite() || diameter_mm <= bore_diameter_mm + 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "far_side_countersink diameter ({diameter_mm}) must exceed bore diameter ({bore_diameter_mm})"
                )));
            }
            if !angle_deg.is_finite() || angle_deg <= 1e-3 || angle_deg >= 180.0 - 1e-3 {
                return Err(FeatureError::InvalidParameter(format!(
                    "far_side_countersink angle_deg must be finite in (0, 180), got {angle_deg}"
                )));
            }
            let half_tan = (0.5 * angle_deg.to_radians()).tan();
            let h_csink = (0.5 * diameter_mm - 0.5 * bore_diameter_mm) / half_tan;
            if !h_csink.is_finite() || h_csink <= 1e-6 {
                return Err(FeatureError::InvalidParameter(
                    "far_side_countersink height is degenerate".to_string(),
                ));
            }
            if h_csink + front_seat_depth_mm >= axis_span - 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "far_side_countersink height ({h_csink}) plus front seat ({front_seat_depth_mm}) exceeds plate thickness ({axis_span})"
                )));
            }
        }
    }
    Ok((exit_point, inward_dir))
}

/// Builds the standalone far-side counterbore or countersink cutter solid for `base_before_hole`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_far_side_seat_cutter_solid(
    base_before_hole: &KernelSolid,
    entry_point: [f64; 3],
    direction: [f64; 3],
    bore_diameter_mm: f64,
    front_seat_depth_mm: f64,
    seat: FarSideSeatSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let (exit_point, inward_dir) = resolve_far_side_seat_exit(
        base_before_hole,
        entry_point,
        direction,
        bore_diameter_mm,
        front_seat_depth_mm,
        seat,
    )?;
    match seat {
        FarSideSeatSpec::Counterbore {
            diameter_mm,
            depth_mm,
        } => {
            let spec = HoleSpec::new(
                exit_point,
                inward_dir,
                HoleKind::Simple {
                    diameter: diameter_mm,
                    depth: Some(depth_mm),
                    tip_angle: None,
                },
                origin,
            );
            build_hole_cutter_solid(base_before_hole, spec)
        }
        FarSideSeatSpec::Countersink {
            diameter_mm,
            angle_deg,
        } => {
            let half_tan = (0.5 * angle_deg.to_radians()).tan();
            let r_cs = 0.5 * diameter_mm;
            let oh = (0.15 * diameter_mm / half_tan.max(0.25)).clamp(0.02, 0.5 * diameter_mm);
            let r_top = r_cs + oh * half_tan;
            let h_apex = r_cs / half_tan;
            let (r_dir, _) = orthonormal_basis_from_normal(inward_dir)?;
            let rz_loop = ProfileLoop2d::polygon(&[[0.0, -oh], [r_top, -oh], [0.0, h_apex]])?;
            let prof = Profile2d::new(exit_point, r_dir, inward_dir, rz_loop, Vec::new())?;
            kernel_revolve(
                &prof,
                RevolveConfig::new(exit_point, inward_dir, TAU, origin),
            )
        }
    }
}

/// Locates the through-hole exit point on `base_before_hole` along `(entry_point, direction)`
/// and cuts a far-side counterbore or countersink `seat` inward along `-direction`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn kernel_far_side_seat(
    base_before_hole: &KernelSolid,
    after_main_hole: &KernelSolid,
    entry_point: [f64; 3],
    direction: [f64; 3],
    bore_diameter_mm: f64,
    front_seat_depth_mm: f64,
    seat: FarSideSeatSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let (exit_point, inward_dir) = resolve_far_side_seat_exit(
        base_before_hole,
        entry_point,
        direction,
        bore_diameter_mm,
        front_seat_depth_mm,
        seat,
    )?;

    match seat {
        FarSideSeatSpec::Counterbore {
            diameter_mm,
            depth_mm,
        } => {
            let spec = HoleSpec::new(
                exit_point,
                inward_dir,
                HoleKind::Simple {
                    diameter: diameter_mm,
                    depth: Some(depth_mm),
                    tip_angle: None,
                },
                origin,
            );
            kernel_hole(after_main_hole, spec)
        }
        FarSideSeatSpec::Countersink { .. } => {
            let (cone_cutter, _) = build_far_side_seat_cutter_solid(
                base_before_hole,
                entry_point,
                direction,
                bore_diameter_mm,
                front_seat_depth_mm,
                seat,
                origin,
            )?;
            let (out_solid, hist) =
                kernel_boolean(after_main_hole, &cone_cutter, BooleanOp::Difference)?;
            let any_cutter_survived = hist
                .faces
                .iter()
                .any(|fe| fe.source.source == 1 && !fe.results.is_empty());
            if !any_cutter_survived {
                return Err(FeatureError::InvalidParameter(
                    "far_side_countersink cone cutter did not intersect target solid".to_string(),
                ));
            }
            out_solid.validate()?;
            Ok((out_solid, hist))
        }
    }
}

/// Constructs an extruded cylinder or annular ring along `(origin, axis)` spanning `[s_min, s_max]`.
pub fn kernel_extrude_cylinder_or_ring(
    origin: [f64; 3],
    axis: [f64; 3],
    s_min: f64,
    s_max: f64,
    outer_radius: f64,
    inner_radius: Option<f64>,
    feat_origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let a_hat = normalize3(axis, "cylinder axis")?;
    let height = s_max - s_min;
    if !height.is_finite() || height <= 1e-6 {
        return Err(FeatureError::InvalidParameter(format!(
            "cylinder height must be positive, got {height}"
        )));
    }
    let (u_axis, v_axis) = orthonormal_basis_from_normal(a_hat)?;
    let base_origin = add3(origin, scale3(a_hat, s_min));
    let outer = ProfileLoop2d::circle([0.0, 0.0], outer_radius)?;
    let holes = match inner_radius {
        Some(r_in) => vec![ProfileLoop2d::circle([0.0, 0.0], r_in)?],
        None => Vec::new(),
    };
    let prof = Profile2d::new(base_origin, u_axis, v_axis, outer, holes)?;
    kernel_extrude(&prof, ExtrudeConfig::new(height, false, feat_origin))
}

/// Converts a closed 2D [`Profile2d`] into a hollow thin-walled [`Profile2d`] by offsetting
/// the outer boundary inward by `wall_thickness_mm` and adding the inner boundary as a hole loop.
pub fn make_thin_wall_profile(
    profile: &Profile2d,
    wall_thickness_mm: f64,
) -> Result<Profile2d, FeatureError> {
    if !wall_thickness_mm.is_finite() || wall_thickness_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "thin_wall_mm must be finite and positive, got {wall_thickness_mm}"
        )));
    }
    let norm = profile.validate_and_normalize()?;
    let segs = &norm.outer.segments;

    let inner_loop = if segs.len() == 1
        && let ProfileSegment2d::Circle { center, radius, .. } = segs[0]
    {
        let r_in = radius - wall_thickness_mm;
        if r_in <= 1e-6 {
            return Err(FeatureError::InvalidParameter(format!(
                "thin_wall_mm ({wall_thickness_mm}) must be smaller than circle radius ({radius})"
            )));
        }
        ProfileLoop2d::circle(center, r_in)?
    } else if segs
        .iter()
        .all(|s| matches!(s, ProfileSegment2d::Line { .. }))
    {
        offset_polygon_loop_inward(segs, wall_thickness_mm)?
    } else {
        offset_general_loop_inward(segs, wall_thickness_mm)?
    };

    let mut holes = norm.holes;
    holes.push(inner_loop);
    Ok(Profile2d::new(
        norm.plane_origin,
        norm.u_axis,
        norm.v_axis,
        norm.outer,
        holes,
    )?)
}

fn offset_polygon_loop_inward(
    segs: &[ProfileSegment2d],
    thickness: f64,
) -> Result<ProfileLoop2d, FeatureError> {
    let n = segs.len();
    if n < 3 {
        return Err(FeatureError::InvalidParameter(
            "thin-wall polygon requires at least 3 edges".to_string(),
        ));
    }
    let mut dirs: Vec<[f64; 2]> = Vec::with_capacity(n);
    let mut off_pts: Vec<[f64; 2]> = Vec::with_capacity(n);
    for seg in segs {
        let ProfileSegment2d::Line { start, end } = *seg else {
            return Err(FeatureError::InvalidParameter(
                "expected line segment in polygon thin-wall offset".to_string(),
            ));
        };
        let dx = end[0] - start[0];
        let dy = end[1] - start[1];
        let len = dx.hypot(dy);
        if len <= 1e-9 {
            return Err(FeatureError::InvalidParameter(
                "degenerate zero-length edge in thin-wall profile".to_string(),
            ));
        }
        let u = [dx / len, dy / len];
        let n_in = [-u[1], u[0]];
        dirs.push(u);
        off_pts.push([
            start[0] + thickness * n_in[0],
            start[1] + thickness * n_in[1],
        ]);
    }

    let mut inner_verts: Vec<[f64; 2]> = Vec::with_capacity(n);
    for i in 0..n {
        let prev = (i + n - 1) % n;
        let u0 = dirs[prev];
        let u1 = dirs[i];
        let q0 = off_pts[prev];
        let q1 = off_pts[i];
        let denom = u0[0] * u1[1] - u0[1] * u1[0];
        let v = if denom.abs() <= 1e-9 {
            q1
        } else {
            let rhs = [q1[0] - q0[0], q1[1] - q0[1]];
            let s = (rhs[0] * u1[1] - rhs[1] * u1[0]) / denom;
            [q0[0] + s * u0[0], q0[1] + s * u0[1]]
        };
        inner_verts.push(v);
    }

    let mut area2 = 0.0_f64;
    for i in 0..n {
        let a = inner_verts[i];
        let b = inner_verts[(i + 1) % n];
        let edge_vec = [b[0] - a[0], b[1] - a[1]];
        if edge_vec[0] * dirs[i][0] + edge_vec[1] * dirs[i][1] <= 1e-6 {
            return Err(FeatureError::InvalidParameter(format!(
                "thin_wall_mm ({thickness}) collapses or inverts profile edge {i}"
            )));
        }
        area2 += a[0] * b[1] - a[1] * b[0];
    }
    if area2 <= 1e-6 {
        return Err(FeatureError::InvalidParameter(format!(
            "thin_wall_mm ({thickness}) exceeds profile interior width"
        )));
    }

    // Hole loop is oriented CW (reverse of CCW inner_verts) or normalized by Profile2d::new.
    Ok(ProfileLoop2d::polygon(&inner_verts)?)
}

fn offset_general_loop_inward(
    segs: &[ProfileSegment2d],
    thickness: f64,
) -> Result<ProfileLoop2d, FeatureError> {
    let mut inner_segs: Vec<ProfileSegment2d> = Vec::with_capacity(segs.len());
    for seg in segs {
        match *seg {
            ProfileSegment2d::Line { start, end } => {
                let dx = end[0] - start[0];
                let dy = end[1] - start[1];
                let len = dx.hypot(dy);
                if len <= 1e-9 {
                    continue;
                }
                let n_in = [-dy / len, dx / len];
                inner_segs.push(ProfileSegment2d::Line {
                    start: [
                        start[0] + thickness * n_in[0],
                        start[1] + thickness * n_in[1],
                    ],
                    end: [end[0] + thickness * n_in[0], end[1] + thickness * n_in[1]],
                });
            }
            ProfileSegment2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                let r_in = if sweep >= 0.0 {
                    radius - thickness
                } else {
                    radius + thickness
                };
                if r_in <= 1e-6 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "thin_wall_mm ({thickness}) exceeds arc radius ({radius})"
                    )));
                }
                inner_segs.push(ProfileSegment2d::Arc {
                    center,
                    radius: r_in,
                    start_angle,
                    sweep,
                });
            }
            ProfileSegment2d::Circle {
                center,
                radius,
                ccw,
            } => {
                let r_in = radius - thickness;
                if r_in <= 1e-6 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "thin_wall_mm ({thickness}) exceeds circle radius ({radius})"
                    )));
                }
                inner_segs.push(ProfileSegment2d::Circle {
                    center,
                    radius: r_in,
                    ccw,
                });
            }
            ProfileSegment2d::Nurbs(_) => {
                return Err(FeatureError::UnsupportedFeature(
                    "thin_wall_mm is not yet supported on NURBS profile segments".to_string(),
                ));
            }
        }
    }
    Ok(ProfileLoop2d::from_segments(inner_segs)?)
}

/// Extrudes `profile` by `distance_mm` (optionally `symmetric`) with an optional draft taper
/// angle `draft_deg` in degrees (`> 0` tapers inward along `+plane_normal`).
pub fn kernel_extrude_drafted(
    profile: &Profile2d,
    distance_mm: f64,
    symmetric: bool,
    draft_deg: f64,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if !draft_deg.is_finite() || draft_deg.abs() >= 89.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "extrude draft_deg must be finite and in (-89, 89), got {draft_deg}"
        )));
    }
    if draft_deg.abs() <= 1e-9 {
        return kernel_extrude(profile, ExtrudeConfig::new(distance_mm, symmetric, origin));
    }

    let norm = profile.validate_and_normalize()?;
    let n_hat = norm.plane_normal()?;

    // Exact analytical frustum for circular profiles.
    if norm.holes.is_empty()
        && norm.outer.segments.len() == 1
        && let ProfileSegment2d::Circle { center, radius, .. } = norm.outer.segments[0]
    {
        let tan_a = draft_deg.to_radians().tan();
        let (z_bot, r_bot, r_top) = if symmetric {
            let half = 0.5 * distance_mm;
            (-half, radius + half * tan_a, radius - half * tan_a)
        } else {
            (0.0, radius, radius - distance_mm * tan_a)
        };
        if r_bot <= 1e-6 || r_top < 0.0 || (r_top <= 1e-6 && r_bot <= 1e-6) {
            return Err(FeatureError::InvalidParameter(format!(
                "extrude draft_deg ({draft_deg}) collapses circular profile (r_bot={r_bot}, r_top={r_top})"
            )));
        }
        let base_center = [
            norm.plane_origin[0]
                + center[0] * norm.u_axis[0]
                + center[1] * norm.v_axis[0]
                + z_bot * n_hat[0],
            norm.plane_origin[1]
                + center[0] * norm.u_axis[1]
                + center[1] * norm.v_axis[1]
                + z_bot * n_hat[1],
            norm.plane_origin[2]
                + center[0] * norm.u_axis[2]
                + center[1] * norm.v_axis[2]
                + z_bot * n_hat[2],
        ];
        let cone_spec = ConeSpec {
            body: BodyId(0),
            base_center,
            axis: n_hat,
            bottom_radius: r_bot,
            top_radius: r_top,
            height: distance_mm,
            role: crate::spec::BodyRole::Solid,
        };
        return kernel_cone(&cone_spec, origin);
    }

    let (base_solid, _base_hist) =
        kernel_extrude(&norm, ExtrudeConfig::new(distance_mm, symmetric, origin))?;
    let draft_spec = DraftSpec {
        body: BodyId(0),
        pull_direction: n_hat,
        neutral_plane_origin_mm: norm.plane_origin,
        neutral_face: None,
        angle_deg: draft_deg,
        faces: Vec::new(),
    };
    kernel_draft(
        &base_solid,
        &draft_spec,
        norm.plane_origin,
        n_hat,
        &[],
        origin,
    )
}

/// Converts a validated closed [`Profile2d`] into a [`NurbsSectionSpec`] either in local
/// `(u, v, 0)` coordinates (for [`crate::spec::NurbsSweepFeatureSpec`]) or in 3D world coordinates on the
/// profile's supporting plane (for [`crate::spec::NurbsLoftFeatureSpec`]).
pub fn profile2d_to_nurbs_section(
    profile: &Profile2d,
    in_local_frame: bool,
) -> Result<NurbsSectionSpec, FeatureError> {
    let norm = profile.validate_and_normalize()?;
    let segs = &norm.outer.segments;
    if segs.len() == 1
        && let ProfileSegment2d::Circle { center, radius, .. } = segs[0]
    {
        if in_local_frame {
            return Ok(NurbsSectionSpec::Circle {
                center_mm: [center[0], center[1], 0.0],
                u_axis: [1.0, 0.0, 0.0],
                v_axis: [0.0, 1.0, 0.0],
                radius_mm: radius,
            });
        }
        let c3 = [
            norm.plane_origin[0] + center[0] * norm.u_axis[0] + center[1] * norm.v_axis[0],
            norm.plane_origin[1] + center[0] * norm.u_axis[1] + center[1] * norm.v_axis[1],
            norm.plane_origin[2] + center[0] * norm.u_axis[2] + center[1] * norm.v_axis[2],
        ];
        return Ok(NurbsSectionSpec::Circle {
            center_mm: c3,
            u_axis: norm.u_axis,
            v_axis: norm.v_axis,
            radius_mm: radius,
        });
    }

    let mut uv_pts: Vec<[f64; 2]> = Vec::new();
    let mut has_curved = false;
    for seg in segs {
        match seg {
            ProfileSegment2d::Line { start, .. } => {
                push_uv_dedup(&mut uv_pts, *start);
            }
            ProfileSegment2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                has_curved = true;
                let steps = ((sweep.abs() / FRAC_PI_4).ceil() as usize).clamp(4, 32);
                for k in 0..steps {
                    let ang = start_angle + sweep * (k as f64 / steps as f64);
                    let (s, c) = ang.sin_cos();
                    push_uv_dedup(
                        &mut uv_pts,
                        [center[0] + radius * c, center[1] + radius * s],
                    );
                }
            }
            ProfileSegment2d::Circle {
                center,
                radius,
                ccw,
            } => {
                has_curved = true;
                let steps = 32usize;
                let sign = if *ccw { 1.0 } else { -1.0 };
                for k in 0..steps {
                    let ang = sign * TAU * (k as f64 / steps as f64);
                    let (s, c) = ang.sin_cos();
                    push_uv_dedup(
                        &mut uv_pts,
                        [center[0] + radius * c, center[1] + radius * s],
                    );
                }
            }
            ProfileSegment2d::Nurbs(nc) => {
                has_curved = true;
                let (t0, t1) = nc.domain();
                let steps = 16usize;
                for k in 0..steps {
                    let t = t0 + (t1 - t0) * (k as f64 / steps as f64);
                    if let Ok(p) = nc.eval(t) {
                        push_uv_dedup(&mut uv_pts, p);
                    }
                }
            }
        }
    }

    if uv_pts.len() < 3 {
        return Err(FeatureError::InvalidParameter(
            "sketch profile yielded fewer than 3 distinct points for NURBS section".to_string(),
        ));
    }

    let points_mm: Vec<[f64; 3]> = uv_pts
        .into_iter()
        .map(|[u, v]| {
            if in_local_frame {
                [u, v, 0.0]
            } else {
                [
                    norm.plane_origin[0] + u * norm.u_axis[0] + v * norm.v_axis[0],
                    norm.plane_origin[1] + u * norm.u_axis[1] + v * norm.v_axis[1],
                    norm.plane_origin[2] + u * norm.u_axis[2] + v * norm.v_axis[2],
                ]
            }
        })
        .collect();

    Ok(NurbsSectionSpec::Points {
        points_mm,
        degree: if has_curved { 3 } else { 1 },
    })
}

fn push_uv_dedup(pts: &mut Vec<[f64; 2]>, p: [f64; 2]) {
    if let Some(&last) = pts.last()
        && (last[0] - p[0]).hypot(last[1] - p[1]) <= 1e-7
    {
        return;
    }
    pts.push(p);
}
