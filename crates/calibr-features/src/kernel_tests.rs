use std::f64::consts::{FRAC_PI_2, PI};

use super::*;

#[test]
fn transform_solid_rotation_and_mirror_keep_positive_volume_and_euler()
-> Result<(), Box<dyn std::error::Error>> {
    let outer = ProfileLoop2d::polygon(&[[0.0, 0.0], [10.0, 0.0], [10.0, 5.0], [0.0, 5.0]])?;
    let prof = Profile2d::xy(outer, Vec::new())?;
    let (box_solid, _) = kernel_extrude(
        &prof,
        ExtrudeConfig::new(4.0, false, OriginFeature::new(1, 0)),
    )?;
    assert_eq!(box_solid.topology_counts(), (8, 12, 6));

    let rot = KernelTransform::rotation_axis_angle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], FRAC_PI_2)?;
    let (rotated, _) = transform_solid(&box_solid, &rot, OriginFeature::new(2, 0))?;
    rotated.validate()?;
    let m_rot = rotated.mass_properties(1.0)?;
    assert!((m_rot.volume - 200.0).abs() < 1e-9);

    let mir = KernelTransform::mirror_plane([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])?;
    assert!((mir.determinant() + 1.0).abs() < 1e-12);
    let (mirrored, _) = transform_solid(&box_solid, &mir, OriginFeature::new(3, 0))?;
    mirrored.validate()?;
    let m_mir = mirrored.mass_properties(1.0)?;
    assert!((m_mir.volume - 200.0).abs() < 1e-9);
    assert!((m_mir.centroid[0] + 5.0).abs() < 1e-9);

    // Mirrored cylinder also maintains exact positive volume and Euler invariants.
    let circ = ProfileLoop2d::circle([4.0, 0.0], 2.0)?;
    let cyl_prof = Profile2d::xy(circ, Vec::new())?;
    let (cyl_solid, _) = kernel_extrude(
        &cyl_prof,
        ExtrudeConfig::new(5.0, false, OriginFeature::new(4, 0)),
    )?;
    let (cyl_mir, _) = transform_solid(&cyl_solid, &mir, OriginFeature::new(5, 0))?;
    cyl_mir.validate()?;
    let m_cyl = cyl_mir.mass_properties(1.0)?;
    assert!((m_cyl.volume - PI * 4.0 * 5.0).abs() < 1e-6);
    assert!((m_cyl.centroid[0] + 4.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn kernel_boundary_surface_populates_neighbor_tangent_constraints_and_fills_smoothly()
-> Result<(), Box<dyn std::error::Error>> {
    // Build a 5-sided curved opening on a sphere (R = 10 mm) bounded by 5 existing sphere faces.
    let radius = 10.0_f64;
    let sphere_surf = Surface::sphere([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None, radius)?;
    let mut model = BrepModel::new();
    let (solid_id, shell_id) = model.create_solid_shell();

    let theta = 0.45_f64;
    let r_ring = radius * theta.sin();
    let z_ring = radius * theta.cos();
    let mut corners = Vec::with_capacity(5);
    for i in 0..5 {
        let phi = (i as f64 / 5.0) * TAU;
        corners.push([r_ring * phi.cos(), r_ring * phi.sin(), z_ring]);
    }

    let mut boundary_curves = Vec::with_capacity(5);
    let mut neighbor_faces = Vec::with_capacity(5);
    for i in 0..5 {
        let next = (i + 1) % 5;
        let mut pts = Vec::with_capacity(7);
        for k in 0..=6 {
            let t = (k as f64) / 6.0;
            let p_chord = [
                corners[i][0] * (1.0 - t) + corners[next][0] * t,
                corners[i][1] * (1.0 - t) + corners[next][1] * t,
                corners[i][2] * (1.0 - t) + corners[next][2] * t,
            ];
            let len = (p_chord[0] * p_chord[0] + p_chord[1] * p_chord[1] + p_chord[2] * p_chord[2])
                .sqrt();
            pts.push([
                p_chord[0] * radius / len,
                p_chord[1] * radius / len,
                p_chord[2] * radius / len,
            ]);
        }
        let c = build_spine_nurbs_curve(&pts, false)?;
        let v0 = model.add_vertex(pts[0])?;
        let v1 = model.add_vertex(pts[6])?;
        let dom = c.domain();
        let eid = model.add_edge(v0, v1, Curve::Nurbs(c), dom);
        let neighbor_fid = model.add_face_with_loops(
            shell_id,
            sphere_surf.clone(),
            true,
            &[(eid, true, None)],
            &[],
        )?;
        neighbor_faces.push(neighbor_fid);
        boundary_curves.push(pts);
    }

    let target = KernelSolid::new(model, solid_id)?;
    let spec = BoundarySurfaceSpec {
        body: BodyId(1),
        boundary_curves: boundary_curves.clone(),
        boundary_sketches: Vec::new(),
        boundary_edges: Vec::new(),
        tolerance_mm: 1e-3,
        continuity: BoundaryContinuitySpec::G2,
    };

    // 1. Verify constraint collection populates all 5 neighbor faces with G2 continuity.
    let mut nurbs_curves = Vec::with_capacity(5);
    for pts in &boundary_curves {
        nurbs_curves.push(build_spine_nurbs_curve(pts, false)?);
    }
    let constraints = collect_boundary_continuity_constraints(
        &target,
        &nurbs_curves,
        BoundaryContinuity::G2,
        spec.tolerance_mm,
    )?;
    assert_eq!(constraints.len(), 5);
    for (i, c) in constraints.iter().enumerate() {
        assert_eq!(c.boundary_index, i);
        assert_eq!(c.continuity, BoundaryContinuity::G2);
        assert_eq!(c.neighbor_face, neighbor_faces[i]);
    }

    // 2. Verify G1 continuity mode is also wired faithfully.
    let g1_constraints = collect_boundary_continuity_constraints(
        &target,
        &nurbs_curves,
        BoundaryContinuity::G1,
        spec.tolerance_mm,
    )?;
    assert_eq!(g1_constraints.len(), 5);
    assert!(
        g1_constraints
            .iter()
            .all(|c| c.continuity == BoundaryContinuity::G1)
    );

    // 3. Verify kernel_boundary_surface preserves existing 5 sphere faces + adds 5 NURBS fill faces
    //    matching sphere normals <= 0.1 deg.
    let (filled, _hist) = kernel_boundary_surface(Some(&target), &spec, OriginFeature::new(10, 0))?;
    filled.validate_open_shell()?;
    let fill_fids = filled.face_ids();
    assert_eq!(fill_fids.len(), 10);

    let mut sphere_count = 0usize;
    let mut nurbs_count = 0usize;
    let mut max_angle_deg = 0.0_f64;
    for fid in fill_fids {
        let face = filled
            .model
            .faces
            .get(fid)
            .ok_or("missing face in kernel_boundary_surface result")?;
        let Surface::Nurbs(ref ns) = face.surface else {
            if matches!(face.surface, Surface::Sphere { .. }) {
                sphere_count += 1;
                continue;
            }
            return Err("expected NURBS fill or preserved Sphere face".into());
        };
        nurbs_count += 1;
        let (u0, u1) = ns.domain_u();
        let (v0, _) = ns.domain_v();
        for k in 0..=16 {
            let u = u0 + (u1 - u0) * (k as f64 / 16.0);
            let p = ns.eval(u, v0)?;
            let n_patch = face.face_normal_at(u, v0);
            let (su, sv) = sphere_surf.uv_project(p)?;
            let n_sphere = sphere_surf.try_normal(su, sv)?;
            let cos_ang = dot3(n_patch, n_sphere).abs().clamp(0.0, 1.0);
            let angle_deg = cos_ang.acos().to_degrees();
            if angle_deg > max_angle_deg {
                max_angle_deg = angle_deg;
            }
        }
    }
    assert_eq!(sphere_count, 5);
    assert_eq!(nurbs_count, 5);
    assert!(
        max_angle_deg <= 0.1,
        "boundary_surface G2 fill max normal angle error {max_angle_deg:.4} deg > 0.1 deg"
    );

    // 4. Verify kernel_boundary_surface without target still succeeds cleanly.
    let (free_fill, _) = kernel_boundary_surface(None, &spec, OriginFeature::new(11, 0))?;
    free_fill.validate_open_shell()?;
    assert!(!free_fill.face_ids().is_empty());
    Ok(())
}

fn assert_watertight_no_self_intersection(
    model: &BrepModel,
    solid: SolidId,
    expected_chi: isize,
) -> Result<(cadr::brep::TessellatedMesh, TriangleBvh), Box<dyn std::error::Error>> {
    let mesh = model.tessellate_solid(solid, TessellationLod::Fine)?;
    let mut directed: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut undirected = BTreeSet::new();
    let mut used_verts = BTreeSet::new();
    for &[a, b, c] in &mesh.welded_triangles {
        assert!(a != b && b != c && c != a);
        used_verts.insert(a);
        used_verts.insert(b);
        used_verts.insert(c);
        for (u, v) in [(a, b), (b, c), (c, a)] {
            *directed.entry((u, v)).or_insert(0) += 1;
            undirected.insert(if u < v { (u, v) } else { (v, u) });
        }
    }
    for (&(u, v), &cnt) in &directed {
        assert_eq!(cnt, 1);
        assert_eq!(directed.get(&(v, u)).copied().unwrap_or(0), 1);
    }
    let chi = (used_verts.len() as isize) - (undirected.len() as isize)
        + (mesh.welded_triangles.len() as isize);
    assert_eq!(chi, expected_chi);
    assert!(mesh.signed_volume() > 0.0);

    let bvh = TriangleBvh::from_mesh(&mesh.welded_positions, &mesh.welded_triangles);
    for (i, &[ia, ib, ic]) in mesh.welded_triangles.iter().enumerate() {
        let tri_i = [
            mesh.welded_positions[ia],
            mesh.welded_positions[ib],
            mesh.welded_positions[ic],
        ];
        let box_i = cadr::brep::BvhAabb::from_triangle(tri_i[0], tri_i[1], tri_i[2]).expanded(1e-7);
        for j in bvh.aabb_query(&box_i) {
            if j <= i {
                continue;
            }
            let [ja, jb, jc] = mesh.welded_triangles[j];
            if [ia, ib, ic]
                .iter()
                .any(|v| *v == ja || *v == jb || *v == jc)
            {
                continue;
            }
            let tri_j = [
                mesh.welded_positions[ja],
                mesh.welded_positions[jb],
                mesh.welded_positions[jc],
            ];
            assert!(
                !triangles_intersect_disjoint(&tri_i, &tri_j),
                "non-adjacent mesh triangles {i} and {j} self-intersect"
            );
        }
    }
    Ok((mesh, bvh))
}

fn triangles_intersect_disjoint(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> bool {
    edge_pierces_triangle(a[0], a[1], b)
        || edge_pierces_triangle(a[1], a[2], b)
        || edge_pierces_triangle(a[2], a[0], b)
        || edge_pierces_triangle(b[0], b[1], a)
        || edge_pierces_triangle(b[1], b[2], a)
        || edge_pierces_triangle(b[2], b[0], a)
}

fn edge_pierces_triangle(p: [f64; 3], q: [f64; 3], tri: &[[f64; 3]; 3]) -> bool {
    let e1 = sub3(tri[1], tri[0]);
    let e2 = sub3(tri[2], tri[0]);
    let d = sub3(q, p);
    let h = cross3(d, e2);
    let det = dot3(e1, h);
    if det.abs() <= 1e-12 {
        return false;
    }
    let inv = 1.0 / det;
    let s = sub3(p, tri[0]);
    let u = inv * dot3(s, h);
    if !(0.0..=1.0).contains(&u) {
        return false;
    }
    let qv = cross3(s, e1);
    let v = inv * dot3(d, qv);
    if v < 0.0 || u + v > 1.0 {
        return false;
    }
    let t = inv * dot3(e2, qv);
    (0.0..=1.0).contains(&t)
}

#[test]
fn helix_thread_m8_external_vs_internal_fdm_clearance_and_bvh()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::spec::{FeatureTargetBody, ThreadClearancePreset};

    let mut ext_spec = HelixThreadSpec {
        axis_origin_mm: [0.0, 0.0, 0.0],
        axis_dir: [0.0, 0.0, 1.0],
        pitch_mm: 1.25,
        turns: 2.0,
        major_radius_mm: 4.0,
        minor_radius_mm: 3.3234,
        right_handed: true,
        spine_samples: 0,
        cut: false,
        target: FeatureTargetBody::NewBody(BodyId(1)),
        clearance: ThreadClearancePreset::None,
    };
    let (ext_solid, _) = kernel_helix_thread(&ext_spec)?;
    ext_solid.validate()?;
    let (ext_mesh, ext_bvh) =
        assert_watertight_no_self_intersection(&ext_solid.model, ext_solid.solid, 2)?;

    ext_spec.cut = true;
    ext_spec.clearance = ThreadClearancePreset::FdmStandard;
    let (int_solid, _) = kernel_helix_thread(&ext_spec)?;
    int_solid.validate()?;
    let (int_mesh, int_bvh) =
        assert_watertight_no_self_intersection(&int_solid.model, int_solid.solid, 2)?;

    let radial_minmax = |pts: &[[f64; 3]]| -> (f64, f64) {
        let mut r_min = f64::INFINITY;
        let mut r_max = f64::NEG_INFINITY;
        for p in pts {
            let r = p[0].hypot(p[1]);
            r_min = r_min.min(r);
            r_max = r_max.max(r);
        }
        (r_min, r_max)
    };
    let (r_ext_minor, r_ext_major) = radial_minmax(&ext_mesh.welded_positions);
    let (r_int_minor, r_int_major) = radial_minmax(&int_mesh.welded_positions);
    assert!(
        r_int_minor - r_ext_minor >= 0.199,
        "expected minor radial clearance >= 0.199, got {}",
        r_int_minor - r_ext_minor
    );
    assert!(
        r_int_major - r_ext_major >= 0.199,
        "expected major radial clearance >= 0.199, got {}",
        r_int_major - r_ext_major
    );

    let z_min_interior = 0.25 * ext_spec.pitch_mm;
    let z_max_interior = ext_spec.pitch_mm * ext_spec.turns - 0.25 * ext_spec.pitch_mm;
    let mut min_crest_bvh_dist = f64::INFINITY;
    let mut checked_crest = 0usize;
    for &p in &ext_mesh.welded_positions {
        if p[2] >= z_min_interior
            && p[2] <= z_max_interior
            && p[0].hypot(p[1]) >= r_ext_major - 1e-4
            && let Some(cp) = int_bvh.point_distance_sq(p)
        {
            min_crest_bvh_dist = min_crest_bvh_dist.min(cp.distance_sq.sqrt());
            checked_crest += 1;
        }
    }
    assert!(checked_crest > 0);
    // Nearest 3D Euclidean distance from the external crest corner to the 60-deg internal flank
    // is `radial_clr * sin(30°) + (axial_clr / 2) * cos(30°)` = 0.200 * 0.5 + 0.075 * sqrt(3)/2.
    let expected_flank_clr = 0.200 * 0.5 + (0.150 * 0.5) * 3.0_f64.sqrt() * 0.5;
    assert!(
        (min_crest_bvh_dist - expected_flank_clr).abs() < 3e-3,
        "TriangleBvh minimum crest-to-flank clearance {min_crest_bvh_dist} does not match expected {expected_flank_clr:.5} mm"
    );

    let (e1, e2) = orthonormal_basis_from_normal(ext_spec.axis_dir)?;
    let mut min_ray_radial_clr = f64::INFINITY;
    let mut min_ray_minor_clr = f64::INFINITY;
    let mut ray_pairs = 0usize;
    for step in 2..14 {
        let frac = (step as f64) / 16.0;
        let theta = TAU * ext_spec.turns * frac;
        let (sin_t, cos_t) = theta.sin_cos();
        let dir = [
            cos_t * e1[0] + sin_t * e2[0],
            cos_t * e1[1] + sin_t * e2[1],
            cos_t * e1[2] + sin_t * e2[2],
        ];
        let z = ext_spec.pitch_mm * ext_spec.turns * frac;
        let eh = ext_bvh.ray_intersect_all([0.0, 0.0, z], dir, 0.0, 10.0, 1e-6, 1e-6);
        let ih = int_bvh.ray_intersect_all([0.0, 0.0, z], dir, 0.0, 10.0, 1e-6, 1e-6);
        if let (Some(ext_out), Some(int_out)) = (
            eh.iter().map(|h| h.t).max_by(f64::total_cmp),
            ih.iter().map(|h| h.t).max_by(f64::total_cmp),
        ) {
            min_ray_radial_clr = min_ray_radial_clr.min(int_out - ext_out);
            if let (Some(ext_in), Some(int_in)) = (
                eh.iter().map(|h| h.t).min_by(f64::total_cmp),
                ih.iter().map(|h| h.t).min_by(f64::total_cmp),
            ) {
                min_ray_minor_clr = min_ray_minor_clr.min(int_in - ext_in);
            }
            ray_pairs += 1;
        }
    }
    assert!(ray_pairs > 0);
    assert!(
        (min_ray_radial_clr - 0.200).abs() < 3e-3,
        "TriangleBvh minimum radial major ray clearance {min_ray_radial_clr} does not match 0.200 mm"
    );
    assert!(
        (min_ray_minor_clr - 0.200).abs() < 3e-3,
        "TriangleBvh minimum radial minor ray clearance {min_ray_minor_clr} does not match 0.200 mm"
    );
    Ok(())
}

#[test]
fn teardrop_horizontal_hole_exact_volume_and_watertight() -> Result<(), Box<dyn std::error::Error>>
{
    let sq = ProfileLoop2d::polygon(&[[0.0, 0.0], [30.0, 0.0], [30.0, 30.0], [0.0, 30.0]])?;
    let blk_prof = Profile2d::xy(sq, Vec::new())?;
    let (block, _) = kernel_extrude(
        &blk_prof,
        ExtrudeConfig::new(30.0, false, OriginFeature::new(1, 0)),
    )?;

    let (out, _) = kernel_teardrop_hole(
        &block,
        [0.0, 15.0, 15.0],
        [1.0, 0.0, 0.0],
        10.0,
        None,
        45.0,
        [0.0, 0.0, 1.0],
        OriginFeature::new(2, 0),
    )?;
    out.validate()?;
    let topo = out.model.check_manifold_and_euler(out.solid)?;
    assert_eq!(topo.genus, 1);
    assert_eq!(topo.euler_characteristic, 0);

    let (mesh, _) = assert_watertight_no_self_intersection(&out.model, out.solid, 0)?;
    let z_peak = mesh
        .welded_positions
        .iter()
        .filter(|p| (p[1] - 15.0).abs() < 0.05 && p[2] > 15.0 && p[2] < 29.0)
        .map(|p| p[2])
        .fold(f64::NEG_INFINITY, f64::max);
    let expected_z_peak = 15.0 + 5.0 * 2.0_f64.sqrt();
    assert!(
        (z_peak - expected_z_peak).abs() < 1e-2,
        "expected teardrop peak at z={expected_z_peak}, got {z_peak}"
    );

    let r = 5.0_f64;
    let expected_removed = 30.0 * r * r * (0.75 * PI + 1.0);
    let actual_removed = 30.0 * 30.0 * 30.0 - out.mass_properties(1.0)?.volume;
    assert!(
        (actual_removed - expected_removed).abs() < 1e-2,
        "teardrop removed volume {actual_removed} differs from analytical {expected_removed}"
    );
    Ok(())
}

#[test]
fn sweep_profile_along_chain_multisegment_square_solid() -> Result<(), Box<dyn std::error::Error>> {
    use cadr::brep::PathSegment3d;

    let sq = ProfileLoop2d::polygon(&[[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])?;
    let profile = Profile2d::xy(sq, Vec::new())?;

    let chain = PathChain::new(vec![
        PathSegment3d::Sketch2d {
            segment: ProfileSegment2d::Line {
                start: [0.0, 0.0],
                end: [20.0, 0.0],
            },
            plane_origin: [0.0, 0.0, 0.0],
            u_axis: [1.0, 0.0, 0.0],
            v_axis: [0.0, 1.0, 0.0],
        },
        PathSegment3d::Sketch2d {
            segment: ProfileSegment2d::Arc {
                center: [20.0, 10.0],
                radius: 10.0,
                start_angle: -FRAC_PI_2,
                sweep: FRAC_PI_2,
            },
            plane_origin: [0.0, 0.0, 0.0],
            u_axis: [1.0, 0.0, 0.0],
            v_axis: [0.0, 1.0, 0.0],
        },
        PathSegment3d::Sketch2d {
            segment: ProfileSegment2d::Line {
                start: [30.0, 10.0],
                end: [30.0, 25.0],
            },
            plane_origin: [0.0, 0.0, 0.0],
            u_axis: [1.0, 0.0, 0.0],
            v_axis: [0.0, 1.0, 0.0],
        },
    ])?;

    let mut model = BrepModel::new();
    let (solid_id, hist) = kernel_sweep_profile_along_chain(&mut model, &profile, &chain, 16)?;
    assert!(!hist.faces.is_empty());
    let ks = KernelSolid::new(model, solid_id)?;
    ks.validate()?;
    let topo = ks.model.check_manifold_and_euler(ks.solid)?;
    assert_eq!(topo.euler_characteristic, 2);
    assert_eq!(topo.genus, 0);

    let props = ks.mass_properties(1.0)?;
    let expected_vol = 4.0 * (20.0 + 5.0 * PI + 15.0);
    let rel_err = (props.volume - expected_vol).abs() / expected_vol;
    assert!(
        rel_err < 0.01,
        "multisegment chain sweep volume rel_err={rel_err} (got {}, expected {expected_vol})",
        props.volume
    );
    Ok(())
}

#[test]
fn is_edge_concave_classifies_box_and_inner_corner_edges() -> Result<(), Box<dyn std::error::Error>>
{
    let sq = ProfileLoop2d::polygon(&[[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]])?;
    let box_prof = Profile2d::xy(sq, Vec::new())?;
    let (plate, _) = kernel_extrude(
        &box_prof,
        ExtrudeConfig::new(10.0, false, OriginFeature::new(1, 0)),
    )?;
    let plate_edges = plate.edge_ids();
    assert_eq!(plate_edges.len(), 12);
    for eid in plate_edges {
        assert!(
            !plate.is_edge_concave(eid)?,
            "box edge {eid:?} must not be concave"
        );
    }

    let l_loop = ProfileLoop2d::polygon(&[
        [0.0, 0.0],
        [20.0, 0.0],
        [20.0, 10.0],
        [10.0, 10.0],
        [10.0, 20.0],
        [0.0, 20.0],
    ])?;
    let l_prof = Profile2d::xy(l_loop, Vec::new())?;
    let (l_solid, _) = kernel_extrude(
        &l_prof,
        ExtrudeConfig::new(10.0, false, OriginFeature::new(2, 0)),
    )?;
    let mut l_concave = 0usize;
    for eid in l_solid.edge_ids() {
        let e = l_solid
            .model
            .edges
            .get(eid)
            .ok_or("missing L-bracket edge")?;
        let pm = e.curve.try_eval(0.5 * (e.t_range.0 + e.t_range.1))?;
        let is_inner = (pm[0] - 10.0).abs() < 1e-6 && (pm[1] - 10.0).abs() < 1e-6;
        let concave = l_solid.is_edge_concave(eid)?;
        assert_eq!(
            concave, is_inner,
            "L-bracket edge at {pm:?}: expected concave={is_inner}, got {concave}"
        );
        if concave {
            l_concave += 1;
        }
    }
    assert_eq!(l_concave, 1);

    let boss_loop = ProfileLoop2d::polygon(&[[5.0, 5.0], [15.0, 5.0], [15.0, 15.0], [5.0, 15.0]])?;
    let boss_prof = Profile2d::new(
        [0.0, 0.0, 8.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        boss_loop,
        Vec::new(),
    )?;
    let (boss, _) = kernel_extrude(
        &boss_prof,
        ExtrudeConfig::new(8.0, false, OriginFeature::new(3, 0)),
    )?;
    let (combined, _) = kernel_boolean(&plate, &boss, BooleanOp::Union)?;
    combined.validate()?;
    let mut boss_concave = 0usize;
    for eid in combined.edge_ids() {
        let e = combined.model.edges.get(eid).ok_or("missing union edge")?;
        let pm = e.curve.try_eval(0.5 * (e.t_range.0 + e.t_range.1))?;
        let on_root = (pm[2] - 10.0).abs() < 1e-6
            && pm[0] >= 5.0 - 1e-6
            && pm[0] <= 15.0 + 1e-6
            && pm[1] >= 5.0 - 1e-6
            && pm[1] <= 15.0 + 1e-6;
        let concave = combined.is_edge_concave(eid)?;
        assert_eq!(
            concave, on_root,
            "union boss edge at {pm:?}: expected concave={on_root}, got {concave}"
        );
        if concave {
            boss_concave += 1;
        }
    }
    assert_eq!(boss_concave, 4);
    Ok(())
}

#[test]
fn kernel_surface_trim_multi_face_target_and_tool_preserves_trimmed_shells()
-> Result<(), Box<dyn std::error::Error>> {
    // Build a 2-face target open shell on z = 0 covering x in [-10, 10], y in [-10, 10].
    let (t_left, _) = kernel_loft_surface(
        &LoftSurfaceSpec {
            body: BodyId(1),
            sections: vec![
                vec![[-10.0, -10.0, 0.0], [0.0, -10.0, 0.0]],
                vec![[-10.0, 10.0, 0.0], [0.0, 10.0, 0.0]],
            ],
            section_sketches: Vec::new(),
            section_edges: Vec::new(),
            start_condition: NurbsLoftEndCondition::Free,
            end_condition: NurbsLoftEndCondition::Free,
            guides: Vec::new(),
            guide_sketches: Vec::new(),
            guide_edges: Vec::new(),
            continuity: BoundaryContinuitySpec::default(),
        },
        OriginFeature::new(1, 0),
    )?;
    let (t_right, _) = kernel_loft_surface(
        &LoftSurfaceSpec {
            body: BodyId(1),
            sections: vec![
                vec![[0.0, -10.0, 0.0], [10.0, -10.0, 0.0]],
                vec![[0.0, 10.0, 0.0], [10.0, 10.0, 0.0]],
            ],
            section_sketches: Vec::new(),
            section_edges: Vec::new(),
            start_condition: NurbsLoftEndCondition::Free,
            end_condition: NurbsLoftEndCondition::Free,
            guides: Vec::new(),
            guide_sketches: Vec::new(),
            guide_edges: Vec::new(),
            continuity: BoundaryContinuitySpec::default(),
        },
        OriginFeature::new(2, 0),
    )?;
    let (target_2face, _, _) = kernel_surface_knit(
        &[&t_left, &t_right],
        &SurfaceKnitSpec {
            body: BodyId(1),
            source_bodies: vec![BodyId(1)],
            tolerance_mm: 0.01,
            fill_holes: false,
            consume_sources: true,
        },
        OriginFeature::new(3, 0),
    )?;
    assert_eq!(target_2face.face_ids().len(), 2);

    // Build a 2-face intersecting tool open shell on y = 0 covering x in [-10, 10], z in [-5, 5]
    // with +Y surface normal (`du = +X`, `dv = -Z` -> `du x dv = +Y`).
    let (tool_left, _) = kernel_loft_surface(
        &LoftSurfaceSpec {
            body: BodyId(2),
            sections: vec![
                vec![[-10.0, 0.0, 5.0], [0.0, 0.0, 5.0]],
                vec![[-10.0, 0.0, -5.0], [0.0, 0.0, -5.0]],
            ],
            section_sketches: Vec::new(),
            section_edges: Vec::new(),
            start_condition: NurbsLoftEndCondition::Free,
            end_condition: NurbsLoftEndCondition::Free,
            guides: Vec::new(),
            guide_sketches: Vec::new(),
            guide_edges: Vec::new(),
            continuity: BoundaryContinuitySpec::default(),
        },
        OriginFeature::new(4, 0),
    )?;
    let (tool_right, _) = kernel_loft_surface(
        &LoftSurfaceSpec {
            body: BodyId(2),
            sections: vec![
                vec![[0.0, 0.0, 5.0], [10.0, 0.0, 5.0]],
                vec![[0.0, 0.0, -5.0], [10.0, 0.0, -5.0]],
            ],
            section_sketches: Vec::new(),
            section_edges: Vec::new(),
            start_condition: NurbsLoftEndCondition::Free,
            end_condition: NurbsLoftEndCondition::Free,
            guides: Vec::new(),
            guide_sketches: Vec::new(),
            guide_edges: Vec::new(),
            continuity: BoundaryContinuitySpec::default(),
        },
        OriginFeature::new(5, 0),
    )?;
    let (tool_2face, _, _) = kernel_surface_knit(
        &[&tool_left, &tool_right],
        &SurfaceKnitSpec {
            body: BodyId(2),
            source_bodies: vec![BodyId(2)],
            tolerance_mm: 0.01,
            fill_holes: false,
            consume_sources: true,
        },
        OriginFeature::new(6, 0),
    )?;
    assert_eq!(tool_2face.face_ids().len(), 2);

    let (trimmed, _) = kernel_surface_trim(
        &target_2face,
        &tool_2face,
        &SurfaceTrimSpec {
            target_body: BodyId(1),
            tool_body: BodyId(2),
            keep_target_positive: true,
            keep_tool_positive: true,
            keep_tool: true,
            consume_tool: true,
            tolerance_mm: 0.01,
        },
        OriginFeature::new(7, 0),
    )?;
    trimmed.validate_open_shell()?;
    assert_eq!(
        trimmed.face_ids().len(),
        4,
        "expected both target faces (trimmed to y>=0) and both tool faces (trimmed to z>=0)"
    );
    let solid_rec = trimmed
        .model
        .solids
        .get(trimmed.solid)
        .ok_or("missing trimmed solid")?;
    for sh_id in
        std::iter::once(solid_rec.outer_shell).chain(solid_rec.inner_shells.iter().copied())
    {
        let sh = trimmed
            .model
            .shells
            .get(sh_id)
            .ok_or("missing trimmed shell")?;
        assert!(!sh.faces.is_empty());
        assert_eq!(
            partition_connected_face_components(&trimmed.model, &sh.faces).len(),
            1,
            "trimmed shell {sh_id:?} must be edge-connected"
        );
    }

    let verts = trimmed.vertex_ids();
    assert!(!verts.is_empty());
    let mut max_y = f64::NEG_INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    for vid in verts {
        let p = trimmed
            .model
            .vertices
            .get(vid)
            .ok_or("missing vertex in trimmed open shell")?
            .point;
        assert!(
            p[1] >= -1e-4 || p[2] >= -1e-4,
            "unexpected vertex outside trimmed positive region: {p:?}"
        );
        max_y = max_y.max(p[1]);
        max_z = max_z.max(p[2]);
    }
    for eid in trimmed.edge_ids() {
        let edge = trimmed
            .model
            .edges
            .get(eid)
            .ok_or("missing edge in trimmed open shell")?;
        let (t0, t1) = edge.t_range;
        for step in 0..=4 {
            let t = t0 + (t1 - t0) * ((step as f64) / 4.0);
            let p = edge.curve.try_eval(t)?;
            assert!(
                p[1] >= -1e-4 || p[2] >= -1e-4,
                "unexpected edge point outside trimmed positive region: {p:?}"
            );
        }
    }
    assert!(max_y > 5.0, "expected trimmed target to extend to y > 5");
    assert!(max_z > 2.5, "expected trimmed tool to extend to z > 2.5");
    Ok(())
}

#[test]
fn kernel_loft_surface_continuity_g0_g1_g2_produce_distinct_valid_geometry()
-> Result<(), Box<dyn std::error::Error>> {
    let sections = vec![
        vec![[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        vec![[0.0, 5.0, 4.0], [5.0, 5.0, 4.0], [10.0, 5.0, 4.0]],
        vec![[0.0, 10.0, 0.0], [5.0, 10.0, 0.0], [10.0, 10.0, 0.0]],
    ];
    let mut surfaces = Vec::new();
    for (idx, cont) in [
        BoundaryContinuitySpec::G0,
        BoundaryContinuitySpec::G1,
        BoundaryContinuitySpec::G2,
    ]
    .into_iter()
    .enumerate()
    {
        let (ks, _) = kernel_loft_surface(
            &LoftSurfaceSpec {
                body: BodyId(1),
                sections: sections.clone(),
                section_sketches: Vec::new(),
                section_edges: Vec::new(),
                start_condition: NurbsLoftEndCondition::Free,
                end_condition: NurbsLoftEndCondition::Free,
                guides: Vec::new(),
                guide_sketches: Vec::new(),
                guide_edges: Vec::new(),
                continuity: cont,
            },
            OriginFeature::new(10 + idx as u64, 0),
        )?;
        ks.validate_open_shell()?;
        let fid = ks.face_ids()[0];
        let face = ks.model.faces.get(fid).ok_or("missing loft face")?;
        let Surface::Nurbs(ref ns) = face.surface else {
            return Err("expected NURBS loft face".into());
        };
        let (u0, u1) = ns.domain_u();
        let (v0, v1) = ns.domain_v();
        let p_q = ns.eval(0.5 * (u0 + u1), v0 + 0.25 * (v1 - v0))?;
        surfaces.push((ns.degree_v(), p_q[2]));
    }
    assert_eq!(surfaces[0].0, 1, "G0 loft must have degree_v == 1");
    assert_eq!(surfaces[1].0, 3, "G1 loft must have degree_v == 3");
    assert_eq!(surfaces[2].0, 5, "G2 loft must have degree_v == 5");
    assert!(
        (surfaces[0].1 - surfaces[1].1).abs() > 1e-3,
        "expected G0 and G1 loft quarter-span Z to differ: {} vs {}",
        surfaces[0].1,
        surfaces[1].1
    );
    assert!(
        (surfaces[1].1 - surfaces[2].1).abs() > 1e-4,
        "expected G1 and G2 loft quarter-span Z to differ: {} vs {}",
        surfaces[1].1,
        surfaces[2].1
    );
    Ok(())
}

#[test]
fn kernel_sweep_surface_continuity_g0_g1_g2_produce_distinct_valid_geometry()
-> Result<(), Box<dyn std::error::Error>> {
    let profile = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 4.0], [0.0, 0.0, 8.0]];
    let rail = vec![
        [0.0, 0.0, 0.0],
        [5.0, 4.0, 0.0],
        [10.0, 0.0, 0.0],
        [15.0, -4.0, 0.0],
        [20.0, 0.0, 0.0],
    ];
    let mut results = Vec::new();
    for (idx, cont) in [
        BoundaryContinuitySpec::G0,
        BoundaryContinuitySpec::G1,
        BoundaryContinuitySpec::G2,
    ]
    .into_iter()
    .enumerate()
    {
        let (ks, _) = kernel_sweep_surface(
            &SweepSurfaceSpec {
                body: BodyId(1),
                profile_points: profile.clone(),
                profile_sketch: None,
                profile_edge: None,
                rail_points: rail.clone(),
                rail_sketch: None,
                rail_edge: None,
                rail2_points: None,
                rail2_sketch: None,
                rail2_edge: None,
                spine_samples: 0,
                tolerance_mm: 1e-2,
                continuity: cont,
            },
            OriginFeature::new(20 + idx as u64, 0),
        )?;
        ks.validate_open_shell()?;
        let fid = ks.face_ids()[0];
        let face = ks.model.faces.get(fid).ok_or("missing sweep face")?;
        let Surface::Nurbs(ref ns) = face.surface else {
            return Err("expected NURBS sweep face".into());
        };
        let (u0, u1) = ns.domain_u();
        let (v0, v1) = ns.domain_v();
        let p_mid = ns.eval(0.5 * (u0 + u1), v0 + 0.37 * (v1 - v0))?;
        results.push((ns.degree_v(), p_mid));
    }
    assert_eq!(results[0].0, 1, "G0 sweep must have degree_v == 1");
    assert_eq!(results[1].0, 3, "G1 sweep must have degree_v == 3");
    assert_eq!(results[2].0, 5, "G2 sweep must have degree_v == 5");
    assert!(
        norm3(sub3(results[0].1, results[1].1)) > 1e-4,
        "expected G0 and G1 sweep geometry to differ"
    );
    assert!(
        norm3(sub3(results[1].1, results[2].1)) > 1e-6,
        "expected G1 and G2 sweep geometry to differ"
    );
    Ok(())
}

#[test]
fn kernel_offset_solid_supports_open_surface_shell() -> Result<(), Box<dyn std::error::Error>> {
    let (open_sheet, _) = kernel_loft_surface(
        &LoftSurfaceSpec {
            body: BodyId(1),
            sections: vec![
                vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
                vec![[0.0, 8.0, 0.0], [10.0, 8.0, 0.0]],
            ],
            section_sketches: Vec::new(),
            section_edges: Vec::new(),
            start_condition: NurbsLoftEndCondition::Free,
            end_condition: NurbsLoftEndCondition::Free,
            guides: Vec::new(),
            guide_sketches: Vec::new(),
            guide_edges: Vec::new(),
            continuity: BoundaryContinuitySpec::G2,
        },
        OriginFeature::new(30, 0),
    )?;
    open_sheet.validate_open_shell()?;
    let (offset_sheet, _) = kernel_offset_solid(&open_sheet, 2.0)?;
    offset_sheet.validate_open_shell()?;
    let (thick, _) = kernel_thicken(
        &offset_sheet,
        &ThickenSpec {
            body: BodyId(1),
            thickness_mm: 3.0,
            symmetric: false,
            tolerance_mm: 1e-2,
        },
        OriginFeature::new(31, 0),
    )?;
    thick.validate()?;
    let props = thick.mass_properties(1.0)?;
    assert!((props.volume - 240.0).abs() < 1e-2);
    Ok(())
}

#[test]
fn kernel_thicken_curved_loft_after_knit_completes_valid_solid()
-> Result<(), Box<dyn std::error::Error>> {
    let (loft, _) = kernel_loft_surface(
        &LoftSurfaceSpec {
            body: BodyId(1),
            sections: vec![
                vec![
                    [0.0, 0.0, 0.0],
                    [10.0, 0.0, 0.0],
                    [20.0, 0.0, 0.0],
                    [22.5, 5.0, 0.0],
                    [25.0, 10.0, 0.0],
                ],
                vec![
                    [0.0, 0.0, 20.0],
                    [10.0, 0.0, 20.0],
                    [20.0, 0.0, 20.0],
                    [22.5, 5.0, 20.0],
                    [25.0, 10.0, 20.0],
                ],
            ],
            section_sketches: Vec::new(),
            section_edges: Vec::new(),
            start_condition: NurbsLoftEndCondition::Free,
            end_condition: NurbsLoftEndCondition::Free,
            guides: Vec::new(),
            guide_sketches: Vec::new(),
            guide_edges: Vec::new(),
            continuity: BoundaryContinuitySpec::G2,
        },
        OriginFeature::new(32, 0),
    )?;
    let (knitted, is_closed, _) = kernel_surface_knit(
        &[&loft],
        &SurfaceKnitSpec {
            body: BodyId(1),
            source_bodies: vec![BodyId(1)],
            tolerance_mm: 0.05,
            fill_holes: false,
            consume_sources: true,
        },
        OriginFeature::new(33, 0),
    )?;
    assert!(!is_closed);
    knitted.validate_open_shell()?;

    let (thick, _) = kernel_thicken(
        &knitted,
        &ThickenSpec {
            body: BodyId(1),
            thickness_mm: 2.0,
            symmetric: false,
            tolerance_mm: 1e-2,
        },
        OriginFeature::new(34, 0),
    )?;
    thick.validate()?;
    assert_eq!(thick.topology_counts(), (8, 12, 6));
    let props = thick.mass_properties(1.0)?;
    assert!(props.volume > 800.0 && props.volume < 2000.0);
    Ok(())
}
