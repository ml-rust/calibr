//! Analytical integration tests for maker primitives, solid/hole roles,
//! `Group`, `Align`, and `DropToWorkplane`.

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

use cadr::brep::OriginFeature;
use calibr_features::{
    BodyRole, EvaluatorConfig, Text3dSpec, evaluate_document, kernel_text3d,
    text3d_analytical_volume,
};
use calibr_model::{BodyId, CstDocument};

fn assert_rel_close(actual: f64, expected: f64, max_rel_err: f64, label: &str) {
    let denom = expected.abs().max(1.0);
    let rel = (actual - expected).abs() / denom;
    assert!(
        rel < max_rel_err,
        "{label}: actual={actual:.12}, expected={expected:.12}, rel_err={rel:.3e} >= {max_rel_err:.1e}"
    );
}

#[test]
fn primitives_exact_analytical_volumes_and_euler() -> Result<(), Box<dyn std::error::Error>> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"SphereBody\"\n",
        "body 2 \"PointedCone\"\n",
        "body 3 \"FrustumCone\"\n",
        "body 4 \"TorusBody\"\n",
        "body 5 \"WedgeBody\"\n",
        "body 6 \"PrismBody\"\n",
        "body 7 \"TextHi\"\n",
        "body 8 \"TextO\"\n",
        "feature 1 sphere \"f1\" body=1 {\n",
        "    center = [10 mm, 20 mm, 30 mm]\n",
        "    radius = 12 mm\n",
        "}\n",
        "feature 2 cone \"f2\" body=2 {\n",
        "    base_center = [0 mm, 0 mm, 0 mm]\n",
        "    axis = [0, 0, 1]\n",
        "    bottom_radius = 10 mm\n",
        "    top_radius = 0 mm\n",
        "    height = 24 mm\n",
        "}\n",
        "feature 3 cone \"f3\" body=3 {\n",
        "    base_center = [5 mm, -5 mm, 2 mm]\n",
        "    axis = [0, 1, 0]\n",
        "    bottom_radius = 10 mm\n",
        "    top_radius = 4 mm\n",
        "    height = 18 mm\n",
        "}\n",
        "feature 4 torus \"f4\" body=4 {\n",
        "    center = [0 mm, 0 mm, 15 mm]\n",
        "    axis = [0, 0, 1]\n",
        "    major_radius = 20 mm\n",
        "    minor_radius = 5 mm\n",
        "}\n",
        "feature 5 wedge \"f5\" body=5 {\n",
        "    origin = [2 mm, 3 mm, 4 mm]\n",
        "    size_x = 30 mm\n",
        "    size_y = 20 mm\n",
        "    size_z = 15 mm\n",
        "}\n",
        "feature 6 prism \"f6\" body=6 {\n",
        "    center = [0 mm, 0 mm, 0 mm]\n",
        "    radius = 10 mm\n",
        "    sides = 6\n",
        "    height = 25 mm\n",
        "}\n",
        "feature 7 text3d \"f7\" body=7 {\n",
        "    text = \"HI\"\n",
        "    origin = [0 mm, 0 mm, 0 mm]\n",
        "    height_mm = 16 mm\n",
        "    depth_mm = 4 mm\n",
        "}\n",
        "feature 8 text3d \"f8\" body=8 {\n",
        "    text = \"O\"\n",
        "    origin = [0 mm, 0 mm, 0 mm]\n",
        "    height_mm = 14 mm\n",
        "    depth_mm = 5 mm\n",
        "}\n",
    );

    let doc = CstDocument::parse(src)?;
    let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())?;
    assert_eq!(eval.bodies.len(), 8);

    // 1. Sphere: V = 4/3 * pi * r^3, chi = 2
    let b1 = &eval.bodies[&BodyId(1)];
    assert_eq!(b1.role, BodyRole::Solid);
    let rep1 = b1.solid.model.check_manifold_and_euler(b1.solid.solid)?;
    assert_eq!(rep1.euler_characteristic, 2);
    assert_rel_close(
        b1.mass.volume,
        (4.0 / 3.0) * PI * 12.0_f64.powi(3),
        1e-6,
        "sphere",
    );
    let (smin, smax) = b1.solid.bounding_box()?;
    assert_rel_close(smin[0], -2.0, 1e-9, "sphere min x");
    assert_rel_close(smax[2], 42.0, 1e-9, "sphere max z");

    // 2. Pointed cone: V = 1/3 * pi * r^2 * h, chi = 2
    let b2 = &eval.bodies[&BodyId(2)];
    let rep2 = b2.solid.model.check_manifold_and_euler(b2.solid.solid)?;
    assert_eq!(rep2.euler_characteristic, 2);
    assert_rel_close(
        b2.mass.volume,
        (PI / 3.0) * 100.0 * 24.0,
        1e-6,
        "cone pointed",
    );

    // 3. Frustum cone: V = pi * h / 3 * (r1^2 + r1*r2 + r2^2), chi = 2
    let b3 = &eval.bodies[&BodyId(3)];
    let rep3 = b3.solid.model.check_manifold_and_euler(b3.solid.solid)?;
    assert_eq!(rep3.euler_characteristic, 2);
    let v_frustum = (PI * 18.0 / 3.0) * (10.0 * 10.0 + 10.0 * 4.0 + 4.0 * 4.0);
    assert_rel_close(b3.mass.volume, v_frustum, 1e-6, "cone frustum");

    // 4. Torus: V = 2 * pi^2 * R * r^2, chi = 0 (genus 1)
    let b4 = &eval.bodies[&BodyId(4)];
    let rep4 = b4.solid.model.check_manifold_and_euler(b4.solid.solid)?;
    assert_eq!(rep4.euler_characteristic, 0);
    let v_torus = 2.0 * PI * PI * 20.0 * 25.0;
    assert_rel_close(b4.mass.volume, v_torus, 1e-6, "torus");

    // 5. Wedge: V = 0.5 * dx * dy * dz, chi = 2
    let b5 = &eval.bodies[&BodyId(5)];
    let rep5 = b5.solid.model.check_manifold_and_euler(b5.solid.solid)?;
    assert_eq!(rep5.euler_characteristic, 2);
    assert_rel_close(b5.mass.volume, 0.5 * 30.0 * 20.0 * 15.0, 1e-6, "wedge");
    let (wmin, wmax) = b5.solid.bounding_box()?;
    assert_rel_close(wmin[0], 2.0, 1e-9, "wedge min x");
    assert_rel_close(wmax[0], 32.0, 1e-9, "wedge max x");
    assert_rel_close(wmax[1], 23.0, 1e-9, "wedge max y");
    assert_rel_close(wmax[2], 19.0, 1e-9, "wedge max z");

    // 6. Regular hexagonal prism: V = 0.5 * n * R^2 * sin(2*pi/n) * h, chi = 2
    let b6 = &eval.bodies[&BodyId(6)];
    let rep6 = b6.solid.model.check_manifold_and_euler(b6.solid.solid)?;
    assert_eq!(rep6.euler_characteristic, 2);
    let v_prism = 0.5 * 6.0 * 100.0 * (TAU / 6.0).sin() * 25.0;
    assert_rel_close(b6.mass.volume, v_prism, 1e-6, "prism");

    // 7. Multi-character Text3d ("HI"): H's crossbar + baseline bar form 1 enclosed hole -> chi = 0
    let b7 = &eval.bodies[&BodyId(7)];
    let rep7 = b7.solid.model.check_manifold_and_euler(b7.solid.solid)?;
    assert_eq!(rep7.euler_characteristic, 0);
    let v_hi = text3d_analytical_volume("HI", 16.0, 4.0)?;
    assert_rel_close(b7.mass.volume, v_hi, 1e-6, "text3d HI");

    // 8. Single-character Text3d with inner hole ("O"): genus 1 -> chi = 0
    let b8 = &eval.bodies[&BodyId(8)];
    let rep8 = b8.solid.model.check_manifold_and_euler(b8.solid.solid)?;
    assert_eq!(rep8.euler_characteristic, 0);
    let v_o = text3d_analytical_volume("O", 14.0, 5.0)?;
    assert_rel_close(b8.mass.volume, v_o, 1e-6, "text3d O");

    Ok(())
}

#[test]
fn text3d_all_supported_glyphs_are_manifold_with_exact_volume()
-> Result<(), Box<dyn std::error::Error>> {
    let alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.!";
    for (idx, ch) in alphabet.chars().enumerate() {
        let s = ch.to_string();
        let spec = Text3dSpec {
            body: BodyId(1),
            text: s.clone(),
            origin: [0.0, 0.0, 0.0],
            height_mm: 14.0,
            depth_mm: 3.0,
            role: BodyRole::Solid,
        };
        let (solid, _) = kernel_text3d(&spec, OriginFeature::new((idx + 1) as u64, 0))?;
        let rep = solid.model.check_manifold_and_euler(solid.solid)?;
        let expected_v = text3d_analytical_volume(&s, 14.0, 3.0)?;
        assert_rel_close(rep.volume, expected_v, 1e-9, &format!("glyph `{ch}`"));
    }
    Ok(())
}

#[test]
fn maker_five_primitive_solid_hole_group_remix_exact_volume()
-> Result<(), Box<dyn std::error::Error>> {
    // 5 primitives:
    //   1: Box (Solid) 60 x 40 x 20 mm, initially floating at z = 15 -> dropped to z = 0
    //   2: Cylinder (Solid) r = 12 mm, h = 30 mm, initially offset & floating -> dropped to z = 0,
    //      then XY-center aligned with Box -> centered at (30, 20), protrudes 10 mm above Box
    //   3: Cylinder (Hole) r = 5 mm, h = 40 mm centered at (30, 20), z in [-5, 35] (through-bore)
    //   4: Sphere (Hole) r = 6 mm centered at (10, 20, 20) (exact hemisphere pocket on Box top)
    //   5: Prism (Solid) 6-sided, r = 6 mm, h = 12 mm centered at (50, 20, 18) (protrudes 10 mm above Box)
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"BaseBox\"\n",
        "body 2 \"BossCyl\"\n",
        "body 3 \"BoreHole\"\n",
        "body 4 \"DimpleHole\"\n",
        "body 5 \"HexBoss\"\n",
        "feature 1 box \"base_box\" body=1 {\n",
        "    role = \"solid\"\n",
        "    origin = [0 mm, 0 mm, 15 mm]\n",
        "    dx = 60 mm\n",
        "    dy = 40 mm\n",
        "    dz = 20 mm\n",
        "}\n",
        "feature 2 cylinder \"boss_cyl\" body=2 {\n",
        "    role = \"solid\"\n",
        "    plane = \"xy\"\n",
        "    plane_offset = 10 mm\n",
        "    center = [15 mm, 15 mm]\n",
        "    radius = 12 mm\n",
        "    height = 25 mm\n",
        "}\n",
        "feature 3 cylinder \"bore_hole\" body=3 {\n",
        "    role = \"hole\"\n",
        "    plane = \"xy\"\n",
        "    plane_offset = -5 mm\n",
        "    center = [30 mm, 20 mm]\n",
        "    radius = 5 mm\n",
        "    height = 40 mm\n",
        "}\n",
        "feature 4 sphere \"dimple_hole\" body=4 {\n",
        "    role = \"hole\"\n",
        "    center = [10 mm, 20 mm, 20 mm]\n",
        "    radius = 6 mm\n",
        "}\n",
        "feature 5 prism \"hex_boss\" body=5 {\n",
        "    role = \"solid\"\n",
        "    center = [50 mm, 20 mm, 18 mm]\n",
        "    radius = 6 mm\n",
        "    sides = 6\n",
        "    height = 12 mm\n",
        "}\n",
        "feature 6 drop_to_workplane \"drop_box\" body=1 deps=1 {\n",
        "    plane_z = 0 mm\n",
        "}\n",
        "feature 7 drop_to_workplane \"drop_boss\" body=2 deps=2 {\n",
        "    plane_z = 5 mm\n",
        "}\n",
        "feature 8 align \"center_boss\" deps=6,7 {\n",
        "    bodies = [1, 2]\n",
        "    axis_x = \"center\"\n",
        "    axis_y = \"center\"\n",
        "}\n",
        "feature 9 group \"combine_all\" body=1 deps=8,3,4,5 {\n",
        "    target_bodies = [1, 2, 5, 3, 4]\n",
        "    name = \"maker_remix_solid\"\n",
        "}\n",
    );

    let doc = CstDocument::parse(src)?;
    let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())?;

    assert_eq!(eval.bodies.len(), 1);
    let body = &eval.bodies[&BodyId(1)];
    assert_eq!(body.role, BodyRole::Solid);
    assert_eq!(body.name, "maker_remix_solid");

    let rep = body
        .solid
        .model
        .check_manifold_and_euler(body.solid.solid)?;
    assert!(
        rep.euler_characteristic == 0 || rep.euler_characteristic == 2,
        "expected chi == 0 (genus 1 through-hole) or 2, got {}",
        rep.euler_characteristic
    );
    assert_eq!(rep.euler_characteristic, 0);

    let v_box = 60.0 * 40.0 * 20.0;
    let v_cyl_protrusion = PI * 12.0 * 12.0 * 10.0;
    let v_prism_protrusion = 0.5 * 6.0 * 36.0 * (TAU / 6.0).sin() * 10.0;
    let v_bore_removed = PI * 5.0 * 5.0 * 30.0;
    let v_hemisphere_removed = (2.0 / 3.0) * PI * 6.0_f64.powi(3);
    let expected_volume =
        v_box + v_cyl_protrusion + v_prism_protrusion - v_bore_removed - v_hemisphere_removed;

    assert_rel_close(body.mass.volume, expected_volume, 1e-5, "5-primitive remix");

    let (bmin, bmax) = body.solid.bounding_box()?;
    assert_rel_close(bmin[2], 0.0, 1e-9, "remix z_min on workplane");
    assert_rel_close(bmax[2], 30.0, 1e-9, "remix z_max");

    Ok(())
}

#[test]
fn align_and_drop_to_workplane_preserve_roles_and_exact_aabbs()
-> Result<(), Box<dyn std::error::Error>> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"BoxSolid\"\n",
        "body 2 \"SphereHole\"\n",
        "feature 1 box \"b1\" body=1 {\n",
        "    role = \"solid\"\n",
        "    origin = [0 mm, 0 mm, 25 mm]\n",
        "    dx = 20 mm\n",
        "    dy = 10 mm\n",
        "    dz = 10 mm\n",
        "}\n",
        "feature 2 sphere \"b2\" body=2 {\n",
        "    role = \"hole\"\n",
        "    center = [50 mm, 30 mm, 40 mm]\n",
        "    radius = 5 mm\n",
        "}\n",
        "feature 3 drop_to_workplane \"d2\" body=2 deps=2 {\n",
        "    plane_z = 12.5 mm\n",
        "}\n",
        "feature 4 align \"a12\" deps=1,3 {\n",
        "    bodies = [1, 2]\n",
        "    axis_x = \"max\"\n",
        "    axis_y = \"min\"\n",
        "}\n",
    );

    let doc = CstDocument::parse(src)?;
    let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())?;
    assert_eq!(eval.bodies.len(), 2);

    let body1 = &eval.bodies[&BodyId(1)];
    let body2 = &eval.bodies[&BodyId(2)];
    assert_eq!(body1.role, BodyRole::Solid);
    assert_eq!(body2.role, BodyRole::Hole);

    let (min1, max1) = body1.solid.bounding_box()?;
    let (min2, max2) = body2.solid.bounding_box()?;

    // DropToWorkplane placed sphere z_min at 12.5 mm
    assert_rel_close(min2[2], 12.5, 1e-9, "sphere dropped z_min");
    assert_rel_close(max2[2], 22.5, 1e-9, "sphere dropped z_max");

    // AlignMode::Max on X -> both max_x == 55.0
    assert_rel_close(max1[0], 55.0, 1e-9, "box aligned max_x");
    assert_rel_close(max2[0], 55.0, 1e-9, "sphere aligned max_x");

    // AlignMode::Min on Y -> both min_y == 0.0
    assert_rel_close(min1[1], 0.0, 1e-9, "box aligned min_y");
    assert_rel_close(min2[1], 0.0, 1e-9, "sphere aligned min_y");

    Ok(())
}
