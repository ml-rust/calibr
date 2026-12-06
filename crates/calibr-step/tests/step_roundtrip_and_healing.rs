//! Integration tests for STEP AP214/AP242 round-trips, unit conversion, colors, assemblies,
//! tolerant vendor healing, and adversarial cycle/fuzz resistance.

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

use cadr::brep::{
    BrepModel, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, ProfileSegment2d,
    extrude_profile, fillet_edges, make_cone, make_sphere, make_torus,
};
use cadr::nurbs::NurbsCurve2d;
use calibr_step::{
    StepBody, StepBodyKind, StepError, StepExportConfig, StepImportConfig, StepLengthUnit,
    StepPlacement, StepProtocol, StepRgb, export_solid_step, export_step, import_step,
};

fn assert_roundtrip_solid(
    model: &BrepModel,
    solid: cadr::brep::SolidId,
    protocol: StepProtocol,
    tol: f64,
) -> Result<(), StepError> {
    let orig_props = model.mass_properties(solid, 1.0)?;
    let exp_cfg = StepExportConfig {
        protocol,
        unit: StepLengthUnit::Millimetre,
        name: "roundtrip_part".to_string(),
        author: "calibr_test".to_string(),
        organization: "calibr".to_string(),
    };
    let step_text = export_solid_step(model, solid, &exp_cfg)?;
    let doc = import_step(&step_text, &StepImportConfig::default())?;
    assert_eq!(doc.protocol, protocol);
    assert_eq!(doc.source_unit, StepLengthUnit::Millimetre);
    assert_eq!(doc.bodies.len(), 1);
    let StepBodyKind::ClosedSolid(imp_solid) = doc.bodies[0].kind else {
        return Err(StepError::Healing(
            "expected ClosedSolid after round-trip".to_string(),
        ));
    };

    let _ = doc.model.check_manifold_and_euler(imp_solid)?;
    let _ = doc.model.validate_tolerances(imp_solid)?;
    let imp_props = doc.model.mass_properties(imp_solid, 1.0)?;

    let vol_err = (imp_props.volume - orig_props.volume).abs();
    let area_err = (imp_props.surface_area - orig_props.surface_area).abs();
    assert!(
        vol_err < tol,
        "volume mismatch ({protocol:?}): orig={}, imp={}, err={vol_err}",
        orig_props.volume,
        imp_props.volume
    );
    assert!(
        area_err < tol,
        "surface area mismatch ({protocol:?}): orig={}, imp={}, err={area_err}",
        orig_props.surface_area,
        imp_props.surface_area
    );
    Ok(())
}

#[test]
fn roundtrip_box_plate_hole_and_revolved_primitives_ap214_and_ap242() -> Result<(), StepError> {
    for protocol in [StepProtocol::Ap214, StepProtocol::Ap242] {
        // 1. Box.
        let mut box_model = BrepModel::new();
        let box_solid = box_model.make_box([1.0, -2.0, 3.0], [10.0, 20.0, 30.0])?;
        assert_roundtrip_solid(&box_model, box_solid, protocol, 1e-6)?;

        // 2. Plate with circular through-hole (plane + cylinder + inner loop).
        let outer = ProfileLoop2d::polygon(&[[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]])?;
        let hole = ProfileLoop2d::circle([10.0, 5.0], 2.5)?;
        let plate_prof = Profile2d::xy(outer, vec![hole])?;
        let mut plate_model = BrepModel::new();
        let (plate_solid, _) = extrude_profile(
            &mut plate_model,
            &plate_prof,
            ExtrudeConfig::new(5.0, false, OriginFeature::new(1, 0)),
        )?;
        assert_roundtrip_solid(&plate_model, plate_solid, protocol, 1e-6)?;

        // 3. Revolved cone.
        let (cone_model, cone_solid) = make_cone(2.25, 5.5)?;
        assert_roundtrip_solid(&cone_model, cone_solid, protocol, 1e-6)?;

        // 4. Revolved sphere.
        let (sph_model, sph_solid) = make_sphere(2.75)?;
        assert_roundtrip_solid(&sph_model, sph_solid, protocol, 1e-6)?;

        // 5. Revolved torus.
        let (tor_model, tor_solid) = make_torus(4.5, 1.35)?;
        assert_roundtrip_solid(&tor_model, tor_solid, protocol, 1e-6)?;
    }
    Ok(())
}

#[test]
fn roundtrip_filleted_box_with_corner_sphere_and_nurbs_cam_solid() -> Result<(), StepError> {
    // Filleted box (3 orthogonal edges meeting at origin -> Cylinder + Sphere corner + Plane).
    let l = 6.0_f64;
    let mut fil_model = BrepModel::new();
    let box_solid = fil_model.make_box([0.0, 0.0, 0.0], [l, l, l])?;
    let mut corner_vid = None;
    for (vid, v) in fil_model.vertices.iter() {
        if v.point[0].abs() < 1e-12 && v.point[1].abs() < 1e-12 && v.point[2].abs() < 1e-12 {
            corner_vid = Some(vid);
            break;
        }
    }
    let cv =
        corner_vid.ok_or_else(|| StepError::Export("missing box origin vertex".to_string()))?;
    let corner_edges: Vec<_> = fil_model
        .edges
        .iter()
        .filter_map(|(eid, e)| (e.start == cv || e.end == cv).then_some(eid))
        .collect();
    let (filleted_solid, _) = fillet_edges(&mut fil_model, box_solid, &corner_edges, 0.6)?;
    assert_roundtrip_solid(&fil_model, filleted_solid, StepProtocol::Ap242, 1e-6)?;

    // NURBS extruded cam solid built from a closed cubic B-spline lobe profile.
    let n_pts = 17usize;
    let mut cam_pts = Vec::with_capacity(n_pts);
    for k in 0..n_pts {
        let theta = if k + 1 == n_pts {
            0.0
        } else {
            TAU * ((k as f64) / ((n_pts - 1) as f64))
        };
        let r = 4.0 + 0.8 * theta.cos() + 0.25 * (2.0 * theta).cos();
        cam_pts.push([r * theta.cos(), r * theta.sin()]);
    }
    let cam_nc = NurbsCurve2d::interpolate(&cam_pts, 3)?;
    let cam_loop = ProfileLoop2d::from_segments(vec![ProfileSegment2d::Nurbs(cam_nc)])?;
    let cam_prof = Profile2d::xy(cam_loop, Vec::new())?;
    let mut cam_model = BrepModel::new();
    let (cam_solid, _) = extrude_profile(
        &mut cam_model,
        &cam_prof,
        ExtrudeConfig::new(5.0, false, OriginFeature::new(2, 0)),
    )?;
    assert_roundtrip_solid(&cam_model, cam_solid, StepProtocol::Ap214, 1e-6)?;
    assert_roundtrip_solid(&cam_model, cam_solid, StepProtocol::Ap242, 1e-6)?;
    Ok(())
}

#[test]
fn inch_unit_conversion_and_export_determinism() -> Result<(), StepError> {
    let mut model = BrepModel::new();
    let inch_cube = model.make_box([0.0, 0.0, 0.0], [25.4, 25.4, 25.4])?;
    let cfg = StepExportConfig {
        protocol: StepProtocol::Ap214,
        unit: StepLengthUnit::Inch,
        name: "one_inch_cube".to_string(),
        author: "engineer".to_string(),
        organization: "calibr".to_string(),
    };

    let step_a = export_solid_step(&model, inch_cube, &cfg)?;
    let step_b = export_solid_step(&model, inch_cube, &cfg)?;
    assert_eq!(step_a, step_b);
    assert!(step_a.contains("CONVERSION_BASED_UNIT('INCH'"));

    // Import into default Millimetre target -> 25.4^3 mm^3.
    let doc_mm = import_step(&step_a, &StepImportConfig::default())?;
    assert_eq!(doc_mm.source_unit, StepLengthUnit::Inch);
    let StepBodyKind::ClosedSolid(solid_mm) = doc_mm.bodies[0].kind else {
        return Err(StepError::Healing("expected closed inch cube".to_string()));
    };
    let props_mm = doc_mm.model.mass_properties(solid_mm, 1.0)?;
    assert!((props_mm.volume - 25.4_f64.powi(3)).abs() < 1e-6);
    assert!((props_mm.surface_area - 6.0 * 25.4 * 25.4).abs() < 1e-6);

    // Import into Inch target -> 1.0 in^3.
    let doc_in = import_step(
        &step_a,
        &StepImportConfig {
            target_unit: StepLengthUnit::Inch,
            ..StepImportConfig::default()
        },
    )?;
    let StepBodyKind::ClosedSolid(solid_in) = doc_in.bodies[0].kind else {
        return Err(StepError::Healing("expected closed inch cube".to_string()));
    };
    let props_in = doc_in.model.mass_properties(solid_in, 1.0)?;
    assert!((props_in.volume - 1.0).abs() < 1e-6);
    assert!((props_in.surface_area - 6.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn roundtrip_rgb_colors_and_multibody_assembly_placement() -> Result<(), StepError> {
    let mut model = BrepModel::new();
    let s1 = model.make_box([0.0, 0.0, 0.0], [2.0, 3.0, 4.0])?;
    let s2 = model.make_cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.5, 5.0)?;

    let first_face = model
        .solids
        .get(s1)
        .and_then(|s| model.shells.get(s.outer_shell))
        .and_then(|sh| sh.faces.first().copied())
        .ok_or_else(|| StepError::Export("missing box face".to_string()))?;

    let mut face_colors = BTreeMap::new();
    face_colors.insert(first_face, StepRgb::new(0.1, 0.85, 0.25));

    let pl1 = StepPlacement::from_axis2([10.0, -5.0, 2.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]);
    let pl2 = StepPlacement::from_axis2([0.0, 25.0, -4.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]);

    let bodies = vec![
        StepBody {
            name: "block".to_string(),
            kind: StepBodyKind::ClosedSolid(s1),
            color: Some(StepRgb::new(0.75, 0.2, 0.15)),
            face_colors,
            placement: pl1,
        },
        StepBody {
            name: "pin".to_string(),
            kind: StepBodyKind::ClosedSolid(s2),
            color: Some(StepRgb::new(0.2, 0.3, 0.9)),
            face_colors: BTreeMap::new(),
            placement: pl2,
        },
    ];

    let step_txt = export_step(&model, &bodies, &StepExportConfig::default())?;
    let doc = import_step(&step_txt, &StepImportConfig::default())?;

    assert_eq!(doc.bodies.len(), 2);
    assert_eq!(doc.bodies[0].color, Some(StepRgb::new(0.75, 0.2, 0.15)));
    assert_eq!(doc.bodies[0].face_colors.len(), 1);
    let (_, &fc_rgb) = doc.bodies[0]
        .face_colors
        .iter()
        .next()
        .ok_or_else(|| StepError::Healing("missing imported face color".to_string()))?;
    assert!((fc_rgb.g - 0.85).abs() < 1e-12);
    assert_eq!(doc.bodies[1].color, Some(StepRgb::new(0.2, 0.3, 0.9)));

    for (row_a, row_b) in doc.bodies[0].placement.matrix.iter().zip(pl1.matrix.iter()) {
        for (a, b) in row_a.iter().zip(row_b.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }
    for (row_a, row_b) in doc.bodies[1].placement.matrix.iter().zip(pl2.matrix.iter()) {
        for (a, b) in row_a.iter().zip(row_b.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }
    assert_eq!(doc.assembly.len(), 1);
    assert_eq!(doc.assembly[0].children.len(), 2);
    assert_eq!(doc.assembly[0].children[0].body_index, Some(0));
    assert_eq!(doc.assembly[0].children[1].body_index, Some(1));
    Ok(())
}

fn alloc_id(id: &mut u64) -> u64 {
    let cur = *id;
    *id += 1;
    cur
}

fn push_quad(
    id: &mut u64,
    data: &mut String,
    pts: [[f64; 3]; 4],
    n: [f64; 3],
    u_dir: [f64; 3],
) -> u64 {
    let mut vids = [0u64; 4];
    for (slot, &pt) in vids.iter_mut().zip(pts.iter()) {
        let cp = alloc_id(id);
        data.push_str(&format!(
            "#{cp} = CARTESIAN_POINT('', ({:?}, {:?}, {:?}));\n",
            pt[0], pt[1], pt[2]
        ));
        let vp = alloc_id(id);
        data.push_str(&format!("#{vp} = VERTEX_POINT('', #{cp});\n"));
        *slot = vp;
    }
    let mut oids = [0u64; 4];
    for (i, oid_slot) in oids.iter_mut().enumerate() {
        let p0 = pts[i];
        let p1 = pts[(i + 1) % 4];
        let d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let cp = alloc_id(id);
        data.push_str(&format!(
            "#{cp} = CARTESIAN_POINT('', ({:?}, {:?}, {:?}));\n",
            p0[0], p0[1], p0[2]
        ));
        let dir = alloc_id(id);
        data.push_str(&format!(
            "#{dir} = DIRECTION('', ({:?}, {:?}, {:?}));\n",
            d[0] / len,
            d[1] / len,
            d[2] / len
        ));
        let vec_id = alloc_id(id);
        data.push_str(&format!("#{vec_id} = VECTOR('', #{dir}, 1.0);\n"));
        let line = alloc_id(id);
        data.push_str(&format!("#{line} = LINE('', #{cp}, #{vec_id});\n"));
        let ec = alloc_id(id);
        data.push_str(&format!(
            "#{ec} = EDGE_CURVE('', #{}, #{}, #{line}, .T.);\n",
            vids[i],
            vids[(i + 1) % 4]
        ));
        let oe = alloc_id(id);
        data.push_str(&format!("#{oe} = ORIENTED_EDGE('', *, *, #{ec}, .T.);\n"));
        *oid_slot = oe;
    }
    let el = alloc_id(id);
    data.push_str(&format!(
        "#{el} = EDGE_LOOP('', (#{}, #{}, #{}, #{}));\n",
        oids[0], oids[1], oids[2], oids[3]
    ));
    let fb = alloc_id(id);
    data.push_str(&format!("#{fb} = FACE_OUTER_BOUND('', #{el}, .T.);\n"));

    let orig = alloc_id(id);
    data.push_str(&format!(
        "#{orig} = CARTESIAN_POINT('', ({:?}, {:?}, {:?}));\n",
        pts[0][0], pts[0][1], pts[0][2]
    ));
    let ndir = alloc_id(id);
    data.push_str(&format!(
        "#{ndir} = DIRECTION('', ({:?}, {:?}, {:?}));\n",
        n[0], n[1], n[2]
    ));
    let udir = alloc_id(id);
    data.push_str(&format!(
        "#{udir} = DIRECTION('', ({:?}, {:?}, {:?}));\n",
        u_dir[0], u_dir[1], u_dir[2]
    ));
    let ax = alloc_id(id);
    data.push_str(&format!(
        "#{ax} = AXIS2_PLACEMENT_3D('', #{orig}, #{ndir}, #{udir});\n"
    ));
    let pl = alloc_id(id);
    data.push_str(&format!("#{pl} = PLANE('', #{ax});\n"));
    let face = alloc_id(id);
    data.push_str(&format!(
        "#{face} = ADVANCED_FACE('', (#{fb}), #{pl}, .T.);\n"
    ));
    face
}

fn build_step_box_faces_raw(
    dims: [f64; 3],
    include_top: bool,
    top_z_gap: f64,
    include_sliver: bool,
) -> String {
    let [lx, ly, lz] = dims;
    let zt = lz + top_z_gap;
    let mut id = 1u64;
    let mut data = String::new();

    let mut faces = vec![
        push_quad(
            &mut id,
            &mut data,
            [
                [0.0, 0.0, 0.0],
                [0.0, ly, 0.0],
                [lx, ly, 0.0],
                [lx, 0.0, 0.0],
            ],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
        ),
        push_quad(
            &mut id,
            &mut data,
            [
                [0.0, 0.0, 0.0],
                [lx, 0.0, 0.0],
                [lx, 0.0, lz],
                [0.0, 0.0, lz],
            ],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
        ),
        push_quad(
            &mut id,
            &mut data,
            [[lx, 0.0, 0.0], [lx, ly, 0.0], [lx, ly, lz], [lx, 0.0, lz]],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ),
        push_quad(
            &mut id,
            &mut data,
            [[lx, ly, 0.0], [0.0, ly, 0.0], [0.0, ly, lz], [lx, ly, lz]],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ),
        push_quad(
            &mut id,
            &mut data,
            [
                [0.0, ly, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, lz],
                [0.0, ly, lz],
            ],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ),
    ];
    if include_top {
        faces.push(push_quad(
            &mut id,
            &mut data,
            [[0.0, 0.0, zt], [lx, 0.0, zt], [lx, ly, zt], [0.0, ly, zt]],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ));
    }
    if include_sliver {
        faces.push(push_quad(
            &mut id,
            &mut data,
            [
                [0.0, 0.0, 0.0],
                [lx, 0.0, 0.0],
                [lx, 1e-11, 0.0],
                [0.0, 1e-11, 0.0],
            ],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ));
    }

    let face_list: Vec<String> = faces.iter().map(|fid| format!("#{fid}")).collect();
    let sh_id = alloc_id(&mut id);
    data.push_str(&format!(
        "#{sh_id} = OPEN_SHELL('', ({}));\n",
        face_list.join(", ")
    ));
    let sbsm_id = alloc_id(&mut id);
    data.push_str(&format!(
        "#{sbsm_id} = SHELL_BASED_SURFACE_MODEL('vendor_part', (#{sh_id}));\n"
    ));

    format!(
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('vendor'), '2;1');\nFILE_NAME('vendor', '2026-01-01T00:00:00', (''), (''), '', '', '');\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n{data}ENDSEC;\nEND-ISO-10303-21;\n"
    )
}

#[test]
fn vendor_healing_sews_002mm_gap_into_watertight_solid() -> Result<(), StepError> {
    let broken = build_step_box_faces_raw([2.0, 3.0, 4.0], true, 0.02, false);
    let doc = import_step(&broken, &StepImportConfig::default())?;

    assert_eq!(doc.bodies.len(), 1);
    assert_eq!(doc.report.closed_solids, 1);
    assert_eq!(doc.report.open_surfaces, 0);
    assert!(doc.report.merged_vertices >= 16);
    assert!(doc.report.merged_edges >= 12);

    let StepBodyKind::ClosedSolid(solid) = doc.bodies[0].kind else {
        return Err(StepError::Healing(
            "expected gapped box to heal into ClosedSolid".to_string(),
        ));
    };
    let _ = doc.model.check_manifold_and_euler(solid)?;
    let _ = doc.model.validate_tolerances(solid)?;
    let props = doc.model.mass_properties(solid, 1.0)?;
    assert!((props.volume - 24.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn open_surface_step_preserved_with_warnings_never_rejected() -> Result<(), StepError> {
    let open_box = build_step_box_faces_raw([2.0, 3.0, 4.0], false, 0.0, false);
    let doc = import_step(&open_box, &StepImportConfig::default())?;

    assert_eq!(doc.bodies.len(), 1);
    assert_eq!(doc.report.closed_solids, 0);
    assert_eq!(doc.report.open_surfaces, 1);
    assert!(matches!(doc.bodies[0].kind, StepBodyKind::OpenSurface(_)));
    assert!(!doc.report.warnings.is_empty());
    Ok(())
}

#[test]
fn sliver_removal_and_missing_pcurve_repair_succeed() -> Result<(), StepError> {
    // 1. Box with an extra 1e-11 mm wide sliver quad face -> sliver filtered, box sewn cleanly.
    let sliver_box = build_step_box_faces_raw([2.0, 3.0, 4.0], true, 0.0, true);
    let doc_box = import_step(&sliver_box, &StepImportConfig::default())?;
    assert_eq!(doc_box.report.removed_slivers, 1);
    assert_eq!(doc_box.report.closed_solids, 1);
    let StepBodyKind::ClosedSolid(box_solid) = doc_box.bodies[0].kind else {
        return Err(StepError::Healing(
            "expected ClosedSolid after sliver removal".to_string(),
        ));
    };
    let box_props = doc_box.model.mass_properties(box_solid, 1.0)?;
    assert!((box_props.volume - 24.0).abs() < 1e-6);

    // 2. Cylinder exported without pcurves (standard STEP) -> re-imported & pcurves rebuilt cleanly.
    let mut cyl_model = BrepModel::new();
    let cyl_solid = cyl_model.make_cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0, 5.0)?;
    let cyl_step = export_solid_step(&cyl_model, cyl_solid, &StepExportConfig::default())?;
    let doc_cyl = import_step(&cyl_step, &StepImportConfig::default())?;
    assert!(doc_cyl.report.repaired_pcurves >= 1);
    let StepBodyKind::ClosedSolid(imp_cyl) = doc_cyl.bodies[0].kind else {
        return Err(StepError::Healing(
            "expected ClosedSolid cylinder".to_string(),
        ));
    };
    let _ = doc_cyl.model.validate_tolerances(imp_cyl)?;
    let cyl_props = doc_cyl.model.mass_properties(imp_cyl, 1.0)?;
    assert!((cyl_props.volume - PI * 4.0 * 5.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn imports_complex_rational_bspline_surface_and_rejects_cycles() -> Result<(), StepError> {
    // Quarter-circle extruded rational quadratic B-spline surface (w_mid = cos(pi/4) = sqrt(2)/2).
    let w_mid = std::f64::consts::FRAC_1_SQRT_2;
    let r = 3.0_f64;
    let h = 2.0_f64;
    let step_rat = format!(
        "ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('rational complex'), '2;1');
FILE_NAME('rat', '2026-01-01T00:00:00', (''), (''), '', '', '');
FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF_1_1_0'));
ENDSEC;
DATA;
#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI., .METRE.) );
#2 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT((#1)) REPRESENTATION_CONTEXT('', '3D') );
#10 = CARTESIAN_POINT('', ({r}, 0., 0.));
#11 = CARTESIAN_POINT('', ({r}, {r}, 0.));
#12 = CARTESIAN_POINT('', (0., {r}, 0.));
#13 = CARTESIAN_POINT('', ({r}, 0., {h}));
#14 = CARTESIAN_POINT('', ({r}, {r}, {h}));
#15 = CARTESIAN_POINT('', (0., {r}, {h}));
#20 = ( BOUNDED_SURFACE() B_SPLINE_SURFACE(2, 1, ((#10, #13), (#11, #14), (#12, #15)), .UNSPECIFIED., .F., .F., .F.) B_SPLINE_SURFACE_WITH_KNOTS((3, 3), (2, 2), (0., 1.), (0., 1.), .UNSPECIFIED.) GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_SURFACE(((1., 1.), ({w_mid}, {w_mid}), (1., 1.))) REPRESENTATION_ITEM('') SURFACE() );
#30 = VERTEX_POINT('', #10);
#31 = VERTEX_POINT('', #12);
#32 = VERTEX_POINT('', #13);
#33 = VERTEX_POINT('', #15);
#40 = ( BOUNDED_CURVE() B_SPLINE_CURVE(2, (#10, #11, #12), .UNSPECIFIED., .F., .F.) B_SPLINE_CURVE_WITH_KNOTS((3, 3), (0., 1.), .UNSPECIFIED.) CURVE() GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_CURVE((1., {w_mid}, 1.)) REPRESENTATION_ITEM('') );
#41 = ( BOUNDED_CURVE() B_SPLINE_CURVE(2, (#13, #14, #15), .UNSPECIFIED., .F., .F.) B_SPLINE_CURVE_WITH_KNOTS((3, 3), (0., 1.), .UNSPECIFIED.) CURVE() GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_CURVE((1., {w_mid}, 1.)) REPRESENTATION_ITEM('') );
#42 = DIRECTION('', (0., 0., 1.));
#43 = VECTOR('', #42, 1.);
#44 = LINE('', #10, #43);
#45 = LINE('', #12, #43);
#50 = EDGE_CURVE('', #30, #31, #40, .T.);
#51 = EDGE_CURVE('', #31, #33, #45, .T.);
#52 = EDGE_CURVE('', #32, #33, #41, .T.);
#53 = EDGE_CURVE('', #30, #32, #44, .T.);
#60 = ORIENTED_EDGE('', *, *, #50, .T.);
#61 = ORIENTED_EDGE('', *, *, #51, .T.);
#62 = ORIENTED_EDGE('', *, *, #52, .F.);
#63 = ORIENTED_EDGE('', *, *, #53, .F.);
#70 = EDGE_LOOP('', (#60, #61, #62, #63));
#71 = FACE_OUTER_BOUND('', #70, .T.);
#80 = ADVANCED_FACE('', (#71), #20, .T.);
#90 = OPEN_SHELL('', (#80));
#91 = SHELL_BASED_SURFACE_MODEL('quarter_cyl', (#90));
ENDSEC;
END-ISO-10303-21;
"
    );

    let doc = import_step(&step_rat, &StepImportConfig::default())?;
    assert_eq!(doc.protocol, StepProtocol::Ap242);
    assert_eq!(doc.bodies.len(), 1);
    let StepBodyKind::OpenSurface(sh) = doc.bodies[0].kind else {
        return Err(StepError::Healing(
            "expected OpenSurface for quarter cylinder".to_string(),
        ));
    };
    let shell = doc
        .model
        .shells
        .get(sh)
        .ok_or_else(|| StepError::Healing("missing shell".to_string()))?;
    assert_eq!(shell.faces.len(), 1);
    let face = doc
        .model
        .faces
        .get(shell.faces[0])
        .ok_or_else(|| StepError::Healing("missing face".to_string()))?;
    let p_mid = face.surface.try_eval(0.5, 0.5)?;
    assert!((p_mid[0].hypot(p_mid[1]) - r).abs() < 1e-12);
    assert!((p_mid[2] - 0.5 * h).abs() < 1e-12);

    // Cyclic entity reference must be rejected cleanly with StepError::CyclicReference.
    let cyclic = "ISO-10303-21;HEADER;FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));ENDSEC;DATA;
#1 = CARTESIAN_POINT('', (0., 0., 0.));
#2 = AXIS2_PLACEMENT_3D('', #1, #3, $);
#3 = DIRECTION('', (0., 0., 1.));
#4 = AXIS2_PLACEMENT_3D('', #1, #5, $);
#5 = DIRECTION('', (1., 0., 0.));
#10 = ( CONVERSION_BASED_UNIT('INCH', #11) LENGTH_UNIT() NAMED_UNIT(*) );
#11 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4), #10);
#13 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT((#10)) );
ENDSEC;END-ISO-10303-21;";
    assert!(matches!(
        import_step(cyclic, &StepImportConfig::default()),
        Err(StepError::CyclicReference(_))
    ));
    Ok(())
}

#[test]
fn importer_fuzz_500_malformed_inputs_never_panics() {
    let mut rng: u64 = 0xD1B5_4A32_D192_ED03;
    let next_u64 = |s: &mut u64| -> u64 {
        *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    let base_step = build_step_box_faces_raw([2.0, 2.0, 2.0], true, 0.0, false);
    let bytes = base_step.as_bytes();
    let cfg = StepImportConfig::default();

    for i in 0..500usize {
        let mut s = String::new();
        match i % 3 {
            0 => {
                let cut = (next_u64(&mut rng) as usize) % (bytes.len() + 1);
                s = String::from_utf8_lossy(&bytes[..cut]).into_owned();
            }
            1 => {
                let mut mutated = bytes.to_vec();
                let n_edits = 1 + ((next_u64(&mut rng) as usize) % 10);
                for _ in 0..n_edits {
                    let pos = (next_u64(&mut rng) as usize) % mutated.len();
                    mutated[pos] = (next_u64(&mut rng) & 0x7F) as u8;
                }
                s = String::from_utf8_lossy(&mutated).into_owned();
            }
            _ => {
                let id_a = 1 + (next_u64(&mut rng) % 4);
                let id_b = 1 + (next_u64(&mut rng) % 4);
                s.push_str(&format!(
                    "ISO-10303-21;HEADER;FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));ENDSEC;DATA;\n\
                     #1=ORIENTED_EDGE('',*,*,#{id_a},.T.);\n\
                     #2=EDGE_CURVE('',#{id_a},#{id_b},#3,.T.);\n\
                     #3=LINE('',#{id_b},#{id_a});\n\
                     #4=ADVANCED_FACE('',(#1),#2,.T.);\n\
                     ENDSEC;END-ISO-10303-21;"
                ));
            }
        }
        let _ = import_step(&s, &cfg);
    }
}
