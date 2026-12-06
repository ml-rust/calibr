//! End-to-end interchange round-trip and validation tests for `calibr-io`.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use cadr::brep::{
    BrepModel, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, ProfileSegment2d,
    RevolveConfig, TessellationLod, extrude_profile, revolve_profile,
};
use cadr::nurbs::NurbsCurve2d;
use calibr_io::{
    DxfExportConfig, ExportFormat, IoColorRgba, IoError, IoMesh, IoUnit, SvgExportConfig,
    ThreeMfConfig, UrdfJointKind, UrdfJointSpec, UrdfLinkSpec, export_3mf, export_dxf_profiles,
    export_glb, export_obj, export_stl_ascii, export_stl_binary, export_svg_profiles,
    export_urdf_robot, import_3mf, import_dxf_profiles, import_glb, import_obj, import_stl,
};

fn build_plate_with_hole_solid() -> Result<(BrepModel, cadr::brep::SolidId), IoError> {
    let outer = ProfileLoop2d::polygon(&[[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [0.0, 30.0]])?;
    let hole = ProfileLoop2d::circle([20.0, 15.0], 5.0)?;
    let profile = Profile2d::xy(outer, vec![hole])?;
    let mut model = BrepModel::new();
    let (solid, _) = extrude_profile(
        &mut model,
        &profile,
        ExtrudeConfig::new(8.0, false, OriginFeature::new(1, 0)),
    )?;
    Ok((model, solid))
}

fn build_cam_profile_with_hole() -> Result<Profile2d, IoError> {
    let nurbs_top = NurbsCurve2d::from_cartesian_weights(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        &[[10.0, 8.0], [5.0, 11.0], [0.0, 8.0]],
        &[1.0, 1.0, 1.0],
    )?;
    let outer = ProfileLoop2d::from_segments(vec![
        ProfileSegment2d::Line {
            start: [0.0, 0.0],
            end: [10.0, 0.0],
        },
        ProfileSegment2d::Line {
            start: [10.0, 0.0],
            end: [10.0, 4.0],
        },
        ProfileSegment2d::Arc {
            center: [10.0, 6.0],
            radius: 2.0,
            start_angle: -FRAC_PI_2,
            sweep: PI,
        },
        ProfileSegment2d::Nurbs(nurbs_top),
        ProfileSegment2d::Line {
            start: [0.0, 8.0],
            end: [0.0, 0.0],
        },
    ])?;
    let hole = ProfileLoop2d::circle([5.0, 4.0], 1.5)?;
    Ok(Profile2d::xy(outer, vec![hole])?)
}

fn profile_net_area(profile: &Profile2d) -> Result<f64, IoError> {
    let mut area = profile.outer.signed_area()?;
    for hole in &profile.holes {
        area += hole.signed_area()?;
    }
    Ok(area)
}

#[test]
fn export_format_and_unit_conversions() {
    assert_ne!(ExportFormat::Step, ExportFormat::Urdf);
    assert_ne!(ExportFormat::Obj, ExportFormat::Svg);
    assert!((IoUnit::Millimetre.scale_to_mm() - 1.0).abs() < 1e-15);
    assert!((IoUnit::Metre.scale_to_mm() - 1000.0).abs() < 1e-15);
    assert!((IoUnit::Inch.scale_to_mm() - 25.4).abs() < 1e-15);
    assert!((IoUnit::Millimetre.scale_to_m() - 0.001).abs() < 1e-15);
    assert!((IoUnit::Metre.scale_to_m() - 1.0).abs() < 1e-15);
    assert!((IoUnit::Inch.scale_to_m() - 0.0254).abs() < 1e-15);
}

#[test]
fn stl_binary_ascii_roundtrip_and_malformed_checks() -> Result<(), IoError> {
    let (model, plate_solid) = build_plate_with_hole_solid()?;
    let plate_mesh = IoMesh::from_solid(
        "plate_with_hole",
        &model,
        plate_solid,
        TessellationLod::Fine,
        None,
    )?;

    let bin = export_stl_binary(&plate_mesh)?;
    assert_eq!(bin.len(), 84 + 50 * plate_mesh.triangles.len());
    let imported_bin = import_stl(&bin)?;
    assert_eq!(imported_bin.triangles.len(), plate_mesh.triangles.len());
    assert!((imported_bin.signed_volume() - plate_mesh.signed_volume()).abs() < 1e-4);

    // Verify binary-vs-ASCII disambiguation when a binary STL header starts with "solid".
    let mut solid_hdr_bin = bin.clone();
    solid_hdr_bin[0..11].copy_from_slice(b"solid trick");
    let imported_disambig = import_stl(&solid_hdr_bin)?;
    assert_eq!(
        imported_disambig.triangles.len(),
        plate_mesh.triangles.len()
    );
    assert!((imported_disambig.signed_volume() - plate_mesh.signed_volume()).abs() < 1e-4);

    let ascii = export_stl_ascii(&plate_mesh)?;
    let imported_ascii = import_stl(ascii.as_bytes())?;
    assert_eq!(imported_ascii.triangles.len(), plate_mesh.triangles.len());
    assert!((imported_ascii.signed_volume() - plate_mesh.signed_volume()).abs() < 1e-9);

    // Zero-panic malformed/truncated STL checks.
    assert!(matches!(import_stl(&[]), Err(IoError::Parse { .. })));
    assert!(matches!(import_stl(&[0u8; 40]), Err(IoError::Parse { .. })));
    assert!(matches!(
        import_stl(&bin[..bin.len() - 7]),
        Err(IoError::Parse { .. })
    ));
    assert!(matches!(
        import_stl(b"solid broken\n  facet normal 0 0 1\n    outer loop\n      vertex 0 0 0\n"),
        Err(IoError::Parse { .. })
    ));
    assert!(matches!(
        import_stl(b"solid bad\xff\xfe\x00"),
        Err(IoError::Parse { .. })
    ));

    let mut nan_bin = bin;
    nan_bin[96..100].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(matches!(import_stl(&nan_bin), Err(IoError::Parse { .. })));

    Ok(())
}

#[test]
fn obj_multi_object_roundtrip_and_ngon_relative_indices() -> Result<(), IoError> {
    let (mut model, plate_solid) = build_plate_with_hole_solid()?;
    let pin_solid = model.make_box([60.0, 0.0, 0.0], [10.0, 12.0, 14.0])?;

    let plate = IoMesh::from_solid("plate", &model, plate_solid, TessellationLod::Fine, None)?;
    let pin = IoMesh::from_solid("pin", &model, pin_solid, TessellationLod::Fine, None)?;

    let obj_text = export_obj(&[plate.clone(), pin.clone()])?;
    let imported = import_obj(&obj_text)?;
    assert_eq!(imported.len(), 2);
    assert_eq!(imported[0].name, "plate");
    assert_eq!(imported[1].name, "pin");
    assert!(imported[0].normals.is_some());
    assert!(imported[1].normals.is_some());
    assert!((imported[0].signed_volume() - plate.signed_volume()).abs() < 1e-9);
    assert!((imported[1].signed_volume() - pin.signed_volume()).abs() < 1e-9);

    // Test quad n-gon fan triangulation, mixed face syntaxes, and negative relative indices.
    let custom_obj = "\
o quad_panel
v 0 0 0
v 2 0 0
v 2 3 0
v 0 3 0
vt 0 0
vn 0 0 1
f -4/1/-1 -3/1/-1 -2/1/-1 -1/1/-1
";
    let quad_meshes = import_obj(custom_obj)?;
    assert_eq!(quad_meshes.len(), 1);
    assert_eq!(quad_meshes[0].name, "quad_panel");
    assert_eq!(quad_meshes[0].triangles.len(), 2);
    assert!((quad_meshes[0].surface_area() - 6.0).abs() < 1e-12);

    Ok(())
}

#[test]
fn glb_roundtrip_pbr_color_normals_and_validation() -> Result<(), IoError> {
    let mut model = BrepModel::new();
    let box_solid = model.make_box([0.0, 0.0, 0.0], [10.0, 20.0, 30.0])?;
    let color = IoColorRgba::new(0.25, 0.5, 0.75, 1.0);
    let box_mesh = IoMesh::from_solid(
        "housing",
        &model,
        box_solid,
        TessellationLod::Fine,
        Some(color),
    )?;

    let glb = export_glb(std::slice::from_ref(&box_mesh))?;
    assert!(glb.len() >= 20);
    assert_eq!(&glb[0..4], b"glTF");
    assert_eq!(u32::from_le_bytes([glb[4], glb[5], glb[6], glb[7]]), 2);
    assert_eq!(
        u32::from_le_bytes([glb[8], glb[9], glb[10], glb[11]]) as usize,
        glb.len()
    );
    assert_eq!(&glb[16..20], b"JSON");

    let imported = import_glb(&glb)?;
    assert_eq!(imported.len(), 1);
    let imp = &imported[0];
    assert_eq!(imp.name, "housing");
    assert_eq!(imp.positions.len(), box_mesh.positions.len());
    assert_eq!(imp.triangles.len(), box_mesh.triangles.len());
    assert_eq!(imp.color, Some(color));

    for (a, b) in imp.positions.iter().zip(box_mesh.positions.iter()) {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 1e-6);
        }
    }
    let imp_normals = imp
        .normals
        .as_ref()
        .ok_or_else(|| IoError::InvalidInput("expected GLB normals".to_string()))?;
    let src_normals = box_mesh
        .normals
        .as_ref()
        .ok_or_else(|| IoError::InvalidInput("expected source normals".to_string()))?;
    assert_eq!(imp_normals.len(), src_normals.len());
    for (a, b) in imp_normals.iter().zip(src_normals.iter()) {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 1e-5);
        }
    }
    assert!((imp.signed_volume() - box_mesh.signed_volume()).abs() < 1e-4);

    // Header/chunk truncation and bad magic checks.
    assert!(matches!(import_glb(b"glTF"), Err(IoError::Parse { .. })));
    assert!(matches!(
        import_glb(&glb[..glb.len() - 4]),
        Err(IoError::Parse { .. })
    ));
    let mut bad_magic = glb.clone();
    bad_magic[0] = b'X';
    assert!(matches!(import_glb(&bad_magic), Err(IoError::Parse { .. })));

    Ok(())
}

#[test]
fn threemf_multi_object_roundtrip_preserves_unit_color_and_volume() -> Result<(), IoError> {
    let (mut model, plate_solid) = build_plate_with_hole_solid()?;
    let block_solid = model.make_box([60.0, 0.0, 0.0], [12.0, 8.0, 6.0])?;

    let plate = IoMesh::from_solid(
        "plate",
        &model,
        plate_solid,
        TessellationLod::Fine,
        Some(IoColorRgba::rgb(0.8, 0.2, 0.1)),
    )?;
    let block = IoMesh::from_solid("block", &model, block_solid, TessellationLod::Fine, None)?;

    let cfg = ThreeMfConfig {
        unit: IoUnit::Inch,
        title: "Assembly".to_string(),
        designer: "calibr".to_string(),
    };
    let archive = export_3mf(&[plate.clone(), block.clone()], &cfg)?;
    let (unit, imported) = import_3mf(&archive)?;
    assert_eq!(unit, IoUnit::Inch);
    assert_eq!(imported.len(), 2);
    assert_eq!(imported[0].name, "plate");
    assert_eq!(imported[1].name, "block");
    assert!(imported[0].color.is_some());
    assert!((imported[0].signed_volume() - plate.signed_volume()).abs() < 1e-9);
    assert!((imported[1].signed_volume() - block.signed_volume()).abs() < 1e-9);

    Ok(())
}

#[test]
fn true_arc_dxf_and_svg_roundtrip_and_commands() -> Result<(), IoError> {
    let profile = build_cam_profile_with_hole()?;
    let expected_area = 90.0 - 0.25 * PI;
    assert!((profile_net_area(&profile)? - expected_area).abs() < 1e-9);

    let dxf = export_dxf_profiles(
        std::slice::from_ref(&profile),
        &DxfExportConfig {
            layer: "PROFILE".to_string(),
            unit: IoUnit::Millimetre,
        },
    )?;
    assert!(dxf.contains("\nLINE\n"));
    assert!(dxf.contains("\nARC\n"));
    assert!(dxf.contains("\nCIRCLE\n"));
    assert!(dxf.contains("\nSPLINE\n"));
    assert!(!dxf.contains("POLYLINE"));

    let reimported = import_dxf_profiles(&dxf)?;
    assert_eq!(reimported.len(), 1);
    assert_eq!(reimported[0].holes.len(), 1);
    assert!((profile_net_area(&reimported[0])? - expected_area).abs() < 1e-6);

    // Also test bulged LWPOLYLINE conversion -> exact Arc + exact area.
    let bulged_dxf = "\
0
SECTION
2
ENTITIES
0
LWPOLYLINE
8
0
90
4
70
1
10
0.0
20
0.0
42
0.0
10
10.0
20
0.0
42
1.0
10
10.0
20
4.0
42
0.0
10
0.0
20
4.0
42
0.0
0
ENDSEC
0
EOF
";
    let lw_profiles = import_dxf_profiles(bulged_dxf)?;
    assert_eq!(lw_profiles.len(), 1);
    assert!(
        lw_profiles[0]
            .outer
            .segments
            .iter()
            .any(|s| matches!(s, ProfileSegment2d::Arc { .. }))
    );
    let expected_lw_area = 40.0 + 0.5 * PI * 4.0;
    assert!((profile_net_area(&lw_profiles[0])? - expected_lw_area).abs() < 1e-9);

    let svg = export_svg_profiles(&[profile], &SvgExportConfig::default())?;
    assert!(svg.contains("<svg "));
    assert!(svg.contains("viewBox="));
    assert!(svg.contains("mm\""));
    assert!(svg.contains("<path "));
    assert!(svg.contains(" A "));
    assert!(svg.contains("fill-rule=\"evenodd\""));
    assert!(svg.contains("<circle "));

    Ok(())
}

#[test]
fn urdf_robot_export_exact_mass_inertia_and_stls() -> Result<(), IoError> {
    let mut model = BrepModel::new();

    // Base link: 100 x 60 x 40 mm box (0.10 x 0.06 x 0.04 m), aluminum 2700 kg/m^3.
    let box_loop = ProfileLoop2d::polygon(&[[0.0, 0.0], [100.0, 0.0], [100.0, 60.0], [0.0, 60.0]])?;
    let box_prof = Profile2d::xy(box_loop, Vec::new())?;
    let (base_solid, _) = extrude_profile(
        &mut model,
        &box_prof,
        ExtrudeConfig::new(40.0, false, OriginFeature::new(10, 0)),
    )?;
    let base_mp = model.mass_properties(base_solid, 2700.0)?;
    let base_mesh = IoMesh::from_solid(
        "base_link",
        &model,
        base_solid,
        TessellationLod::Fine,
        Some(IoColorRgba::rgb(0.3, 0.3, 0.35)),
    )?;

    // Rotor link: revolved solid cylinder R = 20 mm (0.02 m), H = 80 mm (0.08 m), steel 7850 kg/m^3.
    let cyl_loop = ProfileLoop2d::polygon(&[[0.0, 0.0], [20.0, 0.0], [20.0, 80.0], [0.0, 80.0]])?;
    let cyl_prof = Profile2d::new(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        cyl_loop,
        Vec::new(),
    )?;
    let (rotor_solid, _) = revolve_profile(
        &mut model,
        &cyl_prof,
        RevolveConfig::new(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            TAU,
            OriginFeature::new(20, 0),
        ),
    )?;
    let rotor_mp = model.mass_properties(rotor_solid, 7850.0)?;
    let rotor_mesh = IoMesh::from_solid(
        "rotor_link",
        &model,
        rotor_solid,
        TessellationLod::Fine,
        Some(IoColorRgba::rgb(0.7, 0.2, 0.2)),
    )?;

    let bundle = export_urdf_robot(
        "calibr_arm",
        IoUnit::Millimetre,
        &[
            UrdfLinkSpec {
                name: "base_link".to_string(),
                mesh_filename: "meshes/base.stl".to_string(),
                mass_props_mm: base_mp,
                visual_mesh: base_mesh,
                color: None,
            },
            UrdfLinkSpec {
                name: "rotor_link".to_string(),
                mesh_filename: "meshes/rotor.stl".to_string(),
                mass_props_mm: rotor_mp,
                visual_mesh: rotor_mesh,
                color: None,
            },
        ],
        &[UrdfJointSpec {
            name: "shoulder_joint".to_string(),
            kind: UrdfJointKind::Revolute {
                lower: -PI,
                upper: PI,
                effort: 50.0,
                velocity: 3.0,
            },
            parent: "base_link".to_string(),
            child: "rotor_link".to_string(),
            origin_xyz_m: [0.05, 0.03, 0.04],
            origin_rpy_rad: [0.0, 0.0, 0.0],
            axis: [0.0, 0.0, 1.0],
        }],
    )?;

    assert!(bundle.urdf_xml.contains("<robot name=\"calibr_arm\">"));
    assert!(
        bundle
            .urdf_xml
            .contains("<joint name=\"shoulder_joint\" type=\"revolute\">")
    );
    assert_eq!(bundle.meshes.len(), 2);

    // Verify exact analytical mass (0.648 kg) and principal inertias 1/12 * m * (a^2 + b^2) for box.
    let exp_box_mass = 2700.0 * 0.10 * 0.06 * 0.04;
    let exp_box_ixx = (1.0 / 12.0) * exp_box_mass * (0.06_f64.powi(2) + 0.04_f64.powi(2));
    let exp_box_iyy = (1.0 / 12.0) * exp_box_mass * (0.10_f64.powi(2) + 0.04_f64.powi(2));
    let exp_box_izz = (1.0 / 12.0) * exp_box_mass * (0.10_f64.powi(2) + 0.06_f64.powi(2));

    let base_mass = extract_urdf_attr(&bundle.urdf_xml, "<mass value=\"")?;
    let base_ixx = extract_urdf_attr(&bundle.urdf_xml, "ixx=\"")?;
    let base_iyy = extract_urdf_attr(&bundle.urdf_xml, "iyy=\"")?;
    let base_izz = extract_urdf_attr(&bundle.urdf_xml, "izz=\"")?;
    assert!((base_mass - exp_box_mass).abs() < 1e-12);
    assert!((base_ixx - exp_box_ixx).abs() < 1e-12);
    assert!((base_iyy - exp_box_iyy).abs() < 1e-12);
    assert!((base_izz - exp_box_izz).abs() < 1e-12);

    // Verify rotor link analytical mass and inertia in XML as well.
    let rotor_section_start = bundle
        .urdf_xml
        .find("<link name=\"rotor_link\">")
        .ok_or_else(|| IoError::InvalidInput("missing rotor_link in URDF XML".to_string()))?;
    let rotor_xml = &bundle.urdf_xml[rotor_section_start..];
    let exp_cyl_mass = 7850.0 * PI * 0.02_f64.powi(2) * 0.08;
    let exp_cyl_izz = 0.5 * exp_cyl_mass * 0.02_f64.powi(2);
    let exp_cyl_ixx = (1.0 / 12.0) * exp_cyl_mass * (3.0 * 0.02_f64.powi(2) + 0.08_f64.powi(2));
    let cyl_mass = extract_urdf_attr(rotor_xml, "<mass value=\"")?;
    let cyl_ixx = extract_urdf_attr(rotor_xml, "ixx=\"")?;
    let cyl_izz = extract_urdf_attr(rotor_xml, "izz=\"")?;
    assert!((cyl_mass - exp_cyl_mass).abs() < 1e-10);
    assert!((cyl_ixx - exp_cyl_ixx).abs() < 1e-10);
    assert!((cyl_izz - exp_cyl_izz).abs() < 1e-10);

    // Verify companion STLs parse cleanly and match metric volume (m^3).
    let base_stl = import_stl(
        bundle
            .meshes
            .get("meshes/base.stl")
            .ok_or_else(|| IoError::InvalidInput("missing base STL".to_string()))?,
    )?;
    assert!((base_stl.signed_volume() - 0.10 * 0.06 * 0.04).abs() < 1e-7);

    let rotor_stl = import_stl(
        bundle
            .meshes
            .get("meshes/rotor.stl")
            .ok_or_else(|| IoError::InvalidInput("missing rotor STL".to_string()))?,
    )?;
    assert!((rotor_stl.signed_volume() - PI * 0.02_f64.powi(2) * 0.08).abs() < 1e-6);

    Ok(())
}

fn extract_urdf_attr(xml: &str, prefix: &str) -> Result<f64, IoError> {
    let start = xml
        .find(prefix)
        .ok_or_else(|| IoError::InvalidInput(format!("missing URDF attribute '{prefix}'")))?;
    let rest = &xml[start + prefix.len()..];
    let end = rest
        .find('"')
        .ok_or_else(|| IoError::InvalidInput(format!("unterminated URDF attribute '{prefix}'")))?;
    rest[..end]
        .parse::<f64>()
        .map_err(|e| IoError::InvalidInput(format!("invalid float for '{prefix}': {e}")))
}
