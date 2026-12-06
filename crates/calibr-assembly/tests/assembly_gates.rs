//! Integration tests covering scale instancing, SE(3) mate solving (`F64` and `F32`),
//! exact B-Rep interference/clearance, ISO hardware solids, COTS overrides, exploded views,
//! and URDF export.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};
use std::time::Instant;

use cadr::brep::{ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, TessellationLod};
use calibr_assembly::ids::ComponentId;
use calibr_assembly::{
    AssemblyScene, ComponentDef, CotsMassOverride, ExplodedStep, ExplodedStepId, ExplodedView,
    HardwareKind, HardwareSpec, InstanceId, InstanceNode, InterferenceConfig, JointId,
    KinematicJoint, KinematicJointKind, MateFrame, MateId, MateKind, MateSolverConfig, MateSpec,
    PartMetadata, Se3, auto_size_shcs_for_hole, check_interference_and_clearance,
    compute_exploded_view, diff_boms, export_assembly_urdf, generate_ebom, generate_hardware_solid,
    generate_mbom, solve_assembly,
};
use calibr_features::{KernelSolid, kernel_extrude};
use numr::dtype::DType;
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};

fn make_box_solid(
    dx: f64,
    dy: f64,
    dz: f64,
    origin: OriginFeature,
) -> Result<KernelSolid, Box<dyn std::error::Error>> {
    let loop2 = ProfileLoop2d::polygon(&[[0.0, 0.0], [dx, 0.0], [dx, dy], [0.0, dy]])?;
    let prof = Profile2d::xy(loop2, Vec::new())?;
    let (solid, _) = kernel_extrude(&prof, ExtrudeConfig::new(dz, false, origin))?;
    Ok(solid)
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn parse_xml_attr(xml: &str, tag_prefix: &str, attr_name: &str) -> Option<String> {
    let tag_pos = xml.find(tag_prefix)?;
    let rest = &xml[tag_pos..];
    let needle = format!("{attr_name}=\"");
    let attr_pos = rest.find(&needle)?;
    let val_start = attr_pos + needle.len();
    let val_end = rest[val_start..].find('"')?;
    Some(rest[val_start..val_start + val_end].to_string())
}

#[test]
fn scale_1500_part_instanced_assembly_and_bom() -> Result<(), Box<dyn std::error::Error>> {
    let mut scene = AssemblyScene::new();

    let struct_solid = make_box_solid(10.0, 10.0, 10.0, OriginFeature::new(1, 0))?;
    let struct_comp = ComponentDef::from_solid(
        ComponentId(1),
        PartMetadata {
            part_number: "STR-100".to_string(),
            name: "StructuralCube".to_string(),
            revision: "A".to_string(),
            material: "6061-T6".to_string(),
            is_buy_cots: false,
            vendor_sku: None,
            bom_excluded: false,
        },
        struct_solid,
        2700.0,
        false,
    )?;

    let fast_spec = auto_size_shcs_for_hole(6.6, 12.0);
    let (fast_solid, _) = generate_hardware_solid(&fast_spec, OriginFeature::new(2, 0))?;
    let fast_comp = ComponentDef::from_solid(
        ComponentId(2),
        PartMetadata {
            part_number: fast_spec.part_number.clone(),
            name: "M6-SHCS".to_string(),
            revision: "A".to_string(),
            material: fast_spec.material.clone(),
            is_buy_cots: true,
            vendor_sku: Some(fast_spec.part_number),
            bom_excluded: false,
        },
        fast_solid,
        fast_spec.density_kg_m3,
        true,
    )?;

    scene.add_component(struct_comp);
    scene.add_component(fast_comp);

    let mut next_id = 1_u64;
    for ix in 0..10 {
        for iy in 0..10 {
            for iz in 0..10 {
                let id = InstanceId(next_id);
                next_id += 1;
                scene.add_instance(InstanceNode {
                    id,
                    component: ComponentId(1),
                    parent: None,
                    local_se3: Se3::translation([
                        (ix as f64) * 25.0,
                        (iy as f64) * 25.0,
                        (iz as f64) * 25.0,
                    ]),
                    grounded: next_id == 2,
                    suppressed: false,
                    name: format!("str_{ix}_{iy}_{iz}"),
                });
            }
        }
    }

    for ix in 0..10 {
        for iy in 0..10 {
            for iz in 0..5 {
                let id = InstanceId(next_id);
                next_id += 1;
                scene.add_instance(InstanceNode {
                    id,
                    component: ComponentId(2),
                    parent: None,
                    local_se3: Se3::translation([
                        500.0 + (ix as f64) * 30.0,
                        (iy as f64) * 30.0,
                        (iz as f64) * 40.0,
                    ]),
                    grounded: false,
                    suppressed: false,
                    name: format!("fast_{ix}_{iy}_{iz}"),
                });
            }
        }
    }

    assert_eq!(scene.components.len(), 2);
    assert_eq!(scene.instances.len(), 1500);

    let cam = [100.0, 200.0, 300.0];
    let packed = scene.pack_rte_instance_matrices(cam)?;
    assert_eq!(packed.len(), 1500);
    assert_eq!(packed[0].0, InstanceId(1));
    assert_eq!(packed[0].1, ComponentId(1));
    assert!((packed[0].2[3][0] - (-100.0_f32)).abs() < 1e-5);
    assert!((packed[0].2[3][3] - 1.0_f32).abs() < 1e-6);

    let cfg = InterferenceConfig {
        skip_fastener_pairs: true,
        min_clearance_mm: 2.0,
        volume_tol_mm3: 1e-6,
    };
    let start = Instant::now();
    let sweep = check_interference_and_clearance(&scene, &cfg)?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    assert!(
        elapsed_ms < 50.0,
        "1500-part broad-phase sweep took {elapsed_ms:.2} ms (expected < 50 ms)"
    );
    assert_eq!(sweep.broad_phase_pairs, 0);
    assert!(sweep.interferences.is_empty());
    assert!(sweep.clearance_violations.is_empty());

    let ebom = generate_ebom(&scene)?;
    let mbom = generate_mbom(&scene)?;
    assert_eq!(ebom.lines.len(), 2);
    assert_eq!(mbom.lines.len(), 2);
    assert_eq!(ebom, generate_ebom(&scene)?);
    assert!((ebom.total_mass_kg - mbom.total_mass_kg).abs() < 1e-9);
    assert_eq!(mbom.lines[0].part_number, "STR-100");
    assert_eq!(mbom.lines[0].qty, 1000);
    assert_eq!(mbom.lines[1].qty, 500);
    assert!(mbom.lines[1].is_buy_cots);

    let mut updated_scene = scene.clone();
    if let Some(comp) = updated_scene.components.get_mut(&ComponentId(1)) {
        comp.meta.revision = "B".to_string();
    }
    let ebom_v2 = generate_ebom(&updated_scene)?;
    let diff = diff_boms(&ebom, &ebom_v2);
    assert_eq!(
        diff.rev_changed,
        vec![("STR-100".to_string(), "A".to_string(), "B".to_string())]
    );
    assert!(diff.added.is_empty());
    assert!(diff.removed.is_empty());
    assert!(diff.qty_changed.is_empty());

    Ok(())
}

#[test]
fn se3_mate_solver_f64_and_f32_multi_part_assembly() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let cfg = MateSolverConfig::default();

    let mut base_scene = AssemblyScene::new();
    for (cid, name, pn) in [
        (1_u64, "Bracket", "ASM-BRK"),
        (2_u64, "Bearing", "ASM-BRG"),
        (3_u64, "Shaft", "ASM-SHF"),
        (4_u64, "Cover", "ASM-COV"),
    ] {
        base_scene.add_component(ComponentDef {
            id: ComponentId(cid),
            meta: PartMetadata {
                part_number: pn.to_string(),
                name: name.to_string(),
                revision: "A".to_string(),
                material: "Steel".to_string(),
                is_buy_cots: cid == 2,
                vendor_sku: None,
                bom_excluded: false,
            },
            solid: None,
            local_bbox: ([-5.0, -5.0, -5.0], [5.0, 5.0, 5.0]),
            density_kg_m3: 7850.0,
            cots_mass_override: None,
            is_fastener: false,
        });
    }

    let bracket_rot = Se3::rotation_axis_angle([0.2, -0.5, 0.8], 0.45)?;
    let bracket_pose = Se3 {
        rot: bracket_rot.rot,
        trans: [15.0, -10.0, 5.0],
    };

    let bracket_id = InstanceId(1);
    let bearing_id = InstanceId(2);
    let shaft_id = InstanceId(3);
    let cover_id = InstanceId(4);

    base_scene.add_instance(InstanceNode {
        id: bracket_id,
        component: ComponentId(1),
        parent: None,
        local_se3: bracket_pose,
        grounded: true,
        suppressed: false,
        name: "bracket".to_string(),
    });
    base_scene.add_instance(InstanceNode {
        id: bearing_id,
        component: ComponentId(2),
        parent: None,
        local_se3: Se3 {
            rot: Se3::rotation_axis_angle([0.3, 0.5, 0.8], 0.7)?.rot,
            trans: [-12.0, 35.0, -6.0],
        },
        grounded: false,
        suppressed: false,
        name: "bearing".to_string(),
    });
    base_scene.add_instance(InstanceNode {
        id: shaft_id,
        component: ComponentId(3),
        parent: None,
        local_se3: Se3 {
            rot: Se3::rotation_axis_angle([1.0, -0.4, 0.2], 0.9)?.rot,
            trans: [48.0, -18.0, 33.0],
        },
        grounded: false,
        suppressed: false,
        name: "shaft".to_string(),
    });
    base_scene.add_instance(InstanceNode {
        id: cover_id,
        component: ComponentId(4),
        parent: None,
        local_se3: Se3 {
            rot: Se3::rotation_axis_angle([-0.2, 0.7, 0.4], 0.6)?.rot,
            trans: [3.0, 7.0, 50.0],
        },
        grounded: false,
        suppressed: false,
        name: "cover".to_string(),
    });

    let bore_origin_bracket = [20.0, 10.0, 5.0];
    let z_frame = MateFrame::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])?;
    let x_frame = MateFrame::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])?;
    let bracket_bore_frame = MateFrame::new(bore_origin_bracket, [0.0, 0.0, 1.0])?;
    let bracket_bore_axis = MateFrame::new([20.0, 10.0, 0.0], [0.0, 0.0, 1.0])?;

    // Bearing mounted onto Bracket via Coincident + Concentric + Parallel.
    base_scene.add_mate(MateSpec {
        id: MateId(1),
        name: "bearing_seat_coincident".to_string(),
        instance_a: bracket_id,
        frame_a: bracket_bore_frame,
        instance_b: bearing_id,
        frame_b: z_frame,
        kind: MateKind::Coincident { flipped: false },
        enabled: true,
    });
    base_scene.add_mate(MateSpec {
        id: MateId(2),
        name: "bearing_bore_concentric".to_string(),
        instance_a: bracket_id,
        frame_a: bracket_bore_axis,
        instance_b: bearing_id,
        frame_b: z_frame,
        kind: MateKind::Concentric { aligned: true },
        enabled: true,
    });
    base_scene.add_mate(MateSpec {
        id: MateId(3),
        name: "bearing_key_parallel".to_string(),
        instance_a: bracket_id,
        frame_a: x_frame,
        instance_b: bearing_id,
        frame_b: x_frame,
        kind: MateKind::Parallel,
        enabled: true,
    });

    // Shaft aligned through Bearing at +12 mm axial shoulder distance and 45 deg key angle.
    base_scene.add_mate(MateSpec {
        id: MateId(4),
        name: "shaft_bearing_concentric".to_string(),
        instance_a: bearing_id,
        frame_a: z_frame,
        instance_b: shaft_id,
        frame_b: z_frame,
        kind: MateKind::Concentric { aligned: true },
        enabled: true,
    });
    base_scene.add_mate(MateSpec {
        id: MateId(5),
        name: "shaft_shoulder_distance".to_string(),
        instance_a: bearing_id,
        frame_a: z_frame,
        instance_b: shaft_id,
        frame_b: z_frame,
        kind: MateKind::Distance {
            distance_mm: 12.0,
            flipped: false,
        },
        enabled: true,
    });
    base_scene.add_mate(MateSpec {
        id: MateId(6),
        name: "shaft_angle".to_string(),
        instance_a: bracket_id,
        frame_a: x_frame,
        instance_b: shaft_id,
        frame_b: x_frame,
        kind: MateKind::Angle {
            angle_rad: FRAC_PI_4,
        },
        enabled: true,
    });

    // Cover aligned coaxially with Bearing at +15 mm flange stand-off and parallel orientation.
    base_scene.add_mate(MateSpec {
        id: MateId(7),
        name: "cover_concentric".to_string(),
        instance_a: bearing_id,
        frame_a: z_frame,
        instance_b: cover_id,
        frame_b: z_frame,
        kind: MateKind::Concentric { aligned: true },
        enabled: true,
    });
    base_scene.add_mate(MateSpec {
        id: MateId(8),
        name: "cover_distance".to_string(),
        instance_a: bearing_id,
        frame_a: z_frame,
        instance_b: cover_id,
        frame_b: z_frame,
        kind: MateKind::Distance {
            distance_mm: 15.0,
            flipped: false,
        },
        enabled: true,
    });
    base_scene.add_mate(MateSpec {
        id: MateId(9),
        name: "cover_parallel".to_string(),
        instance_a: bracket_id,
        frame_a: x_frame,
        instance_b: cover_id,
        frame_b: x_frame,
        kind: MateKind::Parallel,
        enabled: true,
    });

    for (dtype, tol) in [(DType::F64, 1e-6), (DType::F32, 1e-3)] {
        let mut scene = base_scene.clone();
        let report = solve_assembly::<CpuRuntime>(&mut scene, &client, dtype, &cfg)?;
        assert!(report.converged);
        assert!(
            report.residual_norm < tol,
            "{dtype} residual_norm {} exceeded {tol}",
            report.residual_norm
        );

        let worlds = scene.world_transforms()?;
        let w_brk = worlds[&bracket_id];
        let w_brg = worlds[&bearing_id];
        let w_shf = worlds[&shaft_id];
        let w_cov = worlds[&cover_id];

        let expected_brg_pos = w_brk.apply_point(bore_origin_bracket);
        let expected_shf_pos = w_brk.apply_point([20.0, 10.0, 17.0]);
        let expected_cov_pos = w_brk.apply_point([20.0, 10.0, 20.0]);

        assert!(dist(w_brg.trans, expected_brg_pos) < tol);
        assert!(dist(w_shf.trans, expected_shf_pos) < tol);
        assert!(dist(w_cov.trans, expected_cov_pos) < tol);

        let brk_z = w_brk.apply_dir([0.0, 0.0, 1.0]);
        let brk_x = w_brk.apply_dir([1.0, 0.0, 0.0]);
        assert!((dot(w_brg.apply_dir([0.0, 0.0, 1.0]), brk_z) - 1.0).abs() < tol);
        assert!((dot(w_shf.apply_dir([0.0, 0.0, 1.0]), brk_z) - 1.0).abs() < tol);
        assert!((dot(w_cov.apply_dir([0.0, 0.0, 1.0]), brk_z) - 1.0).abs() < tol);
        assert!((dot(w_cov.apply_dir([1.0, 0.0, 0.0]), brk_x).abs() - 1.0).abs() < tol);

        let shaft_angle = dot(w_shf.apply_dir([1.0, 0.0, 0.0]), brk_x)
            .clamp(-1.0, 1.0)
            .acos();
        assert!((shaft_angle - FRAC_PI_4).abs() < tol);
    }

    Ok(())
}

#[test]
fn exact_interference_and_clearance_analytical() -> Result<(), Box<dyn std::error::Error>> {
    let box_solid = make_box_solid(10.0, 10.0, 10.0, OriginFeature::new(10, 0))?;
    let comp = ComponentDef::from_solid(
        ComponentId(1),
        PartMetadata {
            part_number: "BOX-10".to_string(),
            name: "UnitBox10".to_string(),
            revision: "A".to_string(),
            material: "Aluminum".to_string(),
            is_buy_cots: false,
            vendor_sku: None,
            bom_excluded: false,
        },
        box_solid,
        2700.0,
        false,
    )?;

    // Overlapping pair: [0..10]^3 and [8..18] x [0..10]^2 => overlap 2*10*10 = 200.0 mm^3.
    let mut overlap_scene = AssemblyScene::new();
    overlap_scene.add_component(comp.clone());
    overlap_scene.add_instance(InstanceNode {
        id: InstanceId(1),
        component: ComponentId(1),
        parent: None,
        local_se3: Se3::identity(),
        grounded: true,
        suppressed: false,
        name: "box_a".to_string(),
    });
    overlap_scene.add_instance(InstanceNode {
        id: InstanceId(2),
        component: ComponentId(1),
        parent: None,
        local_se3: Se3::translation([8.0, 0.0, 0.0]),
        grounded: false,
        suppressed: false,
        name: "box_b".to_string(),
    });

    let overlap_report =
        check_interference_and_clearance(&overlap_scene, &InterferenceConfig::default())?;
    assert_eq!(overlap_report.broad_phase_pairs, 1);
    assert_eq!(overlap_report.interferences.len(), 1);
    assert_eq!(overlap_report.interferences[0].instance_a, InstanceId(1));
    assert_eq!(overlap_report.interferences[0].instance_b, InstanceId(2));
    assert!((overlap_report.interferences[0].overlap_volume_mm3 - 200.0).abs() < 1e-6);

    // Separated pair: [0..10]^3 and [11.5..21.5] x [0..10]^2 => 1.5 mm gap < 2.0 mm required.
    let mut clearance_scene = AssemblyScene::new();
    clearance_scene.add_component(comp);
    clearance_scene.add_instance(InstanceNode {
        id: InstanceId(1),
        component: ComponentId(1),
        parent: None,
        local_se3: Se3::identity(),
        grounded: true,
        suppressed: false,
        name: "box_c".to_string(),
    });
    clearance_scene.add_instance(InstanceNode {
        id: InstanceId(2),
        component: ComponentId(1),
        parent: None,
        local_se3: Se3::translation([11.5, 0.0, 0.0]),
        grounded: false,
        suppressed: false,
        name: "box_d".to_string(),
    });

    let clearance_cfg = InterferenceConfig {
        skip_fastener_pairs: true,
        min_clearance_mm: 2.0,
        volume_tol_mm3: 1e-6,
    };
    let clearance_report = check_interference_and_clearance(&clearance_scene, &clearance_cfg)?;
    assert_eq!(clearance_report.broad_phase_pairs, 1);
    assert!(clearance_report.interferences.is_empty());
    assert_eq!(clearance_report.clearance_violations.len(), 1);
    assert_eq!(
        clearance_report.clearance_violations[0].instance_a,
        InstanceId(1)
    );
    assert_eq!(
        clearance_report.clearance_violations[0].instance_b,
        InstanceId(2)
    );
    assert!((clearance_report.clearance_violations[0].min_distance_mm - 1.5).abs() < 1e-6);
    assert!((clearance_report.clearance_violations[0].required_mm - 2.0).abs() < 1e-12);

    Ok(())
}

#[test]
fn standard_hardware_cots_mass_exploded_and_urdf_export() -> Result<(), Box<dyn std::error::Error>>
{
    let shcs_spec = auto_size_shcs_for_hole(6.6, 12.0);
    assert!(matches!(
        shcs_spec.kind,
        HardwareKind::SocketHeadCapScrew {
            thread_d_mm,
            length_mm,
        } if (thread_d_mm - 6.0).abs() < 1e-9 && length_mm >= 19.5
    ));
    let (shcs_solid, shcs_mass) = generate_hardware_solid(&shcs_spec, OriginFeature::new(100, 0))?;
    shcs_solid.validate()?;
    assert!(shcs_mass.volume > 0.0 && shcs_mass.mass > 0.0);

    let washer_spec = HardwareSpec {
        kind: HardwareKind::PlainWasher { nominal_d_mm: 6.0 },
        standard_code: "ISO 7089".to_string(),
        part_number: "ISO7089-M6".to_string(),
        material: "Steel".to_string(),
        density_kg_m3: 7850.0,
    };
    let (washer_solid, washer_mass) =
        generate_hardware_solid(&washer_spec, OriginFeature::new(101, 0))?;
    washer_solid.validate()?;
    assert!(washer_mass.volume > 0.0 && washer_mass.mass > 0.0);

    let nut_spec = HardwareSpec {
        kind: HardwareKind::HexNut { thread_d_mm: 6.0 },
        standard_code: "ISO 4032".to_string(),
        part_number: "ISO4032-M6".to_string(),
        material: "Steel".to_string(),
        density_kg_m3: 7850.0,
    };
    let (nut_solid, nut_mass) = generate_hardware_solid(&nut_spec, OriginFeature::new(102, 0))?;
    nut_solid.validate()?;
    assert!(nut_mass.volume > 0.0 && nut_mass.mass > 0.0);

    for (idx, extra_kind) in [
        HardwareKind::HexBolt {
            thread_d_mm: 6.0,
            length_mm: 20.0,
        },
        HardwareKind::DowelPin {
            diameter_mm: 6.0,
            length_mm: 18.0,
        },
        HardwareKind::BallBearing {
            bore_d_mm: 8.0,
            outer_d_mm: 22.0,
            width_mm: 7.0,
        },
        HardwareKind::ORing {
            inner_d_mm: 10.0,
            cross_section_mm: 2.0,
        },
    ]
    .into_iter()
    .enumerate()
    {
        let extra = HardwareSpec {
            kind: extra_kind,
            standard_code: "ISO".to_string(),
            part_number: format!("HW-{idx}"),
            material: "Steel".to_string(),
            density_kg_m3: 7850.0,
        };
        let (s, mp) = generate_hardware_solid(&extra, OriginFeature::new(110 + (idx as u64), 0))?;
        s.validate()?;
        assert!(mp.mass > 0.0);
    }

    let mut scene = AssemblyScene::new();

    let motor_solid = make_box_solid(40.0, 40.0, 60.0, OriginFeature::new(200, 0))?;
    let motor_override = CotsMassOverride {
        mass_kg: 1.25,
        centroid_mm: [20.0, 20.0, 30.0],
        inertia_centroid_kg_mm2: [[120.0, 0.0, 0.0], [0.0, 120.0, 0.0], [0.0, 0.0, 80.0]],
    };
    let mut motor_comp = ComponentDef::from_solid(
        ComponentId(1),
        PartMetadata {
            part_number: "MTR-NEMA17".to_string(),
            name: "StepperMotor".to_string(),
            revision: "A".to_string(),
            material: "Assembly".to_string(),
            is_buy_cots: true,
            vendor_sku: Some("COTS-MTR-42".to_string()),
            bom_excluded: false,
        },
        motor_solid,
        2700.0,
        false,
    )?;
    motor_comp.cots_mass_override = Some(motor_override);

    let arm_solid = make_box_solid(120.0, 20.0, 10.0, OriginFeature::new(201, 0))?;
    let arm_comp = ComponentDef::from_solid(
        ComponentId(2),
        PartMetadata {
            part_number: "ARM-120".to_string(),
            name: "LinkArm".to_string(),
            revision: "A".to_string(),
            material: "6061-T6".to_string(),
            is_buy_cots: false,
            vendor_sku: None,
            bom_excluded: false,
        },
        arm_solid,
        2700.0,
        false,
    )?;

    let fast_comp = ComponentDef::from_solid(
        ComponentId(3),
        PartMetadata {
            part_number: shcs_spec.part_number.clone(),
            name: "MountScrew".to_string(),
            revision: "A".to_string(),
            material: shcs_spec.material.clone(),
            is_buy_cots: true,
            vendor_sku: Some(shcs_spec.part_number),
            bom_excluded: false,
        },
        shcs_solid,
        shcs_spec.density_kg_m3,
        true,
    )?;

    scene.add_component(motor_comp);
    scene.add_component(arm_comp);
    scene.add_component(fast_comp);

    let motor_id = InstanceId(1);
    let arm_id = InstanceId(2);
    let bolt_id = InstanceId(3);

    let motor_pose = Se3::translation([100.0, 0.0, 0.0]);
    scene.add_instance(InstanceNode {
        id: motor_id,
        component: ComponentId(1),
        parent: None,
        local_se3: motor_pose,
        grounded: true,
        suppressed: false,
        name: "motor".to_string(),
    });
    scene.add_instance(InstanceNode {
        id: arm_id,
        component: ComponentId(2),
        parent: Some(motor_id),
        local_se3: Se3::translation([20.0, 20.0, 60.0]),
        grounded: false,
        suppressed: false,
        name: "arm".to_string(),
    });
    scene.add_instance(InstanceNode {
        id: bolt_id,
        component: ComponentId(3),
        parent: Some(arm_id),
        local_se3: Se3::translation([0.0, 0.0, 10.0]),
        grounded: false,
        suppressed: false,
        name: "mount_bolt".to_string(),
    });

    scene.add_joint(KinematicJoint {
        id: JointId(1),
        name: "motor_shaft_joint".to_string(),
        parent: motor_id,
        child: arm_id,
        origin_local_mm: [0.0, 0.0, 0.0],
        axis_local: [0.0, 0.0, 1.0],
        kind: KinematicJointKind::Revolute {
            lower: -FRAC_PI_2,
            upper: FRAC_PI_2,
            effort: 5.0,
            velocity: 6.0,
        },
    });
    scene.add_joint(KinematicJoint {
        id: JointId(2),
        name: "bolt_weld".to_string(),
        parent: arm_id,
        child: bolt_id,
        origin_local_mm: [0.0, 0.0, 0.0],
        axis_local: [0.0, 0.0, 1.0],
        kind: KinematicJointKind::Fixed,
    });

    let motor_mass_eff = scene.effective_instance_mass(motor_id)?;
    assert!((motor_mass_eff.mass - 1.25).abs() < 1e-12);
    assert!(dist(motor_mass_eff.centroid, [120.0, 20.0, 30.0]) < 1e-12);

    let total_mass = scene.total_mass_properties()?;
    assert!(total_mass.mass > 1.25);

    let exploded = compute_exploded_view(
        &scene,
        &ExplodedView {
            name: "service_disassembly".to_string(),
            steps: vec![
                ExplodedStep {
                    id: ExplodedStepId(1),
                    instances: vec![arm_id],
                    direction: [0.0, 0.0, 1.0],
                    distance_mm: 30.0,
                },
                ExplodedStep {
                    id: ExplodedStepId(2),
                    instances: vec![bolt_id],
                    direction: [0.0, 0.0, 1.0],
                    distance_mm: 60.0,
                },
            ],
        },
    )?;
    assert_eq!(exploded.trail_lines.len(), 2);
    assert!((dist(exploded.trail_lines[0].1, exploded.trail_lines[0].2) - 30.0).abs() < 1e-12);
    assert!((dist(exploded.trail_lines[1].1, exploded.trail_lines[1].2) - 60.0).abs() < 1e-12);

    let bundle = export_assembly_urdf(&scene, "actuator_arm", TessellationLod::Fine)?;
    assert!(bundle.urdf_xml.contains("<robot name=\"actuator_arm\">"));
    assert!(bundle.urdf_xml.contains("<link name=\"motor\">"));
    assert!(bundle.urdf_xml.contains("<link name=\"arm\">"));
    assert!(
        bundle
            .urdf_xml
            .contains("<joint name=\"motor_shaft_joint\" type=\"revolute\">")
    );

    let motor_mass_str = parse_xml_attr(&bundle.urdf_xml, "<link name=\"motor\">", "value")
        .ok_or("missing motor mass")?;
    let motor_mass_kg: f64 = motor_mass_str.parse()?;
    assert!((motor_mass_kg - 1.25).abs() < 1e-12);

    let motor_ixx_str = parse_xml_attr(&bundle.urdf_xml, "<link name=\"motor\">", "ixx")
        .ok_or("missing motor ixx")?;
    let motor_ixx_kg_m2: f64 = motor_ixx_str.parse()?;
    assert!((motor_ixx_kg_m2 - 120.0 * 1e-6).abs() < 1e-12);

    let stl_name = parse_xml_attr(&bundle.urdf_xml, "<link name=\"motor\">", "filename")
        .ok_or("missing motor stl filename")?;
    let stl_bytes = bundle.meshes.get(&stl_name).ok_or("missing stl payload")?;
    assert!(stl_bytes.len() >= 84);

    assert_eq!(bundle.meshes.len(), 3);

    Ok(())
}
