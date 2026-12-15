use cadr::brep::{BrepModel, TessellationLod};

use super::super::types::{build_scene_overlays_gpu, build_section_cap_geometry};
use super::*;
use crate::scene::{DisplayMaterial, ScalarColorbar};
use crate::section::SectionPlane;

fn validate_wgsl_module_with_caps(
    name: &str,
    source: &str,
    caps: wgpu::naga::valid::Capabilities,
) -> Result<(), String> {
    let module = wgpu::naga::front::wgsl::parse_str(source)
        .map_err(|e| format!("{name} WGSL parse error: {}", e.emit_to_string(source)))?;
    let mut validator =
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), caps);
    validator
        .validate(&module)
        .map_err(|e| format!("{name} WGSL validation error: {e:?}"))?;
    Ok(())
}

#[test]
fn all_wgsl_shaders_parse_and_validate_with_naga() -> Result<(), String> {
    let shaders = [
        ("pbr.wgsl", CAD_WGSL_SHADER),
        ("ssao.wgsl", SSAO_WGSL_SHADER),
        ("shadow.wgsl", SHADOW_WGSL_SHADER),
        ("section_cap.wgsl", SECTION_CAP_WGSL_SHADER),
        ("overlay.wgsl", OVERLAY_WGSL_SHADER),
        ("hidden_edge.wgsl", HIDDEN_EDGE_WGSL_SHADER),
    ];
    for (name, src) in shaders {
        validate_wgsl_module_with_caps(name, src, wgpu::naga::valid::Capabilities::all())?;
    }
    let webgl2_src = cad_wgsl_shader_for_limits(&wgpu::Limits::downlevel_webgl2_defaults());
    assert!(
        !webgl2_src.contains("var<storage"),
        "WebGL2 fallback shader must not declare storage buffers"
    );
    assert!(webgl2_src.contains("var<uniform> body_styles_ubo"));
    assert!(webgl2_src.contains("var<uniform> selected_faces_ubo"));
    validate_wgsl_module_with_caps(
        "pbr.wgsl (uniform fallback)",
        &webgl2_src,
        wgpu::naga::valid::Capabilities::empty(),
    )?;
    Ok(())
}

#[test]
fn adapter_supports_storage_in_fragment_detects_downlevel_webgl2_limits() {
    assert!(adapter_supports_storage_in_fragment(
        &wgpu::Limits::default()
    ));
    assert!(adapter_supports_storage_in_fragment(
        &wgpu::Limits::downlevel_defaults()
    ));
    assert!(!adapter_supports_storage_in_fragment(
        &wgpu::Limits::downlevel_webgl2_defaults()
    ));

    let single_storage = wgpu::Limits {
        max_storage_buffers_per_shader_stage: 1,
        ..wgpu::Limits::default()
    };
    assert!(!adapter_supports_storage_in_fragment(&single_storage));

    let two_storage = wgpu::Limits {
        max_storage_buffers_per_shader_stage: 2,
        ..wgpu::Limits::default()
    };
    assert!(adapter_supports_storage_in_fragment(&two_storage));

    // Both uniform fallback blocks fit within the 16 KiB WebGL2 / GLES 3.0 UBO limit.
    const { assert!(BODY_STYLE_UNIFORM_BLOCK_BYTES <= 16_384) };
    const { assert!(SELECTED_FACE_UNIFORM_BLOCK_BYTES <= 16_384) };
}

#[test]
fn dynamic_vertex_buffer_capacity_growth_is_monotonic_power_of_two() {
    assert_eq!(next_dynamic_capacity(0, 0), 0);
    assert_eq!(next_dynamic_capacity(1, 0), 4096);
    assert_eq!(next_dynamic_capacity(4096, 0), 4096);

    // Requests within existing capacity avoid reallocation.
    assert_eq!(next_dynamic_capacity(0, 4096), 4096);
    assert_eq!(next_dynamic_capacity(1024, 4096), 4096);
    assert_eq!(next_dynamic_capacity(4096, 4096), 4096);

    // Overflow grows to the next power of two monotonically.
    assert_eq!(next_dynamic_capacity(4097, 4096), 8192);
    assert_eq!(next_dynamic_capacity(8192, 8192), 8192);
    assert_eq!(next_dynamic_capacity(12_000, 8192), 16_384);

    let mut cap = 0_u64;
    for req in [64_u64, 512, 4096, 4097, 5000, 9000, 32_768, 32_769] {
        let next = next_dynamic_capacity(req, cap);
        assert!(next >= req);
        assert!(next >= cap);
        assert!(next.is_power_of_two());
        cap = next;
    }

    // Huge requests above 2^63 must not overflow u64.
    assert_eq!(next_dynamic_capacity(1_u64 << 63, 0), 1_u64 << 63);
    assert_eq!(
        next_dynamic_capacity((1_u64 << 63) + 1, 0),
        (1_u64 << 63) + 1
    );
    assert_eq!(next_dynamic_capacity(u64::MAX, 0), u64::MAX);
    assert_eq!(next_dynamic_capacity(u64::MAX, u64::MAX), u64::MAX);
}

#[test]
fn uniform_fallback_truncates_excess_bodies_and_selected_faces_safely() -> Result<(), ViewError> {
    let mut model = BrepModel::new();
    let solid = model.make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
    let mut scene = CadScene::new();
    scene.add_solid(
        BodyId(0),
        "Seed",
        &model,
        solid,
        TessellationLod::Drag,
        DisplayMaterial::aluminum(),
    )?;
    let template = scene
        .bodies
        .get(&BodyId(0))
        .ok_or(ViewError::EmptyScene)?
        .clone();
    let fid = template
        .mesh
        .triangle_faces
        .first()
        .copied()
        .ok_or(ViewError::EmptyScene)?;

    for i in 1..(MAX_UNIFORM_BODIES + 20) {
        let mut body = template.clone();
        body.id = BodyId(i as u64);
        scene.bodies.insert(body.id, body);
    }
    let styles = pack_body_styles(&scene, Some(MAX_UNIFORM_BODIES));
    assert_eq!(styles.len(), MAX_UNIFORM_BODIES);
    assert_eq!(
        16 + (styles.len() as u64) * (std::mem::size_of::<GpuBodyStyle>() as u64),
        BODY_STYLE_UNIFORM_BLOCK_BYTES
    );

    let empty_faces = pack_selected_faces(&scene, Some(MAX_UNIFORM_SELECTED_FACES));
    assert_eq!(empty_faces.len(), 2);
    assert_eq!(empty_faces[0].body_id, NO_ENTITY_ID);

    for i in 0..(MAX_UNIFORM_SELECTED_FACES + 20) {
        scene
            .selection
            .selected_faces
            .insert((BodyId(i as u64), fid));
    }
    let capped_faces = pack_selected_faces(&scene, Some(MAX_UNIFORM_SELECTED_FACES));
    assert_eq!(capped_faces.len(), MAX_UNIFORM_SELECTED_FACES);
    assert!(capped_faces.len().is_multiple_of(2));
    let last = capped_faces.last().ok_or(ViewError::EmptyScene)?;
    assert_eq!(last.body_id, NO_ENTITY_ID);
    assert_eq!(last.face_id, NO_ENTITY_ID);
    assert_eq!(
        (capped_faces.len() as u64) * (std::mem::size_of::<GpuSelectedFace>() as u64),
        SELECTED_FACE_UNIFORM_BLOCK_BYTES
    );
    Ok(())
}

#[test]
fn gpu_vertex_layouts_strides_offsets_and_uniform_alignment() {
    assert_eq!(std::mem::size_of::<GpuVertex>(), 48);
    assert_eq!(std::mem::align_of::<GpuVertex>(), 4);
    assert_eq!(std::mem::size_of::<GpuEdgeVertex>(), 12);
    assert_eq!(std::mem::align_of::<GpuEdgeVertex>(), 4);
    assert_eq!(std::mem::size_of::<GpuSectionCapVertex>(), 56);
    assert_eq!(std::mem::align_of::<GpuSectionCapVertex>(), 4);
    assert_eq!(std::mem::size_of::<GpuOverlayVertex3d>(), 28);
    assert_eq!(std::mem::size_of::<GpuOverlayVertex2d>(), 28);

    assert_eq!(std::mem::size_of::<FrameUniforms>(), 256);
    assert_eq!(std::mem::size_of::<GpuBodyStyle>(), 48);
    assert_eq!(std::mem::size_of::<GpuSelectedFace>(), 8);
    assert_eq!(std::mem::size_of::<GridUniforms>(), 128);
    assert_eq!(std::mem::size_of::<GroundShadowUniforms>(), 64);
    assert_eq!(std::mem::size_of::<SsaoUniforms>(), 32);
    assert_eq!(std::mem::size_of::<OverlayUniforms>(), 16);

    let v = GpuVertex {
        position: [1.0, 2.0, 3.0],
        normal: [0.0, 0.0, 1.0],
        body_id: 1,
        face_id: 2,
        barycentric: [1.0, 0.0, 0.0],
        scalar_t: 0.75,
    };
    assert_eq!(bytemuck::bytes_of(&v).len(), 48);

    let cap_v = GpuSectionCapVertex {
        position: [0.0, 0.0, 5.0],
        normal: [0.0, 0.0, 1.0],
        uv_plane: [1.0, 2.0],
        color: [0.95, 0.62, 0.05, 1.0],
        plane_idx: 0,
        hatch_pitch: 2.0,
    };
    assert_eq!(bytemuck::bytes_of(&cap_v).len(), 56);

    let surf_layout = WgpuViewportPipeline::vertex_layout();
    assert_eq!(surf_layout.array_stride, 48);
    assert_eq!(surf_layout.attributes.len(), 6);
    assert_eq!(surf_layout.attributes[5].shader_location, 5);
    assert_eq!(surf_layout.attributes[5].offset, 44);

    let edge_layout = WgpuViewportPipeline::edge_vertex_layout();
    assert_eq!(edge_layout.array_stride, 12);
    assert_eq!(edge_layout.attributes.len(), 1);

    let cap_layout = WgpuViewportPipeline::section_cap_vertex_layout();
    assert_eq!(cap_layout.array_stride, 56);
    assert_eq!(cap_layout.attributes.len(), 6);

    let ov3d_layout = WgpuViewportPipeline::overlay_3d_vertex_layout();
    assert_eq!(ov3d_layout.array_stride, 28);
    assert_eq!(ov3d_layout.attributes.len(), 2);

    let ov2d_layout = WgpuViewportPipeline::overlay_2d_vertex_layout();
    assert_eq!(ov2d_layout.array_stride, 28);
    assert_eq!(ov2d_layout.attributes.len(), 3);

    let shadow_u = GroundShadowUniforms::from_scene_state(&CadScene::new(), [0.0; 3]);
    assert_eq!(bytemuck::bytes_of(&shadow_u).len(), 64);

    let ssao_u = SsaoUniforms::new(1280, 720, 4.0, 0.42, true);
    assert_eq!(bytemuck::bytes_of(&ssao_u).len(), 32);

    let ov_u = OverlayUniforms::new(1280, 720);
    assert_eq!(bytemuck::bytes_of(&ov_u).len(), 16);
}

#[test]
fn section_cap_and_colorbar_geometry_builders_produce_valid_primitives() -> Result<(), ViewError> {
    let mut model = BrepModel::new();
    let solid = model.make_box([0.0, 0.0, 0.0], [20.0, 20.0, 20.0])?;
    let mut scene = CadScene::new();
    scene.add_solid(
        BodyId(1),
        "Block",
        &model,
        solid,
        TessellationLod::Fine,
        DisplayMaterial::aluminum(),
    )?;
    scene
        .section
        .planes
        .push(SectionPlane::new([0.0, 0.0, 10.0], [0.0, 0.0, 1.0])?);
    scene.scalar_legend = Some(ScalarColorbar {
        title: "VON MISES".to_string(),
        unit: "MPa".to_string(),
        min_val: 0.0,
        max_val: 185.0,
        safety_factor: Some(1.48),
    });

    let (cap_tris, cap_outlines) = build_section_cap_geometry(&scene, [0.0; 3], ThemeMode::Dark);
    // Box cut at z=10 yields a square -> 2 triangles (6 vertices) and 4 outline segments (8 vertices).
    assert_eq!(cap_tris.len(), 6);
    assert_eq!(cap_outlines.len(), 8);

    let (hud_quads, hud_lines) =
        build_overlay_2d_geometry(&scene, None, 1280, 720, ThemeMode::Dark);
    // Includes corner triad, ViewCube, colorbar card + gradient + ticks + 5x7 bitmap-quad text.
    assert!(hud_quads.len() > 200);
    assert_eq!(hud_quads.len() % 3, 0);
    assert!(hud_quads.iter().any(|v| (v.scalar_t - 1.0).abs() < 1e-6));
    assert!(hud_quads.iter().any(|v| v.scalar_t.abs() < 1e-6));
    assert_eq!(hud_lines.len() % 2, 0);
    Ok(())
}

#[test]
fn build_scene_overlays_gpu_emits_3d_lines_triad_viewcube_and_colorbar_text() {
    let mut scene = CadScene::new();
    scene.show_triad = true;
    scene.show_viewcube = true;
    scene.scalar_legend = Some(ScalarColorbar {
        title: "VON MISES".to_string(),
        unit: "MPa".to_string(),
        min_val: 0.0,
        max_val: 240.0,
        safety_factor: Some(1.65),
    });
    scene.overlays.push(GpuOverlayLine3d {
        start: [0.0, 0.0, 0.0],
        end: [0.0, 0.0, 25.0],
        color: [0.98, 0.32, 0.24, 1.0],
    });
    scene.overlays.push(GpuOverlayLine3d {
        start: [10.0, 0.0, 0.0],
        end: [10.0, 15.0, 0.0],
        color: [0.18, 0.78, 0.45, 1.0],
    });

    let cam = scene.camera;
    let (verts_3d, verts_2d) = build_scene_overlays_gpu(&scene, &cam, 1280, 720);

    // 2 3D line segments -> 4 vertices.
    assert_eq!(verts_3d.len(), 4);
    assert_eq!(verts_3d[1].position, [0.0, 0.0, 25.0]);
    assert_eq!(verts_3d[3].position, [10.0, 15.0, 0.0]);

    // 2D vertices must be triangles (multiple of 3) and contain:
    // - RGB triad vertices near bottom-left (x < 100, y > 620)
    // - ViewCube vertices near top-right (x > 1180, y < 100)
    // - Colorbar gradient (scalar_t == 1.0 and 0.0) + bitmap-quad text labels (MAX/MIN/SF)
    assert_eq!(verts_2d.len() % 3, 0);
    assert!(verts_2d.len() > 400);

    let has_red_triad = verts_2d.iter().any(|v| {
        v.pos_px[0] < 100.0 && v.pos_px[1] > 620.0 && v.color[0] > 0.8 && v.color[1] < 0.4
    });
    let has_green_triad = verts_2d.iter().any(|v| {
        v.pos_px[0] < 100.0 && v.pos_px[1] > 620.0 && v.color[1] > 0.7 && v.color[0] < 0.4
    });
    let has_blue_triad = verts_2d.iter().any(|v| {
        v.pos_px[0] < 100.0 && v.pos_px[1] > 620.0 && v.color[2] > 0.8 && v.color[0] < 0.4
    });
    assert!(has_red_triad, "expected red X triad vertices");
    assert!(has_green_triad, "expected green Y triad vertices");
    assert!(has_blue_triad, "expected blue Z triad vertices");

    let has_viewcube = verts_2d
        .iter()
        .any(|v| v.pos_px[0] > 1180.0 && v.pos_px[1] < 100.0);
    assert!(has_viewcube, "expected top-right ViewCube vertices");

    assert!(verts_2d.iter().any(|v| (v.scalar_t - 1.0).abs() < 1e-6));
    assert!(verts_2d.iter().any(|v| v.scalar_t.abs() < 1e-6));

    // Compare colorbar vertex count with vs without legend to confirm text quads are emitted.
    let mut scene_no_legend = scene.clone();
    scene_no_legend.scalar_legend = None;
    let (_, verts_2d_no_legend) = build_scene_overlays_gpu(&scene_no_legend, &cam, 1280, 720);
    // Colorbar card + gradient + borders + ticks + 5x7 text ("VON MISES (MPa)", MAX, MIN, SF)
    // must contribute well over 200 vertices beyond the 18 base card/bar/badge quad vertices.
    assert!(verts_2d.len() > verts_2d_no_legend.len() + 200);
}

#[test]
fn msaa_sample_count_and_opaque_translucent_body_partitioning() -> Result<(), ViewError> {
    // MSAA sample count normalization supports 1x and 4x.
    assert_eq!(normalize_sample_count(0), 1);
    assert_eq!(normalize_sample_count(1), 1);
    assert_eq!(normalize_sample_count(2), 1);
    assert_eq!(normalize_sample_count(4), 4);
    assert_eq!(normalize_sample_count(8), 4);

    let mut model = BrepModel::new();
    let s1 = model.make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
    let s2 = model.make_box([20.0, 0.0, 0.0], [30.0, 10.0, 10.0])?;
    let s3 = model.make_box([50.0, 0.0, 0.0], [60.0, 10.0, 10.0])?;
    let s4 = model.make_box([80.0, 0.0, 0.0], [90.0, 10.0, 10.0])?;

    let mut scene = CadScene::new();
    scene.camera.eye = [0.0, 0.0, 100.0];
    scene.add_solid(
        BodyId(1),
        "OpaqueSteel",
        &model,
        s1,
        TessellationLod::Fine,
        DisplayMaterial::steel(),
    )?;
    scene.add_solid(
        BodyId(2),
        "NearGlass",
        &model,
        s2,
        TessellationLod::Fine,
        DisplayMaterial::translucent_xray(),
    )?;
    scene.add_solid(
        BodyId(3),
        "FarGlass",
        &model,
        s3,
        TessellationLod::Fine,
        DisplayMaterial::translucent_xray(),
    )?;
    scene.add_solid(
        BodyId(4),
        "XraySelected",
        &model,
        s4,
        TessellationLod::Fine,
        DisplayMaterial::aluminum(),
    )?;
    scene.selection.selected_bodies.insert(BodyId(4));
    scene.selection.xray_selected = true;

    let (opaque, translucent) = partition_visible_bodies(&scene);
    assert_eq!(opaque, vec![BodyId(1)]);
    // Back-to-front order from eye at [0, 0, 100]: Body 4 (x~85), Body 3 (x~55), Body 2 (x~25).
    assert_eq!(translucent, vec![BodyId(4), BodyId(3), BodyId(2)]);

    // Hidden bodies are excluded from both passes.
    if let Some(b) = scene.bodies.get_mut(&BodyId(1)) {
        b.visible = false;
    }
    let (opaque_after, _) = partition_visible_bodies(&scene);
    assert!(opaque_after.is_empty());
    Ok(())
}

#[test]
fn pack_body_styles_encodes_all_eight_bsdf_params_and_routes_transmission() -> Result<(), ViewError>
{
    let mut model = cadr::brep::BrepModel::new();
    let solid = model.make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
    let mut scene = CadScene::new();
    scene.shading = ShadingMode::RealisticPbr;
    let mat = DisplayMaterial {
        base_rgb: [0.9, 0.2, 0.1],
        metallic: 0.0,
        roughness: 0.15,
        opacity: 1.0,
        ior: 1.52,
        transmission: 0.9,
        clearcoat: 0.85,
        clearcoat_roughness: 0.05,
        anisotropy: 0.6,
    };
    scene.add_solid(
        BodyId(1),
        "GlassCoat",
        &model,
        solid,
        TessellationLod::Fine,
        mat,
    )?;

    let styles = pack_body_styles(&scene, None);
    assert_eq!(styles.len(), 1);
    let s = styles[0];
    assert_eq!(s.base_color, [0.9, 0.2, 0.1, 1.0]);
    assert!((s.pbr_ext[0] - 1.52).abs() < 1e-6);
    assert!((s.pbr_ext[1] - 0.9).abs() < 1e-6);
    assert!((s.pbr_ext[2] - 0.85).abs() < 1e-6);
    assert!((s.pbr_ext[3] - 0.05).abs() < 1e-6);
    let aniso_i16 = ((s.meta[2] >> 16) & 0xFFFF) as u16 as i16;
    assert!((f32::from(aniso_i16) / 32767.0 - 0.6).abs() < 1e-3);

    let (opaque, translucent) = partition_visible_bodies(&scene);
    assert!(opaque.is_empty());
    assert_eq!(translucent, vec![BodyId(1)]);
    Ok(())
}

#[test]
fn live_frame_overrides_apply_zero_copy_camera_hover_faces_and_preview_bodies()
-> Result<(), ViewError> {
    use crate::scene::HoverState;
    use std::collections::BTreeSet;

    let mut model = BrepModel::new();
    let s1 = model.make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
    let s2 = model.make_box([40.0, 0.0, 0.0], [50.0, 10.0, 10.0])?;

    let mut scene = CadScene::new();
    scene.add_solid(
        BodyId(1),
        "Base",
        &model,
        s1,
        TessellationLod::Drag,
        DisplayMaterial::aluminum(),
    )?;
    let fid = scene
        .bodies
        .get(&BodyId(1))
        .and_then(|b| b.mesh.triangle_faces.first().copied())
        .ok_or(ViewError::EmptyScene)?;

    let mut preview_scene = CadScene::new();
    preview_scene.add_solid(
        BodyId(2),
        "GhostPreview",
        &model,
        s2,
        TessellationLod::Drag,
        DisplayMaterial::translucent_xray(),
    )?;
    let preview_map = preview_scene.bodies;

    let mut cam = scene.camera;
    cam.eye = [120.0, -80.0, 60.0];
    let mut hovered_faces = BTreeSet::new();
    hovered_faces.insert((BodyId(1), fid));
    let overrides = LiveFrameOverrides {
        camera: Some(&cam),
        hover: Some(HoverState {
            body_id: Some(BodyId(1)),
            face_id: Some(fid),
            ..HoverState::default()
        }),
        hovered_faces: Some(&hovered_faces),
        preview_bodies: Some(&preview_map),
        viewcube_hovered: None,
    };

    let styles = pack_body_styles_with_overrides(&scene, &overrides, None);
    assert_eq!(styles.len(), 2);
    assert_ne!(styles[0].meta[1] & BODY_FLAG_HOVERED, 0);

    let faces = pack_selected_faces_with_overrides(&scene, &overrides, None);
    assert!(
        faces
            .iter()
            .any(|f| f.body_id == 1 && f.face_id == (fid.index() | HOVER_FACE_BIT))
    );

    let (opaque, translucent) = partition_visible_bodies_with_overrides(&scene, &overrides);
    assert_eq!(opaque, vec![BodyId(1)]);
    assert_eq!(translucent, vec![BodyId(2)]);

    let grid_u = grid_uniforms_with_camera(&cam, [0.0; 3], 16.0 / 9.0, ThemeMode::Dark);
    assert!((grid_u.eye_offset_step[0] - 120.0).abs() < 1e-3);
    Ok(())
}

#[test]
fn section_cap_cache_key_invariant_on_camera_and_invalidates_on_section_or_body_change()
-> Result<(), ViewError> {
    let mut model = BrepModel::new();
    let solid = model.make_box([0.0, 0.0, 0.0], [20.0, 20.0, 20.0])?;
    let mut scene = CadScene::new();
    scene.add_solid(
        BodyId(1),
        "Block",
        &model,
        solid,
        TessellationLod::Drag,
        DisplayMaterial::aluminum(),
    )?;
    scene
        .section
        .planes
        .push(SectionPlane::new([0.0, 0.0, 10.0], [0.0, 0.0, 1.0])?);

    let key0 = SectionCapCacheKey::from_scene(&scene, None, [0.0; 3], ThemeMode::Dark);

    // Camera orbit and hover must not invalidate section cap geometry cache.
    scene.camera.orbit(0.45, -0.2);
    scene.hover.body_id = Some(BodyId(1));
    let key_orbit = SectionCapCacheKey::from_scene(&scene, None, [0.0; 3], ThemeMode::Dark);
    assert_eq!(key0, key_orbit);

    // Theme, RTE origin, section plane movement, and preview body changes must invalidate.
    let key_light = SectionCapCacheKey::from_scene(&scene, None, [0.0; 3], ThemeMode::Light);
    assert_ne!(key0, key_light);

    let key_rte = SectionCapCacheKey::from_scene(&scene, None, [10.0, 0.0, 0.0], ThemeMode::Dark);
    assert_ne!(key0, key_rte);

    let mut moved_scene = scene.clone();
    moved_scene.section.planes[0].origin[2] = 12.0;
    let key_moved_plane =
        SectionCapCacheKey::from_scene(&moved_scene, None, [0.0; 3], ThemeMode::Dark);
    assert_ne!(key0, key_moved_plane);

    let mut preview = BTreeMap::new();
    if let Some(body) = scene.bodies.get(&BodyId(1)) {
        let mut pb = body.clone();
        pb.mark_geometry_dirty();
        preview.insert(BodyId(1), pb);
    }
    let key_preview =
        SectionCapCacheKey::from_scene(&scene, Some(&preview), [0.0; 3], ThemeMode::Dark);
    assert_ne!(key0, key_preview);
    Ok(())
}

#[test]
fn section_cap_cache_key_invalidates_on_direct_vertex_scalars_updates() -> Result<(), ViewError> {
    let mut model = BrepModel::new();
    let solid = model.make_box([0.0, 0.0, 0.0], [20.0, 20.0, 20.0])?;
    let mut scene = CadScene::new();
    scene.add_solid(
        BodyId(1),
        "Block",
        &model,
        solid,
        TessellationLod::Drag,
        DisplayMaterial::aluminum(),
    )?;
    scene
        .section
        .planes
        .push(SectionPlane::new([0.0, 0.0, 10.0], [0.0, 0.0, 1.0])?);

    let vcount = scene
        .bodies
        .get(&BodyId(1))
        .ok_or(ViewError::EmptyScene)?
        .mesh
        .welded_positions
        .len();
    assert!(vcount >= 3);

    if let Some(body) = scene.bodies.get_mut(&BodyId(1)) {
        body.vertex_scalars = Some(vec![1.0_f32; vcount]);
    }
    let key_base = SectionCapCacheKey::from_scene(&scene, None, [0.0; 3], ThemeMode::Dark);

    // Mutate first scalar directly without bumping geometry_revision.
    if let Some(scalars) = scene
        .bodies
        .get_mut(&BodyId(1))
        .and_then(|b| b.vertex_scalars.as_mut())
    {
        scalars[0] = 25.0;
    }
    let key_first = SectionCapCacheKey::from_scene(&scene, None, [0.0; 3], ThemeMode::Dark);
    assert_ne!(key_base, key_first);

    // Mutate midpoint scalar directly.
    if let Some(scalars) = scene
        .bodies
        .get_mut(&BodyId(1))
        .and_then(|b| b.vertex_scalars.as_mut())
    {
        scalars[0] = 1.0;
        scalars[vcount / 2] = 50.0;
    }
    let key_mid = SectionCapCacheKey::from_scene(&scene, None, [0.0; 3], ThemeMode::Dark);
    assert_ne!(key_base, key_mid);

    // Mutate last scalar directly.
    if let Some(scalars) = scene
        .bodies
        .get_mut(&BodyId(1))
        .and_then(|b| b.vertex_scalars.as_mut())
    {
        scalars[vcount / 2] = 1.0;
        scalars[vcount - 1] = 100.0;
    }
    let key_last = SectionCapCacheKey::from_scene(&scene, None, [0.0; 3], ThemeMode::Dark);
    assert_ne!(key_base, key_last);

    if let Some(body) = scene.bodies.get_mut(&BodyId(1)) {
        body.vertex_scalars = None;
    }
    let key_none = SectionCapCacheKey::from_scene(&scene, None, [0.0; 3], ThemeMode::Dark);
    assert_ne!(key_base, key_none);
    Ok(())
}

#[test]
fn gpu_thick_and_dashed_2d_overlay_tessellation_emits_quad_geometry() {
    use super::super::types::build_overlay_2d_geometry_scaled;
    use crate::overlay::{OverlayPrimitive, OverlayScene};

    assert!((sanitize_dpi_scale(10.0) - 4.0).abs() < 1e-6);
    assert!((sanitize_dpi_scale(0.1) - 0.5).abs() < 1e-6);

    let mut scene = CadScene::new();
    scene.show_triad = false;
    scene.show_viewcube = false;

    let mut thin_ov = OverlayScene::new();
    thin_ov.push(OverlayPrimitive::Line {
        start: [10.0, 20.0],
        end: [50.0, 20.0],
        color: [1.0, 1.0, 1.0, 1.0],
        width: 1.0,
        dashed: false,
    });
    let (thin_quads, thin_lines) =
        build_overlay_2d_geometry_scaled(&scene, Some(&thin_ov), 320, 240, ThemeMode::Dark, 1.0);
    assert!(thin_quads.is_empty());
    assert_eq!(thin_lines.len(), 2);

    let mut thick_ov = OverlayScene::new();
    thick_ov.push(OverlayPrimitive::Line {
        start: [10.0, 20.0],
        end: [50.0, 20.0],
        color: [1.0, 0.5, 0.2, 1.0],
        width: 2.5,
        dashed: false,
    });
    let (thick_quads, thick_lines) =
        build_overlay_2d_geometry_scaled(&scene, Some(&thick_ov), 320, 240, ThemeMode::Dark, 1.0);
    assert_eq!(thick_quads.len(), 6);
    assert!(thick_lines.is_empty());

    let mut dashed_ov = OverlayScene::new();
    dashed_ov.push(OverlayPrimitive::Line {
        start: [10.0, 20.0],
        end: [42.0, 20.0],
        color: [0.4, 0.8, 1.0, 1.0],
        width: 1.0,
        dashed: true,
    });
    dashed_ov.push(OverlayPrimitive::Polyline {
        points: vec![[60.0, 20.0], [90.0, 20.0], [90.0, 50.0]],
        closed: true,
        color: [0.4, 0.8, 1.0, 1.0],
        width: 2.0,
        dashed: true,
    });
    dashed_ov.push(OverlayPrimitive::Circle {
        center: [160.0, 120.0],
        radius: 18.0,
        color: [0.9, 0.8, 0.2, 1.0],
        width: 2.2,
        filled: false,
    });
    let (quads, lines) =
        build_overlay_2d_geometry_scaled(&scene, Some(&dashed_ov), 320, 240, ThemeMode::Dark, 1.0);
    assert!(lines.is_empty());
    assert_eq!(quads.len() % 3, 0);
    // 4 dashes * 6 verts (Line) + Polyline dashes + 24*6 verts (Circle ring) > 168 vertices.
    assert!(quads.len() > 168);
}
