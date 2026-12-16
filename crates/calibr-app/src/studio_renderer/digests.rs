use std::io::Write;

use crate::state::StudioState;

pub(super) fn prepare_render_state(state: &StudioState, viewport_rect: [u32; 4]) -> StudioState {
    let mut owned = state.clone();
    owned.automation_enabled = false;
    #[cfg(not(target_arch = "wasm32"))]
    {
        owned.axp_host = None;
        owned.viewport_bridge = None;
        owned.live_controller = None;
    }
    owned.set_viewport_size(viewport_rect[2], viewport_rect[3]);
    owned
}

struct HasherWriter<'a>(&'a mut blake3::Hasher);

impl Write for HasherWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn hash_str(h: &mut blake3::Hasher, s: &str) {
    h.update(&(s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

fn hash_f64_slice(h: &mut blake3::Hasher, vals: &[f64]) {
    for &v in vals {
        h.update(&v.to_bits().to_le_bytes());
    }
}

pub(super) fn state_render_digests(
    state: &StudioState,
    viewport_rect: [u32; 4],
) -> ([u8; 32], [u8; 32]) {
    let mut dom_h = blake3::Hasher::new();
    dom_h.update(&state.geometry_revision.to_le_bytes());
    dom_h.update(&viewport_rect[2].to_le_bytes());
    dom_h.update(&viewport_rect[3].to_le_bytes());
    dom_h.update(&state.dpi_scale.to_bits().to_le_bytes());
    dom_h.update(&state.ui_zoom_percent.to_le_bytes());
    if let Some(digest) = state.last_eval_digest {
        dom_h.update(&[1]);
        dom_h.update(&digest.0);
    } else {
        dom_h.update(&[0]);
    }

    let dom_flags = u16::from(state.zen_mode)
        | (u16::from(state.left_dock_open) << 1)
        | (u16::from(state.show_start_hub) << 2)
        | (u16::from(state.startup_modal) << 3)
        | (u16::from(state.dirty_close_prompt) << 4)
        | (u16::from(state.active_mode_pill_open) << 5)
        | (u16::from(state.nav_menu_open) << 6)
        | (u16::from(state.exploded_view) << 7)
        | (u16::from(state.copilot.open) << 8)
        | (u16::from(state.osnap_enabled) << 9)
        | (u16::from(state.ortho_enabled) << 10)
        | (u16::from(state.import_in_progress) << 11)
        | (u16::from(state.wal_recovery_available) << 12)
        | (u16::from(state.pending_sketch_plane_pick) << 13)
        | (u16::from(state.scene.drawing_sheet.is_some()) << 14)
        | (u16::from(state.active_sketch.is_some()) << 15);
    dom_h.update(&dom_flags.to_le_bytes());
    dom_h.update(&[
        u8::from(state.in_sketch_session()),
        u8::from(state.inspector_dismissed),
    ]);
    dom_h.update(&(state.scene.selection.selected_bodies.len() as u64).to_le_bytes());
    for bid in &state.scene.selection.selected_bodies {
        dom_h.update(&bid.0.to_le_bytes());
    }
    dom_h.update(&(state.scene.selection.selected_faces.len() as u64).to_le_bytes());
    dom_h.update(&(state.scene.selection.selected_edges.len() as u64).to_le_bytes());
    dom_h.update(&state.sketch_plane_offset_mm.to_bits().to_le_bytes());
    dom_h.update(&state.explode_factor.to_bits().to_le_bytes());
    if let Some(step_id) = state.explode_selected_step {
        dom_h.update(&[1]);
        dom_h.update(&(step_id as u64).to_le_bytes());
    } else {
        dom_h.update(&[0]);
    }
    if let Some(body_id) = state.explode_draft_body_id {
        dom_h.update(&[1]);
        dom_h.update(&body_id.to_le_bytes());
    } else {
        dom_h.update(&[0]);
    }
    hash_str(&mut dom_h, &state.explode_draft_axis);
    hash_str(&mut dom_h, &state.explode_draft_distance_text);
    dom_h.update(&(state.explode_steps.len() as u64).to_le_bytes());
    for step in &state.explode_steps {
        dom_h.update(&(step.id as u64).to_le_bytes());
        hash_str(&mut dom_h, &step.label);
        dom_h.update(&step.body_id.to_le_bytes());
        hash_f64_slice(&mut dom_h, &step.axis);
        dom_h.update(&step.distance_mm.to_bits().to_le_bytes());
    }
    dom_h.update(&(state.collapsed_bodies.len() as u64).to_le_bytes());
    for &bid in &state.collapsed_bodies {
        dom_h.update(&bid.to_le_bytes());
    }
    dom_h.update(&(state.hole_bodies.len() as u64).to_le_bytes());
    for &bid in &state.hole_bodies {
        dom_h.update(&bid.to_le_bytes());
    }
    let cam = &state.scene.camera;
    hash_f64_slice(
        &mut dom_h,
        &[cam.focal_length_mm, cam.f_stop, cam.focus_distance_mm],
    );
    dom_h.update(&[
        u8::from(state.design_study.running),
        u8::from(state.render_studio.running),
    ]);
    dom_h.update(&state.render_studio.samples_completed.to_le_bytes());
    if let Some((rw, rh, ref bytes)) = state.render_studio.last_frame_rgba {
        dom_h.update(&[1]);
        dom_h.update(&rw.to_le_bytes());
        dom_h.update(&rh.to_le_bytes());
        dom_h.update(&(bytes.len() as u64).to_le_bytes());
    } else {
        dom_h.update(&[0]);
    }

    hash_str(&mut dom_h, &state.doc_title);
    hash_str(&mut dom_h, &state.active_config);
    hash_str(&mut dom_h, &state.fps_label);
    hash_str(&mut dom_h, &state.selection_label);
    hash_str(&mut dom_h, &state.sketch_dof_label);
    hash_str(&mut dom_h, &state.unit_label);
    hash_str(&mut dom_h, &state.drafting_command_input);
    hash_str(&mut dom_h, &state.active_layer);
    hash_str(&mut dom_h, &state.export_path);
    hash_str(&mut dom_h, &state.copilot.prompt_input);
    if let Some(ref pop_id) = state.open_popover_id {
        dom_h.update(&[1]);
        hash_str(&mut dom_h, pop_id);
    } else {
        dom_h.update(&[0]);
    }

    let mut w = HasherWriter(&mut dom_h);
    let _ = serde_json::to_writer(&mut w, &state.theme);
    let _ = serde_json::to_writer(&mut w, &state.lifecycle);
    let _ = serde_json::to_writer(&mut w, &state.workspace);
    let _ = serde_json::to_writer(&mut w, &state.active_profile);
    let _ = serde_json::to_writer(&mut w, &state.active_tool);
    let _ = serde_json::to_writer(&mut w, &state.nav_preset);
    let _ = serde_json::to_writer(&mut w, &state.inspector);
    let _ = serde_json::to_writer(&mut w, &state.toast);
    let _ = serde_json::to_writer(&mut w, &state.command_palette);
    let _ = serde_json::to_writer(&mut w, &state.cascade_dialog);
    let _ = serde_json::to_writer(&mut w, &state.cascade_blocked_feature);
    let _ = serde_json::to_writer(&mut w, &state.rollback_index);
    let _ = serde_json::to_writer(&mut w, &state.collapsed_features);
    let _ = serde_json::to_writer(&mut w, &state.renaming_feature);
    let _ = serde_json::to_writer(&mut w, &state.hovered_feature_id);
    let _ = serde_json::to_writer(&mut w, &state.mass_summary);
    let _ = serde_json::to_writer(&mut w, &state.copilot.active_tab);
    let _ = serde_json::to_writer(&mut w, &state.copilot.popup);
    let _ = serde_json::to_writer(&mut w, &state.active_sim_collector);
    let _ = serde_json::to_writer(&mut w, &state.active_part_collector);
    let _ = serde_json::to_writer(&mut w, &state.scene.shading);
    let _ = serde_json::to_writer(&mut w, &state.scene.hdri_env);
    let _ = serde_json::to_writer(&mut w, &cam.projection);
    let _ = serde_json::to_writer(&mut w, &state.design_study);
    let _ = serde_json::to_writer(&mut w, &state.ergo);
    let _ = serde_json::to_writer(&mut w, &state.ergo.report);
    let _ = serde_json::to_writer(&mut w, &state.print_preflight);
    let _ = serde_json::to_writer(&mut w, &state.render_studio);
    let _ = serde_json::to_writer(&mut w, &state.paper_sheets);
    let _ = serde_json::to_writer(&mut w, &state.drawing_setup_tab);
    let _ = serde_json::to_writer(&mut w, &state.assembly_instance_transforms);
    let _ = serde_json::to_writer(&mut w, &state.assembly_mates);
    let _ = serde_json::to_writer(&mut w, &state.assembly_bom_kind);
    let _ = serde_json::to_writer(&mut w, &state.assembly_last_bom);
    let _ = serde_json::to_writer(&mut w, &state.assembly_last_interference);
    let sim = &state.sim_setup;
    let _ = serde_json::to_writer(&mut w, &sim.study_kind);
    let _ = serde_json::to_writer(&mut w, &sim.element_order);
    let _ = serde_json::to_writer(&mut w, &sim.plot_mode);
    let _ = serde_json::to_writer(&mut w, &sim.load_kind);
    let _ = serde_json::to_writer(&mut w, &sim.load_direction);
    let _ = serde_json::to_writer(&mut w, &sim.min_fos);
    let _ = serde_json::to_writer(&mut w, &sim.last_probe);
    let _ = serde_json::to_writer(&mut w, &sim.total_applied_load_n);
    let _ = serde_json::to_writer(&mut w, &sim.total_reaction_n);
    let _ = serde_json::to_writer(&mut w, &sim.reaction_balance_residual_n);
    let _ = serde_json::to_writer(&mut w, &sim.net_applied_moment_nm);
    let _ = serde_json::to_writer(&mut w, &sim.net_reaction_moment_nm);
    let _ = serde_json::to_writer(&mut w, &sim.moment_balance_residual_n_m);
    let _ = serde_json::to_writer(&mut w, &sim.supports);
    let _ = serde_json::to_writer(&mut w, &sim.loads);
    let _ = serde_json::to_writer(&mut w, &sim.mesh_controls);
    let _ = serde_json::to_writer(&mut w, &sim.selected_node);
    let _ = serde_json::to_writer(&mut w, &sim.thermal_bcs);
    let _ = serde_json::to_writer(&mut w, &sim.contacts);
    let _ = serde_json::to_writer(&mut w, &sim.bolt_preloads);
    dom_h.update(&[
        u8::from(sim.active_tab == crate::state::SimSetupTab::Results),
        u8::from(sim.load_glyphs_visible),
        u8::from(sim.is_solving),
    ]);
    if let Some(ref mesh) = sim.last_fea_mesh {
        dom_h.update(&[1]);
        dom_h.update(&(mesh.nodes.len() as u64).to_le_bytes());
        dom_h.update(&(mesh.elements.len() as u64).to_le_bytes());
    } else {
        dom_h.update(&[0]);
    }
    dom_h.update(&(sim.active_support_idx as u64).to_le_bytes());
    dom_h.update(&(sim.active_load_idx as u64).to_le_bytes());
    hash_str(&mut dom_h, &sim.browser_filter);
    dom_h.update(&[u8::from(state.motion.playing)]);
    dom_h.update(&(state.motion.playback_step as u64).to_le_bytes());
    dom_h.update(&(state.motion.selected_joint_idx as u64).to_le_bytes());
    hash_f64_slice(
        &mut dom_h,
        &[
            state.motion.duration_s,
            state.motion.time_step_s,
            state.motion.gravity_m_s2,
        ],
    );
    dom_h.update(&(state.motion.joints.len() as u64).to_le_bytes());
    for j in &state.motion.joints {
        dom_h.update(&j.id.to_le_bytes());
        hash_str(&mut dom_h, &j.name);
        dom_h.update(&[j.kind as u8, u8::from(j.enabled)]);
        dom_h.update(&j.parent_body.map_or(u64::MAX, |b| b.0).to_le_bytes());
        dom_h.update(&j.child_body.0.to_le_bytes());
        hash_f64_slice(&mut dom_h, &j.axis);
        hash_f64_slice(
            &mut dom_h,
            &[
                j.motor_torque_nm,
                j.damping,
                j.force_n,
                j.stiffness_n_per_m,
                j.rest_length_mm,
            ],
        );
    }
    if let Some(ref st) = state.motion.status {
        dom_h.update(&[1]);
        hash_str(&mut dom_h, st);
    } else {
        dom_h.update(&[0]);
    }
    if let Some(ref err) = state.motion.error {
        dom_h.update(&[1]);
        hash_str(&mut dom_h, err);
    } else {
        dom_h.update(&[0]);
    }
    let motion_time_s = state
        .motion
        .result
        .as_ref()
        .and_then(|r| r.steps.get(state.motion.playback_step))
        .map_or(0.0, |f| f.time_s);
    dom_h.update(&motion_time_s.to_bits().to_le_bytes());
    dom_h.update(
        &state
            .motion
            .result
            .as_ref()
            .map_or(0_u64, |r| r.steps.len() as u64)
            .to_le_bytes(),
    );
    dom_h.update(&(state.motion.fixed_bodies.len() as u64).to_le_bytes());
    for bid in &state.motion.fixed_bodies {
        dom_h.update(&bid.0.to_le_bytes());
    }
    dom_h.update(&(state.cam.gcode_text.len() as u64).to_le_bytes());
    dom_h.update(&[
        u8::from(state.cam.dexel_grid.is_some()),
        u8::from(state.cam.program.is_some()),
        u8::from(state.cam.show_backplot),
        u8::from(state.cam.show_dexel_preview),
    ]);
    hash_str(&mut dom_h, &state.cam.tab);
    dom_h.update(&(state.cam.operations.len() as u64).to_le_bytes());
    dom_h.update(&(state.cam.tools.len() as u64).to_le_bytes());
    dom_h.update(&(state.recent_files.len() as u64).to_le_bytes());
    hash_str(&mut dom_h, &sim.material_id);
    hash_str(&mut dom_h, &sim.material_name);
    hash_str(&mut dom_h, &sim.fixed_set);
    hash_str(&mut dom_h, &sim.load_set);
    hash_f64_slice(
        &mut dom_h,
        &[
            sim.youngs_modulus_mpa,
            sim.poissons_ratio,
            sim.yield_mpa,
            sim.fos_threshold,
            sim.iso_clip_min,
            sim.load_pressure_mpa,
            sim.load_torque_nm,
        ],
    );
    hash_f64_slice(&mut dom_h, &sim.load_force_n);
    dom_h.update(&[u8::from(sim.iso_clip_enabled)]);
    dom_h.update(&[
        u8::from(sim.materials_section_open),
        u8::from(sim.supports_section_open),
        u8::from(sim.loads_section_open),
    ]);
    dom_h.update(
        &sim.expanded_material_body
            .map_or(u64::MAX, |b| b.0)
            .to_le_bytes(),
    );
    dom_h.update(&sim.expanded_support_id.unwrap_or(u64::MAX).to_le_bytes());
    dom_h.update(&sim.expanded_load_id.unwrap_or(u64::MAX).to_le_bytes());
    dom_h.update(
        &sim.material_modal_target_body
            .map_or(u64::MAX, |b| b.0)
            .to_le_bytes(),
    );
    dom_h.update(&(sim.body_materials.len() as u64).to_le_bytes());
    for (bid, mat) in &sim.body_materials {
        dom_h.update(&bid.0.to_le_bytes());
        hash_str(&mut dom_h, &mat.material_id);
        hash_str(&mut dom_h, &mat.material_name);
        hash_f64_slice(
            &mut dom_h,
            &[
                mat.youngs_modulus_mpa,
                mat.poissons_ratio,
                mat.yield_strength_mpa,
                mat.density_kg_m3,
                mat.thermal_conductivity,
                mat.cte,
            ],
        );
    }
    let mat_modal = &state.material_library_modal;
    dom_h.update(&[u8::from(mat_modal.open)]);
    hash_str(&mut dom_h, &mat_modal.category);
    hash_str(&mut dom_h, &mat_modal.search);
    hash_str(&mut dom_h, &mat_modal.preview_slug);
    let dt_modal = &state.design_table_modal;
    dom_h.update(&[u8::from(dt_modal.open)]);
    hash_str(&mut dom_h, &dt_modal.new_config_name);
    dom_h.update(
        &dt_modal
            .selected_config_id
            .unwrap_or(u64::MAX)
            .to_le_bytes(),
    );
    if let Some(patch) = &state.copilot.pending_patch {
        dom_h.update(&[1]);
        hash_str(&mut dom_h, &patch.title);
        hash_str(&mut dom_h, &patch.summary);
        dom_h.update(&(patch.patch.ops.len() as u64).to_le_bytes());
        dom_h.update(&patch.doc_revision.to_le_bytes());
        hash_str(&mut dom_h, &patch.expected_doc_hash);
        dom_h.update(&[u8::from(patch.revision_conflict)]);
    } else {
        dom_h.update(&[0]);
    }
    dom_h.update(&state.left_dock_width_px.unwrap_or(u32::MAX).to_le_bytes());
    dom_h.update(
        &state
            .right_inspector_width_px
            .unwrap_or(u32::MAX)
            .to_le_bytes(),
    );

    if let Some(hud) = &state.dim_hud {
        dom_h.update(&[1]);
        hash_str(&mut dom_h, &hud.title);
        dom_h.update(&(hud.active_idx as u64).to_le_bytes());
        for (name, draft) in &hud.fields {
            hash_str(&mut dom_h, name);
            hash_str(&mut dom_h, draft);
        }
    } else {
        dom_h.update(&[0]);
    }
    if let Some(menu) = &state.context_menu {
        dom_h.update(&[1]);
        hash_f64_slice(&mut dom_h, &[menu.x, menu.y]);
        dom_h.update(&menu.body_id.map_or(u64::MAX, |id| id.0).to_le_bytes());
    } else {
        dom_h.update(&[0]);
    }
    if let Some(prompt) = &state.file_prompt {
        dom_h.update(&[
            1,
            u8::from(matches!(prompt.mode, crate::state::FilePromptMode::Open)),
        ]);
        hash_str(&mut dom_h, &prompt.path_input);
    } else {
        dom_h.update(&[0]);
    }
    if let Some(tut) = &state.active_tutorial {
        dom_h.update(&[1]);
        hash_str(&mut dom_h, &tut.id);
        hash_str(&mut dom_h, &tut.title);
        dom_h.update(&(tut.steps.len() as u64).to_le_bytes());
        dom_h.update(&(tut.current_step as u64).to_le_bytes());
        if let Some(target_id) = tut
            .current_step_ref()
            .and_then(|step| step.target_semantic_id.as_deref())
        {
            dom_h.update(&[1]);
            hash_str(&mut dom_h, target_id);
        } else {
            dom_h.update(&[0]);
        }
    } else {
        dom_h.update(&[0]);
    }
    if let Some((icon, title, shortcut, desc)) = &state.tooltip {
        dom_h.update(&[1]);
        hash_str(&mut dom_h, &format!("{icon:?}"));
        hash_str(&mut dom_h, title);
        hash_str(&mut dom_h, shortcut);
        hash_str(&mut dom_h, desc);
    } else {
        dom_h.update(&[0]);
    }
    dom_h.update(&[u8::from(state.copilot.is_running)]);
    dom_h.update(&(state.active_sheet_index as u64).to_le_bytes());
    dom_h.update(&(state.assembly_components.len() as u64).to_le_bytes());
    for comp in state.assembly_components.values() {
        dom_h.update(&comp.body_id.0.to_le_bytes());
        hash_str(&mut dom_h, &comp.name);
        hash_str(&mut dom_h, &comp.part_number);
        hash_str(&mut dom_h, &comp.material);
        hash_f64_slice(&mut dom_h, &[comp.density_kg_m3]);
        dom_h.update(&[u8::from(comp.is_fastener), u8::from(comp.is_buy_cots)]);
        if let Some(sku) = &comp.vendor_sku {
            dom_h.update(&[1]);
            hash_str(&mut dom_h, sku);
        } else {
            dom_h.update(&[0]);
        }
    }
    for sheet in &state.paper_sheets {
        if let Some(render) = &sheet.cached_render {
            dom_h.update(&[1, u8::from(render.title_block.third_angle)]);
            dom_h.update(&(render.views.len() as u64).to_le_bytes());
            hash_str(&mut dom_h, &render.sheet_size_label);
            hash_str(&mut dom_h, &render.title_block.title);
        } else {
            dom_h.update(&[0]);
        }
    }
    dom_h.update(
        &state
            .isolated_body
            .map_or(u64::MAX, |id| id.0)
            .to_le_bytes(),
    );
    if let Some(last_msg) = state.copilot.messages.last() {
        dom_h.update(&[
            1,
            u8::from(last_msg.is_user),
            u8::from(last_msg.traces_expanded),
        ]);
        hash_str(&mut dom_h, &last_msg.text);
        dom_h.update(&(last_msg.tool_traces.len() as u64).to_le_bytes());
    } else {
        dom_h.update(&[0]);
    }

    dom_h.update(&(state.features.len() as u64).to_le_bytes());
    for feat in &state.features {
        dom_h.update(&feat.id.to_le_bytes());
        hash_str(&mut dom_h, &feat.label);
        dom_h.update(&[u8::from(feat.suppressed), u8::from(feat.rolled_back)]);
    }
    dom_h.update(&(state.bodies.len() as u64).to_le_bytes());
    for body in &state.bodies {
        dom_h.update(&body.id.to_le_bytes());
        hash_str(&mut dom_h, &body.label);
        dom_h.update(&[u8::from(body.visible), u8::from(body.is_open_surface)]);
    }
    dom_h.update(&(state.params.len() as u64).to_le_bytes());
    for param in &state.params {
        hash_str(&mut dom_h, &param.name);
        hash_str(&mut dom_h, &param.expr);
        hash_str(&mut dom_h, &param.value);
        dom_h.update(&[u8::from(param.error.is_some())]);
        if let Some(err) = &param.error {
            hash_str(&mut dom_h, err);
        }
    }
    dom_h.update(&(state.copilot.messages.len() as u64).to_le_bytes());
    dom_h.update(&(state.rollback_index.unwrap_or(usize::MAX) as u64).to_le_bytes());
    if let Some(ref fid) = state.focused_semantic_id {
        dom_h.update(&[1]);
        hash_str(&mut dom_h, fid);
    } else {
        dom_h.update(&[0]);
    }
    if let (Some(anchor), Some(hover)) = (state.sketch_draw_anchor, state.sketch_hover_point) {
        dom_h.update(&[1]);
        hash_f64_slice(&mut dom_h, &anchor);
        hash_f64_slice(&mut dom_h, &hover);
    } else {
        dom_h.update(&[0]);
    }
    dom_h.update(&[u8::from(state.sketch_construction_mode)]);
    dom_h.update(
        &state
            .selected_sketch_constraint
            .map_or(u64::MAX, |id| u64::from(id.0))
            .to_le_bytes(),
    );
    dom_h.update(
        &state
            .hovered_sketch_constraint
            .map_or(u64::MAX, |id| u64::from(id.0))
            .to_le_bytes(),
    );
    if let Some(ref edit) = state.sketch_dim_edit {
        dom_h.update(&[1, u8::from(edit.driven)]);
        dom_h.update(&edit.constraint_id.0.to_le_bytes());
        hash_str(&mut dom_h, &edit.expr_text);
        hash_str(&mut dom_h, &edit.unit);
        hash_f64_slice(&mut dom_h, &edit.screen_pos);
        if let Some(ref err) = edit.error {
            dom_h.update(&[1]);
            hash_str(&mut dom_h, err);
        } else {
            dom_h.update(&[0]);
        }
    } else {
        dom_h.update(&[0]);
    }
    let dom_digest = *dom_h.finalize().as_bytes();

    // Base (viewport + DOM) digest extends `dom_digest` with viewport-only camera/scene/overlay fields.
    let mut base_h = blake3::Hasher::new();
    base_h.update(&dom_digest);
    base_h.update(&state.scene_revision.to_le_bytes());
    base_h.update(&state.sketch_revision.to_le_bytes());
    let cam = &state.scene.camera;
    hash_f64_slice(&mut base_h, &cam.eye);
    hash_f64_slice(&mut base_h, &cam.target);
    hash_f64_slice(&mut base_h, &cam.up);
    hash_f64_slice(
        &mut base_h,
        &[cam.fov_y, cam.ortho_half_height, cam.near, cam.far],
    );
    let vp_flags = u8::from(state.viewcube_hovered)
        | (u8::from(state.show_contrast_matrix) << 1)
        | (u8::from(state.show_curvature_combs) << 2)
        | (u8::from(state.active_sketch.is_some()) << 3);
    base_h.update(&[vp_flags]);
    base_h.update(&(state.active_measures.len() as u64).to_le_bytes());
    base_h.update(&(state.active_gizmo_handles.len() as u64).to_le_bytes());
    let mut bw = HasherWriter(&mut base_h);
    let _ = serde_json::to_writer(&mut bw, &state.overlay);
    if let Some(anchor) = state.sketch_draw_anchor {
        hash_f64_slice(&mut base_h, &anchor);
    }
    if let Some(hover) = state.sketch_hover_point {
        hash_f64_slice(&mut base_h, &hover);
    }

    (dom_digest, *base_h.finalize().as_bytes())
}
