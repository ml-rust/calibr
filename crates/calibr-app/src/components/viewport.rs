//! Interactive 3D CAD viewport hosting [`CalibrViewportWidget`], `NavPreset` pointer orbit/pan/zoom/pick,
//! hover picking, `Select Other` scroll cycling, RMB context menu, floating numeric HUD,
//! WAL crash recovery banner, file/export modals, dirty-close guard, and toasts.

use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use blitz_traits::events::BlitzPointerId;
use calibr::model::{ConfigId, Configuration, Dimension, Unit};
use calibr::view::{NavAction, NavModifiers, NavMouseButton, ProjectionMode, ShadingMode};
use calibr_axp::StudioAction;
use dioxus_native::prelude::dioxus_html::input_data::MouseButton;
use dioxus_native::prelude::dioxus_html::input_data::keyboard_types::{
    Key as KbKey, NamedKey as KbNamedKey,
};
use dioxus_native::prelude::*;
use dioxus_native::winit::window::Window;
use dioxus_native::{CustomWidgetAttr, NodeHandle};

use crate::components::assistant::CopilotDrawer;
use crate::components::icons::{BrandMark, CadIcon, CadIconSvg};
use crate::components::root::{LiveMountedNodes, ViewportInputFocus, register_mounted_node};
use crate::components::widgets::{
    GridCellEdit, GridColumnSpec, GridRowData, PopoverSelect, SelectOption, UnitExprInput,
    VirtualDataGrid,
};
use crate::document::{export_file_dialog, has_native_file_dialog, open_file_dialog};
use crate::state::{
    ContextMenuState, DraftingCommand, FilePromptMode, FilePromptState, InspectorPanel,
    PointerButtonKind, PointerDragState, PopupDragMode, PopupDragState, SimSetupState, StudioState,
    ViewportLiveSlice, WorkspaceMode, WorkspaceProfile,
};
use crate::viewport_bridge::{
    CalibrViewportWidget, SharedViewportBridge, bridge_size, sync_bridge, sync_bridge_live,
};

const RIGHT_CLICK_DRAG_DEADZONE_PX: f64 = 4.0;

fn map_mouse_button(btn: Option<MouseButton>) -> Option<PointerButtonKind> {
    match btn {
        Some(MouseButton::Primary) => Some(PointerButtonKind::Primary),
        Some(MouseButton::Auxiliary) => Some(PointerButtonKind::Auxiliary),
        Some(MouseButton::Secondary) => Some(PointerButtonKind::Secondary),
        _ => None,
    }
}

fn pointer_button_to_nav(btn: PointerButtonKind) -> NavMouseButton {
    match btn {
        PointerButtonKind::Primary => NavMouseButton::Left,
        PointerButtonKind::Auxiliary => NavMouseButton::Middle,
        PointerButtonKind::Secondary => NavMouseButton::Right,
    }
}

/// Dispatches a non-blocking background file import via [`crate::state::shared_axp_tokio_rt`].
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn dispatch_open_file(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    path: PathBuf,
    dismiss_start_hub: bool,
    error_prefix: &'static str,
) {
    {
        let mut app = state.write();
        if app.import_in_progress {
            app.toast = Some((true, "File import already in progress".to_string()));
            sync_bridge(&bridge.read(), &app);
            return;
        }
        if dismiss_start_hub {
            app.dismiss_start_hub();
        }
        app.import_in_progress = true;
        app.toast = Some((false, format!("Importing {}...", path.display())));
        sync_bridge(&bridge.read(), &app);
    }

    let rt = match crate::state::shared_axp_tokio_rt() {
        Ok(rt) => rt,
        Err(err) => {
            let mut app = state.write();
            app.import_in_progress = false;
            app.toast = Some((true, format!("{error_prefix}{err}")));
            sync_bridge(&bridge.read(), &app);
            return;
        }
    };

    let worker_path = path.clone();
    let (tx, rx) = tokio::sync::oneshot::channel();
    rt.spawn_blocking(move || {
        let _ = tx.send(crate::document::import_file_from_disk(&worker_path));
    });

    dioxus_native::prelude::spawn(async move {
        let res = rx.await;
        let mut app = state.write();
        app.import_in_progress = false;
        match res {
            Ok(Ok(outcome)) => {
                if let Err(err) = app.apply_imported_file_result(&path, outcome) {
                    app.toast = Some((true, format!("{error_prefix}{err}")));
                }
            }
            Ok(Err(err)) => {
                app.toast = Some((true, format!("{error_prefix}{err}")));
            }
            Err(_) => {
                app.toast = Some((
                    true,
                    format!("{error_prefix}file import worker terminated unexpectedly"),
                ));
            }
        }
        sync_bridge(&bridge.read(), &app);
    });
}

/// Dispatches synchronous file import on `wasm32` where `tokio::spawn_blocking` is unavailable.
#[cfg(target_arch = "wasm32")]
pub(crate) fn dispatch_open_file(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    path: PathBuf,
    dismiss_start_hub: bool,
    error_prefix: &'static str,
) {
    let mut app = state.write();
    if dismiss_start_hub {
        app.dismiss_start_hub();
    }
    if let Err(err) = app.open_file(&path) {
        app.toast = Some((true, format!("{error_prefix}{err}")));
    }
    sync_bridge(&bridge.read(), &app);
}

fn infer_dim_hud_unit(label: &str) -> &'static str {
    let lower = label.trim().to_ascii_lowercase();
    if lower.contains("angle")
        || lower.contains("deg")
        || lower.contains("draft")
        || lower.contains("rot")
    {
        "deg"
    } else if lower.contains("count") || lower.contains("ratio") || lower.contains("factor") {
        ""
    } else {
        "mm"
    }
}

fn export_ext_for_format(fmt: &str) -> &'static str {
    match fmt {
        "IGES" | "IGES 5.3" | "IGS" => "igs",
        "STL" => "stl",
        "3MF" => "3mf",
        "OBJ" => "obj",
        "GLB" => "glb",
        "DXF" => "dxf",
        "SVG" => "svg",
        "PDF/A-2b" | "PDF" => "pdf",
        _ => "step",
    }
}

fn mode_pill_label(
    workspace: WorkspaceMode,
    profile: WorkspaceProfile,
    shading: ShadingMode,
    tool: CadIcon,
) -> String {
    if workspace == WorkspaceMode::Drawing {
        "Drawing · ISO A3".to_string()
    } else if profile == WorkspaceProfile::Direct {
        "Direct · B-Rep".to_string()
    } else if profile == WorkspaceProfile::Maker {
        "Maker · Shapes".to_string()
    } else if shading == ShadingMode::RealisticPbr {
        "Studio PBR · ACES".to_string()
    } else if workspace == WorkspaceMode::Assembly {
        if tool == CadIcon::MoveFace {
            "Assembly · Explode".to_string()
        } else {
            "Assembly · Mates".to_string()
        }
    } else if workspace == WorkspaceMode::SheetMetal {
        "Sheet Metal · Bend".to_string()
    } else if workspace == WorkspaceMode::Sim {
        "Sim FEA · Von Mises".to_string()
    } else if workspace == WorkspaceMode::Cam {
        "CAM · Toolpaths".to_string()
    } else if workspace == WorkspaceMode::Motion {
        "Motion · MBD".to_string()
    } else {
        tool.label().to_string()
    }
}

fn shading_label(mode: ShadingMode) -> &'static str {
    match mode {
        ShadingMode::ShadedWithEdges => "Shaded + Edges",
        ShadingMode::RealisticPbr => "Realistic PBR",
        ShadingMode::Wireframe => "Wireframe",
        ShadingMode::HiddenLine => "Hidden Line (HLR)",
        ShadingMode::Zebra => "Zebra Stripes",
        ShadingMode::Curvature => "Curvature",
        ShadingMode::DraftAngle => "Draft Angle",
    }
}

const ALL_SHADING_MODES: [ShadingMode; 7] = [
    ShadingMode::ShadedWithEdges,
    ShadingMode::RealisticPbr,
    ShadingMode::HiddenLine,
    ShadingMode::Wireframe,
    ShadingMode::Zebra,
    ShadingMode::Curvature,
    ShadingMode::DraftAngle,
];

/// Center 3D CAD viewport stage with interactive pointer bindings and floating overlays.
#[component]
pub fn Viewport() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = use_context::<LiveMountedNodes>();
    let viewport_live = use_hook(|| {
        try_consume_context::<ViewportLiveSlice>()
            .unwrap_or_else(|| ViewportLiveSlice::new(&state.read()))
    });
    let mut stage_mounted: CopyValue<Option<Rc<MountedData>>> = use_hook(|| CopyValue::new(None));
    let mut popup_drag: Signal<Option<PopupDragState>> = use_context_provider(|| Signal::new(None));
    let vp_focus = try_consume_context::<Signal<Option<ViewportInputFocus>>>();
    let has_window = try_consume_context::<Arc<dyn Window>>().is_some();

    let widget_attr = use_hook(|| {
        let widget = CalibrViewportWidget::new(bridge.read().clone());
        CustomWidgetAttr::new(widget)
    });

    let (
        shading,
        projection,
        active_tool,
        mass_summary,
        startup_modal,
        inspector,
        command_palette,
        cascade_dialog,
        tooltip,
        toast,
        show_contrast_matrix,
        zen_mode,
        dim_hud,
        context_menu,
        file_prompt,
        hovered_file,
        dirty_close_prompt,
        wal_count,
        export_path,
        pick_hits_len,
        isolated_body,
        workspace,
        active_profile,
        has_drawing_sheet,
        drafting_bar_visible,
        drafting_input,
        paper_sheets,
        active_sheet_index,
        doc_title,
    ) = {
        let app = state.read();
        let out = (
            app.scene.shading,
            app.scene.camera.projection,
            app.active_tool,
            app.mass_summary.clone(),
            app.startup_modal,
            app.inspector.clone(),
            app.command_palette.clone(),
            app.cascade_dialog.clone(),
            app.tooltip.clone(),
            app.toast.clone(),
            app.show_contrast_matrix,
            app.zen_mode,
            app.dim_hud.clone(),
            app.context_menu,
            app.file_prompt.clone(),
            app.hovered_file.clone(),
            app.dirty_close_prompt,
            app.history.wal_recovery_patches.len(),
            app.export_path.clone(),
            app.last_pick_hits.len(),
            app.isolated_body,
            app.workspace,
            app.active_profile,
            app.scene.drawing_sheet.is_some(),
            app.is_drafting_bar_visible(),
            app.drafting_command_input.clone(),
            app.paper_sheets.clone(),
            app.active_sheet_index,
            app.doc_title.clone(),
        );
        viewport_live.sync_from_state_if_needed(&app);
        out
    };
    let (
        pending_sketch_plane_pick,
        sketch_plane_offset_mm,
        sketch_live_dims,
        sketch_dim_edit,
        selected_sketch_constraint_info,
        viewport_bounds,
        material_library_modal,
        sim_material_id,
        design_table_modal,
        design_table_configs,
        design_table_params,
        active_config_id,
        active_config_name,
    ) = {
        let app = state.read();
        let live_dims = match (
            app.workspace != WorkspaceMode::Drawing,
            app.sketch_draw_anchor,
            app.sketch_hover_point,
        ) {
            (true, Some(anchor), Some(hover)) => {
                let w = (hover[0] - anchor[0]).abs();
                let h = (hover[1] - anchor[1]).abs();
                let label = format!("{w:.1} × {h:.1} mm");
                let pos = app.active_sketch.as_ref().and_then(|(sk, _)| {
                    let world = sk.plane.lift_point(hover);
                    let (vp_w, vp_h) = app.viewport_size;
                    let proj = app
                        .scene
                        .camera
                        .project_point(world, vp_w.max(1), vp_h.max(1))?;
                    if proj[0].is_finite() && proj[1].is_finite() {
                        let max_x = f64::from(vp_w.saturating_sub(148)).max(12.0);
                        let max_y = f64::from(vp_h.saturating_sub(56)).max(44.0);
                        let x = f64::from(proj[0] + 14.0).clamp(12.0, max_x);
                        let y = f64::from(proj[1] + 14.0).clamp(44.0, max_y);
                        Some([x, y])
                    } else {
                        None
                    }
                });
                Some((label, pos))
            }
            _ => None,
        };
        let sel_con_info = app
            .selected_sketch_constraint
            .filter(|_| app.sketch_dim_edit.is_none())
            .and_then(|cid| {
                let (sk, _) = app.active_sketch.as_ref()?;
                let entry = sk.constraints.get(&cid)?;
                Some((cid, format!("{:?}", entry.constraint)))
            });
        (
            app.pending_sketch_plane_pick,
            app.sketch_plane_offset_mm,
            live_dims,
            app.sketch_dim_edit.clone(),
            sel_con_info,
            app.viewport_size,
            app.material_library_modal.clone(),
            app.sim_setup.material_id.clone(),
            app.design_table_modal.clone(),
            app.history
                .doc
                .configs()
                .into_iter()
                .map(Configuration::from)
                .collect::<Vec<_>>(),
            app.history
                .doc
                .params()
                .into_iter()
                .map(|p| (p.name.clone(), p.expr.clone()))
                .collect::<Vec<_>>(),
            app.active_config_id.map(|id| id.0),
            app.active_config.clone(),
        )
    };

    let proj_label = match projection {
        ProjectionMode::Perspective => "Persp",
        ProjectionMode::Orthographic => "Ortho",
    };
    let in_drawing_workspace = workspace == WorkspaceMode::Drawing;
    let toast_raised = drafting_bar_visible || (!zen_mode && workspace == WorkspaceMode::Drawing);
    let live_down = viewport_live.clone();
    let live_move = viewport_live.clone();
    let live_up = viewport_live.clone();
    let live_cancel = viewport_live.clone();
    let live_wheel = viewport_live.clone();
    let live_proj = viewport_live.clone();
    let live_fit = viewport_live.clone();
    let live_iso = viewport_live;

    rsx! {
        section {
            class: "viewport-stage-shell",
            onmousemove: move |evt| {
                let Some(active_drag) = *popup_drag.read() else {
                    return;
                };
                let coords = evt.client_coordinates();
                let dx = coords.x as f32 - active_drag.start_pointer_x;
                let dy = coords.y as f32 - active_drag.start_pointer_y;
                let mut app = state.write();
                if let Some((w, h)) = bridge_size(&bridge.read()) {
                    app.set_viewport_size(w, h);
                }
                let (vp_w, vp_h) = (app.viewport_size.0 as f32, app.viewport_size.1 as f32);
                let mut next = active_drag.start_geom;
                match active_drag.mode {
                    PopupDragMode::Move => {
                        let base_x = if active_drag.start_geom.docked_right {
                            (vp_w - active_drag.start_geom.width - 12.0).max(12.0)
                        } else {
                            active_drag.start_geom.x
                        };
                        next.x = base_x + dx;
                        next.y += dy;
                        next.docked_right = (next.x + next.width + 24.0) >= vp_w;
                    }
                    PopupDragMode::ResizeBottomRight => {
                        next.width += dx;
                        next.height += dy;
                        next.docked_right = false;
                    }
                    PopupDragMode::ResizeLeft => {
                        let clamped_w = (active_drag.start_geom.width - dx).clamp(300.0, 640.0);
                        let applied_dx = active_drag.start_geom.width - clamped_w;
                        if !active_drag.start_geom.docked_right {
                            next.x = active_drag.start_geom.x + applied_dx;
                        }
                        next.width = clamped_w;
                    }
                    PopupDragMode::ResizeBottom => {
                        next.height += dy;
                    }
                }
                next.clamp_to_viewport(vp_w, vp_h);
                app.copilot.popup = next;
            },
            onmouseup: move |_| {
                if popup_drag.read().is_some() {
                    popup_drag.set(None);
                    state.write().assistant_save_popup_geometry();
                }
            },
            div {
                class: "viewport-canvas-stage",
                onmounted: move |evt| {
                    stage_mounted.set(Some(evt.data()));
                },
                onpointerdown: move |evt: PointerEvent| {
                    if let Some(ref handle) = *stage_mounted.read()
                        && let Some(nh) = handle.downcast::<NodeHandle>()
                        && let Some(pid) = BlitzPointerId::from_i32(evt.pointer_id())
                    {
                        let _ = nh.set_pointer_capture(pid);
                    }
                },
                onpointerup: move |evt: PointerEvent| {
                    if let Some(ref handle) = *stage_mounted.read()
                        && let Some(nh) = handle.downcast::<NodeHandle>()
                        && let Some(pid) = BlitzPointerId::from_i32(evt.pointer_id())
                    {
                        let _ = nh.release_pointer_capture(pid);
                    }
                },
                onpointercancel: move |evt: PointerEvent| {
                    if let Some(ref handle) = *stage_mounted.read()
                        && let Some(nh) = handle.downcast::<NodeHandle>()
                        && let Some(pid) = BlitzPointerId::from_i32(evt.pointer_id())
                    {
                        let _ = nh.release_pointer_capture(pid);
                    }
                    let _ = live_cancel.take_pointer_drag();
                },
                onmousedown: move |evt| {
                    let coords = evt.element_coordinates();
                    let btn = map_mouse_button(evt.trigger_button());
                    let mods_in = evt.modifiers();
                    let nav_mods = NavModifiers {
                        shift: mods_in.shift(),
                        ctrl: mods_in.ctrl(),
                        alt: mods_in.alt(),
                        meta: mods_in.meta(),
                    };
                    let mut consumed = false;
                    let action = {
                        let mut app = state.write();
                        live_down.flush_to_state(&mut app);
                        app.context_menu = None;
                        #[cfg(not(target_arch = "wasm32"))]
                        app.publish_activity(
                            calibr_axp::ActorKind::Human,
                            calibr_axp::ActivityPhase::PointerActive {
                                action: "press".to_owned(),
                            },
                            None,
                        );
                        if let Some((w, h)) = bridge_size(&bridge.read()) {
                            app.set_viewport_size(w, h);
                        }
                        if btn == Some(PointerButtonKind::Primary)
                            && app.pending_sketch_plane_pick
                            && app.pick_sketch_plane_or_face_at(coords.x, coords.y)
                        {
                            consumed = true;
                            sync_bridge(&bridge.read(), &app);
                            live_down.reset_from_state(&app);
                            None
                        } else if btn == Some(PointerButtonKind::Primary)
                            && app.begin_gizmo_drag(coords.x, coords.y)
                        {
                            consumed = true;
                            sync_bridge(&bridge.read(), &app);
                            live_down.reset_from_state(&app);
                            live_down.seed_gizmo_context_from_state(&app);
                            None
                        } else if btn == Some(PointerButtonKind::Primary)
                            && app.sketch_pointer_down(coords.x, coords.y)
                        {
                            consumed = true;
                            sync_bridge(&bridge.read(), &app);
                            live_down.reset_from_state(&app);
                            None
                        } else {
                            let resolved = btn
                                .map(pointer_button_to_nav)
                                .and_then(|nb| app.nav_preset.resolve_drag(nb, nav_mods));
                            live_down.reset_from_state(&app);
                            resolved
                        }
                    };
                    if consumed {
                        live_down.set_pointer_drag(PointerDragState::default());
                    } else {
                        live_down.set_pointer_drag(PointerDragState {
                            action,
                            button: btn,
                            last_x: coords.x,
                            last_y: coords.y,
                            moved_px: 0.0,
                            drag_engaged: btn != Some(PointerButtonKind::Secondary),
                        });
                    }
                },
                onmousemove: move |evt| {
                    let coords = evt.element_coordinates();
                    let cur = live_move.pointer_drag();
                    if let Some((w, h)) = bridge_size(&bridge.read()) {
                        live_move.set_viewport_size(w, h);
                    }
                    if live_move.is_gizmo_or_sketch_active(cur.action.is_none()) {
                        if live_move.has_active_gizmo_drag() {
                            if live_move.update_gizmo_drag_live(coords.x, coords.y) {
                                sync_bridge_live(&bridge.read(), &live_move);
                            }
                            return;
                        }
                        if live_move.sketch_pointer_move_live(coords.x, coords.y) {
                            sync_bridge_live(&bridge.read(), &live_move);
                            return;
                        }
                        if live_move.is_sketch_draw_tool_active() {
                            return;
                        }
                    }
                    if let Some(action) = cur.action {
                        let dx = coords.x - cur.last_x;
                        let dy = coords.y - cur.last_y;
                        let next_moved = cur.moved_px + dx.hypot(dy);
                        let engaged =
                            cur.drag_engaged || next_moved >= RIGHT_CLICK_DRAG_DEADZONE_PX;
                        live_move.set_pointer_drag(PointerDragState {
                            action: cur.action,
                            button: cur.button,
                            last_x: coords.x,
                            last_y: coords.y,
                            moved_px: next_moved,
                            drag_engaged: engaged,
                        });
                        if !engaged {
                            return;
                        }

                        match action {
                            NavAction::Orbit => live_move.orbit_by_live(dx, dy),
                            NavAction::Pan => live_move.pan_by_live(dx, dy),
                            NavAction::Zoom => live_move.zoom_by_live(dy, coords.x, coords.y),
                        }
                        sync_bridge_live(&bridge.read(), &live_move);
                    } else if cur.button.is_none() {
                        // Live cached-BVH hover picking (repaints only when hovered entity changes).
                        if live_move.hover_at_live(&bridge.read(), coords.x, coords.y) {
                            sync_bridge_live(&bridge.read(), &live_move);
                        }
                    } else {
                        let dx = coords.x - cur.last_x;
                        let dy = coords.y - cur.last_y;
                        live_move.set_pointer_drag(PointerDragState {
                            action: cur.action,
                            button: cur.button,
                            last_x: coords.x,
                            last_y: coords.y,
                            moved_px: cur.moved_px + dx.hypot(dy),
                            drag_engaged: cur.drag_engaged,
                        });
                    }
                },
                onmouseup: move |evt| {
                    let cur = live_up.take_pointer_drag();
                    {
                        let mut app = state.write();
                        live_up.flush_to_state(&mut app);
                        if app.active_gizmo_drag.is_some() {
                            if let Err(err) = app.commit_gizmo_drag() {
                                app.toast = Some((true, format!("{err}")));
                            }
                            sync_bridge(&bridge.read(), &app);
                            live_up.reset_from_state(&app);
                            return;
                        }
                        if app.sketch_pointer_up() {
                            sync_bridge(&bridge.read(), &app);
                            live_up.reset_from_state(&app);
                            return;
                        }
                    }
                    if cur.moved_px < RIGHT_CLICK_DRAG_DEADZONE_PX {
                        let coords = evt.element_coordinates();
                        if cur.button == Some(PointerButtonKind::Primary) {
                            let mut app = state.write();
                            if let Some((w, h)) = bridge_size(&bridge.read()) {
                                app.set_viewport_size(w, h);
                            }
                            app.pick_at(coords.x, coords.y);
                            if app.sim_setup.probe_mode
                                && app.sim_setup.last_fea_mesh.is_some()
                                && let Some(hit) = app.last_pick_hits.first().copied()
                            {
                                let _ = app.probe_stress_at_point(hit.point);
                            }
                            #[cfg(not(target_arch = "wasm32"))]
                            app.publish_activity(
                                calibr_axp::ActorKind::Human,
                                calibr_axp::ActivityPhase::PointerActive {
                                    action: "pick".to_owned(),
                                },
                                None,
                            );
                            sync_bridge(&bridge.read(), &app);
                            live_up.reset_from_state(&app);
                        } else if cur.button == Some(PointerButtonKind::Secondary) {
                            let mut app = state.write();
                            if let Some((w, h)) = bridge_size(&bridge.read()) {
                                app.set_viewport_size(w, h);
                            }
                            app.pick_at(coords.x, coords.y);
                            let body_id = app
                                .last_pick_hits
                                .first()
                                .map(|h| h.body_id)
                                .or_else(|| app.scene.hover.body_id);
                            let face_id = app.scene.hover.face_id.or_else(|| {
                                app.scene
                                    .selection
                                    .selected_faces
                                    .iter()
                                    .next()
                                    .map(|&(_, f)| f)
                            });
                            let edge_id = app.scene.hover.edge_id.or_else(|| {
                                app.scene
                                    .selection
                                    .selected_edges
                                    .iter()
                                    .next()
                                    .map(|&(_, e)| e)
                            });
                            app.context_menu = Some(ContextMenuState {
                                x: coords.x,
                                y: coords.y,
                                body_id,
                                face_id,
                                edge_id,
                            });
                            sync_bridge(&bridge.read(), &app);
                            live_up.reset_from_state(&app);
                        }
                    } else if cur.drag_engaged && cur.action.is_some() {
                        let app = state.read();
                        sync_bridge(&bridge.read(), &app);
                        live_up.reset_from_state(&app);
                    }
                },
                onwheel: move |evt| {
                    let wheel = evt.delta().strip_units();
                    let delta_x = wheel.x;
                    let delta_y = wheel.y;
                    let mods = evt.modifiers();
                    let alt = mods.alt();
                    let ctrl = mods.ctrl() || mods.meta();
                    let coords = evt.element_coordinates();
                    let mut app = state.write();
                    live_wheel.flush_to_state(&mut app);
                    if let Some((w, h)) = bridge_size(&bridge.read()) {
                        app.set_viewport_size(w, h);
                    }
                    // Scroll-to-cycle `Select Other` when Alt is held or RMB context menu is open.
                    if (alt || app.context_menu.is_some()) && app.last_pick_hits.len() > 1 {
                        let step = if delta_y >= 0.0 { 1 } else { -1 };
                        app.cycle_select_other(step);
                        sync_bridge(&bridge.read(), &app);
                        live_wheel.reset_from_state(&app);
                        return;
                    }
                    // Route two-finger trackpad scroll deltas to pan when Trackpad preset is active.
                    if app.nav_preset.bindings().two_finger_pan && !ctrl && !alt {
                        app.pan_by(delta_x, -delta_y);
                        sync_bridge(&bridge.read(), &app);
                        live_wheel.reset_from_state(&app);
                        return;
                    }
                    let (w, h) = app.viewport_size;
                    let ndc_x = (coords.x / f64::from(w.max(1))) * 2.0 - 1.0;
                    let ndc_y = 1.0 - (coords.y / f64::from(h.max(1))) * 2.0;
                    app.zoom_wheel(delta_y, ndc_x, ndc_y);
                    sync_bridge(&bridge.read(), &app);
                    live_wheel.reset_from_state(&app);
                },
                object {
                    id: "viewport.surface",
                    class: "viewport-surface",
                    data: widget_attr,
                }
            }

            // WAL Crash Recovery Banner (when ModelStore detects uncommitted WAL patches)
            if wal_count > 0 {
                div { class: "wal-banner-wrap",
                    div { class: "wal-banner",
                        span {
                            "Crash recovery: {wal_count} uncommitted WAL edits found in ModelStore."
                        }
                        div { style: "display: flex; flex-direction: row; gap: 6px;",
                            button {
                                class: "primary-btn",
                                onclick: move |_| {
                                    let mut app = state.write();
                                    if let Err(err) = app.apply_wal_recovery() {
                                        app.toast = Some((true, format!("Recovery failed: {err}")));
                                    }
                                    sync_bridge(&bridge.read(), &app);
                                },
                                "Recover"
                            }
                            button {
                                class: "secondary-btn",
                                onclick: move |_| {
                                    state.write().discard_wal_recovery();
                                },
                                "Discard"
                            }
                        }
                    }
                }
            }

            // Drag-and-drop hover indicator
            if let Some(ref hovered_path) = hovered_file {
                div { class: "drop-overlay",
                    span { "Drop to open / import: {hovered_path.display()}" }
                }
            }

            // Top-left HUD pills
            if !zen_mode && !in_drawing_workspace {
                div { class: "vp-hud-top-left",
                    if let Some(tool) = active_tool {
                        div { class: "hud-pill accent",
                            CadIconSvg { icon: tool, size: 14 }
                            span { "{mode_pill_label(workspace, active_profile, shading, tool)}" }
                        }
                    }
                    if let Some(summary) = mass_summary {
                        div { class: "hud-pill mono", "{summary}" }
                    }
                    if isolated_body.is_some() {
                        button {
                            class: "hud-pill accent",
                            onclick: move |_| {
                                let mut app = state.write();
                                if let Some(bid) = app.isolated_body {
                                    app.toggle_isolate_body(bid);
                                    sync_bridge(&bridge.read(), &app);
                                }
                            },
                            "Exit Isolate"
                        }
                    }
                }
            }

            if !zen_mode
                && let Some((ref dims_label, dims_pos)) = sketch_live_dims
            {
                div {
                    class: "sketch-live-dims mono",
                    style: match dims_pos {
                        Some([x, y]) => format!("left: {x:.0}px; top: {y:.0}px;"),
                        None => "left: 50%; top: 14px; transform: translateX(-50%);".to_owned(),
                    },
                    "{dims_label}"
                }
            }

            // Inline Sketch Dimension Callout Editor (`sketch.dim_edit`)
            if !zen_mode && let Some(ref edit) = sketch_dim_edit {
                {
                    let cid = edit.constraint_id;
                    let max_x = f64::from(viewport_bounds.0.saturating_sub(260)).max(16.0);
                    let max_y = f64::from(viewport_bounds.1.saturating_sub(110)).max(48.0);
                    let px_x = (edit.screen_pos[0] + 10.0).clamp(16.0, max_x);
                    let px_y = (edit.screen_pos[1] + 10.0).clamp(48.0, max_y);
                    let is_driven = edit.driven;
                    let expr_for_apply = edit.expr_text.clone();
                    let expr_for_key = edit.expr_text.clone();
                    rsx! {
                        div {
                            id: "sketch.dim_edit.popover",
                            class: "sketch-dim-edit-popover",
                            style: format!("left: {px_x:.0}px; top: {px_y:.0}px;"),
                            onmousedown: move |evt| evt.stop_propagation(),
                            UnitExprInput {
                                id: Some("sketch.dim_edit".to_owned()),
                                label: format!("Dim #{}", cid.0),
                                value: edit.expr_text.clone(),
                                unit: edit.unit.clone(),
                                focused: true,
                                commit_on_blur: false,
                                on_input: move |raw: String| {
                                    let mut app = state.write();
                                    if let Some(ref mut d) = app.sketch_dim_edit {
                                        d.expr_text = raw;
                                        d.error = None;
                                    }
                                },
                                on_commit: move |raw: String| {
                                    let mut app = state.write();
                                    let driven_flag = app
                                        .sketch_dim_edit
                                        .as_ref()
                                        .map_or(is_driven, |d| d.driven);
                                    if let Err(err) =
                                        app.commit_sketch_dim_edit(cid, &raw, driven_flag)
                                    {
                                        app.toast = Some((true, format!("{err}")));
                                    }
                                    app.text_input_focused = false;
                                    sync_bridge(&bridge.read(), &app);
                                },
                                on_key_down: move |evt: KeyboardEvent| {
                                    match evt.key() {
                                        KbKey::Named(KbNamedKey::Enter) => {
                                            evt.prevent_default();
                                            let mut app = state.write();
                                            let (raw, driven_flag) = app
                                                .sketch_dim_edit
                                                .as_ref()
                                                .map_or((expr_for_key.clone(), is_driven), |d| {
                                                    (d.expr_text.clone(), d.driven)
                                                });
                                            if let Err(err) =
                                                app.commit_sketch_dim_edit(cid, &raw, driven_flag)
                                            {
                                                app.toast = Some((true, format!("{err}")));
                                            }
                                            app.text_input_focused = false;
                                            sync_bridge(&bridge.read(), &app);
                                        }
                                        KbKey::Named(KbNamedKey::Escape) => {
                                            evt.prevent_default();
                                            let mut app = state.write();
                                            app.sketch_dim_edit = None;
                                            app.text_input_focused = false;
                                            app.bump_sketch_revision();
                                            sync_bridge(&bridge.read(), &app);
                                        }
                                        _ => {}
                                    }
                                },
                            }
                            div { class: "sketch-dim-edit-actions",
                                button {
                                    id: "sketch.dim_edit.driven",
                                    class: if is_driven { "chip-btn active" } else { "chip-btn" },
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        if let Err(err) = app.toggle_sketch_constraint_driven(cid) {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    if is_driven { "Driven" } else { "Driving" }
                                }
                                button {
                                    id: "sketch.dim_edit.apply",
                                    class: "primary-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        let (raw, driven_flag) = app
                                            .sketch_dim_edit
                                            .as_ref()
                                            .map_or((expr_for_apply.clone(), is_driven), |d| {
                                                (d.expr_text.clone(), d.driven)
                                            });
                                        if let Err(err) =
                                            app.commit_sketch_dim_edit(cid, &raw, driven_flag)
                                        {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                        app.text_input_focused = false;
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "Apply"
                                }
                                button {
                                    id: "sketch.dim_edit.cancel",
                                    class: "secondary-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        app.sketch_dim_edit = None;
                                        app.text_input_focused = false;
                                        app.bump_sketch_revision();
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "Cancel"
                                }
                            }
                            if let Some(ref err) = edit.error {
                                div { class: "inspector-error", "{err}" }
                            }
                        }
                    }
                }
            }

            // Selected Sketch Constraint Pill with Delete action
            if !zen_mode && let Some((cid, ref con_summary)) = selected_sketch_constraint_info {
                div {
                    id: "sketch.constraint_pill",
                    class: "sketch-constraint-pill mono",
                    onmousedown: move |evt| evt.stop_propagation(),
                    span { "Constraint #{cid.0}: {con_summary}" }
                    button {
                        id: "sketch.constraint_delete",
                        class: "secondary-btn",
                        onclick: move |_| {
                            let mut app = state.write();
                            if app.delete_selected_sketch_items() {
                                sync_bridge(&bridge.read(), &app);
                            }
                        },
                        "Delete"
                    }
                }
            }

            // 3D Datum-Plane Picker Bar when entering Sketch without an active sketch/face
            if !zen_mode && workspace == WorkspaceMode::Sketch && pending_sketch_plane_pick {
                div { class: "datum-picker-wrap",
                    div {
                        class: "datum-picker-bar",
                        onmousedown: move |evt| evt.stop_propagation(),
                    span { class: "datum-picker-title", "Sketch Plane" }
                    for (plane_slug, plane_label, sem_id, tone_cls) in [
                        ("xy", "XY", "sketch.pick_plane.xy", "datum-plane-btn plane-xy"),
                        ("xz", "XZ", "sketch.pick_plane.xz", "datum-plane-btn plane-xz"),
                        ("yz", "YZ", "sketch.pick_plane.yz", "datum-plane-btn plane-yz"),
                    ] {
                        {
                            let sem_mount = sem_id.to_owned();
                            rsx! {
                                button {
                                    key: "datum-{plane_slug}",
                                    id: "{sem_id}",
                                    class: "{tone_cls}",
                                    onmounted: move |evt| {
                                        register_mounted_node(
                                            mounted_nodes,
                                            state,
                                            sem_mount.clone(),
                                            evt.data(),
                                        );
                                    },
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        let offset = app.sketch_plane_offset_mm;
                                        if let Err(err) = app.dispatch_human_action(
                                            &StudioAction::SketchStart {
                                                plane: Some(plane_slug.to_owned()),
                                                offset_mm: Some(offset),
                                                body_id: None,
                                                face_index: None,
                                            },
                                        ) {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "{plane_label}"
                                }
                            }
                        }
                    }
                    UnitExprInput {
                        id: Some("sketch.pick_plane.offset".to_owned()),
                        label: "Offset".to_owned(),
                        value: format!("{sketch_plane_offset_mm:.1}"),
                        unit: "mm".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) =
                                app.eval_inline_expr(&raw, Some(Dimension::LENGTH), Unit::Mm)
                            {
                                app.sketch_plane_offset_mm = v;
                                app.bump_sketch_revision();
                                sync_bridge(&bridge.read(), &app);
                            }
                        },
                        on_commit: move |raw: String| {
                            let mut app = state.write();
                            match app.eval_inline_expr(&raw, Some(Dimension::LENGTH), Unit::Mm) {
                                Ok(v) => {
                                    app.sketch_plane_offset_mm = v;
                                    app.bump_sketch_revision();
                                    sync_bridge(&bridge.read(), &app);
                                }
                                Err(err) => {
                                    app.toast = Some((true, format!("{err}")));
                                }
                            }
                        },
                    }
                    button {
                        id: "sketch.pick_plane.cancel",
                        class: "secondary-btn",
                        onmounted: move |evt| {
                            register_mounted_node(
                                mounted_nodes,
                                state,
                                "sketch.pick_plane.cancel",
                                evt.data(),
                            );
                        },
                        onclick: move |_| {
                            let mut app = state.write();
                            let _ = app.sketch_finish(true);
                            sync_bridge(&bridge.read(), &app);
                        },
                        "Cancel"
                    }
                    }
                }
            }

            // Floating viewport numeric/expression HUD (`Tab` between dims, `Enter` commit)
            if let Some(hud) = dim_hud {
                div { class: "dim-hud-wrap",
                    div { class: "dim-hud",
                    div { class: "dim-hud-header",
                        span { "{hud.title}" }
                        span { class: "kbd-chip", "Tab · Enter" }
                    }
                    for (idx, (name, val)) in hud.fields.iter().enumerate() {
                        {
                            let row_cls = if idx == hud.active_idx {
                                "dim-hud-row active"
                            } else {
                                "dim-hud-row"
                            };
                            let unit_badge = infer_dim_hud_unit(name);
                            rsx! {
                                UnitExprInput {
                                    key: "hud-{idx}-{name}",
                                    label: name.clone(),
                                    value: val.clone(),
                                    unit: unit_badge.to_owned(),
                                    focused: idx == hud.active_idx,
                                    wrapper_class: Some(row_cls.to_owned()),
                                    on_focus: move |_| {
                                        let mut app = state.write();
                                        if let Some(ref mut h) = app.dim_hud
                                            && idx < h.fields.len()
                                        {
                                            h.active_idx = idx;
                                        }
                                        if let Some(mut focus) = vp_focus {
                                            focus.set(Some(ViewportInputFocus::DimHud));
                                        }
                                    },
                                    on_blur: move |_| {
                                        if let Some(mut focus) = vp_focus
                                            && *focus.read() == Some(ViewportInputFocus::DimHud)
                                        {
                                            focus.set(None);
                                        }
                                    },
                                    on_input: move |v: String| {
                                        let mut app = state.write();
                                        if let Some(ref mut h) = app.dim_hud
                                            && let Some(slot) = h.fields.get_mut(idx)
                                        {
                                            slot.1 = v;
                                            h.active_idx = idx;
                                        }
                                    },
                                    on_key_down: move |evt: KeyboardEvent| {
                                        if has_window {
                                            return;
                                        }
                                        match evt.key() {
                                            KbKey::Named(KbNamedKey::Enter) => {
                                                evt.prevent_default();
                                                let mut app = state.write();
                                                app.commit_dim_hud();
                                                app.text_input_focused = false;
                                                if let Some(mut focus) = vp_focus {
                                                    focus.set(None);
                                                }
                                                sync_bridge(&bridge.read(), &app);
                                            }
                                            KbKey::Named(KbNamedKey::Tab) => {
                                                evt.prevent_default();
                                                let shift = evt.modifiers().shift();
                                                let mut app = state.write();
                                                if let Some(ref mut h) = app.dim_hud
                                                    && !h.fields.is_empty()
                                                {
                                                    let len = h.fields.len();
                                                    h.active_idx = if shift {
                                                        (h.active_idx + len - 1) % len
                                                    } else {
                                                        (h.active_idx + 1) % len
                                                    };
                                                }
                                            }
                                            KbKey::Named(KbNamedKey::Escape) => {
                                                evt.prevent_default();
                                                let mut app = state.write();
                                                app.dim_hud = None;
                                                app.text_input_focused = false;
                                                if let Some(mut focus) = vp_focus {
                                                    focus.set(None);
                                                }
                                                sync_bridge(&bridge.read(), &app);
                                            }
                                            _ => {}
                                        }
                                    },
                                }
                            }
                        }
                    }
                    div { style: "display: flex; flex-direction: row; justify-content: flex-end; gap: 6px; margin-top: 4px;",
                        button {
                            class: "secondary-btn",
                            onclick: move |_| {
                                state.write().dim_hud = None;
                            },
                            "Cancel"
                        }
                        button {
                            class: "primary-btn",
                            onclick: move |_| {
                                let mut app = state.write();
                                app.commit_dim_hud();
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Commit"
                        }
                    }
                }
                }
            }

            // Selection-Adaptive Right-Mouse-Button (RMB) Context Menu
            if let Some(menu) = context_menu {
                div {
                    class: "context-menu",
                    style: format!("left: {:.0}px; top: {:.0}px;", menu.x, menu.y),
                    if menu.face_id.is_some() {
                        button {
                            class: "context-menu-item",
                            onclick: move |_| {
                                let mut app = state.write();
                                app.context_menu = None;
                                app.refresh_gizmo_handles();
                                app.start_direct_edit();
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Push/Pull"
                        }
                        button {
                            class: "context-menu-item",
                            onclick: move |_| {
                                let mut app = state.write();
                                app.context_menu = None;
                                if let Err(err) = app.start_sketch_on_selected_face() {
                                    app.toast = Some((true, format!("{err}")));
                                }
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Sketch on Face"
                        }
                        button {
                            class: "context-menu-item",
                            onclick: move |_| {
                                let mut app = state.write();
                                app.context_menu = None;
                                if let Err(err) = app.append_shell_feature(2.0) {
                                    app.toast = Some((true, format!("{err}")));
                                }
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Shell"
                        }
                        button {
                            class: "context-menu-item",
                            onclick: move |_| {
                                let mut app = state.write();
                                app.context_menu = None;
                                if let Err(err) = app.append_draft_feature(2.0) {
                                    app.toast = Some((true, format!("{err}")));
                                }
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Draft"
                        }
                        button {
                            class: "context-menu-item",
                            onclick: move |_| {
                                let mut app = state.write();
                                app.context_menu = None;
                                app.open_feature_inspector();
                            },
                            "Delete Face"
                        }
                    } else if menu.edge_id.is_some() {
                        button {
                            class: "context-menu-item",
                            onclick: move |_| {
                                let mut app = state.write();
                                app.context_menu = None;
                                if let Err(err) = app.append_fillet_feature(2.0) {
                                    app.toast = Some((true, format!("{err}")));
                                }
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Fillet (G1 Chain)"
                        }
                        button {
                            class: "context-menu-item",
                            onclick: move |_| {
                                let mut app = state.write();
                                app.context_menu = None;
                                if let Err(err) = app.append_chamfer_feature(1.5) {
                                    app.toast = Some((true, format!("{err}")));
                                }
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Chamfer"
                        }
                        button {
                            class: "context-menu-item",
                            onclick: move |_| {
                                let mut app = state.write();
                                app.context_menu = None;
                                let _ = app.run_live_measure();
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Measure"
                        }
                    } else {
                        button {
                            class: "context-menu-item",
                            onclick: move |_| {
                                let mut app = state.write();
                                app.context_menu = None;
                                let _ = app.start_sketch_on_selected_face();
                                sync_bridge(&bridge.read(), &app);
                            },
                            "New Sketch"
                        }
                        button {
                            class: "context-menu-item",
                            onclick: move |_| {
                                let mut app = state.write();
                                app.context_menu = None;
                                let _ = app.fit_all();
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Fit View"
                        }
                    }
                    if let Some(bid) = menu.body_id {
                        button {
                            class: "context-menu-item",
                            onclick: move |_| {
                                let mut app = state.write();
                                app.context_menu = None;
                                app.toggle_isolate_body(bid);
                                sync_bridge(&bridge.read(), &app);
                            },
                            if isolated_body == Some(bid) {
                                "Show All Bodies"
                            } else {
                                "Isolate"
                            }
                        }
                    }
                    if pick_hits_len > 1 {
                        button {
                            class: "context-menu-item",
                            onclick: move |_| {
                                let mut app = state.write();
                                app.cycle_select_other(1);
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Select Other ({pick_hits_len} hits · Scroll)"
                        }
                    }
                }
            }

            // Top-right HUD pills (Shading dropdown, Persp/Ortho, Fit, Iso)
            if !in_drawing_workspace {
            {
                let shading_options: Vec<SelectOption> = ALL_SHADING_MODES
                    .iter()
                    .map(|&mode| {
                        SelectOption::new(format!("{mode:?}"), shading_label(mode))
                    })
                    .collect();
                let selected_shading = format!("{shading:?}");
                rsx! {
                    div {
                        class: "vp-hud-top-right",
                        onmousedown: move |evt| evt.stop_propagation(),
                        div { style: "display: flex; flex-direction: row; gap: 6px; align-items: center;",
                            PopoverSelect {
                                id: "hud.shading".to_owned(),
                                label: String::new(),
                                options: shading_options,
                                selected: selected_shading,
                                compact: true,
                                preferred_width: Some(176.0),
                                on_select: move |mode: String| {
                                    let mut app = state.write();
                                    let _ = app.dispatch_human_action(&StudioAction::ViewShading { mode });
                                    sync_bridge(&bridge.read(), &app);
                                },
                            }
                            button {
                                id: "hud.projection",
                        class: "hud-pill mono",
                        onmounted: move |evt| {
                            register_mounted_node(
                                mounted_nodes,
                                state,
                                "hud.projection",
                                evt.data(),
                            );
                        },
                        onmousedown: move |evt| evt.stop_propagation(),
                        onclick: {
                            let live = live_proj;
                            move |_| {
                                let mut app = state.write();
                                let _ = app
                                    .dispatch_human_action(&StudioAction::ViewProjectionToggle);
                                sync_bridge(&bridge.read(), &app);
                                live.reset_from_state(&app);
                            }
                        },
                        "{proj_label}"
                    }
                    button {
                        id: "hud.fit",
                        class: "hud-pill",
                        onmounted: move |evt| {
                            register_mounted_node(mounted_nodes, state, "hud.fit", evt.data());
                        },
                        onmousedown: move |evt| evt.stop_propagation(),
                        onclick: {
                            let live = live_fit;
                            move |_| {
                                let mut app = state.write();
                                let _ = app.dispatch_human_action(&StudioAction::ViewFit);
                                sync_bridge(&bridge.read(), &app);
                                live.reset_from_state(&app);
                            }
                        },
                        "Fit"
                    }
                            button {
                                id: "hud.iso",
                                class: "hud-pill",
                                onmounted: move |evt| {
                                    register_mounted_node(mounted_nodes, state, "hud.iso", evt.data());
                                },
                                onmousedown: move |evt| evt.stop_propagation(),
                                onclick: {
                                    let live = live_iso;
                                    move |_| {
                                        let mut app = state.write();
                                        let _ = app.dispatch_human_action(&StudioAction::ViewStandard {
                                            view: "iso".to_owned(),
                                        });
                                        sync_bridge(&bridge.read(), &app);
                                        live.reset_from_state(&app);
                                    }
                                },
                                "Iso"
                            }
                        }
                    }
                }
            }
            }

            // Contrast & DPI calibration matrix
            if show_contrast_matrix {
                div { class: "contrast-matrix",
                    div { class: "contrast-row",
                        span { class: "contrast-swatch", style: "background-color: var(--bg-app);" }
                        span { "BG App · AA/AAA" }
                    }
                    div { class: "contrast-row",
                        span { class: "contrast-swatch", style: "background-color: var(--accent);" }
                        span { "Accent Teal · Active" }
                    }
                    div { class: "contrast-row",
                        span { class: "contrast-swatch", style: "background-color: var(--text-primary);" }
                        span { "Ink Primary · ≥7:1" }
                    }
                }
            }

            // Hover Tooltip overlay
            if let Some((icon, title, shortcut, desc)) = tooltip {
                div { class: "tooltip-card",
                    div { style: "display: flex; flex-direction: row; align-items: center; justify-content: space-between;",
                        div { style: "display: flex; flex-direction: row; align-items: center; gap: 6px; font-weight: 600;",
                            CadIconSvg { icon, size: 14 }
                            span { "{title}" }
                        }
                        if !shortcut.is_empty() {
                            span { class: "kbd-chip", "{shortcut}" }
                        }
                    }
                    div { style: "color: var(--text-secondary); font-size: 1.2rem;", "{desc}" }
                }
            }

            // Command Palette overlay (Ctrl+K)
            if let Some((query, items)) = command_palette {
                div { class: "palette-overlay-wrap",
                    div { class: "palette-overlay",
                    div { class: "palette-input-row",
                        CadIconSvg { icon: CadIcon::Search, size: 15 }
                        input {
                            class: "palette-query",
                            r#type: "text",
                            placeholder: "Type a CAD command...",
                            value: "{query}",
                            onfocus: move |_| {
                                state.write().text_input_focused = true;
                                if let Some(mut focus) = vp_focus {
                                    focus.set(Some(ViewportInputFocus::PaletteQuery));
                                }
                            },
                            onblur: move |_| {
                                state.write().text_input_focused = false;
                                if let Some(mut focus) = vp_focus
                                    && *focus.read() == Some(ViewportInputFocus::PaletteQuery)
                                {
                                    focus.set(None);
                                }
                            },
                            oninput: move |evt: FormEvent| {
                                state.write().filter_command_palette(&evt.value());
                            },
                            onkeydown: move |evt: KeyboardEvent| {
                                if has_window {
                                    return;
                                }
                                match evt.key() {
                                    KbKey::Named(KbNamedKey::Enter) => {
                                        evt.prevent_default();
                                        let top_cmd = state
                                            .read()
                                            .command_palette
                                            .as_ref()
                                            .and_then(|(_, list)| {
                                                list.first().map(|(label, _, _)| label.clone())
                                            });
                                        if let Some(cmd_label) = top_cmd {
                                            let mut app = state.write();
                                            if let Err(err) = app.execute_palette_command(&cmd_label)
                                            {
                                                app.toast = Some((true, format!("{err}")));
                                            }
                                            app.text_input_focused = false;
                                            if let Some(mut focus) = vp_focus {
                                                focus.set(None);
                                            }
                                            sync_bridge(&bridge.read(), &app);
                                        }
                                    }
                                    KbKey::Named(KbNamedKey::Escape) => {
                                        evt.prevent_default();
                                        let mut app = state.write();
                                        app.command_palette = None;
                                        app.text_input_focused = false;
                                        if let Some(mut focus) = vp_focus {
                                            focus.set(None);
                                        }
                                    }
                                    _ => {}
                                }
                            },
                        }
                        span { class: "kbd-chip", "Esc" }
                    }
                    div { class: "palette-list",
                        for (idx, (label, shortcut, icon)) in items.iter().enumerate() {
                            button {
                                key: "pal-{idx}-{label}",
                                class: if idx == 0 { "palette-item first" } else { "palette-item" },
                                onclick: {
                                    let cmd_label = label.clone();
                                    move |_| {
                                        let mut app = state.write();
                                        if let Err(err) = app.dispatch_human_action(
                                            &calibr_axp::StudioAction::PaletteExecute {
                                                label: cmd_label.clone(),
                                            },
                                        ) {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    }
                                },
                                div { class: "palette-item-left",
                                    CadIconSvg { icon: *icon, size: 14 }
                                    span { "{label}" }
                                }
                                if !shortcut.is_empty() {
                                    span { class: "kbd-chip", "{shortcut}" }
                                }
                            }
                        }
                    }
                }
                }
            }

            // Welcome / Startup modal
            if startup_modal {
                div { class: "modal-backdrop",
                    div { class: "modal-card",
                        div { class: "modal-header",
                            div { style: "display: flex; flex-direction: row; align-items: center; gap: 8px;",
                                BrandMark { size: 20 }
                                span { class: "modal-title", "Calibr Studio — New Document" }
                            }
                            button {
                                class: "icon-btn",
                                onclick: move |_| {
                                    state.write().startup_modal = false;
                                },
                                "×"
                            }
                        }
                        div { class: "modal-body",
                            div { style: "color: var(--text-secondary); font-size: 1.2rem;",
                                "Pure-Rust parametric B-Rep CAD studio. Select a template or import ISO 10303-21 STEP."
                            }
                            div { class: "template-grid",
                                button {
                                    class: "template-card",
                                    onclick: move |_| {
                                        state.write().startup_modal = false;
                                    },
                                    CadIconSvg { icon: CadIcon::Part, size: 18 }
                                    span { class: "template-card-title", "Parametric Part" }
                                    span { class: "template-card-sub", "mm · ISO · CST DAG" }
                                }
                                button {
                                    class: "template-card",
                                    onclick: move |_| {
                                        state.write().startup_modal = false;
                                    },
                                    CadIconSvg { icon: CadIcon::Assembly, size: 18 }
                                    span { class: "template-card-title", "Assembly" }
                                    span { class: "template-card-sub", "Multi-part mates" }
                                }
                                button {
                                    class: "template-card",
                                    onclick: move |_| {
                                        let use_native = has_window && has_native_file_dialog();
                                        {
                                            let mut app = state.write();
                                            app.startup_modal = false;
                                            if !use_native {
                                                app.file_prompt = Some(FilePromptState {
                                                    mode: FilePromptMode::Open,
                                                    path_input: app.doc_title.clone(),
                                                });
                                                sync_bridge(&bridge.read(), &app);
                                            }
                                        }
                                        if use_native
                                            && let Some(path) = open_file_dialog(None)
                                        {
                                            dispatch_open_file(state, bridge, path, false, "");
                                        }
                                    },
                                    CadIconSvg { icon: CadIcon::Heal, size: 18 }
                                    span { class: "template-card-title", "Import STEP" }
                                    span { class: "template-card-sub", "AP214 / AP242 Heal" }
                                }
                            }
                        }
                    }
                }
            }

            // Pure-Rust File Open / Save Path Prompt Modal (`Ctrl+O` / `Ctrl+S`)
            if let Some(prompt) = file_prompt {
                div { class: "modal-backdrop",
                    div { class: "modal-card",
                        div { class: "modal-header",
                            span { class: "modal-title",
                                match prompt.mode {
                                    FilePromptMode::Open => "Open / Import CAD File",
                                    FilePromptMode::Save => "Save .calibr Document",
                                }
                            }
                            button {
                                class: "icon-btn",
                                onclick: move |_| {
                                    state.write().file_prompt = None;
                                },
                                "×"
                            }
                        }
                        div { class: "modal-body",
                            div { class: "field-row",
                                span { class: "field-label", "Path" }
                                input {
                                    class: "field-input",
                                    r#type: "text",
                                    value: "{prompt.path_input}",
                                    onfocus: move |_| {
                                        state.write().text_input_focused = true;
                                    },
                                    onblur: move |_| {
                                        state.write().text_input_focused = false;
                                    },
                                    oninput: move |evt: FormEvent| {
                                        let v = evt.value();
                                        if let Some(ref mut fp) = state.write().file_prompt {
                                            fp.path_input = v;
                                        }
                                    },
                                }
                            }
                            div { style: "display: flex; flex-direction: row; justify-content: flex-end; gap: 8px;",
                                button {
                                    class: "secondary-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        app.file_prompt = None;
                                        app.text_input_focused = false;
                                    },
                                    "Cancel"
                                }
                                button {
                                    class: "primary-btn",
                                    onclick: move |_| {
                                        let prompt = state.read().file_prompt.clone();
                                        if let Some(fp) = prompt {
                                            match fp.mode {
                                                FilePromptMode::Open => {
                                                    state.write().file_prompt = None;
                                                    dispatch_open_file(
                                                        state,
                                                        bridge,
                                                        PathBuf::from(&fp.path_input),
                                                        false,
                                                        "",
                                                    );
                                                }
                                                FilePromptMode::Save => {
                                                    let mut app = state.write();
                                                    let path = Path::new(&fp.path_input);
                                                    if let Err(err) = app.save_document(path) {
                                                        app.toast = Some((true, format!("{err}")));
                                                    }
                                                    sync_bridge(&bridge.read(), &app);
                                                }
                                            }
                                        }
                                    },
                                    match prompt.mode {
                                        FilePromptMode::Open => "Open",
                                        FilePromptMode::Save => "Save",
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Dirty-Close Guard Confirmation Modal
            if dirty_close_prompt {
                div { class: "modal-backdrop",
                    div { class: "modal-card",
                        div { class: "modal-header",
                            span { class: "modal-title", "Unsaved Changes" }
                            button {
                                class: "icon-btn",
                                onclick: move |_| {
                                    state.write().dirty_close_prompt = false;
                                },
                                "×"
                            }
                        }
                        div { class: "modal-body",
                            div { class: "error-detail",
                                "This document has unsaved parametric edits. Save before closing?"
                            }
                            div { style: "display: flex; flex-direction: row; justify-content: flex-end; gap: 8px;",
                                button {
                                    class: "secondary-btn",
                                    onclick: move |_| {
                                        state.write().dirty_close_prompt = false;
                                    },
                                    "Cancel"
                                }
                                button {
                                    class: "secondary-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        app.history.dirty = false;
                                        app.dirty_close_prompt = false;
                                        app.toast = Some((false, "Unsaved changes discarded".to_string()));
                                    },
                                    "Discard Changes"
                                }
                                button {
                                    class: "primary-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        let target_path = app
                                            .history
                                            .file_path
                                            .clone()
                                            .unwrap_or_else(|| {
                                                std::path::PathBuf::from(&app.doc_title)
                                            });
                                        if let Err(err) = app.save_document(&target_path) {
                                            app.toast = Some((true, format!("Save failed: {err}")));
                                        }
                                    },
                                    "Save"
                                }
                            }
                        }
                    }
                }
            }

            // Unified Export modal (real disk write via calibr::step / calibr::io)
            if let InspectorPanel::ExportModal {
                active_format,
                unit,
                lod_fine,
                tri_count,
                face_count,
                est_bytes,
            } = inspector
            {
                div { class: "modal-backdrop",
                    div { class: "modal-card",
                        div { class: "modal-header",
                            span { class: "modal-title", "Export CAD / Mesh / Vector" }
                            button {
                                class: "icon-btn",
                                onclick: move |_| {
                                    let mut app = state.write();
                                    app.inspector = InspectorPanel::Hidden;
                                    app.text_input_focused = false;
                                },
                                "×"
                            }
                        }
                        div { class: "modal-body",
                            {
                                let export_options: Vec<SelectOption> = [
                                    "STEP AP242",
                                    "IGES 5.3",
                                    "STL",
                                    "3MF",
                                    "OBJ",
                                    "GLB",
                                    "DXF",
                                    "SVG",
                                    "PDF/A-2b",
                                ]
                                .into_iter()
                                .map(|fmt| SelectOption::new(fmt, fmt))
                                .collect();
                                rsx! {
                                    div { class: "field-row",
                                        span { class: "field-label", "Format" }
                                        PopoverSelect {
                                            id: "export.format".to_owned(),
                                            label: String::new(),
                                            options: export_options,
                                            selected: active_format.clone(),
                                            compact: true,
                                            preferred_width: Some(180.0),
                                            on_select: move |fmt: String| {
                                                let mut app = state.write();
                                                if let InspectorPanel::ExportModal {
                                                    ref mut active_format,
                                                    ..
                                                } = app.inspector
                                                {
                                                    *active_format = fmt.clone();
                                                }
                                                let ext = export_ext_for_format(&fmt);
                                                app.export_path = format!("calibr_export.{ext}");
                                            },
                                        }
                                    }
                                }
                            }
                            div { class: "inspector-card",
                                div { class: "field-row",
                                    span { class: "field-label", "Output Path" }
                                    div { style: "display: flex; flex-direction: row; gap: 4px; flex: 1; min-width: 0;",
                                        input {
                                            class: "field-input",
                                            r#type: "text",
                                            value: "{export_path}",
                                            onfocus: move |_| {
                                                state.write().text_input_focused = true;
                                            },
                                            onblur: move |_| {
                                                state.write().text_input_focused = false;
                                            },
                                            oninput: move |evt: FormEvent| {
                                                state.write().export_path = evt.value();
                                            },
                                        }
                                        if has_window {
                                            button {
                                                class: "secondary-btn",
                                                onclick: {
                                                    let fmt = active_format.clone();
                                                    let cur = export_path.clone();
                                                    move |_| {
                                                        if has_native_file_dialog() {
                                                            let dir = Path::new(&cur).parent();
                                                            if let Some(path) =
                                                                export_file_dialog(&fmt, &cur, dir)
                                                            {
                                                                state.write().export_path =
                                                                    path.display().to_string();
                                                            }
                                                        }
                                                    }
                                                },
                                                "Browse..."
                                            }
                                        }
                                    }
                                }
                                div { class: "readout-row",
                                    span { class: "field-label", "Format" }
                                    span { class: "field-value", "{active_format}" }
                                }
                                div { class: "readout-row",
                                    span { class: "field-label", "Units" }
                                    span { class: "field-value", "{unit}" }
                                }
                                div { class: "readout-row",
                                    span { class: "field-label", "Tessellation LOD" }
                                    span { class: "field-value", if lod_fine { "Fine" } else { "Draft" } }
                                }
                                div { class: "readout-row",
                                    span { class: "field-label", "B-Rep Faces / Triangles" }
                                    span { class: "field-value", "{face_count} / {tri_count}" }
                                }
                                div { class: "readout-row",
                                    span { class: "field-label", "Estimated Size" }
                                    span { class: "field-value", "{est_bytes} B" }
                                }
                            }
                            div { style: "display: flex; flex-direction: row; justify-content: flex-end; gap: 8px;",
                                button {
                                    class: "secondary-btn",
                                    onclick: move |_| {
                                        state.write().inspector = InspectorPanel::Hidden;
                                    },
                                    "Cancel"
                                }
                                button {
                                    class: "primary-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        let out_path = app.export_path.clone();
                                        let fmt = match &app.inspector {
                                            InspectorPanel::ExportModal { active_format, .. } => {
                                                active_format.clone()
                                            }
                                            _ => "STEP AP242".to_owned(),
                                        };
                                        if let Err(err) = app.dispatch_human_action(
                                            &calibr_axp::StudioAction::ExportExecute {
                                                format: fmt,
                                                path: out_path,
                                            },
                                        ) {
                                            app.toast = Some((true, format!("Export failed: {err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "Export"
                                }
                            }
                        }
                    }
                }
            }

            // Suppression Cascade warning dialog
            if let Some((blocked, dependents)) = cascade_dialog {
                div { class: "modal-backdrop",
                    div { class: "modal-card",
                        div { class: "modal-header",
                            span { class: "modal-title", "Suppression Cascade Warning" }
                            button {
                                class: "icon-btn",
                                onclick: move |_| {
                                    state.write().cascade_dialog = None;
                                },
                                "×"
                            }
                        }
                        div { class: "modal-body",
                            div { class: "error-box",
                                div { class: "error-code", "Blocked Feature: {blocked}" }
                                div { class: "error-detail",
                                    "Downstream features depend on topological anchors from {blocked}:"
                                }
                                for dep in dependents {
                                    div { class: "error-hint mono", "• {dep}" }
                                }
                            }
                            div {
                                style: "display: flex; flex-direction: row; justify-content: flex-end; gap: 6px; margin-top: 10px;",
                                button {
                                    id: "cascade.cancel",
                                    class: "secondary-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        app.cascade_dialog = None;
                                        app.cascade_blocked_feature = None;
                                    },
                                    "Cancel"
                                }
                                button {
                                    id: "cascade.suppress_dependents",
                                    class: "primary-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        if let Err(err) = app.dispatch_human_action(
                                            &StudioAction::SidebarSuppressBlockedDependents,
                                        ) {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "Suppress Dependents"
                                }
                            }
                        }
                    }
                }
            }

            // 2-Pane Material Library Modal Popup
            if material_library_modal.open {
                {
                    let catalog = SimSetupState::material_catalog();
                    let filtered = SimSetupState::filter_material_catalog(
                        &catalog,
                        &material_library_modal.category,
                        &material_library_modal.search,
                    );
                    let active_slug = if material_library_modal.preview_slug.is_empty() {
                        sim_material_id.clone()
                    } else {
                        material_library_modal.preview_slug.clone()
                    };
                    let preview_entry = catalog
                        .iter()
                        .find(|entry| entry.slug == active_slug)
                        .or_else(|| filtered.first())
                        .or_else(|| catalog.first())
                        .cloned();
                    let apply_slug = preview_entry
                        .as_ref()
                        .map_or_else(|| sim_material_id.clone(), |m| m.slug.clone());

                    rsx! {
                        div { class: "modal-backdrop",
                            div {
                                class: "modal-card material-modal-card",
                                onmousedown: move |evt| evt.stop_propagation(),
                                div { class: "modal-header material-modal-header",
                                    span { class: "modal-title", "Material Library" }
                                    input {
                                        id: "sim.material.search",
                                        class: "field-input material-search-input",
                                        r#type: "text",
                                        placeholder: "Search materials...",
                                        value: "{material_library_modal.search}",
                                        onmounted: move |evt| {
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.material.search",
                                                evt.data(),
                                            );
                                        },
                                        onfocus: move |_| {
                                            state.write().text_input_focused = true;
                                        },
                                        onblur: move |_| {
                                            state.write().text_input_focused = false;
                                        },
                                        oninput: move |evt: FormEvent| {
                                            state.write().material_library_modal.search = evt.value();
                                        },
                                    }
                                    button {
                                        class: "icon-btn",
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            app.material_library_modal.open = false;
                                            app.text_input_focused = false;
                                        },
                                        "×"
                                    }
                                }
                                div { class: "material-modal-tabs",
                                    div { class: "segmented-control",
                                        for (cat_slug, cat_label) in [
                                            ("all", "All"),
                                            ("metals", "Metals"),
                                            ("polymers", "Polymers"),
                                            ("composites", "Composites"),
                                            ("other", "Other"),
                                        ] {
                                            {
                                                let cat_id = format!("sim.material.cat.{cat_slug}");
                                                let cat_id_mount = cat_id.clone();
                                                let is_active = material_library_modal.category == cat_slug;
                                                rsx! {
                                                    button {
                                                        key: "cat-{cat_slug}",
                                                        id: "{cat_id}",
                                                        class: if is_active { "seg-btn active" } else { "seg-btn" },
                                                        onmounted: move |evt| {
                                                            register_mounted_node(
                                                                mounted_nodes,
                                                                state,
                                                                cat_id_mount.clone(),
                                                                evt.data(),
                                                            );
                                                        },
                                                        onclick: move |_| {
                                                            state.write().material_library_modal.category =
                                                                cat_slug.to_owned();
                                                        },
                                                        "{cat_label}"
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                div { class: "material-modal-split",
                                    div { class: "material-list-pane",
                                        if filtered.is_empty() {
                                            div { class: "material-list-empty",
                                                "No matching materials"
                                            }
                                        } else {
                                            for entry in filtered {
                                                {
                                                    let row_id = format!("sim.mat.{}", entry.slug);
                                                    let row_id_mount = row_id.clone();
                                                    let row_slug = entry.slug.clone();
                                                    let is_selected = preview_entry
                                                        .as_ref()
                                                        .is_some_and(|p| p.slug == entry.slug);
                                                    rsx! {
                                                        button {
                                                            key: "{entry.slug}",
                                                            id: "{row_id}",
                                                            class: if is_selected {
                                                                "material-list-row active"
                                                            } else {
                                                                "material-list-row"
                                                            },
                                                            onmounted: move |evt| {
                                                                register_mounted_node(
                                                                    mounted_nodes,
                                                                    state,
                                                                    row_id_mount.clone(),
                                                                    evt.data(),
                                                                );
                                                            },
                                                            onclick: move |_| {
                                                                state.write().material_library_modal.preview_slug =
                                                                    row_slug.clone();
                                                            },
                                                            span { class: "material-row-name", "{entry.name}" }
                                                            span { class: "material-row-cat", "{entry.category_label}" }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    div { class: "material-props-pane",
                                        div { class: "sim-section-head",
                                            span { "Key Engineering Properties" }
                                        }
                                        if let Some(ref mat) = preview_entry {
                                            div { class: "material-preview-head",
                                                span { class: "material-preview-name", "{mat.name}" }
                                                span { class: "material-preview-meta mono",
                                                    "{mat.category_label} · {mat.slug}"
                                                }
                                            }
                                            div { class: "readout-row",
                                                span { class: "field-label", "Young's Modulus (E)" }
                                                span { class: "field-value",
                                                    {format!("{:.1} GPa ({:.0} MPa)", mat.youngs_modulus_mpa / 1000.0, mat.youngs_modulus_mpa)}
                                                }
                                            }
                                            div { class: "readout-row",
                                                span { class: "field-label", "Poisson's Ratio (ν)" }
                                                span { class: "field-value",
                                                    {format!("{:.3}", mat.poissons_ratio)}
                                                }
                                            }
                                            div { class: "readout-row",
                                                span { class: "field-label", "Yield Strength" }
                                                span { class: "field-value",
                                                    {format!("{:.1} MPa", mat.yield_mpa)}
                                                }
                                            }
                                            div { class: "readout-row",
                                                span { class: "field-label", "Density" }
                                                span { class: "field-value",
                                                    {format!("{:.0} kg/m³", mat.density_kg_m3)}
                                                }
                                            }
                                            div { class: "readout-row",
                                                span { class: "field-label", "Thermal Cond." }
                                                span { class: "field-value",
                                                    {format!("{:.1} W/m·K", mat.thermal_conductivity_w_mk)}
                                                }
                                            }
                                            div { class: "readout-row",
                                                span { class: "field-label", "CTE" }
                                                span { class: "field-value",
                                                    {format!("{:.1} µm/m·K", mat.cte_per_k * 1e6)}
                                                }
                                            }
                                        }
                                    }
                                }
                                div { class: "material-modal-footer",
                                    button {
                                        id: "sim.material.cancel",
                                        class: "secondary-btn",
                                        onmounted: move |evt| {
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.material.cancel",
                                                evt.data(),
                                            );
                                        },
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            app.material_library_modal.open = false;
                                            app.text_input_focused = false;
                                        },
                                        "Cancel"
                                    }
                                    button {
                                        id: "sim.material.apply",
                                        class: "primary-btn",
                                        onmounted: move |evt| {
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.material.apply",
                                                evt.data(),
                                            );
                                        },
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            app.material_library_modal.open = false;
                                            app.text_input_focused = false;
                                            if let Err(err) = app.dispatch_human_action(
                                                &StudioAction::SimApplyMaterial {
                                                    slug: apply_slug.clone(),
                                                },
                                            ) {
                                                app.toast = Some((true, format!("{err}")));
                                            }
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        "Apply Material"
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Centered FamilyTable Design Table Modal
            if design_table_modal.open {
                {
                    let mut columns = vec![GridColumnSpec {
                        key: "config".to_owned(),
                        title: "Config".to_owned(),
                        width_px: 132.0,
                        editable: true,
                        numeric: false,
                    }];
                    for (pname, _) in &design_table_params {
                        columns.push(GridColumnSpec {
                            key: format!("param:{pname}"),
                            title: pname.clone(),
                            width_px: 108.0,
                            editable: true,
                            numeric: true,
                        });
                    }
                    columns.push(GridColumnSpec {
                        key: "material".to_owned(),
                        title: "Material".to_owned(),
                        width_px: 112.0,
                        editable: true,
                        numeric: false,
                    });
                    columns.push(GridColumnSpec {
                        key: "part_number".to_owned(),
                        title: "Part #".to_owned(),
                        width_px: 96.0,
                        editable: true,
                        numeric: false,
                    });

                    let rows: Vec<GridRowData> = design_table_configs
                        .iter()
                        .map(|cfg| {
                            let mut cells = Vec::with_capacity(columns.len());
                            cells.push(cfg.name.clone());
                            for (pname, base_expr) in &design_table_params {
                                let cell = cfg
                                    .param_overrides
                                    .get(pname)
                                    .cloned()
                                    .unwrap_or_else(|| base_expr.clone());
                                cells.push(cell);
                            }
                            cells.push(cfg.material.clone().unwrap_or_default());
                            cells.push(cfg.part_number.clone().unwrap_or_default());
                            GridRowData {
                                id: cfg.id.0.to_string(),
                                cells,
                            }
                        })
                        .collect();

                    let selected_cfg_u64 = design_table_modal
                        .selected_config_id
                        .or(active_config_id)
                        .or_else(|| design_table_configs.first().map(|c| c.id.0));
                    let selected_cfg_name = selected_cfg_u64.and_then(|id| {
                        design_table_configs
                            .iter()
                            .find(|c| c.id.0 == id)
                            .map(|c| c.name.clone())
                    });
                    let selected_row_id = selected_cfg_u64.map(|id| id.to_string());
                    let can_delete_cfg = design_table_configs.len() > 1
                        && selected_cfg_u64.is_some()
                        && selected_cfg_u64 != active_config_id;
                    let grid_height = ((rows.len().clamp(3, 10) as f32) * 26.0).max(96.0);

                    rsx! {
                        div { class: "modal-backdrop",
                            div {
                                id: "design_table.modal",
                                class: "modal-card design-table-modal-card",
                                onmousedown: move |evt| evt.stop_propagation(),
                                div { class: "modal-header material-modal-header",
                                    span { class: "modal-title", "Design Table" }
                                    span { class: "material-preview-meta mono",
                                        "Active: {active_config_name}"
                                    }
                                    button {
                                        id: "design_table.close_x",
                                        class: "icon-btn",
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            app.design_table_modal.open = false;
                                            app.text_input_focused = false;
                                        },
                                        "×"
                                    }
                                }
                                div { class: "design-table-toolbar",
                                    input {
                                        id: "design_table.new_name",
                                        class: "field-input design-table-name-input",
                                        r#type: "text",
                                        placeholder: "New configuration name...",
                                        value: "{design_table_modal.new_config_name}",
                                        onfocus: move |_| {
                                            state.write().text_input_focused = true;
                                        },
                                        onblur: move |_| {
                                            state.write().text_input_focused = false;
                                        },
                                        oninput: move |evt: FormEvent| {
                                            state.write().design_table_modal.new_config_name =
                                                evt.value();
                                        },
                                    }
                                    button {
                                        id: "design_table.add_config",
                                        class: "secondary-btn",
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            let draft = app.design_table_modal.new_config_name.trim().to_owned();
                                            let next_id = app
                                                .history
                                                .doc
                                                .configs()
                                                .into_iter()
                                                .map(|c| c.id.0)
                                                .max()
                                                .unwrap_or(0)
                                                .saturating_add(1);
                                            let name = if draft.is_empty() {
                                                format!("Config {next_id}")
                                            } else {
                                                draft
                                            };
                                            let cfg = Configuration::new(ConfigId(next_id), name);
                                            match app.upsert_design_table_config(cfg, false) {
                                                Ok(cid) => {
                                                    app.design_table_modal.new_config_name.clear();
                                                    app.design_table_modal.selected_config_id =
                                                        Some(cid.0);
                                                }
                                                Err(err) => {
                                                    app.toast = Some((true, format!("{err}")));
                                                }
                                            }
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        "+ Add Config"
                                    }
                                }
                                div { class: "design-table-grid-wrap",
                                    if rows.is_empty() {
                                        div { class: "material-list-empty",
                                            "No configurations defined. Add a configuration above to create a FamilyTable."
                                        }
                                    } else {
                                        VirtualDataGrid {
                                            id: "design_table.grid".to_owned(),
                                            columns,
                                            rows,
                                            row_height_px: 26.0,
                                            viewport_height_px: grid_height,
                                            selected_row_id,
                                            on_row_click: move |row_id: String| {
                                                if let Ok(cid) = row_id.parse::<u64>() {
                                                    state
                                                        .write()
                                                        .design_table_modal
                                                        .selected_config_id = Some(cid);
                                                }
                                            },
                                            on_cell_edit: move |edit: GridCellEdit| {
                                                let Ok(cid_u64) = edit.row_id.parse::<u64>() else {
                                                    return;
                                                };
                                                let mut app = state.write();
                                                app.ensure_history_seeded();
                                                let Some(decl) = app
                                                    .history
                                                    .doc
                                                    .configs()
                                                    .into_iter()
                                                    .find(|c| c.id.0 == cid_u64)
                                                else {
                                                    return;
                                                };
                                                let mut cfg = Configuration::from(decl);
                                                let trimmed = edit.value.trim();
                                                if edit.col_key == "config" {
                                                    if trimmed.is_empty() {
                                                        return;
                                                    }
                                                    cfg.name = trimmed.to_owned();
                                                } else if let Some(pname) =
                                                    edit.col_key.strip_prefix("param:")
                                                {
                                                    if trimmed.is_empty() {
                                                        cfg.param_overrides.remove(pname);
                                                    } else {
                                                        match crate::document::resolve_param_expr_with_unit(
                                                            &app.history.doc,
                                                            pname,
                                                            trimmed,
                                                        ) {
                                                            Ok(resolved) => {
                                                                cfg.param_overrides.insert(
                                                                    pname.to_owned(),
                                                                    resolved,
                                                                );
                                                            }
                                                            Err(err) => {
                                                                app.toast =
                                                                    Some((true, format!("{err}")));
                                                                return;
                                                            }
                                                        }
                                                    }
                                                } else if edit.col_key == "material" {
                                                    cfg.material = (!trimmed.is_empty())
                                                        .then(|| trimmed.to_owned());
                                                } else if edit.col_key == "part_number" {
                                                    cfg.part_number = (!trimmed.is_empty())
                                                        .then(|| trimmed.to_owned());
                                                }
                                                if let Err(err) =
                                                    app.upsert_design_table_config(cfg, false)
                                                {
                                                    app.toast = Some((true, format!("{err}")));
                                                }
                                                sync_bridge(&bridge.read(), &app);
                                            },
                                        }
                                    }
                                }
                                div { class: "material-modal-footer",
                                    button {
                                        id: "design_table.delete",
                                        class: "secondary-btn",
                                        disabled: !can_delete_cfg,
                                        onclick: move |_| {
                                            let Some(cid) = selected_cfg_u64 else {
                                                return;
                                            };
                                            let mut app = state.write();
                                            match app.remove_design_table_config(ConfigId(cid)) {
                                                Ok(()) => {
                                                    app.design_table_modal.selected_config_id =
                                                        app.active_config_id.map(|id| id.0);
                                                }
                                                Err(err) => {
                                                    app.toast = Some((true, format!("{err}")));
                                                }
                                            }
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        "Delete Config"
                                    }
                                    button {
                                        id: "design_table.activate",
                                        class: "primary-btn",
                                        disabled: selected_cfg_name.is_none(),
                                        onclick: move |_| {
                                            let Some(ref cfg_name) = selected_cfg_name else {
                                                return;
                                            };
                                            let mut app = state.write();
                                            if let Err(err) = app.dispatch_human_action(
                                                &StudioAction::SidebarApplyConfig {
                                                    name: cfg_name.clone(),
                                                },
                                            ) {
                                                app.toast = Some((true, format!("{err}")));
                                            }
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        "Activate Config"
                                    }
                                    button {
                                        id: "design_table.close",
                                        class: "secondary-btn",
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            app.design_table_modal.open = false;
                                            app.text_input_focused = false;
                                        },
                                        "Close"
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 2D Paper-Space Frame Overlay & Interactive Sheet Layout Tabs (`Drawing` mode)
            if !zen_mode && workspace == WorkspaceMode::Drawing {
                if !has_drawing_sheet {
                    div { class: "paper-space-frame",
                        div { class: "paper-space-border",
                            div {
                                id: "drawing.empty_prompt",
                                class: "paper-empty-prompt",
                                onmounted: move |evt| {
                                    register_mounted_node(
                                        mounted_nodes,
                                        state,
                                        "drawing.empty_prompt",
                                        evt.data(),
                                    );
                                },
                                span { class: "paper-empty-title",
                                    "Empty Drawing Sheet"
                                }
                                span { class: "paper-empty-sub",
                                    "No 3D model yet — create a part in Part mode to view its engineering drawing."
                                }
                            }
                            {
                                let active_sheet = paper_sheets.get(active_sheet_index);
                                let active_sheet_name =
                                    active_sheet.map_or("Sheet 1", |s| s.name.as_str());
                                let active_scale = active_sheet.map_or_else(
                                    || "1:1".to_string(),
                                    |s| crate::state::DrawingSheetConfig::format_scale_label(s.scale),
                                );
                                let active_size = active_sheet.map_or("A3", |s| s.size_label());
                                let active_proj = active_sheet.map_or("Third-Angle", |s| {
                                    if matches!(
                                        s.projection_standard,
                                        calibr::draw::ProjectionStandard::IsoFirstAngle
                                    ) {
                                        "First-Angle"
                                    } else {
                                        "Third-Angle"
                                    }
                                });
                                rsx! {
                                    div { class: "paper-title-block",
                                        span { class: "paper-title-main",
                                            "{active_sheet_name}"
                                        }
                                        span { class: "paper-title-meta mono",
                                            "{doc_title} · {active_size} · {active_scale} · {active_proj}"
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                div {
                    class: if drafting_bar_visible {
                        "paper-sheet-tabs above-cmd-bar"
                    } else {
                        "paper-sheet-tabs"
                    },
                    for (idx, sheet_cfg) in paper_sheets.iter().enumerate() {
                        button {
                            key: "sheet-{idx}-{sheet_cfg.name}",
                            class: if idx == active_sheet_index {
                                "sheet-tab active"
                            } else {
                                "sheet-tab"
                            },
                            onclick: move |_| {
                                let mut app = state.write();
                                let _ = app.dispatch_human_action(
                                    &calibr_axp::StudioAction::PaperSheetSelect { index: idx },
                                );
                                sync_bridge(&bridge.read(), &app);
                            },
                            "{sheet_cfg.name}"
                        }
                    }
                    button {
                        id: "paper.sheet.add",
                        class: "sheet-tab add-sheet",
                        title: "Add Paper-Space Layout Sheet",
                        onmounted: move |evt| {
                            register_mounted_node(
                                mounted_nodes,
                                state,
                                "paper.sheet.add",
                                evt.data(),
                            );
                        },
                        onclick: move |_| {
                            let mut app = state.write();
                            let _ = app.dispatch_human_action(
                                &calibr_axp::StudioAction::PaperSheetAdd,
                            );
                            sync_bridge(&bridge.read(), &app);
                        },
                        "+ Sheet"
                    }
                }
            }

            // Compact Bottom 2D Command Bar (`Drafting2d` profile or `Sketch` / `Drawing` modes)
            if drafting_bar_visible {
                div { class: "drafting-cmd-bar",
                    div { class: "drafting-cmd-chips",
                        for cmd in DraftingCommand::ALL {
                            button {
                                key: "cmd2d-{cmd.keyword()}",
                                class: if active_tool == Some(cmd.icon()) {
                                    "drafting-cmd-chip active mono"
                                } else {
                                    "drafting-cmd-chip mono"
                                },
                                onclick: move |_| {
                                    let mut app = state.write();
                                    if let Err(err) = app.dispatch_human_action(
                                        &calibr_axp::StudioAction::DraftingCommand {
                                            command: cmd.keyword().to_owned(),
                                        },
                                    ) {
                                        app.toast = Some((true, format!("{err}")));
                                    }
                                    sync_bridge(&bridge.read(), &app);
                                },
                                "{cmd.keyword()}"
                            }
                        }
                    }
                    div { class: "drafting-cmd-input-wrap",
                        span { class: "drafting-cmd-prompt mono", "2D>" }
                        input {
                            class: "drafting-cmd-input mono",
                            r#type: "text",
                            placeholder: "LINE, CIRCLE, ARC, OFFSET, TRIM, LAYER, BLOCK, DIM",
                            value: "{drafting_input}",
                            onfocus: move |_| {
                                state.write().text_input_focused = true;
                                if let Some(mut focus) = vp_focus {
                                    focus.set(Some(ViewportInputFocus::DraftingCommand));
                                }
                            },
                            onblur: move |_| {
                                state.write().text_input_focused = false;
                                if let Some(mut focus) = vp_focus
                                    && *focus.read() == Some(ViewportInputFocus::DraftingCommand)
                                {
                                    focus.set(None);
                                }
                            },
                            oninput: move |evt: FormEvent| {
                                state.write().drafting_command_input = evt.value();
                            },
                            onkeydown: move |evt: KeyboardEvent| {
                                if has_window {
                                    return;
                                }
                                if let KbKey::Named(KbNamedKey::Enter) = evt.key() {
                                    evt.prevent_default();
                                    let mut app = state.write();
                                    let raw = app.drafting_command_input.clone();
                                    if !raw.trim().is_empty() {
                                        if let Err(err) = app.dispatch_drafting_command(&raw) {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    }
                                }
                            },
                        }
                        button {
                            class: "drafting-cmd-run",
                            onclick: move |_| {
                                let mut app = state.write();
                                let raw = app.drafting_command_input.clone();
                                if let Err(err) = app.dispatch_human_action(
                                    &calibr_axp::StudioAction::DraftingCommand { command: raw },
                                ) {
                                    app.toast = Some((true, format!("{err}")));
                                }
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Run"
                        }
                    }
                }
            }

            // Floating draggable, resizable, detachable Assistant popup overlay
            CopilotDrawer {}

            // Toast notification pill
            if let Some((is_err, msg)) = toast {
                div {
                    class: match (is_err, toast_raised) {
                        (true, true) => "toast-pill is-error toast-raised",
                        (true, false) => "toast-pill is-error",
                        (false, true) => "toast-pill toast-raised",
                        (false, false) => "toast-pill",
                    },
                    "{msg}"
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::mode_pill_label;
    use crate::components::icons::CadIcon;
    use crate::state::{WorkspaceMode, WorkspaceProfile};
    use calibr::view::ShadingMode;

    #[test]
    fn mode_pill_label_uses_human_readable_cut_extrude_label() {
        let label = mode_pill_label(
            WorkspaceMode::Part,
            WorkspaceProfile::Mcad,
            ShadingMode::ShadedWithEdges,
            CadIcon::CutExtrude,
        );
        assert_eq!(label, "Cut Extrude");
    }
}
