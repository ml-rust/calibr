//! Interactive 3D CAD viewport hosting [`CalibrViewportWidget`], pointer orbit/pan/zoom/pick,
//! shading/projection HUD pills, Welcome startup modal, Export modal, Command Palette, and toasts.

use calibr::view::{ProjectionMode, ShadingMode, StandardView};
use dioxus_native::CustomWidgetAttr;
use dioxus_native::prelude::dioxus_html::input_data::MouseButton;
use dioxus_native::prelude::*;

use crate::components::icons::{BrandMark, CadIcon, CadIconSvg};
use crate::state::{InspectorPanel, StudioState};
use crate::viewport_bridge::{
    CalibrViewportWidget, SharedViewportBridge, bridge_size, sync_bridge,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum DragKind {
    #[default]
    None,
    Orbit,
    Pan,
}

#[derive(Debug, Clone, Copy, Default)]
struct PointerDragState {
    kind: DragKind,
    last_x: f64,
    last_y: f64,
    moved_px: f64,
}

fn shading_label(mode: ShadingMode) -> &'static str {
    match mode {
        ShadingMode::ShadedWithEdges => "Shaded + Edges",
        ShadingMode::Wireframe => "Wireframe",
        ShadingMode::HiddenLine => "Hidden Line (HLR)",
        ShadingMode::Zebra => "Zebra Stripes",
        ShadingMode::Curvature => "Curvature",
        ShadingMode::DraftAngle => "Draft Angle",
    }
}

const ALL_SHADING_MODES: [ShadingMode; 6] = [
    ShadingMode::ShadedWithEdges,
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
    let mut drag = use_signal(PointerDragState::default);

    let widget_attr = use_hook(|| {
        let widget = CalibrViewportWidget::new(bridge.read().clone());
        CustomWidgetAttr::new(widget)
    });

    let (
        shading,
        projection,
        mode_open,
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
    ) = {
        let app = state.read();
        (
            app.scene.shading,
            app.scene.camera.projection,
            app.active_mode_pill_open,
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
        )
    };

    let proj_label = match projection {
        ProjectionMode::Perspective => "Persp",
        ProjectionMode::Orthographic => "Ortho",
    };

    rsx! {
        section { class: "viewport-stage-shell",
            div {
                class: "viewport-canvas-stage",
                onmousedown: move |evt| {
                    let coords = evt.element_coordinates();
                    let btn = evt.trigger_button();
                    let shift = evt.modifiers().shift();
                    if let Some((w, h)) = bridge_size(&bridge.read()) {
                        state.write().set_viewport_size(w, h);
                    }
                    let kind = match btn {
                        Some(MouseButton::Secondary) => DragKind::Pan,
                        Some(MouseButton::Primary | MouseButton::Auxiliary) if shift => {
                            DragKind::Pan
                        }
                        Some(MouseButton::Primary | MouseButton::Auxiliary) => DragKind::Orbit,
                        _ => DragKind::None,
                    };
                    drag.set(PointerDragState {
                        kind,
                        last_x: coords.x,
                        last_y: coords.y,
                        moved_px: 0.0,
                    });
                },
                onmousemove: move |evt| {
                    let cur = *drag.read();
                    if cur.kind == DragKind::None {
                        return;
                    }
                    let coords = evt.element_coordinates();
                    let dx = coords.x - cur.last_x;
                    let dy = coords.y - cur.last_y;
                    let step = dx.hypot(dy);
                    drag.set(PointerDragState {
                        kind: cur.kind,
                        last_x: coords.x,
                        last_y: coords.y,
                        moved_px: cur.moved_px + step,
                    });

                    let mut app = state.write();
                    match cur.kind {
                        DragKind::Orbit => app.orbit_by(dx, dy),
                        DragKind::Pan => app.pan_by(dx, dy),
                        DragKind::None => {}
                    }
                    sync_bridge(&bridge.read(), &app);
                },
                onmouseup: move |evt| {
                    let cur = *drag.read();
                    drag.set(PointerDragState::default());
                    if cur.kind == DragKind::Orbit && cur.moved_px < 4.0 {
                        let coords = evt.element_coordinates();
                        let mut app = state.write();
                        if let Some((w, h)) = bridge_size(&bridge.read()) {
                            app.set_viewport_size(w, h);
                        }
                        app.pick_at(coords.x, coords.y);
                        sync_bridge(&bridge.read(), &app);
                    }
                },
                onwheel: move |evt| {
                    let delta_y = evt.delta().strip_units().y;
                    let coords = evt.element_coordinates();
                    let mut app = state.write();
                    if let Some((w, h)) = bridge_size(&bridge.read()) {
                        app.set_viewport_size(w, h);
                    }
                    let (w, h) = app.viewport_size;
                    let ndc_x = (coords.x / f64::from(w.max(1))) * 2.0 - 1.0;
                    let ndc_y = 1.0 - (coords.y / f64::from(h.max(1))) * 2.0;
                    app.zoom_by(delta_y, ndc_x, ndc_y);
                    sync_bridge(&bridge.read(), &app);
                },
                object {
                    class: "viewport-surface",
                    data: widget_attr,
                }
            }

            // Top-left HUD pills
            if !zen_mode {
                div { class: "vp-hud-top-left",
                    if let Some(tool) = active_tool {
                        div { class: "hud-pill accent",
                            CadIconSvg { icon: tool, size: 14 }
                            span { "{tool:?}" }
                        }
                    }
                    if let Some(summary) = mass_summary {
                        div { class: "hud-pill mono", "{summary}" }
                    }
                }
            }

            // Top-right HUD pills (Shading dropdown, Persp/Ortho, Fit, Iso)
            div { class: "vp-hud-top-right",
                div { style: "display: flex; flex-direction: row; gap: 6px; align-items: center;",
                    button {
                        class: "hud-pill",
                        onclick: move |_| {
                            let mut app = state.write();
                            app.active_mode_pill_open = !app.active_mode_pill_open;
                        },
                        CadIconSvg { icon: CadIcon::Cube, size: 13 }
                        span { "{shading_label(shading)}" }
                        span { class: "tool-caret", "▾" }
                    }
                    button {
                        class: "hud-pill mono",
                        onclick: move |_| {
                            let mut app = state.write();
                            app.toggle_projection();
                            sync_bridge(&bridge.read(), &app);
                        },
                        "{proj_label}"
                    }
                    button {
                        class: "hud-pill",
                        onclick: move |_| {
                            let mut app = state.write();
                            let _ = app.fit_all();
                            sync_bridge(&bridge.read(), &app);
                        },
                        "Fit"
                    }
                    button {
                        class: "hud-pill",
                        onclick: move |_| {
                            let mut app = state.write();
                            app.snap_view(StandardView::Isometric);
                            sync_bridge(&bridge.read(), &app);
                        },
                        "Iso"
                    }
                }

                if mode_open {
                    div { class: "hud-dropdown",
                        for mode in ALL_SHADING_MODES {
                            button {
                                key: "{shading_label(mode)}",
                                class: if shading == mode {
                                    "hud-dropdown-item active"
                                } else {
                                    "hud-dropdown-item"
                                },
                                onclick: move |_| {
                                    let mut app = state.write();
                                    app.set_shading_mode(mode);
                                    sync_bridge(&bridge.read(), &app);
                                },
                                span { "{shading_label(mode)}" }
                                if shading == mode {
                                    CadIconSvg { icon: CadIcon::Check, size: 12 }
                                }
                            }
                        }
                    }
                }
            }

            // Contrast & DPI calibration matrix (when enabled in B17)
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
                        span { "Ink Primary · >=7:1" }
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
                    div { style: "color: var(--text-secondary); font-size: 11px;", "{desc}" }
                }
            }

            // Command Palette overlay (Ctrl+K)
            if let Some((query, items)) = command_palette {
                div { class: "palette-overlay",
                    div { class: "palette-input-row",
                        CadIconSvg { icon: CadIcon::Search, size: 15 }
                        span { class: "palette-query",
                            if query.is_empty() {
                                "Type a CAD command..."
                            } else {
                                "{query}"
                            }
                        }
                        span { class: "kbd-chip", "Esc" }
                    }
                    div { class: "palette-list",
                        for (idx, (label, shortcut, icon)) in items.iter().enumerate() {
                            div {
                                key: "pal-{idx}-{label}",
                                class: if idx == 0 { "palette-item first" } else { "palette-item" },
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
                            div { style: "color: var(--text-secondary); font-size: 11px;",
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
                                        state.write().startup_modal = false;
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

            // Unified Export modal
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
                                    state.write().inspector = InspectorPanel::Hidden;
                                },
                                "×"
                            }
                        }
                        div { class: "modal-body",
                            div { class: "chip-row",
                                for fmt in ["STEP AP242", "STL", "3MF", "OBJ", "GLB", "DXF", "SVG"] {
                                    span {
                                        class: if active_format == fmt {
                                            "mode-chip active"
                                        } else {
                                            "mode-chip"
                                        },
                                        "{fmt}"
                                    }
                                }
                            }
                            div { class: "inspector-card",
                                div { class: "field-row",
                                    span { class: "field-label", "Format" }
                                    span { class: "field-value", "{active_format}" }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Units" }
                                    span { class: "field-value", "{unit}" }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Tessellation LOD" }
                                    span { class: "field-value", if lod_fine { "Fine" } else { "Draft" } }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "B-Rep Faces / Triangles" }
                                    span { class: "field-value", "{face_count} / {tri_count}" }
                                }
                                div { class: "field-row",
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
                                        app.inspector = InspectorPanel::Hidden;
                                        app.toast = Some((false, "Export queued".to_string()));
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
                        }
                    }
                }
            }

            // Toast notification pill
            if let Some((is_err, msg)) = toast {
                div {
                    class: if is_err { "toast-pill is-error" } else { "toast-pill" },
                    "{msg}"
                }
            }
        }
    }
}
