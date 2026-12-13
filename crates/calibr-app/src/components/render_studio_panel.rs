//! Inspector panel component for Render Studio: procedural HDRI environment,
//! thin-lens camera DOF, `matlr` PBR appearances, progressive BVH path tracing, and PNG export.

use calibr::view::HdriEnvironment;
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::components::widgets::{NumericSlider, PopoverSelect, SelectOption, UnitExprInput};
use crate::render_studio::RenderQualityPreset;
use crate::state::StudioState;
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

struct RenderPanelView {
    preset: RenderQualityPreset,
    exposure: f32,
    hdri_rotation_deg: f32,
    enable_ground_plane: bool,
    active_material_slug: String,
    running: bool,
    samples_completed: u32,
    target_samples: u32,
    status: Option<String>,
    error: Option<String>,
    hdri_env: HdriEnvironment,
    focal_mm: f64,
    f_stop: f64,
    focus_mm: f64,
}

const HDRI_PRESETS: [(&str, HdriEnvironment); 4] = [
    ("Softbox", HdriEnvironment::StudioSoftbox),
    ("Warehouse", HdriEnvironment::Warehouse),
    ("Overcast", HdriEnvironment::OvercastOutdoor),
    ("Lab", HdriEnvironment::HighContrastLab),
];

const FOCAL_PRESETS_MM: [f64; 5] = [24.0, 35.0, 50.0, 85.0, 135.0];

const APERTURE_PRESETS: [(&str, f64); 5] = [
    ("Pinhole", 0.0),
    ("f/1.4", 1.4),
    ("f/2.8", 2.8),
    ("f/5.6", 5.6),
    ("f/8", 8.0),
];

const MATERIAL_PRESETS: [(&str, &str); 8] = [
    ("al-6061-t6", "Al 6061"),
    ("steel-1045", "Steel 1045"),
    ("ti-6al-4v", "Ti-6Al-4V"),
    ("brass-c360", "Brass C360"),
    ("pla-fdm", "PLA FDM"),
    ("silicone-60a", "Silicone 60A"),
    ("clear-glass", "Clear Glass"),
    ("car-paint-red", "Car Paint Red"),
];

/// Renders the `InspectorPanel::RenderStudio` body inside the right docked inspector.
#[component]
pub fn RenderStudioPanel() -> Element {
    let state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();

    let view = {
        let app = state.read();
        let rs = &app.render_studio;
        RenderPanelView {
            preset: rs.preset,
            exposure: rs.exposure,
            hdri_rotation_deg: rs.hdri_rotation_deg,
            enable_ground_plane: rs.enable_ground_plane,
            active_material_slug: rs.active_material_slug.clone(),
            running: rs.running,
            samples_completed: rs.samples_completed,
            target_samples: rs.target_samples,
            status: rs.status.clone(),
            error: rs.error.clone(),
            hdri_env: app.scene.hdri_env,
            focal_mm: app.scene.camera.focal_length_mm,
            f_stop: app.scene.camera.f_stop,
            focus_mm: app.scene.camera.focus_distance_mm,
        }
    };

    rsx! {
        {environment_card(state, bridge, &view)}
        {camera_lens_card(state, bridge, &view)}
        {material_card(state, bridge, &view)}
        {path_trace_card(state, bridge, &view)}

        if let Some(ref status) = view.status {
            div { class: "inspector-card",
                div { class: "field-label mono", "{status}" }
            }
        }
        if let Some(ref err) = view.error {
            div { class: "error-box",
                div { class: "error-detail", "{err}" }
            }
        }
    }
}

fn environment_card(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    view: &RenderPanelView,
) -> Element {
    let rot_deg = view.hdri_rotation_deg.clamp(0.0, 360.0);
    let exposure = view.exposure.clamp(0.2, 3.0);

    let hdri_options: Vec<SelectOption> = HDRI_PRESETS
        .iter()
        .map(|(label, _)| SelectOption::new(*label, *label))
        .collect();
    let selected_hdri = HDRI_PRESETS
        .iter()
        .find(|(_, env)| *env == view.hdri_env)
        .map_or("Softbox", |(label, _)| *label)
        .to_owned();

    rsx! {
        div { class: "inspector-card",
            div { class: "field-label", "Environment (HDRI)" }
            div { class: "field-row",
                span { class: "field-label", "Preset" }
                PopoverSelect {
                    id: "render.hdri".to_owned(),
                    label: String::new(),
                    options: hdri_options,
                    selected: selected_hdri,
                    disabled: view.running,
                    compact: true,
                    preferred_width: Some(160.0),
                    on_select: move |label: String| {
                        let Some((_, env)) = HDRI_PRESETS.iter().find(|(l, _)| *l == label) else {
                            return;
                        };
                        let mut app = state.write();
                        if app.render_studio.running {
                            return;
                        }
                        app.scene.hdri_env = *env;
                        app.bump_scene_revision();
                        sync_bridge(&bridge.read(), &app);
                    },
                }
            }
            NumericSlider {
                id: "render.hdri_rotation".to_owned(),
                label: "HDRI Rot".to_owned(),
                value: f64::from(rot_deg),
                min: 0.0,
                max: 360.0,
                step: 5.0,
                unit: "°",
                disabled: view.running,
                on_preview: move |v: f64| {
                    if v.is_finite() {
                        let mut app = state.write();
                        if !app.render_studio.running {
                            app.render_studio.hdri_rotation_deg = (v as f32).clamp(0.0, 360.0);
                            app.bump_scene_revision();
                            sync_bridge(&bridge.read(), &app);
                        }
                    }
                },
                on_commit: move |v: f64| {
                    if v.is_finite() {
                        let mut app = state.write();
                        if !app.render_studio.running {
                            app.render_studio.hdri_rotation_deg = (v as f32).clamp(0.0, 360.0);
                            app.bump_scene_revision();
                            sync_bridge(&bridge.read(), &app);
                        }
                    }
                },
            }
            NumericSlider {
                id: "render.exposure".to_owned(),
                label: "Exposure".to_owned(),
                value: f64::from(exposure),
                min: 0.2,
                max: 3.0,
                step: 0.05,
                unit: "EV",
                disabled: view.running,
                on_preview: move |v: f64| {
                    if v.is_finite() {
                        let mut app = state.write();
                        if !app.render_studio.running {
                            app.render_studio.exposure = (v as f32).clamp(0.2, 3.0);
                            app.bump_scene_revision();
                            sync_bridge(&bridge.read(), &app);
                        }
                    }
                },
                on_commit: move |v: f64| {
                    if v.is_finite() {
                        let mut app = state.write();
                        if !app.render_studio.running {
                            app.render_studio.exposure = (v as f32).clamp(0.2, 3.0);
                            app.bump_scene_revision();
                            sync_bridge(&bridge.read(), &app);
                        }
                    }
                },
            }
            div { class: "checkbox-group",
                button {
                    class: "checkbox-row",
                    disabled: view.running,
                    onclick: move |_| {
                        let mut app = state.write();
                        if app.render_studio.running {
                            return;
                        }
                        app.render_studio.enable_ground_plane =
                            !app.render_studio.enable_ground_plane;
                        app.scene.enable_ground_shadow = app.render_studio.enable_ground_plane;
                        app.bump_scene_revision();
                        sync_bridge(&bridge.read(), &app);
                    },
                    span {
                        class: if view.enable_ground_plane {
                            "checkbox-box checked"
                        } else {
                            "checkbox-box"
                        },
                        if view.enable_ground_plane { "✓" }
                    }
                    span { class: "checkbox-label", "Ground Plane" }
                }
            }
        }
    }
}

fn apply_lens_if_idle(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    focal_mm: Option<f64>,
    f_stop: Option<f64>,
    focus_distance_mm: Option<f64>,
) {
    let mut app = state.write();
    if app.render_studio.running {
        return;
    }
    let next_focal = focal_mm.unwrap_or(app.scene.camera.focal_length_mm);
    let next_fstop = f_stop.unwrap_or(app.scene.camera.f_stop);
    let next_focus = focus_distance_mm.unwrap_or(app.scene.camera.focus_distance_mm);
    app.set_render_camera_lens(next_focal, next_fstop, next_focus);
    sync_bridge(&bridge.read(), &app);
}

fn camera_lens_card(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    view: &RenderPanelView,
) -> Element {
    let focus_text = if view.focus_mm > 0.0 {
        format!("{:.1}", view.focus_mm)
    } else {
        String::new()
    };

    let focal_options: Vec<SelectOption> = FOCAL_PRESETS_MM
        .iter()
        .map(|mm| SelectOption::new(format!("{mm:.0}"), format!("{mm:.0} mm")))
        .collect();
    let selected_focal = FOCAL_PRESETS_MM
        .iter()
        .find(|&&mm| (view.focal_mm - mm).abs() < 0.5)
        .map(|mm| format!("{mm:.0}"))
        .unwrap_or_else(|| format!("{:.0} mm", view.focal_mm));
    let aperture_options: Vec<SelectOption> = APERTURE_PRESETS
        .iter()
        .map(|(label, _)| SelectOption::new(*label, *label))
        .collect();
    let selected_aperture = APERTURE_PRESETS
        .iter()
        .find(|(_, stop)| (view.f_stop - *stop).abs() < 0.05)
        .map_or("Pinhole", |(label, _)| *label)
        .to_owned();

    rsx! {
        div { class: "inspector-card",
            div { class: "field-label", "Camera & Lens (35mm)" }
            div { class: "field-row",
                span { class: "field-label", "Lens Preset" }
                PopoverSelect {
                    id: "render.focal_preset".to_owned(),
                    label: String::new(),
                    options: focal_options,
                    selected: selected_focal,
                    disabled: view.running,
                    compact: true,
                    preferred_width: Some(140.0),
                    on_select: move |val: String| {
                        if let Some(mm) = FOCAL_PRESETS_MM
                            .iter()
                            .copied()
                            .find(|mm| format!("{mm:.0}") == val)
                        {
                            apply_lens_if_idle(state, bridge, Some(mm), None, None);
                        }
                    },
                }
            }
            UnitExprInput {
                id: Some("render.focal_mm".to_owned()),
                label: "Focal".to_owned(),
                value: format!("{:.1}", view.focal_mm),
                unit: "mm".to_owned(),
                disabled: view.running,
                on_input: move |raw: String| {
                    let v = state.read().eval_inline_length_mm(&raw);
                    if let Ok(mm) = v
                        && mm > 0.0
                    {
                        apply_lens_if_idle(state, bridge, Some(mm), None, None);
                    }
                },
                on_commit: move |raw: String| {
                    let res = state.read().eval_inline_length_mm(&raw);
                    match res {
                        Ok(mm) if mm > 0.0 => {
                            apply_lens_if_idle(state, bridge, Some(mm), None, None);
                        }
                        Ok(_) => {
                            state.write().toast = Some((true, "Focal length must be positive".to_owned()));
                        }
                        Err(err) => {
                            state.write().toast = Some((true, format!("{err}")));
                        }
                    }
                },
            }
            div { class: "field-row",
                span { class: "field-label", "Aperture" }
                PopoverSelect {
                    id: "render.aperture".to_owned(),
                    label: String::new(),
                    options: aperture_options,
                    selected: selected_aperture,
                    disabled: view.running,
                    compact: true,
                    preferred_width: Some(140.0),
                    on_select: move |label: String| {
                        if let Some((_, stop)) = APERTURE_PRESETS.iter().find(|(l, _)| *l == label) {
                            apply_lens_if_idle(state, bridge, None, Some(*stop), None);
                        }
                    },
                }
            }
            UnitExprInput {
                id: Some("render.focus_mm".to_owned()),
                label: "Focus".to_owned(),
                value: focus_text,
                unit: "mm".to_owned(),
                disabled: view.running,
                placeholder: Some("Auto".to_owned()),
                on_input: move |raw: String| {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
                        apply_lens_if_idle(state, bridge, None, None, Some(0.0));
                    } else {
                        let res = state.read().eval_inline_length_mm(trimmed);
                        if let Ok(v) = res
                            && v > 0.0
                        {
                            apply_lens_if_idle(state, bridge, None, None, Some(v));
                        }
                    }
                },
                on_commit: move |raw: String| {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
                        apply_lens_if_idle(state, bridge, None, None, Some(0.0));
                    } else {
                        let res = state.read().eval_inline_length_mm(trimmed);
                        match res {
                            Ok(v) if v > 0.0 => {
                                apply_lens_if_idle(state, bridge, None, None, Some(v));
                            }
                            Ok(_) => {
                                state.write().toast = Some((true, "Focus distance must be positive".to_owned()));
                            }
                            Err(err) => {
                                state.write().toast = Some((true, format!("{err}")));
                            }
                        }
                    }
                },
            }
        }
    }
}

fn material_card(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    view: &RenderPanelView,
) -> Element {
    let mat_options: Vec<SelectOption> = MATERIAL_PRESETS
        .iter()
        .map(|(slug, label)| SelectOption::new(*slug, *label))
        .collect();
    rsx! {
        div { class: "inspector-card",
            div { class: "field-label", "Appearance & Material" }
            div { class: "field-row",
                span { class: "field-label", "Material" }
                PopoverSelect {
                    id: "render.material".to_owned(),
                    label: String::new(),
                    options: mat_options,
                    selected: view.active_material_slug.clone(),
                    disabled: view.running,
                    compact: true,
                    searchable: true,
                    preferred_width: Some(180.0),
                    on_select: move |slug: String| {
                        let mut app = state.write();
                        if app.render_studio.running {
                            return;
                        }
                        if let Err(err) = app.apply_render_material_preset(&slug) {
                            app.render_studio.error = Some(err.clone());
                            app.toast = Some((true, err));
                        }
                        sync_bridge(&bridge.read(), &app);
                    },
                }
            }
        }
    }
}

fn path_trace_card(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    view: &RenderPanelView,
) -> Element {
    let (w, h) = view.preset.dimensions();
    let spp_target = view.target_samples;
    let spp_done = view.samples_completed;

    rsx! {
        div { class: "inspector-card",
            div { class: "field-label", "Progressive Path Trace" }
            div { class: "segmented-control",
                for preset in RenderQualityPreset::ALL {
                    button {
                        key: "rs-q-{preset.label()}",
                        class: if view.preset == preset {
                            "seg-btn active"
                        } else {
                            "seg-btn"
                        },
                        disabled: view.running,
                        onclick: move |_| {
                            let mut app = state.write();
                            if let Err(err) = app.dispatch_human_action(&StudioAction::RenderStudioSetQuality {
                                preset: preset.label().to_ascii_lowercase(),
                            }) {
                                app.toast = Some((true, format!("{err}")));
                            }
                            sync_bridge(&bridge.read(), &app);
                        },
                        "{preset.label()}"
                    }
                }
            }
            div { class: "readout-row",
                span { class: "field-label", "Resolution" }
                span { class: "field-value mono", "{w}×{h}" }
            }
            div { class: "readout-row",
                span { class: "field-label", "Samples" }
                span { class: "field-value mono", "{spp_done} / {spp_target} spp" }
            }
            div {
                style: "display: flex; flex-direction: row; justify-content: flex-end; gap: 6px; margin-top: 6px;",
                if view.running {
                    button {
                        class: "secondary-btn",
                        onclick: move |_| {
                            let mut app = state.write();
                            if let Err(err) = app.dispatch_human_action(&StudioAction::RenderStudioCancel) {
                                app.toast = Some((true, format!("{err}")));
                            }
                            sync_bridge(&bridge.read(), &app);
                        },
                        "Cancel"
                    }
                } else {
                    button {
                        class: "primary-btn",
                        onclick: move |_| {
                            dispatch_path_trace(state, bridge, None);
                        },
                        "Render Preview"
                    }
                    button {
                        class: "secondary-btn",
                        onclick: move |_| {
                            let out_path = default_png_export_path(&state.read());
                            dispatch_path_trace(state, bridge, Some(out_path));
                        },
                        "Export PNG"
                    }
                }
            }
        }
    }
}

fn default_png_export_path(app: &StudioState) -> String {
    let stem = app
        .doc_title
        .trim_end_matches(".calibr")
        .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_');
    let name = if stem.is_empty() {
        "calibr_render.png".to_string()
    } else {
        format!("{stem}_render.png")
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::env::temp_dir()
            .join(name)
            .to_string_lossy()
            .into_owned()
    }
    #[cfg(target_arch = "wasm32")]
    {
        name
    }
}

/// Dispatches a progressive BVH path-trace render asynchronously on `shared_axp_tokio_rt()`.
#[cfg(not(target_arch = "wasm32"))]
fn dispatch_path_trace(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    output_path: Option<String>,
) {
    let (input, stamp) = {
        let mut app = state.write();
        if app.render_studio.running {
            return;
        }
        match app.prepare_render_job_input_stamped(output_path) {
            Ok(pair) => {
                sync_bridge(&bridge.read(), &app);
                pair
            }
            Err(err) => {
                app.fail_render_job(err);
                sync_bridge(&bridge.read(), &app);
                return;
            }
        }
    };

    let rt = match crate::state::shared_axp_tokio_rt() {
        Ok(rt) => rt,
        Err(err) => {
            let mut app = state.write();
            let _ = app.fail_render_job_if_active(stamp, &format!("{err}"));
            sync_bridge(&bridge.read(), &app);
            return;
        }
    };

    let (tx, rx) = tokio::sync::oneshot::channel();
    rt.spawn_blocking(move || {
        let _ = tx.send(crate::render_studio::execute_path_trace_render(input));
    });

    dioxus_native::prelude::spawn(async move {
        let res = rx.await;
        let mut app = state.write();
        match res {
            Ok(Ok(output)) => {
                if let Err(err) = app.try_apply_render_job_output(output, stamp) {
                    let _ = app.fail_render_job_if_active(stamp, &format!("{err}"));
                }
            }
            Ok(Err(err)) => {
                let _ = app.fail_render_job_if_active(stamp, &err);
            }
            Err(_) => {
                let _ = app.fail_render_job_if_active(
                    stamp,
                    "path-trace render worker terminated unexpectedly",
                );
            }
        }
        sync_bridge(&bridge.read(), &app);
    });
}

#[cfg(target_arch = "wasm32")]
fn dispatch_path_trace(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    output_path: Option<String>,
) {
    let mut app = state.write();
    if app.render_studio.running {
        return;
    }
    match app.prepare_render_job_input(output_path) {
        Ok(input) => match crate::render_studio::execute_path_trace_render(input) {
            Ok(output) => app.apply_render_job_output(output),
            Err(err) => app.fail_render_job(err),
        },
        Err(err) => app.fail_render_job(err),
    }
    sync_bridge(&bridge.read(), &app);
}
