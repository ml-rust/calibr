use std::collections::BTreeMap;

use cadr::brep::MassProperties;
use calibr::features::BodyRole;
use calibr::model::BodyId;
use calibr::sketch::{
    ConflictKind, Sketch2d, SketchConstraint, SketchPlane, analyze_sketch, extract_profiles,
};
use calibr_axp::StudioAction;
use dioxus_native::prelude::dioxus_html::input_data::keyboard_types::{
    Key as KbKey, NamedKey as KbNamedKey,
};
use dioxus_native::prelude::*;

use super::collectors::{
    hole_size_select_options, hole_standard_select_options, infer_feature_field_unit, plain_opt,
    render_multi_part_collector, render_single_part_collector, strip_matching_unit_suffix,
};
use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::components::widgets::{PopoverSelect, SelectOption, UnitExprInput};
use crate::state::{
    FeatureBuilderKind, FeatureBuilderState, InspectorPanel, PartCollectorTarget, SimSetupState,
    StudioState,
};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

/// Renders a flat sentence-case inspector section heading with a collapse-style chevron glyph.
pub(super) fn flat_section_head(title: &'static str) -> Element {
    rsx! {
        div {
            class: "inspector-flat-section-head",
            span {
                style: "display: inline-flex; align-items: center; color: var(--text-muted);",
                CadIconSvg { icon: CadIcon::ChevronDown, size: 14 }
            }
            span { "{title}" }
        }
    }
}

/// Renders a 2-column label/value flat inspector readout row.
pub(super) fn flat_readout_row(label: &'static str, value: String, mono: bool) -> Element {
    let val_cls = if mono {
        "field-value mono"
    } else {
        "field-value"
    };
    let val_style = if mono {
        "color: var(--text-primary);"
    } else {
        "font-family: var(--font-sans); color: var(--text-primary);"
    };
    rsx! {
        div { class: "inspector-flat-row readout-row",
            span { class: "field-label", "{label}" }
            span { class: "{val_cls}", style: "{val_style}", "{value}" }
        }
    }
}

/// Returns the 2-column `.inspector-flat-row` class override for [`UnitExprInput`].
pub(super) fn flat_row_class() -> Option<String> {
    Some("inspector-flat-row field-row".to_owned())
}

/// Renders a 2-column label/select row wrapping [`PopoverSelect`] inside `.inspector-flat-row`.
pub(super) fn flat_select_row(
    label: &'static str,
    id: &'static str,
    options: Vec<SelectOption>,
    selected: String,
    searchable: bool,
    on_select: Callback<String>,
) -> Element {
    rsx! {
        div { class: "inspector-flat-row field-row",
            span { class: "field-label", "{label}" }
            PopoverSelect {
                id: id.to_owned(),
                label: String::new(),
                placeholder: "Select...".to_owned(),
                options,
                selected,
                compact: true,
                searchable,
                preferred_width: Some(220.0),
                on_select: move |next_val: String| on_select.call(next_val),
            }
        }
    }
}

/// Renders a flat checkbox toggle button, optionally registering a mounted semantic DOM node.
pub(super) fn flat_checkbox_button(
    id: &'static str,
    label: &'static str,
    checked: bool,
    register_mount: Option<(LiveMountedNodes, Signal<StudioState>)>,
    on_click: Callback<()>,
) -> Element {
    rsx! {
        button {
            id: "{id}",
            "data-semantic-id": "{id}",
            class: "checkbox-row",
            onmounted: move |evt| {
                if let Some((mounted_nodes, state)) = register_mount {
                    register_mounted_node(mounted_nodes, state, id.to_owned(), evt.data());
                }
            },
            onclick: move |_| on_click.call(()),
            span {
                class: if checked { "checkbox-box checked" } else { "checkbox-box" },
                if checked { "✓" }
            }
            span { class: "checkbox-label", "{label}" }
        }
    }
}

fn format_compact_num(val: f64) -> String {
    if !val.is_finite() || val.abs() < 1e-6 {
        return "0".to_owned();
    }
    if (val - val.round()).abs() < 1e-3 {
        return format!("{:.0}", val.round());
    }
    let mut s = format!("{val:.2}");
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    if s == "-0" { "0".to_owned() } else { s }
}

fn format_dim_mm(val: f64) -> String {
    if !val.is_finite() {
        return "—".to_owned();
    }
    format!("{} mm", format_compact_num(val.max(0.0)))
}

fn sketch_plane_reference_label(plane: &SketchPlane) -> &'static str {
    let n = plane.normal();
    if n[2].abs() > 0.999 {
        "XY plane"
    } else if n[1].abs() > 0.999 {
        "XZ plane"
    } else if n[0].abs() > 0.999 {
        "YZ plane"
    } else {
        "Planar face"
    }
}

fn sketch_origin_label(plane: &SketchPlane) -> String {
    if plane.origin[2].abs() < 1e-4 {
        format!(
            "{}, {} mm",
            format_compact_num(plane.origin[0]),
            format_compact_num(plane.origin[1])
        )
    } else {
        format!(
            "{}, {}, {} mm",
            format_compact_num(plane.origin[0]),
            format_compact_num(plane.origin[1]),
            format_compact_num(plane.origin[2])
        )
    }
}

fn is_dimensional_constraint(constraint: &SketchConstraint) -> bool {
    matches!(
        constraint,
        SketchConstraint::Distance(..)
            | SketchConstraint::HorizontalDistance(..)
            | SketchConstraint::VerticalDistance(..)
            | SketchConstraint::Angle(..)
            | SketchConstraint::Radius(..)
            | SketchConstraint::Diameter(..)
    )
}

fn valid_bounds(bounds: ([f64; 3], [f64; 3])) -> Option<([f64; 3], [f64; 3])> {
    let (bmin, bmax) = bounds;
    let finite = bmin.iter().chain(bmax.iter()).all(|v| v.is_finite());
    let ordered = bmax[0] >= bmin[0] && bmax[1] >= bmin[1] && bmax[2] >= bmin[2];
    (finite && ordered).then_some((bmin, bmax))
}

/// Renders the flat single-object Body inspector (`Body properties`, `Bounding box`, `Physical properties`).
pub(super) fn render_body_inspector(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    _mounted_nodes: LiveMountedNodes,
    body_id: u64,
) -> Element {
    let (body_type, mat_slug, mat_density, is_visible, bounds, mass_props) = {
        let app = state.read();
        let bid = BodyId(body_id);
        let row = app.bodies.iter().find(|r| r.id == body_id);
        let scene_body = app.scene.bodies.get(&bid);
        let eval_body = app.last_eval.as_ref().and_then(|ev| {
            ev.bodies.get(&bid).or_else(|| {
                (app.bodies.len() <= 1 && ev.bodies.len() == 1)
                    .then(|| ev.bodies.values().next())
                    .flatten()
            })
        });
        let eval_role = eval_body.map(|b| b.role);
        let is_open_surface = row.map_or_else(
            || scene_body.is_some_and(|sb| sb.is_open_surface),
            |r| r.is_open_surface,
        );
        let body_type = if app.hole_bodies.contains(&body_id) || eval_role == Some(BodyRole::Hole) {
            "Hole"
        } else if is_open_surface || eval_role == Some(BodyRole::Surface) {
            "Surface"
        } else if app.mesh_bodies.contains_key(&bid) && scene_body.is_none() {
            "Mesh"
        } else {
            "Solid"
        };
        let is_visible = row
            .map(|r| r.visible)
            .or_else(|| scene_body.map(|sb| sb.visible))
            .unwrap_or(true);
        let mat = app.sim_setup.effective_material_for_body(bid);
        let bounds = eval_body
            .and_then(|b| valid_bounds(b.mass.bounding_box))
            .or_else(|| {
                scene_body
                    .and_then(|sb| sb.local_aabb)
                    .and_then(valid_bounds)
            })
            .or_else(|| {
                let sb = scene_body?;
                let mut bmin = [f64::INFINITY; 3];
                let mut bmax = [f64::NEG_INFINITY; 3];
                let mut any = false;
                for &p in &sb.mesh.welded_positions {
                    any = true;
                    for k in 0..3 {
                        bmin[k] = bmin[k].min(p[k]);
                        bmax[k] = bmax[k].max(p[k]);
                    }
                }
                any.then_some((bmin, bmax)).and_then(valid_bounds)
            });
        let mass_props: Option<MassProperties> = eval_body.map(|b| b.mass.clone());
        (
            body_type,
            mat.material_id,
            mat.density_kg_m3,
            is_visible,
            bounds,
            mass_props,
        )
    };

    let material_options: Vec<SelectOption> = SimSetupState::available_presets()
        .into_iter()
        .map(|(slug, name)| SelectOption::new(slug, name))
        .collect();
    let visibility_options = vec![plain_opt("Visible"), plain_opt("Hidden")];
    let visibility_selected = if is_visible { "Visible" } else { "Hidden" }.to_owned();

    let (len_x, width_y, height_z) = bounds.map_or_else(
        || ("—".to_owned(), "—".to_owned(), "—".to_owned()),
        |(bmin, bmax)| {
            (
                format_dim_mm(bmax[0] - bmin[0]),
                format_dim_mm(bmax[1] - bmin[1]),
                format_dim_mm(bmax[2] - bmin[2]),
            )
        },
    );
    let (vol_str, mass_str) = mass_props.map_or_else(
        || ("—".to_owned(), "—".to_owned()),
        |mp| {
            let vol_cm3 = mp.volume / 1000.0;
            let mass_g = vol_cm3 * (mat_density / 1000.0);
            (format!("{vol_cm3:.2} cm³"), format!("{mass_g:.2} g"))
        },
    );

    rsx! {
        div { class: "inspector-flat-section", style: "border-top: none;",
            {flat_section_head("Body properties")}
            {flat_readout_row("Type", body_type.to_owned(), false)}
            {flat_select_row(
                "Material",
                "body.material",
                material_options,
                mat_slug,
                true,
                Callback::new(move |next_slug: String| {
                    let mut app = state.write();
                    if let Err(err) = app.dispatch_human_action(&StudioAction::MaterialAssign {
                        preset: next_slug.clone(),
                        body_id: Some(body_id),
                    }) {
                        app.toast = Some((true, format!("{err}")));
                    } else {
                        let first_body = app
                            .bodies
                            .iter()
                            .find(|b| !app.hole_bodies.contains(&b.id) && !b.is_open_surface)
                            .map(|b| BodyId(b.id));
                        let _ = app.sim_setup.apply_matlr_preset_for_body(
                            Some(BodyId(body_id)),
                            first_body,
                            &next_slug,
                        );
                    }
                    sync_bridge(&bridge.read(), &app);
                }),
            )}
            {flat_select_row(
                "Visibility",
                "body.visibility",
                visibility_options,
                visibility_selected,
                false,
                Callback::new(move |next_vis: String| {
                    let want_visible = next_vis == "Visible";
                    let mut app = state.write();
                    let currently_visible = app
                        .bodies
                        .iter()
                        .find(|r| r.id == body_id)
                        .map(|r| r.visible)
                        .or_else(|| app.scene.bodies.get(&BodyId(body_id)).map(|b| b.visible))
                        .unwrap_or(true);
                    if currently_visible != want_visible {
                        if let Err(err) = app.dispatch_human_action(
                            &StudioAction::SidebarToggleBodyVisibility { body_id },
                        ) {
                            app.toast = Some((true, format!("{err}")));
                        }
                        sync_bridge(&bridge.read(), &app);
                    }
                }),
            )}
        }

        div { class: "inspector-flat-section",
            {flat_section_head("Bounding box")}
            {flat_readout_row("Length · X", len_x, true)}
            {flat_readout_row("Width · Y", width_y, true)}
            {flat_readout_row("Height · Z", height_z, true)}
        }

        div { class: "inspector-flat-section",
            {flat_section_head("Physical properties")}
            {flat_readout_row("Volume", vol_str, true)}
            {flat_readout_row("Mass", mass_str, true)}
        }
    }
}

/// Renders the flat single-object Sketch inspector (`Sketch plane`, `Geometry`).
pub(super) fn render_sketch_inspector(
    state: Signal<StudioState>,
    _bridge: CopyValue<SharedViewportBridge>,
    _mounted_nodes: LiveMountedNodes,
    sketch_name: Option<String>,
) -> Element {
    let (plane_ref, origin_label, profile_status, entity_count, dim_count, dof_status) = {
        let app = state.read();
        let sketches_map = app.active_sketches_map();
        let resolved_sketch: Option<Sketch2d> = sketch_name
            .as_deref()
            .and_then(|name| sketches_map.get(name).cloned())
            .or_else(|| app.active_sketch.as_ref().map(|(sk, _)| sk.clone()))
            .or_else(|| {
                app.features
                    .iter()
                    .find(|f| f.is_selected)
                    .and_then(|f| sketches_map.get(&f.label).cloned())
            });

        if let Some(sketch) = resolved_sketch {
            let plane_ref = sketch_plane_reference_label(&sketch.plane).to_owned();
            let origin_label = sketch_origin_label(&sketch.plane);
            let entity_count = sketch.segments.len();
            let dim_count = sketch
                .constraints
                .values()
                .filter(|entry| entry.enabled && is_dimensional_constraint(&entry.constraint))
                .count();
            let profile_status = if entity_count == 0 {
                "Empty"
            } else if extract_profiles(&sketch).is_ok_and(|profiles| !profiles.is_empty()) {
                "Closed"
            } else {
                "Open"
            };
            let dof_status = if sketch.segments.is_empty() && sketch.points.is_empty() {
                "Empty".to_owned()
            } else {
                match analyze_sketch(&sketch, 1e-6) {
                    Ok(diag) => {
                        if diag
                            .conflicts
                            .iter()
                            .any(|c| c.kind == ConflictKind::Inconsistent)
                        {
                            format!("Conflicting ({})", diag.conflicts.len())
                        } else if diag.dof.over_constrained > 0 || !diag.conflicts.is_empty() {
                            format!(
                                "Redundant ({})",
                                diag.dof.over_constrained.max(diag.conflicts.len())
                            )
                        } else if diag.dof.remaining == 0 {
                            "Fully constrained".to_owned()
                        } else {
                            format!("{} DOF remaining", diag.dof.remaining)
                        }
                    }
                    Err(_) => "Unresolved".to_owned(),
                }
            };
            (
                plane_ref,
                origin_label,
                profile_status.to_owned(),
                entity_count.to_string(),
                dim_count.to_string(),
                dof_status,
            )
        } else {
            let fallback_decl = sketch_name
                .as_deref()
                .and_then(|name| {
                    app.history
                        .doc
                        .features()
                        .into_iter()
                        .find(|d| d.kind.eq_ignore_ascii_case("sketch") && d.name == name)
                })
                .or_else(|| {
                    app.features.iter().find(|f| f.is_selected).and_then(|f| {
                        app.history
                            .doc
                            .features()
                            .into_iter()
                            .find(|d| d.id.0 == f.id && d.kind.eq_ignore_ascii_case("sketch"))
                    })
                });
            if let Some(decl) = fallback_decl {
                let plane_param = decl
                    .params
                    .get("plane")
                    .map_or("xy", String::as_str)
                    .trim()
                    .trim_matches('"')
                    .to_ascii_lowercase();
                let plane_ref = match plane_param.as_str() {
                    "xz" => "XZ plane",
                    "yz" => "YZ plane",
                    "xy" => "XY plane",
                    _ => "Planar face",
                }
                .to_owned();
                let dims = ["width", "height", "radius", "diameter"]
                    .into_iter()
                    .filter(|k| decl.params.contains_key(*k))
                    .count();
                (
                    plane_ref,
                    "0, 0 mm".to_owned(),
                    "Closed".to_owned(),
                    if dims > 0 {
                        "4".to_owned()
                    } else {
                        "0".to_owned()
                    },
                    dims.to_string(),
                    "Fully constrained".to_owned(),
                )
            } else {
                (
                    "XY plane".to_owned(),
                    "0, 0 mm".to_owned(),
                    "Empty".to_owned(),
                    "0".to_owned(),
                    "0".to_owned(),
                    "Empty".to_owned(),
                )
            }
        }
    };

    rsx! {
        div { id: "sketch.inspector.plane", class: "inspector-flat-section", style: "border-top: none;",
            {flat_section_head("Sketch plane")}
            {flat_readout_row("Reference", plane_ref, false)}
            {flat_readout_row("Origin", origin_label, true)}
        }

        div { id: "sketch.inspector.geometry", class: "inspector-flat-section",
            {flat_section_head("Geometry")}
            {flat_readout_row("Profile", profile_status, false)}
            {flat_readout_row("Entities", entity_count, true)}
            {flat_readout_row("Dimensions", dim_count, true)}
            {flat_readout_row("DOF status", dof_status, false)}
        }
    }
}

pub(super) fn render_feature_edit(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    fields: Vec<(String, String)>,
    mode_chips: Vec<(String, bool)>,
) -> Element {
    let (committed_params, selected_feat, fallback_target, active_cfg) = {
        let app = state.read();
        let committed_params: BTreeMap<String, String> = if !app.params.is_empty() {
            app.params
                .iter()
                .map(|p| (p.name.clone(), p.expr.clone()))
                .collect()
        } else {
            app.history
                .extract_param_rows()
                .into_iter()
                .map(|p| (p.name, p.expr))
                .collect()
        };
        let selected_feat = app.features.iter().find(|f| f.is_selected).map(|f| {
            let body_lbl = f.body_id.map(|bid| {
                app.bodies
                    .iter()
                    .find(|b| b.id == bid)
                    .map_or_else(|| format!("Body #{bid}"), |b| b.label.clone())
            });
            (f.label.clone(), body_lbl)
        });
        let fallback_target = if !app.selection_label.is_empty() && app.selection_label != "Ready" {
            app.selection_label.clone()
        } else if app.bodies.len() == 1 {
            app.bodies[0].label.clone()
        } else {
            "Active model".to_owned()
        };
        let active_cfg = (app.configs.len() > 1).then(|| app.active_config.clone());
        (committed_params, selected_feat, fallback_target, active_cfg)
    };

    let is_dirty = fields.iter().any(|(label, val)| {
        let Some(committed_expr) = committed_params.get(label) else {
            return false;
        };
        let unit = infer_feature_field_unit(label, committed_expr);
        strip_matching_unit_suffix(val, unit) != strip_matching_unit_suffix(committed_expr, unit)
    });

    rsx! {
        div { class: "inspector-flat-section", style: "border-top: none;",
            {flat_section_head("Scope")}
            if let Some((feat_label, body_lbl)) = selected_feat {
                {flat_readout_row("Feature", feat_label, false)}
                if let Some(body_name) = body_lbl {
                    {flat_readout_row("Target body", body_name, false)}
                }
            } else {
                {flat_readout_row("Target", fallback_target, false)}
                if let Some(cfg_name) = active_cfg {
                    {flat_readout_row("Configuration", cfg_name, false)}
                }
            }
        }

        div { class: "inspector-flat-section",
            {flat_section_head("Definition")}
            if fields.is_empty() && mode_chips.is_empty() {
                {flat_readout_row("Parameters", "None".to_owned(), false)}
            }
            for (idx, (label, val)) in fields.iter().enumerate() {
                {
                    let unit = infer_feature_field_unit(label, val);
                    let display_val = strip_matching_unit_suffix(val, unit);
                    let row_cls = flat_row_class();
                    let field_idx = idx;
                    let param_name_enter = label.clone();
                    rsx! {
                        UnitExprInput {
                            key: "field-{idx}-{label}",
                            label: label.clone(),
                            value: display_val,
                            unit: unit.to_owned(),
                            wrapper_class: row_cls,
                            commit_on_blur: false,
                            on_input: move |next_val: String| {
                                let mut app = state.write();
                                if let InspectorPanel::FeatureEdit {
                                    ref mut fields, ..
                                } = app.inspector
                                    && let Some(slot) = fields.get_mut(field_idx)
                                {
                                    slot.1 = next_val;
                                }
                            },
                            on_key_down: move |evt: KeyboardEvent| {
                                if evt.key() == KbKey::Named(KbNamedKey::Enter) {
                                    let mut app = state.write();
                                    let next_val = match &app.inspector {
                                        InspectorPanel::FeatureEdit { fields, .. } => {
                                            fields.get(field_idx).map(|(_, v)| v.clone())
                                        }
                                        _ => None,
                                    };
                                    if let Some(val) = next_val {
                                        if let Err(err) = app.apply_param_edit(&param_name_enter, &val)
                                        {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    }
                                }
                            },
                        }
                    }
                }
            }
            if !mode_chips.is_empty() {
                div { class: "checkbox-group",
                    for (chip_idx, (chip_label, active)) in mode_chips.iter().enumerate() {
                        button {
                            key: "chip-{chip_idx}-{chip_label}",
                            class: "checkbox-row",
                            onclick: {
                                let label_for_click = chip_label.clone();
                                move |_| {
                                    let mut app = state.write();
                                    if let Err(err) =
                                        app.toggle_feature_edit_flag(&label_for_click)
                                    {
                                        app.toast = Some((true, format!("{err}")));
                                    }
                                    sync_bridge(&bridge.read(), &app);
                                }
                            },
                            span {
                                class: if *active { "checkbox-box checked" } else { "checkbox-box" },
                                if *active { "✓" }
                            }
                            span { class: "checkbox-label", "{chip_label}" }
                        }
                    }
                }
            }
        }

        if is_dirty {
            div {
                class: "inspector-footer sim-footer-bar",
                style: "margin-top: auto;",
                button {
                    class: "secondary-btn",
                    onclick: move |_| {
                        let mut app = state.write();
                        let baseline: BTreeMap<String, String> = if !app.params.is_empty() {
                            app.params
                                .iter()
                                .map(|p| (p.name.clone(), p.expr.clone()))
                                .collect()
                        } else {
                            app.history
                                .extract_param_rows()
                                .into_iter()
                                .map(|p| (p.name, p.expr))
                                .collect()
                        };
                        if let InspectorPanel::FeatureEdit { ref mut fields, .. } = app.inspector {
                            for (name, val) in fields.iter_mut() {
                                if let Some(orig) = baseline.get(name) {
                                    *val = orig.clone();
                                }
                            }
                        }
                        app.text_input_focused = false;
                        sync_bridge(&bridge.read(), &app);
                    },
                    "Cancel"
                }
                button {
                    class: "primary-btn",
                    onclick: move |_| {
                        let mut app = state.write();
                        let baseline: BTreeMap<String, String> = if !app.params.is_empty() {
                            app.params
                                .iter()
                                .map(|p| (p.name.clone(), p.expr.clone()))
                                .collect()
                        } else {
                            app.history
                                .extract_param_rows()
                                .into_iter()
                                .map(|p| (p.name, p.expr))
                                .collect()
                        };
                        let edits = match &app.inspector {
                            InspectorPanel::FeatureEdit { fields, .. } => fields.clone(),
                            _ => Vec::new(),
                        };
                        for (name, expr) in edits {
                            if let Some(orig) = baseline.get(&name) {
                                let unit = infer_feature_field_unit(&name, orig);
                                if strip_matching_unit_suffix(&expr, unit)
                                    == strip_matching_unit_suffix(orig, unit)
                                {
                                    continue;
                                }
                            }
                            if let Err(err) = app.apply_param_edit(&name, &expr) {
                                app.toast = Some((true, format!("{err}")));
                            }
                        }
                        app.text_input_focused = false;
                        sync_bridge(&bridge.read(), &app);
                    },
                    "Apply"
                }
            }
        }
    }
}

pub(super) fn render_feature_builder(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: LiveMountedNodes,
    fb: Box<FeatureBuilderState>,
    active_part_collector: Option<PartCollectorTarget>,
    scene_bodies: Vec<(u64, String)>,
) -> Element {
    let primary_label = match fb.kind {
        FeatureBuilderKind::Extrude | FeatureBuilderKind::Cut => "Depth",
        FeatureBuilderKind::Revolve | FeatureBuilderKind::Draft => "Angle",
        FeatureBuilderKind::Hole => "Diameter",
        FeatureBuilderKind::Fillet => "Radius",
        FeatureBuilderKind::Chamfer => "Distance",
        FeatureBuilderKind::Shell => "Thickness",
    };
    let show_blank_dims =
        fb.kind == FeatureBuilderKind::Extrude && fb.target_summary.starts_with("Blank document");
    let show_revolve_dims =
        fb.kind == FeatureBuilderKind::Revolve && !fb.target_summary.contains("Active sketch");
    let show_hole_depth = fb.kind == FeatureBuilderKind::Hole && !fb.symmetric;
    let is_extrude_cut = matches!(
        fb.kind,
        FeatureBuilderKind::Extrude | FeatureBuilderKind::Cut
    );
    let is_hole_custom =
        fb.kind == FeatureBuilderKind::Hole && fb.hole_standard.eq_ignore_ascii_case("Custom");
    let is_hole_standard = fb.kind == FeatureBuilderKind::Hole && !is_hole_custom;
    let show_primary = fb.kind != FeatureBuilderKind::Hole || is_hole_custom;
    let show_extrude_blind = !is_extrude_cut || fb.end_condition.eq_ignore_ascii_case("Blind");
    let show_chamfer_d2 = fb.kind == FeatureBuilderKind::Chamfer
        && fb.chamfer_mode.eq_ignore_ascii_case("Two Distances");
    let show_chamfer_angle = fb.kind == FeatureBuilderKind::Chamfer
        && fb.chamfer_mode.eq_ignore_ascii_case("Distance & Angle");
    let show_edge_modes = matches!(
        fb.kind,
        FeatureBuilderKind::Fillet | FeatureBuilderKind::Chamfer
    );
    let show_symmetric = matches!(
        fb.kind,
        FeatureBuilderKind::Extrude | FeatureBuilderKind::Cut | FeatureBuilderKind::Revolve
    );
    let show_merge = fb.kind == FeatureBuilderKind::Extrude;
    let show_through_all = fb.kind == FeatureBuilderKind::Hole;
    let edge_mode = fb.edge_mode.clone();

    let primary_unit = match fb.kind {
        FeatureBuilderKind::Revolve | FeatureBuilderKind::Draft => "deg",
        _ => "mm",
    };
    let secondary_label = if show_blank_dims {
        "Width"
    } else if show_revolve_dims {
        "Radius"
    } else if show_hole_depth {
        "Depth"
    } else {
        "Setback D2"
    };
    let tertiary_label = if show_blank_dims { "Length" } else { "Height" };

    let body_chip_label = fb
        .target_body_id
        .map_or_else(String::new, |id| format!("Body #{id}"));
    let face_chip_label = if fb.target_face_anchor.is_some() {
        if fb.target_face_label.is_empty() {
            "Picked Face".to_string()
        } else {
            fb.target_face_label.clone()
        }
    } else {
        String::new()
    };
    let vertex_chip_label = if fb.target_vertex_point.is_some() {
        fb.target_vertex_label.clone()
    } else {
        String::new()
    };
    let axis_chip_label = fb
        .axis_ref
        .as_ref()
        .map(|(_, _, l)| l.clone())
        .unwrap_or_default();

    let end_cond_opts = vec![
        plain_opt("Blind"),
        plain_opt("Through All"),
        plain_opt("Up to Next"),
        plain_opt("Up to Face"),
        plain_opt("Up to Vertex"),
        plain_opt("Offset from Surface"),
    ];
    let chamfer_mode_opts = vec![plain_opt("Two Distances"), plain_opt("Distance & Angle")];
    let hole_std_opts = hole_standard_select_options();
    let hole_kind_opts = vec![
        plain_opt("Clearance"),
        plain_opt("Tapped"),
        plain_opt("Counterbore"),
        plain_opt("Countersink"),
    ];
    let hole_fit_opts = vec![plain_opt("Close"), plain_opt("Normal"), plain_opt("Loose")];
    let hole_size_opts = hole_size_select_options(&fb.hole_standard);
    let row_cls = flat_row_class();

    rsx! {
        div { class: "inspector-flat-section", style: "border-top: none;",
            {flat_section_head("Scope")}
            div {
                class: "inspector-target-summary",
                "{fb.target_summary}"
            }
            if !scene_bodies.is_empty() {
                {render_single_part_collector(
                    state,
                    mounted_nodes,
                    "feature.collector.body",
                    "Target Body",
                    PartCollectorTarget::TargetBody,
                    active_part_collector,
                    &body_chip_label,
                    "Active Body (click to pick)...",
                    Callback::new(move |_| {
                        let mut app = state.write();
                        if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                            b.target_body_id = None;
                        }
                        app.refresh_gizmo_handles();
                        app.bump_sketch_revision();
                    }),
                )}
            }
            if fb.kind == FeatureBuilderKind::Hole {
                {render_single_part_collector(
                    state,
                    mounted_nodes,
                    "feature.collector.face",
                    "Entry Face",
                    PartCollectorTarget::BuilderFace,
                    active_part_collector,
                    &face_chip_label,
                    "Click face (or top face)...",
                    Callback::new(move |_| {
                        if let InspectorPanel::FeatureBuilder(ref mut b) = state.write().inspector {
                            b.target_face_anchor = None;
                            b.target_face_label.clear();
                        }
                    }),
                )}
            }
            if fb.kind == FeatureBuilderKind::Draft {
                {render_single_part_collector(
                    state,
                    mounted_nodes,
                    "feature.collector.face",
                    "Neutral Plane",
                    PartCollectorTarget::BuilderFace,
                    active_part_collector,
                    &face_chip_label,
                    "Click neutral planar face...",
                    Callback::new(move |_| {
                        if let InspectorPanel::FeatureBuilder(ref mut b) = state.write().inspector {
                            b.target_face_anchor = None;
                            b.target_face_label.clear();
                        }
                    }),
                )}
            }
            if fb.kind == FeatureBuilderKind::Revolve
                || fb.kind == FeatureBuilderKind::Draft
            {
                {render_single_part_collector(
                    state,
                    mounted_nodes,
                    "feature.collector.axis",
                    if fb.kind == FeatureBuilderKind::Draft {
                        "Pull Direction"
                    } else {
                        "Revolve Axis"
                    },
                    PartCollectorTarget::BuilderAxis,
                    active_part_collector,
                    &axis_chip_label,
                    "Click edge or cylinder...",
                    Callback::new(move |_| {
                        if let InspectorPanel::FeatureBuilder(ref mut b) = state.write().inspector {
                            b.axis_ref = None;
                        }
                    }),
                )}
            }
            if fb.kind == FeatureBuilderKind::Shell {
                {render_multi_part_collector(
                    state,
                    mounted_nodes,
                    "feature.collector.faces",
                    "Open Faces",
                    PartCollectorTarget::BuilderFaces,
                    active_part_collector,
                    &fb.target_faces,
                    "Click faces to open...",
                    Callback::new(move |idx: usize| {
                        if let InspectorPanel::FeatureBuilder(ref mut b) = state.write().inspector
                            && idx < b.target_faces.len()
                        {
                            b.target_faces.remove(idx);
                        }
                    }),
                )}
            }
            if show_edge_modes {
                {render_multi_part_collector(
                    state,
                    mounted_nodes,
                    "feature.collector.edges",
                    "Target Edges",
                    PartCollectorTarget::BuilderEdges,
                    active_part_collector,
                    &fb.target_edges,
                    "Click B-Rep edges in viewport...",
                    Callback::new(move |idx: usize| {
                        if let InspectorPanel::FeatureBuilder(ref mut b) = state.write().inspector
                            && idx < b.target_edges.len()
                        {
                            b.target_edges.remove(idx);
                        }
                    }),
                )}
                div { class: "segmented-control",
                    for (mode_key, mode_label) in [
                        ("sharp", "Sharp Edges"),
                        ("selected", "Selected"),
                        ("all", "All Edges"),
                    ] {
                        button {
                            key: "edge-mode-{mode_key}",
                            class: if edge_mode.eq_ignore_ascii_case(mode_key) {
                                "seg-btn active"
                            } else {
                                "seg-btn"
                            },
                            onclick: move |_| {
                                let mut app = state.write();
                                if let InspectorPanel::FeatureBuilder(b) = &mut app.inspector {
                                    b.edge_mode = mode_key.to_string();
                                }
                            },
                            "{mode_label}"
                        }
                    }
                }
                div { class: "checkbox-group",
                    {flat_checkbox_button(
                        "feature.tangent_chain",
                        "Tangent Chain",
                        fb.tangent_chain,
                        None,
                        Callback::new(move |_| {
                            let mut app = state.write();
                            if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                                b.tangent_chain = !b.tangent_chain;
                            }
                        }),
                    )}
                }
            }
            if show_merge {
                div { class: "checkbox-group",
                    {flat_checkbox_button(
                        "feature.merge",
                        "Merge with Body",
                        fb.merge,
                        Some((mounted_nodes, state)),
                        Callback::new(move |_| {
                            let mut app = state.write();
                            if let InspectorPanel::FeatureBuilder(b) = &mut app.inspector {
                                b.merge = !b.merge;
                            }
                        }),
                    )}
                }
            }
        }

        div { class: "inspector-flat-section",
            {flat_section_head("Definition")}
            if is_extrude_cut {
                {flat_select_row(
                    "End Condition",
                    "feature.end_condition",
                    end_cond_opts,
                    fb.end_condition.clone(),
                    false,
                    Callback::new(move |next_cond: String| {
                        let mut app = state.write();
                        if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                            b.end_condition = next_cond;
                        }
                    }),
                )}
                if fb.end_condition.eq_ignore_ascii_case("Up to Face")
                    || fb.end_condition.eq_ignore_ascii_case("Offset from Surface")
                {
                    {render_single_part_collector(
                        state,
                        mounted_nodes,
                        "feature.collector.face",
                        "Target Face",
                        PartCollectorTarget::BuilderFace,
                        active_part_collector,
                        &face_chip_label,
                        "Click 3D face in viewport...",
                        Callback::new(move |_| {
                            if let InspectorPanel::FeatureBuilder(ref mut b) = state.write().inspector {
                                b.target_face_anchor = None;
                                b.target_face_label.clear();
                            }
                        }),
                    )}
                }
                if fb.end_condition.eq_ignore_ascii_case("Offset from Surface") {
                    UnitExprInput {
                        id: Some("feature.offset_from_surface".to_owned()),
                        label: "Surface Offset".to_owned(),
                        value: strip_matching_unit_suffix(&fb.offset_from_surface_mm, "mm"),
                        unit: "mm".to_owned(),
                        wrapper_class: row_cls.clone(),
                        on_input: move |next_val: String| {
                            let mut app = state.write();
                            if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                                b.offset_from_surface_mm = next_val;
                            }
                        },
                    }
                }
                if fb.end_condition.eq_ignore_ascii_case("Up to Vertex") {
                    {render_single_part_collector(
                        state,
                        mounted_nodes,
                        "feature.collector.vertex",
                        "Target Vertex",
                        PartCollectorTarget::BuilderPoint,
                        active_part_collector,
                        &vertex_chip_label,
                        "Click 3D vertex in viewport...",
                        Callback::new(move |_| {
                            if let InspectorPanel::FeatureBuilder(ref mut b) = state.write().inspector {
                                b.target_vertex_point = None;
                                b.target_vertex_label.clear();
                            }
                        }),
                    )}
                }
            }
            if fb.kind == FeatureBuilderKind::Hole {
                {flat_select_row(
                    "Hole Standard",
                    "feature.hole_standard",
                    hole_std_opts,
                    fb.hole_standard.clone(),
                    false,
                    Callback::new(move |next_std: String| {
                        let mut app = state.write();
                        if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                            b.hole_standard = next_std.clone();
                            if next_std.eq_ignore_ascii_case("ISO Metric") {
                                b.hole_size = "M6".to_string();
                            } else if next_std.eq_ignore_ascii_case("ANSI Unified") {
                                b.hole_size = "1/4-20".to_string();
                            }
                        }
                    }),
                )}
                if is_hole_standard {
                    {flat_select_row(
                        "Hole Type",
                        "feature.hole_kind",
                        hole_kind_opts,
                        fb.hole_kind.clone(),
                        false,
                        Callback::new(move |next_kind: String| {
                            let mut app = state.write();
                            if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                                b.hole_kind = next_kind;
                            }
                        }),
                    )}
                    {flat_select_row(
                        "Fastener Size",
                        "feature.hole_size",
                        hole_size_opts,
                        fb.hole_size.clone(),
                        false,
                        Callback::new(move |next_sz: String| {
                            let mut app = state.write();
                            if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                                b.hole_size = next_sz;
                            }
                        }),
                    )}
                    if fb.hole_kind.eq_ignore_ascii_case("Clearance") {
                        {flat_select_row(
                            "Clearance Fit",
                            "feature.hole_fit",
                            hole_fit_opts,
                            fb.hole_fit.clone(),
                            false,
                            Callback::new(move |next_fit: String| {
                                let mut app = state.write();
                                if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                                    b.hole_fit = next_fit;
                                }
                            }),
                        )}
                    }
                }
            }
            if fb.kind == FeatureBuilderKind::Chamfer {
                {flat_select_row(
                    "Chamfer Mode",
                    "feature.chamfer_mode",
                    chamfer_mode_opts,
                    fb.chamfer_mode.clone(),
                    false,
                    Callback::new(move |next_mode: String| {
                        let mut app = state.write();
                        if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                            b.chamfer_mode = next_mode;
                        }
                    }),
                )}
            }
            if show_primary && show_extrude_blind {
                UnitExprInput {
                    id: Some("feature.primary".to_owned()),
                    label: primary_label.to_owned(),
                    value: strip_matching_unit_suffix(&fb.primary_value, primary_unit),
                    unit: primary_unit.to_owned(),
                    wrapper_class: row_cls.clone(),
                    on_input: move |next_val: String| {
                        let mut app = state.write();
                        if let InspectorPanel::FeatureBuilder(b) = &mut app.inspector {
                            b.primary_value = next_val;
                        }
                        app.refresh_gizmo_handles();
                        app.bump_sketch_revision();
                        sync_bridge(&bridge.read(), &app);
                    },
                }
            }
            if show_blank_dims || show_revolve_dims || show_hole_depth || show_chamfer_d2 {
                UnitExprInput {
                    id: Some("feature.secondary".to_owned()),
                    label: secondary_label.to_owned(),
                    value: strip_matching_unit_suffix(&fb.secondary_value, "mm"),
                    unit: "mm".to_owned(),
                    wrapper_class: row_cls.clone(),
                    on_input: move |next_val: String| {
                        let mut app = state.write();
                        if let InspectorPanel::FeatureBuilder(b) = &mut app.inspector {
                            b.secondary_value = next_val;
                        }
                    },
                }
            }
            if show_blank_dims || show_revolve_dims {
                UnitExprInput {
                    label: tertiary_label.to_owned(),
                    value: strip_matching_unit_suffix(&fb.tertiary_value, "mm"),
                    unit: "mm".to_owned(),
                    wrapper_class: row_cls.clone(),
                    on_input: move |next_val: String| {
                        let mut app = state.write();
                        if let InspectorPanel::FeatureBuilder(b) = &mut app.inspector {
                            b.tertiary_value = next_val;
                        }
                    },
                }
            }
            if fb.kind == FeatureBuilderKind::Chamfer && show_chamfer_angle {
                UnitExprInput {
                    id: Some("feature.chamfer_angle".to_owned()),
                    label: "Bevel Angle".to_owned(),
                    value: strip_matching_unit_suffix(&fb.chamfer_angle_deg, "deg"),
                    unit: "deg".to_owned(),
                    wrapper_class: row_cls.clone(),
                    on_input: move |next_val: String| {
                        let mut app = state.write();
                        if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                            b.chamfer_angle_deg = next_val;
                        }
                    },
                }
            }
            if is_extrude_cut {
                UnitExprInput {
                    id: Some("feature.draft_angle".to_owned()),
                    label: "Draft Angle".to_owned(),
                    value: strip_matching_unit_suffix(&fb.draft_angle_deg, "deg"),
                    unit: "deg".to_owned(),
                    wrapper_class: row_cls.clone(),
                    on_input: move |next_val: String| {
                        let mut app = state.write();
                        if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                            b.draft_angle_deg = next_val;
                        }
                    },
                }
            }
            if show_symmetric || is_extrude_cut || fb.kind == FeatureBuilderKind::Revolve {
                div { class: "checkbox-group",
                    if show_symmetric {
                        {flat_checkbox_button(
                            "feature.symmetric",
                            "Symmetric",
                            fb.symmetric,
                            Some((mounted_nodes, state)),
                            Callback::new(move |_| {
                                let mut app = state.write();
                                if let InspectorPanel::FeatureBuilder(b) = &mut app.inspector {
                                    b.symmetric = !b.symmetric;
                                }
                            }),
                        )}
                    }
                    if is_extrude_cut {
                        {flat_checkbox_button(
                            "feature.direction2",
                            "Direction 2",
                            fb.direction2_enabled,
                            None,
                            Callback::new(move |_| {
                                let mut app = state.write();
                                if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                                    b.direction2_enabled = !b.direction2_enabled;
                                }
                                app.refresh_gizmo_handles();
                                app.bump_sketch_revision();
                                sync_bridge(&bridge.read(), &app);
                            }),
                        )}
                    }
                    if is_extrude_cut || fb.kind == FeatureBuilderKind::Revolve {
                        {flat_checkbox_button(
                            "feature.thin_feature",
                            "Thin Feature",
                            fb.thin_feature,
                            None,
                            Callback::new(move |_| {
                                let mut app = state.write();
                                if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                                    b.thin_feature = !b.thin_feature;
                                }
                            }),
                        )}
                    }
                }
            }
            if is_extrude_cut && fb.direction2_enabled {
                UnitExprInput {
                    id: Some("feature.direction2_distance".to_owned()),
                    label: "Dir 2 Depth".to_owned(),
                    value: strip_matching_unit_suffix(&fb.direction2_distance, "mm"),
                    unit: "mm".to_owned(),
                    wrapper_class: row_cls.clone(),
                    on_input: move |next_val: String| {
                        let mut app = state.write();
                        if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                            b.direction2_distance = next_val;
                        }
                        app.refresh_gizmo_handles();
                        app.bump_sketch_revision();
                        sync_bridge(&bridge.read(), &app);
                    },
                }
            }
            if (is_extrude_cut || fb.kind == FeatureBuilderKind::Revolve) && fb.thin_feature {
                UnitExprInput {
                    id: Some("feature.thin_wall".to_owned()),
                    label: "Wall Thickness".to_owned(),
                    value: strip_matching_unit_suffix(&fb.thin_wall_mm, "mm"),
                    unit: "mm".to_owned(),
                    wrapper_class: row_cls.clone(),
                    on_input: move |next_val: String| {
                        let mut app = state.write();
                        if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                            b.thin_wall_mm = next_val;
                        }
                    },
                }
            }
            if show_through_all {
                div { class: "checkbox-group",
                    {flat_checkbox_button(
                        "feature.through_all",
                        "Through All",
                        fb.symmetric,
                        None,
                        Callback::new(move |_| {
                            let mut app = state.write();
                            if let InspectorPanel::FeatureBuilder(b) = &mut app.inspector {
                                b.symmetric = !b.symmetric;
                            }
                        }),
                    )}
                }
            }
            if fb.kind == FeatureBuilderKind::Fillet {
                div { class: "checkbox-group",
                    {flat_checkbox_button(
                        "feature.variable_radius",
                        "Variable Radius",
                        fb.variable_radius_enabled,
                        None,
                        Callback::new(move |_| {
                            let mut app = state.write();
                            if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                                b.variable_radius_enabled = !b.variable_radius_enabled;
                            }
                        }),
                    )}
                }
                if fb.variable_radius_enabled {
                    UnitExprInput {
                        id: Some("feature.variable_radius_end".to_owned()),
                        label: "End Radius".to_owned(),
                        value: strip_matching_unit_suffix(&fb.variable_radius_end, "mm"),
                        unit: "mm".to_owned(),
                        wrapper_class: row_cls,
                        on_input: move |next_val: String| {
                            let mut app = state.write();
                            if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                                b.variable_radius_end = next_val;
                            }
                        },
                    }
                }
            }
        }

        div {
            class: "inspector-footer sim-footer-bar",
            style: "margin-top: auto;",
            button {
                id: "feature.close",
                class: "secondary-btn",
                onmounted: move |evt| {
                    register_mounted_node(
                        mounted_nodes,
                        state,
                        "feature.close",
                        evt.data(),
                    );
                },
                onclick: move |_| {
                    let mut app = state.write();
                    let _ = app.dispatch_human_action(&StudioAction::FeatureBuilderClose);
                    sync_bridge(&bridge.read(), &app);
                },
                "Cancel"
            }
            button {
                id: "feature.apply",
                class: "primary-btn",
                onmounted: move |evt| {
                    register_mounted_node(
                        mounted_nodes,
                        state,
                        "feature.apply",
                        evt.data(),
                    );
                },
                onclick: move |_| {
                    let mut app = state.write();
                    if let Err(err) = app.dispatch_human_action(&StudioAction::FeatureBuilderApply) {
                        app.toast = Some((true, format!("{err}")));
                    }
                    sync_bridge(&bridge.read(), &app);
                },
                "Apply"
            }
        }
    }
}
