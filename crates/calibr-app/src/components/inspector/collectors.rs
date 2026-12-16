use calibr::features::{HoleStandardSystem, standard_sizes};
use dioxus_native::prelude::*;

use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::components::widgets::{PopoverSelect, SelectOption};
use crate::state::{InspectorPanel, PartCollectorTarget, StudioState};

pub(super) fn infer_feature_field_unit(label: &str, val: &str) -> &'static str {
    let val_lower = val.trim().to_ascii_lowercase();
    let label_lower = label.trim().to_ascii_lowercase();
    if val_lower.ends_with("deg")
        || val_lower.ends_with('°')
        || label_lower.contains("angle")
        || label_lower.contains("draft")
    {
        "deg"
    } else if val_lower.ends_with("mm")
        || label_lower.contains("depth")
        || label_lower.contains("radius")
        || label_lower.contains("dist")
        || label_lower.contains("width")
        || label_lower.contains("length")
        || label_lower.contains("height")
        || label_lower.contains("thick")
        || label_lower.contains("diam")
        || label_lower.contains("offset")
        || label_lower.contains("pitch")
        || label_lower.contains("size")
    {
        "mm"
    } else {
        ""
    }
}

pub(super) fn strip_matching_unit_suffix(raw: &str, unit: &str) -> String {
    let trimmed = raw.trim();
    if unit.is_empty() {
        return trimmed.to_owned();
    }
    let lower = trimmed.to_ascii_lowercase();
    let unit_lower = unit.to_ascii_lowercase();
    if lower.len() > unit_lower.len() && lower.ends_with(&unit_lower) {
        let head = trimmed[..trimmed.len() - unit.len()].trim_end();
        if !head.is_empty()
            && (head.ends_with(|c: char| c.is_ascii_digit() || c == '.' || c == ')'))
        {
            return head.to_owned();
        }
    }
    trimmed.to_owned()
}

pub(super) fn plain_opt(label: &str) -> SelectOption {
    SelectOption::new(label, label)
}

pub(super) fn opt_with_id_slug(prefix: &str, label: &str) -> SelectOption {
    let slug = crate::automation::ui_semantic_slug(label).replace('-', "_");
    SelectOption::new(label, label).with_semantic_id(format!("{prefix}.{slug}"))
}

pub(super) fn hole_standard_select_options() -> Vec<SelectOption> {
    vec![
        plain_opt("Custom"),
        plain_opt("ISO Metric"),
        plain_opt("ANSI Unified"),
    ]
}

pub(super) fn hole_size_select_options(standard: &str) -> Vec<SelectOption> {
    let sys = if standard.eq_ignore_ascii_case("ANSI Unified") {
        HoleStandardSystem::AnsiUnified
    } else {
        HoleStandardSystem::IsoMetric
    };
    standard_sizes(sys).into_iter().map(plain_opt).collect()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_single_part_collector(
    mut state: Signal<StudioState>,
    mounted_nodes: LiveMountedNodes,
    sem_id: &'static str,
    label: &'static str,
    target: PartCollectorTarget,
    active_collector: Option<PartCollectorTarget>,
    chip_label: &str,
    placeholder: &'static str,
    on_clear: Callback<()>,
) -> Element {
    let is_active = active_collector == Some(target);
    let chip_text = chip_label.to_owned();
    rsx! {
        div {
            id: "{sem_id}",
            "data-semantic-id": "{sem_id}",
            class: if is_active { "collector-row active" } else { "collector-row" },
            onmounted: move |evt| {
                register_mounted_node(mounted_nodes, state, sem_id.to_owned(), evt.data());
            },
            onclick: move |_| {
                let mut app = state.write();
                if app.active_part_collector == Some(target) {
                    app.active_part_collector = None;
                } else {
                    app.active_part_collector = Some(target);
                    app.toast = Some((false, format!("Click in 3D viewport to pick {label}")));
                }
            },
            span { class: "field-label", "{label}" }
            div { class: "collector-chips",
                if chip_text.is_empty() {
                    span { class: "collector-placeholder", "{placeholder}" }
                } else {
                    span { class: "collector-chip",
                        span { "{chip_text}" }
                        button {
                            class: "collector-chip-remove",
                            title: "Clear",
                            onclick: move |evt| {
                                evt.stop_propagation();
                                on_clear.call(());
                            },
                            "×"
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_multi_part_collector(
    mut state: Signal<StudioState>,
    mounted_nodes: LiveMountedNodes,
    sem_id: &'static str,
    label: &'static str,
    target: PartCollectorTarget,
    active_collector: Option<PartCollectorTarget>,
    entries: &[(String, String)],
    placeholder: &'static str,
    on_remove: Callback<usize>,
) -> Element {
    let is_active = active_collector == Some(target);
    let items: Vec<(usize, String)> = entries
        .iter()
        .enumerate()
        .map(|(i, (_, lbl))| (i, lbl.clone()))
        .collect();
    rsx! {
        div {
            id: "{sem_id}",
            "data-semantic-id": "{sem_id}",
            class: if is_active { "collector-row active" } else { "collector-row" },
            onmounted: move |evt| {
                register_mounted_node(mounted_nodes, state, sem_id.to_owned(), evt.data());
            },
            onclick: move |_| {
                let mut app = state.write();
                if app.active_part_collector == Some(target) {
                    app.active_part_collector = None;
                } else {
                    app.active_part_collector = Some(target);
                    app.toast = Some((false, format!("Click entities in 3D viewport for {label}")));
                }
            },
            span { class: "field-label", "{label}" }
            div { class: "collector-chips",
                if items.is_empty() {
                    span { class: "collector-placeholder", "{placeholder}" }
                } else {
                    for (idx, chip) in items {
                        span {
                            key: "{sem_id}-chip-{idx}",
                            class: "collector-chip",
                            span { "{chip}" }
                            button {
                                class: "collector-chip-remove",
                                title: "Remove",
                                onclick: move |evt| {
                                    evt.stop_propagation();
                                    on_remove.call(idx);
                                },
                                "×"
                            }
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn render_surface_sketch_selector(
    mut state: Signal<StudioState>,
    sketch_names: &[String],
    selected_sketches: &[String],
) -> Element {
    let sk_opts: Vec<SelectOption> = sketch_names.iter().map(|s| plain_opt(s)).collect();
    let selected_list: Vec<(usize, String)> = selected_sketches
        .iter()
        .enumerate()
        .map(|(i, s)| (i, s.clone()))
        .collect();
    rsx! {
        if !sk_opts.is_empty() {
            PopoverSelect {
                id: "tool_setup.surface_sketch_add".to_owned(),
                label: "Add Sketch".to_owned(),
                options: sk_opts,
                selected: selected_sketches.last().cloned().unwrap_or_default(),
                compact: true,
                preferred_width: Some(220.0),
                on_select: move |sk_name: String| {
                    let mut app = state.write();
                    if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector
                        && !setup.surface_sketches.contains(&sk_name)
                    {
                        setup.surface_sketches.push(sk_name);
                    }
                },
            }
        }
        for (idx, sk_name) in selected_list {
            div {
                key: "surface-sketch-{idx}-{sk_name}",
                class: "readout-row",
                span { class: "readout-label", "Sketch {idx + 1}" }
                span { class: "readout-value mono", "{sk_name}" }
                button {
                    class: "icon-btn",
                    title: "Remove Sketch",
                    onclick: move |_| {
                        let mut app = state.write();
                        if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector
                            && idx < setup.surface_sketches.len()
                        {
                            setup.surface_sketches.remove(idx);
                        }
                    },
                    "×"
                }
            }
        }
    }
}
