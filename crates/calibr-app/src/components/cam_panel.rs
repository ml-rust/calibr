//! Inspector panel component for CNC CAM Workbench (`InspectorPanel::CamSetup`):
//! Stock & WCS setup, Tool Library, Operations queue, 3D Backplot / Dexel Stock toggles,
//! gouge/collision verification, and modal G-code post-processing.

use calibr::cam::{ContourSide, PostDialect, StockSpec, ToolKind, WorkOffset};
use calibr::model::{Dimension, Unit};
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::cam::{
    CamOpKind, CamWorkbenchState, parse_work_offset, post_dialect_label, work_offset_label,
};
use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::widgets::{PopoverSelect, SelectOption, UnitExprInput};
use crate::state::StudioState;
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

fn flat_section_head(title: &str) -> Element {
    rsx! {
        div {
            class: "inspector-flat-section-head",
            style: "display: flex; align-items: center; gap: 6px; font-size: 1.2rem; font-weight: 600; color: var(--text-primary); margin-bottom: 4px;",
            span {
                style: "display: inline-flex; align-items: center; color: var(--text-muted);",
                CadIconSvg { icon: CadIcon::ChevronDown, size: 14 }
            }
            span { "{title}" }
        }
    }
}

fn flat_row_class() -> Option<String> {
    Some("inspector-flat-row field-row".to_owned())
}

const CAM_TABS: [&str; 4] = ["Setup", "Tools", "Operations", "Post"];

const WORK_OFFSETS: [WorkOffset; 6] = [
    WorkOffset::G54,
    WorkOffset::G55,
    WorkOffset::G56,
    WorkOffset::G57,
    WorkOffset::G58,
    WorkOffset::G59,
];

const POST_DIALECTS: [(&str, PostDialect); 5] = [
    ("fanuc", PostDialect::Fanuc),
    ("haas", PostDialect::Haas),
    ("siemens", PostDialect::Siemens),
    ("grbl", PostDialect::Grbl),
    ("linuxcnc", PostDialect::LinuxCnc),
];

const TOOL_KINDS: [(&str, ToolKind); 4] = [
    ("Flat Endmill", ToolKind::FlatEndMill),
    ("Ball Endmill", ToolKind::BallEndMill),
    ("Bull Nose", ToolKind::BullNoseEndMill),
    ("Twist Drill", ToolKind::TwistDrill),
];

fn tool_kind_label(kind: ToolKind) -> &'static str {
    match kind {
        ToolKind::FlatEndMill => "Flat Endmill",
        ToolKind::BallEndMill => "Ball Endmill",
        ToolKind::BullNoseEndMill => "Bull Nose",
        ToolKind::TwistDrill => "Twist Drill",
        ToolKind::LatheTurningInsert => "Lathe Insert",
    }
}

/// Renders the `InspectorPanel::CamSetup` body inside the right docked inspector.
#[component]
pub fn CamPanel() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();

    let cam = state.read().cam.clone();
    let active_tab = if CAM_TABS.contains(&cam.tab.as_str()) {
        cam.tab.as_str()
    } else {
        "Setup"
    };

    rsx! {
        div { class: "inspector-flat-section", style: "border-top: none;",
            div { class: "segmented-control",
                for tab_name in CAM_TABS {
                    button {
                        key: "cam-tab-{tab_name}",
                        class: if active_tab == tab_name { "seg-btn active" } else { "seg-btn" },
                        onclick: move |_| {
                            state.write().cam.tab = tab_name.to_owned();
                        },
                        "{tab_name}"
                    }
                }
            }
        }

        match active_tab {
            "Setup" => setup_tab(state, bridge, &cam),
            "Tools" => tools_tab(state, &cam),
            "Operations" => operations_tab(state, bridge, &cam),
            _ => post_tab(state, bridge, &cam),
        }

        if let Some(ref status) = cam.status {
            div { class: "inspector-flat-section",
                div { class: "field-label mono", "{status}" }
            }
        }
        if let Some(ref err) = cam.error {
            div { class: "inspector-flat-section",
                div { class: "error-box",
                    div { class: "error-detail", "{err}" }
                }
            }
        }
    }
}

fn setup_tab(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    cam: &CamWorkbenchState,
) -> Element {
    let (smin, smax) = cam
        .stock
        .bounds_mm()
        .unwrap_or(([0.0, 0.0, 0.0], [60.0, 40.0, 20.0]));
    let offset_options: Vec<SelectOption> = WORK_OFFSETS
        .iter()
        .map(|o| {
            let lbl = work_offset_label(*o);
            SelectOption::new(lbl, lbl)
        })
        .collect();
    let selected_offset = work_offset_label(cam.wcs.offset).to_owned();

    let min_fields: [(&str, &str, usize, f64); 3] = [
        ("cam.stock_min_x", "Min X", 0, smin[0]),
        ("cam.stock_min_y", "Min Y", 1, smin[1]),
        ("cam.stock_min_z", "Min Z", 2, smin[2]),
    ];
    let max_fields: [(&str, &str, usize, f64); 3] = [
        ("cam.stock_max_x", "Max X", 0, smax[0]),
        ("cam.stock_max_y", "Max Y", 1, smax[1]),
        ("cam.stock_max_z", "Max Z", 2, smax[2]),
    ];
    let origin_fields: [(&str, &str, usize, f64); 3] = [
        ("cam.wcs_x", "WCS X", 0, cam.wcs.origin_mm[0]),
        ("cam.wcs_y", "WCS Y", 1, cam.wcs.origin_mm[1]),
        ("cam.wcs_z", "WCS Z", 2, cam.wcs.origin_mm[2]),
    ];

    let row_cls = flat_row_class();

    rsx! {
        div { class: "inspector-flat-section",
            div {
                style: "display: flex; flex-direction: row; align-items: center; justify-content: space-between; margin-bottom: 4px;",
                div {
                    class: "inspector-flat-section-head",
                    style: "display: flex; align-items: center; gap: 6px; font-size: 1.2rem; font-weight: 600; color: var(--text-primary);",
                    span {
                        style: "display: inline-flex; align-items: center; color: var(--text-muted);",
                        CadIconSvg { icon: CadIcon::ChevronDown, size: 14 }
                    }
                    span { "Stock Box (mm)" }
                }
                button {
                    class: "secondary-btn",
                    onclick: move |_| {
                        let mut app = state.write();
                        app.cam.stock_manual = false;
                        app.sync_cam_from_eval(false);
                        app.refresh_cam_overlays();
                        sync_bridge(&bridge.read(), &app);
                    },
                    "Fit Stock"
                }
            }
            for (id, label, axis, val) in min_fields {
                UnitExprInput {
                    key: "{id}",
                    id: Some(id.to_owned()),
                    label: label.to_owned(),
                    value: format!("{val:.2}"),
                    unit: "mm".to_owned(),
                    wrapper_class: row_cls.clone(),
                    on_commit: move |raw: String| {
                        let mut app = state.write();
                        match app.eval_inline_length_mm(&raw) {
                            Ok(v) => {
                                let (mut cur_min, cur_max) = app
                                    .cam
                                    .stock
                                    .bounds_mm()
                                    .unwrap_or(([0.0; 3], [60.0, 40.0, 20.0]));
                                if v < cur_max[axis] - 0.1 {
                                    cur_min[axis] = v;
                                    app.cam.stock = StockSpec::BoxStock {
                                        min_mm: cur_min,
                                        max_mm: cur_max,
                                    };
                                    app.cam.stock_manual = true;
                                    app.refresh_cam_overlays();
                                    sync_bridge(&bridge.read(), &app);
                                } else {
                                    app.toast = Some((true, "Stock Min must be < Max".to_owned()));
                                }
                            }
                            Err(err) => app.toast = Some((true, format!("{err}"))),
                        }
                    },
                }
            }
            for (id, label, axis, val) in max_fields {
                UnitExprInput {
                    key: "{id}",
                    id: Some(id.to_owned()),
                    label: label.to_owned(),
                    value: format!("{val:.2}"),
                    unit: "mm".to_owned(),
                    wrapper_class: row_cls.clone(),
                    on_commit: move |raw: String| {
                        let mut app = state.write();
                        match app.eval_inline_length_mm(&raw) {
                            Ok(v) => {
                                let (cur_min, mut cur_max) = app
                                    .cam
                                    .stock
                                    .bounds_mm()
                                    .unwrap_or(([0.0; 3], [60.0, 40.0, 20.0]));
                                if v > cur_min[axis] + 0.1 {
                                    cur_max[axis] = v;
                                    app.cam.stock = StockSpec::BoxStock {
                                        min_mm: cur_min,
                                        max_mm: cur_max,
                                    };
                                    app.cam.stock_manual = true;
                                    app.refresh_cam_overlays();
                                    sync_bridge(&bridge.read(), &app);
                                } else {
                                    app.toast = Some((true, "Stock Max must be > Min".to_owned()));
                                }
                            }
                            Err(err) => app.toast = Some((true, format!("{err}"))),
                        }
                    },
                }
            }
        }

        div { class: "inspector-flat-section",
            {flat_section_head("Work Coordinate System")}
            div { class: "inspector-flat-row field-row",
                span { class: "field-label", "Offset" }
                PopoverSelect {
                    id: "cam.wcs_offset".to_owned(),
                    label: String::new(),
                    options: offset_options,
                    selected: selected_offset,
                    compact: true,
                    preferred_width: Some(120.0),
                    on_select: move |raw: String| {
                        let mut app = state.write();
                        if let Ok(off) = parse_work_offset(&raw) {
                            app.cam.wcs.offset = off;
                        }
                    },
                }
            }
            for (id, label, axis, val) in origin_fields {
                UnitExprInput {
                    key: "{id}",
                    id: Some(id.to_owned()),
                    label: label.to_owned(),
                    value: format!("{val:.2}"),
                    unit: "mm".to_owned(),
                    wrapper_class: row_cls.clone(),
                    on_commit: move |raw: String| {
                        let mut app = state.write();
                        match app.eval_inline_length_mm(&raw) {
                            Ok(v) => app.cam.wcs.origin_mm[axis] = v,
                            Err(err) => app.toast = Some((true, format!("{err}"))),
                        }
                    },
                }
            }
            UnitExprInput {
                id: Some("cam.safe_z".to_owned()),
                label: "Safe Z".to_owned(),
                value: format!("{:.2}", cam.safe_z_mm),
                unit: "mm".to_owned(),
                wrapper_class: row_cls,
                on_commit: move |raw: String| {
                    let mut app = state.write();
                    match app.eval_inline_length_mm(&raw) {
                        Ok(v) => app.cam.safe_z_mm = v,
                        Err(err) => app.toast = Some((true, format!("{err}"))),
                    }
                },
            }
        }

        if let Some(ref feat) = cam.extracted_features {
            div { class: "inspector-flat-section",
                {flat_section_head("B-Rep Features")}
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Outer Contour" }
                    span { class: "field-value mono", "{feat.outer_profile_xy.len()} pts" }
                }
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Vertical Holes" }
                    span { class: "field-value mono", "{feat.holes.len()}" }
                }
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Pockets" }
                    span { class: "field-value mono", "{feat.pockets.len()}" }
                }
            }
        }
    }
}

fn tools_tab(mut state: Signal<StudioState>, cam: &CamWorkbenchState) -> Element {
    let tool_options: Vec<SelectOption> = cam
        .tools
        .iter()
        .enumerate()
        .map(|(i, t)| {
            SelectOption::new(
                i.to_string(),
                format!(
                    "T{} · {} Ø{:.1}",
                    t.id,
                    tool_kind_label(t.kind),
                    t.diameter_mm
                ),
            )
        })
        .collect();
    let sel_idx = cam.selected_tool_idx.min(cam.tools.len().saturating_sub(1));
    let selected_tool = cam.tools.get(sel_idx).cloned();
    let kind_options: Vec<SelectOption> = TOOL_KINDS
        .iter()
        .map(|(lbl, _)| SelectOption::new(*lbl, *lbl))
        .collect();

    let row_cls = flat_row_class();

    rsx! {
        div { class: "inspector-flat-section",
            {flat_section_head(&format!("Tool Library ({})", cam.tools.len()))}
            div { class: "inspector-flat-row field-row",
                span { class: "field-label", "Active Tool" }
                PopoverSelect {
                    id: "cam.tool_select".to_owned(),
                    label: String::new(),
                    options: tool_options,
                    selected: sel_idx.to_string(),
                    compact: true,
                    preferred_width: Some(165.0),
                    on_select: move |raw: String| {
                        let mut app = state.write();
                        if let Ok(v) = app.eval_inline_expr(
                            &raw,
                            Some(Dimension::DIMENSIONLESS),
                            Unit::Dimensionless,
                        ) {
                            let idx = (v.round().max(0.0) as usize)
                                .min(app.cam.tools.len().saturating_sub(1));
                            app.cam.selected_tool_idx = idx;
                        }
                    },
                }
            }
            div { style: "display: flex; flex-direction: row; gap: 4px; margin-top: 4px;",
                button {
                    class: "secondary-btn",
                    onclick: move |_| state.write().add_cam_tool(ToolKind::FlatEndMill),
                    "+ Flat"
                }
                button {
                    class: "secondary-btn",
                    onclick: move |_| state.write().add_cam_tool(ToolKind::BallEndMill),
                    "+ Ball"
                }
                button {
                    class: "secondary-btn",
                    onclick: move |_| state.write().add_cam_tool(ToolKind::TwistDrill),
                    "+ Drill"
                }
            }
        }

        if let Some(tool) = selected_tool {
            div { class: "inspector-flat-section",
                {flat_section_head(&format!("T{} Geometry & Feeds", tool.id))}
                div { class: "inspector-flat-row field-row",
                    span { class: "field-label", "Kind" }
                    PopoverSelect {
                        id: "cam.tool_kind".to_owned(),
                        label: String::new(),
                        options: kind_options,
                        selected: tool_kind_label(tool.kind).to_owned(),
                        compact: true,
                        preferred_width: Some(150.0),
                        on_select: move |raw: String| {
                            let mut app = state.write();
                            if let Some((_, kind)) = TOOL_KINDS.iter().find(|(lbl, _)| *lbl == raw)
                                && let Some(t) = app.cam.tools.get_mut(sel_idx)
                            {
                                t.kind = *kind;
                                match kind {
                                    ToolKind::FlatEndMill | ToolKind::TwistDrill => {
                                        t.corner_radius_mm = 0.0;
                                    }
                                    ToolKind::BallEndMill => {
                                        t.corner_radius_mm = 0.5 * t.diameter_mm;
                                    }
                                    ToolKind::BullNoseEndMill => {
                                        t.corner_radius_mm = (0.15 * t.diameter_mm).max(0.2);
                                    }
                                    ToolKind::LatheTurningInsert => {}
                                }
                            }
                        },
                    }
                }
                UnitExprInput {
                    id: Some("cam.tool_diam".to_owned()),
                    label: "Diameter".to_owned(),
                    value: format!("{:.2}", tool.diameter_mm),
                    unit: "mm".to_owned(),
                    wrapper_class: row_cls.clone(),
                    on_commit: move |raw: String| {
                        let mut app = state.write();
                        match app.eval_inline_length_mm(&raw) {
                            Ok(v) if v > 0.05 => {
                                if let Some(t) = app.cam.tools.get_mut(sel_idx) {
                                    t.diameter_mm = v;
                                    t.shank_diameter_mm = t.shank_diameter_mm.max(v);
                                    t.holder_diameter_mm = t.holder_diameter_mm.max(v);
                                    if t.kind == ToolKind::BallEndMill {
                                        t.corner_radius_mm = 0.5 * v;
                                    }
                                }
                            }
                            Ok(_) => app.toast = Some((true, "Diameter must be > 0.05 mm".to_owned())),
                            Err(err) => app.toast = Some((true, format!("{err}"))),
                        }
                    },
                }
                UnitExprInput {
                    id: Some("cam.tool_flute".to_owned()),
                    label: "Flute Len".to_owned(),
                    value: format!("{:.2}", tool.flute_length_mm),
                    unit: "mm".to_owned(),
                    wrapper_class: row_cls.clone(),
                    on_commit: move |raw: String| {
                        let mut app = state.write();
                        match app.eval_inline_length_mm(&raw) {
                            Ok(v) if v > 0.5 => {
                                if let Some(t) = app.cam.tools.get_mut(sel_idx) {
                                    t.flute_length_mm = v;
                                    t.stickout_mm = t.stickout_mm.max(v);
                                }
                            }
                            Ok(_) => app.toast = Some((true, "Flute length must be > 0.5 mm".to_owned())),
                            Err(err) => app.toast = Some((true, format!("{err}"))),
                        }
                    },
                }
                UnitExprInput {
                    id: Some("cam.tool_rpm".to_owned()),
                    label: "Spindle".to_owned(),
                    value: format!("{:.0}", tool.rpm),
                    unit: "rpm".to_owned(),
                    wrapper_class: row_cls.clone(),
                    on_commit: move |raw: String| {
                        let mut app = state.write();
                        match app.eval_inline_expr(
                            &raw,
                            Some(Dimension::DIMENSIONLESS),
                            Unit::Dimensionless,
                        ) {
                            Ok(v) if v >= 100.0 => {
                                if let Some(t) = app.cam.tools.get_mut(sel_idx) {
                                    t.rpm = v;
                                }
                            }
                            Ok(_) => app.toast = Some((true, "RPM must be >= 100".to_owned())),
                            Err(err) => app.toast = Some((true, format!("{err}"))),
                        }
                    },
                }
                UnitExprInput {
                    id: Some("cam.tool_feed".to_owned()),
                    label: "Feed".to_owned(),
                    value: format!("{:.0}", tool.feed_mm_min),
                    unit: "mm/min".to_owned(),
                    wrapper_class: row_cls.clone(),
                    on_commit: move |raw: String| {
                        let mut app = state.write();
                        match app.eval_inline_expr(
                            &raw,
                            Some(Dimension::DIMENSIONLESS),
                            Unit::Dimensionless,
                        ) {
                            Ok(v) if v > 1.0 => {
                                if let Some(t) = app.cam.tools.get_mut(sel_idx) {
                                    t.feed_mm_min = v;
                                }
                            }
                            Ok(_) => app.toast = Some((true, "Feed must be > 1 mm/min".to_owned())),
                            Err(err) => app.toast = Some((true, format!("{err}"))),
                        }
                    },
                }
                UnitExprInput {
                    id: Some("cam.tool_plunge".to_owned()),
                    label: "Plunge".to_owned(),
                    value: format!("{:.0}", tool.plunge_mm_min),
                    unit: "mm/min".to_owned(),
                    wrapper_class: row_cls,
                    on_commit: move |raw: String| {
                        let mut app = state.write();
                        match app.eval_inline_expr(
                            &raw,
                            Some(Dimension::DIMENSIONLESS),
                            Unit::Dimensionless,
                        ) {
                            Ok(v) if v > 1.0 => {
                                if let Some(t) = app.cam.tools.get_mut(sel_idx) {
                                    t.plunge_mm_min = v;
                                }
                            }
                            Ok(_) => app.toast = Some((true, "Plunge feed must be > 1".to_owned())),
                            Err(err) => app.toast = Some((true, format!("{err}"))),
                        }
                    },
                }
            }
        }
    }
}

fn operations_tab(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    cam: &CamWorkbenchState,
) -> Element {
    let sel_idx = cam
        .selected_op_idx
        .min(cam.operations.len().saturating_sub(1));
    let selected_op = cam.operations.get(sel_idx).cloned();
    let tool_options: Vec<SelectOption> = cam
        .tools
        .iter()
        .map(|t| SelectOption::new(t.id.to_string(), format!("T{} Ø{:.1}", t.id, t.diameter_mm)))
        .collect();

    let row_cls = flat_row_class();

    rsx! {
        div { class: "inspector-flat-section",
            {flat_section_head(&format!("Operations ({})", cam.operations.len()))}
            div { style: "display: flex; flex-direction: row; flex-wrap: wrap; gap: 4px; margin-bottom: 6px;",
                button {
                    class: "secondary-btn",
                    onclick: move |_| state.write().add_cam_operation(CamOpKind::Contour2d),
                    "+ Contour"
                }
                button {
                    class: "secondary-btn",
                    onclick: move |_| state.write().add_cam_operation(CamOpKind::AdaptivePocket),
                    "+ Pocket"
                }
                button {
                    class: "secondary-btn",
                    onclick: move |_| state.write().add_cam_operation(CamOpKind::Drill),
                    "+ Drill"
                }
                button {
                    class: "secondary-btn",
                    onclick: move |_| state.write().add_cam_operation(CamOpKind::ParallelFinish),
                    "+ Finish"
                }
            }

            div { class: "checkbox-group",
                for (idx, op) in cam.operations.iter().enumerate() {
                    div {
                        key: "cam-op-{op.id}",
                        style: "display: flex; flex-direction: row; align-items: center; justify-content: space-between; gap: 4px;",
                        button {
                            class: "checkbox-row",
                            onclick: move |_| {
                                let mut app = state.write();
                                if let Some(entry) = app.cam.operations.get_mut(idx) {
                                    entry.enabled = !entry.enabled;
                                }
                                app.cam.selected_op_idx = idx;
                            },
                            span {
                                class: if op.enabled { "checkbox-box checked" } else { "checkbox-box" },
                                if op.enabled { "✓" }
                            }
                            span {
                                class: "checkbox-label",
                                "{op.name} (T{op.tool_id})"
                            }
                        }
                        button {
                            class: if sel_idx == idx { "seg-btn active" } else { "seg-btn" },
                            onclick: move |_| state.write().cam.selected_op_idx = idx,
                            "Edit"
                        }
                    }
                }
            }
        }

        if let Some(op) = selected_op {
            div { class: "inspector-flat-section",
                {flat_section_head(&op.name)}
                div { class: "inspector-flat-row field-row",
                    span { class: "field-label", "Tool" }
                    PopoverSelect {
                        id: "cam.op_tool".to_owned(),
                        label: String::new(),
                        options: tool_options,
                        selected: op.tool_id.to_string(),
                        compact: true,
                        preferred_width: Some(140.0),
                        on_select: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(
                                &raw,
                                Some(Dimension::DIMENSIONLESS),
                                Unit::Dimensionless,
                            ) {
                                let tid = v.round().max(1.0) as u32;
                                if let Some(entry) = app.cam.operations.get_mut(sel_idx) {
                                    entry.tool_id = tid;
                                }
                            }
                        },
                    }
                }
                if matches!(op.kind, CamOpKind::Contour2d | CamOpKind::AdaptivePocket) {
                    UnitExprInput {
                        id: Some("cam.op_stepdown".to_owned()),
                        label: "Stepdown".to_owned(),
                        value: format!("{:.2}", op.stepdown_mm),
                        unit: "mm".to_owned(),
                        wrapper_class: row_cls.clone(),
                        on_commit: move |raw: String| {
                            let mut app = state.write();
                            match app.eval_inline_length_mm(&raw) {
                                Ok(v) if v > 0.05 => {
                                    if let Some(entry) = app.cam.operations.get_mut(sel_idx) {
                                        entry.stepdown_mm = v;
                                    }
                                }
                                Ok(_) => app.toast = Some((true, "Stepdown must be > 0.05 mm".to_owned())),
                                Err(err) => app.toast = Some((true, format!("{err}"))),
                            }
                        },
                    }
                }
                if matches!(op.kind, CamOpKind::AdaptivePocket | CamOpKind::ParallelFinish) {
                    UnitExprInput {
                        id: Some("cam.op_stepover".to_owned()),
                        label: "Stepover".to_owned(),
                        value: format!("{:.2}", op.stepover_mm),
                        unit: "mm".to_owned(),
                        wrapper_class: row_cls.clone(),
                        on_commit: move |raw: String| {
                            let mut app = state.write();
                            match app.eval_inline_length_mm(&raw) {
                                Ok(v) if v > 0.05 => {
                                    if let Some(entry) = app.cam.operations.get_mut(sel_idx) {
                                        entry.stepover_mm = v;
                                    }
                                }
                                Ok(_) => app.toast = Some((true, "Stepover must be > 0.05 mm".to_owned())),
                                Err(err) => app.toast = Some((true, format!("{err}"))),
                            }
                        },
                    }
                }
                if op.kind == CamOpKind::Contour2d {
                    div { class: "segmented-control",
                        for (lbl, side) in [("Outer", ContourSide::Outer), ("Inner", ContourSide::Inner)] {
                            button {
                                key: "cam-side-{lbl}",
                                class: if op.contour_side == side { "seg-btn active" } else { "seg-btn" },
                                onclick: move |_| {
                                    if let Some(entry) = state.write().cam.operations.get_mut(sel_idx) {
                                        entry.contour_side = side;
                                    }
                                },
                                "{lbl}"
                            }
                        }
                    }
                }
                if op.kind == CamOpKind::ParallelFinish {
                    UnitExprInput {
                        id: Some("cam.op_scan_angle".to_owned()),
                        label: "Scan Angle".to_owned(),
                        value: format!("{:.1}", op.scan_angle_deg),
                        unit: "deg".to_owned(),
                        wrapper_class: row_cls.clone(),
                        on_commit: move |raw: String| {
                            let mut app = state.write();
                            let normalized = raw.trim().replace('°', " deg");
                            match app.eval_inline_expr(&normalized, Some(Dimension::ANGLE), Unit::Deg) {
                                Ok(v) => {
                                    if let Some(entry) = app.cam.operations.get_mut(sel_idx) {
                                        entry.scan_angle_deg = v;
                                    }
                                }
                                Err(err) => app.toast = Some((true, format!("{err}"))),
                            }
                        },
                    }
                }
                UnitExprInput {
                    id: Some("cam.op_allowance".to_owned()),
                    label: "Allowance".to_owned(),
                    value: format!("{:.2}", op.stock_to_leave_mm),
                    unit: "mm".to_owned(),
                    wrapper_class: row_cls,
                    on_commit: move |raw: String| {
                        let mut app = state.write();
                        match app.eval_inline_length_mm(&raw) {
                            Ok(v) if v >= 0.0 => {
                                if let Some(entry) = app.cam.operations.get_mut(sel_idx) {
                                    entry.stock_to_leave_mm = v;
                                }
                            }
                            Ok(_) => app.toast = Some((true, "Allowance must be >= 0".to_owned())),
                            Err(err) => app.toast = Some((true, format!("{err}"))),
                        }
                    },
                }
            }
        }

        div { class: "inspector-flat-section",
            {flat_section_head("Simulation & Toolpath")}
            div { class: "checkbox-group",
                button {
                    class: "checkbox-row",
                    onclick: move |_| {
                        let mut app = state.write();
                        let next = !app.cam.show_backplot;
                        let _ = app.dispatch_human_action(&StudioAction::CamToggleOverlay {
                            backplot: Some(next),
                            stock: None,
                        });
                        sync_bridge(&bridge.read(), &app);
                    },
                    span {
                        class: if cam.show_backplot { "checkbox-box checked" } else { "checkbox-box" },
                        if cam.show_backplot { "✓" }
                    }
                    span { class: "checkbox-label", "3D Toolpath Backplot" }
                }
                button {
                    class: "checkbox-row",
                    onclick: move |_| {
                        let mut app = state.write();
                        let next = !app.cam.show_dexel_preview;
                        let _ = app.dispatch_human_action(&StudioAction::CamToggleOverlay {
                            backplot: None,
                            stock: Some(next),
                        });
                        sync_bridge(&bridge.read(), &app);
                    },
                    span {
                        class: if cam.show_dexel_preview { "checkbox-box checked" } else { "checkbox-box" },
                        if cam.show_dexel_preview { "✓" }
                    }
                    span { class: "checkbox-label", "Dexel Stock Preview" }
                }
            }
            div { style: "display: flex; flex-direction: row; justify-content: flex-end; gap: 6px; margin-top: 6px;",
                button {
                    id: "cam.simulate",
                    class: "secondary-btn",
                    onclick: move |_| {
                        let mut app = state.write();
                        if let Err(err) = app.dispatch_human_action(&StudioAction::CamSimulateStock) {
                            app.cam.error = Some(format!("{err}"));
                            app.toast = Some((true, format!("{err}")));
                        }
                        sync_bridge(&bridge.read(), &app);
                    },
                    "Simulate"
                }
            }
            if let Some(ref prog) = cam.program {
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Operations" }
                    span { class: "field-value mono", "{prog.operations.len()}" }
                }
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Moves" }
                    span { class: "field-value mono", "{prog.total_move_count()}" }
                }
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Length" }
                    span { class: "field-value mono", "{cam.toolpath_length_mm:.1} mm" }
                }
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Cycle Time" }
                    span { class: "field-value mono", "{cam.cycle_time_min:.2} min" }
                }
            }
        }
    }
}

const CAM_POST_VERIFY_GATE_MSG: &str = "Run Simulate & Verify (0 gouges) before posting G-Code";

fn is_cam_verified_for_post(cam: &CamWorkbenchState) -> bool {
    cam.dexel_grid.is_some()
        && cam.gouge_report.as_ref().is_some_and(|g| g.passed)
        && cam.collision_report.as_ref().is_none_or(|c| c.passed)
}

fn post_tab(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    cam: &CamWorkbenchState,
) -> Element {
    let post_verified = is_cam_verified_for_post(cam);
    let dialect_options: Vec<SelectOption> = POST_DIALECTS
        .iter()
        .map(|(slug, d)| SelectOption::new(*slug, post_dialect_label(*d)))
        .collect();
    let selected_slug = POST_DIALECTS
        .iter()
        .find(|(_, d)| *d == cam.dialect)
        .map_or("fanuc", |(slug, _)| *slug)
        .to_owned();

    let preview_lines: String = cam
        .gcode_text
        .lines()
        .take(40)
        .collect::<Vec<_>>()
        .join("\n");

    rsx! {
        div { class: "inspector-flat-section",
            {flat_section_head("G-Code Post-Processor")}
            div { class: "inspector-flat-row field-row",
                span { class: "field-label", "Dialect" }
                PopoverSelect {
                    id: "cam.dialect".to_owned(),
                    label: String::new(),
                    options: dialect_options,
                    selected: selected_slug,
                    compact: true,
                    preferred_width: Some(150.0),
                    on_select: move |slug: String| {
                        let mut app = state.write();
                        if let Err(err) = app.dispatch_human_action(&StudioAction::CamSetDialect { dialect: slug }) {
                            app.cam.error = Some(format!("{err}"));
                            app.toast = Some((true, format!("{err}")));
                        }
                        sync_bridge(&bridge.read(), &app);
                    },
                }
            }
            div { style: "display: flex; flex-direction: row; justify-content: flex-end; gap: 6px; margin-top: 6px;",
                button {
                    class: "secondary-btn",
                    onclick: move |_| {
                        let mut app = state.write();
                        if let Err(err) = app.dispatch_human_action(&StudioAction::CamSimulateStock) {
                            app.cam.error = Some(format!("{err}"));
                            app.toast = Some((true, format!("{err}")));
                        }
                        sync_bridge(&bridge.read(), &app);
                    },
                    "Verify"
                }
                button {
                    class: "primary-btn",
                    disabled: !post_verified,
                    title: if post_verified {
                        "Post-process verified toolpath to G-Code"
                    } else {
                        CAM_POST_VERIFY_GATE_MSG
                    },
                    onclick: move |_| {
                        let mut app = state.write();
                        if !is_cam_verified_for_post(&app.cam) {
                            app.toast = Some((true, CAM_POST_VERIFY_GATE_MSG.to_owned()));
                            return;
                        }
                        let slug = POST_DIALECTS
                            .iter()
                            .find(|(_, d)| *d == app.cam.dialect)
                            .map_or("fanuc", |(s, _)| *s)
                            .to_owned();
                        if let Err(err) = app.dispatch_human_action(&StudioAction::CamSetDialect { dialect: slug }) {
                            app.cam.error = Some(format!("{err}"));
                            app.toast = Some((true, format!("{err}")));
                        }
                        sync_bridge(&bridge.read(), &app);
                    },
                    "Post G-Code"
                }
            }
            if !post_verified {
                div {
                    style: "font-size: 11px; color: var(--text-muted); margin-top: 6px;",
                    "{CAM_POST_VERIFY_GATE_MSG}"
                }
            }
        }

        if let Some(ref gouge) = cam.gouge_report {
            div { class: "inspector-flat-section",
                {flat_section_head("Verification")}
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Gouge Check" }
                    span {
                        class: "field-value mono",
                        if gouge.passed { "PASS" } else { "GOUGE" }
                    }
                }
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Max Gouge" }
                    span { class: "field-value mono", "{gouge.max_gouge_mm:.3} mm" }
                }
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Removed Vol" }
                    span { class: "field-value mono", "{gouge.removed_volume_mm3:.1} mm³" }
                }
                if let Some(ref coll) = cam.collision_report {
                    {
                        let coll_label = if coll.passed {
                            format!("PASS ({:.2} mm)", coll.min_clearance_mm)
                        } else {
                            format!(
                                "{} hits",
                                coll.holder_collision_count
                                    + coll.shank_collision_count
                                    + coll.rapid_collision_count
                            )
                        };
                        rsx! {
                            div { class: "inspector-flat-row readout-row",
                                span { class: "field-label", "Holder / Rapid" }
                                span { class: "field-value mono", "{coll_label}" }
                            }
                        }
                    }
                }
            }
        }

        if let Some(ref summary) = cam.gcode_summary {
            div { class: "inspector-flat-section",
                {flat_section_head("G-Code Output")}
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "G-Code Lines" }
                    span { class: "field-value mono", "{summary.line_count}" }
                }
                if let Some(ref lint) = cam.gcode_lint {
                    div { class: "inspector-flat-row readout-row",
                        span { class: "field-label", "Safety Lint" }
                        span {
                            class: "field-value mono",
                            if lint.passed { "PASS" } else { "WARN" }
                        }
                    }
                }
                pre {
                    class: "mono",
                    style: "max-height: 180px; overflow-y: auto; font-size: 10px; line-height: 1.35; white-space: pre-wrap; margin-top: 6px;",
                    "{preview_lines}"
                }
            }
        }
    }
}
