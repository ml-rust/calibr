//! Inspector panel component for Motion / MBD Workbench (`InspectorPanel::MotionSetup`):
//! Joints & Drivers, Solver Setup (`UnitExprInput`), and Playback Timeline (`NumericSlider` + Play/Pause/Reset).

use calibr::model::{BodyId, Dimension, Unit};
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::root::{
    LOWER_PANEL_TAB_TIMELINE, LowerPanelOpenSignal, active_background_job_key,
};
use crate::components::widgets::{NumericSlider, PopoverSelect, SelectOption, UnitExprInput};
use crate::motion::{MotionJointKind, MotionWorkbenchState};
use crate::state::{StudioState, clean_body_display_label};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

fn flat_section_head(title: &str) -> Element {
    rsx! {
        div {
            class: "inspector-flat-section-head",
            style: "display: flex; align-items: center; gap: 6px; font-size: 1.2rem; font-weight: 600; color: var(--text-primary);",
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

const AXIS_PRESETS: [(&str, &str, [f64; 3]); 3] = [
    ("motion.axis.x", "+X", [1.0, 0.0, 0.0]),
    ("motion.axis.y", "+Y", [0.0, 1.0, 0.0]),
    ("motion.axis.z", "+Z", [0.0, 0.0, 1.0]),
];

/// Renders the `InspectorPanel::MotionSetup` body inside the right docked inspector.
#[component]
pub fn MotionPanel() -> Element {
    let state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let lower_panel = try_consume_context::<LowerPanelOpenSignal>();

    let (motion, body_list, active_job_key) = {
        let app = state.read();
        let bodies: Vec<(u64, String)> = app
            .scene
            .bodies
            .iter()
            .map(|(bid, b)| (bid.0, b.name.clone()))
            .collect();
        (app.motion.clone(), bodies, active_background_job_key(&app))
    };

    rsx! {
        div { class: "motion-inspector-stack",
            {joints_and_drivers_card(state, &motion, &body_list)}
            {fixed_bodies_card(state, bridge, &motion, &body_list)}
            {solver_setup_card(state, &motion)}
            {playback_timeline_card(state, bridge, lower_panel, active_job_key, &motion)}

            if let Some(ref status) = motion.status {
                div {
                    id: "motion.status",
                    class: "inspector-flat-section",
                    div {
                        class: "field-label mono",
                        style: "font-size: 1.1rem; line-height: 14px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;",
                        title: "{status}",
                        "{status}"
                    }
                }
            }
            if let Some(ref err) = motion.error {
                div { class: "inspector-flat-section",
                    div { class: "error-box",
                        div { class: "error-detail", "{err}" }
                    }
                }
            }
        }
    }
}

fn joints_and_drivers_card(
    mut state: Signal<StudioState>,
    motion: &MotionWorkbenchState,
    body_list: &[(u64, String)],
) -> Element {
    let first_child_id = body_list
        .iter()
        .find(|(id, _)| !motion.fixed_bodies.contains(&BodyId(*id)))
        .or_else(|| body_list.first())
        .map(|(id, _)| *id);
    let sel_idx = motion
        .selected_joint_idx
        .min(motion.joints.len().saturating_sub(1));
    let selected_joint = motion.joints.get(sel_idx).cloned();

    let mut parent_options =
        vec![SelectOption::new("ground", "Ground").with_semantic_id("motion.joint_parent.ground")];
    for (id, name) in body_list {
        let display_name = clean_body_display_label(name);
        parent_options.push(
            SelectOption::new(id.to_string(), format!("{display_name} (#{id})"))
                .with_semantic_id(format!("motion.joint_parent.{id}")),
        );
    }
    let child_options: Vec<SelectOption> = body_list
        .iter()
        .map(|(id, name)| {
            let display_name = clean_body_display_label(name);
            SelectOption::new(id.to_string(), format!("{display_name} (#{id})"))
                .with_semantic_id(format!("motion.joint_child.{id}"))
        })
        .collect();

    let row_cls = flat_row_class();

    rsx! {
        div { class: "inspector-flat-section", style: "border-top: none;",
            div {
                style: "display: flex; flex-direction: row; align-items: center; justify-content: space-between; margin-bottom: 2px;",
                div {
                    class: "inspector-flat-section-head",
                    style: "display: flex; align-items: center; gap: 6px; font-size: 1.2rem; font-weight: 600; color: var(--text-primary);",
                    span {
                        style: "display: inline-flex; align-items: center; color: var(--text-muted);",
                        CadIconSvg { icon: CadIcon::ChevronDown, size: 14 }
                    }
                    span { "Joints & Drivers ({motion.joints.len()})" }
                }
                button {
                    class: "secondary-btn",
                    onclick: move |_| state.write().sync_motion_from_assembly(true),
                    "Sync Mates"
                }
            }
            div { style: "display: flex; flex-direction: row; flex-wrap: wrap; gap: 4px; margin-bottom: 2px;",
                for (btn_id, lbl, kind_slug) in [
                    ("motion.add_revolute", "+ Revolute", "revolute"),
                    ("motion.add_slider", "+ Slider", "slider"),
                    ("motion.add_spring", "+ Spring", "spring_damper"),
                ] {
                    button {
                        id: "{btn_id}",
                        key: "motion-add-{kind_slug}",
                        class: "secondary-btn",
                        disabled: first_child_id.is_none(),
                        onclick: move |_| {
                            let Some(cid) = first_child_id else {
                                return;
                            };
                            let mut app = state.write();
                            if let Err(err) = app.dispatch_human_action(&StudioAction::MotionAddJoint {
                                name: None,
                                kind: kind_slug.to_owned(),
                                parent_body: None,
                                child_body: cid,
                                axis: Some([0.0, 0.0, 1.0]),
                                torque_nm: Some(2.0),
                                force_n: Some(25.0),
                                stiffness_n_per_m: Some(500.0),
                            }) {
                                app.motion.error = Some(format!("{err}"));
                                app.toast = Some((true, format!("{err}")));
                            }
                        },
                        "{lbl}"
                    }
                }
            }

            if motion.joints.is_empty() {
                div { class: "field-label", "No joints configured (free-fall dynamics)." }
            } else {
                div { class: "checkbox-group",
                    for (idx, j) in motion.joints.iter().enumerate() {
                        div {
                            key: "motion-joint-{j.id}",
                            style: "display: flex; flex-direction: row; align-items: center; justify-content: space-between; gap: 4px;",
                            button {
                                class: "checkbox-row",
                                onclick: move |_| {
                                    let mut app = state.write();
                                    if let Some(entry) = app.motion.joints.get_mut(idx) {
                                        entry.enabled = !entry.enabled;
                                    }
                                    app.motion.selected_joint_idx = idx;
                                },
                                span {
                                    class: if j.enabled { "checkbox-box checked" } else { "checkbox-box" },
                                    if j.enabled { "✓" }
                                }
                                span { class: "checkbox-label", "{j.name}" }
                            }
                            button {
                                class: if sel_idx == idx { "seg-btn active" } else { "seg-btn" },
                                onclick: move |_| state.write().motion.selected_joint_idx = idx,
                                "Edit"
                            }
                        }
                    }
                }
            }
        }

        if let Some(joint) = selected_joint {
            div { class: "inspector-flat-section",
                {flat_section_head(&format!("{} ({})", joint.name, joint.kind.label()))}
                div { class: "inspector-flat-row field-row",
                    span { class: "field-label", "Parent" }
                    PopoverSelect {
                        id: "motion.joint_parent".to_owned(),
                        label: String::new(),
                        options: parent_options,
                        selected: joint
                            .parent_body
                            .map_or_else(|| "ground".to_owned(), |b| b.0.to_string()),
                        compact: true,
                        preferred_width: Some(150.0),
                        on_select: move |raw: String| {
                            let mut app = state.write();
                            if raw == "ground" {
                                app.retarget_motion_joint_parent(sel_idx, None);
                            } else if let Ok(v) = app.eval_inline_expr(
                                &raw,
                                Some(Dimension::DIMENSIONLESS),
                                Unit::Dimensionless,
                            ) {
                                let bid = BodyId(v.round().max(1.0) as u64);
                                app.retarget_motion_joint_parent(sel_idx, Some(bid));
                            }
                        },
                    }
                }
                if !child_options.is_empty() {
                    div { class: "inspector-flat-row field-row",
                        span { class: "field-label", "Child" }
                        PopoverSelect {
                            id: "motion.joint_child".to_owned(),
                            label: String::new(),
                            options: child_options,
                            selected: joint.child_body.0.to_string(),
                            compact: true,
                            preferred_width: Some(150.0),
                            on_select: move |raw: String| {
                                let mut app = state.write();
                                if let Ok(v) = app.eval_inline_expr(
                                    &raw,
                                    Some(Dimension::DIMENSIONLESS),
                                    Unit::Dimensionless,
                                ) {
                                    let bid = BodyId(v.round().max(1.0) as u64);
                                    app.retarget_motion_joint_child(sel_idx, bid);
                                }
                            },
                        }
                    }
                }
                div { class: "inspector-flat-row field-row",
                    span { class: "field-label", "Axis" }
                    div { class: "segmented-control",
                        for (axis_id, lbl, ax) in AXIS_PRESETS {
                            button {
                                id: "{axis_id}",
                                key: "motion-axis-{lbl}",
                                class: if (joint.axis[0] - ax[0]).abs() < 0.05
                                    && (joint.axis[1] - ax[1]).abs() < 0.05
                                    && (joint.axis[2] - ax[2]).abs() < 0.05
                                {
                                    "seg-btn active"
                                } else {
                                    "seg-btn"
                                },
                                onclick: move |_| {
                                    if let Some(j) = state.write().motion.joints.get_mut(sel_idx) {
                                        j.axis = ax;
                                    }
                                },
                                "{lbl}"
                            }
                        }
                    }
                }
                match joint.kind {
                    MotionJointKind::RevoluteMotor => rsx! {
                        UnitExprInput {
                            id: Some("motion.joint_force".to_owned()),
                            label: "Torque".to_owned(),
                            value: format!("{:.2}", joint.motor_torque_nm),
                            unit: "N·m".to_owned(),
                            wrapper_class: row_cls.clone(),
                            on_commit: move |raw: String| {
                                let mut app = state.write();
                                match app.eval_inline_expr(
                                    &raw,
                                    Some(Dimension::DIMENSIONLESS),
                                    Unit::Dimensionless,
                                ) {
                                    Ok(v) => {
                                        if let Some(j) = app.motion.joints.get_mut(sel_idx) {
                                            j.motor_torque_nm = v;
                                        }
                                    }
                                    Err(err) => app.toast = Some((true, format!("{err}"))),
                                }
                            },
                        }
                    },
                    MotionJointKind::SliderForce => rsx! {
                        UnitExprInput {
                            id: Some("motion.joint_force".to_owned()),
                            label: "Force".to_owned(),
                            value: format!("{:.3}", joint.force_n),
                            unit: "N".to_owned(),
                            wrapper_class: row_cls.clone(),
                            on_commit: move |raw: String| {
                                let mut app = state.write();
                                match app.eval_inline_expr(
                                    &raw,
                                    Some(Dimension::DIMENSIONLESS),
                                    Unit::Dimensionless,
                                ) {
                                    Ok(v) => {
                                        if let Some(j) = app.motion.joints.get_mut(sel_idx) {
                                            j.force_n = v;
                                        }
                                    }
                                    Err(err) => app.toast = Some((true, format!("{err}"))),
                                }
                            },
                        }
                    },
                    MotionJointKind::SpringDamper => rsx! {
                        UnitExprInput {
                            id: Some("motion.stiffness".to_owned()),
                            label: "Stiffness".to_owned(),
                            value: format!("{:.1}", joint.stiffness_n_per_m),
                            unit: "N/m".to_owned(),
                            wrapper_class: row_cls.clone(),
                            on_commit: move |raw: String| {
                                let mut app = state.write();
                                match app.eval_inline_expr(
                                    &raw,
                                    Some(Dimension::DIMENSIONLESS),
                                    Unit::Dimensionless,
                                ) {
                                    Ok(v) if v >= 0.0 => {
                                        if let Some(j) = app.motion.joints.get_mut(sel_idx) {
                                            j.stiffness_n_per_m = v;
                                        }
                                    }
                                    Ok(_) => app.toast = Some((true, "Stiffness must be >= 0".to_owned())),
                                    Err(err) => app.toast = Some((true, format!("{err}"))),
                                }
                            },
                        }
                    },
                }
                UnitExprInput {
                    id: Some("motion.damping".to_owned()),
                    label: "Damping".to_owned(),
                    value: format!("{:.3}", joint.damping),
                    unit: String::new(),
                    wrapper_class: row_cls,
                    on_commit: move |raw: String| {
                        let mut app = state.write();
                        match app.eval_inline_expr(
                            &raw,
                            Some(Dimension::DIMENSIONLESS),
                            Unit::Dimensionless,
                        ) {
                            Ok(v) if v >= 0.0 => {
                                if let Some(j) = app.motion.joints.get_mut(sel_idx) {
                                    j.damping = v;
                                }
                            }
                            Ok(_) => app.toast = Some((true, "Damping must be >= 0".to_owned())),
                            Err(err) => app.toast = Some((true, format!("{err}"))),
                        }
                    },
                }
            }
        }
    }
}

fn fixed_bodies_card(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    motion: &MotionWorkbenchState,
    body_list: &[(u64, String)],
) -> Element {
    rsx! {
        div { class: "inspector-flat-section",
            {flat_section_head(&format!("Ground / Fixed Bodies ({})", motion.fixed_bodies.len()))}
            if body_list.is_empty() {
                div { class: "field-label", "No rigid bodies available." }
            } else {
                div { class: "motion-fixed-grid",
                    {
                        let mut name_counts = std::collections::BTreeMap::<&str, usize>::new();
                        for (_, name) in body_list {
                            *name_counts
                                .entry(clean_body_display_label(name))
                                .or_insert(0) += 1;
                        }
                        rsx! {
                            for (bid, name) in body_list {
                                {
                                    let id = *bid;
                                    let display_name = clean_body_display_label(name);
                                    let duplicate = name_counts.get(display_name).copied().unwrap_or(0) > 1;
                                    let row_label = if duplicate {
                                        format!("{display_name} (#{id})")
                                    } else {
                                        display_name.to_owned()
                                    };
                                    let row_title = format!("{display_name} (#{id})");
                                    let is_fixed = motion.fixed_bodies.contains(&BodyId(id));
                                    let check_id = format!("motion.fixed.{id}");
                                    rsx! {
                                        button {
                                            key: "motion-fixed-{id}",
                                            id: "{check_id}",
                                            class: "checkbox-row",
                                            title: "{row_title}",
                                            onclick: move |_| {
                                                let mut app = state.write();
                                                let _ = app.dispatch_human_action(&StudioAction::MotionSetBodyFixed {
                                                    body_id: id,
                                                    fixed: !is_fixed,
                                                });
                                                sync_bridge(&bridge.read(), &app);
                                            },
                                            span {
                                                class: if is_fixed { "checkbox-box checked" } else { "checkbox-box" },
                                                if is_fixed { "✓" }
                                            }
                                            span { class: "checkbox-label", "{row_label}" }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn solver_setup_card(mut state: Signal<StudioState>, motion: &MotionWorkbenchState) -> Element {
    let row_cls = flat_row_class();
    rsx! {
        div { class: "inspector-flat-section",
            {flat_section_head("Solver Setup")}
            UnitExprInput {
                id: Some("motion.duration".to_owned()),
                label: "Duration".to_owned(),
                value: format!("{:.2}", motion.duration_s),
                unit: "s".to_owned(),
                wrapper_class: row_cls.clone(),
                on_commit: move |raw: String| {
                    let mut app = state.write();
                    match app.eval_inline_expr(
                        &raw,
                        Some(Dimension::DIMENSIONLESS),
                        Unit::Dimensionless,
                    ) {
                        Ok(v) if v > 0.0 && v <= 60.0 => app.motion.duration_s = v,
                        Ok(_) => app.toast = Some((true, "Duration must be in (0, 60] s".to_owned())),
                        Err(err) => app.toast = Some((true, format!("{err}"))),
                    }
                },
            }
            UnitExprInput {
                id: Some("motion.timestep".to_owned()),
                label: "Time Step".to_owned(),
                value: format!("{:.3}", motion.time_step_s),
                unit: "s".to_owned(),
                wrapper_class: row_cls.clone(),
                on_commit: move |raw: String| {
                    let mut app = state.write();
                    match app.eval_inline_expr(
                        &raw,
                        Some(Dimension::DIMENSIONLESS),
                        Unit::Dimensionless,
                    ) {
                        Ok(v) if v > 0.0 && v <= 1.0 => app.motion.time_step_s = v,
                        Ok(_) => app.toast = Some((true, "Time step must be in (0, 1] s".to_owned())),
                        Err(err) => app.toast = Some((true, format!("{err}"))),
                    }
                },
            }
            UnitExprInput {
                id: Some("motion.gravity".to_owned()),
                label: "Gravity Z".to_owned(),
                value: format!("{:.3}", motion.gravity_m_s2),
                unit: "m/s²".to_owned(),
                wrapper_class: row_cls,
                on_commit: move |raw: String| {
                    let mut app = state.write();
                    match app.eval_inline_expr(
                        &raw,
                        Some(Dimension::DIMENSIONLESS),
                        Unit::Dimensionless,
                    ) {
                        Ok(v) => app.motion.gravity_m_s2 = v,
                        Err(err) => app.toast = Some((true, format!("{err}"))),
                    }
                },
            }
        }
    }
}

fn playback_timeline_header(
    lower_panel: Option<LowerPanelOpenSignal>,
    active_job_key: Option<u64>,
    timeline_docked: bool,
) -> Element {
    rsx! {
        div {
            style: "display: flex; flex-direction: row; align-items: center; justify-content: space-between; margin-bottom: 2px;",
            div {
                class: "inspector-flat-section-head",
                style: "display: flex; align-items: center; gap: 6px; font-size: 1.2rem; font-weight: 600; color: var(--text-primary);",
                span {
                    style: "display: inline-flex; align-items: center; color: var(--text-muted);",
                    CadIconSvg { icon: CadIcon::ChevronDown, size: 14 }
                }
                span { "Playback Timeline" }
            }
            button {
                id: "motion.open_timeline",
                class: "secondary-btn",
                title: if timeline_docked {
                    "Hide playback timeline in Lower Panel"
                } else {
                    "Dock playback timeline in Lower Panel"
                },
                onclick: move |_| {
                    if let Some(mut lp) = lower_panel {
                        if timeline_docked {
                            lp.open.set(false);
                            lp.dismissed_job.set(active_job_key);
                        } else {
                            lp.open_tab(LOWER_PANEL_TAB_TIMELINE);
                        }
                    }
                },
                if timeline_docked { "Hide Timeline" } else { "Open Timeline" }
            }
        }
    }
}

fn playback_timeline_card(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    lower_panel: Option<LowerPanelOpenSignal>,
    active_job_key: Option<u64>,
    motion: &MotionWorkbenchState,
) -> Element {
    let timeline_docked = lower_panel.is_some_and(|lp| {
        lp.is_visible(active_job_key) && *lp.tab.read() == LOWER_PANEL_TAB_TIMELINE
    });
    let Some(ref res) = motion.result else {
        return rsx! {
            div { class: "inspector-flat-section",
                {playback_timeline_header(lower_panel, active_job_key, timeline_docked)}
                div { class: "field-label", "Click Run Motion to record trajectory." }
            }
        };
    };

    let max_step = res.steps.len().saturating_sub(1);
    let cur_step = motion.playback_step.min(max_step);
    let frame = res.steps.get(cur_step);

    rsx! {
        div { class: "inspector-flat-section",
            {playback_timeline_header(lower_panel, active_job_key, timeline_docked)}
            if !timeline_docked {
                NumericSlider {
                    id: "motion.timeline".to_owned(),
                    label: "Step".to_owned(),
                    value: cur_step as f64,
                    min: 0.0,
                    max: max_step.max(1) as f64,
                    step: 1.0,
                    unit: "",
                    disabled: max_step == 0,
                    on_preview: move |v: f64| {
                        if v.is_finite() {
                            let mut app = state.write();
                            app.motion.playing = false;
                            let _ = app.scrub_motion_step(v.round().max(0.0) as usize);
                            sync_bridge(&bridge.read(), &app);
                        }
                    },
                    on_commit: move |v: f64| {
                        if v.is_finite() {
                            let mut app = state.write();
                            let _ = app.dispatch_human_action(&StudioAction::MotionScrub {
                                step: v.round().max(0.0) as usize,
                            });
                            sync_bridge(&bridge.read(), &app);
                        }
                    },
                }
                div { style: "display: flex; flex-direction: row; justify-content: flex-end; gap: 6px; margin-top: 4px;",
                    button {
                        id: "motion.reset",
                        class: "secondary-btn",
                        onclick: move |_| {
                            let mut app = state.write();
                            let _ = app.dispatch_human_action(&StudioAction::MotionReset);
                            sync_bridge(&bridge.read(), &app);
                        },
                        "Reset"
                    }
                    button {
                        id: "motion.play",
                        class: "primary-btn",
                        onclick: move |_| {
                            let mut app = state.write();
                            let _ = app.dispatch_human_action(&StudioAction::MotionTogglePlay);
                            sync_bridge(&bridge.read(), &app);
                        },
                        if motion.playing { "Pause" } else { "Play" }
                    }
                }
            }
            if let Some(step_frame) = frame {
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Time" }
                    span { class: "field-value mono", "{step_frame.time_s:.3} s" }
                }
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Kinetic E" }
                    span { class: "field-value mono", "{step_frame.kinetic_energy_j:.4} J" }
                }
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Potential E" }
                    span { class: "field-value mono", "{step_frame.potential_energy_j:.4} J" }
                }
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Max Drift" }
                    span { class: "field-value mono", "{res.max_energy_drift_j:.3e} J" }
                }
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Constraint Err" }
                    span { class: "field-value mono", "{res.max_constraint_violation:.3e}" }
                }
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Reactions" }
                    span { class: "field-value mono", "{step_frame.joint_reactions.len()}" }
                }
            }
        }
    }
}
