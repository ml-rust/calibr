//! Dedicated left browser panels for Manufacturing, Drawing, Inspect, Motion, and Render.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use calibr::cam::ToolKind;
use calibr::model::BodyId;
use calibr::view::{HdriEnvironment, SectionPlane, format_distance};
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::cam::{CamOpKind, post_dialect_label, work_offset_label};
use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::root::LiveMountedNodes;
use crate::components::widgets::{OverlayPortalState, PopoverRegistry, SelectOption};
use crate::render_studio::RenderQualityPreset;
use crate::state::{InspectorPanel, StudioState, clean_body_display_label};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

use super::{
    AnchorMap, close_sidebar_popovers, is_popover_open, matches_filter, open_sidebar_popover,
    register_mounted_node_opt, register_sidebar_popover, render_browser_filter_bar,
};

#[derive(Clone)]
struct BrowserCtx {
    state: Signal<StudioState>,
    bridge: Option<CopyValue<SharedViewportBridge>>,
    mounted_nodes: Option<LiveMountedNodes>,
    portal: Option<Signal<OverlayPortalState>>,
    popover_registry: Option<PopoverRegistry>,
    anchors: AnchorMap,
}

impl BrowserCtx {
    fn consume() -> Self {
        Self {
            state: use_context::<Signal<StudioState>>(),
            bridge: try_consume_context::<CopyValue<SharedViewportBridge>>(),
            mounted_nodes: try_consume_context::<LiveMountedNodes>(),
            portal: try_consume_context::<Signal<OverlayPortalState>>(),
            popover_registry: try_consume_context::<PopoverRegistry>(),
            anchors: use_hook(|| Rc::new(RefCell::new(BTreeMap::<String, Rc<MountedData>>::new()))),
        }
    }

    fn register_mount(&self, id: &str, data: Rc<MountedData>) {
        self.anchors
            .borrow_mut()
            .insert(id.to_owned(), data.clone());
        register_mounted_node_opt(self.mounted_nodes, self.state, id, data);
    }

    fn reg_menu(
        &mut self,
        open_id: &Option<String>,
        id: &str,
        options: &[SelectOption],
        width: f32,
        on_select: Callback<String>,
    ) -> bool {
        register_sidebar_popover(
            &mut self.popover_registry,
            id,
            options.to_vec(),
            width,
            on_select,
        );
        is_popover_open(self.portal, open_id, id)
    }

    fn open_popover(
        &self,
        id: &str,
        options: Vec<SelectOption>,
        width: f32,
        on_select: Callback<String>,
    ) {
        let handle = self.anchors.borrow().get(id).cloned();
        open_sidebar_popover(
            self.state,
            self.portal,
            id,
            handle,
            options,
            width,
            on_select,
        );
    }

    fn sync(&self, app: &StudioState) {
        if let Some(bridge) = self.bridge {
            sync_bridge(&bridge.read(), app);
        }
    }

    fn write_sync(&self, f: impl FnOnce(&mut StudioState)) {
        let mut state = self.state;
        let mut app = state.write();
        f(&mut app);
        self.sync(&app);
    }

    fn cb(&self, f: impl Fn(&mut StudioState) + 'static) -> Callback<MouseEvent> {
        let c = self.clone();
        Callback::new(move |_| c.write_sync(&f))
    }

    fn sel_cb<T: Clone + 'static>(
        &self,
        mut sig: Signal<Option<T>>,
        tag: Option<T>,
        open_sig: Option<Signal<bool>>,
        f: impl Fn(&mut StudioState) + 'static,
    ) -> Callback<MouseEvent> {
        let c = self.clone();
        Callback::new(move |_| {
            sig.set(tag.clone());
            if let Some(mut open) = open_sig {
                open.set(true);
            }
            c.write_sync(&f);
        })
    }
}

struct RowSpec<'a> {
    id: &'a str,
    depth: u8,
    icon: CadIcon,
    icon_size: u32,
    label: &'a str,
    title: Option<&'a str>,
    selected: bool,
    dimmed: bool,
    chevron: Option<(bool, Signal<bool>)>,
    hover_reveal: bool,
    actions: Option<Element>,
    on_click: Callback<MouseEvent>,
}

impl<'a> RowSpec<'a> {
    fn leaf(
        id: &'a str,
        depth: u8,
        icon: CadIcon,
        label: &'a str,
        on_click: Callback<MouseEvent>,
    ) -> Self {
        Self {
            id,
            depth,
            icon,
            icon_size: 16,
            label,
            title: None,
            selected: false,
            dimmed: false,
            chevron: None,
            hover_reveal: false,
            actions: None,
            on_click,
        }
    }

    fn branch(
        id: &'a str,
        depth: u8,
        icon: CadIcon,
        label: &'a str,
        chevron: (bool, Signal<bool>),
        on_click: Callback<MouseEvent>,
    ) -> Self {
        Self {
            chevron: Some(chevron),
            ..Self::leaf(id, depth, icon, label, on_click)
        }
    }

    fn icon_size(mut self, size: u32) -> Self {
        self.icon_size = size;
        self
    }
    fn title(mut self, title: &'a str) -> Self {
        self.title = Some(title);
        self
    }
    fn selected(mut self, selected: bool) -> Self {
        self.selected = selected;
        self
    }
    fn dimmed(mut self, dimmed: bool) -> Self {
        self.dimmed = dimmed;
        self
    }
    fn actions(mut self, hover_reveal: bool, actions: Element) -> Self {
        self.hover_reveal = hover_reveal;
        self.actions = Some(actions);
        self
    }
}

struct ShellSpec<'a> {
    id: &'static str,
    title: &'static str,
    more_id: &'static str,
    more_open: bool,
    more_opts: Vec<SelectOption>,
    more_select: Callback<String>,
    filter_id: &'static str,
    filter_clear_id: &'static str,
    filter_query: Signal<String>,
    is_empty: bool,
    empty_text: &'a str,
    body: Element,
    footer: Option<Element>,
}

fn opts(pairs: &[(&str, &str)]) -> Vec<SelectOption> {
    pairs
        .iter()
        .map(|&(v, l)| SelectOption::new(v, l))
        .collect()
}

fn dispatch_with_toast(app: &mut StudioState, action: &StudioAction) {
    if let Err(err) = app.dispatch_human_action(action) {
        app.toast = Some((true, err.to_string()));
    }
}

fn dispatch_drawing_generate(app: &mut StudioState) {
    let (include_section, include_dims, show_title_block) = app
        .paper_sheets
        .get(app.active_sheet_index)
        .map_or((false, true, true), |s| {
            (s.include_section, s.include_dims, s.show_title_block)
        });
    dispatch_with_toast(
        app,
        &StudioAction::DrawingGenerate {
            include_section,
            include_dims: Some(include_dims),
            show_title_block: Some(show_title_block),
            export_format: None,
            export_path: None,
        },
    );
}

fn collect_solid_bodies(app: &StudioState) -> Vec<(u64, String)> {
    let mut bodies: Vec<(u64, String)> = app
        .bodies
        .iter()
        .filter(|b| !b.is_open_surface && !app.hole_bodies.contains(&b.id))
        .map(|b| (b.id, b.label.clone()))
        .collect();
    if bodies.is_empty() {
        bodies = app
            .scene
            .bodies
            .iter()
            .map(|(bid, b)| (bid.0, b.name.clone()))
            .collect();
    }
    if bodies.is_empty() {
        bodies.push((1, "Body 1".to_owned()));
    }
    bodies
}

fn row_class(depth: u8, selected: bool, dimmed: bool) -> String {
    let mut cls = format!("browser-row browser-depth-{depth}");
    if selected {
        cls.push_str(" selected");
    }
    if dimmed {
        cls.push_str(" dimmed");
    }
    cls
}

const fn cam_tool_kind_label(kind: ToolKind) -> &'static str {
    match kind {
        ToolKind::FlatEndMill => "Flat Endmill",
        ToolKind::BallEndMill => "Ball Endmill",
        ToolKind::BullNoseEndMill => "Bull-Nose Endmill",
        ToolKind::TwistDrill => "Twist Drill",
        ToolKind::LatheTurningInsert => "Turning Insert",
    }
}

const fn hdri_env_label(env: HdriEnvironment) -> &'static str {
    match env {
        HdriEnvironment::StudioSoftbox => "Studio Softbox",
        HdriEnvironment::Warehouse => "Warehouse",
        HdriEnvironment::OvercastOutdoor => "Overcast Outdoor",
        HdriEnvironment::HighContrastLab => "High-Contrast Lab",
    }
}

fn normalize_drawing_view_label(raw: &str) -> String {
    match raw.trim().to_ascii_uppercase().as_str() {
        "FRONT" => "Front".to_owned(),
        "TOP" => "Top".to_owned(),
        "RIGHT" => "Right".to_owned(),
        "ISO" | "ISOMETRIC" => "Iso".to_owned(),
        _ => raw.to_owned(),
    }
}

fn select_scene_body_if_present(app: &mut StudioState, body_id: u64) {
    if app.scene.bodies.contains_key(&BodyId(body_id)) {
        let _ = app.select_body(body_id, false);
    }
}

fn add_next_section_plane(app: &mut StudioState) {
    if app.scene.section.planes.is_empty() {
        let _ = app.toggle_section_plane();
        return;
    }
    let (bmin, bmax) = app
        .scene
        .bounding_box()
        .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
    let mid = [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        0.5 * (bmin[2] + bmax[2]),
    ];
    let axes = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let normal = axes[app.scene.section.planes.len() % axes.len()];
    if let Ok(plane) = SectionPlane::new(mid, normal) {
        app.scene.section.planes.push(plane);
        app.bump_scene_revision();
    }
}

fn render_more_btn(
    ctx: &BrowserCtx,
    id: &str,
    title: &'static str,
    is_open: bool,
    options: Vec<SelectOption>,
    on_select: Callback<String>,
) -> Element {
    let (c_m, c_c) = (ctx.clone(), ctx.clone());
    let id_owned = id.to_owned();
    let (id_m, id_c) = (id_owned.clone(), id_owned.clone());
    let cls = if is_open {
        "browser-icon-btn open"
    } else {
        "browser-icon-btn"
    };
    rsx! {
        button {
            id: "{id_owned}", "data-semantic-id": "{id_owned}", class: "{cls}", title: "{title}",
            onmounted: move |evt| c_m.register_mount(&id_m, evt.data()),
            onclick: move |evt| { evt.stop_propagation(); c_c.open_popover(&id_c, options.clone(), 196.0, on_select); },
            CadIconSvg { icon: CadIcon::MoreHorizontal, size: 14 }
        }
    }
}

fn render_add_btn(
    ctx: &BrowserCtx,
    id: &'static str,
    title: &'static str,
    on_click: Callback<MouseEvent>,
) -> Element {
    let c_m = ctx.clone();
    rsx! {
        button {
            id: "{id}", "data-semantic-id": "{id}", class: "browser-icon-btn add", title: "{title}",
            onmounted: move |evt| c_m.register_mount(id, evt.data()),
            onclick: move |evt| { evt.stop_propagation(); on_click.call(evt); },
            CadIconSvg { icon: CadIcon::Plus, size: 14 }
        }
    }
}

fn toggle_sig(mut sig: Signal<bool>) {
    let v = !*sig.read();
    sig.set(v);
}

fn render_chevron(expanded: bool, toggle: Signal<bool>) -> Element {
    rsx! {
        span {
            class: "browser-row-chevron",
            onclick: move |evt| { evt.stop_propagation(); toggle_sig(toggle); },
            CadIconSvg { icon: if expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight }, size: 14 }
        }
    }
}

fn render_tree_row(ctx: &BrowserCtx, spec: RowSpec<'_>) -> Element {
    let c_m = ctx.clone();
    let row_id = spec.id.to_owned();
    let row_id_m = row_id.clone();
    let cls = row_class(spec.depth, spec.selected, spec.dimmed);
    let title_str = spec.title.unwrap_or(spec.label).to_owned();
    let on_click = spec.on_click;
    let acts_cls = if spec.hover_reveal {
        "browser-row-actions is-hover-reveal"
    } else {
        "browser-row-actions"
    };
    rsx! {
        div {
            key: "{row_id}", id: "{row_id}", "data-semantic-id": "{row_id}", class: "{cls}", title: "{title_str}",
            onmounted: move |evt| c_m.register_mount(&row_id_m, evt.data()),
            onclick: move |evt| { evt.stop_propagation(); on_click.call(evt); },
            if let Some((expanded, toggle)) = spec.chevron {
                {render_chevron(expanded, toggle)}
            } else {
                span { class: "browser-row-leaf-spacer" }
            }
            span { class: "browser-row-icon", CadIconSvg { icon: spec.icon, size: spec.icon_size } }
            span { class: "browser-row-label", "{spec.label}" }
            if let Some(acts) = spec.actions { div { class: "{acts_cls}", {acts} } }
        }
    }
}

fn render_browser_shell(ctx: &BrowserCtx, spec: ShellSpec<'_>) -> Element {
    let (c_bg, c_hm, c_hc) = (ctx.clone(), ctx.clone(), ctx.clone());
    let (more_id, opts_click, on_sel) = (spec.more_id, spec.more_opts, spec.more_select);
    let hdr_cls = if spec.more_open {
        "browser-icon-btn open"
    } else {
        "browser-icon-btn"
    };
    rsx! {
        aside {
            id: "{spec.id}", "data-semantic-id": "{spec.id}", class: "left-sidebar browser-shell",
            onclick: move |_| close_sidebar_popovers(c_bg.state, c_bg.portal),
            div { class: "browser-header",
                span { class: "browser-title", "{spec.title}" }
                button {
                    id: "{more_id}", "data-semantic-id": "{more_id}", class: "{hdr_cls}",
                    title: "{spec.title} browser menu",
                    onmounted: move |evt| c_hm.register_mount(more_id, evt.data()),
                    onclick: move |evt| { evt.stop_propagation(); c_hc.open_popover(more_id, opts_click.clone(), 196.0, on_sel); },
                    CadIconSvg { icon: CadIcon::MoreHorizontal, size: 16 }
                }
            }
            {render_browser_filter_bar(ctx.state, ctx.mounted_nodes, spec.filter_id, spec.filter_clear_id, "Filter tree", spec.filter_query)}
            div { class: "browser-tree",
                if spec.is_empty { div { class: "browser-empty", "{spec.empty_text}" } } else { {spec.body} }
            }
            if let Some(footer_el) = spec.footer { footer { class: "browser-footer", {footer_el} } }
        }
    }
}

fn render_run_btn(
    ctx: &BrowserCtx,
    id: &'static str,
    label: &'static str,
    on_click: Callback<MouseEvent>,
) -> Element {
    let c_m = ctx.clone();
    rsx! {
        button {
            id: "{id}", "data-semantic-id": "{id}", class: "browser-run-btn",
            onmounted: move |evt| c_m.register_mount(id, evt.data()),
            onclick: move |evt| on_click.call(evt),
            CadIconSvg { icon: CadIcon::Play, size: 15 }
            span { "{label}" }
        }
    }
}

/// Dedicated Manufacturing left browser (`C01`) for Setup, Stock, Tools, Operations, Verification, NC Program, and Additive Preflight.
#[component]
pub(super) fn ManufacturingBrowser() -> Element {
    let mut ctx = BrowserCtx::consume();

    let mut filter_query = use_signal(String::new);
    let mut setup_open = use_signal(|| true);
    let mut tools_open = use_signal(|| true);
    let mut ops_open = use_signal(|| true);
    let mut selected_item = use_signal(|| None::<&'static str>);

    let (
        bodies,
        selected_bodies,
        wcs_label,
        wcs_title,
        stock_title,
        tools,
        selected_tool_idx,
        operations,
        selected_op_idx,
        dialect_label,
        verif_title,
        nc_title,
        is_cam,
        is_preflight,
        cam_tab,
        open_id,
    ) = {
        let app = ctx.state.read();
        let wcs_label = work_offset_label(app.cam.wcs.offset).to_owned();
        let stock_title = match app.cam.stock {
            calibr::cam::StockSpec::BoxStock { min_mm, max_mm } => format!(
                "Box Stock {:.0}x{:.0}x{:.0} mm",
                max_mm[0] - min_mm[0],
                max_mm[1] - min_mm[1],
                max_mm[2] - min_mm[2],
            ),
            calibr::cam::StockSpec::CylinderStock {
                radius_mm,
                height_mm,
                ..
            } => {
                format!("Cylinder Stock D{:.0}x{:.0} mm", radius_mm * 2.0, height_mm)
            }
        };
        let dialect_label = post_dialect_label(app.cam.dialect);
        let verif_title = match (&app.cam.gouge_report, &app.cam.collision_report) {
            (Some(g), Some(c)) if g.passed && c.passed => "Dexel verification: PASS".to_owned(),
            (Some(g), Some(_)) => {
                format!("Verification findings: {:.3} mm max gouge", g.max_gouge_mm)
            }
            _ => "Run dexel stock verification & collision check".to_owned(),
        };
        let nc_title = match &app.cam.gcode_summary {
            Some(s) => format!("{dialect_label} ({} lines)", s.line_count),
            None => format!("Post-process NC program ({dialect_label})"),
        };
        (
            collect_solid_bodies(&app),
            app.scene.selection.selected_bodies.clone(),
            wcs_label.clone(),
            format!("Work coordinate system ({wcs_label})"),
            stock_title,
            app.cam.tools.clone(),
            app.cam.selected_tool_idx,
            app.cam.operations.clone(),
            app.cam.selected_op_idx,
            dialect_label,
            verif_title,
            nc_title,
            matches!(app.inspector, InspectorPanel::CamSetup),
            matches!(app.inspector, InspectorPanel::PrintPreflight),
            app.cam.tab.clone(),
            app.open_popover_id.clone(),
        )
    };

    let filter_q = filter_query.read().trim().to_ascii_lowercase();
    let is_filtering = !filter_q.is_empty();
    let setup_expanded = *setup_open.read() || is_filtering;
    let tools_expanded = *tools_open.read() || is_filtering;
    let ops_expanded = *ops_open.read() || is_filtering;

    let mut header_opts = opts(&[
        ("open_setup", "Open CAM Setup"),
        ("sync_stock", "Sync Stock & WCS"),
        ("additive_preflight", "Additive Preflight"),
        ("expand_all", "Expand All"),
        ("collapse_all", "Collapse All"),
    ]);
    if is_filtering {
        header_opts.push(SelectOption::new("clear_filter", "Clear Filter"));
    }
    let c_hdr = ctx.clone();
    let header_select = Callback::new(move |value: String| match value.as_str() {
        "open_setup" => {
            selected_item.set(Some("setup"));
            c_hdr.write_sync(|app| {
                app.open_cam_setup();
                app.cam.tab = "Setup".to_owned();
            });
        }
        "sync_stock" => c_hdr.write_sync(|app| {
            app.sync_cam_from_eval(false);
            app.open_cam_setup();
            app.cam.tab = "Setup".to_owned();
        }),
        "additive_preflight" => {
            selected_item.set(Some("preflight"));
            c_hdr.write_sync(|app| app.open_print_preflight());
        }
        "expand_all" => {
            setup_open.set(true);
            tools_open.set(true);
            ops_open.set(true);
        }
        "collapse_all" => {
            setup_open.set(false);
            tools_open.set(false);
            ops_open.set(false);
        }
        "clear_filter" => filter_query.set(String::new()),
        _ => {}
    });

    let tools_opts = opts(&[
        ("flat", "Add Flat Endmill"),
        ("ball", "Add Ball Endmill"),
        ("bull", "Add Bull-Nose Endmill"),
        ("drill", "Add Twist Drill"),
        ("open_tools", "Open Tool Library"),
    ]);
    let c_tp = ctx.clone();
    let tools_select = Callback::new(move |value: String| {
        selected_item.set(Some("tools"));
        tools_open.set(true);
        c_tp.write_sync(|app| {
            match value.as_str() {
                "flat" => app.add_cam_tool(ToolKind::FlatEndMill),
                "ball" => app.add_cam_tool(ToolKind::BallEndMill),
                "bull" => app.add_cam_tool(ToolKind::BullNoseEndMill),
                "drill" => app.add_cam_tool(ToolKind::TwistDrill),
                _ => {}
            }
            app.open_cam_setup();
            app.cam.tab = "Tools".to_owned();
        });
    });

    let ops_opts = opts(&[
        ("contour", "Add 2D Contour"),
        ("pocket", "Add Adaptive Pocket"),
        ("drill", "Add Drill Cycle"),
        ("parallel", "Add Parallel Finish"),
        ("open_ops", "Open Operations Setup"),
    ]);
    let c_op = ctx.clone();
    let ops_select = Callback::new(move |value: String| {
        selected_item.set(Some("operations"));
        ops_open.set(true);
        c_op.write_sync(|app| {
            match value.as_str() {
                "contour" => app.add_cam_operation(CamOpKind::Contour2d),
                "pocket" => app.add_cam_operation(CamOpKind::AdaptivePocket),
                "drill" => app.add_cam_operation(CamOpKind::Drill),
                "parallel" => app.add_cam_operation(CamOpKind::ParallelFinish),
                _ => {}
            }
            app.open_cam_setup();
            app.cam.tab = "Operations".to_owned();
        });
    });

    let dialect_opts = opts(&[
        ("fanuc", "Fanuc ISO"),
        ("haas", "Haas NGC"),
        ("siemens", "Siemens Sinumerik"),
        ("grbl", "Grbl"),
        ("linuxcnc", "LinuxCNC"),
    ]);
    let c_nc = ctx.clone();
    let nc_select = Callback::new(move |dialect: String| {
        selected_item.set(Some("nc_program"));
        c_nc.write_sync(|app| {
            dispatch_with_toast(app, &StudioAction::CamSetDialect { dialect });
            app.open_cam_setup();
            app.cam.tab = "Post".to_owned();
        });
    });

    let pre_opts = opts(&[
        ("open", "Open Additive Preflight"),
        ("recompute", "Recompute Preflight"),
    ]);
    let c_pr = ctx.clone();
    let pre_select = Callback::new(move |value: String| {
        selected_item.set(Some("preflight"));
        c_pr.write_sync(|app| {
            app.open_print_preflight();
            if value == "recompute" {
                dispatch_with_toast(app, &StudioAction::PrintPreflightRecompute);
            }
        });
    });

    let hdr_open = ctx.reg_menu(
        &open_id,
        "cam.browser.more",
        &header_opts,
        196.0,
        header_select,
    );
    let setup_more_open = ctx.reg_menu(
        &open_id,
        "cam.node.setup.more",
        &header_opts,
        196.0,
        header_select,
    );
    let tools_more_open =
        ctx.reg_menu(&open_id, "cam.tools.more", &tools_opts, 196.0, tools_select);
    let ops_more_open = ctx.reg_menu(&open_id, "cam.ops.more", &ops_opts, 196.0, ops_select);
    let nc_more_open = ctx.reg_menu(
        &open_id,
        "cam.nc_program.more",
        &dialect_opts,
        196.0,
        nc_select,
    );
    let pre_more_open = ctx.reg_menu(&open_id, "cam.preflight.more", &pre_opts, 196.0, pre_select);

    let setup_match = matches_filter(&filter_q, "setup 1");
    let machine_title = format!("CNC Machine ({dialect_label})");
    let machine_vis = setup_match
        || matches_filter(&filter_q, "machine")
        || matches_filter(&filter_q, dialect_label);
    let wcs_vis = setup_match
        || matches_filter(&filter_q, "work coordinates")
        || matches_filter(&filter_q, &wcs_label);
    let stock_vis = setup_match || matches_filter(&filter_q, "stock");
    let fixtures_vis = setup_match || matches_filter(&filter_q, "fixtures");
    let tools_heading = format!("Tools ({})", tools.len());
    let tools_vis = setup_match
        || matches_filter(&filter_q, &tools_heading)
        || tools.iter().any(|t| {
            matches_filter(
                &filter_q,
                &format!(
                    "t{} {} {:.1}",
                    t.id,
                    cam_tool_kind_label(t.kind),
                    t.diameter_mm
                ),
            )
        });
    let ops_heading = format!("Operations ({})", operations.len());
    let ops_vis = setup_match
        || matches_filter(&filter_q, &ops_heading)
        || operations
            .iter()
            .any(|o| matches_filter(&filter_q, &o.name));
    let verif_vis = setup_match || matches_filter(&filter_q, "verification");
    let nc_vis = setup_match
        || matches_filter(&filter_q, "nc program")
        || matches_filter(&filter_q, dialect_label);
    let bodies_vis = setup_match || bodies.iter().any(|(_, n)| matches_filter(&filter_q, n));
    let setup_vis = setup_match
        || bodies_vis
        || machine_vis
        || wcs_vis
        || stock_vis
        || fixtures_vis
        || tools_vis
        || ops_vis
        || verif_vis
        || nc_vis;
    let additive_vis = matches_filter(&filter_q, "additive preflight");

    let sel_tag = *selected_item.read();
    let ops_empty = operations.is_empty();

    let body = rsx! {
        if setup_vis {
            {render_tree_row(&ctx, RowSpec::branch(
                "cam.node.setup", 0, CadIcon::Manufacturing, "Setup 1", (setup_expanded, setup_open),
                ctx.sel_cb(selected_item, Some("setup"), Some(setup_open), |app| { app.open_cam_setup(); app.cam.tab = "Setup".to_owned(); }),
            ).selected(is_cam && sel_tag == Some("setup")).actions(
                true,
                render_more_btn(&ctx, "cam.node.setup.more", "Setup menu", setup_more_open, header_opts.clone(), header_select),
            ))}
            if setup_expanded {
                for (body_id, body_label) in bodies.iter() {
                    if setup_match || matches_filter(&filter_q, body_label) {
                        {
                            let bid = *body_id;
                            let node_id = format!("cam.node.body.{bid}");
                            render_tree_row(&ctx, RowSpec::leaf(
                                &node_id, 1, CadIcon::Part, body_label,
                                ctx.sel_cb(selected_item, None, None, move |app| select_scene_body_if_present(app, bid)),
                            ).selected(selected_bodies.contains(&BodyId(bid))))
                        }
                    }
                }
                if machine_vis {
                    {render_tree_row(&ctx, RowSpec::leaf(
                        "cam.node.machine", 1, CadIcon::Settings, "Machine",
                        ctx.sel_cb(selected_item, Some("machine"), None, |app| { app.open_cam_setup(); app.cam.tab = "Setup".to_owned(); }),
                    ).title(&machine_title).selected(is_cam && cam_tab == "Setup" && sel_tag == Some("machine")))}
                }
                if wcs_vis {
                    {render_tree_row(&ctx, RowSpec::leaf(
                        "cam.node.wcs", 1, CadIcon::Origin, "Work coordinates",
                        ctx.sel_cb(selected_item, Some("wcs"), None, |app| { app.open_cam_setup(); app.cam.tab = "Setup".to_owned(); }),
                    ).title(&wcs_title).selected(is_cam && cam_tab == "Setup" && sel_tag == Some("wcs")))}
                }
                if stock_vis {
                    {render_tree_row(&ctx, RowSpec::leaf(
                        "cam.node.stock", 1, CadIcon::Stock, "Stock",
                        ctx.sel_cb(selected_item, Some("stock"), None, |app| { app.open_cam_setup(); app.cam.tab = "Setup".to_owned(); }),
                    ).title(&stock_title).selected(is_cam && cam_tab == "Setup" && sel_tag == Some("stock")))}
                }
                if fixtures_vis {
                    {render_tree_row(&ctx, RowSpec::leaf(
                        "cam.node.fixtures", 1, CadIcon::Support, "Fixtures",
                        ctx.sel_cb(selected_item, Some("fixtures"), None, |app| { app.open_cam_setup(); app.cam.tab = "Setup".to_owned(); }),
                    ).title("Workholding clamps and fixture clearance").selected(is_cam && cam_tab == "Setup" && sel_tag == Some("fixtures")))}
                }
                if tools_vis {
                    {render_tree_row(&ctx, RowSpec::branch(
                        "cam.node.tools", 1, CadIcon::Folder, &tools_heading, (tools_expanded, tools_open),
                        ctx.sel_cb(selected_item, Some("tools"), Some(tools_open), |app| { app.open_cam_setup(); app.cam.tab = "Tools".to_owned(); }),
                    ).selected(is_cam && cam_tab == "Tools" && sel_tag == Some("tools")).actions(false, rsx! {
                        {render_add_btn(&ctx, "cam.tools.add", "Add cutting tool", ctx.sel_cb(
                            selected_item, Some("tools"), Some(tools_open),
                            |app| { app.add_cam_tool(ToolKind::FlatEndMill); app.open_cam_setup(); app.cam.tab = "Tools".to_owned(); },
                        ))}
                        {render_more_btn(&ctx, "cam.tools.more", "Tools menu", tools_more_open, tools_opts.clone(), tools_select)}
                    }))}
                    if tools_expanded {
                        for (idx, tool) in tools.iter().enumerate() {
                            {
                                let label = format!("T{} {} {:.1} mm", tool.id, cam_tool_kind_label(tool.kind), tool.diameter_mm);
                                if setup_match || matches_filter(&filter_q, &tools_heading) || matches_filter(&filter_q, &label) {
                                    let node_id = format!("cam.node.tool.{}", tool.id);
                                    render_tree_row(&ctx, RowSpec::leaf(
                                        &node_id, 2, CadIcon::Bolt, &label,
                                        ctx.sel_cb(selected_item, None, None, move |app| {
                                            app.cam.selected_tool_idx = idx;
                                            app.open_cam_setup();
                                            app.cam.tab = "Tools".to_owned();
                                        }),
                                    ).icon_size(15).selected(is_cam && cam_tab == "Tools" && selected_tool_idx == idx))
                                } else {
                                    rsx! {}
                                }
                            }
                        }
                    }
                }
                if ops_vis {
                    {render_tree_row(&ctx, RowSpec::branch(
                        "cam.node.operations", 1, CadIcon::Hole, &ops_heading, (ops_expanded, ops_open),
                        ctx.sel_cb(selected_item, Some("operations"), Some(ops_open), |app| { app.open_cam_setup(); app.cam.tab = "Operations".to_owned(); }),
                    ).selected(is_cam && cam_tab == "Operations" && sel_tag == Some("operations")).actions(false, rsx! {
                        {render_add_btn(&ctx, "cam.ops.add", "Open CAM operations setup", ctx.sel_cb(
                            selected_item, Some("operations"), Some(ops_open),
                            |app| { app.open_cam_setup(); app.cam.tab = "Operations".to_owned(); },
                        ))}
                        {render_more_btn(&ctx, "cam.ops.more", "Operations menu", ops_more_open, ops_opts.clone(), ops_select)}
                    }))}
                    if ops_expanded {
                        for (idx, op) in operations.iter().enumerate() {
                            if setup_match || matches_filter(&filter_q, &ops_heading) || matches_filter(&filter_q, &op.name) {
                                {
                                    let node_id = format!("cam.node.op.{}", op.id);
                                    render_tree_row(&ctx, RowSpec::leaf(
                                        &node_id, 2, CadIcon::CutExtrude, &op.name,
                                        ctx.sel_cb(selected_item, None, None, move |app| {
                                            app.cam.selected_op_idx = idx;
                                            app.open_cam_setup();
                                            app.cam.tab = "Operations".to_owned();
                                        }),
                                    ).icon_size(15).title(op.kind.label()).selected(is_cam && cam_tab == "Operations" && selected_op_idx == idx).dimmed(!op.enabled))
                                }
                            }
                        }
                    }
                }
                if verif_vis {
                    {render_tree_row(&ctx, RowSpec::leaf(
                        "cam.node.verification", 1, CadIcon::Check, "Verification",
                        ctx.sel_cb(selected_item, Some("verification"), None, |app| {
                            if app.cam.program.is_some() { dispatch_with_toast(app, &StudioAction::CamSimulateStock); }
                            app.open_cam_setup();
                            app.cam.tab = "Post".to_owned();
                        }),
                    ).title(&verif_title).selected(is_cam && sel_tag == Some("verification")))}
                }
                if nc_vis {
                    {render_tree_row(&ctx, RowSpec::leaf(
                        "cam.node.nc_program", 1, CadIcon::Code, "NC program",
                        ctx.sel_cb(selected_item, Some("nc_program"), None, |app| { app.open_cam_setup(); app.cam.tab = "Post".to_owned(); }),
                    ).title(&nc_title).selected(is_cam && cam_tab == "Post" && sel_tag != Some("verification")).actions(
                        true,
                        render_more_btn(&ctx, "cam.nc_program.more", "Post-processor dialect", nc_more_open, dialect_opts.clone(), nc_select),
                    ))}
                }
            }
        }
        if additive_vis {
            {render_tree_row(&ctx, RowSpec::leaf(
                "cam.node.additive_preflight", 0, CadIcon::Layers, "Additive Preflight",
                ctx.sel_cb(selected_item, Some("preflight"), None, |app| app.open_print_preflight()),
            ).title("3D print orientation, overhang, and island check").selected(is_preflight).actions(
                true,
                render_more_btn(&ctx, "cam.preflight.more", "Additive preflight menu", pre_more_open, pre_opts.clone(), pre_select),
            ))}
        }
    };

    let footer = if ops_empty {
        rsx! {
            div {
                id: "cam.footer.hint", "data-semantic-id": "cam.footer.hint",
                style: "padding: 4px 2px; text-align: center; color: var(--text-muted); font-size: 1.2rem; line-height: 1.6rem;",
                "Add an operation to generate paths"
            }
        }
    } else {
        render_run_btn(
            &ctx,
            "cam.generate_toolpaths",
            "Generate Toolpaths",
            ctx.cb(|app| {
                dispatch_with_toast(
                    app,
                    &StudioAction::ToolInvoke {
                        label: "Generate".to_owned(),
                    },
                );
            }),
        )
    };

    render_browser_shell(
        &ctx,
        ShellSpec {
            id: "cam.browser",
            title: "Manufacturing",
            more_id: "cam.browser.more",
            more_open: hdr_open,
            more_opts: header_opts,
            more_select: header_select,
            filter_id: "cam.browser.filter",
            filter_clear_id: "cam.browser.filter.clear",
            filter_query,
            is_empty: !setup_vis && !additive_vis,
            empty_text: "No matching manufacturing items",
            body,
            footer: Some(footer),
        },
    )
}

/// Dedicated 2D Engineering Drawing left browser (`D01`) showing Source model, Sheets, Projected Views, Dimensions, Title block, and Layers.
#[component]
pub(super) fn DrawingBrowser() -> Element {
    let mut ctx = BrowserCtx::consume();

    let mut filter_query = use_signal(String::new);
    let mut root_open = use_signal(|| true);
    let mut sheets_open = use_signal(|| true);
    let mut active_sheet_open = use_signal(|| true);
    let mut layers_open = use_signal(|| false);
    let mut selected_item = use_signal(|| None::<String>);

    let (
        source_title,
        sheets,
        active_sheet_index,
        scene_sheet,
        layers,
        active_layer,
        is_drawing,
        drawing_tab,
        open_id,
    ) = {
        let app = ctx.state.read();
        let bodies = collect_solid_bodies(&app);
        let source_title = if bodies.len() == 1 {
            format!("Source model: {}", bodies[0].1)
        } else {
            format!("Source model ({} bodies)", bodies.len())
        };
        (
            source_title,
            app.paper_sheets.clone(),
            app.active_sheet_index,
            app.scene.drawing_sheet.clone(),
            app.drafting_layers.clone(),
            app.active_layer.clone(),
            matches!(app.inspector, InspectorPanel::DrawingSetup),
            app.drawing_setup_tab.clone(),
            app.open_popover_id.clone(),
        )
    };

    let filter_q = filter_query.read().trim().to_ascii_lowercase();
    let is_filtering = !filter_q.is_empty();
    let root_expanded = *root_open.read() || is_filtering;
    let sheets_expanded = *sheets_open.read() || is_filtering;
    let active_expanded = *active_sheet_open.read() || is_filtering;
    let layers_expanded = *layers_open.read() || is_filtering;

    let mut header_opts = opts(&[
        ("add_sheet", "Add Sheet"),
        ("generate", "Generate Drawing"),
        ("add_layer", "Add Layer"),
        ("expand_all", "Expand All"),
        ("collapse_all", "Collapse All"),
    ]);
    if is_filtering {
        header_opts.push(SelectOption::new("clear_filter", "Clear Filter"));
    }
    let c_hdr = ctx.clone();
    let header_select = Callback::new(move |value: String| match value.as_str() {
        "add_sheet" => {
            sheets_open.set(true);
            active_sheet_open.set(true);
            c_hdr.write_sync(|app| {
                dispatch_with_toast(app, &StudioAction::PaperSheetAdd);
                app.open_drawing_setup("Views");
            });
        }
        "generate" => c_hdr.write_sync(dispatch_drawing_generate),
        "add_layer" => {
            layers_open.set(true);
            c_hdr.write_sync(|app| {
                app.drafting_add_layer(None);
                app.bump_scene_revision();
            });
        }
        "expand_all" => {
            root_open.set(true);
            sheets_open.set(true);
            active_sheet_open.set(true);
            layers_open.set(true);
        }
        "collapse_all" => {
            root_open.set(false);
            sheets_open.set(false);
            active_sheet_open.set(false);
            layers_open.set(false);
        }
        "clear_filter" => filter_query.set(String::new()),
        _ => {}
    });

    let sheets_opts = opts(&[
        ("add_sheet", "Add Sheet"),
        ("generate", "Regenerate Views"),
        ("open_views", "Sheet & View Setup"),
    ]);
    let c_sh = ctx.clone();
    let sheets_select = Callback::new(move |value: String| {
        sheets_open.set(true);
        c_sh.write_sync(|app| match value.as_str() {
            "add_sheet" => {
                dispatch_with_toast(app, &StudioAction::PaperSheetAdd);
                app.open_drawing_setup("Views");
            }
            "generate" => dispatch_drawing_generate(app),
            _ => app.open_drawing_setup("Views"),
        });
    });

    let hdr_open = ctx.reg_menu(
        &open_id,
        "drawing.browser.more",
        &header_opts,
        196.0,
        header_select,
    );
    let root_more_open = ctx.reg_menu(
        &open_id,
        "drawing.node.root.more",
        &header_opts,
        196.0,
        header_select,
    );
    let sheets_more_open = ctx.reg_menu(
        &open_id,
        "drawing.sheets.more",
        &sheets_opts,
        196.0,
        sheets_select,
    );

    let root_match = matches_filter(&filter_q, "drawing");
    let source_vis = root_match || matches_filter(&filter_q, "Source model");
    let sheets_heading = format!("Sheets ({})", sheets.len());
    let layers_vis = root_match
        || matches_filter(&filter_q, "Layers")
        || layers.iter().any(|l| matches_filter(&filter_q, l));

    type DrawingSheetRow = (usize, String, bool, Vec<String>, usize, usize, usize);
    let sheet_rows: Vec<DrawingSheetRow> = sheets
        .iter()
        .enumerate()
        .map(|(idx, sheet)| {
            let is_active = idx == active_sheet_index;
            let render_ref = sheet.cached_render.as_ref().or(if is_active {
                scene_sheet.as_ref()
            } else {
                None
            });
            let views: Vec<String> = match render_ref {
                Some(r) => r
                    .views
                    .iter()
                    .map(|v| normalize_drawing_view_label(&v.label))
                    .collect(),
                None => Vec::new(),
            };
            let render_dims: usize =
                render_ref.map_or(0, |r| r.views.iter().map(|v| v.dimensions.len()).sum());
            let resolved_dims = sheet
                .resolved_sheet
                .as_ref()
                .map_or(0, |r| r.dimensions.len());
            let dims = render_dims.max(resolved_dims);
            let annotations = sheet.resolved_sheet.as_ref().map_or(0, |r| {
                r.gdt_frames.len()
                    + r.datum_targets.len()
                    + r.bom_balloons.len()
                    + r.weld_symbols.len()
                    + r.surface_finishes.len()
                    + r.text_notes.len()
                    + r.multi_leaders.len()
            });
            let tables = sheet
                .resolved_sheet
                .as_ref()
                .map_or(0, |r| r.bom_tables.len() + r.hole_tables.len())
                .max(usize::from(
                    render_ref.is_some_and(|r| r.bom_table.is_some()),
                ));
            (
                idx,
                sheet.name.clone(),
                is_active,
                views,
                dims,
                annotations,
                tables,
            )
        })
        .collect();

    let sheets_vis = root_match
        || matches_filter(&filter_q, &sheets_heading)
        || sheet_rows
            .iter()
            .any(|(_, name, is_active, views, dims, annotations, tables)| {
                matches_filter(&filter_q, name)
                    || (*is_active
                        && (views.iter().any(|v| matches_filter(&filter_q, v))
                            || matches_filter(&filter_q, &format!("Dimensions ({dims})"))
                            || matches_filter(&filter_q, &format!("Annotations ({annotations})"))
                            || matches_filter(&filter_q, &format!("Tables (BOM) ({tables})"))
                            || matches_filter(&filter_q, "Title block")))
            });
    let tree_any_vis = root_match || source_vis || sheets_vis || layers_vis;
    let sel_id = selected_item.read().clone();
    let c_sh_r = ctx.clone();

    let body = rsx! {
        {render_tree_row(&ctx, RowSpec::branch(
            "drawing.node.root", 0, CadIcon::Drawing, "Drawing", (root_expanded, root_open),
            ctx.sel_cb(selected_item, Some("root".to_owned()), Some(root_open), |app| app.open_drawing_setup("Views")),
        ).selected(sel_id.as_deref() == Some("root")).actions(
            true,
            render_more_btn(&ctx, "drawing.node.root.more", "Drawing menu", root_more_open, header_opts.clone(), header_select),
        ))}
        if root_expanded {
            if source_vis {
                {render_tree_row(&ctx, RowSpec::leaf(
                    "drawing.node.source", 1, CadIcon::Part, "Source model",
                    ctx.sel_cb(selected_item, Some("source".to_owned()), None, |app| app.open_drawing_setup("Views")),
                ).title(&source_title).selected(sel_id.as_deref() == Some("source")))}
            }
            if sheets_vis {
                {render_tree_row(&ctx, RowSpec::branch(
                    "drawing.node.sheets", 1, CadIcon::Folder, &sheets_heading, (sheets_expanded, sheets_open),
                    Callback::new(move |_| {
                        toggle_sig(sheets_open);
                        c_sh_r.write_sync(|app| app.open_drawing_setup("Views"));
                    }),
                ).actions(false, rsx! {
                    {render_add_btn(&ctx, "drawing.sheets.add", "Add drawing sheet", {
                        let c = ctx.clone();
                        Callback::new(move |_| {
                            sheets_open.set(true);
                            active_sheet_open.set(true);
                            c.write_sync(|app| { dispatch_with_toast(app, &StudioAction::PaperSheetAdd); app.open_drawing_setup("Views"); });
                        })
                    })}
                    {render_more_btn(&ctx, "drawing.sheets.more", "Sheets menu", sheets_more_open, sheets_opts.clone(), sheets_select)}
                }))}
                if sheets_expanded {
                    for (idx, sheet_name, is_active, view_labels, dim_count, ann_count, table_count) in sheet_rows.iter() {
                        {
                            let (s_idx, s_active) = (*idx, *is_active);
                            let dims_label = format!("Dimensions ({dim_count})");
                            let anns_label = format!("Annotations ({ann_count})");
                            let tables_label = format!("Tables (BOM) ({table_count})");
                            let s_match = root_match || matches_filter(&filter_q, &sheets_heading) || matches_filter(&filter_q, sheet_name);
                            let child_match = s_active && (
                                view_labels.iter().any(|v| matches_filter(&filter_q, v))
                                    || matches_filter(&filter_q, &dims_label)
                                    || matches_filter(&filter_q, &anns_label)
                                    || matches_filter(&filter_q, &tables_label)
                                    || matches_filter(&filter_q, "Title block")
                            );
                            if s_match || child_match {
                                let (sheet_id, dims_id, anns_id, tables_id, tb_id) = (
                                    format!("drawing.node.sheet.{s_idx}"),
                                    format!("drawing.node.dims.{s_idx}"),
                                    format!("drawing.node.annotations.{s_idx}"),
                                    format!("drawing.node.tables.{s_idx}"),
                                    format!("drawing.node.title_block.{s_idx}"),
                                );
                                let mut sheet_row = RowSpec::leaf(
                                    &sheet_id, 2, CadIcon::Drawing, sheet_name,
                                    ctx.sel_cb(selected_item, None, Some(active_sheet_open), move |app| {
                                        dispatch_with_toast(app, &StudioAction::PaperSheetSelect { index: s_idx });
                                        app.open_drawing_setup("Views");
                                    }),
                                ).icon_size(15).selected(s_active && sel_id.is_none());
                                if s_active {
                                    sheet_row.chevron = Some((active_expanded, active_sheet_open));
                                }
                                rsx! {
                                    {render_tree_row(&ctx, sheet_row)}
                                    if s_active && active_expanded {
                                        for (v_idx, v_label) in view_labels.iter().enumerate() {
                                            if s_match || matches_filter(&filter_q, v_label) {
                                                {
                                                    let view_id = format!("drawing.node.view.{s_idx}.{v_idx}");
                                                    let view_tag = format!("view.{s_idx}.{v_idx}");
                                                    let tab = if v_label.to_ascii_uppercase().contains("SECTION") { "Section" } else { "Views" };
                                                    let sel = sel_id.as_deref() == Some(view_tag.as_str());
                                                    render_tree_row(&ctx, RowSpec::leaf(
                                                        &view_id, 3, CadIcon::Fit, v_label,
                                                        ctx.sel_cb(selected_item, Some(view_tag), None, move |app| app.open_drawing_setup(tab)),
                                                    ).icon_size(14).selected(sel))
                                                }
                                            }
                                        }
                                        if s_match || matches_filter(&filter_q, &dims_label) {
                                            {render_tree_row(&ctx, RowSpec::leaf(
                                                &dims_id, 3, CadIcon::Measure, &dims_label,
                                                ctx.sel_cb(selected_item, Some("dims".to_owned()), None, |app| app.open_drawing_setup("Dimensions")),
                                            ).icon_size(14).selected((is_drawing && drawing_tab == "Dimensions" && sel_id.as_deref() != Some("annotations")) || sel_id.as_deref() == Some("dims")))}
                                        }
                                        if s_match || matches_filter(&filter_q, &anns_label) {
                                            {render_tree_row(&ctx, RowSpec::leaf(
                                                &anns_id, 3, CadIcon::Target, &anns_label,
                                                ctx.sel_cb(selected_item, Some("annotations".to_owned()), None, |app| app.open_drawing_setup("Dimensions")),
                                            ).icon_size(14).title("GD&T frames, datum targets, notes, balloons, and weld symbols").selected(sel_id.as_deref() == Some("annotations")))}
                                        }
                                        if s_match || matches_filter(&filter_q, &tables_label) {
                                            {render_tree_row(&ctx, RowSpec::leaf(
                                                &tables_id, 3, CadIcon::Assembly, &tables_label,
                                                ctx.sel_cb(selected_item, Some("tables".to_owned()), None, |app| app.open_drawing_setup("Title Block")),
                                            ).icon_size(14).title("Bill of Materials and hole tables").selected(sel_id.as_deref() == Some("tables")))}
                                        }
                                        if s_match || matches_filter(&filter_q, "Title block") {
                                            {render_tree_row(&ctx, RowSpec::leaf(
                                                &tb_id, 3, CadIcon::Code, "Title block",
                                                ctx.sel_cb(selected_item, Some("title_block".to_owned()), None, |app| app.open_drawing_setup("Title Block")),
                                            ).icon_size(14).selected((is_drawing && drawing_tab == "Title Block" && sel_id.as_deref() != Some("tables")) || sel_id.as_deref() == Some("title_block")))}
                                        }
                                    }
                                }
                            } else {
                                rsx! {}
                            }
                        }
                    }
                }
            }
            if layers_vis {
                {render_tree_row(&ctx, RowSpec::branch(
                    "drawing.node.layers", 1, CadIcon::Layers, "Layers", (layers_expanded, layers_open),
                    Callback::new(move |_| { selected_item.set(Some("layers".to_owned())); toggle_sig(layers_open); }),
                ).title("Drafting & annotation layers").selected(sel_id.as_deref() == Some("layers")).actions(
                    false,
                    render_add_btn(&ctx, "drawing.layers.add", "Add drafting layer", ctx.sel_cb(
                        selected_item, Some("layers".to_owned()), Some(layers_open),
                        |app| { app.drafting_add_layer(None); app.bump_scene_revision(); },
                    )),
                ))}
                if layers_expanded {
                    for layer_name in layers.iter() {
                        if root_match || matches_filter(&filter_q, "Layers") || matches_filter(&filter_q, layer_name) {
                            {
                                let lname = layer_name.clone();
                                let lname_cb = lname.clone();
                                let node_id = format!("drawing.node.layer.{lname}");
                                let is_active = active_layer == lname;
                                render_tree_row(&ctx, RowSpec::leaf(
                                    &node_id, 2, CadIcon::Layers, &lname,
                                    ctx.sel_cb(selected_item, Some(format!("layer.{lname}")), None, move |app| {
                                        app.active_layer = lname_cb.clone();
                                        app.bump_scene_revision();
                                    }),
                                ).icon_size(15).selected(is_active))
                            }
                        }
                    }
                }
            }
        }
    };

    render_browser_shell(
        &ctx,
        ShellSpec {
            id: "drawing.browser",
            title: "Drawing",
            more_id: "drawing.browser.more",
            more_open: hdr_open,
            more_opts: header_opts,
            more_select: header_select,
            filter_id: "drawing.browser.filter",
            filter_clear_id: "drawing.browser.filter.clear",
            filter_query,
            is_empty: !tree_any_vis,
            empty_text: "No matching drawing items",
            body,
            footer: None,
        },
    )
}

/// Dedicated Inspect left browser (`I01`) for Measurements, Sections, Geometry checks, Mold draft, and Ergonomics.
#[component]
pub(super) fn InspectBrowser() -> Element {
    let mut ctx = BrowserCtx::consume();

    let mut filter_query = use_signal(String::new);
    let mut root_open = use_signal(|| true);
    let mut measures_open = use_signal(|| true);
    let mut sections_open = use_signal(|| true);
    let mut selected_measure_idx = use_signal(|| None::<usize>);
    let selected_section_idx = use_signal(|| None::<usize>);

    let (measures, planes, is_measure, is_checks, is_mold, is_ergo, open_id) = {
        let app = ctx.state.read();
        (
            app.active_measures.clone(),
            app.scene.section.planes.clone(),
            matches!(app.inspector, InspectorPanel::Measure(_)),
            matches!(
                app.inspector,
                InspectorPanel::ModelStoreDrawer { .. }
                    | InspectorPanel::HealReport(_)
                    | InspectorPanel::CstDiff { .. }
            ),
            matches!(app.inspector, InspectorPanel::MoldTooling(_)),
            matches!(app.inspector, InspectorPanel::Ergonomics),
            app.open_popover_id.clone(),
        )
    };

    let filter_q = filter_query.read().trim().to_ascii_lowercase();
    let is_filtering = !filter_q.is_empty();
    let root_expanded = *root_open.read() || is_filtering;
    let measures_expanded = *measures_open.read() || is_filtering;
    let sections_expanded = (*sections_open.read() && !planes.is_empty()) || is_filtering;

    let mut header_opts = opts(&[
        ("measure", "New Measurement"),
        ("section", "Toggle Section Plane"),
        ("checks", "Geometry Checks"),
        ("mold", "Mold Draft Analysis"),
        ("ergo", "Ergonomics Analysis"),
        ("expand_all", "Expand All"),
        ("collapse_all", "Collapse All"),
    ]);
    if is_filtering {
        header_opts.push(SelectOption::new("clear_filter", "Clear Filter"));
    }
    let c_hdr = ctx.clone();
    let header_select = Callback::new(move |value: String| match value.as_str() {
        "measure" => {
            measures_open.set(true);
            selected_measure_idx.set(Some(0));
            c_hdr.write_sync(|app| {
                let _ = app.run_live_measure();
            });
        }
        "section" => {
            sections_open.set(true);
            c_hdr.write_sync(|app| {
                let _ = app.toggle_section_plane();
            });
        }
        "checks" => c_hdr.write_sync(|app| app.run_manifold_check()),
        "mold" => c_hdr.write_sync(|app| {
            if let Err(err) = app.run_mold_tooling_analysis() {
                app.toast = Some((true, err.to_string()));
            }
        }),
        "ergo" => c_hdr.write_sync(|app| app.open_ergonomic_analysis()),
        "expand_all" => {
            root_open.set(true);
            measures_open.set(true);
            sections_open.set(true);
        }
        "collapse_all" => {
            root_open.set(false);
            measures_open.set(false);
            sections_open.set(false);
        }
        "clear_filter" => filter_query.set(String::new()),
        _ => {}
    });

    let measure_opts = opts(&[
        ("new", "Measure Selection"),
        ("clear", "Clear Measurements"),
    ]);
    let c_mp = ctx.clone();
    let measure_select = Callback::new(move |value: String| {
        if value == "clear" {
            selected_measure_idx.set(None);
            c_mp.write_sync(|app| {
                app.active_measures.clear();
                if matches!(app.inspector, InspectorPanel::Measure(_)) {
                    app.inspector = InspectorPanel::Hidden;
                }
                app.bump_scene_revision();
            });
        } else {
            measures_open.set(true);
            selected_measure_idx.set(Some(0));
            c_mp.write_sync(|app| {
                let _ = app.run_live_measure();
            });
        }
    });

    let section_opts = opts(&[
        ("add", "Add Section Plane"),
        ("toggle", "Toggle Section"),
        ("clear", "Clear Sections"),
    ]);
    let c_sp = ctx.clone();
    let section_select = Callback::new(move |value: String| {
        if value == "toggle" || value == "add" {
            sections_open.set(true);
        }
        c_sp.write_sync(|app| match value.as_str() {
            "clear" => {
                app.scene.section.planes.clear();
                app.bump_scene_revision();
            }
            "toggle" => {
                let _ = app.toggle_section_plane();
            }
            _ => add_next_section_plane(app),
        });
    });

    let checks_opts = opts(&[
        ("manifold", "Manifold & Euler Check"),
        ("dfm", "DFM Wall & Draft Check"),
        ("cst_diff", "CST Revision Diff"),
    ]);
    let c_chk = ctx.clone();
    let checks_select = Callback::new(move |value: String| {
        c_chk.write_sync(|app| match value.as_str() {
            "dfm" => {
                if let Err(err) = app.run_live_dfm() {
                    app.toast = Some((true, err.to_string()));
                }
            }
            "cst_diff" => app.open_cst_diff_inspector(),
            _ => app.run_manifold_check(),
        })
    });

    let hdr_open = ctx.reg_menu(
        &open_id,
        "inspect.browser.more",
        &header_opts,
        196.0,
        header_select,
    );
    let root_more_open = ctx.reg_menu(
        &open_id,
        "inspect.node.root.more",
        &header_opts,
        196.0,
        header_select,
    );
    let m_more_open = ctx.reg_menu(
        &open_id,
        "inspect.measurements.more",
        &measure_opts,
        196.0,
        measure_select,
    );
    let s_more_open = ctx.reg_menu(
        &open_id,
        "inspect.sections.more",
        &section_opts,
        196.0,
        section_select,
    );
    let chk_more_open = ctx.reg_menu(
        &open_id,
        "inspect.geometry_checks.more",
        &checks_opts,
        196.0,
        checks_select,
    );

    let root_match = matches_filter(&filter_q, "inspection");
    let measures_heading = format!("Measurements ({})", measures.len());
    let measures_vis = root_match
        || matches_filter(&filter_q, &measures_heading)
        || (0..measures.len()).any(|i| matches_filter(&filter_q, &format!("Distance {}", i + 1)));
    let sections_vis = root_match
        || matches_filter(&filter_q, "Sections")
        || (0..planes.len()).any(|i| matches_filter(&filter_q, &format!("Section {}", i + 1)));
    let checks_vis = root_match || matches_filter(&filter_q, "Geometry checks");
    let mold_vis = root_match || matches_filter(&filter_q, "Mold draft");
    let ergo_vis = root_match || matches_filter(&filter_q, "Ergonomics");
    let any_vis = root_match || measures_vis || sections_vis || checks_vis || mold_vis || ergo_vis;
    let sel_m_idx = *selected_measure_idx.read();

    let body = rsx! {
        {render_tree_row(&ctx, RowSpec::branch(
            "inspect.node.root", 0, CadIcon::Inspect, "Inspection", (root_expanded, root_open),
            Callback::new(move |_| toggle_sig(root_open)),
        ).actions(true, render_more_btn(&ctx, "inspect.node.root.more", "Inspection menu", root_more_open, header_opts.clone(), header_select)))}
        if root_expanded {
            if measures_vis {
                {render_tree_row(&ctx, RowSpec::branch(
                    "inspect.node.measurements", 1, CadIcon::Measure, &measures_heading, (measures_expanded, measures_open),
                    ctx.sel_cb(selected_measure_idx, Some(0), Some(measures_open), |app| {
                        if let Some((first, _)) = app.active_measures.first().cloned() {
                            app.inspector = InspectorPanel::Measure(first);
                            app.bump_layout_revision();
                        } else {
                            let _ = app.run_live_measure();
                        }
                    }),
                ).selected(is_measure && sel_m_idx.is_none()).actions(false, rsx! {
                    {render_add_btn(&ctx, "inspect.measurements.add", "Add measurement", ctx.sel_cb(
                        selected_measure_idx, Some(0), Some(measures_open), |app| { let _ = app.run_live_measure(); },
                    ))}
                    {render_more_btn(&ctx, "inspect.measurements.more", "Measurements menu", m_more_open, measure_opts.clone(), measure_select)}
                }))}
                if measures_expanded {
                    for (idx, (res, prec)) in measures.iter().enumerate() {
                        {
                            let label = format!("Distance {}", idx + 1);
                            if root_match || matches_filter(&filter_q, &measures_heading) || matches_filter(&filter_q, &label) {
                                let node_id = format!("inspect.node.measure.{idx}");
                                let readout = format_distance(res.min_distance_mm, *prec);
                                let res_c = *res;
                                render_tree_row(&ctx, RowSpec::leaf(
                                    &node_id, 2, CadIcon::Measure, &label,
                                    ctx.sel_cb(selected_measure_idx, Some(idx), None, move |app| {
                                        app.inspector = InspectorPanel::Measure(res_c);
                                        app.bump_layout_revision();
                                    }),
                                ).icon_size(15).title(&readout).selected(is_measure && sel_m_idx == Some(idx)))
                            } else {
                                rsx! {}
                            }
                        }
                    }
                }
            }
            if sections_vis {
                {render_tree_row(&ctx, RowSpec::branch(
                    "inspect.node.sections", 1, CadIcon::Section, "Sections", (sections_expanded, sections_open),
                    {
                        let c = ctx.clone();
                        Callback::new(move |_| { sections_open.set(true); c.write_sync(|app| { let _ = app.toggle_section_plane(); }); })
                    },
                ).title("Toggle or add analytical section planes").selected(planes.iter().any(|p| p.enabled)).actions(false, rsx! {
                    {render_add_btn(&ctx, "inspect.sections.add", "Add section plane", {
                        let c = ctx.clone();
                        Callback::new(move |_| { sections_open.set(true); c.write_sync(add_next_section_plane); })
                    })}
                    {render_more_btn(&ctx, "inspect.sections.more", "Sections menu", s_more_open, section_opts.clone(), section_select)}
                }))}
                if sections_expanded {
                    for (idx, plane) in planes.iter().enumerate() {
                        {
                            let label = format!("Section {}", idx + 1);
                            if root_match || matches_filter(&filter_q, "Sections") || matches_filter(&filter_q, &label) {
                                let node_id = format!("inspect.node.section.{idx}");
                                let vis_id = format!("inspect.node.section.{idx}.visibility");
                                let n = plane.normal;
                                let o = plane.origin;
                                let is_enabled = plane.enabled;
                                let title = format!("Normal [{:.2}, {:.2}, {:.2}]", n[0], n[1], n[2]);
                                let is_sec_selected = *selected_section_idx.read() == Some(idx);
                                let c_vis = ctx.clone();
                                render_tree_row(&ctx, RowSpec::leaf(
                                    &node_id, 2, CadIcon::Section, &label,
                                    ctx.sel_cb(selected_section_idx, Some(idx), None, move |app| {
                                        let enabled = app
                                            .scene
                                            .section
                                            .planes
                                            .get(idx)
                                            .map_or(is_enabled, |p| p.enabled);
                                        let origin = app
                                            .scene
                                            .section
                                            .planes
                                            .get(idx)
                                            .map_or(o, |p| p.origin);
                                        let normal = app
                                            .scene
                                            .section
                                            .planes
                                            .get(idx)
                                            .map_or(n, |p| p.normal);
                                        app.inspector = InspectorPanel::FeatureEdit {
                                            title: format!("Section {}", idx + 1),
                                            fields: vec![
                                                ("Origin X".to_owned(), format!("{:.2} mm", origin[0])),
                                                ("Origin Y".to_owned(), format!("{:.2} mm", origin[1])),
                                                ("Origin Z".to_owned(), format!("{:.2} mm", origin[2])),
                                                (
                                                    "Normal".to_owned(),
                                                    format!(
                                                        "[{:.2}, {:.2}, {:.2}]",
                                                        normal[0], normal[1], normal[2]
                                                    ),
                                                ),
                                            ],
                                            mode_chips: vec![("Active".to_owned(), enabled)],
                                        };
                                        app.inspector_dismissed = false;
                                        app.bump_layout_revision();
                                    }),
                                ).icon_size(15).title(&title).selected(is_sec_selected).dimmed(!is_enabled).actions(false, rsx! {
                                    button {
                                        id: "{vis_id}",
                                        "data-semantic-id": "{vis_id}",
                                        class: if is_enabled {
                                            "browser-icon-btn"
                                        } else {
                                            "browser-icon-btn dimmed"
                                        },
                                        title: if is_enabled { "Hide section plane" } else { "Show section plane" },
                                        onclick: move |evt| {
                                            evt.stop_propagation();
                                            c_vis.write_sync(|app| {
                                                if let Some(target) = app.scene.section.planes.get_mut(idx) {
                                                    target.enabled = !target.enabled;
                                                    app.bump_scene_revision();
                                                }
                                            });
                                        },
                                        CadIconSvg {
                                            icon: if is_enabled { CadIcon::Eye } else { CadIcon::EyeOff },
                                            size: 14,
                                        }
                                    }
                                }))
                            } else {
                                rsx! {}
                            }
                        }
                    }
                }
            }
            if checks_vis {
                {render_tree_row(&ctx, RowSpec::leaf(
                    "inspect.node.geometry_checks", 1, CadIcon::Check, "Geometry checks",
                    ctx.cb(|app| app.run_manifold_check()),
                ).title("Manifold, Euler-Poincare, DFM, and CST Diff checks").selected(is_checks).actions(
                    true,
                    render_more_btn(&ctx, "inspect.geometry_checks.more", "Geometry checks menu", chk_more_open, checks_opts.clone(), checks_select),
                ))}
            }
            if mold_vis {
                {render_tree_row(&ctx, RowSpec::leaf(
                    "inspect.node.mold_draft", 1, CadIcon::Target, "Mold draft",
                    ctx.cb(|app| if let Err(err) = app.run_mold_tooling_analysis() { app.toast = Some((true, err.to_string())); }),
                ).title("Signed draft angle and core/cavity parting analysis").selected(is_mold))}
            }
            if ergo_vis {
                {render_tree_row(&ctx, RowSpec::leaf(
                    "inspect.node.ergonomics", 1, CadIcon::Inspect, "Ergonomics",
                    ctx.cb(|app| app.open_ergonomic_analysis()),
                ).title("ANSUR II reach, sightline, and RULA/REBA posture check").selected(is_ergo))}
            }
        }
    };

    render_browser_shell(
        &ctx,
        ShellSpec {
            id: "inspect.browser",
            title: "Inspect",
            more_id: "inspect.browser.more",
            more_open: hdr_open,
            more_opts: header_opts,
            more_select: header_select,
            filter_id: "inspect.browser.filter",
            filter_clear_id: "inspect.browser.filter.clear",
            filter_query,
            is_empty: !any_vis,
            empty_text: "No matching inspection items",
            body,
            footer: None,
        },
    )
}

/// Dedicated Motion left browser for Rigid bodies, Joints & Drivers, Sync mates, and Solver Settings.
#[component]
pub(super) fn MotionBrowser() -> Element {
    let mut ctx = BrowserCtx::consume();

    let mut filter_query = use_signal(String::new);
    let mut mech_open = use_signal(|| true);
    let mut bodies_open = use_signal(|| true);
    let mut joints_open = use_signal(|| true);
    let mut selected_item = use_signal(|| None::<&'static str>);

    let (
        bodies,
        selected_bodies,
        fixed_bodies,
        joints,
        selected_joint_idx,
        settings_title,
        is_motion,
        open_id,
    ) = {
        let app = ctx.state.read();
        let settings_title = format!(
            "Duration {:.2} s · dt {:.4} s · g {:.2} m/s^2",
            app.motion.duration_s, app.motion.time_step_s, app.motion.gravity_m_s2
        );
        (
            collect_solid_bodies(&app),
            app.scene.selection.selected_bodies.clone(),
            app.motion.fixed_bodies.clone(),
            app.motion.joints.clone(),
            app.motion.selected_joint_idx,
            settings_title,
            matches!(app.inspector, InspectorPanel::MotionSetup),
            app.open_popover_id.clone(),
        )
    };

    let filter_q = filter_query.read().trim().to_ascii_lowercase();
    let is_filtering = !filter_q.is_empty();
    let mech_expanded = *mech_open.read() || is_filtering;
    let bodies_expanded = *bodies_open.read() || is_filtering;
    let joints_expanded = *joints_open.read() || is_filtering;

    let mut header_opts = opts(&[
        ("open_setup", "Open Motion Setup"),
        ("sync_mates", "Sync Mates"),
        ("reset", "Reset Timeline"),
        ("expand_all", "Expand All"),
        ("collapse_all", "Collapse All"),
    ]);
    if is_filtering {
        header_opts.push(SelectOption::new("clear_filter", "Clear Filter"));
    }
    let c_hdr = ctx.clone();
    let header_select = Callback::new(move |value: String| match value.as_str() {
        "open_setup" => {
            selected_item.set(Some("settings"));
            c_hdr.write_sync(|app| app.open_motion_setup());
        }
        "sync_mates" => {
            selected_item.set(Some("sync"));
            c_hdr.write_sync(|app| {
                dispatch_with_toast(
                    app,
                    &StudioAction::ToolInvoke {
                        label: "Sync Mates".to_owned(),
                    },
                )
            });
        }
        "reset" => c_hdr.write_sync(|app| dispatch_with_toast(app, &StudioAction::MotionReset)),
        "expand_all" => {
            mech_open.set(true);
            bodies_open.set(true);
            joints_open.set(true);
        }
        "collapse_all" => {
            mech_open.set(false);
            bodies_open.set(false);
            joints_open.set(false);
        }
        "clear_filter" => filter_query.set(String::new()),
        _ => {}
    });

    let joints_opts = opts(&[
        ("open_setup", "Open Motion Setup"),
        ("revolute", "Add Revolute Motor"),
        ("slider", "Add Slider Force"),
        ("spring_damper", "Add Spring-Damper"),
    ]);
    let c_jp = ctx.clone();
    let first_child_id = bodies.first().map_or(1, |(id, _)| *id);
    let joints_select = Callback::new(move |value: String| {
        joints_open.set(true);
        c_jp.write_sync(|app| {
            if value != "open_setup" {
                let child_body = app
                    .bodies
                    .iter()
                    .find(|b| !app.motion.fixed_bodies.contains(&BodyId(b.id)))
                    .map_or(first_child_id, |b| b.id);
                dispatch_with_toast(
                    app,
                    &StudioAction::MotionAddJoint {
                        name: None,
                        kind: value,
                        parent_body: None,
                        child_body,
                        axis: None,
                        torque_nm: Some(2.0),
                        force_n: None,
                        stiffness_n_per_m: None,
                    },
                );
            }
            app.open_motion_setup();
        });
    });

    let hdr_open = ctx.reg_menu(
        &open_id,
        "motion.browser.more",
        &header_opts,
        196.0,
        header_select,
    );
    let mech_more_open = ctx.reg_menu(
        &open_id,
        "motion.node.mechanism.more",
        &header_opts,
        196.0,
        header_select,
    );
    let joints_more_open = ctx.reg_menu(
        &open_id,
        "motion.joints.more",
        &joints_opts,
        196.0,
        joints_select,
    );

    let mech_match = matches_filter(&filter_q, "mechanism");
    let bodies_heading = format!("Rigid bodies ({})", bodies.len());
    let bodies_vis = mech_match
        || matches_filter(&filter_q, &bodies_heading)
        || bodies.iter().any(|(_, n)| matches_filter(&filter_q, n));
    let joints_heading = format!("Joints & Drivers ({})", joints.len());
    let joints_vis = mech_match
        || matches_filter(&filter_q, &joints_heading)
        || joints.iter().any(|j| matches_filter(&filter_q, &j.name));
    let sync_vis = mech_match || matches_filter(&filter_q, "Sync mates");
    let settings_vis = mech_match || matches_filter(&filter_q, "Settings");
    let any_vis = mech_match || bodies_vis || joints_vis || sync_vis || settings_vis;
    let sel_tag = *selected_item.read();

    let body = rsx! {
        {render_tree_row(&ctx, RowSpec::branch(
            "motion.node.mechanism", 0, CadIcon::Motion, "Mechanism", (mech_expanded, mech_open),
            Callback::new(move |_| toggle_sig(mech_open)),
        ).actions(true, render_more_btn(&ctx, "motion.node.mechanism.more", "Mechanism menu", mech_more_open, header_opts.clone(), header_select)))}
        if mech_expanded {
            if bodies_vis {
                {render_tree_row(&ctx, RowSpec::branch(
                    "motion.node.bodies", 1, CadIcon::Part, &bodies_heading, (bodies_expanded, bodies_open),
                    Callback::new(move |_| toggle_sig(bodies_open)),
                ))}
                if bodies_expanded {
                    for (body_id, body_label) in bodies.iter() {
                        if mech_match || matches_filter(&filter_q, &bodies_heading) || matches_filter(&filter_q, body_label) {
                            {
                                let bid = *body_id;
                                let node_id = format!("motion.node.body.{bid}");
                                let is_fixed = fixed_bodies.contains(&BodyId(bid));
                                let clean_label = clean_body_display_label(body_label);
                                let fixed_title = format!("{clean_label} (Fixed to ground)");
                                let spec = RowSpec::leaf(
                                    &node_id,
                                    2,
                                    if is_fixed { CadIcon::Support } else { CadIcon::Cube },
                                    clean_label,
                                    ctx.sel_cb(selected_item, None, None, move |app| {
                                        select_scene_body_if_present(app, bid);
                                    }),
                                )
                                .icon_size(15)
                                .selected(selected_bodies.contains(&BodyId(bid)));
                                let spec = if is_fixed {
                                    spec.title(&fixed_title).actions(
                                        false,
                                        rsx! {
                                            span {
                                                class: "virtual-tree-badge",
                                                title: "Fixed to ground",
                                                "G"
                                            }
                                        },
                                    )
                                } else {
                                    spec.title(clean_label)
                                };
                                render_tree_row(&ctx, spec)
                            }
                        }
                    }
                }
            }
            if joints_vis {
                {render_tree_row(&ctx, RowSpec::branch(
                    "motion.node.joints", 1, CadIcon::Constraint, &joints_heading, (joints_expanded, joints_open),
                    ctx.sel_cb(selected_item, Some("joints"), Some(joints_open), |app| app.open_motion_setup()),
                ).selected(is_motion && sel_tag == Some("joints")).actions(false, rsx! {
                    {render_add_btn(&ctx, "motion.joints.add", "Open joint setup", ctx.sel_cb(selected_item, Some("joints"), Some(joints_open), |app| app.open_motion_setup()))}
                    {render_more_btn(&ctx, "motion.joints.more", "Joints menu", joints_more_open, joints_opts.clone(), joints_select)}
                }))}
                if joints_expanded {
                    for (idx, joint) in joints.iter().enumerate() {
                        if mech_match || matches_filter(&filter_q, &joints_heading) || matches_filter(&filter_q, &joint.name) {
                            {
                                let node_id = format!("motion.node.joint.{}", joint.id);
                                render_tree_row(&ctx, RowSpec::leaf(
                                    &node_id, 2, CadIcon::Constraint, &joint.name,
                                    ctx.sel_cb(selected_item, None, None, move |app| { app.motion.selected_joint_idx = idx; app.open_motion_setup(); }),
                                ).icon_size(15).title(joint.kind.label()).selected(is_motion && selected_joint_idx == idx).dimmed(!joint.enabled))
                            }
                        }
                    }
                }
            }
            if sync_vis {
                {render_tree_row(&ctx, RowSpec::leaf(
                    "motion.node.sync_mates", 1, CadIcon::Assembly, "Sync mates",
                    ctx.sel_cb(selected_item, Some("sync"), None, |app| {
                        dispatch_with_toast(app, &StudioAction::ToolInvoke { label: "Sync Mates".to_owned() });
                    }),
                ).title("Generate kinematic joints from assembly mates").selected(sel_tag == Some("sync")))}
            }
            if settings_vis {
                {render_tree_row(&ctx, RowSpec::leaf(
                    "motion.node.settings", 1, CadIcon::Settings, "Settings",
                    ctx.sel_cb(selected_item, Some("settings"), None, |app| app.open_motion_setup()),
                ).title(&settings_title).selected(is_motion && sel_tag == Some("settings")))}
            }
        }
    };

    let footer = render_run_btn(
        &ctx,
        "motion.run",
        "Run Motion",
        ctx.cb(|app| {
            dispatch_with_toast(
                app,
                &StudioAction::MotionSimulate {
                    duration_s: None,
                    time_step_s: None,
                    gravity_m_s2: None,
                },
            );
        }),
    );

    render_browser_shell(
        &ctx,
        ShellSpec {
            id: "motion.browser",
            title: "Motion",
            more_id: "motion.browser.more",
            more_open: hdr_open,
            more_opts: header_opts,
            more_select: header_select,
            filter_id: "motion.browser.filter",
            filter_clear_id: "motion.browser.filter.clear",
            filter_query,
            is_empty: !any_vis,
            empty_text: "No matching motion items",
            body,
            footer: Some(footer),
        },
    )
}

/// Dedicated Render Studio left browser for Appearances, Environment, Camera, and Output.
#[component]
pub(super) fn RenderBrowser() -> Element {
    let mut ctx = BrowserCtx::consume();

    let mut filter_query = use_signal(String::new);
    let mut scene_open = use_signal(|| true);
    let mut selected_item = use_signal(|| None::<&'static str>);

    let (
        material_title,
        env_title,
        cam_title,
        out_title,
        is_running,
        samples_completed,
        target_samples,
        is_render,
        open_id,
    ) = {
        let app = ctx.state.read();
        let (w, h) = app.render_studio.preset.dimensions();
        (
            format!("Material: {}", app.render_studio.active_material_slug),
            format!("Environment: {}", hdri_env_label(app.scene.hdri_env)),
            format!(
                "Lens {:.0} mm · f/{:.1}",
                app.scene.camera.focal_length_mm, app.scene.camera.f_stop
            ),
            format!(
                "{} ({w}x{h} · {} spp)",
                app.render_studio.preset.label(),
                app.render_studio.preset.target_samples()
            ),
            app.render_studio.running,
            app.render_studio.samples_completed,
            app.render_studio.target_samples,
            matches!(app.inspector, InspectorPanel::RenderStudio),
            app.open_popover_id.clone(),
        )
    };

    let filter_q = filter_query.read().trim().to_ascii_lowercase();
    let is_filtering = !filter_q.is_empty();
    let scene_expanded = *scene_open.read() || is_filtering;

    let mut header_opts = opts(&[
        ("open_studio", "Open Render Studio"),
        ("draft", "Quality: Draft"),
        ("studio", "Quality: Studio"),
        ("production", "Quality: Production"),
        ("expand_all", "Expand Scene"),
        ("collapse_all", "Collapse Scene"),
    ]);
    if is_filtering {
        header_opts.push(SelectOption::new("clear_filter", "Clear Filter"));
    }
    let c_hdr = ctx.clone();
    let header_select = Callback::new(move |value: String| match value.as_str() {
        "open_studio" => c_hdr.write_sync(|app| app.open_render_studio()),
        "draft" | "studio" | "production" => {
            selected_item.set(Some("output"));
            c_hdr.write_sync(|app| {
                dispatch_with_toast(app, &StudioAction::RenderStudioSetQuality { preset: value });
                app.open_render_studio();
            });
        }
        "expand_all" => scene_open.set(true),
        "collapse_all" => scene_open.set(false),
        "clear_filter" => filter_query.set(String::new()),
        _ => {}
    });

    let env_opts = opts(&[
        ("softbox", "Studio Softbox"),
        ("warehouse", "Warehouse"),
        ("overcast", "Overcast Outdoor"),
        ("lab", "High-Contrast Lab"),
    ]);
    let c_ep = ctx.clone();
    let env_select = Callback::new(move |value: String| {
        selected_item.set(Some("environment"));
        c_ep.write_sync(|app| {
            app.scene.hdri_env = match value.as_str() {
                "warehouse" => HdriEnvironment::Warehouse,
                "overcast" => HdriEnvironment::OvercastOutdoor,
                "lab" => HdriEnvironment::HighContrastLab,
                _ => HdriEnvironment::StudioSoftbox,
            };
            app.bump_scene_revision();
            app.open_render_studio();
        });
    });

    let quality_opts: Vec<SelectOption> = RenderQualityPreset::ALL
        .iter()
        .map(|p| SelectOption::new(p.label().to_ascii_lowercase(), p.label()))
        .collect();
    let c_op = ctx.clone();
    let quality_select = Callback::new(move |preset: String| {
        selected_item.set(Some("output"));
        c_op.write_sync(|app| {
            dispatch_with_toast(app, &StudioAction::RenderStudioSetQuality { preset });
            app.open_render_studio();
        });
    });

    let hdr_open = ctx.reg_menu(
        &open_id,
        "render.browser.more",
        &header_opts,
        196.0,
        header_select,
    );
    let scene_more_open = ctx.reg_menu(
        &open_id,
        "render.node.scene.more",
        &header_opts,
        196.0,
        header_select,
    );
    let env_more_open = ctx.reg_menu(
        &open_id,
        "render.node.environment.more",
        &env_opts,
        196.0,
        env_select,
    );
    let out_more_open = ctx.reg_menu(
        &open_id,
        "render.node.output.more",
        &quality_opts,
        196.0,
        quality_select,
    );

    let scene_match = matches_filter(&filter_q, "scene");
    let app_vis = scene_match || matches_filter(&filter_q, "Appearances");
    let env_vis = scene_match || matches_filter(&filter_q, "Environment");
    let cam_vis = scene_match || matches_filter(&filter_q, "Camera");
    let out_vis = scene_match || matches_filter(&filter_q, "Output");
    let any_vis = scene_match || app_vis || env_vis || cam_vis || out_vis;
    let sel_tag = *selected_item.read();
    let (c_rm, c_cm_c, c_cn) = (ctx.clone(), ctx.clone(), ctx.clone());

    let body = rsx! {
        {render_tree_row(&ctx, RowSpec::branch(
            "render.node.scene", 0, CadIcon::Render, "Scene", (scene_expanded, scene_open),
            ctx.sel_cb(selected_item, Some("scene"), Some(scene_open), |app| app.open_render_studio()),
        ).selected(is_render && sel_tag == Some("scene")).actions(
            true,
            render_more_btn(&ctx, "render.node.scene.more", "Scene menu", scene_more_open, header_opts.clone(), header_select),
        ))}
        if scene_expanded {
            if app_vis {
                {render_tree_row(&ctx, RowSpec::leaf(
                    "render.node.appearances", 1, CadIcon::Material, "Appearances",
                    ctx.sel_cb(selected_item, Some("appearances"), None, |app| app.open_render_studio()),
                ).title(&material_title).selected(is_render && sel_tag == Some("appearances")))}
            }
            if env_vis {
                {render_tree_row(&ctx, RowSpec::leaf(
                    "render.node.environment", 1, CadIcon::Sun, "Environment",
                    ctx.sel_cb(selected_item, Some("environment"), None, |app| app.open_render_studio()),
                ).title(&env_title).selected(is_render && sel_tag == Some("environment")).actions(
                    true,
                    render_more_btn(&ctx, "render.node.environment.more", "Environment HDRI preset", env_more_open, env_opts.clone(), env_select),
                ))}
            }
            if cam_vis {
                {render_tree_row(&ctx, RowSpec::leaf(
                    "render.node.camera", 1, CadIcon::Fit, "Camera",
                    ctx.sel_cb(selected_item, Some("camera"), None, |app| app.open_render_studio()),
                ).title(&cam_title).selected(is_render && sel_tag == Some("camera")))}
            }
            if out_vis {
                {render_tree_row(&ctx, RowSpec::leaf(
                    "render.node.output", 1, CadIcon::Export, "Output",
                    ctx.sel_cb(selected_item, Some("output"), None, |app| app.open_render_studio()),
                ).title(&out_title).selected(is_render && sel_tag == Some("output")).actions(
                    true,
                    render_more_btn(&ctx, "render.node.output.more", "Quality preset", out_more_open, quality_opts.clone(), quality_select),
                ))}
            }
        }
    };

    let footer = if is_running {
        rsx! {
            div { class: "browser-run-row",
                button {
                    id: "render.start", "data-semantic-id": "render.start",
                    class: "browser-run-btn running", disabled: true,
                    onmounted: move |evt| c_rm.register_mount("render.start", evt.data()),
                    CadIconSvg { icon: CadIcon::Play, size: 15 }
                    span { "Rendering ({samples_completed}/{target_samples} spp)..." }
                }
                button {
                    id: "render.cancel", "data-semantic-id": "render.cancel",
                    class: "browser-cancel-btn", title: "Cancel active render",
                    onmounted: move |evt| c_cm_c.register_mount("render.cancel", evt.data()),
                    onclick: move |_| c_cn.write_sync(|app| dispatch_with_toast(app, &StudioAction::RenderStudioCancel)),
                    "Cancel"
                }
            }
        }
    } else {
        render_run_btn(
            &ctx,
            "render.start",
            "Start Render",
            ctx.cb(|app| {
                dispatch_with_toast(app, &StudioAction::RenderStudioRun { output_path: None });
            }),
        )
    };

    render_browser_shell(
        &ctx,
        ShellSpec {
            id: "render.browser",
            title: "Render",
            more_id: "render.browser.more",
            more_open: hdr_open,
            more_opts: header_opts,
            more_select: header_select,
            filter_id: "render.browser.filter",
            filter_clear_id: "render.browser.filter.clear",
            filter_query,
            is_empty: !any_vis,
            empty_text: "No matching scene items",
            body,
            footer: Some(footer),
        },
    )
}
