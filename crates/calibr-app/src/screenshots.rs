//! Pure-Rust headless screenshot capture for Calibr Studio via `DioxusDocument`,
//! `blitz-paint`, `anyrender_vello_cpu`, and `png`.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyrender::ImageRenderer as _;
use anyrender_vello_cpu::VelloCpuImageRenderer;
use blitz_dom::Document as _;
use blitz_traits::shell::{ColorScheme, Viewport};
use calibr::view::{DiffHighlight, DiffTag, ThemeMode, ThemePalette};
use calibr_bench::{BenchShotSpec, WorkspaceKind};
use dioxus_native::prelude::VirtualDom;
use dioxus_native::{DioxusDocument, DocumentConfig};

use crate::components::icons::CadIcon;
use crate::components::{StudioRoot, StudioRootProps};
use crate::error::AppError;
use crate::scenes::all_shots;
use crate::state::{
    BodyTreeRow, InitialStudioState, InspectorPanel, LayoutMetrics, StudioState, WorkspaceMode,
    WorkspaceProfile, compute_layout,
};

/// Default logical width in pixels for studio documentation screenshots.
pub const DEFAULT_SHOT_WIDTH: u32 = 1440;

/// Default logical height in pixels for studio documentation screenshots.
pub const DEFAULT_SHOT_HEIGHT: u32 = 900;

/// Default HiDPI pixel scale factor for crisp Retina documentation screenshots.
pub const DEFAULT_SHOT_SCALE: f32 = 2.0;

/// Descriptor for one symmetric Dark + Light showcase screenshot pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShowcaseFeature {
    /// Output filename stem under `dark/<slug>.png` and `light/<slug>.png`.
    pub slug: &'static str,
    /// Source scene identifier in [`crate::scenes::all_shots`].
    pub source_shot_id: &'static str,
    /// Human-readable feature title for documentation and manifests.
    pub title: &'static str,
}

/// Canonical 18 non-redundant showcase features rendered in both `dark/` and `light/` (36 PNGs).
pub const SHOWCASE_FEATURES: [ShowcaseFeature; 18] = [
    ShowcaseFeature {
        slug: "bracket-hero",
        source_shot_id: "A01_dark_bracket",
        title: "Parametric 3D CAD Workspace",
    },
    ShowcaseFeature {
        slug: "sketch-constraints",
        source_shot_id: "A03_light_sketch",
        title: "2D Parametric Sketch & Constraints",
    },
    ShowcaseFeature {
        slug: "direct-edit",
        source_shot_id: "A06_dark_direct_edit",
        title: "Direct Face Push/Pull & 3D Gizmo Editing",
    },
    ShowcaseFeature {
        slug: "section-measure",
        source_shot_id: "A09_dark_section_measure",
        title: "Live Section Plane & Exact Measurement",
    },
    ShowcaseFeature {
        slug: "configurations",
        source_shot_id: "A07_light_configs",
        title: "Parameter Family Tables & Configurations",
    },
    ShowcaseFeature {
        slug: "assembly-mates",
        source_shot_id: "A10_dark_assembly",
        title: "Multi-Part Assemblies & Mates",
    },
    ShowcaseFeature {
        slug: "assembly-exploded",
        source_shot_id: "A10_dark_assembly",
        title: "Assembly Exploded View",
    },
    ShowcaseFeature {
        slug: "drawing-sheet",
        source_shot_id: "A11_light_drawing",
        title: "2D Multi-View Engineering Drawings",
    },
    ShowcaseFeature {
        slug: "sheet-metal",
        source_shot_id: "A12_dark_sheet_metal",
        title: "Sheet Metal Bends & Flat Patterns",
    },
    ShowcaseFeature {
        slug: "step-heal",
        source_shot_id: "A05_dark_step_heal",
        title: "STEP / CAD Import & Topology Healing",
    },
    ShowcaseFeature {
        slug: "sim-fea",
        source_shot_id: "A13_dark_sim_fea",
        title: "Built-In Stress & Thermal FEA Simulation",
    },
    ShowcaseFeature {
        slug: "mold-draft",
        source_shot_id: "A16_dark_mold_draft",
        title: "Mold Draft Angles & Parting-Line Check",
    },
    ShowcaseFeature {
        slug: "class-a-zebra",
        source_shot_id: "A17_dark_class_a_zebra",
        title: "Class-A Surfacing with Zebra & Curvature Combs",
    },
    ShowcaseFeature {
        slug: "maker-shapes",
        source_shot_id: "A14_light_maker",
        title: "Maker & 3D Print Shape Mode",
    },
    ShowcaseFeature {
        slug: "realistic-pbr",
        source_shot_id: "A15_dark_realistic_pbr",
        title: "Realistic PBR Materials & Studio Lighting",
    },
    ShowcaseFeature {
        slug: "assistant-chat",
        source_shot_id: "A18_dark_assistant_chat",
        title: "Built-In AI Assistant Chat & Patch Preview",
    },
    ShowcaseFeature {
        slug: "assistant-settings",
        source_shot_id: "A19_dark_assistant_settings",
        title: "BYOK AI Assistant Provider Settings",
    },
    ShowcaseFeature {
        slug: "start-hub",
        source_shot_id: "A20_light_start_hub",
        title: "Start Hub & Interactive Onboarding",
    },
];

/// One concrete Dark or Light showcase shot ready to render into `<out_dir>/<rel_path>`.
#[derive(Debug, Clone)]
pub struct DualThemeShot {
    /// Output filename stem (for example `"bracket-hero"`).
    pub slug: &'static str,
    /// Source scene identifier in [`crate::scenes::all_shots`].
    pub source_shot_id: &'static str,
    /// Human-readable showcase feature title.
    pub title: &'static str,
    /// Target UI and 3D viewport theme (`Dark` or `Light`).
    pub theme: ThemeMode,
    /// Relative output path (`"dark/<slug>.png"` or `"light/<slug>.png"`).
    pub rel_path: String,
    /// Cloned Studio state configured for `theme`.
    pub state: StudioState,
}

/// Applies `theme` consistently to both UI chrome and 3D scene palette on `state`.
pub fn apply_theme(state: &mut StudioState, theme: ThemeMode) {
    state.theme = theme;
    state.scene.theme = theme;
    if state.exploded_view {
        let trail = state.explode_trail_color();
        for line in &mut state.witness_lines {
            line.2 = trail;
        }
    } else if state.active_sketch.is_some() {
        let crease = ThemePalette::for_mode(theme).crease;
        for line in &mut state.witness_lines {
            line.2 = crease;
        }
    }
    state.bump_scene_revision();
}

/// Builds all 34 symmetric Dark + Light showcase shots (`dark/<slug>.png` and `light/<slug>.png`).
///
/// # Errors
///
/// Returns [`AppError`] if any underlying scene fails to build or a configured source shot is missing.
pub fn showcase_shots() -> Result<Vec<DualThemeShot>, AppError> {
    let all = all_shots()?;
    let by_id: BTreeMap<&'static str, StudioState> =
        all.into_iter().map(|s| (s.id, s.state)).collect();

    let mut out = Vec::with_capacity(SHOWCASE_FEATURES.len() * 2);
    for feature in SHOWCASE_FEATURES {
        let base_state = by_id.get(feature.source_shot_id).ok_or_else(|| {
            AppError::Render(format!(
                "missing source shot {} for showcase feature {}",
                feature.source_shot_id, feature.slug
            ))
        })?;
        for (theme, dir) in [(ThemeMode::Dark, "dark"), (ThemeMode::Light, "light")] {
            let mut state = base_state.clone();
            if feature.slug == "assembly-exploded" {
                state.open_explode_panel();
                state.auto_explode_assembly();
                let _ = state.fit_all();
            }
            apply_theme(&mut state, theme);
            out.push(DualThemeShot {
                slug: feature.slug,
                source_shot_id: feature.source_shot_id,
                title: feature.title,
                theme,
                rel_path: format!("{dir}/{}.png", feature.slug),
                state,
            });
        }
    }
    Ok(out)
}

/// One concrete Dark or Light benchmark shot ready to render into `<out_dir>/<rel_path>`.
#[derive(Debug, Clone)]
pub struct BenchRenderedShot {
    /// Output filename stem (for example `"01-impeller-3d-pbr"`).
    pub slug: String,
    /// Source benchmark shot identifier.
    pub source_shot_id: String,
    /// Human-readable benchmark shot title.
    pub title: String,
    /// Target UI and 3D viewport theme (`Dark` or `Light`).
    pub theme: ThemeMode,
    /// Relative output path (`"dark/<slug>.png"` or `"light/<slug>.png"`).
    pub rel_path: String,
    /// Prepared Studio state configured for `theme`.
    pub state: StudioState,
}

/// Converts a benchmark [`BenchShotSpec`] into a themed [`StudioState`] ready for headless rendering.
#[must_use]
pub fn bench_shot_to_studio_state(spec: &BenchShotSpec, theme: ThemeMode) -> StudioState {
    let mut state = StudioState {
        doc_title: spec.doc_title.clone(),
        scene: spec.scene.clone(),
        overlay_3d_lines: spec.overlay_3d_lines.clone(),
        show_curvature_combs: spec.show_curvature_combs,
        exploded_view: spec.exploded_view,
        witness_lines: spec.witness_lines.clone(),
        world_callouts: spec.world_callouts.clone(),
        bodies: spec
            .scene
            .bodies
            .values()
            .map(|body| BodyTreeRow {
                id: body.id.0,
                label: body.name.clone(),
                is_open_surface: body.is_open_surface,
                visible: body.visible,
                color_hex: [
                    (body.material.base_rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (body.material.base_rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (body.material.base_rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                ],
            })
            .collect(),
        inspector: if spec.hud_rows.is_empty() {
            InspectorPanel::Hidden
        } else {
            InspectorPanel::FeatureEdit {
                title: spec.title.clone(),
                fields: spec.hud_rows.clone(),
                mode_chips: vec![(spec.workspace.label().to_string(), true)],
            }
        },
        sketch_dof_label: spec.status_left.clone(),
        selection_label: spec.status_right.clone(),
        ..StudioState::default()
    };

    match spec.workspace {
        WorkspaceKind::Part => {
            state.workspace = WorkspaceMode::Part;
            state.active_profile = WorkspaceProfile::Mcad;
            let has_diff = spec.scene.bodies.values().any(|b| {
                b.diff_highlight != DiffHighlight::None || b.diff_tag != DiffTag::Unchanged
            });
            state.active_tool = if spec.show_curvature_combs {
                Some(CadIcon::Spline)
            } else if has_diff {
                Some(CadIcon::Diff)
            } else {
                None
            };
        }
        WorkspaceKind::Assembly => {
            state.workspace = WorkspaceMode::Assembly;
            state.active_profile = WorkspaceProfile::Mcad;
            state.active_tool = if !spec.scene.section.planes.is_empty() {
                Some(CadIcon::Section)
            } else if spec.exploded_view {
                Some(CadIcon::MoveFace)
            } else {
                None
            };
        }
        WorkspaceKind::Drawing => {
            state.workspace = WorkspaceMode::Drawing;
            state.active_profile = WorkspaceProfile::Drafting2d;
            state.active_tool = Some(CadIcon::Drawing);
        }
        WorkspaceKind::Sim => {
            state.workspace = WorkspaceMode::Sim;
            state.active_profile = WorkspaceProfile::SimCam;
            state.active_tool = Some(CadIcon::Sim);
        }
        WorkspaceKind::Cam => {
            state.workspace = WorkspaceMode::Part;
            state.active_profile = WorkspaceProfile::SimCam;
            state.nav_preset = WorkspaceProfile::SimCam.default_nav_preset();
            state.active_tool = Some(CadIcon::Inspect);
        }
    }

    apply_theme(&mut state, theme);
    state
}

/// Expands benchmark [`BenchShotSpec`] entries into symmetric Dark and Light [`BenchRenderedShot`] pairs.
#[must_use]
pub fn bench_shots_to_dual_theme(specs: &[BenchShotSpec]) -> Vec<BenchRenderedShot> {
    let mut out = Vec::with_capacity(specs.len() * 2);
    for spec in specs {
        for (theme, dir) in [(ThemeMode::Dark, "dark"), (ThemeMode::Light, "light")] {
            out.push(BenchRenderedShot {
                slug: spec.slug.clone(),
                source_shot_id: spec.slug.clone(),
                title: spec.title.clone(),
                theme,
                rel_path: format!("{dir}/{}.png", spec.slug),
                state: bench_shot_to_studio_state(spec, theme),
            });
        }
    }
    out
}

const ORLO_SANS_VARIABLE_TTF: &[u8] = include_bytes!("../assets/fonts/OrloSans[opsz,wght].ttf");
const ORLO_SANS_ITALIC_VARIABLE_TTF: &[u8] =
    include_bytes!("../assets/fonts/OrloSans-Italic[opsz,wght].ttf");
const ORLO_MONO_VARIABLE_TTF: &[u8] = include_bytes!("../assets/fonts/OrloMono[wght].ttf");
const ORLO_MONO_ITALIC_VARIABLE_TTF: &[u8] =
    include_bytes!("../assets/fonts/OrloMono-Italic[wght].ttf");
/// Returns an optional CSS rule overriding `--font-sans` when `CALIBR_FONT_FAMILY` is set.
#[must_use]
pub fn font_override_css() -> Option<String> {
    let raw = std::env::var("CALIBR_FONT_FAMILY").ok()?;
    let family = raw.trim().replace('"', "");
    if family.is_empty() {
        return None;
    }
    Some(format!(
        ":root, [data-theme=\"dark\"], [data-theme=\"light\"] {{ --font-sans: \"{family}\", \"Orlo Sans\"; }}"
    ))
}

/// Builds a Parley [`blitz_dom::FontContext`] preloaded with Blitz's `BULLET_FONT`, bundled Orlo
/// Sans variable upright & italic (`opsz,wght`), and bundled Orlo Mono variable upright & italic
/// (`wght`), or custom UI weights (`400.ttf`, `500.ttf`, `600.ttf`, `700.ttf`) when
/// `CALIBR_FONT_DIR` is set.
pub fn build_bundled_font_ctx() -> blitz_dom::FontContext {
    let mut font_ctx = blitz_dom::FontContext::new();
    font_ctx
        .collection
        .register_fonts(peniko::Blob::new(Arc::new(blitz_dom::BULLET_FONT)), None);
    let mut loaded_custom = false;

    if let Ok(dir) = std::env::var("CALIBR_FONT_DIR") {
        let dir_path = std::path::Path::new(dir.trim());
        if dir_path.is_dir() {
            for weight in ["400.ttf", "500.ttf", "600.ttf", "700.ttf"] {
                let path = dir_path.join(weight);
                if let Ok(bytes) = std::fs::read(&path)
                    && !bytes.is_empty()
                {
                    font_ctx
                        .collection
                        .register_fonts(peniko::Blob::new(Arc::new(bytes)), None);
                    loaded_custom = true;
                }
            }
        }
    }

    if !loaded_custom {
        for bytes in [ORLO_SANS_VARIABLE_TTF, ORLO_SANS_ITALIC_VARIABLE_TTF] {
            font_ctx
                .collection
                .register_fonts(peniko::Blob::new(Arc::new(bytes)), None);
        }
    }
    for bytes in [ORLO_MONO_VARIABLE_TTF, ORLO_MONO_ITALIC_VARIABLE_TTF] {
        font_ctx
            .collection
            .register_fonts(peniko::Blob::new(Arc::new(bytes)), None);
    }
    font_ctx
}

/// Builds and settles a headless `DioxusDocument` for `state` at `(width, height, scale)`.
///
/// # Errors
///
/// Returns [`AppError::Render`] if dimensions or `scale` are invalid or exceed `u16::MAX`.
fn build_settled_dioxus_document(
    state: &StudioState,
    width: u32,
    height: u32,
    scale: f32,
) -> Result<(DioxusDocument, u32, u32, LayoutMetrics), AppError> {
    if width == 0 || height == 0 || !scale.is_finite() || scale <= 0.0 {
        return Err(AppError::Render(format!(
            "screenshot dimensions and scale must be positive, got {width}x{height}@{scale}"
        )));
    }
    let phys_w = ((width as f32) * scale).round() as u32;
    let phys_h = ((height as f32) * scale).round() as u32;
    if phys_w == 0 || phys_h == 0 || phys_w > u32::from(u16::MAX) || phys_h > u32::from(u16::MAX) {
        return Err(AppError::Render(format!(
            "scaled screenshot dimensions exceed u16::MAX, got {phys_w}x{phys_h}"
        )));
    }

    let metrics = compute_layout(state, width, height);
    let mut owned = state.clone();
    owned.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);

    let vdom = VirtualDom::new_with_props(
        StudioRoot,
        StudioRootProps {
            initial_state: InitialStudioState(Arc::new(owned)),
        },
    );

    let color_scheme = match state.theme {
        ThemeMode::Dark => ColorScheme::Dark,
        ThemeMode::Light => ColorScheme::Light,
    };

    let config = DocumentConfig {
        viewport: Some(Viewport::new(phys_w, phys_h, scale, color_scheme)),
        font_ctx: Some(build_bundled_font_ctx()),
        ..Default::default()
    };

    let mut doc = DioxusDocument::new(vdom, config);
    doc.initial_build();
    doc.resolve_and_settle(0.0, None);
    Ok((doc, phys_w, phys_h, metrics))
}

/// Builds and resolves `state` through Blitz at `(width, height, scale)` and returns the
/// laid-out client bounding rectangles `[x, y, width, height]` for each found element ID.
///
/// Requested IDs absent from the resolved DOM or without a layout box are omitted from the map.
///
/// # Errors
///
/// Returns [`AppError::Render`] if dimensions or `scale` are invalid or exceed `u16::MAX`.
pub fn inspect_rendered_dom_rects(
    state: &StudioState,
    width: u32,
    height: u32,
    scale: f32,
    element_ids: &[&str],
) -> Result<BTreeMap<String, [f32; 4]>, AppError> {
    let (doc, _phys_w, _phys_h, _metrics) =
        build_settled_dioxus_document(state, width, height, scale)?;
    let inner = doc.inner.borrow();
    let mut rects = BTreeMap::new();
    for &id in element_ids {
        if let Some(node_id) = inner.get_element_by_id(id)
            && let Some(rect) = inner.get_client_bounding_rect(node_id)
        {
            rects.insert(
                id.to_owned(),
                [
                    rect.x as f32,
                    rect.y as f32,
                    rect.width as f32,
                    rect.height as f32,
                ],
            );
        }
    }
    Ok(rects)
}

/// Summary of font families and missing glyphs actually shaped by Blitz/Parley for a rendered screen.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RenderedFontAudit {
    /// Number of shaped text runs resolved to bundled Orlo Sans upright variable font.
    pub orlo_upright_runs: usize,
    /// Number of shaped text runs resolved to bundled Orlo Sans italic variable font.
    pub orlo_italic_runs: usize,
    /// Number of shaped text runs resolved to bundled Orlo Mono variable upright or italic font.
    pub mono_runs: usize,
    /// Number of shaped text runs resolved to Blitz's bundled `BULLET_FONT`.
    pub bullet_runs: usize,
    /// Any shaped text runs that fell back outside the bundled fonts (`"snippet (N bytes)"`).
    pub fallback_runs: Vec<String>,
    /// Any shaped glyph clusters that emitted `.notdef` (`glyph.id == 0`).
    pub missing_glyphs: Vec<String>,
}

/// Settles a headless `DioxusDocument` for `state` and audits every shaped Parley glyph run to
/// verify bundled fonts are used without falling back to OS/system fonts or emitting `.notdef`.
///
/// # Errors
///
/// Returns [`AppError::Render`] if dimensions or `scale` are invalid or exceed `u16::MAX`.
pub fn audit_rendered_font_usage(
    state: &StudioState,
    width: u32,
    height: u32,
    scale: f32,
) -> Result<RenderedFontAudit, AppError> {
    let (doc, _phys_w, _phys_h, _metrics) =
        build_settled_dioxus_document(state, width, height, scale)?;
    let inner = doc.inner.borrow();
    let mut audit = RenderedFontAudit::default();

    inner.visit(|_id, node| {
        let Some(el) = node.element_data() else {
            return;
        };
        let Some(text_layout) = el.inline_layout_data.as_ref() else {
            return;
        };
        for line in text_layout.layout.lines() {
            for run in line.runs() {
                let snippet = text_layout.text.get(run.text_range()).unwrap_or("").trim();
                if snippet.is_empty() {
                    continue;
                }
                let font_bytes: &[u8] = run.font().data.as_ref();
                if font_bytes == ORLO_SANS_VARIABLE_TTF {
                    audit.orlo_upright_runs += 1;
                } else if font_bytes == ORLO_SANS_ITALIC_VARIABLE_TTF {
                    audit.orlo_italic_runs += 1;
                } else if font_bytes == ORLO_MONO_VARIABLE_TTF
                    || font_bytes == ORLO_MONO_ITALIC_VARIABLE_TTF
                {
                    audit.mono_runs += 1;
                } else if font_bytes == blitz_dom::BULLET_FONT {
                    audit.bullet_runs += 1;
                } else {
                    audit.fallback_runs.push(format!(
                        "{snippet:?} (fallback font {} bytes)",
                        font_bytes.len()
                    ));
                }
                for cluster in run.clusters() {
                    if cluster.glyphs().any(|g| g.id == 0) {
                        let c_text = text_layout
                            .text
                            .get(cluster.text_range())
                            .unwrap_or(snippet);
                        audit.missing_glyphs.push(format!("{c_text:?}"));
                    }
                }
            }
        }
    });

    Ok(audit)
}

/// Renders `state` headlessly at `scale` through `DioxusDocument` + `VelloCpuImageRenderer`
/// into straight-alpha RGBA8 pixels (`phys_w * phys_h * 4` bytes).
///
/// # Errors
///
/// Returns [`AppError::Render`] if dimensions or `scale` are invalid or exceed `u16::MAX`.
pub fn render_state_rgba8_scaled(
    state: &StudioState,
    width: u32,
    height: u32,
    scale: f32,
) -> Result<(Vec<u8>, u32, u32, LayoutMetrics), AppError> {
    let (doc, phys_w, phys_h, metrics) =
        build_settled_dioxus_document(state, width, height, scale)?;

    let mut renderer = VelloCpuImageRenderer::new(phys_w, phys_h);
    let mut rgba = Vec::new();
    renderer.render_to_vec(
        |painter| {
            let mut inner = doc.inner.borrow_mut();
            blitz_paint::paint_scene(painter, &mut inner, f64::from(scale), phys_w, phys_h, 0, 0);
        },
        &mut rgba,
    );

    unpremultiply_rgba8(&mut rgba);
    Ok((rgba, phys_w, phys_h, metrics))
}

/// Renders `state` headlessly at `1.0x` scale into straight-alpha RGBA8 pixels.
///
/// # Errors
///
/// Returns [`AppError::Render`] if `width` or `height` is zero or exceeds `u16::MAX`.
pub fn render_state_rgba8(
    state: &StudioState,
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, LayoutMetrics), AppError> {
    let (rgba, _pw, _ph, metrics) = render_state_rgba8_scaled(state, width, height, 1.0)?;
    Ok((rgba, metrics))
}

/// Renders `state` headlessly at HiDPI `2.0x` scale and encodes an 8-bit RGBA PNG byte vector.
///
/// # Errors
///
/// Returns [`AppError::Render`] if rendering or PNG encoding fails.
pub fn render_state_png(
    state: &StudioState,
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, LayoutMetrics), AppError> {
    let (rgba, phys_w, phys_h, metrics) =
        render_state_rgba8_scaled(state, width, height, DEFAULT_SHOT_SCALE)?;
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, phys_w, phys_h);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|err| AppError::Render(format!("PNG header error: {err}")))?;
        writer
            .write_image_data(&rgba)
            .map_err(|err| AppError::Render(format!("PNG data error: {err}")))?;
    }
    Ok((out, metrics))
}

/// Converts premultiplied RGBA8 pixels in-place to straight-alpha RGBA8.
pub(crate) fn unpremultiply_rgba8(rgba: &mut [u8]) {
    for px in rgba.as_chunks_mut::<4>().0 {
        let a = px[3];
        if a > 0 && a < 255 {
            let a16 = u16::from(a);
            let half = a16 / 2;
            px[0] = ((u16::from(px[0]) * 255 + half) / a16).min(255) as u8;
            px[1] = ((u16::from(px[1]) * 255 + half) / a16).min(255) as u8;
            px[2] = ((u16::from(px[2]) * 255 + half) / a16).min(255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::{
        SHOWCASE_FEATURES, build_bundled_font_ctx, render_state_png, render_state_rgba8,
        showcase_shots,
    };
    use crate::error::AppError;
    use crate::scenes::all_shots;
    use calibr::view::ThemeMode;

    #[test]
    fn renders_a01_and_b01_headlessly_into_non_blank_pngs() -> Result<(), AppError> {
        let shots = all_shots()?;
        for target_id in ["A01_dark_bracket", "B01_startup_dark"] {
            let shot = shots
                .iter()
                .find(|s| s.id == target_id)
                .ok_or_else(|| AppError::Render(format!("missing {target_id}")))?;

            let (rgba, _metrics) = render_state_rgba8(&shot.state, 640, 400)?;
            assert_eq!(rgba.len(), 640 * 400 * 4);

            let distinct_colors: BTreeSet<[u8; 3]> = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .step_by(19)
                .map(|px| [px[0], px[1], px[2]])
                .collect();
            assert!(
                distinct_colors.len() > 8,
                "expected non-uniform pixels for {target_id}, got {}",
                distinct_colors.len()
            );

            let (png_bytes, _) = render_state_png(&shot.state, 640, 400)?;
            assert!(
                png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
                "expected PNG magic header for {target_id}"
            );
            assert!(png_bytes.len() > 1024);
        }
        Ok(())
    }

    #[test]
    fn renders_maker_and_drafting_drawing_profiles_headlessly() -> Result<(), AppError> {
        use crate::state::{StudioState, WorkspaceMode, WorkspaceProfile};

        let mut maker = StudioState::default();
        maker.set_profile(WorkspaceProfile::Maker);
        let (maker_png, _) = render_state_png(&maker, 640, 400)?;
        assert!(maker_png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(maker_png.len() > 1024);

        let mut drafting = StudioState::default();
        drafting.set_profile(WorkspaceProfile::Drafting2d);
        drafting.set_workspace(WorkspaceMode::Drawing);
        let (draft_png, _) = render_state_png(&drafting, 640, 400)?;
        assert!(draft_png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(draft_png.len() > 1024);

        Ok(())
    }

    #[test]
    fn showcase_shots_builds_36_symmetric_dark_and_light_pairs() -> Result<(), AppError> {
        let shots = showcase_shots()?;
        assert_eq!(shots.len(), SHOWCASE_FEATURES.len() * 2);
        assert_eq!(shots.len(), 36);

        let mut dark_slugs = BTreeSet::new();
        let mut light_slugs = BTreeSet::new();
        for shot in &shots {
            assert_eq!(shot.state.theme, shot.theme);
            assert_eq!(shot.state.scene.theme, shot.theme);
            if shot.slug == "assembly-exploded" {
                assert!(shot.state.exploded_view);
            }
            match shot.theme {
                ThemeMode::Dark => {
                    assert_eq!(shot.rel_path, format!("dark/{}.png", shot.slug));
                    assert!(dark_slugs.insert(shot.slug));
                }
                ThemeMode::Light => {
                    assert_eq!(shot.rel_path, format!("light/{}.png", shot.slug));
                    assert!(light_slugs.insert(shot.slug));
                }
            }
        }
        assert_eq!(dark_slugs, light_slugs);
        assert_eq!(dark_slugs.len(), 18);
        Ok(())
    }

    #[test]
    fn build_bundled_font_ctx_registers_bundled_and_bullet_fonts() {
        let mut font_ctx = build_bundled_font_ctx();
        let family_count = font_ctx.collection.family_names().count();
        assert!(
            family_count >= 3,
            "expected bundled Orlo Sans + Orlo Mono + bullet fonts to register, got {family_count} families"
        );
        assert!(
            font_ctx.collection.family_id("Orlo Sans").is_some(),
            "expected Orlo Sans to be registered in bundled FontContext"
        );
        assert!(
            font_ctx.collection.family_id("Orlo Mono").is_some(),
            "expected Orlo Mono to be registered in bundled FontContext"
        );
        assert!(
            font_ctx.collection.family_id("JetBrains Mono").is_none(),
            "JetBrains Mono should no longer be bundled"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn headless_visual_and_blitz_dom_layout_audit() -> Result<(), AppError> {
        use calibr_axp::StudioAction;

        use super::{
            DEFAULT_SHOT_HEIGHT, DEFAULT_SHOT_WIDTH, inspect_rendered_dom_rects,
            render_state_rgba8_scaled,
        };
        use crate::automation::ui_semantic_slug;
        use crate::components::tool_strip::{
            active_tool_groups, is_part_secondary_tool, is_sketch_secondary_tool,
        };
        use crate::state::{StudioState, WorkspaceMode, WorkspaceProfile};

        let assert_positive_rects =
            |rects: &std::collections::BTreeMap<String, [f32; 4]>, ids: &[&str], ctx: &str| {
                for &id in ids {
                    let rect = rects.get(id);
                    assert!(
                        rect.is_some(),
                        "{ctx}: expected element '{id}' in Blitz DOM, found keys {:?}",
                        rects.keys().collect::<Vec<_>>()
                    );
                    if let Some(r) = rect {
                        assert!(
                            r[2] > 0.0 && r[3] > 0.0,
                            "{ctx}: expected positive width & height for '{id}', got {r:?}"
                        );
                    }
                }
            };

        let count_distinct_rgb = |rgba: &[u8]| -> usize {
            rgba.as_chunks::<4>()
                .0
                .iter()
                .step_by(19)
                .map(|px| [px[0], px[1], px[2]])
                .collect::<BTreeSet<[u8; 3]>>()
                .len()
        };

        // 1. Blank startup + Start Hub screen: non-blank render + real Blitz DOM rects
        let hub_state = StudioState::with_start_hub();
        let (hub_rgba, hub_pw, hub_ph, _) = render_state_rgba8_scaled(&hub_state, 960, 600, 1.0)?;
        assert_eq!((hub_pw, hub_ph), (960, 600));
        assert_eq!(hub_rgba.len(), 960 * 600 * 4);
        assert!(
            count_distinct_rgb(&hub_rgba) > 8,
            "expected non-blank Start Hub render"
        );
        let hub_ids = [
            "hub.new.part",
            "hub.new.assembly",
            "hub.new.drawing",
            "hub.new.sheetmetal",
            "hub.new.surface",
            "hub.new.mesh",
            "hub.sample.mounting-bracket",
        ];
        let hub_rects = inspect_rendered_dom_rects(
            &hub_state,
            DEFAULT_SHOT_WIDTH,
            DEFAULT_SHOT_HEIGHT,
            1.0,
            &hub_ids,
        )?;
        assert_positive_rects(&hub_rects, &hub_ids, "start_hub");

        // 2. Blank Sketch -> Draw -> Extrude FeatureBuilder -> Apply E2E visual flow
        let mut flow = StudioState::with_start_hub();
        let res = flow.dispatch_action(&StudioAction::DocNew {
            workspace: "sketch".to_owned(),
        })?;
        assert!(res.ok);
        let res = flow.dispatch_action(&StudioAction::SketchDrawRect {
            min: [0.0, 0.0],
            max: [40.0, 30.0],
        })?;
        assert!(res.ok);

        let sketch_ids = [
            "topbar.file-menu",
            "rail.workspaces",
            "rail.part",
            "tool.finish-sketch",
            "tool.cancel-sketch",
            "tool.line",
            "tool.rect",
            "tool.circle",
            "tool.arc",
            "tool.dimension",
            "tool.constraint",
            "tool.sketch-more",
            "hud.fit",
            "hud.iso",
        ];
        let sketch_rects = inspect_rendered_dom_rects(
            &flow,
            DEFAULT_SHOT_WIDTH,
            DEFAULT_SHOT_HEIGHT,
            1.0,
            &sketch_ids,
        )?;
        assert_positive_rects(&sketch_rects, &sketch_ids, "sketch_draw");

        let res = flow.dispatch_action(&StudioAction::WorkspaceSet {
            workspace: "part".to_owned(),
        })?;
        assert!(res.ok);
        let res = flow.dispatch_action(&StudioAction::FeatureBuilderOpen {
            kind: "extrude".to_owned(),
        })?;
        assert!(res.ok);

        let fb_ids = ["feature.apply", "feature.close", "inspector.close"];
        let fb_rects = inspect_rendered_dom_rects(
            &flow,
            DEFAULT_SHOT_WIDTH,
            DEFAULT_SHOT_HEIGHT,
            1.0,
            &fb_ids,
        )?;
        assert_positive_rects(&fb_rects, &fb_ids, "feature_builder");

        let res = flow.dispatch_action(&StudioAction::FeatureBuilderApply)?;
        assert!(res.ok);
        assert_eq!(flow.bodies.len(), 1, "expected 1 solid body after Extrude");
        let (solid_rgba, solid_pw, solid_ph, _) = render_state_rgba8_scaled(&flow, 960, 600, 1.0)?;
        assert_eq!((solid_pw, solid_ph), (960, 600));
        assert_eq!(solid_rgba.len(), 960 * 600 * 4);
        assert!(
            count_distinct_rgb(&solid_rgba) > 8,
            "expected non-uniform rendered pixels after Extrude apply"
        );

        // 3. All Workspaces + Every Visible Row 2 Toolbar Button
        let mut ws_state = StudioState::blank();
        for mode in WorkspaceMode::ALL {
            let res = ws_state.dispatch_action(&StudioAction::WorkspaceSet {
                workspace: mode.label().to_owned(),
            })?;
            assert!(res.ok, "WorkspaceSet failed for {mode:?}");

            let mut wanted = vec![
                "topbar.file-menu".to_owned(),
                "rail.workspaces".to_owned(),
                "rail.part".to_owned(),
                "topbar.doc-tabs".to_owned(),
                "topbar.doc-new".to_owned(),
            ];
            if mode != WorkspaceMode::Sketch {
                wanted.push(format!("rail.{}", mode.switcher_slug()));
            }
            if mode == WorkspaceMode::Sim {
                ws_state.open_sim_setup_inspector();
                wanted.push("sim.browser".to_owned());
                wanted.push("sim.browser.mesh.more".to_owned());
                wanted.push("sim.browser.global-mesh".to_owned());
                wanted.push("sim.run_study".to_owned());
            } else if mode == WorkspaceMode::Sketch && ws_state.pending_sketch_plane_pick {
                wanted.push("tool.sketch-pick-prompt".to_owned());
                wanted.push("tool.cancel-sketch".to_owned());
            } else {
                let is_3col = ws_state.left_dock_open && ws_state.has_docked_inspector();
                let use_sketch_more = mode == WorkspaceMode::Sketch && is_3col;
                let use_part_more = mode == WorkspaceMode::Part
                    && ws_state.active_profile == WorkspaceProfile::Mcad
                    && ws_state.mesh_bodies.is_empty()
                    && is_3col;
                for group in active_tool_groups(
                    ws_state.active_profile,
                    ws_state.workspace,
                    !ws_state.mesh_bodies.is_empty(),
                ) {
                    for tool in *group {
                        if (use_sketch_more && is_sketch_secondary_tool(tool.label))
                            || (use_part_more && is_part_secondary_tool(tool.label))
                        {
                            continue;
                        }
                        let id = if tool.label == "Cancel" && mode == WorkspaceMode::Sketch {
                            "tool.cancel-sketch".to_owned()
                        } else {
                            format!("tool.{}", ui_semantic_slug(tool.label))
                        };
                        wanted.push(id);
                    }
                }
                if use_sketch_more {
                    wanted.push("tool.sketch-more".to_owned());
                } else if use_part_more {
                    wanted.push("tool.part-more".to_owned());
                }
            }
            let wanted_refs: Vec<&str> = wanted.iter().map(String::as_str).collect();
            let ws_rects = inspect_rendered_dom_rects(
                &ws_state,
                DEFAULT_SHOT_WIDTH,
                DEFAULT_SHOT_HEIGHT,
                1.0,
                &wanted_refs,
            )?;
            let ctx = format!("workspace_{}", mode.label());
            assert_positive_rects(&ws_rects, &wanted_refs, &ctx);
            if mode == WorkspaceMode::Part
                && !(ws_state.left_dock_open && ws_state.has_docked_inspector())
            {
                let more_rects = inspect_rendered_dom_rects(
                    &ws_state,
                    DEFAULT_SHOT_WIDTH,
                    DEFAULT_SHOT_HEIGHT,
                    1.0,
                    &["tool.part-more"],
                )?;
                assert!(
                    !more_rects
                        .get("tool.part-more")
                        .is_some_and(|r| r[2] > 0.5 && r[3] > 0.5),
                    "{ctx}: expected tool.part-more hidden in 2-col studio-body-left at {DEFAULT_SHOT_WIDTH}x{DEFAULT_SHOT_HEIGHT}"
                );
            }
        }

        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn bundled_orlo_font_used_without_system_fallback_across_studio_screens() -> Result<(), AppError>
    {
        use super::{
            DEFAULT_SHOT_HEIGHT, DEFAULT_SHOT_WIDTH, StudioState, all_shots,
            audit_rendered_font_usage,
        };

        let mut screens: Vec<(&str, StudioState)> = vec![
            ("start_hub", StudioState::with_start_hub()),
            ("default_bracket", crate::scenes::default_launch_state()),
        ];
        for shot in all_shots()? {
            if matches!(
                shot.id,
                "A03_light_sketch"
                    | "A11_light_drawing"
                    | "A16_dark_mold_draft"
                    | "A18_dark_assistant_chat"
            ) {
                screens.push((shot.id, shot.state));
            }
        }

        let mut total_mono_runs = 0_usize;
        for (name, state) in screens {
            let audit =
                audit_rendered_font_usage(&state, DEFAULT_SHOT_WIDTH, DEFAULT_SHOT_HEIGHT, 1.0)?;
            total_mono_runs += audit.mono_runs;
            assert!(
                audit.orlo_upright_runs > 0,
                "screen '{name}' shaped zero Orlo Sans runs (audit: {audit:?})"
            );
            assert!(
                audit.fallback_runs.is_empty(),
                "screen '{name}' fell back to non-bundled system font(s): {:?}",
                audit.fallback_runs
            );
            assert!(
                audit.missing_glyphs.is_empty(),
                "screen '{name}' emitted .notdef missing glyph(s): {:?}",
                audit.missing_glyphs
            );
        }
        assert!(
            total_mono_runs > 0,
            "expected bundled Orlo Mono to shape monospace runs across audited studio screens"
        );
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn headless_dom_layout_holds_at_min_and_laptop_sizes() -> Result<(), AppError> {
        use super::inspect_rendered_dom_rects;
        use crate::automation::ui_semantic_slug;
        use crate::components::tool_strip::{active_tool_groups, is_part_secondary_tool};
        use crate::state::StudioState;

        let state = StudioState::blank();
        let topbar_ids = vec![
            "topbar.file-menu".to_owned(),
            "topbar.doc-tabs".to_owned(),
            "topbar.doc-tab.0".to_owned(),
            "topbar.doc-new".to_owned(),
        ];

        for (width, height, scale) in [(1024_u32, 768_u32, 1.0_f32), (1280_u32, 720_u32, 1.5_f32)] {
            let collapsed = width <= 1024
                || (width <= 1599 && state.left_dock_open && state.has_docked_inspector());
            let mut wanted: Vec<String> = topbar_ids.clone();
            wanted.push("rail.workspaces".to_owned());
            wanted.push("rail.part".to_owned());
            for group in active_tool_groups(
                state.active_profile,
                state.workspace,
                !state.mesh_bodies.is_empty(),
            ) {
                for tool in *group {
                    if !collapsed || !is_part_secondary_tool(tool.label) {
                        wanted.push(format!("tool.{}", ui_semantic_slug(tool.label)));
                    }
                }
            }
            if collapsed {
                wanted.push("tool.part-more".to_owned());
            }
            wanted.push("hud.fit".to_owned());
            wanted.push("hud.iso".to_owned());
            let wanted_refs: Vec<&str> = wanted.iter().map(String::as_str).collect();

            let rects = inspect_rendered_dom_rects(&state, width, height, scale, &wanted_refs)?;
            for &id in &wanted_refs {
                let rect = rects.get(id);
                assert!(
                    rect.is_some(),
                    "{width}x{height}@{scale}x: missing semantic element '{id}'"
                );
                if let Some(r) = rect {
                    assert!(
                        r[2].is_finite() && r[3].is_finite() && r[2] > 0.0 && r[3] > 0.0,
                        "{width}x{height}@{scale}x: expected positive finite size for '{id}', got {r:?}"
                    );
                }
            }
            if !collapsed {
                let more_rects =
                    inspect_rendered_dom_rects(&state, width, height, scale, &["tool.part-more"])?;
                assert!(
                    !more_rects
                        .get("tool.part-more")
                        .is_some_and(|r| r[2] > 0.5 && r[3] > 0.5),
                    "{width}x{height}@{scale}x: expected tool.part-more hidden in studio-body-left"
                );
            }

            for id in &topbar_ids {
                if let Some(r) = rects.get(id.as_str()) {
                    assert!(
                        r[0] >= 0.0 && r[0] + r[2] <= width as f32 + 1.0,
                        "{width}x{height}@{scale}x: topbar control '{id}' clipped horizontally: {r:?}"
                    );
                    assert!(
                        r[3] <= 48.0,
                        "{width}x{height}@{scale}x: topbar control '{id}' exceeded top-bar height: {r:?}"
                    );
                }
            }
        }

        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn headless_dom_scales_with_ui_zoom_presets() -> Result<(), AppError> {
        use super::inspect_rendered_dom_rects;
        use crate::state::StudioState;

        let wanted = ["status.ui-zoom", "topbar.file-menu"];
        let mut heights = Vec::new();

        for zoom in [90_u16, 100_u16, 125_u16] {
            let mut state = StudioState::blank();
            state.ui_zoom_percent = zoom;
            let rects = inspect_rendered_dom_rects(&state, 1280, 720, 1.0, &wanted)?;

            let mut zoom_heights = [0.0_f32; 2];
            for (idx, &id) in wanted.iter().enumerate() {
                let Some(r) = rects.get(id) else {
                    return Err(AppError::Cli(format!(
                        "ui_zoom={zoom}%: missing semantic element '{id}'"
                    )));
                };
                assert!(
                    r[2].is_finite() && r[3].is_finite() && r[2] > 0.0 && r[3] > 0.0,
                    "ui_zoom={zoom}%: expected positive finite size for '{id}', got {r:?}"
                );
                zoom_heights[idx] = r[3];
            }
            heights.push(zoom_heights);
        }

        assert!(
            heights[0][0] < heights[1][0] && heights[1][0] < heights[2][0],
            "expected status.ui-zoom height to increase with zoom: {:?}",
            heights
        );
        assert!(
            heights[0][1] < heights[1][1] && heights[1][1] < heights[2][1],
            "expected topbar.file-menu height to increase with zoom: {:?}",
            heights
        );

        let mut state_125 = StudioState::blank();
        state_125.ui_zoom_percent = 125;
        let topbar_ids = [
            "topbar.file-menu",
            "topbar.doc-tabs",
            "topbar.doc-tab.0",
            "topbar.doc-new",
            "topbar.undo",
            "topbar.redo",
            "topbar.search",
            "topbar.assistant",
            "topbar.zen",
        ];
        let mut wanted_125 = Vec::with_capacity(topbar_ids.len() + 3);
        wanted_125.extend_from_slice(&topbar_ids);
        wanted_125.push("rail.workspaces");
        wanted_125.push("rail.part");
        wanted_125.push("status.ui-zoom");
        let rects_125 = inspect_rendered_dom_rects(&state_125, 1280, 720, 1.0, &wanted_125)?;
        for &id in &topbar_ids {
            let Some(r) = rects_125.get(id) else {
                return Err(AppError::Cli(format!(
                    "1280x720@125%: missing topbar element '{id}'"
                )));
            };
            assert!(
                r[0].is_finite()
                    && r[1].is_finite()
                    && r[2].is_finite()
                    && r[3].is_finite()
                    && r[2] > 0.0
                    && r[3] > 0.0,
                "1280x720@125%: expected positive finite rect for '{id}', got {r:?}"
            );
            assert!(
                r[0] + r[2] <= 1280.0 + 1.0,
                "1280x720@125%: topbar element '{id}' overflowed 1280px width: {r:?}"
            );
        }
        let Some(zoom_rect) = rects_125.get("status.ui-zoom") else {
            return Err(AppError::Cli(
                "1280x720@125%: missing 'status.ui-zoom'".to_owned(),
            ));
        };
        assert!(
            zoom_rect[2].is_finite()
                && zoom_rect[3].is_finite()
                && zoom_rect[2] > 0.0
                && zoom_rect[3] >= 24.0,
            "1280x720@125%: expected status.ui-zoom height >= 24.0, got {zoom_rect:?}"
        );

        let compact_wanted = [
            "status.ui-zoom",
            "topbar.file-menu",
            "rail.workspaces",
            "rail.part",
            "hud.fit",
        ];
        let rects_compact =
            inspect_rendered_dom_rects(&state_125, 1024, 640, 1.0, &compact_wanted)?;
        for &id in &compact_wanted {
            let Some(r) = rects_compact.get(id) else {
                return Err(AppError::Cli(format!(
                    "1024x640@125%: missing semantic element '{id}'"
                )));
            };
            assert!(
                r[0].is_finite()
                    && r[1].is_finite()
                    && r[2].is_finite()
                    && r[3].is_finite()
                    && r[2] > 0.0
                    && r[3] > 0.0,
                "1024x640@125%: expected positive finite rect for '{id}', got {r:?}"
            );
        }

        Ok(())
    }
}
