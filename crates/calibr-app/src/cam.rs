//! Interactive CNC CAM Workbench state, 3D toolpath backplot segments,
//! dexel stock removal preview meshes, and G-code post-processing for Calibr Studio.

use cadr::brep::TessellationLod;
use calibr::cam::{
    AdaptivePocketConfig, BrepMachiningFeatures, CamProgram, CollisionReport, Contour2dConfig,
    ContourSide, DexelGrid, DrillCycleConfig, DrillHole, GcodeLintReport, GcodeSummary,
    GougeReport, MachiningPlane, ParallelFinishConfig, PostDialect, StockSpec, ToolKind, ToolMove,
    ToolSpec, ToolpathOperation, TriangleSurface, WorkCoordinateSystem, WorkOffset,
    check_toolpath_collisions, extract_brep_machining_features, generate_adaptive_pocket,
    generate_contour_2d, generate_drill_cycles, generate_parallel_surface_finish,
    lint_gcode_safety, post_process_gcode, validate_gcode, verify_toolpath_gouges,
};
use calibr::view::{OverlayLine3d, OverlayMesh3d, ToolpathMoveKind, ToolpathSegment3d};
use serde::{Deserialize, Serialize};

use crate::error::AppError;
use crate::state::{InspectorPanel, StudioState, WorkspaceMode};

/// Supported CAM operation types configurable in `InspectorPanel::CamSetup`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CamOpKind {
    /// 2.5D cutter-compensated contour profiling.
    Contour2d,
    /// 2.5D constant-engagement adaptive pocket clearing.
    AdaptivePocket,
    /// Spot or peck drilling canned cycle (`G81`/`G83`).
    Drill,
    /// 3-axis parallel ball-endmill surface finishing.
    ParallelFinish,
}

impl CamOpKind {
    /// Human-readable operation kind label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Contour2d => "2D Contour",
            Self::AdaptivePocket => "Adaptive Pocket",
            Self::Drill => "Drill Cycle",
            Self::ParallelFinish => "Parallel Finish",
        }
    }
}

/// Editable CAM operation entry stored in [`CamWorkbenchState`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CamOpEntry {
    /// Stable operation entry identifier.
    pub id: u64,
    /// User-visible operation name.
    pub name: String,
    /// Machining operation kind.
    pub kind: CamOpKind,
    /// Assigned tool station ID from `CamWorkbenchState::tools`.
    pub tool_id: u32,
    /// Whether this operation is included when generating toolpaths.
    pub enabled: bool,
    /// Axial stepdown per pass in millimeters.
    pub stepdown_mm: f64,
    /// Radial stepover in millimeters (pocket & parallel finish).
    pub stepover_mm: f64,
    /// Radial or surface stock allowance in millimeters.
    pub stock_to_leave_mm: f64,
    /// Parallel finishing scan angle in degrees.
    pub scan_angle_deg: f64,
    /// Optional peck depth for drilling cycles in millimeters.
    pub peck_depth_mm: Option<f64>,
    /// Cutter compensation side for 2D contour operations.
    pub contour_side: ContourSide,
}

/// Interactive CAM Workbench state stored on [`StudioState`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CamWorkbenchState {
    /// Active segmented tab inside `InspectorPanel::CamSetup` (`"Setup"|"Tools"|"Operations"|"Post"`).
    pub tab: String,
    /// Configured raw stock geometry.
    pub stock: StockSpec,
    /// When `true`, user manually customized stock bounds and auto-fit will not overwrite them.
    pub stock_manual: bool,
    /// Work coordinate system datum (`G54`..`G59`, origin).
    pub wcs: WorkCoordinateSystem,
    /// Safe rapid clearance Z height in millimeters.
    pub safe_z_mm: f64,
    /// Tool magazine / library available to operations.
    pub tools: Vec<ToolSpec>,
    /// Zero-based selected tool index inside `tools`.
    pub selected_tool_idx: usize,
    /// Ordered CAM operation queue.
    pub operations: Vec<CamOpEntry>,
    /// Zero-based selected operation index inside `operations`.
    pub selected_op_idx: usize,
    /// Monotonic operation ID allocator.
    pub next_op_id: u64,
    /// Most recently generated CAM program.
    pub program: Option<CamProgram>,
    /// Most recently simulated uniform 2D dexel stock removal grid.
    pub dexel_grid: Option<DexelGrid>,
    /// Whether to display 3D toolpath backplot overlay lines in the viewport.
    pub show_backplot: bool,
    /// Whether to display translucent dexel/stock preview mesh in the viewport.
    pub show_dexel_preview: bool,
    /// Active CNC controller dialect for G-code post-processing.
    pub dialect: PostDialect,
    /// Post-processed G-code text.
    pub gcode_text: String,
    /// Lexical/modal validation summary for `gcode_text`.
    pub gcode_summary: Option<GcodeSummary>,
    /// Safety lint report for `gcode_text`.
    pub gcode_lint: Option<GcodeLintReport>,
    /// Dexel gouge check report against target B-Rep surface.
    pub gouge_report: Option<GougeReport>,
    /// Holder/shank/rapid collision report against target B-Rep surface.
    pub collision_report: Option<CollisionReport>,
    /// Total toolpath length across operations in millimeters.
    pub toolpath_length_mm: f64,
    /// Estimated machining cycle time in minutes.
    pub cycle_time_min: f64,
    /// Latest extracted B-Rep machining features (outer loop, pockets, holes).
    pub extracted_features: Option<BrepMachiningFeatures>,
    /// Status summary string displayed in `CamSetup`.
    pub status: Option<String>,
    /// Most recent CAM generation or simulation error message.
    pub error: Option<String>,
}

/// Warning message shown when posting CNC G-code is requested before dexel gouge/collision verification passes.
pub const CAM_POST_VERIFY_GATE_MSG: &str = "Run Simulate & Verify (0 gouges) before posting G-Code";

impl CamWorkbenchState {
    /// Returns `true` when dexel stock simulation has run with zero gouges and zero collisions.
    #[must_use]
    pub fn is_verified_for_post(&self) -> bool {
        self.dexel_grid.is_some()
            && self.gouge_report.as_ref().is_some_and(|g| g.passed)
            && self.collision_report.as_ref().is_none_or(|c| c.passed)
    }
}

impl Default for CamWorkbenchState {
    fn default() -> Self {
        Self {
            tab: "Setup".to_owned(),
            stock: StockSpec::BoxStock {
                min_mm: [-2.0, -2.0, -1.0],
                max_mm: [62.0, 42.0, 21.0],
            },
            stock_manual: false,
            wcs: WorkCoordinateSystem::default(),
            safe_z_mm: 30.0,
            tools: default_tool_library(),
            selected_tool_idx: 0,
            operations: Vec::new(),
            selected_op_idx: 0,
            next_op_id: 1,
            program: None,
            dexel_grid: None,
            show_backplot: true,
            show_dexel_preview: true,
            dialect: PostDialect::Fanuc,
            gcode_text: String::new(),
            gcode_summary: None,
            gcode_lint: None,
            gouge_report: None,
            collision_report: None,
            toolpath_length_mm: 0.0,
            cycle_time_min: 0.0,
            extracted_features: None,
            status: None,
            error: None,
        }
    }
}

fn default_tool_library() -> Vec<ToolSpec> {
    vec![
        ToolSpec::flat_endmill(1, 6.0, 20.0, 12_000.0, 800.0, 280.0),
        ToolSpec::ball_endmill(2, 6.0, 20.0, 14_000.0, 900.0, 300.0),
        ToolSpec::twist_drill(3, 5.0, 25.0, 6_000.0, 240.0),
        ToolSpec::bull_nose_endmill(4, 8.0, 24.0, 1.0, 11_000.0, 950.0, 320.0),
    ]
}

/// Parses a post-processor dialect slug (`"fanuc"`, `"haas"`, `"siemens"`, `"grbl"`, `"linuxcnc"`).
pub(crate) fn parse_post_dialect(raw: &str) -> Result<PostDialect, AppError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "fanuc" => Ok(PostDialect::Fanuc),
        "haas" => Ok(PostDialect::Haas),
        "siemens" => Ok(PostDialect::Siemens),
        "grbl" => Ok(PostDialect::Grbl),
        "linuxcnc" | "linux_cnc" => Ok(PostDialect::LinuxCnc),
        other => Err(AppError::Cli(format!(
            "unknown CAM post dialect '{other}'; expected fanuc, haas, siemens, grbl, or linuxcnc"
        ))),
    }
}

/// Returns the canonical UI label for `dialect`.
#[must_use]
pub const fn post_dialect_label(dialect: PostDialect) -> &'static str {
    match dialect {
        PostDialect::Fanuc => "Fanuc",
        PostDialect::Haas => "Haas",
        PostDialect::Siemens => "Siemens",
        PostDialect::Grbl => "Grbl",
        PostDialect::LinuxCnc => "LinuxCNC",
    }
}

/// Returns the canonical UI label for `offset`.
#[must_use]
pub const fn work_offset_label(offset: WorkOffset) -> &'static str {
    match offset {
        WorkOffset::G54 => "G54",
        WorkOffset::G55 => "G55",
        WorkOffset::G56 => "G56",
        WorkOffset::G57 => "G57",
        WorkOffset::G58 => "G58",
        WorkOffset::G59 => "G59",
    }
}

/// Parses a WCS offset slug (`"G54"`..`"G59"`).
pub(crate) fn parse_work_offset(raw: &str) -> Result<WorkOffset, AppError> {
    match raw.trim().to_ascii_uppercase().as_str() {
        "G54" => Ok(WorkOffset::G54),
        "G55" => Ok(WorkOffset::G55),
        "G56" => Ok(WorkOffset::G56),
        "G57" => Ok(WorkOffset::G57),
        "G58" => Ok(WorkOffset::G58),
        "G59" => Ok(WorkOffset::G59),
        other => Err(AppError::Cli(format!(
            "unknown work offset '{other}'; expected G54..G59"
        ))),
    }
}

/// Converts a generated [`CamProgram`] into 3D [`ToolpathSegment3d`] backplot primitives
/// distinguishing rapid, feed, and plunge moves (subdividing circular arcs cleanly).
#[must_use]
pub fn build_cam_toolpath_segments(program: &CamProgram) -> Vec<ToolpathSegment3d> {
    let mut out = Vec::new();
    for op in &program.operations {
        let mut cursor = [0.0, 0.0, op.safe_z_mm];
        let mut has_cursor = false;
        for mv in &op.moves {
            match *mv {
                ToolMove::Rapid { target, .. } => {
                    if has_cursor {
                        out.push(ToolpathSegment3d {
                            start: cursor,
                            end: target,
                            kind: ToolpathMoveKind::Rapid,
                        });
                    }
                    cursor = target;
                    has_cursor = true;
                }
                ToolMove::Linear { target, .. } => {
                    if has_cursor {
                        let dz = target[2] - cursor[2];
                        let dxy = (target[0] - cursor[0]).hypot(target[1] - cursor[1]);
                        let kind = if dz < -1.0e-4 && dxy <= 0.25 * (-dz) {
                            ToolpathMoveKind::Plunge
                        } else {
                            ToolpathMoveKind::Feed
                        };
                        out.push(ToolpathSegment3d {
                            start: cursor,
                            end: target,
                            kind,
                        });
                    }
                    cursor = target;
                    has_cursor = true;
                }
                ToolMove::ArcCw {
                    target,
                    center_offset,
                    ..
                } => {
                    if has_cursor {
                        push_arc_segments(cursor, target, center_offset, true, &mut out);
                    }
                    cursor = target;
                    has_cursor = true;
                }
                ToolMove::ArcCcw {
                    target,
                    center_offset,
                    ..
                } => {
                    if has_cursor {
                        push_arc_segments(cursor, target, center_offset, false, &mut out);
                    }
                    cursor = target;
                    has_cursor = true;
                }
                ToolMove::DrillCycle {
                    x,
                    y,
                    z_bottom,
                    retract_z,
                    ..
                } => {
                    let top = [x, y, retract_z];
                    let bot = [x, y, z_bottom];
                    if has_cursor {
                        out.push(ToolpathSegment3d {
                            start: cursor,
                            end: top,
                            kind: ToolpathMoveKind::Rapid,
                        });
                    }
                    out.push(ToolpathSegment3d {
                        start: top,
                        end: bot,
                        kind: ToolpathMoveKind::Plunge,
                    });
                    out.push(ToolpathSegment3d {
                        start: bot,
                        end: top,
                        kind: ToolpathMoveKind::Rapid,
                    });
                    cursor = top;
                    has_cursor = true;
                }
            }
        }
    }
    out
}

fn push_arc_segments(
    start: [f64; 3],
    end: [f64; 3],
    center_offset: [f64; 2],
    cw: bool,
    out: &mut Vec<ToolpathSegment3d>,
) {
    let cx = start[0] + center_offset[0];
    let cy = start[1] + center_offset[1];
    let r = (start[0] - cx).hypot(start[1] - cy);
    if r <= 1.0e-6 {
        out.push(ToolpathSegment3d {
            start,
            end,
            kind: ToolpathMoveKind::Feed,
        });
        return;
    }
    let a0 = (start[1] - cy).atan2(start[0] - cx);
    let a1 = (end[1] - cy).atan2(end[0] - cx);
    let mut sweep = a1 - a0;
    if cw {
        while sweep >= 0.0 {
            sweep -= std::f64::consts::TAU;
        }
    } else {
        while sweep <= 0.0 {
            sweep += std::f64::consts::TAU;
        }
    }
    let steps = 12_usize;
    let mut prev = start;
    for s in 1..=steps {
        let frac = (s as f64) / (steps as f64);
        let next = if s == steps {
            end
        } else {
            let ang = a0 + frac * sweep;
            [
                cx + r * ang.cos(),
                cy + r * ang.sin(),
                start[2] + frac * (end[2] - start[2]),
            ]
        };
        out.push(ToolpathSegment3d {
            start: prev,
            end: next,
            kind: ToolpathMoveKind::Feed,
        });
        prev = next;
    }
}

/// Builds a translucent 3D [`OverlayMesh3d`] representing a simulated [`DexelGrid`] stock heightfield.
#[must_use]
pub fn build_dexel_preview_mesh(grid: &DexelGrid) -> OverlayMesh3d {
    let mut positions: Vec<[f64; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<[u32; 3]> = Vec::new();

    let push_quad = |p0: [f64; 3],
                     p1: [f64; 3],
                     p2: [f64; 3],
                     p3: [f64; 3],
                     n: [f32; 3],
                     positions: &mut Vec<[f64; 3]>,
                     normals: &mut Vec<[f32; 3]>,
                     indices: &mut Vec<[u32; 3]>| {
        if let Ok(base) = u32::try_from(positions.len()) {
            positions.extend_from_slice(&[p0, p1, p2, p3]);
            normals.extend_from_slice(&[n, n, n, n]);
            indices.push([base, base + 1, base + 2]);
            indices.push([base, base + 2, base + 3]);
        }
    };

    for iy in 0..grid.ny {
        for ix in 0..grid.nx {
            let idx = iy * grid.nx + ix;
            if grid.active_mask[idx] < 0.5 {
                continue;
            }
            let zt = grid.z_top[idx];
            let zb = grid.z_bottom[idx];
            if zt <= zb + 1.0e-4 {
                continue;
            }
            let x0 = grid.origin_xy[0] + (ix as f64) * grid.dx_mm;
            let x1 = x0 + grid.dx_mm;
            let y0 = grid.origin_xy[1] + (iy as f64) * grid.dy_mm;
            let y1 = y0 + grid.dy_mm;

            // Top dexel cap.
            push_quad(
                [x0, y0, zt],
                [x1, y0, zt],
                [x1, y1, zt],
                [x0, y1, zt],
                [0.0, 0.0, 1.0],
                &mut positions,
                &mut normals,
                &mut indices,
            );

            // Side step walls where neighboring dexel height is lower or inactive.
            let neighbor_z = |nx_i: isize, ny_i: isize| -> f64 {
                if nx_i < 0 || ny_i < 0 || nx_i >= grid.nx as isize || ny_i >= grid.ny as isize {
                    return zb;
                }
                let nidx = (ny_i as usize) * grid.nx + (nx_i as usize);
                if grid.active_mask[nidx] < 0.5 {
                    zb
                } else {
                    grid.z_top[nidx].max(zb)
                }
            };

            let z_left = neighbor_z(ix as isize - 1, iy as isize);
            if zt > z_left + 1.0e-3 {
                push_quad(
                    [x0, y1, z_left],
                    [x0, y0, z_left],
                    [x0, y0, zt],
                    [x0, y1, zt],
                    [-1.0, 0.0, 0.0],
                    &mut positions,
                    &mut normals,
                    &mut indices,
                );
            }
            let z_right = neighbor_z(ix as isize + 1, iy as isize);
            if zt > z_right + 1.0e-3 {
                push_quad(
                    [x1, y0, z_right],
                    [x1, y1, z_right],
                    [x1, y1, zt],
                    [x1, y0, zt],
                    [1.0, 0.0, 0.0],
                    &mut positions,
                    &mut normals,
                    &mut indices,
                );
            }
            let z_front = neighbor_z(ix as isize, iy as isize - 1);
            if zt > z_front + 1.0e-3 {
                push_quad(
                    [x0, y0, z_front],
                    [x1, y0, z_front],
                    [x1, y0, zt],
                    [x0, y0, zt],
                    [0.0, -1.0, 0.0],
                    &mut positions,
                    &mut normals,
                    &mut indices,
                );
            }
            let z_back = neighbor_z(ix as isize, iy as isize + 1);
            if zt > z_back + 1.0e-3 {
                push_quad(
                    [x1, y1, z_back],
                    [x0, y1, z_back],
                    [x0, y1, zt],
                    [x1, y1, zt],
                    [0.0, 1.0, 0.0],
                    &mut positions,
                    &mut normals,
                    &mut indices,
                );
            }
        }
    }

    OverlayMesh3d {
        positions,
        normals,
        indices,
        color: [0.22, 0.66, 0.92, 0.34],
    }
}

type StockQuadFace = ([f64; 3], [f64; 3], [f64; 3], [f64; 3], [f32; 3]);

fn build_stock_box_preview_mesh(stock: &StockSpec) -> Option<OverlayMesh3d> {
    let Ok((bmin, bmax)) = stock.bounds_mm() else {
        return None;
    };
    let [x0, y0, z0] = bmin;
    let [x1, y1, z1] = bmax;
    let faces: [StockQuadFace; 6] = [
        (
            [x0, y0, z0],
            [x0, y1, z0],
            [x1, y1, z0],
            [x1, y0, z0],
            [0.0, 0.0, -1.0],
        ),
        (
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
            [0.0, 0.0, 1.0],
        ),
        (
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y0, z1],
            [x0, y0, z1],
            [0.0, -1.0, 0.0],
        ),
        (
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y1, z1],
            [x1, y1, z1],
            [0.0, 1.0, 0.0],
        ),
        (
            [x0, y1, z0],
            [x0, y0, z0],
            [x0, y0, z1],
            [x0, y1, z1],
            [-1.0, 0.0, 0.0],
        ),
        (
            [x1, y0, z0],
            [x1, y1, z0],
            [x1, y1, z1],
            [x1, y0, z1],
            [1.0, 0.0, 0.0],
        ),
    ];
    let mut positions = Vec::with_capacity(24);
    let mut normals = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(12);
    for (p0, p1, p2, p3, n) in faces {
        let base = positions.len() as u32;
        positions.extend_from_slice(&[p0, p1, p2, p3]);
        normals.extend_from_slice(&[n, n, n, n]);
        indices.push([base, base + 1, base + 2]);
        indices.push([base, base + 2, base + 3]);
    }
    Some(OverlayMesh3d {
        positions,
        normals,
        indices,
        color: [0.35, 0.65, 0.90, 0.18],
    })
}

fn push_stock_wireframe(stock: &StockSpec, out: &mut Vec<OverlayLine3d>) {
    let Ok((bmin, bmax)) = stock.bounds_mm() else {
        return;
    };
    let [x0, y0, z0] = bmin;
    let [x1, y1, z1] = bmax;
    let color = [0.40_f32, 0.72, 0.95, 0.65];
    let edges = [
        ([x0, y0, z0], [x1, y0, z0]),
        ([x1, y0, z0], [x1, y1, z0]),
        ([x1, y1, z0], [x0, y1, z0]),
        ([x0, y1, z0], [x0, y0, z0]),
        ([x0, y0, z1], [x1, y0, z1]),
        ([x1, y0, z1], [x1, y1, z1]),
        ([x1, y1, z1], [x0, y1, z1]),
        ([x0, y1, z1], [x0, y0, z1]),
        ([x0, y0, z0], [x0, y0, z1]),
        ([x1, y0, z0], [x1, y0, z1]),
        ([x1, y1, z0], [x1, y1, z1]),
        ([x0, y1, z0], [x0, y1, z1]),
    ];
    for (start, end) in edges {
        out.push(OverlayLine3d { start, end, color });
    }
}

impl StudioState {
    /// Opens `InspectorPanel::CamSetup`, extracts B-Rep machining features, and refreshes overlays.
    pub fn open_cam_setup(&mut self) {
        if self.exploded_view || self.inspector == InspectorPanel::ExplodedView {
            self.close_explode_panel();
        }
        self.inspector = InspectorPanel::CamSetup;
        self.sync_cam_from_eval(false);
        self.refresh_cam_overlays();
    }

    /// Extracts B-Rep contour/pocket/hole features from the active evaluated body and seeds default
    /// stock bounds and CAM operations when empty (or when `force_reset_ops` is `true`).
    pub fn sync_cam_from_eval(&mut self, force_reset_ops: bool) {
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene();
        }
        let Some(eval) = self.last_eval.as_ref() else {
            self.cam.extracted_features = None;
            return;
        };
        let Some(body_state) = eval.bodies.values().next() else {
            self.cam.extracted_features = None;
            return;
        };
        let Ok(features) =
            extract_brep_machining_features(&body_state.solid.model, body_state.solid.solid)
        else {
            self.cam.extracted_features = None;
            return;
        };
        let (bmin, bmax) = body_state.mass.bounding_box;
        if !self.cam.stock_manual {
            self.cam.stock = StockSpec::BoxStock {
                min_mm: [bmin[0] - 2.0, bmin[1] - 2.0, features.z_bottom_mm - 1.0],
                max_mm: [bmax[0] + 2.0, bmax[1] + 2.0, features.z_top_mm + 1.0],
            };
            self.cam.safe_z_mm = features.z_top_mm + 10.0;
        }

        if self.cam.operations.is_empty() || force_reset_ops {
            let mut ops = Vec::new();
            let mut next_id = 1_u64;
            ops.push(CamOpEntry {
                id: next_id,
                name: "2.5D Outer Contour".to_owned(),
                kind: CamOpKind::Contour2d,
                tool_id: 1,
                enabled: true,
                stepdown_mm: 2.0,
                stepover_mm: 2.4,
                stock_to_leave_mm: 0.2,
                scan_angle_deg: 0.0,
                peck_depth_mm: None,
                contour_side: ContourSide::Outer,
            });
            next_id += 1;

            if !features.pockets.is_empty() {
                ops.push(CamOpEntry {
                    id: next_id,
                    name: "Adaptive Pocket".to_owned(),
                    kind: CamOpKind::AdaptivePocket,
                    tool_id: 1,
                    enabled: true,
                    stepdown_mm: 2.0,
                    stepover_mm: 2.4,
                    stock_to_leave_mm: 0.1,
                    scan_angle_deg: 0.0,
                    peck_depth_mm: None,
                    contour_side: ContourSide::Inner,
                });
                next_id += 1;
            }

            if !features.holes.is_empty() {
                ops.push(CamOpEntry {
                    id: next_id,
                    name: "Drill Holes".to_owned(),
                    kind: CamOpKind::Drill,
                    tool_id: 3,
                    enabled: true,
                    stepdown_mm: 2.0,
                    stepover_mm: 2.0,
                    stock_to_leave_mm: 0.0,
                    scan_angle_deg: 0.0,
                    peck_depth_mm: Some(4.0),
                    contour_side: ContourSide::Inner,
                });
                next_id += 1;
            }

            ops.push(CamOpEntry {
                id: next_id,
                name: "3-Axis Parallel Finish".to_owned(),
                kind: CamOpKind::ParallelFinish,
                tool_id: 2,
                enabled: true,
                stepdown_mm: 2.0,
                stepover_mm: 2.4,
                stock_to_leave_mm: 0.0,
                scan_angle_deg: 0.0,
                peck_depth_mm: None,
                contour_side: ContourSide::Outer,
            });
            next_id += 1;

            self.cam.operations = ops;
            self.cam.next_op_id = next_id;
            self.cam.selected_op_idx = 0;
        }
        self.cam.extracted_features = Some(features);
    }

    /// Appends a new operation of `kind` to the CAM operation queue.
    pub fn add_cam_operation(&mut self, kind: CamOpKind) {
        let id = self.cam.next_op_id;
        self.cam.next_op_id = self.cam.next_op_id.saturating_add(1);
        let default_tool_id = match kind {
            CamOpKind::Contour2d | CamOpKind::AdaptivePocket => self
                .cam
                .tools
                .iter()
                .find(|t| matches!(t.kind, ToolKind::FlatEndMill | ToolKind::BullNoseEndMill))
                .map_or(1, |t| t.id),
            CamOpKind::Drill => self
                .cam
                .tools
                .iter()
                .find(|t| t.kind == ToolKind::TwistDrill)
                .map_or(3, |t| t.id),
            CamOpKind::ParallelFinish => self
                .cam
                .tools
                .iter()
                .find(|t| t.kind == ToolKind::BallEndMill)
                .map_or(2, |t| t.id),
        };
        let entry = CamOpEntry {
            id,
            name: format!("{} #{id}", kind.label()),
            kind,
            tool_id: default_tool_id,
            enabled: true,
            stepdown_mm: 2.0,
            stepover_mm: 2.4,
            stock_to_leave_mm: if kind == CamOpKind::ParallelFinish {
                0.0
            } else {
                0.2
            },
            scan_angle_deg: 0.0,
            peck_depth_mm: (kind == CamOpKind::Drill).then_some(4.0),
            contour_side: if kind == CamOpKind::AdaptivePocket {
                ContourSide::Inner
            } else {
                ContourSide::Outer
            },
        };
        self.cam.operations.push(entry);
        self.cam.selected_op_idx = self.cam.operations.len().saturating_sub(1);
    }

    /// Appends a new cutting tool to the CAM tool library and selects it.
    pub fn add_cam_tool(&mut self, kind: ToolKind) {
        let next_id = self
            .cam
            .tools
            .iter()
            .map(|t| t.id)
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        let tool = match kind {
            ToolKind::FlatEndMill => {
                ToolSpec::flat_endmill(next_id, 6.0, 20.0, 12_000.0, 800.0, 280.0)
            }
            ToolKind::BallEndMill => {
                ToolSpec::ball_endmill(next_id, 6.0, 20.0, 14_000.0, 900.0, 300.0)
            }
            ToolKind::BullNoseEndMill => {
                ToolSpec::bull_nose_endmill(next_id, 8.0, 24.0, 1.0, 11_000.0, 950.0, 320.0)
            }
            ToolKind::TwistDrill => ToolSpec::twist_drill(next_id, 5.0, 25.0, 6_000.0, 240.0),
            ToolKind::LatheTurningInsert => ToolSpec::lathe_insert(next_id, 0.4, 2_000.0, 200.0),
        };
        self.cam.tools.push(tool);
        self.cam.selected_tool_idx = self.cam.tools.len().saturating_sub(1);
    }

    /// Generates toolpaths for all enabled operations in [`CamWorkbenchState`], post-processes
    /// G-code using `self.cam.dialect`, and updates 3D viewport backplot overlays.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no 3D body is evaluated, no operations are enabled, or CAM
    /// generation fails.
    pub fn generate_cam_workbench_program(&mut self) -> Result<(), AppError> {
        self.sync_cam_from_eval(false);
        let eval = self.last_eval.as_deref().ok_or_else(|| {
            AppError::Render("no evaluated 3D bodies available for CAM generation".to_owned())
        })?;
        let body_state = eval.bodies.values().next().ok_or_else(|| {
            AppError::Render("no evaluated 3D bodies available for CAM generation".to_owned())
        })?;
        let features =
            extract_brep_machining_features(&body_state.solid.model, body_state.solid.solid)
                .map_err(|e| AppError::Render(e.to_string()))?;
        let surface = TriangleSurface::from_brep_solid(
            &body_state.solid.model,
            body_state.solid.solid,
            TessellationLod::Fine,
        )
        .map_err(|e| AppError::Render(e.to_string()))?;
        let (bmin, bmax) = body_state.mass.bounding_box;
        let span_xy = (bmax[0] - bmin[0])
            .abs()
            .max((bmax[1] - bmin[1]).abs())
            .max(1.0);
        let safe_z = self.cam.safe_z_mm.max(features.z_top_mm + 2.0);

        let mut built_ops: Vec<ToolpathOperation> = Vec::new();
        for entry in &self.cam.operations {
            if !entry.enabled {
                continue;
            }
            let tool = self
                .cam
                .tools
                .iter()
                .find(|t| t.id == entry.tool_id)
                .cloned()
                .or_else(|| self.cam.tools.first().cloned())
                .ok_or_else(|| AppError::Render("CAM tool library is empty".to_owned()))?;

            match entry.kind {
                CamOpKind::Contour2d => {
                    let op = generate_contour_2d(
                        &tool,
                        &Contour2dConfig {
                            name: entry.name.clone(),
                            profile_xy: features.outer_profile_xy.clone(),
                            side: entry.contour_side,
                            top_z_mm: features.z_top_mm,
                            bottom_z_mm: features.z_bottom_mm,
                            safe_z_mm: safe_z,
                            stepdown_mm: entry.stepdown_mm.max(0.1),
                            lead_radius_mm: (tool.diameter_mm * 0.5).max(0.5),
                            stock_to_leave_mm: entry.stock_to_leave_mm.max(0.0),
                        },
                    )
                    .map_err(|e| AppError::Render(e.to_string()))?;
                    built_ops.push(op);
                }
                CamOpKind::AdaptivePocket => {
                    if features.pockets.is_empty() {
                        return Err(AppError::Render(
                            "no pocket features detected in active B-Rep solid".to_owned(),
                        ));
                    }
                    for (p_idx, pocket) in features.pockets.iter().enumerate() {
                        if pocket.bottom_z_mm >= pocket.top_z_mm - 1.0e-3 {
                            continue;
                        }
                        let op = generate_adaptive_pocket(
                            &tool,
                            &AdaptivePocketConfig {
                                name: if features.pockets.len() == 1 {
                                    entry.name.clone()
                                } else {
                                    format!("{} #{}", entry.name, p_idx + 1)
                                },
                                boundary_xy: pocket.boundary_xy.clone(),
                                top_z_mm: pocket.top_z_mm,
                                bottom_z_mm: pocket.bottom_z_mm,
                                safe_z_mm: safe_z,
                                stepover_mm: entry.stepover_mm.clamp(0.1, tool.diameter_mm),
                                stepdown_mm: entry.stepdown_mm.max(0.1),
                                stock_to_leave_mm: entry.stock_to_leave_mm.max(0.0),
                                trochoidal_pitch_mm: None,
                            },
                        )
                        .map_err(|e| AppError::Render(e.to_string()))?;
                        built_ops.push(op);
                    }
                }
                CamOpKind::Drill => {
                    if features.holes.is_empty() {
                        return Err(AppError::Render(
                            "no vertical cylindrical holes detected in active B-Rep solid"
                                .to_owned(),
                        ));
                    }
                    let drill_tool = if tool.kind == ToolKind::TwistDrill {
                        tool
                    } else {
                        ToolSpec::twist_drill(
                            tool.id,
                            features.holes[0].diameter_mm.max(1.0),
                            (features.z_top_mm - features.z_bottom_mm).max(10.0),
                            tool.rpm,
                            tool.plunge_mm_min,
                        )
                    };
                    let holes: Vec<DrillHole> = features
                        .holes
                        .iter()
                        .map(|h| DrillHole {
                            center_xy: h.center_xy,
                            top_z_mm: h.top_z_mm,
                            depth_mm: h.depth_mm,
                        })
                        .collect();
                    let op = generate_drill_cycles(
                        &drill_tool,
                        &DrillCycleConfig {
                            name: entry.name.clone(),
                            holes,
                            safe_z_mm: safe_z,
                            retract_clearance_mm: 2.0,
                            peck_depth_mm: entry.peck_depth_mm,
                        },
                    )
                    .map_err(|e| AppError::Render(e.to_string()))?;
                    built_ops.push(op);
                }
                CamOpKind::ParallelFinish => {
                    let ball_tool = if tool.kind == ToolKind::BallEndMill {
                        tool
                    } else {
                        ToolSpec::ball_endmill(
                            tool.id,
                            tool.diameter_mm,
                            tool.flute_length_mm,
                            tool.rpm,
                            tool.feed_mm_min,
                            tool.plunge_mm_min,
                        )
                    };
                    let op = generate_parallel_surface_finish(
                        &ball_tool,
                        &surface,
                        &ParallelFinishConfig {
                            name: entry.name.clone(),
                            stepover_mm: entry.stepover_mm.max(0.25),
                            sample_step_mm: (span_xy / 16.0).max(1.0),
                            scan_angle_deg: entry.scan_angle_deg,
                            safe_z_mm: safe_z,
                            stock_to_leave_mm: entry.stock_to_leave_mm.max(0.0),
                            lead_angle_deg: 0.0,
                            tilt_angle_deg: 0.0,
                            five_axis_normal_follow: false,
                            min_z_mm: Some(features.z_bottom_mm),
                        },
                    )
                    .map_err(|e| AppError::Render(e.to_string()))?;
                    built_ops.push(op);
                }
            }
        }

        if built_ops.is_empty() {
            return Err(AppError::Render(
                "enable at least one CAM operation before generating toolpaths".to_owned(),
            ));
        }

        let program = CamProgram {
            program_number: 1001,
            name: format!("CALIBR_{}", body_state.name),
            wcs: self.cam.wcs,
            stock: self.cam.stock,
            operations: built_ops,
        };
        let (length_mm, cycle_min) = calibr_axp::compute_toolpath_metrics(&program);
        let gcode = post_process_gcode(&program, self.cam.dialect)
            .map_err(|e| AppError::Render(e.to_string()))?;
        let summary = validate_gcode(&gcode).map_err(|e| AppError::Render(e.to_string()))?;
        let min_rapid_z = self.cam.stock.bounds_mm().map_or(0.0, |(_, bmax)| bmax[2]);
        let lint = lint_gcode_safety(&gcode, min_rapid_z, false)
            .map_err(|e| AppError::Render(e.to_string()))?;

        self.cam.extracted_features = Some(features);
        self.cam.program = Some(program);
        self.cam.dexel_grid = None;
        self.cam.gouge_report = None;
        self.cam.collision_report = None;
        self.cam.gcode_text = gcode;
        self.cam.gcode_summary = Some(summary);
        self.cam.gcode_lint = Some(lint);
        self.cam.toolpath_length_mm = length_mm;
        self.cam.cycle_time_min = cycle_min;
        self.cam.error = None;
        let msg = format!(
            "Generated {} CAM ops ({:.1} mm, {:.2} min)",
            self.cam.program.as_ref().map_or(0, |p| p.operations.len()),
            length_mm,
            cycle_min
        );
        self.cam.status = Some(msg.clone());
        self.toast = Some((false, msg));
        self.refresh_cam_overlays();
        Ok(())
    }

    /// Re-runs CNC G-code post-processing for `dialect` on the current CAM program.
    ///
    /// Always updates `self.cam.dialect`. Emits post-processed G-code only when dexel stock
    /// verification has passed with zero gouges and zero collisions; otherwise clears any stale
    /// G-code output and sets a warning toast.
    pub fn post_process_cam_dialect(&mut self, dialect: PostDialect) -> Result<(), AppError> {
        self.cam.dialect = dialect;
        if !self.cam.is_verified_for_post() {
            self.cam.gcode_text.clear();
            self.cam.gcode_summary = None;
            self.cam.gcode_lint = None;
            self.cam.status = Some(CAM_POST_VERIFY_GATE_MSG.to_owned());
            self.toast = Some((true, CAM_POST_VERIFY_GATE_MSG.to_owned()));
            return Ok(());
        }
        let Some(ref prog) = self.cam.program else {
            self.cam.gcode_text.clear();
            self.cam.gcode_summary = None;
            self.cam.gcode_lint = None;
            self.cam.status = Some(CAM_POST_VERIFY_GATE_MSG.to_owned());
            self.toast = Some((true, CAM_POST_VERIFY_GATE_MSG.to_owned()));
            return Ok(());
        };
        let gcode =
            post_process_gcode(prog, dialect).map_err(|e| AppError::Render(e.to_string()))?;
        let summary = validate_gcode(&gcode).map_err(|e| AppError::Render(e.to_string()))?;
        let min_rapid_z = self.cam.stock.bounds_mm().map_or(0.0, |(_, bmax)| bmax[2]);
        let lint = lint_gcode_safety(&gcode, min_rapid_z, false)
            .map_err(|e| AppError::Render(e.to_string()))?;
        let line_count = summary.line_count;
        self.cam.gcode_text = gcode;
        self.cam.gcode_summary = Some(summary);
        self.cam.gcode_lint = Some(lint);
        self.cam.error = None;
        let msg = format!(
            "Posted {} G-code ({line_count} lines)",
            post_dialect_label(dialect)
        );
        self.cam.status = Some(msg.clone());
        self.toast = Some((false, msg));
        Ok(())
    }

    /// Runs dexel stock removal simulation, gouge verification, and holder collision checks.
    pub fn simulate_cam_stock(&mut self) -> Result<(), AppError> {
        if self.cam.program.is_none() {
            self.generate_cam_workbench_program()?;
        }
        let eval = self.last_eval.as_deref().ok_or_else(|| {
            AppError::Render("no evaluated 3D bodies available for dexel simulation".to_owned())
        })?;
        let body_state = eval.bodies.values().next().ok_or_else(|| {
            AppError::Render("no evaluated 3D bodies available for dexel simulation".to_owned())
        })?;
        let surface = TriangleSurface::from_brep_solid(
            &body_state.solid.model,
            body_state.solid.solid,
            TessellationLod::Fine,
        )
        .map_err(|e| AppError::Render(e.to_string()))?;
        let program = self
            .cam
            .program
            .as_ref()
            .ok_or_else(|| AppError::Render("no CAM program generated".to_owned()))?;
        let (smin, smax) = program
            .stock
            .bounds_mm()
            .map_err(|e| AppError::Render(e.to_string()))?;
        let span_xy = (smax[0] - smin[0])
            .abs()
            .max((smax[1] - smin[1]).abs())
            .max(1.0);
        let res_mm = (span_xy / 32.0).clamp(0.5, 2.5);

        let mut grid = DexelGrid::from_stock(&program.stock, res_mm)
            .map_err(|e| AppError::Render(e.to_string()))?;
        grid.simulate_program(program)
            .map_err(|e| AppError::Render(e.to_string()))?;

        let worst_gouge = verify_toolpath_gouges(&grid, &surface, 0.05).ok();
        let mut worst_collision: Option<CollisionReport> = None;
        for op in &program.operations {
            if op.plane != MachiningPlane::Xy {
                continue;
            }
            if let Ok(cr) = check_toolpath_collisions(op, &surface, 0.02) {
                worst_collision = Some(match worst_collision {
                    None => cr,
                    Some(prev) => CollisionReport {
                        shank_collision_count: prev
                            .shank_collision_count
                            .saturating_add(cr.shank_collision_count),
                        holder_collision_count: prev
                            .holder_collision_count
                            .saturating_add(cr.holder_collision_count),
                        rapid_collision_count: prev
                            .rapid_collision_count
                            .saturating_add(cr.rapid_collision_count),
                        min_clearance_mm: prev.min_clearance_mm.min(cr.min_clearance_mm),
                        passed: prev.passed && cr.passed,
                    },
                });
            }
        }

        let removed_mm3 = grid.removed_volume_mm3().unwrap_or(0.0);
        self.cam.dexel_grid = Some(grid);
        self.cam.gouge_report = worst_gouge;
        self.cam.collision_report = worst_collision;
        self.cam.error = None;
        let msg = format!(
            "Dexel simulated: removed {:.1} mm³ (gouge {})",
            removed_mm3,
            worst_gouge.map_or("n/a", |g| if g.passed { "PASS" } else { "WARN" })
        );
        self.cam.status = Some(msg.clone());
        self.toast = Some((false, msg));
        self.refresh_cam_overlays();
        Ok(())
    }

    /// Rebuilds CAM 3D viewport overlays (backplot lines + dexel/stock translucent preview)
    /// when `WorkspaceMode::Cam` or `InspectorPanel::CamSetup` is active.
    pub fn refresh_cam_overlays(&mut self) {
        if self.workspace != WorkspaceMode::Cam && self.inspector != InspectorPanel::CamSetup {
            return;
        }
        self.overlay_3d_lines.clear();
        self.scene.overlay_meshes.clear();

        if self.cam.show_backplot
            && let Some(ref prog) = self.cam.program
        {
            let segs = build_cam_toolpath_segments(prog);
            self.overlay_3d_lines = calibr::view::build_toolpath_overlay_lines(&segs);
        }

        if self.cam.show_dexel_preview {
            if let Some(ref grid) = self.cam.dexel_grid {
                let mesh = build_dexel_preview_mesh(grid);
                if !mesh.indices.is_empty() {
                    self.scene.overlay_meshes.push(mesh);
                }
            } else {
                if let Some(mesh) = build_stock_box_preview_mesh(&self.cam.stock) {
                    self.scene.overlay_meshes.push(mesh);
                }
                push_stock_wireframe(&self.cam.stock, &mut self.overlay_3d_lines);
            }
        }
        self.bump_scene_revision();
        self.bump_sketch_revision();
    }

    pub(crate) fn clear_cam_ui_on_workspace_switch(
        &mut self,
        prev_workspace: WorkspaceMode,
        next_workspace: WorkspaceMode,
    ) {
        if next_workspace == WorkspaceMode::Cam {
            return;
        }
        let had_cam = self.inspector == InspectorPanel::CamSetup;
        if had_cam {
            self.inspector = InspectorPanel::Hidden;
        }
        if prev_workspace == WorkspaceMode::Cam || had_cam {
            self.overlay_3d_lines.clear();
            self.scene.overlay_meshes.clear();
            self.bump_scene_revision();
            self.bump_sketch_revision();
        }
    }
}
