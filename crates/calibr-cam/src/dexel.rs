//! Uniform 2D dexel stock removal simulation and vectorized `numr` gouge verification.

use numr::dtype::DType;
use numr::ops::{BinaryOps, ReduceOps, ScalarOps};
use numr::runtime::cpu::{CpuDevice, CpuRuntime};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;
use serde::{Deserialize, Serialize};

use crate::error::{
    CamError, add3, check_non_negative, check_positive, cross3, dot3, norm3, normalize3, scale3,
    sub3,
};
use crate::indexed::{IndexedOperation, IndexedWorkPlane};
use crate::toolpath::{
    CamProgram, MachiningPlane, ToolMove, ToolpathOperation, TriangleSurface, arc_sweep_rad,
};
use crate::tools::{StockSpec, ToolKind, ToolSpec};

/// Uniform 2D `(nx, ny)` dexel heightfield stock model supporting swept-volume tool removal
/// and vectorized `numr` volume and gouge evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DexelGrid {
    /// Grid origin `[x_min, y_min]` in millimeters.
    pub origin_xy: [f64; 2],
    /// Number of cells along X.
    pub nx: usize,
    /// Number of cells along Y.
    pub ny: usize,
    /// Cell spacing along X in millimeters.
    pub dx_mm: f64,
    /// Cell spacing along Y in millimeters.
    pub dy_mm: f64,
    /// Base (bottom) Z elevation per cell in millimeters (`len == nx * ny`).
    pub z_bottom: Vec<f64>,
    /// Initial stock top Z elevation per cell in millimeters (`len == nx * ny`).
    pub initial_z_top: Vec<f64>,
    /// Current machined stock top Z elevation per cell in millimeters (`len == nx * ny`).
    pub z_top: Vec<f64>,
    /// Mask (`1.0` inside initial stock footprint, `0.0` outside) per cell (`len == nx * ny`).
    pub active_mask: Vec<f64>,
}

/// Result of comparing simulated dexel stock against a target B-Rep triangle mesh.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GougeReport {
    /// Maximum gouge depth (target surface Z minus simulated stock Z) in millimeters (`>= 0`).
    pub max_gouge_mm: f64,
    /// Number of dexel cells whose gouge depth exceeds `tol_mm`.
    pub gouge_cell_count: usize,
    /// Total remaining excess stock volume above the target surface in cubic millimeters.
    pub excess_stock_volume_mm3: f64,
    /// Total material volume removed from the initial stock in cubic millimeters.
    pub removed_volume_mm3: f64,
    /// Remaining stock volume in cubic millimeters.
    pub remaining_volume_mm3: f64,
    /// `true` when `max_gouge_mm <= tol_mm`.
    pub passed: bool,
}

impl DexelGrid {
    /// Allocates a uniform dexel grid covering `stock` at approximately `resolution_mm` spacing.
    pub fn from_stock(stock: &StockSpec, resolution_mm: f64) -> Result<Self, CamError> {
        stock.validate()?;
        check_positive(resolution_mm, "dexel.resolution_mm")?;
        let (bmin, bmax) = stock.bounds_mm()?;
        let span_x = bmax[0] - bmin[0];
        let span_y = bmax[1] - bmin[1];
        let nx = ((span_x / resolution_mm).ceil() as usize).max(2);
        let ny = ((span_y / resolution_mm).ceil() as usize).max(2);
        let dx_mm = span_x / nx as f64;
        let dy_mm = span_y / ny as f64;
        let total = nx * ny;

        let mut z_bottom = vec![bmin[2]; total];
        let mut initial_z_top = vec![bmax[2]; total];
        let mut active_mask = vec![1.0_f64; total];

        if let StockSpec::CylinderStock {
            center_mm,
            radius_mm,
            height_mm,
            ..
        } = *stock
        {
            for iy in 0..ny {
                let cy = bmin[1] + (iy as f64 + 0.5) * dy_mm;
                for ix in 0..nx {
                    let cx = bmin[0] + (ix as f64 + 0.5) * dx_mm;
                    let idx = iy * nx + ix;
                    let r = (cx - center_mm[0]).hypot(cy - center_mm[1]);
                    if r <= radius_mm {
                        z_bottom[idx] = center_mm[2];
                        initial_z_top[idx] = center_mm[2] + height_mm;
                        active_mask[idx] = 1.0;
                    } else {
                        z_bottom[idx] = center_mm[2];
                        initial_z_top[idx] = center_mm[2];
                        active_mask[idx] = 0.0;
                    }
                }
            }
        }

        let z_top = initial_z_top.clone();
        Ok(Self {
            origin_xy: [bmin[0], bmin[1]],
            nx,
            ny,
            dx_mm,
            dy_mm,
            z_bottom,
            initial_z_top,
            z_top,
            active_mask,
        })
    }

    /// Allocates a uniform dexel grid in the local coordinates of `workplane`, analytically
    /// intersecting each local vertical ray against `stock`.
    pub fn from_stock_in_workplane(
        stock: &StockSpec,
        workplane: &IndexedWorkPlane,
        resolution_mm: f64,
    ) -> Result<Self, CamError> {
        stock.validate()?;
        workplane.validate()?;
        check_positive(resolution_mm, "dexel.resolution_mm")?;

        let (lmin, lmax, local_geom) = match *stock {
            StockSpec::BoxStock { min_mm, max_mm } => {
                let mut lmin = [f64::INFINITY; 3];
                let mut lmax = [f64::NEG_INFINITY; 3];
                for sx in [min_mm[0], max_mm[0]] {
                    for sy in [min_mm[1], max_mm[1]] {
                        for sz in [min_mm[2], max_mm[2]] {
                            let p = workplane.world_to_local_point([sx, sy, sz]);
                            for k in 0..3 {
                                lmin[k] = lmin[k].min(p[k]);
                                lmax[k] = lmax[k].max(p[k]);
                            }
                        }
                    }
                }
                (lmin, lmax, LocalStockGeom::Box { min_mm, max_mm })
            }
            StockSpec::CylinderStock {
                center_mm,
                radius_mm,
                height_mm,
                axis,
            } => {
                let c_local = workplane.world_to_local_point(center_mm);
                let a_world = normalize3(axis, "stock.axis")?;
                let a_local = normalize3(workplane.world_to_local_vector(a_world), "stock.axis")?;
                let top_local = add3(c_local, scale3(a_local, height_mm));
                let mut lmin = [0.0_f64; 3];
                let mut lmax = [0.0_f64; 3];
                for k in 0..3 {
                    let radial_ext = radius_mm * (1.0 - a_local[k] * a_local[k]).max(0.0).sqrt();
                    lmin[k] = c_local[k].min(top_local[k]) - radial_ext;
                    lmax[k] = c_local[k].max(top_local[k]) + radial_ext;
                }
                (
                    lmin,
                    lmax,
                    LocalStockGeom::Cylinder {
                        c_local,
                        a_local,
                        radius_mm,
                        height_mm,
                    },
                )
            }
        };

        let span_x = lmax[0] - lmin[0];
        let span_y = lmax[1] - lmin[1];
        let nx = ((span_x / resolution_mm).ceil() as usize).max(2);
        let ny = ((span_y / resolution_mm).ceil() as usize).max(2);
        let dx_mm = span_x / nx as f64;
        let dy_mm = span_y / ny as f64;
        let total = nx * ny;

        let mut z_bottom = vec![lmin[2]; total];
        let mut initial_z_top = vec![lmin[2]; total];
        let mut active_mask = vec![0.0_f64; total];

        match local_geom {
            LocalStockGeom::Box { min_mm, max_mm } => {
                let ray_dir_world = workplane.tool_axis_world();
                for iy in 0..ny {
                    let cy = lmin[1] + (iy as f64 + 0.5) * dy_mm;
                    for ix in 0..nx {
                        let cx = lmin[0] + (ix as f64 + 0.5) * dx_mm;
                        let p0_world = workplane.local_to_world_point([cx, cy, 0.0]);
                        if let Some((z_lo, z_hi)) =
                            ray_aabb_z_interval(p0_world, ray_dir_world, min_mm, max_mm)
                        {
                            let idx = iy * nx + ix;
                            z_bottom[idx] = z_lo;
                            initial_z_top[idx] = z_hi;
                            active_mask[idx] = 1.0;
                        }
                    }
                }
            }
            LocalStockGeom::Cylinder {
                c_local,
                a_local,
                radius_mm,
                height_mm,
            } => {
                for iy in 0..ny {
                    let cy = lmin[1] + (iy as f64 + 0.5) * dy_mm;
                    for ix in 0..nx {
                        let cx = lmin[0] + (ix as f64 + 0.5) * dx_mm;
                        if let Some((u_lo, u_hi)) = vertical_ray_tilted_cylinder_u_interval(
                            cx, cy, c_local, a_local, radius_mm, 0.0, height_mm,
                        ) {
                            let idx = iy * nx + ix;
                            z_bottom[idx] = c_local[2] + u_lo;
                            initial_z_top[idx] = c_local[2] + u_hi;
                            active_mask[idx] = 1.0;
                        }
                    }
                }
            }
        }

        let z_top = initial_z_top.clone();
        Ok(Self {
            origin_xy: [lmin[0], lmin[1]],
            nx,
            ny,
            dx_mm,
            dy_mm,
            z_bottom,
            initial_z_top,
            z_top,
            active_mask,
        })
    }

    /// Cell XY center coordinate in millimeters.
    pub fn cell_center_xy(&self, ix: usize, iy: usize) -> [f64; 2] {
        [
            self.origin_xy[0] + (ix as f64 + 0.5) * self.dx_mm,
            self.origin_xy[1] + (iy as f64 + 0.5) * self.dy_mm,
        ]
    }

    /// Area of a single dexel cell in square millimeters.
    pub fn cell_area_mm2(&self) -> f64 {
        self.dx_mm * self.dy_mm
    }

    /// Simulates swept-volume material removal for every cutting move in `op`.
    pub fn simulate_operation(&mut self, op: &ToolpathOperation) -> Result<(), CamError> {
        op.validate()?;
        if op.plane != MachiningPlane::Xy {
            return Err(CamError::Simulation(
                "2.5D/5-axis dexel grid simulation supports G17 XY milling operations".to_string(),
            ));
        }

        let step = 0.45 * self.dx_mm.min(self.dy_mm);
        let mut prev_pos: Option<[f64; 3]> = None;
        let mut prev_axis: Option<[f64; 3]> = None;

        for mv in &op.moves {
            match *mv {
                ToolMove::Rapid { target, axis } => {
                    prev_pos = Some(target);
                    prev_axis = Some(axis);
                }
                ToolMove::Linear { target, axis, .. } => {
                    let start = prev_pos.unwrap_or(target);
                    let start_axis = prev_axis.unwrap_or(axis);
                    self.sweep_linear(&op.tool, start, target, start_axis, axis, step);
                    prev_pos = Some(target);
                    prev_axis = Some(axis);
                }
                ToolMove::ArcCw {
                    target,
                    center_offset,
                    axis,
                    ..
                }
                | ToolMove::ArcCcw {
                    target,
                    center_offset,
                    axis,
                    ..
                } => {
                    let clockwise = matches!(mv, ToolMove::ArcCw { .. });
                    let start = prev_pos.unwrap_or(target);
                    self.sweep_arc(
                        &op.tool,
                        start,
                        target,
                        center_offset,
                        clockwise,
                        axis,
                        step,
                    );
                    prev_pos = Some(target);
                    prev_axis = Some(axis);
                }
                ToolMove::DrillCycle {
                    x,
                    y,
                    z_bottom,
                    retract_z,
                    axis,
                    ..
                } => {
                    self.stamp_tool(&op.tool, [x, y, z_bottom], axis);
                    prev_pos = Some([x, y, retract_z]);
                    prev_axis = Some(axis);
                }
            }
        }
        Ok(())
    }

    /// Simulates all milling operations in `program` sequentially.
    pub fn simulate_program(&mut self, program: &CamProgram) -> Result<(), CamError> {
        program.validate()?;
        for op in &program.operations {
            if op.plane == MachiningPlane::Xy {
                self.simulate_operation(op)?;
            }
        }
        Ok(())
    }

    /// Computes initial stock volume in cubic millimeters using vectorized `numr` tensor ops
    /// on the default `CpuRuntime` (`DType::F64`).
    pub fn initial_volume_mm3(&self) -> Result<f64, CamError> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        self.initial_volume_mm3_with_runtime::<CpuRuntime>(&client, DType::F64)
    }

    /// Computes initial stock volume in cubic millimeters using vectorized `numr` tensor ops
    /// on an explicitly supplied `numr::Runtime`.
    pub fn initial_volume_mm3_with_runtime<R>(
        &self,
        client: &R::Client,
        dtype: DType,
    ) -> Result<f64, CamError>
    where
        R: Runtime<DType = DType>,
        R::Client: BinaryOps<R> + ReduceOps<R> + ScalarOps<R>,
    {
        tensor_column_volume_with_runtime::<R>(
            &self.initial_z_top,
            &self.z_bottom,
            &self.active_mask,
            self.cell_area_mm2(),
            client,
            dtype,
        )
    }

    /// Computes remaining machined stock volume in cubic millimeters using vectorized `numr` ops
    /// on the default `CpuRuntime` (`DType::F64`).
    pub fn remaining_volume_mm3(&self) -> Result<f64, CamError> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        self.remaining_volume_mm3_with_runtime::<CpuRuntime>(&client, DType::F64)
    }

    /// Computes remaining machined stock volume in cubic millimeters using vectorized `numr` ops
    /// on an explicitly supplied `numr::Runtime`.
    pub fn remaining_volume_mm3_with_runtime<R>(
        &self,
        client: &R::Client,
        dtype: DType,
    ) -> Result<f64, CamError>
    where
        R: Runtime<DType = DType>,
        R::Client: BinaryOps<R> + ReduceOps<R> + ScalarOps<R>,
    {
        tensor_column_volume_with_runtime::<R>(
            &self.z_top,
            &self.z_bottom,
            &self.active_mask,
            self.cell_area_mm2(),
            client,
            dtype,
        )
    }

    /// Computes total removed material volume in cubic millimeters using vectorized `numr` ops
    /// on the default `CpuRuntime` (`DType::F64`).
    pub fn removed_volume_mm3(&self) -> Result<f64, CamError> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        self.removed_volume_mm3_with_runtime::<CpuRuntime>(&client, DType::F64)
    }

    /// Computes total removed material volume in cubic millimeters using vectorized `numr` ops
    /// on an explicitly supplied `numr::Runtime`.
    pub fn removed_volume_mm3_with_runtime<R>(
        &self,
        client: &R::Client,
        dtype: DType,
    ) -> Result<f64, CamError>
    where
        R: Runtime<DType = DType>,
        R::Client: BinaryOps<R> + ReduceOps<R> + ScalarOps<R>,
    {
        tensor_column_volume_with_runtime::<R>(
            &self.initial_z_top,
            &self.z_top,
            &self.active_mask,
            self.cell_area_mm2(),
            client,
            dtype,
        )
    }

    fn sweep_linear(
        &mut self,
        tool: &ToolSpec,
        start: [f64; 3],
        end: [f64; 3],
        start_axis: [f64; 3],
        end_axis: [f64; 3],
        step: f64,
    ) {
        let delta = sub3(end, start);
        let dist = norm3(delta);
        let axis_delta = sub3(end_axis, start_axis);
        let samples = ((dist / step.max(1.0e-3)).ceil() as usize).max(1);
        for i in 0..=samples {
            let t = i as f64 / samples as f64;
            let pos = add3(start, scale3(delta, t));
            let raw_a = add3(start_axis, scale3(axis_delta, t));
            let a_len = norm3(raw_a);
            let interp_axis = if a_len > 1.0e-12 {
                scale3(raw_a, a_len.recip())
            } else {
                end_axis
            };
            self.stamp_tool(tool, pos, interp_axis);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sweep_arc(
        &mut self,
        tool: &ToolSpec,
        start: [f64; 3],
        end: [f64; 3],
        center_offset: [f64; 2],
        clockwise: bool,
        axis: [f64; 3],
        step: f64,
    ) {
        let (radius, a0, sweep, center) = arc_sweep_rad(
            [start[0], start[1]],
            [end[0], end[1]],
            center_offset,
            clockwise,
        );
        let arc_len = (radius * sweep).hypot(end[2] - start[2]);
        let samples = ((arc_len / step.max(1.0e-3)).ceil() as usize).max(4);
        let sign = if clockwise { -1.0 } else { 1.0 };

        for i in 0..=samples {
            let t = i as f64 / samples as f64;
            let angle = a0 + sign * sweep * t;
            let pos = [
                center[0] + radius * angle.cos(),
                center[1] + radius * angle.sin(),
                start[2] + (end[2] - start[2]) * t,
            ];
            self.stamp_tool(tool, pos, axis);
        }
    }

    /// Stamps the cutting envelope of `tool` at tool-tip position `tip` with unit tool axis `axis`.
    fn stamp_tool(&mut self, tool: &ToolSpec, tip: [f64; 3], axis: [f64; 3]) {
        let r = tool.radius_mm();
        let r_guard = r - 1.0e-9;

        let is_tilted =
            axis[0].abs() > 1.0e-9 || axis[1].abs() > 1.0e-9 || (axis[2] - 1.0).abs() > 1.0e-9;

        // Exact 5-axis spherical envelope for BallEndMill: pivot about ball center C = tip + R*axis,
        // plus tilted cylindrical flute above the hemisphere when tilted and flute_length_mm > r.
        if tool.kind == ToolKind::BallEndMill {
            let c = add3(tip, scale3(axis, r));
            let (ix_min, ix_max, iy_min, iy_max) = self.cell_window(c[0], c[1], r);
            for iy in iy_min..=iy_max {
                for ix in ix_min..=ix_max {
                    let [cx, cy] = self.cell_center_xy(ix, iy);
                    let dx = cx - c[0];
                    let dy = cy - c[1];
                    let d2 = dx * dx + dy * dy;
                    if d2 <= r_guard * r_guard {
                        let z_cut = c[2] - (r * r - d2).max(0.0).sqrt();
                        self.cut_cell(ix, iy, z_cut);
                    }
                }
            }
            if is_tilted && tool.flute_length_mm > r {
                let flute_cyl_len = tool.flute_length_mm - r;
                let top = add3(c, scale3(axis, flute_cyl_len));
                let (cx_min, cx_max, cy_min, cy_max) = self.cell_window_segment(c, top, r);
                for iy in cy_min..=cy_max {
                    for ix in cx_min..=cx_max {
                        let [cx, cy] = self.cell_center_xy(ix, iy);
                        if let Some(z_cut) = vertical_ray_tilted_cylinder_z(
                            cx,
                            cy,
                            c,
                            axis,
                            r_guard,
                            0.0,
                            flute_cyl_len,
                        ) {
                            self.cut_cell(ix, iy, z_cut);
                        }
                    }
                }
            }
            return;
        }

        // Exact 5-axis tilted envelope for FlatEndMill and BullNoseEndMill.
        if is_tilted && matches!(tool.kind, ToolKind::FlatEndMill | ToolKind::BullNoseEndMill) {
            let flute_len = tool.flute_length_mm;
            let top = add3(tip, scale3(axis, flute_len));
            let (ix_min, ix_max, iy_min, iy_max) = self.cell_window_segment(tip, top, r);

            let rc = tool.corner_radius_mm;
            let r_flat = (r_guard - rc).max(0.0);
            let torus_center = add3(tip, scale3(axis, rc));

            for iy in iy_min..=iy_max {
                for ix in ix_min..=ix_max {
                    let [cx, cy] = self.cell_center_xy(ix, iy);
                    let z_hit = match tool.kind {
                        ToolKind::FlatEndMill => vertical_ray_tilted_cylinder_z(
                            cx, cy, tip, axis, r_guard, 0.0, flute_len,
                        ),
                        ToolKind::BullNoseEndMill => {
                            let z_upper = vertical_ray_tilted_cylinder_z(
                                cx, cy, tip, axis, r_guard, rc, flute_len,
                            );
                            let z_core = if r_flat > 1.0e-12 {
                                vertical_ray_tilted_cylinder_z(cx, cy, tip, axis, r_flat, 0.0, rc)
                            } else {
                                None
                            };
                            let z_torus =
                                vertical_ray_tilted_torus_z(cx, cy, torus_center, axis, r_flat, rc);
                            min_option_f64(min_option_f64(z_upper, z_core), z_torus)
                        }
                        _ => None,
                    };
                    if let Some(z_cut) = z_hit {
                        self.cut_cell(ix, iy, z_cut);
                    }
                }
            }
            return;
        }

        // Standard 3-axis cutter envelope for Flat, BullNose, TwistDrill.
        let (ix_min, ix_max, iy_min, iy_max) = self.cell_window(tip[0], tip[1], r);
        for iy in iy_min..=iy_max {
            for ix in ix_min..=ix_max {
                let [cx, cy] = self.cell_center_xy(ix, iy);
                let radial = (cx - tip[0]).hypot(cy - tip[1]);
                if radial <= r_guard
                    && let Some(dz) = tool.tip_z_offset(radial)
                {
                    self.cut_cell(ix, iy, tip[2] + dz);
                }
            }
        }
    }

    #[inline]
    fn cut_cell(&mut self, ix: usize, iy: usize, z_cut: f64) {
        let idx = iy * self.nx + ix;
        if z_cut < self.z_top[idx] {
            self.z_top[idx] = z_cut.max(self.z_bottom[idx]);
        }
    }

    fn cell_window(&self, cx: f64, cy: f64, radius: f64) -> (usize, usize, usize, usize) {
        self.cell_window_box(cx - radius, cx + radius, cy - radius, cy + radius)
    }

    fn cell_window_segment(
        &self,
        p0: [f64; 3],
        p1: [f64; 3],
        radius: f64,
    ) -> (usize, usize, usize, usize) {
        self.cell_window_box(
            p0[0].min(p1[0]) - radius,
            p0[0].max(p1[0]) + radius,
            p0[1].min(p1[1]) - radius,
            p0[1].max(p1[1]) + radius,
        )
    }

    fn cell_window_box(
        &self,
        xmin: f64,
        xmax: f64,
        ymin: f64,
        ymax: f64,
    ) -> (usize, usize, usize, usize) {
        let fx_min = ((xmin - self.origin_xy[0]) / self.dx_mm).floor() as isize;
        let fx_max = ((xmax - self.origin_xy[0]) / self.dx_mm).ceil() as isize;
        let fy_min = ((ymin - self.origin_xy[1]) / self.dy_mm).floor() as isize;
        let fy_max = ((ymax - self.origin_xy[1]) / self.dy_mm).ceil() as isize;

        let ix_min = fx_min.clamp(0, (self.nx - 1) as isize) as usize;
        let ix_max = fx_max.clamp(0, (self.nx - 1) as isize) as usize;
        let iy_min = fy_min.clamp(0, (self.ny - 1) as isize) as usize;
        let iy_max = fy_max.clamp(0, (self.ny - 1) as isize) as usize;
        (ix_min, ix_max, iy_min, iy_max)
    }
}

/// Compares simulated dexel stock against a target B-Rep [`TriangleSurface`] using vectorized
/// `numr` tensor operations on `CpuRuntime` (`DType::F64`) and reports max gouge depth, gouge
/// cell count, and excess stock volume.
pub fn verify_toolpath_gouges(
    dexel: &DexelGrid,
    target_mesh: &TriangleSurface,
    tol_mm: f64,
) -> Result<GougeReport, CamError> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    verify_toolpath_gouges_with_runtime::<CpuRuntime>(
        dexel,
        target_mesh,
        tol_mm,
        &client,
        DType::F64,
    )
}

/// Compares simulated dexel stock against a target B-Rep [`TriangleSurface`] using vectorized
/// `numr` tensor operations on an explicitly supplied `numr::Runtime` without any silent CPU
/// fallback.
pub fn verify_toolpath_gouges_with_runtime<R>(
    dexel: &DexelGrid,
    target_mesh: &TriangleSurface,
    tol_mm: f64,
    client: &R::Client,
    dtype: DType,
) -> Result<GougeReport, CamError>
where
    R: Runtime<DType = DType>,
    R::Client: BinaryOps<R> + ReduceOps<R> + ScalarOps<R>,
{
    check_float_dtype::<R>(dtype)?;
    check_non_negative(tol_mm, "gouge.tol_mm")?;

    let total = dexel.nx * dexel.ny;
    let mut target_z = dexel.z_bottom.clone();
    let mut target_mask = vec![0.0_f64; total];

    // Precompute upward-facing triangles with XY bounding boxes for fast vertical raycasting.
    let mut up_tris = Vec::with_capacity(target_mesh.triangles.len());
    for &tri in &target_mesh.triangles {
        let v0 = target_mesh.positions[tri[0]];
        let v1 = target_mesh.positions[tri[1]];
        let v2 = target_mesh.positions[tri[2]];
        let n = cross3(sub3(v1, v0), sub3(v2, v0));
        if n[2] <= 1.0e-9 {
            continue;
        }
        let xmin = v0[0].min(v1[0]).min(v2[0]);
        let xmax = v0[0].max(v1[0]).max(v2[0]);
        let ymin = v0[1].min(v1[1]).min(v2[1]);
        let ymax = v0[1].max(v1[1]).max(v2[1]);
        up_tris.push((v0, v1, v2, xmin, xmax, ymin, ymax));
    }

    if up_tris.is_empty() {
        return Err(CamError::InvalidGeometry(
            "target mesh contains no upward-facing triangles for dexel gouge verification"
                .to_string(),
        ));
    }

    for &(v0, v1, v2, xmin, xmax, ymin, ymax) in &up_tris {
        let (ix_min, ix_max, iy_min, iy_max) = dexel.cell_window_box(xmin, xmax, ymin, ymax);

        for iy in iy_min..=iy_max {
            for ix in ix_min..=ix_max {
                let [cx, cy] = dexel.cell_center_xy(ix, iy);
                if let Some(z_hit) = vertical_ray_triangle_z(cx, cy, v0, v1, v2) {
                    let idx = iy * dexel.nx + ix;
                    if target_mask[idx] == 0.0 || z_hit > target_z[idx] {
                        target_z[idx] = z_hit;
                        target_mask[idx] = 1.0;
                    }
                }
            }
        }
    }

    // Vectorized numr evaluation of gouge depth and excess stock volume on the requested runtime.
    let device = client.device();
    let shape = [total];
    let zeros = vec![0.0_f64; total];

    let dexel_t = tensor_from_f64::<R>(&dexel.z_top, &shape, dtype, device)?;
    let target_t = tensor_from_f64::<R>(&target_z, &shape, dtype, device)?;
    let tmask_t = tensor_from_f64::<R>(&target_mask, &shape, dtype, device)?;
    let amask_t = tensor_from_f64::<R>(&dexel.active_mask, &shape, dtype, device)?;
    let zeros_t = tensor_from_f64::<R>(&zeros, &shape, dtype, device)?;

    // Gouge = max(0, target_z - dexel_z) * target_mask * active_mask
    let active_target_mask = client.mul(&tmask_t, &amask_t)?;
    let raw_gouge = client.sub(&target_t, &dexel_t)?;
    let pos_gouge = client.maximum(&raw_gouge, &zeros_t)?;
    let masked_gouge = client.mul(&pos_gouge, &active_target_mask)?;

    let max_gouge_t = client.max(&masked_gouge, &[0], false)?;
    let max_gouge_vec = tensor_to_f64(&max_gouge_t)?;
    let max_gouge_mm = max_gouge_vec.first().copied().unwrap_or(0.0);

    let gouge_vals = tensor_to_f64(&masked_gouge)?;
    let gouge_cell_count = gouge_vals.iter().filter(|&&g| g > tol_mm).count();

    // Excess stock = sum(max(0, dexel_z - target_z) * active_mask) * cell_area
    let raw_excess = client.sub(&dexel_t, &target_t)?;
    let pos_excess = client.maximum(&raw_excess, &zeros_t)?;
    let masked_excess = client.mul(&pos_excess, &amask_t)?;
    let excess_sum_t = client.sum(&masked_excess, &[0], false)?;
    let excess_sum = tensor_to_f64(&excess_sum_t)?
        .first()
        .copied()
        .unwrap_or(0.0);
    let excess_stock_volume_mm3 = excess_sum * dexel.cell_area_mm2();

    let removed_volume_mm3 = dexel.removed_volume_mm3_with_runtime::<R>(client, dtype)?;
    let remaining_volume_mm3 = dexel.remaining_volume_mm3_with_runtime::<R>(client, dtype)?;

    Ok(GougeReport {
        max_gouge_mm,
        gouge_cell_count,
        excess_stock_volume_mm3,
        removed_volume_mm3,
        remaining_volume_mm3,
        passed: max_gouge_mm <= tol_mm,
    })
}

/// Verifies a 3+2 [`IndexedOperation`] against `stock` and `target_mesh` by transforming
/// `target_mesh` into the local workplane frame and running dexel simulation on `CpuRuntime`
/// (`DType::F64`).
pub fn verify_indexed_operation_gouges(
    indexed_op: &IndexedOperation,
    stock: &StockSpec,
    target_mesh: &TriangleSurface,
    resolution_mm: f64,
    tol_mm: f64,
) -> Result<GougeReport, CamError> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    verify_indexed_operation_gouges_with_runtime::<CpuRuntime>(
        indexed_op,
        stock,
        target_mesh,
        resolution_mm,
        tol_mm,
        &client,
        DType::F64,
    )
}

/// Verifies a 3+2 [`IndexedOperation`] against `stock` and `target_mesh` by transforming
/// `target_mesh` into the local workplane frame and running vectorized `numr` gouge verification
/// on an explicitly supplied `numr::Runtime` without any silent CPU fallback.
pub fn verify_indexed_operation_gouges_with_runtime<R>(
    indexed_op: &IndexedOperation,
    stock: &StockSpec,
    target_mesh: &TriangleSurface,
    resolution_mm: f64,
    tol_mm: f64,
    client: &R::Client,
    dtype: DType,
) -> Result<GougeReport, CamError>
where
    R: Runtime<DType = DType>,
    R::Client: BinaryOps<R> + ReduceOps<R> + ScalarOps<R>,
{
    check_float_dtype::<R>(dtype)?;
    indexed_op.validate()?;
    let mut dexel =
        DexelGrid::from_stock_in_workplane(stock, &indexed_op.workplane, resolution_mm)?;
    dexel.simulate_operation(&indexed_op.local_operation)?;

    let local_positions: Vec<[f64; 3]> = target_mesh
        .positions
        .iter()
        .map(|&p| indexed_op.workplane.world_to_local_point(p))
        .collect();
    let local_mesh = TriangleSurface::new(local_positions, target_mesh.triangles.clone())?;
    verify_toolpath_gouges_with_runtime::<R>(&dexel, &local_mesh, tol_mm, client, dtype)
}

fn tensor_column_volume_with_runtime<R>(
    upper: &[f64],
    lower: &[f64],
    mask: &[f64],
    cell_area_mm2: f64,
    client: &R::Client,
    dtype: DType,
) -> Result<f64, CamError>
where
    R: Runtime<DType = DType>,
    R::Client: BinaryOps<R> + ReduceOps<R> + ScalarOps<R>,
{
    check_float_dtype::<R>(dtype)?;
    let n = upper.len();
    let device = client.device();
    let shape = [n];
    let zeros = vec![0.0_f64; n];

    let hi_t = tensor_from_f64::<R>(upper, &shape, dtype, device)?;
    let lo_t = tensor_from_f64::<R>(lower, &shape, dtype, device)?;
    let mask_t = tensor_from_f64::<R>(mask, &shape, dtype, device)?;
    let zeros_t = tensor_from_f64::<R>(&zeros, &shape, dtype, device)?;

    let diff = client.sub(&hi_t, &lo_t)?;
    let pos = client.maximum(&diff, &zeros_t)?;
    let masked = client.mul(&pos, &mask_t)?;
    let vol_cells = client.mul_scalar(&masked, cell_area_mm2)?;
    let sum_t = client.sum(&vol_cells, &[0], false)?;
    let sum_vec = tensor_to_f64(&sum_t)?;
    Ok(sum_vec.first().copied().unwrap_or(0.0))
}

fn check_float_dtype<R: Runtime<DType = DType>>(dtype: DType) -> Result<(), CamError> {
    if !matches!(dtype, DType::F64 | DType::F32) || !R::computes_float_dtype(dtype) {
        return Err(CamError::Simulation(format!(
            "unsupported floating-point dtype {dtype:?} for active runtime"
        )));
    }
    Ok(())
}

fn tensor_from_f64<R: Runtime<DType = DType>>(
    data: &[f64],
    shape: &[usize],
    dtype: DType,
    device: &R::Device,
) -> Result<Tensor<R>, CamError> {
    check_float_dtype::<R>(dtype)?;
    match dtype {
        DType::F64 => Ok(Tensor::<R>::from_slice(data, shape, device)?),
        DType::F32 => {
            let casted: Vec<f32> = data.iter().map(|&v| v as f32).collect();
            Ok(Tensor::<R>::from_slice(&casted, shape, device)?)
        }
        other => Err(CamError::Simulation(format!(
            "unsupported floating-point dtype {other:?}"
        ))),
    }
}

fn tensor_to_f64<R: Runtime<DType = DType>>(tensor: &Tensor<R>) -> Result<Vec<f64>, CamError> {
    let contig = tensor.contiguous()?;
    match contig.dtype() {
        DType::F64 => Ok(contig.try_to_vec::<f64>()?),
        DType::F32 => {
            let vals = contig.try_to_vec::<f32>()?;
            Ok(vals.into_iter().map(f64::from).collect())
        }
        other => Err(CamError::Simulation(format!(
            "unsupported floating-point dtype {other:?}"
        ))),
    }
}

fn vertical_ray_triangle_z(
    x: f64,
    y: f64,
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
) -> Option<f64> {
    let e1x = v1[0] - v0[0];
    let e1y = v1[1] - v0[1];
    let e2x = v2[0] - v0[0];
    let e2y = v2[1] - v0[1];
    let det = e1x * e2y - e1y * e2x;
    if det.abs() <= 1.0e-12 {
        return None;
    }
    let inv = det.recip();
    let dx = x - v0[0];
    let dy = y - v0[1];
    let u = (dx * e2y - dy * e2x) * inv;
    let v = (e1x * dy - e1y * dx) * inv;
    let w = 1.0 - u - v;
    if u >= -1.0e-9 && v >= -1.0e-9 && w >= -1.0e-9 {
        let z = w * v0[2] + u * v1[2] + v * v2[2];
        if dot3([w, u, v], [1.0, 1.0, 1.0]).is_finite() {
            return Some(z);
        }
    }
    None
}

fn min_option_f64(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

enum LocalStockGeom {
    Box {
        min_mm: [f64; 3],
        max_mm: [f64; 3],
    },
    Cylinder {
        c_local: [f64; 3],
        a_local: [f64; 3],
        radius_mm: f64,
        height_mm: f64,
    },
}

fn ray_aabb_z_interval(
    p0: [f64; 3],
    d: [f64; 3],
    bmin: [f64; 3],
    bmax: [f64; 3],
) -> Option<(f64, f64)> {
    let mut t_min = f64::NEG_INFINITY;
    let mut t_max = f64::INFINITY;
    for k in 0..3 {
        if d[k].abs() <= 1.0e-12 {
            if p0[k] < bmin[k] - 1.0e-9 || p0[k] > bmax[k] + 1.0e-9 {
                return None;
            }
        } else {
            let inv_d = d[k].recip();
            let mut t0 = (bmin[k] - p0[k]) * inv_d;
            let mut t1 = (bmax[k] - p0[k]) * inv_d;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            t_min = t_min.max(t0);
            t_max = t_max.min(t1);
            if t_min > t_max + 1.0e-9 {
                return None;
            }
        }
    }
    if t_min.is_finite() && t_max.is_finite() && t_max >= t_min - 1.0e-9 {
        Some((t_min, t_max.max(t_min)))
    } else {
        None
    }
}

/// Exact interval `[u_lo, u_hi]` of `u = z - origin[2]` where vertical line `(cx, cy, origin[2] + u)`
/// intersects a finite cylinder of radius `radius` along unit `axis` over axial span `[h_min, h_max]`.
fn vertical_ray_tilted_cylinder_u_interval(
    cx: f64,
    cy: f64,
    origin: [f64; 3],
    axis: [f64; 3],
    radius: f64,
    h_min: f64,
    h_max: f64,
) -> Option<(f64, f64)> {
    let dx = cx - origin[0];
    let dy = cy - origin[1];
    let ax = axis[0];
    let ay = axis[1];
    let az = axis[2];
    let h0 = dx * ax + dy * ay;

    // Axial constraint: h_min <= h0 + u * az <= h_max.
    let (u_h_min, u_h_max) = if az > 1.0e-12 {
        ((h_min - h0) / az, (h_max - h0) / az)
    } else if az < -1.0e-12 {
        ((h_max - h0) / az, (h_min - h0) / az)
    } else if h0 >= h_min - 1.0e-12 && h0 <= h_max + 1.0e-12 {
        (f64::NEG_INFINITY, f64::INFINITY)
    } else {
        return None;
    };

    // Radial constraint: A*u^2 + 2*B*u + (C - radius^2) <= 0.
    let a_coeff = (1.0 - az * az).max(0.0);
    let b_coeff = -h0 * az;
    let c_coeff = dx * dx + dy * dy - h0 * h0;

    let (u_c_min, u_c_max) = if a_coeff <= 1.0e-12 {
        if c_coeff <= radius * radius {
            (f64::NEG_INFINITY, f64::INFINITY)
        } else {
            return None;
        }
    } else {
        let disc = b_coeff * b_coeff - a_coeff * (c_coeff - radius * radius);
        if disc < 0.0 {
            return None;
        }
        let sqrt_d = disc.sqrt();
        ((-b_coeff - sqrt_d) / a_coeff, (-b_coeff + sqrt_d) / a_coeff)
    };

    let u_lo = u_c_min.max(u_h_min);
    let u_hi = u_c_max.min(u_h_max);
    if u_lo <= u_hi + 1.0e-12 && u_lo.is_finite() {
        Some((u_lo, u_hi.max(u_lo)))
    } else {
        None
    }
}

/// Returns the lowest `z` where vertical line `(cx, cy, z)` intersects a tilted finite cylinder.
fn vertical_ray_tilted_cylinder_z(
    cx: f64,
    cy: f64,
    origin: [f64; 3],
    axis: [f64; 3],
    radius: f64,
    h_min: f64,
    h_max: f64,
) -> Option<f64> {
    vertical_ray_tilted_cylinder_u_interval(cx, cy, origin, axis, radius, h_min, h_max)
        .map(|(u_lo, _)| origin[2] + u_lo)
}

/// Returns the lowest `z` where vertical line `(cx, cy, z)` intersects a tilted torus of major
/// radius `r_major` and minor tube radius `r_minor` centered at `center` with symmetry axis `axis`.
fn vertical_ray_tilted_torus_z(
    cx: f64,
    cy: f64,
    center: [f64; 3],
    axis: [f64; 3],
    r_major: f64,
    r_minor: f64,
) -> Option<f64> {
    let r_outer = r_major + r_minor;
    let (u_lo, u_hi) =
        vertical_ray_tilted_cylinder_u_interval(cx, cy, center, axis, r_outer, -r_minor, r_minor)?;

    let dx = cx - center[0];
    let dy = cy - center[1];
    let ax = axis[0];
    let ay = axis[1];
    let az = axis[2];
    let h0 = dx * ax + dy * ay;
    let a_coeff = (1.0 - az * az).max(0.0);
    let b_coeff = -h0 * az;
    let c_coeff = dx * dx + dy * dy - h0 * h0;
    let r_minor_sq = r_minor * r_minor;

    let eval_f = |u: f64| -> f64 {
        let s = h0 + u * az;
        let rho_sq = (a_coeff * u * u + 2.0 * b_coeff * u + c_coeff).max(0.0);
        let dr = rho_sq.sqrt() - r_major;
        dr * dr + s * s - r_minor_sq
    };

    let eval_df = |u: f64| -> f64 {
        let rho_sq = (a_coeff * u * u + 2.0 * b_coeff * u + c_coeff).max(0.0);
        let rho = rho_sq.sqrt();
        if rho > 1.0e-12 {
            2.0 * u - 2.0 * r_major * (a_coeff * u + b_coeff) / rho
        } else {
            2.0 * u
        }
    };

    let bisect_root = |mut lo: f64, mut hi: f64| -> f64 {
        for _ in 0..42 {
            let mid = 0.5 * (lo + hi);
            if eval_f(mid) <= 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        0.5 * (lo + hi)
    };

    if eval_f(u_lo) <= 0.0 {
        return Some(center[2] + u_lo);
    }

    let steps = 12usize;
    let du = (u_hi - u_lo) / steps as f64;
    if du <= 1.0e-12 {
        return (eval_f(u_hi) <= 0.0).then_some(center[2] + u_hi);
    }

    let mut t0 = u_lo;
    let mut df0 = eval_df(t0);
    for k in 1..=steps {
        let t1 = if k == steps {
            u_hi
        } else {
            u_lo + du * k as f64
        };
        let f1 = eval_f(t1);
        if f1 <= 0.0 {
            return Some(center[2] + bisect_root(t0, t1));
        }
        let df1 = eval_df(t1);
        if df0 < 0.0 && df1 > 0.0 {
            let mut m_lo = t0;
            let mut m_hi = t1;
            for _ in 0..32 {
                let mid = 0.5 * (m_lo + m_hi);
                if eval_df(mid) < 0.0 {
                    m_lo = mid;
                } else {
                    m_hi = mid;
                }
            }
            let u_min = 0.5 * (m_lo + m_hi);
            if eval_f(u_min) <= 0.0 {
                return Some(center[2] + bisect_root(t0, u_min));
            }
        }
        t0 = t1;
        df0 = df1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::DexelGrid;
    use crate::toolpath::{MachiningPlane, OperationKind, ToolMove, ToolpathOperation};
    use crate::tools::{StockSpec, ToolSpec};

    #[test]
    fn tilted_flat_and_bullnose_endmills_remove_accurate_dexel_volume()
    -> Result<(), Box<dyn std::error::Error>> {
        let stock = StockSpec::BoxStock {
            min_mm: [-20.0, -20.0, 0.0],
            max_mm: [20.0, 20.0, 20.0],
        };
        let tilt_rad = 30.0_f64.to_radians();
        let axis = [tilt_rad.sin(), 0.0, tilt_rad.cos()];
        let tip = [0.0, 0.0, 15.0];

        // 1. Tilted FlatEndMill (R = 5 mm, tilt = 30 deg).
        // Analytical lowest cut Z = tip_z - R * sin(30 deg) = 15.0 - 2.5 = 12.5 mm.
        let flat = ToolSpec::flat_endmill(1, 10.0, 25.0, 8000.0, 600.0, 200.0);
        let flat_op = ToolpathOperation {
            name: "TILTED_FLAT".to_string(),
            kind: OperationKind::ParallelSurfaceFinish,
            plane: MachiningPlane::Xy,
            tool: flat,
            coolant: false,
            safe_z_mm: 25.0,
            moves: vec![
                ToolMove::Rapid { target: tip, axis },
                ToolMove::Linear {
                    target: [0.0, 0.0, 15.0],
                    feed_mm_min: 600.0,
                    axis,
                },
            ],
        };
        let mut flat_grid = DexelGrid::from_stock(&stock, 0.25)?;
        flat_grid.simulate_operation(&flat_op)?;
        let flat_removed = flat_grid.removed_volume_mm3()?;
        assert!(
            flat_removed > 100.0,
            "tilted flat endmill must remove stock"
        );
        let flat_min_z = flat_grid
            .z_top
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let expected_flat_min_z = tip[2] - 5.0 * tilt_rad.sin();
        assert!(
            (flat_min_z - expected_flat_min_z).abs() < 0.2,
            "tilted flat min_z {flat_min_z:.4} differed from analytical {expected_flat_min_z:.4}"
        );

        // 2. Tilted BullNoseEndMill (R = 5 mm, rc = 2 mm, r_flat = 3 mm, tilt = 30 deg).
        // Analytical lowest cut Z = tip_z - r_flat * sin(tilt) - rc * (1 - cos(tilt)).
        let bull = ToolSpec::bull_nose_endmill(2, 10.0, 25.0, 2.0, 8000.0, 600.0, 200.0);
        let bull_op = ToolpathOperation {
            name: "TILTED_BULLNOSE".to_string(),
            kind: OperationKind::ParallelSurfaceFinish,
            plane: MachiningPlane::Xy,
            tool: bull,
            coolant: false,
            safe_z_mm: 25.0,
            moves: vec![
                ToolMove::Rapid { target: tip, axis },
                ToolMove::Linear {
                    target: [0.0, 0.0, 15.0],
                    feed_mm_min: 600.0,
                    axis,
                },
            ],
        };
        let mut bull_grid = DexelGrid::from_stock(&stock, 0.25)?;
        bull_grid.simulate_operation(&bull_op)?;
        let bull_removed = bull_grid.removed_volume_mm3()?;
        assert!(
            bull_removed > 100.0 && bull_removed < flat_removed,
            "tilted bullnose volume ({bull_removed:.2}) should be positive and smaller than flat ({flat_removed:.2})"
        );
        let bull_min_z = bull_grid
            .z_top
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let expected_bull_min_z = tip[2] - 3.0 * tilt_rad.sin() - 2.0 * (1.0 - tilt_rad.cos());
        assert!(
            (bull_min_z - expected_bull_min_z).abs() < 0.2,
            "tilted bullnose min_z {bull_min_z:.4} differed from analytical {expected_bull_min_z:.4}"
        );
        Ok(())
    }
}
