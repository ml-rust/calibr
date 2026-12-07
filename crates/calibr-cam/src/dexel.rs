//! Uniform 2D dexel stock removal simulation and vectorized `numr` gouge verification.

use numr::dtype::DType;
use numr::ops::{BinaryOps, ReduceOps, ScalarOps};
use numr::runtime::cpu::{CpuDevice, CpuRuntime};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;
use serde::{Deserialize, Serialize};

use crate::error::{
    CamError, add3, check_non_negative, check_positive, cross3, dot3, norm3, scale3, sub3,
};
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
                } => {
                    let start = prev_pos.unwrap_or(target);
                    self.sweep_arc(&op.tool, start, target, center_offset, true, axis, step);
                    prev_pos = Some(target);
                    prev_axis = Some(axis);
                }
                ToolMove::ArcCcw {
                    target,
                    center_offset,
                    axis,
                    ..
                } => {
                    let start = prev_pos.unwrap_or(target);
                    self.sweep_arc(&op.tool, start, target, center_offset, false, axis, step);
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

        // Exact 5-axis spherical envelope for BallEndMill: pivot about ball center C = tip + R*axis.
        if tool.kind == ToolKind::BallEndMill {
            let c = add3(tip, scale3(axis, r));
            let (ix_min, ix_max, iy_min, iy_max) = self.cell_window(c[0], c[1], r);
            for iy in iy_min..=iy_max {
                let cy = self.origin_xy[1] + (iy as f64 + 0.5) * self.dy_mm;
                let dy = cy - c[1];
                for ix in ix_min..=ix_max {
                    let cx = self.origin_xy[0] + (ix as f64 + 0.5) * self.dx_mm;
                    let dx = cx - c[0];
                    let d2 = dx * dx + dy * dy;
                    if d2 <= r_guard * r_guard {
                        let idx = iy * self.nx + ix;
                        let z_cut = c[2] - (r * r - d2).max(0.0).sqrt();
                        if z_cut < self.z_top[idx] {
                            self.z_top[idx] = z_cut.max(self.z_bottom[idx]);
                        }
                    }
                }
            }
            return;
        }

        // Standard 3-axis cutter envelope for Flat, BullNose, TwistDrill.
        let (ix_min, ix_max, iy_min, iy_max) = self.cell_window(tip[0], tip[1], r);
        for iy in iy_min..=iy_max {
            let cy = self.origin_xy[1] + (iy as f64 + 0.5) * self.dy_mm;
            let dy = cy - tip[1];
            for ix in ix_min..=ix_max {
                let cx = self.origin_xy[0] + (ix as f64 + 0.5) * self.dx_mm;
                let dx = cx - tip[0];
                let radial = dx.hypot(dy);
                if radial <= r_guard
                    && let Some(dz) = tool.tip_z_offset(radial)
                {
                    let idx = iy * self.nx + ix;
                    let z_cut = tip[2] + dz;
                    if z_cut < self.z_top[idx] {
                        self.z_top[idx] = z_cut.max(self.z_bottom[idx]);
                    }
                }
            }
        }
    }

    fn cell_window(&self, cx: f64, cy: f64, radius: f64) -> (usize, usize, usize, usize) {
        let fx_min = ((cx - radius - self.origin_xy[0]) / self.dx_mm).floor() as isize;
        let fx_max = ((cx + radius - self.origin_xy[0]) / self.dx_mm).ceil() as isize;
        let fy_min = ((cy - radius - self.origin_xy[1]) / self.dy_mm).floor() as isize;
        let fy_max = ((cy + radius - self.origin_xy[1]) / self.dy_mm).ceil() as isize;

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
        let ix_min = (((xmin - dexel.origin_xy[0]) / dexel.dx_mm).floor() as isize)
            .clamp(0, (dexel.nx - 1) as isize) as usize;
        let ix_max = (((xmax - dexel.origin_xy[0]) / dexel.dx_mm).ceil() as isize)
            .clamp(0, (dexel.nx - 1) as isize) as usize;
        let iy_min = (((ymin - dexel.origin_xy[1]) / dexel.dy_mm).floor() as isize)
            .clamp(0, (dexel.ny - 1) as isize) as usize;
        let iy_max = (((ymax - dexel.origin_xy[1]) / dexel.dy_mm).ceil() as isize)
            .clamp(0, (dexel.ny - 1) as isize) as usize;

        for iy in iy_min..=iy_max {
            let cy = dexel.origin_xy[1] + (iy as f64 + 0.5) * dexel.dy_mm;
            for ix in ix_min..=ix_max {
                let cx = dexel.origin_xy[0] + (ix as f64 + 0.5) * dexel.dx_mm;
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
