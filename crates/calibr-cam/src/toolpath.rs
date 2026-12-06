//! CNC toolpath generators for 2.5D milling, 3+2/5-axis surface finishing, and lathe turning.

use std::f64::consts::PI;

use cadr::brep::{BrepModel, SolidId, TessellatedMesh, TessellationLod, tessellate_solid};
use serde::{Deserialize, Serialize};

use crate::error::{
    CamError, add3, check_finite, check_non_negative, check_positive, check_vec3_finite, cross3,
    dot3, norm3, normalize3, scale3, sub3,
};
use crate::tools::{StockSpec, ToolKind, ToolSpec, WorkCoordinateSystem};

/// Default vertical 3-axis spindle tool vector (`+Z`).
pub const Z_AXIS: [f64; 3] = [0.0, 0.0, 1.0];

/// Active controller interpolation plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MachiningPlane {
    /// Milling XY plane (`G17`).
    Xy,
    /// Lathe turning XZ plane (`G18`).
    Xz,
}

impl MachiningPlane {
    /// Returns the canonical G-code plane selection word.
    pub fn gcode(self) -> &'static str {
        match self {
            Self::Xy => "G17",
            Self::Xz => "G18",
        }
    }
}

/// High-level CAM operation category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum OperationKind {
    /// 2.5D constant-engagement adaptive pocket clearing.
    AdaptivePocket,
    /// 2.5D cutter-radius compensated profile contouring with lead-in/lead-out arcs.
    Contour2d,
    /// Spot or peck drilling canned cycles (`G81` / `G83`).
    DrillCycle,
    /// 3+2 or 5-axis parallel ball-endmill surface finishing.
    ParallelSurfaceFinish,
    /// Lathe roughing and profile finishing in `G18` XZ coordinates.
    LatheTurning,
}

/// Single elementary CNC motion or canned cycle with 3-axis or 5-axis tool-axis orientation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ToolMove {
    /// Non-cutting rapid positioning move (`G00`).
    Rapid {
        /// Target tool-tip coordinates `[x, y, z]` in millimeters.
        target: [f64; 3],
        /// Unit tool-axis orientation vector pointing from tip toward spindle.
        axis: [f64; 3],
    },
    /// Linear feed interpolation (`G01`).
    Linear {
        /// Target tool-tip coordinates `[x, y, z]` in millimeters.
        target: [f64; 3],
        /// Feed rate in millimeters per minute.
        feed_mm_min: f64,
        /// Unit tool-axis orientation vector pointing from tip toward spindle.
        axis: [f64; 3],
    },
    /// Clockwise circular or helical arc interpolation (`G02`).
    ArcCw {
        /// Arc endpoint `[x, y, z]` in millimeters.
        target: [f64; 3],
        /// Incremental arc center offset `[i, j]` in `G17` or `[i, k]` in `G18`.
        center_offset: [f64; 2],
        /// Feed rate in millimeters per minute.
        feed_mm_min: f64,
        /// Unit tool-axis orientation vector pointing from tip toward spindle.
        axis: [f64; 3],
    },
    /// Counter-clockwise circular or helical arc interpolation (`G03`).
    ArcCcw {
        /// Arc endpoint `[x, y, z]` in millimeters.
        target: [f64; 3],
        /// Incremental arc center offset `[i, j]` in `G17` or `[i, k]` in `G18`.
        center_offset: [f64; 2],
        /// Feed rate in millimeters per minute.
        feed_mm_min: f64,
        /// Unit tool-axis orientation vector pointing from tip toward spindle.
        axis: [f64; 3],
    },
    /// Drilling canned cycle (`G81` when `peck_depth_mm` is `None`, `G83` when `Some(q)`).
    DrillCycle {
        /// Hole center X coordinate in millimeters.
        x: f64,
        /// Hole center Y coordinate in millimeters.
        y: f64,
        /// Final hole bottom Z coordinate in millimeters.
        z_bottom: f64,
        /// Clearance R-plane Z coordinate in millimeters.
        retract_z: f64,
        /// Optional peck increment `Q` in millimeters (`Some(q)` emits `G83`).
        peck_depth_mm: Option<f64>,
        /// Plunge feed rate in millimeters per minute.
        feed_mm_min: f64,
        /// Unit tool-axis orientation vector pointing from tip toward spindle.
        axis: [f64; 3],
    },
}

impl ToolMove {
    /// Returns the target tool-tip position `[x, y, z]` in millimeters.
    pub fn target(&self) -> [f64; 3] {
        match *self {
            Self::Rapid { target, .. }
            | Self::Linear { target, .. }
            | Self::ArcCw { target, .. }
            | Self::ArcCcw { target, .. } => target,
            Self::DrillCycle {
                x, y, retract_z, ..
            } => [x, y, retract_z],
        }
    }

    /// Returns the unit tool-axis vector `[ax, ay, az]`.
    pub fn axis(&self) -> [f64; 3] {
        match *self {
            Self::Rapid { axis, .. }
            | Self::Linear { axis, .. }
            | Self::ArcCw { axis, .. }
            | Self::ArcCcw { axis, .. }
            | Self::DrillCycle { axis, .. } => axis,
        }
    }

    /// Returns `true` when this move removes material (non-rapid).
    pub fn is_cutting(&self) -> bool {
        !matches!(self, Self::Rapid { .. })
    }

    /// Checks that all coordinates, feed rates, and tool-axis vectors are finite and valid.
    pub fn validate(&self) -> Result<(), CamError> {
        let axis = self.axis();
        let norm = norm3(check_vec3_finite(axis, "move.axis")?);
        if (norm - 1.0).abs() > 1.0e-3 {
            return Err(CamError::InvalidParameter(format!(
                "tool axis must be unit length, got norm {norm}"
            )));
        }
        match *self {
            Self::Rapid { target, .. } => {
                check_vec3_finite(target, "rapid.target")?;
            }
            Self::Linear {
                target,
                feed_mm_min,
                ..
            } => {
                check_vec3_finite(target, "linear.target")?;
                check_positive(feed_mm_min, "linear.feed_mm_min")?;
            }
            Self::ArcCw {
                target,
                center_offset,
                feed_mm_min,
                ..
            }
            | Self::ArcCcw {
                target,
                center_offset,
                feed_mm_min,
                ..
            } => {
                check_vec3_finite(target, "arc.target")?;
                check_finite(center_offset[0], "arc.center_offset[0]")?;
                check_finite(center_offset[1], "arc.center_offset[1]")?;
                check_positive(feed_mm_min, "arc.feed_mm_min")?;
            }
            Self::DrillCycle {
                x,
                y,
                z_bottom,
                retract_z,
                peck_depth_mm,
                feed_mm_min,
                ..
            } => {
                check_finite(x, "drill.x")?;
                check_finite(y, "drill.y")?;
                check_finite(z_bottom, "drill.z_bottom")?;
                check_finite(retract_z, "drill.retract_z")?;
                if retract_z <= z_bottom {
                    return Err(CamError::InvalidParameter(format!(
                        "drill retract_z ({retract_z}) must exceed z_bottom ({z_bottom})"
                    )));
                }
                if let Some(q) = peck_depth_mm {
                    check_positive(q, "drill.peck_depth_mm")?;
                }
                check_positive(feed_mm_min, "drill.feed_mm_min")?;
            }
        }
        Ok(())
    }
}

/// Complete machined toolpath operation bound to a single cutting tool and plane.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolpathOperation {
    /// Human-readable operation label emitted as a G-code comment.
    pub name: String,
    /// High-level operation type.
    pub kind: OperationKind,
    /// Active controller interpolation plane (`G17` or `G18`).
    pub plane: MachiningPlane,
    /// Cutting tool specification for this operation.
    pub tool: ToolSpec,
    /// Whether flood coolant (`M08` / `M09`) is enabled for this operation.
    pub coolant: bool,
    /// Safe clearance Z height in millimeters.
    pub safe_z_mm: f64,
    /// Ordered sequence of toolpath moves.
    pub moves: Vec<ToolMove>,
}

impl ToolpathOperation {
    /// Checks tool, clearance height, and every move in the operation.
    pub fn validate(&self) -> Result<(), CamError> {
        self.tool.validate()?;
        check_finite(self.safe_z_mm, "operation.safe_z_mm")?;
        if self.moves.is_empty() {
            return Err(CamError::Toolpath(format!(
                "operation '{}' contains no moves",
                self.name
            )));
        }
        for mv in &self.moves {
            mv.validate()?;
        }
        Ok(())
    }
}

/// Complete multi-operation CNC CAM program ready for simulation and G-code post-processing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CamProgram {
    /// Numeric program identifier (`Oxxxx`).
    pub program_number: u32,
    /// Descriptive program title.
    pub name: String,
    /// Active work coordinate system datum.
    pub wcs: WorkCoordinateSystem,
    /// Raw stock geometry.
    pub stock: StockSpec,
    /// Ordered list of machining operations.
    pub operations: Vec<ToolpathOperation>,
}

impl CamProgram {
    /// Total number of moves across all operations.
    pub fn total_move_count(&self) -> usize {
        self.operations.iter().map(|op| op.moves.len()).sum()
    }

    /// Checks WCS, stock, and every operation in the program.
    pub fn validate(&self) -> Result<(), CamError> {
        self.wcs.validate()?;
        self.stock.validate()?;
        if self.operations.is_empty() {
            return Err(CamError::Toolpath(
                "CAM program contains no operations".to_string(),
            ));
        }
        for op in &self.operations {
            op.validate()?;
        }
        Ok(())
    }
}

/// Tessellated triangle surface used for 3+2/5-axis surface finishing and dexel gouge checks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriangleSurface {
    /// Vertex positions `[x, y, z]` in millimeters.
    pub positions: Vec<[f64; 3]>,
    /// Triangle vertex index triples `[i0, i1, i2]` with outward CCW winding.
    pub triangles: Vec<[usize; 3]>,
}

impl TriangleSurface {
    /// Builds a [`TriangleSurface`] from raw vertex positions and triangle indices.
    pub fn new(positions: Vec<[f64; 3]>, triangles: Vec<[usize; 3]>) -> Result<Self, CamError> {
        if positions.is_empty() || triangles.is_empty() {
            return Err(CamError::InvalidGeometry(
                "triangle surface must be non-empty".to_string(),
            ));
        }
        for &p in &positions {
            check_vec3_finite(p, "surface.position")?;
        }
        let n = positions.len();
        for &tri in &triangles {
            if tri[0] >= n || tri[1] >= n || tri[2] >= n {
                return Err(CamError::InvalidGeometry(format!(
                    "triangle index {tri:?} out of bounds for {n} vertices"
                )));
            }
        }
        Ok(Self {
            positions,
            triangles,
        })
    }

    /// Converts a `cadr` [`TessellatedMesh`] into a [`TriangleSurface`].
    pub fn from_cadr_mesh(mesh: &TessellatedMesh) -> Result<Self, CamError> {
        Self::new(mesh.welded_positions.clone(), mesh.welded_triangles.clone())
    }

    /// Tessellates a `cadr` B-Rep solid at the requested level of detail into a [`TriangleSurface`].
    pub fn from_brep_solid(
        model: &BrepModel,
        solid: SolidId,
        lod: TessellationLod,
    ) -> Result<Self, CamError> {
        let mesh = tessellate_solid(model, solid, lod)?;
        Self::from_cadr_mesh(&mesh)
    }

    /// Computes the axis-aligned bounding box `(min_mm, max_mm)` of the surface vertices.
    pub fn bounds_mm(&self) -> Result<([f64; 3], [f64; 3]), CamError> {
        if self.positions.is_empty() {
            return Err(CamError::InvalidGeometry(
                "cannot compute bounds of empty surface".to_string(),
            ));
        }
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for &p in &self.positions {
            for axis in 0..3 {
                bmin[axis] = bmin[axis].min(p[axis]);
                bmax[axis] = bmax[axis].max(p[axis]);
            }
        }
        Ok((bmin, bmax))
    }
}

/// Configuration for 2.5D adaptive pocket clearing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaptivePocketConfig {
    /// Operation name.
    pub name: String,
    /// Closed 2D pocket boundary polygon `[x, y]` in millimeters (auto-oriented CCW).
    pub boundary_xy: Vec<[f64; 2]>,
    /// Top stock Z height in millimeters.
    pub top_z_mm: f64,
    /// Target pocket floor Z height in millimeters (`< top_z_mm`).
    pub bottom_z_mm: f64,
    /// Safe rapid clearance Z height in millimeters (`> top_z_mm`).
    pub safe_z_mm: f64,
    /// Radial stepover / optimal engagement width in millimeters (`0 < stepover <= diameter`).
    pub stepover_mm: f64,
    /// Axial stepdown per Z level in millimeters (`> 0`).
    pub stepdown_mm: f64,
    /// Radial wall allowance left uncut in millimeters (`>= 0`).
    pub stock_to_leave_mm: f64,
    /// Optional trochoidal arc pitch along straight clearing spans in millimeters.
    pub trochoidal_pitch_mm: Option<f64>,
}

/// Generates a 2.5D constant-engagement adaptive pocket clearing operation.
pub fn generate_adaptive_pocket(
    tool: &ToolSpec,
    cfg: &AdaptivePocketConfig,
) -> Result<ToolpathOperation, CamError> {
    tool.validate()?;
    if !matches!(
        tool.kind,
        ToolKind::FlatEndMill | ToolKind::BullNoseEndMill | ToolKind::BallEndMill
    ) {
        return Err(CamError::InvalidParameter(format!(
            "adaptive pocket requires an endmill tool, got {:?}",
            tool.kind
        )));
    }
    check_finite(cfg.top_z_mm, "pocket.top_z_mm")?;
    check_finite(cfg.bottom_z_mm, "pocket.bottom_z_mm")?;
    check_finite(cfg.safe_z_mm, "pocket.safe_z_mm")?;
    check_positive(cfg.stepover_mm, "pocket.stepover_mm")?;
    check_positive(cfg.stepdown_mm, "pocket.stepdown_mm")?;
    check_non_negative(cfg.stock_to_leave_mm, "pocket.stock_to_leave_mm")?;

    if cfg.bottom_z_mm >= cfg.top_z_mm {
        return Err(CamError::InvalidParameter(format!(
            "pocket bottom_z_mm ({}) must be < top_z_mm ({})",
            cfg.bottom_z_mm, cfg.top_z_mm
        )));
    }
    if cfg.safe_z_mm <= cfg.top_z_mm {
        return Err(CamError::InvalidParameter(format!(
            "pocket safe_z_mm ({}) must be > top_z_mm ({})",
            cfg.safe_z_mm, cfg.top_z_mm
        )));
    }
    if cfg.stepover_mm > tool.diameter_mm + 1.0e-9 {
        return Err(CamError::InvalidParameter(format!(
            "pocket stepover_mm ({}) must be <= tool diameter ({})",
            cfg.stepover_mm, tool.diameter_mm
        )));
    }

    let poly = normalize_polygon_ccw(&cfg.boundary_xy)?;
    let r_eff = tool.radius_mm() + cfg.stock_to_leave_mm;

    // Build concentric inward offset rings from outermost wall toward pocket center.
    let mut rings: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut offset = r_eff;
    let max_rings = 512_usize;
    for _ in 0..max_rings {
        match offset_polygon_inward(&poly, offset) {
            Some(loop_pts) => {
                rings.push(loop_pts);
                offset += cfg.stepover_mm;
            }
            None => break,
        }
    }

    if rings.is_empty() {
        return Err(CamError::Toolpath(
            "pocket boundary is too narrow for the selected tool radius and stock allowance"
                .to_string(),
        ));
    }

    // Reverse rings so clearing progresses from center outward (constant engagement).
    rings.reverse();

    // Compute centroid of innermost ring for helical / plunge entry and center cleanout.
    let center = polygon_centroid(&rings[0]);
    let z_levels = compute_z_levels(cfg.top_z_mm, cfg.bottom_z_mm, cfg.stepdown_mm);
    let mut moves = Vec::new();

    // Initial rapid to safe height over entry center.
    moves.push(ToolMove::Rapid {
        target: [center[0], center[1], cfg.safe_z_mm],
        axis: Z_AXIS,
    });

    let mut prev_z = cfg.top_z_mm;
    for &z in &z_levels {
        // Rapid above entry point at safe_z or previous level clearance.
        moves.push(ToolMove::Rapid {
            target: [center[0], center[1], (prev_z + 1.0).min(cfg.safe_z_mm)],
            axis: Z_AXIS,
        });

        // Helical ramp entry if room permits, otherwise direct controlled plunge.
        let helix_r = (0.35 * tool.radius_mm()).min(min_distance_to_polygon(center, &rings[0]));
        if helix_r > 0.25 {
            let start_x = center[0] + helix_r;
            let start_y = center[1];
            moves.push(ToolMove::Linear {
                target: [start_x, start_y, prev_z],
                feed_mm_min: tool.feed_mm_min,
                axis: Z_AXIS,
            });
            let z_mid = 0.5 * (prev_z + z);
            moves.push(ToolMove::ArcCcw {
                target: [center[0] - helix_r, start_y, z_mid],
                center_offset: [-helix_r, 0.0],
                feed_mm_min: tool.plunge_mm_min,
                axis: Z_AXIS,
            });
            moves.push(ToolMove::ArcCcw {
                target: [start_x, start_y, z],
                center_offset: [helix_r, 0.0],
                feed_mm_min: tool.plunge_mm_min,
                axis: Z_AXIS,
            });
        } else {
            moves.push(ToolMove::Linear {
                target: [center[0], center[1], z],
                feed_mm_min: tool.plunge_mm_min,
                axis: Z_AXIS,
            });
        }

        // Clean center point at depth so no tiny pillar remains.
        moves.push(ToolMove::Linear {
            target: [center[0], center[1], z],
            feed_mm_min: tool.feed_mm_min,
            axis: Z_AXIS,
        });

        // Traverse inside-out offset loops.
        for (ring_idx, ring) in rings.iter().enumerate() {
            let is_outermost = ring_idx + 1 == rings.len();
            let first = ring[0];
            moves.push(ToolMove::Linear {
                target: [first[0], first[1], z],
                feed_mm_min: tool.feed_mm_min,
                axis: Z_AXIS,
            });

            let m = ring.len();
            for i in 0..m {
                let p0 = ring[i];
                let p1 = ring[(i + 1) % m];
                if let Some(pitch) = cfg.trochoidal_pitch_mm
                    && !is_outermost
                    && pitch > 0.0
                {
                    emit_trochoidal_segment(
                        p0,
                        p1,
                        z,
                        pitch,
                        0.15 * cfg.stepover_mm,
                        tool.feed_mm_min,
                        &mut moves,
                    );
                } else {
                    moves.push(ToolMove::Linear {
                        target: [p1[0], p1[1], z],
                        feed_mm_min: tool.feed_mm_min,
                        axis: Z_AXIS,
                    });
                }
            }
        }

        prev_z = z;
    }

    // Final retract to safe Z.
    let last_xy = moves
        .last()
        .map(|mv| {
            let t = mv.target();
            [t[0], t[1]]
        })
        .unwrap_or(center);
    moves.push(ToolMove::Rapid {
        target: [last_xy[0], last_xy[1], cfg.safe_z_mm],
        axis: Z_AXIS,
    });

    Ok(ToolpathOperation {
        name: cfg.name.clone(),
        kind: OperationKind::AdaptivePocket,
        plane: MachiningPlane::Xy,
        tool: tool.clone(),
        coolant: true,
        safe_z_mm: cfg.safe_z_mm,
        moves,
    })
}

/// Cutter compensation side for 2.5D profile contouring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ContourSide {
    /// Offset cutter outside the closed part profile.
    Outer,
    /// Offset cutter inside the closed pocket/slot profile.
    Inner,
}

/// Configuration for 2.5D cutter-radius compensated contouring with lead-in/lead-out arcs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Contour2dConfig {
    /// Operation name.
    pub name: String,
    /// Closed 2D profile polygon `[x, y]` in millimeters (auto-oriented CCW).
    pub profile_xy: Vec<[f64; 2]>,
    /// Whether the cutter stays outside (`Outer`) or inside (`Inner`) the profile.
    pub side: ContourSide,
    /// Top stock Z height in millimeters.
    pub top_z_mm: f64,
    /// Final contour bottom Z height in millimeters (`< top_z_mm`).
    pub bottom_z_mm: f64,
    /// Safe rapid clearance Z height in millimeters (`> top_z_mm`).
    pub safe_z_mm: f64,
    /// Axial stepdown per Z pass in millimeters (`> 0`).
    pub stepdown_mm: f64,
    /// Tangent lead-in / lead-out circular arc radius in millimeters (`> 0`).
    pub lead_radius_mm: f64,
    /// Radial finishing allowance in millimeters (`>= 0`).
    pub stock_to_leave_mm: f64,
}

/// Generates a 2.5D cutter-radius compensated contour toolpath with tangent lead-in/lead-out arcs
/// and exact circular corner roll-arounds on convex outer corners.
pub fn generate_contour_2d(
    tool: &ToolSpec,
    cfg: &Contour2dConfig,
) -> Result<ToolpathOperation, CamError> {
    tool.validate()?;
    if !matches!(
        tool.kind,
        ToolKind::FlatEndMill | ToolKind::BullNoseEndMill | ToolKind::BallEndMill
    ) {
        return Err(CamError::InvalidParameter(format!(
            "2D contour requires an endmill tool, got {:?}",
            tool.kind
        )));
    }
    check_finite(cfg.top_z_mm, "contour.top_z_mm")?;
    check_finite(cfg.bottom_z_mm, "contour.bottom_z_mm")?;
    check_finite(cfg.safe_z_mm, "contour.safe_z_mm")?;
    check_positive(cfg.stepdown_mm, "contour.stepdown_mm")?;
    check_positive(cfg.lead_radius_mm, "contour.lead_radius_mm")?;
    check_non_negative(cfg.stock_to_leave_mm, "contour.stock_to_leave_mm")?;

    if cfg.bottom_z_mm >= cfg.top_z_mm {
        return Err(CamError::InvalidParameter(format!(
            "contour bottom_z_mm ({}) must be < top_z_mm ({})",
            cfg.bottom_z_mm, cfg.top_z_mm
        )));
    }
    if cfg.safe_z_mm <= cfg.top_z_mm {
        return Err(CamError::InvalidParameter(format!(
            "contour safe_z_mm ({}) must be > top_z_mm ({})",
            cfg.safe_z_mm, cfg.top_z_mm
        )));
    }

    let poly = normalize_polygon_ccw(&cfg.profile_xy)?;
    let offset_dist = tool.radius_mm() + cfg.stock_to_leave_mm;
    let z_levels = compute_z_levels(cfg.top_z_mm, cfg.bottom_z_mm, cfg.stepdown_mm);
    let mut moves = Vec::new();

    match cfg.side {
        ContourSide::Outer => {
            // Compute outward offset edges with exact circular corner roll arcs around convex
            // vertices so cutter center maintains constant distance `offset_dist` from the part.
            let n = poly.len();
            let mut segs: Vec<([f64; 2], [f64; 2], [f64; 2])> = Vec::with_capacity(n);
            for i in 0..n {
                let a = poly[i];
                let b = poly[(i + 1) % n];
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                let len = dx.hypot(dy);
                if len <= 1.0e-9 {
                    return Err(CamError::InvalidGeometry(
                        "contour profile contains zero-length edge".to_string(),
                    ));
                }
                // For CCW polygon, outward normal is (+dy/len, -dx/len).
                let out_n = [dy / len, -dx / len];
                let p0 = [a[0] + offset_dist * out_n[0], a[1] + offset_dist * out_n[1]];
                let p1 = [b[0] + offset_dist * out_n[0], b[1] + offset_dist * out_n[1]];
                segs.push((p0, p1, b));
            }

            // Entry point at midpoint of first offset segment; tangent along segment 0.
            let (s0_start, s0_end, _) = segs[0];
            let entry = [
                0.5 * (s0_start[0] + s0_end[0]),
                0.5 * (s0_start[1] + s0_end[1]),
            ];
            let dir0 = unit_vec2([s0_end[0] - s0_start[0], s0_end[1] - s0_start[1]])?;
            let out_n0 = [dir0[1], -dir0[0]];

            // 90-degree tangent lead-in arc on the air side (+out_n0).
            let r_lead = cfg.lead_radius_mm;
            let arc_center = [entry[0] + r_lead * out_n0[0], entry[1] + r_lead * out_n0[1]];
            let lead_in_start = [
                arc_center[0] - r_lead * dir0[0],
                arc_center[1] - r_lead * dir0[1],
            ];
            let lead_out_end = [
                arc_center[0] + r_lead * dir0[0],
                arc_center[1] + r_lead * dir0[1],
            ];

            for &z in &z_levels {
                moves.push(ToolMove::Rapid {
                    target: [lead_in_start[0], lead_in_start[1], cfg.safe_z_mm],
                    axis: Z_AXIS,
                });
                moves.push(ToolMove::Linear {
                    target: [lead_in_start[0], lead_in_start[1], z],
                    feed_mm_min: tool.plunge_mm_min,
                    axis: Z_AXIS,
                });
                // Tangent lead-in arc (CCW from lead_in_start to entry).
                moves.push(ToolMove::ArcCcw {
                    target: [entry[0], entry[1], z],
                    center_offset: [
                        arc_center[0] - lead_in_start[0],
                        arc_center[1] - lead_in_start[1],
                    ],
                    feed_mm_min: tool.feed_mm_min,
                    axis: Z_AXIS,
                });

                // Remainder of first segment + all corners & segments + return to entry.
                moves.push(ToolMove::Linear {
                    target: [s0_end[0], s0_end[1], z],
                    feed_mm_min: tool.feed_mm_min,
                    axis: Z_AXIS,
                });
                for i in 0..n {
                    let (_, prev_end, corner) = segs[i];
                    let (next_start, next_end, _) = segs[(i + 1) % n];
                    if (next_start[0] - prev_end[0]).hypot(next_start[1] - prev_end[1]) > 1.0e-6 {
                        moves.push(ToolMove::ArcCcw {
                            target: [next_start[0], next_start[1], z],
                            center_offset: [corner[0] - prev_end[0], corner[1] - prev_end[1]],
                            feed_mm_min: tool.feed_mm_min,
                            axis: Z_AXIS,
                        });
                    }
                    if i + 1 < n {
                        moves.push(ToolMove::Linear {
                            target: [next_end[0], next_end[1], z],
                            feed_mm_min: tool.feed_mm_min,
                            axis: Z_AXIS,
                        });
                    }
                }
                moves.push(ToolMove::Linear {
                    target: [entry[0], entry[1], z],
                    feed_mm_min: tool.feed_mm_min,
                    axis: Z_AXIS,
                });

                // Tangent lead-out arc back into air.
                moves.push(ToolMove::ArcCcw {
                    target: [lead_out_end[0], lead_out_end[1], z],
                    center_offset: [arc_center[0] - entry[0], arc_center[1] - entry[1]],
                    feed_mm_min: tool.feed_mm_min,
                    axis: Z_AXIS,
                });
                moves.push(ToolMove::Rapid {
                    target: [lead_out_end[0], lead_out_end[1], cfg.safe_z_mm],
                    axis: Z_AXIS,
                });
            }
        }
        ContourSide::Inner => {
            let inner = offset_polygon_inward(&poly, offset_dist).ok_or_else(|| {
                CamError::Toolpath(
                    "inner contour collapsed for the selected tool radius and allowance"
                        .to_string(),
                )
            })?;
            let n = inner.len();
            let entry = [
                0.5 * (inner[0][0] + inner[1][0]),
                0.5 * (inner[0][1] + inner[1][1]),
            ];
            let dir0 = unit_vec2([inner[1][0] - inner[0][0], inner[1][1] - inner[0][1]])?;
            let in_n0 = [-dir0[1], dir0[0]];
            let r_lead = cfg
                .lead_radius_mm
                .min(0.4 * min_distance_to_polygon(polygon_centroid(&inner), &inner).max(0.5));
            let arc_center = [entry[0] + r_lead * in_n0[0], entry[1] + r_lead * in_n0[1]];
            let lead_in_start = [
                arc_center[0] - r_lead * dir0[0],
                arc_center[1] - r_lead * dir0[1],
            ];
            let lead_out_end = [
                arc_center[0] + r_lead * dir0[0],
                arc_center[1] + r_lead * dir0[1],
            ];

            for &z in &z_levels {
                moves.push(ToolMove::Rapid {
                    target: [lead_in_start[0], lead_in_start[1], cfg.safe_z_mm],
                    axis: Z_AXIS,
                });
                moves.push(ToolMove::Linear {
                    target: [lead_in_start[0], lead_in_start[1], z],
                    feed_mm_min: tool.plunge_mm_min,
                    axis: Z_AXIS,
                });
                moves.push(ToolMove::ArcCw {
                    target: [entry[0], entry[1], z],
                    center_offset: [
                        arc_center[0] - lead_in_start[0],
                        arc_center[1] - lead_in_start[1],
                    ],
                    feed_mm_min: tool.feed_mm_min,
                    axis: Z_AXIS,
                });
                for i in 1..=n {
                    let pt = inner[i % n];
                    moves.push(ToolMove::Linear {
                        target: [pt[0], pt[1], z],
                        feed_mm_min: tool.feed_mm_min,
                        axis: Z_AXIS,
                    });
                }
                moves.push(ToolMove::Linear {
                    target: [entry[0], entry[1], z],
                    feed_mm_min: tool.feed_mm_min,
                    axis: Z_AXIS,
                });
                moves.push(ToolMove::ArcCw {
                    target: [lead_out_end[0], lead_out_end[1], z],
                    center_offset: [arc_center[0] - entry[0], arc_center[1] - entry[1]],
                    feed_mm_min: tool.feed_mm_min,
                    axis: Z_AXIS,
                });
                moves.push(ToolMove::Rapid {
                    target: [lead_out_end[0], lead_out_end[1], cfg.safe_z_mm],
                    axis: Z_AXIS,
                });
            }
        }
    }

    Ok(ToolpathOperation {
        name: cfg.name.clone(),
        kind: OperationKind::Contour2d,
        plane: MachiningPlane::Xy,
        tool: tool.clone(),
        coolant: true,
        safe_z_mm: cfg.safe_z_mm,
        moves,
    })
}

/// Single hole definition for spot or peck drilling cycles.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DrillHole {
    /// Hole center `[x, y]` in millimeters.
    pub center_xy: [f64; 2],
    /// Top surface Z coordinate at the hole entry in millimeters.
    pub top_z_mm: f64,
    /// Positive drilling depth below `top_z_mm` in millimeters (`> 0`).
    pub depth_mm: f64,
}

/// Configuration for canned drilling cycles (`G81` spot / `G83` peck).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrillCycleConfig {
    /// Operation name.
    pub name: String,
    /// Ordered list of holes to drill.
    pub holes: Vec<DrillHole>,
    /// Safe rapid clearance Z height in millimeters.
    pub safe_z_mm: f64,
    /// Retract plane clearance above each hole's `top_z_mm` in millimeters (`> 0`).
    pub retract_clearance_mm: f64,
    /// Optional peck depth `Q` in millimeters (`None` -> `G81`, `Some(q)` -> `G83`).
    pub peck_depth_mm: Option<f64>,
}

/// Generates spot (`G81`) or peck (`G83`) drilling cycle moves from hole centers and depths.
pub fn generate_drill_cycles(
    tool: &ToolSpec,
    cfg: &DrillCycleConfig,
) -> Result<ToolpathOperation, CamError> {
    tool.validate()?;
    if tool.kind != ToolKind::TwistDrill {
        return Err(CamError::InvalidParameter(format!(
            "drill cycle requires TwistDrill tool, got {:?}",
            tool.kind
        )));
    }
    if cfg.holes.is_empty() {
        return Err(CamError::InvalidParameter(
            "drill cycle requires at least one hole".to_string(),
        ));
    }
    check_finite(cfg.safe_z_mm, "drill.safe_z_mm")?;
    check_positive(cfg.retract_clearance_mm, "drill.retract_clearance_mm")?;
    if let Some(q) = cfg.peck_depth_mm {
        check_positive(q, "drill.peck_depth_mm")?;
    }

    let mut moves = Vec::with_capacity(cfg.holes.len() * 2 + 1);
    for hole in &cfg.holes {
        check_finite(hole.center_xy[0], "hole.x")?;
        check_finite(hole.center_xy[1], "hole.y")?;
        check_finite(hole.top_z_mm, "hole.top_z_mm")?;
        check_positive(hole.depth_mm, "hole.depth_mm")?;
        let retract_z = hole.top_z_mm + cfg.retract_clearance_mm;
        if cfg.safe_z_mm < retract_z {
            return Err(CamError::InvalidParameter(format!(
                "drill safe_z_mm ({}) must be >= retract_z ({retract_z})",
                cfg.safe_z_mm
            )));
        }
        moves.push(ToolMove::Rapid {
            target: [hole.center_xy[0], hole.center_xy[1], cfg.safe_z_mm],
            axis: Z_AXIS,
        });
        moves.push(ToolMove::DrillCycle {
            x: hole.center_xy[0],
            y: hole.center_xy[1],
            z_bottom: hole.top_z_mm - hole.depth_mm,
            retract_z,
            peck_depth_mm: cfg.peck_depth_mm,
            feed_mm_min: tool.plunge_mm_min,
            axis: Z_AXIS,
        });
    }

    if let Some(last) = cfg.holes.last() {
        moves.push(ToolMove::Rapid {
            target: [last.center_xy[0], last.center_xy[1], cfg.safe_z_mm],
            axis: Z_AXIS,
        });
    }

    Ok(ToolpathOperation {
        name: cfg.name.clone(),
        kind: OperationKind::DrillCycle,
        plane: MachiningPlane::Xy,
        tool: tool.clone(),
        coolant: true,
        safe_z_mm: cfg.safe_z_mm,
        moves,
    })
}

/// Configuration for 3+2 or 5-axis parallel ball-endmill surface finishing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParallelFinishConfig {
    /// Operation name.
    pub name: String,
    /// Cross-feed stepover between parallel passes in millimeters (`> 0`).
    pub stepover_mm: f64,
    /// Along-pass sampling interval in millimeters (`> 0`).
    pub sample_step_mm: f64,
    /// Scan direction angle in the XY plane in degrees (`0.0` scans along `+X`).
    pub scan_angle_deg: f64,
    /// Safe rapid clearance Z height in millimeters.
    pub safe_z_mm: f64,
    /// Positive surface offset allowance in millimeters (`>= 0`).
    pub stock_to_leave_mm: f64,
    /// 5-axis lead angle in degrees tilted forward along the feed direction.
    pub lead_angle_deg: f64,
    /// 5-axis side tilt angle in degrees tilted perpendicular to the feed direction.
    pub tilt_angle_deg: f64,
    /// When `true`, aligns the base tool axis to the local surface normal before applying
    /// `lead_angle_deg` and `tilt_angle_deg`. When `false`, starts from `+Z`.
    pub five_axis_normal_follow: bool,
    /// Optional minimum floor Z clamp in millimeters (skips samples below `min_z_mm`).
    pub min_z_mm: Option<f64>,
}

/// Precomputed triangle data for exact ball-drop surface-normal offset finishing.
struct DropTriangle {
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
    normal: [f64; 3],
    xy_min: [f64; 2],
    xy_max: [f64; 2],
}

/// Generates a gouge-free 3+2 or 5-axis parallel ball-endmill surface finishing toolpath over a
/// tessellated B-Rep surface.
///
/// Uses exact analytical ball-drop (face + edge + vertex) to position the ball center at distance
/// `>= tool.radius_mm() + stock_to_leave_mm` from every triangle, then pivots the unit tool-axis
/// vector about the ball center by the surface normal and lead/tilt angles.
pub fn generate_parallel_surface_finish(
    tool: &ToolSpec,
    surface: &TriangleSurface,
    cfg: &ParallelFinishConfig,
) -> Result<ToolpathOperation, CamError> {
    tool.validate()?;
    if tool.kind != ToolKind::BallEndMill {
        return Err(CamError::InvalidParameter(format!(
            "parallel surface finish requires BallEndMill, got {:?}",
            tool.kind
        )));
    }
    check_positive(cfg.stepover_mm, "finish.stepover_mm")?;
    check_positive(cfg.sample_step_mm, "finish.sample_step_mm")?;
    check_finite(cfg.scan_angle_deg, "finish.scan_angle_deg")?;
    check_finite(cfg.safe_z_mm, "finish.safe_z_mm")?;
    check_non_negative(cfg.stock_to_leave_mm, "finish.stock_to_leave_mm")?;
    check_finite(cfg.lead_angle_deg, "finish.lead_angle_deg")?;
    check_finite(cfg.tilt_angle_deg, "finish.tilt_angle_deg")?;

    let (bmin, bmax) = surface.bounds_mm()?;
    if cfg.safe_z_mm <= bmax[2] {
        return Err(CamError::InvalidParameter(format!(
            "finish safe_z_mm ({}) must exceed surface max Z ({})",
            cfg.safe_z_mm, bmax[2]
        )));
    }

    let r_tool = tool.radius_mm();
    let r_eff = r_tool + cfg.stock_to_leave_mm;

    let mut tris = Vec::with_capacity(surface.triangles.len());
    for &tri in &surface.triangles {
        let v0 = surface.positions[tri[0]];
        let v1 = surface.positions[tri[1]];
        let v2 = surface.positions[tri[2]];
        let raw_n = cross3(sub3(v1, v0), sub3(v2, v0));
        let n_len = norm3(raw_n);
        if n_len <= 1.0e-12 {
            continue;
        }
        let normal = scale3(raw_n, n_len.recip());
        let xy_min = [
            v0[0].min(v1[0]).min(v2[0]) - r_eff,
            v0[1].min(v1[1]).min(v2[1]) - r_eff,
        ];
        let xy_max = [
            v0[0].max(v1[0]).max(v2[0]) + r_eff,
            v0[1].max(v1[1]).max(v2[1]) + r_eff,
        ];
        tris.push(DropTriangle {
            v0,
            v1,
            v2,
            normal,
            xy_min,
            xy_max,
        });
    }

    if tris.is_empty() {
        return Err(CamError::InvalidGeometry(
            "surface contains no non-degenerate triangles".to_string(),
        ));
    }

    let theta = cfg.scan_angle_deg.to_radians();
    let cos_t = theta.cos();
    let sin_t = theta.sin();
    let scan_dir = [cos_t, sin_t];
    let step_dir = [-sin_t, cos_t];

    // Project bounding box corners into (u, v) scan frame.
    let corners = [
        [bmin[0], bmin[1]],
        [bmax[0], bmin[1]],
        [bmax[0], bmax[1]],
        [bmin[0], bmax[1]],
    ];
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for c in corners {
        let u = c[0] * scan_dir[0] + c[1] * scan_dir[1];
        let v = c[0] * step_dir[0] + c[1] * step_dir[1];
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
    }

    let n_lines = (((v_max - v_min) / cfg.stepover_mm).ceil() as usize).max(1) + 1;
    let n_samples = (((u_max - u_min) / cfg.sample_step_mm).ceil() as usize).max(1) + 1;
    let min_z_filter = cfg.min_z_mm.unwrap_or(bmin[2]);

    let mut moves = Vec::new();
    let mut has_started = false;

    for line_idx in 0..n_lines {
        let v = (v_min + line_idx as f64 * cfg.stepover_mm).min(v_max);
        let reverse = line_idx % 2 == 1;
        let feed_sign = if reverse { -1.0 } else { 1.0 };
        let feed_dir_3d = [scan_dir[0] * feed_sign, scan_dir[1] * feed_sign, 0.0];

        let mut line_pts: Vec<([f64; 3], [f64; 3], [f64; 3])> = Vec::new();
        for s_idx in 0..n_samples {
            let frac = if n_samples > 1 {
                s_idx as f64 / (n_samples - 1) as f64
            } else {
                0.0
            };
            let u = if reverse {
                u_max - frac * (u_max - u_min)
            } else {
                u_min + frac * (u_max - u_min)
            };
            let x = u * scan_dir[0] + v * step_dir[0];
            let y = u * scan_dir[1] + v * step_dir[1];

            if let Some((z_center, contact_normal)) = drop_ball_on_mesh(x, y, r_eff, &tris) {
                if z_center - r_eff < min_z_filter - 1.0e-6 {
                    continue;
                }
                let axis = compute_five_axis_vector(
                    contact_normal,
                    feed_dir_3d,
                    cfg.five_axis_normal_follow,
                    cfg.lead_angle_deg,
                    cfg.tilt_angle_deg,
                )?;
                let ball_center = [x, y, z_center];
                let tip = sub3(ball_center, scale3(axis, r_tool));
                line_pts.push((tip, axis, ball_center));
            }
        }

        if line_pts.is_empty() {
            continue;
        }

        // Adaptively subdivide any span whose chord dips below the exact ball-drop surface.
        let mut refined_pts: Vec<([f64; 3], [f64; 3])> = Vec::with_capacity(line_pts.len());
        refined_pts.push((line_pts[0].0, line_pts[0].1));
        for win in line_pts.windows(2) {
            subdivide_finish_span(
                win[0],
                win[1],
                r_tool,
                r_eff,
                feed_dir_3d,
                cfg,
                &tris,
                0,
                &mut refined_pts,
            )?;
        }

        let (first_tip, first_axis) = refined_pts[0];
        if !has_started {
            moves.push(ToolMove::Rapid {
                target: [first_tip[0], first_tip[1], cfg.safe_z_mm],
                axis: first_axis,
            });
            moves.push(ToolMove::Linear {
                target: first_tip,
                feed_mm_min: tool.plunge_mm_min,
                axis: first_axis,
            });
            has_started = true;
        } else {
            // Retract safely to safe_z_mm between parallel passes so convex transitions never gouge.
            let prev = moves.last().map(ToolMove::target).unwrap_or(first_tip);
            moves.push(ToolMove::Rapid {
                target: [prev[0], prev[1], cfg.safe_z_mm],
                axis: Z_AXIS,
            });
            moves.push(ToolMove::Rapid {
                target: [first_tip[0], first_tip[1], cfg.safe_z_mm],
                axis: first_axis,
            });
            moves.push(ToolMove::Linear {
                target: first_tip,
                feed_mm_min: tool.plunge_mm_min,
                axis: first_axis,
            });
        }

        for &(tip, axis) in refined_pts.iter().skip(1) {
            moves.push(ToolMove::Linear {
                target: tip,
                feed_mm_min: tool.feed_mm_min,
                axis,
            });
        }
    }

    if moves.is_empty() {
        return Err(CamError::Toolpath(
            "parallel surface finish produced zero surface contact samples".to_string(),
        ));
    }

    if let Some(last) = moves.last() {
        let t = last.target();
        moves.push(ToolMove::Rapid {
            target: [t[0], t[1], cfg.safe_z_mm],
            axis: Z_AXIS,
        });
    }

    Ok(ToolpathOperation {
        name: cfg.name.clone(),
        kind: OperationKind::ParallelSurfaceFinish,
        plane: MachiningPlane::Xy,
        tool: tool.clone(),
        coolant: true,
        safe_z_mm: cfg.safe_z_mm,
        moves,
    })
}

/// Single `(z_mm, radius_mm)` control point along a lathe turning profile.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LatheProfilePoint {
    /// Axial position along the spindle Z axis in millimeters (0 at front face, negative toward chuck).
    pub z_mm: f64,
    /// Radial distance from the spindle centerline in millimeters (`>= 0`).
    pub radius_mm: f64,
}

/// Configuration for `G18` XZ lathe roughing and profile finishing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatheTurningConfig {
    /// Operation name.
    pub name: String,
    /// Ordered profile points from front face (`z_max`) toward chuck (`z_min`).
    pub profile: Vec<LatheProfilePoint>,
    /// Initial cylindrical bar stock outer radius in millimeters (`> 0`).
    pub stock_radius_mm: f64,
    /// Axial chuck-side limit of the stock in millimeters.
    pub stock_z_min_mm: f64,
    /// Axial front face Z coordinate of the stock in millimeters (`> stock_z_min_mm`).
    pub stock_z_max_mm: f64,
    /// Radial depth of cut per roughing pass in millimeters (`> 0`).
    pub depth_of_cut_mm: f64,
    /// Radial allowance left by roughing for the finishing pass in millimeters (`>= 0`).
    pub finish_allowance_mm: f64,
    /// Radial and axial rapid clearance in millimeters (`> 0`).
    pub retract_clearance_mm: f64,
    /// Roughing feed rate in millimeters per minute (`> 0`).
    pub rough_feed_mm_min: f64,
    /// Finishing feed rate in millimeters per minute (`> 0`).
    pub finish_feed_mm_min: f64,
}

/// Generates a `G18` XZ lathe turning operation with stepped roughing passes and a final profile
/// finishing pass.
///
/// Tool targets are encoded in lathe XZ coordinates `[radius_mm, 0.0, z_mm]` with tool axis
/// `[1.0, 0.0, 0.0]`.
pub fn generate_lathe_turning(
    tool: &ToolSpec,
    cfg: &LatheTurningConfig,
) -> Result<ToolpathOperation, CamError> {
    tool.validate()?;
    if tool.kind != ToolKind::LatheTurningInsert {
        return Err(CamError::InvalidParameter(format!(
            "lathe turning requires LatheTurningInsert tool, got {:?}",
            tool.kind
        )));
    }
    if cfg.profile.len() < 2 {
        return Err(CamError::InvalidGeometry(
            "lathe profile requires at least 2 points".to_string(),
        ));
    }
    check_positive(cfg.stock_radius_mm, "lathe.stock_radius_mm")?;
    check_finite(cfg.stock_z_min_mm, "lathe.stock_z_min_mm")?;
    check_finite(cfg.stock_z_max_mm, "lathe.stock_z_max_mm")?;
    check_positive(cfg.depth_of_cut_mm, "lathe.depth_of_cut_mm")?;
    check_non_negative(cfg.finish_allowance_mm, "lathe.finish_allowance_mm")?;
    check_positive(cfg.retract_clearance_mm, "lathe.retract_clearance_mm")?;
    check_positive(cfg.rough_feed_mm_min, "lathe.rough_feed_mm_min")?;
    check_positive(cfg.finish_feed_mm_min, "lathe.finish_feed_mm_min")?;

    if cfg.stock_z_max_mm <= cfg.stock_z_min_mm {
        return Err(CamError::InvalidParameter(
            "lathe stock_z_max_mm must exceed stock_z_min_mm".to_string(),
        ));
    }

    let mut min_profile_r = f64::INFINITY;
    for pt in &cfg.profile {
        check_finite(pt.z_mm, "lathe.profile.z_mm")?;
        check_non_negative(pt.radius_mm, "lathe.profile.radius_mm")?;
        if pt.radius_mm > cfg.stock_radius_mm + 1.0e-6 {
            return Err(CamError::InvalidGeometry(format!(
                "profile radius ({}) exceeds stock_radius_mm ({})",
                pt.radius_mm, cfg.stock_radius_mm
            )));
        }
        min_profile_r = min_profile_r.min(pt.radius_mm);
    }

    let lathe_axis = [1.0, 0.0, 0.0];
    let safe_x = cfg.stock_radius_mm + cfg.retract_clearance_mm;
    let safe_z = cfg.stock_z_max_mm + cfg.retract_clearance_mm;
    let mut moves = Vec::new();

    moves.push(ToolMove::Rapid {
        target: [safe_x, 0.0, safe_z],
        axis: lathe_axis,
    });

    // Roughing passes from stock_radius down to min_profile_r + finish_allowance.
    let target_rough_min = min_profile_r + cfg.finish_allowance_mm;
    let mut cur_r = cfg.stock_radius_mm - cfg.depth_of_cut_mm;
    while cur_r + 1.0e-9 >= target_rough_min {
        let pass_r = cur_r.max(target_rough_min);
        if let Some(z_stop) = find_lathe_z_stop(&cfg.profile, pass_r, cfg.finish_allowance_mm)
            && z_stop < cfg.stock_z_max_mm - 1.0e-6
        {
            moves.push(ToolMove::Rapid {
                target: [pass_r, 0.0, safe_z],
                axis: lathe_axis,
            });
            moves.push(ToolMove::Linear {
                target: [pass_r, 0.0, z_stop],
                feed_mm_min: cfg.rough_feed_mm_min,
                axis: lathe_axis,
            });
            // 45-degree chip-relief retract.
            moves.push(ToolMove::Linear {
                target: [
                    (pass_r + cfg.retract_clearance_mm).min(safe_x),
                    0.0,
                    (z_stop + cfg.retract_clearance_mm).min(safe_z),
                ],
                feed_mm_min: cfg.rough_feed_mm_min,
                axis: lathe_axis,
            });
            moves.push(ToolMove::Rapid {
                target: [safe_x, 0.0, safe_z],
                axis: lathe_axis,
            });
        }
        if (pass_r - target_rough_min).abs() <= 1.0e-9 {
            break;
        }
        cur_r -= cfg.depth_of_cut_mm;
        if cur_r < target_rough_min {
            cur_r = target_rough_min;
        }
    }

    // Finishing pass along the exact stepped/tapered profile.
    let first = cfg.profile[0];
    moves.push(ToolMove::Rapid {
        target: [first.radius_mm, 0.0, safe_z],
        axis: lathe_axis,
    });
    moves.push(ToolMove::Linear {
        target: [first.radius_mm, 0.0, first.z_mm],
        feed_mm_min: cfg.finish_feed_mm_min,
        axis: lathe_axis,
    });
    for pt in cfg.profile.iter().skip(1) {
        moves.push(ToolMove::Linear {
            target: [pt.radius_mm, 0.0, pt.z_mm],
            feed_mm_min: cfg.finish_feed_mm_min,
            axis: lathe_axis,
        });
    }

    // Final retract clear of stock.
    let last = cfg.profile[cfg.profile.len() - 1];
    moves.push(ToolMove::Linear {
        target: [safe_x, 0.0, last.z_mm],
        feed_mm_min: cfg.finish_feed_mm_min,
        axis: lathe_axis,
    });
    moves.push(ToolMove::Rapid {
        target: [safe_x, 0.0, safe_z],
        axis: lathe_axis,
    });

    Ok(ToolpathOperation {
        name: cfg.name.clone(),
        kind: OperationKind::LatheTurning,
        plane: MachiningPlane::Xz,
        tool: tool.clone(),
        coolant: true,
        safe_z_mm: safe_z,
        moves,
    })
}

fn find_lathe_z_stop(
    profile: &[LatheProfilePoint],
    pass_r: f64,
    finish_allowance: f64,
) -> Option<f64> {
    let mut z_stop: Option<f64> = None;
    for win in profile.windows(2) {
        let a = win[0];
        let b = win[1];
        let ra = a.radius_mm + finish_allowance;
        let rb = b.radius_mm + finish_allowance;
        if ra <= pass_r + 1.0e-9 && rb <= pass_r + 1.0e-9 {
            z_stop = Some(b.z_mm);
        } else if ra <= pass_r + 1.0e-9 && rb > pass_r + 1.0e-9 {
            let t = ((pass_r - ra) / (rb - ra)).clamp(0.0, 1.0);
            let z_hit = a.z_mm + t * (b.z_mm - a.z_mm);
            return Some(z_hit);
        } else {
            break;
        }
    }
    z_stop
}

fn compute_z_levels(top_z: f64, bottom_z: f64, stepdown: f64) -> Vec<f64> {
    let depth = top_z - bottom_z;
    let count = (depth / stepdown).ceil().max(1.0) as usize;
    let dz = depth / count as f64;
    let mut levels = Vec::with_capacity(count);
    for i in 1..=count {
        let z = if i == count {
            bottom_z
        } else {
            top_z - i as f64 * dz
        };
        levels.push(z);
    }
    levels
}

fn normalize_polygon_ccw(pts: &[[f64; 2]]) -> Result<Vec<[f64; 2]>, CamError> {
    if pts.len() < 3 {
        return Err(CamError::InvalidGeometry(
            "2D polygon must contain at least 3 vertices".to_string(),
        ));
    }
    for (idx, p) in pts.iter().enumerate() {
        check_finite(p[0], &format!("polygon[{idx}].x"))?;
        check_finite(p[1], &format!("polygon[{idx}].y"))?;
    }
    let mut out = pts.to_vec();
    let area = signed_area_2d(&out);
    if area.abs() <= 1.0e-9 {
        return Err(CamError::InvalidGeometry(
            "2D polygon has zero area".to_string(),
        ));
    }
    if area < 0.0 {
        out.reverse();
    }
    Ok(out)
}

fn signed_area_2d(pts: &[[f64; 2]]) -> f64 {
    let n = pts.len();
    let mut sum = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

fn polygon_centroid(pts: &[[f64; 2]]) -> [f64; 2] {
    let inv = (pts.len().max(1) as f64).recip();
    let mut cx = 0.0;
    let mut cy = 0.0;
    for p in pts {
        cx += p[0];
        cy += p[1];
    }
    [cx * inv, cy * inv]
}

fn min_distance_to_polygon(pt: [f64; 2], poly: &[[f64; 2]]) -> f64 {
    let n = poly.len();
    let mut best = f64::INFINITY;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let ab = [b[0] - a[0], b[1] - a[1]];
        let len2 = ab[0] * ab[0] + ab[1] * ab[1];
        let t = if len2 > 1.0e-12 {
            (((pt[0] - a[0]) * ab[0] + (pt[1] - a[1]) * ab[1]) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let proj = [a[0] + t * ab[0], a[1] + t * ab[1]];
        best = best.min((pt[0] - proj[0]).hypot(pt[1] - proj[1]));
    }
    best
}

fn unit_vec2(v: [f64; 2]) -> Result<[f64; 2], CamError> {
    let len = v[0].hypot(v[1]);
    if len <= 1.0e-12 {
        return Err(CamError::InvalidGeometry(
            "zero-length 2D direction vector".to_string(),
        ));
    }
    Ok([v[0] / len, v[1] / len])
}

/// Offsets a CCW polygon inward by `dist > 0`. Returns `None` if the offset collapses or inverts.
fn offset_polygon_inward(poly: &[[f64; 2]], dist: f64) -> Option<Vec<[f64; 2]>> {
    let n = poly.len();
    if n < 3 {
        return None;
    }

    let mut line_pts = Vec::with_capacity(n);
    let mut line_dirs = Vec::with_capacity(n);
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = dx.hypot(dy);
        if len <= 1.0e-9 {
            return None;
        }
        let dir = [dx / len, dy / len];
        let in_n = [-dir[1], dir[0]];
        line_pts.push([a[0] + dist * in_n[0], a[1] + dist * in_n[1]]);
        line_dirs.push(dir);
    }

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let prev = (i + n - 1) % n;
        let p0 = line_pts[prev];
        let d0 = line_dirs[prev];
        let p1 = line_pts[i];
        let d1 = line_dirs[i];
        let denom = d0[0] * d1[1] - d0[1] * d1[0];
        if denom.abs() <= 1.0e-9 {
            out.push(p1);
        } else {
            let rx = p1[0] - p0[0];
            let ry = p1[1] - p0[1];
            let t = (rx * d1[1] - ry * d1[0]) / denom;
            out.push([p0[0] + t * d0[0], p0[1] + t * d0[1]]);
        }
    }

    // Verify no edge inverted and area remains positive.
    for i in 0..n {
        let a = out[i];
        let b = out[(i + 1) % n];
        let seg = [b[0] - a[0], b[1] - a[1]];
        let proj = seg[0] * line_dirs[i][0] + seg[1] * line_dirs[i][1];
        if proj <= 1.0e-5 {
            return None;
        }
    }

    if signed_area_2d(&out) <= 1.0e-6 {
        return None;
    }
    Some(out)
}

fn emit_trochoidal_segment(
    p0: [f64; 2],
    p1: [f64; 2],
    z: f64,
    pitch: f64,
    amplitude: f64,
    feed: f64,
    moves: &mut Vec<ToolMove>,
) {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let len = dx.hypot(dy);
    if len <= 2.0 * pitch || amplitude <= 1.0e-4 {
        moves.push(ToolMove::Linear {
            target: [p1[0], p1[1], z],
            feed_mm_min: feed,
            axis: Z_AXIS,
        });
        return;
    }

    let steps = (len / pitch).floor() as usize;
    let dir = [dx / len, dy / len];
    let left = [-dir[1], dir[0]];
    let mut cur = p0;

    for s in 1..=steps {
        let t = (s as f64 * pitch).min(len);
        let next = [p0[0] + t * dir[0], p0[1] + t * dir[1]];
        let mid = [
            0.5 * (cur[0] + next[0]) + amplitude * left[0],
            0.5 * (cur[1] + next[1]) + amplitude * left[1],
        ];
        moves.push(ToolMove::Linear {
            target: [mid[0], mid[1], z],
            feed_mm_min: feed,
            axis: Z_AXIS,
        });
        moves.push(ToolMove::Linear {
            target: [next[0], next[1], z],
            feed_mm_min: feed,
            axis: Z_AXIS,
        });
        cur = next;
    }
    if (p1[0] - cur[0]).hypot(p1[1] - cur[1]) > 1.0e-6 {
        moves.push(ToolMove::Linear {
            target: [p1[0], p1[1], z],
            feed_mm_min: feed,
            axis: Z_AXIS,
        });
    }
}

/// Adaptively subdivides a 5-axis finishing span whenever the linear chord between endpoints dips
/// below the exact ball-drop surface by more than `0.002 mm`.
#[allow(clippy::too_many_arguments)]
fn subdivide_finish_span(
    a: ([f64; 3], [f64; 3], [f64; 3]),
    b: ([f64; 3], [f64; 3], [f64; 3]),
    r_tool: f64,
    r_eff: f64,
    feed_dir_3d: [f64; 3],
    cfg: &ParallelFinishConfig,
    tris: &[DropTriangle],
    depth: u8,
    out: &mut Vec<([f64; 3], [f64; 3])>,
) -> Result<(), CamError> {
    const CHORD_TOL_MM: f64 = 0.002;
    const MAX_DEPTH: u8 = 4;

    if depth < MAX_DEPTH {
        let mid_tip = scale3(add3(a.0, b.0), 0.5);
        let mid_axis_raw = add3(a.1, b.1);
        let mid_axis_len = norm3(mid_axis_raw);
        let mid_axis_interp = if mid_axis_len > 1.0e-12 {
            scale3(mid_axis_raw, mid_axis_len.recip())
        } else {
            b.1
        };
        let chord_center = add3(mid_tip, scale3(mid_axis_interp, r_tool));
        let mid_xy = [0.5 * (a.2[0] + b.2[0]), 0.5 * (a.2[1] + b.2[1])];
        if let Some((z_exact, n_exact)) = drop_ball_on_mesh(mid_xy[0], mid_xy[1], r_eff, tris)
            && z_exact - chord_center[2] > CHORD_TOL_MM
        {
            let axis = compute_five_axis_vector(
                n_exact,
                feed_dir_3d,
                cfg.five_axis_normal_follow,
                cfg.lead_angle_deg,
                cfg.tilt_angle_deg,
            )?;
            let center = [mid_xy[0], mid_xy[1], z_exact];
            let tip = sub3(center, scale3(axis, r_tool));
            let mid = (tip, axis, center);
            subdivide_finish_span(
                a,
                mid,
                r_tool,
                r_eff,
                feed_dir_3d,
                cfg,
                tris,
                depth + 1,
                out,
            )?;
            subdivide_finish_span(
                mid,
                b,
                r_tool,
                r_eff,
                feed_dir_3d,
                cfg,
                tris,
                depth + 1,
                out,
            )?;
            return Ok(());
        }
    }
    out.push((b.0, b.1));
    Ok(())
}

/// Drops a sphere of radius `r` vertically along `-Z` at `(x, y)` onto `tris` and returns
/// `(highest_center_z, unit_contact_normal)`.
fn drop_ball_on_mesh(x: f64, y: f64, r: f64, tris: &[DropTriangle]) -> Option<(f64, [f64; 3])> {
    let mut best_z = f64::NEG_INFINITY;
    let mut best_n = Z_AXIS;

    for tri in tris {
        if x < tri.xy_min[0] || x > tri.xy_max[0] || y < tri.xy_min[1] || y > tri.xy_max[1] {
            continue;
        }

        // 1. Face interior contact (upward-facing plane).
        let n = if tri.normal[2] >= 0.0 {
            tri.normal
        } else {
            scale3(tri.normal, -1.0)
        };
        if n[2] > 1.0e-6 {
            let z_c = tri.v0[2] + (r - (x - tri.v0[0]) * n[0] - (y - tri.v0[1]) * n[1]) / n[2];
            if z_c > best_z {
                let q = [x - r * n[0], y - r * n[1], z_c - r * n[2]];
                if point_in_triangle_3d(q, tri.v0, tri.v1, tri.v2) {
                    best_z = z_c;
                    best_n = n;
                }
            }
        }

        // 2. Edge contacts.
        let edges = [(tri.v0, tri.v1), (tri.v1, tri.v2), (tri.v2, tri.v0)];
        for (a, b) in edges {
            if let Some((z_e, n_e)) = drop_ball_on_edge(x, y, r, a, b)
                && z_e > best_z
            {
                best_z = z_e;
                best_n = n_e;
            }
        }

        // 3. Vertex contacts.
        for v in [tri.v0, tri.v1, tri.v2] {
            let dx = x - v[0];
            let dy = y - v[1];
            let d2 = dx * dx + dy * dy;
            if d2 <= r * r {
                let dz = (r * r - d2).max(0.0).sqrt();
                let z_v = v[2] + dz;
                if z_v > best_z {
                    best_z = z_v;
                    let inv_r = r.recip();
                    best_n = [dx * inv_r, dy * inv_r, dz * inv_r];
                }
            }
        }
    }

    if best_z.is_finite() {
        Some((best_z, best_n))
    } else {
        None
    }
}

fn drop_ball_on_edge(x: f64, y: f64, r: f64, a: [f64; 3], b: [f64; 3]) -> Option<(f64, [f64; 3])> {
    let e = sub3(b, a);
    let e_len2 = dot3(e, e);
    if e_len2 <= 1.0e-12 {
        return None;
    }
    // Parameterize point on edge q(t) = a + t*e, and ball center c = (x, y, z_c).
    // Closest point condition: (c - q(t)) . e = 0 => t(z_c) = ((x-ax)ex + (y-ay)ey + (z_c-az)ez) / |e|^2.
    // Substitute into |c - q(t)|^2 = r^2 -> quadratic A*u^2 + B*u + C = 0 where u = z_c - az.
    let rx = x - a[0];
    let ry = y - a[1];
    let inv_e2 = e_len2.recip();
    let k0 = (rx * e[0] + ry * e[1]) * inv_e2;
    let k1 = e[2] * inv_e2;

    // d(u) = (rx - (k0 + k1*u)ex, ry - (k0 + k1*u)ey, u - (k0 + k1*u)ez) = p0 + p1 * u
    let p0 = [rx - k0 * e[0], ry - k0 * e[1], -k0 * e[2]];
    let p1 = [-k1 * e[0], -k1 * e[1], 1.0 - k1 * e[2]];

    let qa = dot3(p1, p1);
    let qb = 2.0 * dot3(p0, p1);
    let qc = dot3(p0, p0) - r * r;
    if qa <= 1.0e-12 {
        return None;
    }
    let disc = qb * qb - 4.0 * qa * qc;
    if disc < 0.0 {
        return None;
    }
    let u = (-qb + disc.sqrt()) / (2.0 * qa);
    let t = k0 + k1 * u;
    if !(0.0..=1.0).contains(&t) {
        return None;
    }
    let z_c = a[2] + u;
    let q = add3(a, scale3(e, t));
    let diff = sub3([x, y, z_c], q);
    let n_len = norm3(diff);
    if n_len <= 1.0e-12 {
        return None;
    }
    Some((z_c, scale3(diff, n_len.recip())))
}

fn point_in_triangle_3d(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> bool {
    let v0 = sub3(b, a);
    let v1 = sub3(c, a);
    let v2 = sub3(p, a);
    let d00 = dot3(v0, v0);
    let d01 = dot3(v0, v1);
    let d11 = dot3(v1, v1);
    let d20 = dot3(v2, v0);
    let d21 = dot3(v2, v1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() <= 1.0e-14 {
        return false;
    }
    let inv = denom.recip();
    let v = (d11 * d20 - d01 * d21) * inv;
    let w = (d00 * d21 - d01 * d20) * inv;
    let u = 1.0 - v - w;
    u >= -1.0e-6 && v >= -1.0e-6 && w >= -1.0e-6
}

fn compute_five_axis_vector(
    contact_normal: [f64; 3],
    feed_dir_3d: [f64; 3],
    follow_normal: bool,
    lead_deg: f64,
    tilt_deg: f64,
) -> Result<[f64; 3], CamError> {
    let base = if follow_normal {
        let mut n = normalize3(contact_normal, "contact_normal")?;
        // Keep tool axis in upper hemisphere for collision-free 5-axis spindle orientation.
        if n[2] < 0.15 {
            n[2] = 0.15;
            n = normalize3(n, "clamped_normal")?;
        }
        n
    } else {
        Z_AXIS
    };

    if lead_deg.abs() <= 1.0e-9 && tilt_deg.abs() <= 1.0e-9 {
        return Ok(base);
    }

    // Orthonormal surface frame: (tangent_feed, side_tilt, base).
    let feed_proj = sub3(feed_dir_3d, scale3(base, dot3(feed_dir_3d, base)));
    let tangent = if norm3(feed_proj) > 1.0e-9 {
        normalize3(feed_proj, "feed_tangent")?
    } else {
        let fallback = if base[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        normalize3(cross3(base, fallback), "fallback_tangent")?
    };
    let side = normalize3(cross3(base, tangent), "side_axis")?;

    let lead = lead_deg.to_radians();
    let tilt = tilt_deg.to_radians();
    let combined = add3(
        add3(
            scale3(base, lead.cos() * tilt.cos()),
            scale3(tangent, lead.sin()),
        ),
        scale3(side, tilt.sin()),
    );
    normalize3(combined, "five_axis_tool_vector")
}

/// Computes the total arc angle sweep (radians, positive) for a 2D circular arc.
pub(crate) fn arc_sweep_rad(
    start_xy: [f64; 2],
    end_xy: [f64; 2],
    center_offset: [f64; 2],
    clockwise: bool,
) -> (f64, f64, f64, [f64; 2]) {
    let center = [
        start_xy[0] + center_offset[0],
        start_xy[1] + center_offset[1],
    ];
    let r = center_offset[0].hypot(center_offset[1]);
    let a0 = (start_xy[1] - center[1]).atan2(start_xy[0] - center[0]);
    let a1 = (end_xy[1] - center[1]).atan2(end_xy[0] - center[0]);
    let mut sweep = if clockwise { a0 - a1 } else { a1 - a0 };
    while sweep <= 1.0e-9 {
        sweep += 2.0 * PI;
    }
    if sweep > 2.0 * PI + 1.0e-6 {
        sweep -= 2.0 * PI;
    }
    (r, a0, sweep, center)
}
