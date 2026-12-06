//! 2D drafting layers, linetypes, and reusable block definitions/inserts.

use std::collections::BTreeMap;
use std::fmt;

use cadr::nurbs::NurbsCurve2d;
use serde::{Deserialize, Serialize};

use crate::error::SketchError;
use crate::geometry::{DEGEN_LEN_TOL, SketchSegmentKind, check_finite2};

/// Deterministic identifier for a 2D drafting layer.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LayerId(pub u32);

impl fmt::Display for LayerId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "layer#{}", self.0)
    }
}

/// Standard 2D drafting line pattern.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum LineType {
    /// Unbroken continuous stroke.
    #[default]
    Continuous,
    /// Uniformly dashed line.
    Dashed,
    /// Alternating long-short centerline pattern.
    Center,
    /// Short-dash hidden-edge pattern.
    Hidden,
    /// Long-double-short phantom/reference pattern.
    Phantom,
}

impl LineType {
    /// Returns the canonical uppercase DXF linetype name.
    #[inline]
    #[must_use]
    pub const fn dxf_name(self) -> &'static str {
        match self {
            Self::Continuous => "CONTINUOUS",
            Self::Dashed => "DASHED",
            Self::Center => "CENTER",
            Self::Hidden => "HIDDEN",
            Self::Phantom => "PHANTOM",
        }
    }

    /// Parses a DXF linetype name (case-insensitive), falling back to [`Self::Continuous`].
    #[must_use]
    pub fn from_dxf_name(name: &str) -> Self {
        match name.trim().to_ascii_uppercase().as_str() {
            "DASHED" | "DASHED2" | "DASHEDX2" => Self::Dashed,
            "CENTER" | "CENTER2" | "CENTERX2" => Self::Center,
            "HIDDEN" | "HIDDEN2" | "HIDDENX2" => Self::Hidden,
            "PHANTOM" | "PHANTOM2" | "PHANTOMX2" => Self::Phantom,
            _ => Self::Continuous,
        }
    }
}

/// Properties governing visibility, plotting, and styling for a single 2D drafting layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerDef {
    /// Human-readable layer name (unique within a [`LayerTable`]).
    pub name: String,
    /// Display color `[r, g, b]` in sRGB `0..=255`.
    pub color_rgb: [u8; 3],
    /// Default stroke linetype for entities on this layer.
    pub linetype: LineType,
    /// Whether entities on this layer are visible in viewports.
    pub visible: bool,
    /// Whether this layer is frozen (excluded from regeneration and snapping).
    pub frozen: bool,
    /// Whether entities on this layer are locked against edits.
    pub locked: bool,
    /// Whether entities on this layer are emitted during plotting/export.
    pub plottable: bool,
}

impl LayerDef {
    /// Creates a visible, unlocked, plottable continuous layer with `name` and `color_rgb`.
    #[must_use]
    pub fn new(name: impl Into<String>, color_rgb: [u8; 3], linetype: LineType) -> Self {
        Self {
            name: name.into(),
            color_rgb,
            linetype,
            visible: true,
            frozen: false,
            locked: false,
            plottable: true,
        }
    }

    /// Returns `true` when entities on this layer can be interactively edited.
    #[inline]
    #[must_use]
    pub const fn is_editable(&self) -> bool {
        self.visible && !self.frozen && !self.locked
    }
}

/// Ordered deterministic table of 2D drafting layers keyed by [`LayerId`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerTable {
    /// Map of layer identifiers to layer definitions.
    pub layers: BTreeMap<LayerId, LayerDef>,
    next_id: u32,
}

impl Default for LayerTable {
    fn default() -> Self {
        let mut layers = BTreeMap::new();
        layers.insert(
            LayerId(0),
            LayerDef::new("0", [255, 255, 255], LineType::Continuous),
        );
        Self { layers, next_id: 1 }
    }
}

impl LayerTable {
    /// Creates a new [`LayerTable`] initialized with the canonical default layer `"0"`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts `def` and returns its monotonic [`LayerId`].
    ///
    /// Fails if `def.name` is empty or duplicates an existing layer name.
    pub fn insert(&mut self, def: LayerDef) -> Result<LayerId, SketchError> {
        let trimmed = def.name.trim();
        if trimmed.is_empty() {
            return Err(SketchError::InvalidOperation(
                "layer name must not be empty".to_string(),
            ));
        }
        if self
            .layers
            .values()
            .any(|existing| existing.name.eq_ignore_ascii_case(trimmed))
        {
            return Err(SketchError::InvalidOperation(format!(
                "duplicate layer name '{trimmed}'"
            )));
        }
        let id = LayerId(self.next_id);
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| SketchError::InvalidOperation("layer ID overflow".to_string()))?;
        self.layers.insert(id, def);
        Ok(id)
    }

    /// Looks up a layer definition by [`LayerId`].
    #[inline]
    #[must_use]
    pub fn get(&self, id: LayerId) -> Option<&LayerDef> {
        self.layers.get(&id)
    }

    /// Looks up a mutable layer definition by [`LayerId`].
    #[inline]
    #[must_use]
    pub fn get_mut(&mut self, id: LayerId) -> Option<&mut LayerDef> {
        self.layers.get_mut(&id)
    }

    /// Finds a layer by case-insensitive name.
    #[must_use]
    pub fn find_by_name(&self, name: &str) -> Option<(LayerId, &LayerDef)> {
        let target = name.trim();
        self.layers
            .iter()
            .find(|(_, def)| def.name.eq_ignore_ascii_case(target))
            .map(|(&id, def)| (id, def))
    }

    /// Removes a layer by [`LayerId`]. Layer `"0"` (`LayerId(0)`) cannot be removed.
    pub fn remove(&mut self, id: LayerId) -> Result<LayerDef, SketchError> {
        if id == LayerId(0) {
            return Err(SketchError::InvalidOperation(
                "cannot remove default layer '0'".to_string(),
            ));
        }
        self.layers
            .remove(&id)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{id}")))
    }

    /// Returns the number of layers in the table.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// Returns `true` if the layer table contains no layers.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

/// Reusable 2D symbol / block definition in local block coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlockDef {
    /// Unique block name.
    pub name: String,
    /// Local reference origin `[u, v]` aligned to [`BlockInsert::position`].
    pub base_point: [f64; 2],
    /// 2D curve and line geometry comprising the block symbol.
    pub segments: Vec<SketchSegmentKind>,
    /// Default key-value tag attributes inherited by inserts.
    pub default_attributes: BTreeMap<String, String>,
}

impl BlockDef {
    /// Validates the block name, base point, and all member segments.
    pub fn validate(&self) -> Result<(), SketchError> {
        if self.name.trim().is_empty() {
            return Err(SketchError::InvalidOperation(
                "block name must not be empty".to_string(),
            ));
        }
        check_finite2(self.base_point, "block base_point")?;
        for seg in &self.segments {
            seg.validate()?;
        }
        Ok(())
    }
}

/// Placed instance of a [`BlockDef`] with insertion point, scale, rotation, and attributes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlockInsert {
    /// Name of the referenced [`BlockDef`].
    pub block_name: String,
    /// Target drafting layer for this block instance.
    pub layer: LayerId,
    /// Insertion position `[u, v]` in sketch coordinates.
    pub position: [f64; 2],
    /// Non-zero `[sx, sy]` scale factors applied before rotation.
    pub scale: [f64; 2],
    /// Counter-clockwise rotation angle in radians.
    pub rotation_rad: f64,
    /// Instance attribute overrides keyed by attribute tag name.
    pub attributes: BTreeMap<String, String>,
}

impl BlockInsert {
    /// Transforms a local block point into sketch space using `base_point`, `scale`, `rotation_rad`,
    /// and `position`.
    #[inline]
    #[must_use]
    pub fn transform_point(&self, local: [f64; 2], base_point: [f64; 2]) -> [f64; 2] {
        let sx = (local[0] - base_point[0]) * self.scale[0];
        let sy = (local[1] - base_point[1]) * self.scale[1];
        let (sin_r, cos_r) = self.rotation_rad.sin_cos();
        [
            self.position[0] + sx * cos_r - sy * sin_r,
            self.position[1] + sx * sin_r + sy * cos_r,
        ]
    }

    /// Expands `def` into transformed [`SketchSegmentKind`] geometry in sketch coordinates.
    pub fn expand_segments(&self, def: &BlockDef) -> Result<Vec<SketchSegmentKind>, SketchError> {
        def.validate()?;
        check_finite2(self.position, "block insert position")?;
        check_finite2(self.scale, "block insert scale")?;
        if self.scale[0].abs() <= DEGEN_LEN_TOL || self.scale[1].abs() <= DEGEN_LEN_TOL {
            return Err(SketchError::DegenerateGeometry(
                "block insert scale components must be non-zero".to_string(),
            ));
        }
        if !self.rotation_rad.is_finite() {
            return Err(SketchError::DegenerateGeometry(
                "block insert rotation must be finite".to_string(),
            ));
        }

        let uniform = (self.scale[0].abs() - self.scale[1].abs()).abs() <= 1e-9;
        let mirror_flip = (self.scale[0] * self.scale[1]) < 0.0;
        let mut out = Vec::with_capacity(def.segments.len());

        for seg in &def.segments {
            match seg {
                SketchSegmentKind::Line { start, end } => {
                    out.push(SketchSegmentKind::Line {
                        start: self.transform_point(*start, def.base_point),
                        end: self.transform_point(*end, def.base_point),
                    });
                }
                SketchSegmentKind::Circle { center, radius } => {
                    let c = self.transform_point(*center, def.base_point);
                    if uniform {
                        out.push(SketchSegmentKind::Circle {
                            center: c,
                            radius: radius * self.scale[0].abs(),
                        });
                    } else {
                        let major_end =
                            self.transform_point([center[0] + radius, center[1]], def.base_point);
                        out.push(SketchSegmentKind::Ellipse {
                            center: c,
                            major_end,
                            minor_radius: radius * self.scale[1].abs(),
                        });
                    }
                }
                SketchSegmentKind::Arc {
                    center,
                    radius,
                    start_angle,
                    sweep,
                } => {
                    if !uniform {
                        return Err(SketchError::InvalidOperation(
                            "non-uniform block scaling of circular arcs is unsupported".to_string(),
                        ));
                    }
                    let c = self.transform_point(*center, def.base_point);
                    let p0_local = [
                        center[0] + radius * start_angle.cos(),
                        center[1] + radius * start_angle.sin(),
                    ];
                    let p0 = self.transform_point(p0_local, def.base_point);
                    let new_start = (p0[1] - c[1]).atan2(p0[0] - c[0]);
                    let new_sweep = if mirror_flip { -*sweep } else { *sweep };
                    out.push(SketchSegmentKind::Arc {
                        center: c,
                        radius: radius * self.scale[0].abs(),
                        start_angle: new_start,
                        sweep: new_sweep,
                    });
                }
                SketchSegmentKind::Nurbs(nc) => {
                    let mut ctrl = Vec::with_capacity(nc.control_points().len());
                    for &[wx, wy, w] in nc.control_points() {
                        let p = self.transform_point([wx / w, wy / w], def.base_point);
                        ctrl.push([p[0] * w, p[1] * w, w]);
                    }
                    let transformed = NurbsCurve2d::new(nc.degree(), nc.knots().to_vec(), ctrl)
                        .map_err(|e| SketchError::DegenerateGeometry(e.to_string()))?;
                    out.push(SketchSegmentKind::Nurbs(transformed));
                }
                SketchSegmentKind::Ellipse {
                    center,
                    major_end,
                    minor_radius,
                } => {
                    let c = self.transform_point(*center, def.base_point);
                    let me = self.transform_point(*major_end, def.base_point);
                    out.push(SketchSegmentKind::Ellipse {
                        center: c,
                        major_end: me,
                        minor_radius: minor_radius * self.scale[1].abs(),
                    });
                }
                SketchSegmentKind::Slot {
                    center_a,
                    center_b,
                    radius,
                } => {
                    if !uniform {
                        return Err(SketchError::InvalidOperation(
                            "non-uniform block scaling of slots is unsupported".to_string(),
                        ));
                    }
                    out.push(SketchSegmentKind::Slot {
                        center_a: self.transform_point(*center_a, def.base_point),
                        center_b: self.transform_point(*center_b, def.base_point),
                        radius: radius * self.scale[0].abs(),
                    });
                }
                SketchSegmentKind::Polygon {
                    center,
                    radius,
                    sides,
                    rotation,
                } => {
                    if !uniform {
                        return Err(SketchError::InvalidOperation(
                            "non-uniform block scaling of regular polygons is unsupported"
                                .to_string(),
                        ));
                    }
                    out.push(SketchSegmentKind::Polygon {
                        center: self.transform_point(*center, def.base_point),
                        radius: radius * self.scale[0].abs(),
                        sides: *sides,
                        rotation: rotation + self.rotation_rad,
                    });
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_PI_2;

    #[test]
    fn layer_table_and_block_insert_transform_deterministically() -> Result<(), SketchError> {
        let mut table = LayerTable::new();
        assert_eq!(table.len(), 1);
        let id = table.insert(LayerDef::new("WALLS", [200, 40, 40], LineType::Dashed))?;
        assert_eq!(table.find_by_name("walls").map(|(i, _)| i), Some(id));
        assert!(table.remove(LayerId(0)).is_err());

        let def = BlockDef {
            name: "BOLT".to_string(),
            base_point: [0.0, 0.0],
            segments: vec![
                SketchSegmentKind::Line {
                    start: [0.0, 0.0],
                    end: [10.0, 0.0],
                },
                SketchSegmentKind::Circle {
                    center: [5.0, 0.0],
                    radius: 2.0,
                },
            ],
            default_attributes: BTreeMap::from([("PART".to_string(), "M6".to_string())]),
        };

        let insert = BlockInsert {
            block_name: "BOLT".to_string(),
            layer: id,
            position: [100.0, 50.0],
            scale: [2.0, 2.0],
            rotation_rad: FRAC_PI_2,
            attributes: BTreeMap::from([("QTY".to_string(), "4".to_string())]),
        };
        let expanded = insert.expand_segments(&def)?;
        assert_eq!(expanded.len(), 2);
        if let SketchSegmentKind::Line { start, end } = expanded[0] {
            assert!((start[0] - 100.0).abs() < 1e-12);
            assert!((start[1] - 50.0).abs() < 1e-12);
            assert!((end[0] - 100.0).abs() < 1e-12);
            assert!((end[1] - 70.0).abs() < 1e-12);
        }
        if let SketchSegmentKind::Circle { center, radius } = expanded[1] {
            assert!((center[0] - 100.0).abs() < 1e-12);
            assert!((center[1] - 60.0).abs() < 1e-12);
            assert!((radius - 4.0).abs() < 1e-12);
        }
        Ok(())
    }
}
