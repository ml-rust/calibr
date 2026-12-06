//! Deterministic identifiers and point handles for 2D sketch entities and constraints.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Monotonic identifier for a 2D sketch point.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SketchPointId(pub u32);

impl fmt::Display for SketchPointId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "pt#{}", self.0)
    }
}

/// Monotonic identifier for a 2D sketch curve or line segment.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SketchSegmentId(pub u32);

impl fmt::Display for SketchSegmentId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "seg#{}", self.0)
    }
}

/// Monotonic identifier for a 2D sketch geometric or dimensional constraint.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SketchConstraintId(pub u32);

impl fmt::Display for SketchConstraintId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "con#{}", self.0)
    }
}

/// Deterministic identifier for an extracted closed 2D profile region.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ProfileRegionId(pub u32);

impl fmt::Display for ProfileRegionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "region#{}", self.0)
    }
}

/// Reference to a sketch point or segment entity.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SketchEntityRef {
    /// Standalone sketch point entity.
    Point(SketchPointId),
    /// Sketch curve or line segment entity.
    Segment(SketchSegmentId),
}

impl From<SketchPointId> for SketchEntityRef {
    #[inline]
    fn from(id: SketchPointId) -> Self {
        Self::Point(id)
    }
}

impl From<SketchSegmentId> for SketchEntityRef {
    #[inline]
    fn from(id: SketchSegmentId) -> Self {
        Self::Segment(id)
    }
}

impl fmt::Display for SketchEntityRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Point(id) => write!(f, "{id}"),
            Self::Segment(id) => write!(f, "{id}"),
        }
    }
}

/// Handle addressing a 2D point position owned by a point or segment feature.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PointHandle {
    /// Standalone sketch point.
    Point(SketchPointId),
    /// Start endpoint of a sketch segment.
    SegmentStart(SketchSegmentId),
    /// End endpoint of a sketch segment.
    SegmentEnd(SketchSegmentId),
    /// Center point of an arc or circle segment.
    SegmentCenter(SketchSegmentId),
}

impl PointHandle {
    /// Returns the owning [`SketchEntityRef`] for this handle.
    #[inline]
    pub const fn entity_ref(self) -> SketchEntityRef {
        match self {
            Self::Point(id) => SketchEntityRef::Point(id),
            Self::SegmentStart(id) | Self::SegmentEnd(id) | Self::SegmentCenter(id) => {
                SketchEntityRef::Segment(id)
            }
        }
    }
}

impl From<SketchPointId> for PointHandle {
    #[inline]
    fn from(id: SketchPointId) -> Self {
        Self::Point(id)
    }
}
