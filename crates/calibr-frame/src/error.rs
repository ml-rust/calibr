//! Error types for structural frame and weldment generation.

use thiserror::Error;

/// Error returned by structural profile lookup, frame construction, or B-Rep operations.
#[derive(Debug, Error)]
pub enum FrameError {
    /// Unknown standard steel profile designation code.
    #[error("unknown structural profile code: {0}")]
    UnknownProfileCode(String),

    /// Invalid or non-positive profile geometry dimension.
    #[error("invalid profile dimension for {code}: {reason}")]
    InvalidProfile {
        /// Profile designation code.
        code: String,
        /// Reason the dimension is invalid.
        reason: String,
    },

    /// Degenerate or non-finite 3D wireframe segment.
    #[error("degenerate wireframe segment for member {member_id}: {reason}")]
    DegenerateSegment {
        /// Member identifier.
        member_id: u64,
        /// Failure detail.
        reason: String,
    },

    /// Duplicate member identifier in a frame specification.
    #[error("duplicate frame member id: {0}")]
    DuplicateMemberId(u64),

    /// Invalid miter or roll angle.
    #[error("invalid angle for member {member_id}: {reason}")]
    InvalidAngle {
        /// Member identifier.
        member_id: u64,
        /// Failure detail.
        reason: String,
    },

    /// Invalid trim plane definition.
    #[error("invalid trim plane for member {member_id}: {reason}")]
    InvalidTrimPlane {
        /// Member identifier.
        member_id: u64,
        /// Failure detail.
        reason: String,
    },

    /// Coping target member does not exist or equals the member itself.
    #[error("invalid cope target {target_id} for member {member_id}")]
    InvalidCopeTarget {
        /// Member being coped.
        member_id: u64,
        /// Requested target member id.
        target_id: u64,
    },

    /// Invalid material density.
    #[error("invalid material density {0}: must be finite and positive")]
    InvalidDensity(f64),

    /// Underlying B-Rep kernel error.
    #[error("B-Rep kernel error: {0}")]
    Brep(#[from] cadr::brep::BrepError),
}
