//! Geometric mate definitions, local datum frames, and kinematic joint specifications.

use cadr::brep::{EvolutionHistory, FaceSignature, Surface};
use calibr_features::KernelSolid;
use calibr_model::{EntityAnchor, FeatureId, PtnResolution, PtnResolver};
use serde::{Deserialize, Serialize};

use crate::error::AssemblyError;
use crate::ids::{InstanceId, JointId, MateId};
use crate::math::{add3, check_finite3, dot3, normalize3, scale3, sub3};

/// Local datum frame `[origin, axis]` attached to a component instance in millimetres.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MateFrame {
    /// Reference point `[x, y, z]` in the owning component's local frame (mm).
    pub origin: [f64; 3],
    /// Reference direction vector in the owning component's local frame.
    pub axis: [f64; 3],
}

impl MateFrame {
    /// Constructs a [`MateFrame`] after checking finiteness and normalizing `axis`.
    pub fn new(origin: [f64; 3], axis: [f64; 3]) -> Result<Self, AssemblyError> {
        check_finite3(origin, "mate frame origin")?;
        let unit_axis = normalize3(axis, "mate frame axis")?;
        Ok(Self {
            origin,
            axis: unit_axis,
        })
    }

    /// Resolves an [`EntityAnchor`] against `solid` and `history` into a local [`MateFrame`].
    pub fn from_face_anchor(
        solid: &KernelSolid,
        history: &[EvolutionHistory],
        anchor: &EntityAnchor,
        feature: FeatureId,
    ) -> Result<Self, AssemblyError> {
        let resolution =
            PtnResolver::new().resolve_face_anchor_in_model(&solid.model, history, anchor)?;
        let face_id = match resolution {
            PtnResolution::Resolved { id, .. } => id,
            PtnResolution::Deleted { at_step } => {
                return Err(AssemblyError::UnresolvedAnchor(format!(
                    "face anchor for feature {feature} was deleted at step {at_step}"
                )));
            }
            PtnResolution::MissingHistory => {
                return Err(AssemblyError::UnresolvedAnchor(format!(
                    "missing evolution history for face anchor in feature {feature}"
                )));
            }
            PtnResolution::IncompatibleGeometry => {
                return Err(AssemblyError::UnresolvedAnchor(format!(
                    "surviving faces failed compatibility check for feature {feature}"
                )));
            }
        };

        let face = solid.model.faces.get(face_id).ok_or_else(|| {
            AssemblyError::UnresolvedAnchor(format!("resolved face {face_id:?} is missing"))
        })?;
        let sig = FaceSignature::from_model(&solid.model, face_id)?;
        let (origin, axis) = match &face.surface {
            Surface::Plane { .. } => (sig.centroid, face.face_normal_at(0.0, 0.0)),
            Surface::Cylinder { origin, axis, .. } => {
                let unit_axis = normalize3(*axis, "cylinder mate axis")?;
                let axial = dot3(sub3(sig.centroid, *origin), unit_axis);
                (add3(*origin, scale3(unit_axis, axial)), unit_axis)
            }
            Surface::Cone { apex, axis, .. } => (*apex, normalize3(*axis, "cone mate axis")?),
            Surface::Sphere { center, axis, .. } => {
                (*center, normalize3(*axis, "sphere mate axis")?)
            }
            Surface::Torus { center, axis, .. } => (*center, normalize3(*axis, "torus mate axis")?),
            Surface::Nurbs(_) => (sig.centroid, normalize3(sig.normal, "NURBS face normal")?),
        };
        Self::new(origin, axis)
    }
}

/// Supported rigid, mechanical, and transmission mate relations between two instances.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum MateKind {
    /// Planar coincidence: `(p_b - p_a) . u_a = 0` with `u_b` aligned (`flipped = false`) or opposed (`flipped = true`).
    Coincident {
        /// When `true`, opposes `axis_b` against `-axis_a`.
        flipped: bool,
    },
    /// Axial collinearity: `frame_b.origin` lies on line `(frame_a.origin, frame_a.axis)` with aligned or anti-aligned axes.
    Concentric {
        /// When `true`, aligns `axis_b` with `+axis_a`; when `false`, aligns `axis_b` with `-axis_a`.
        aligned: bool,
    },
    /// Parallel axis alignment: `|u_a . u_b| = 1`.
    Parallel,
    /// Orthogonal axis alignment: `u_a . u_b = 0`.
    Perpendicular,
    /// Signed offset along `u_a`: `(p_b - p_a) . u_a = +-distance_mm`.
    Distance {
        /// Target separation distance magnitude in millimetres.
        distance_mm: f64,
        /// When `true`, applies `-distance_mm` along `u_a`.
        flipped: bool,
    },
    /// Angular constraint between `u_a` and `u_b`: `acos(u_a . u_b) = |angle_rad|`.
    Angle {
        /// Target angle between axes in radians.
        angle_rad: f64,
    },
    /// Hinge joint: point coincidence `p_b = p_a` and aligned axis `u_b = u_a` (1 rotational DOF).
    Revolute,
    /// Prismatic rail: collinear axes with locked roll around `u_a` (1 translational DOF).
    Slider,
    /// Cylindrical sleeve: collinear axis `u_b = u_a` with free axial slide and rotation (2 DOF).
    Cylindrical,
    /// Spherical joint: 3D origin coincidence `p_b = p_a` with free orientation (3 rotational DOF).
    Ball,
    /// Rotational coupling `theta_b - ratio * theta_a = 0` around each frame's axis.
    Gear {
        /// Angular ratio `theta_b / theta_a` (negative for counter-rotating external mesh).
        ratio: f64,
    },
    /// Rotary-to-linear coupling `(p_b - p_a) . u_b - pitch_radius_mm * theta_a = 0`.
    RackAndPinion {
        /// Pinion pitch radius in millimetres (`> 0`).
        pitch_radius_mm: f64,
    },
    /// Clamped slot follower constraining `point_b` to line segment `[origin_a, origin_a + length * axis_a]`.
    Slot {
        /// Slot centerline direction in `instance_a` local coordinates.
        axis_a: [f64; 3],
        /// Slot start point in `instance_a` local coordinates (mm).
        origin_a: [f64; 3],
        /// Slot length along `axis_a` in millimetres (`>= 0`).
        length: f64,
        /// Follower point in `instance_b` local coordinates (mm).
        point_b: [f64; 3],
    },
    /// Cylindrical cam follower keeping `point_b` tangent at radial distance `radius` from `(center_a, axis_a)`.
    Cam {
        /// Reference point on the cylindrical cam axis in `instance_a` local coordinates (mm).
        center_a: [f64; 3],
        /// Cylindrical cam axis direction in `instance_a` local coordinates.
        axis_a: [f64; 3],
        /// Cylindrical cam radius in millimetres (`> 0`).
        radius: f64,
        /// Follower contact point in `instance_b` local coordinates (mm).
        point_b: [f64; 3],
    },
    /// Helical screw coupling `dz = pitch * theta / (2 * pi)` along coaxial axes.
    Screw {
        /// Screw axis direction in `instance_a` local coordinates.
        axis_a: [f64; 3],
        /// Screw reference origin in `instance_a` local coordinates (mm).
        origin_a: [f64; 3],
        /// Mating axis direction in `instance_b` local coordinates.
        axis_b: [f64; 3],
        /// Mating reference origin in `instance_b` local coordinates (mm).
        origin_b: [f64; 3],
        /// Axial advance per full revolution (`2 * pi` rad) in millimetres (non-zero).
        pitch: f64,
    },
    /// Width centering constraint placing `point_b` equidistant between parallel planes `plane_a1` and `plane_a2`.
    Width {
        /// First bounding plane `(origin, normal)` in `instance_a` local coordinates.
        plane_a1: MateFrame,
        /// Second parallel bounding plane `(origin, normal)` in `instance_a` local coordinates.
        plane_a2: MateFrame,
        /// Centered point in `instance_b` local coordinates (mm).
        point_b: [f64; 3],
    },
    /// Mirror symmetry constraining `point_a` and `point_b` as reflections across `(mirror_plane_origin, mirror_plane_normal)`.
    Symmetric {
        /// Reference point on the world-space symmetry mirror plane (mm).
        mirror_plane_origin: [f64; 3],
        /// World-space symmetry mirror plane normal vector.
        mirror_plane_normal: [f64; 3],
        /// Mirrored point in `instance_a` local coordinates (mm).
        point_a: [f64; 3],
        /// Mirrored point in `instance_b` local coordinates (mm).
        point_b: [f64; 3],
    },
}

/// Geometric mate constraint connecting `instance_a` and `instance_b`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MateSpec {
    /// Stable mate identifier.
    pub id: MateId,
    /// Human-readable mate label.
    pub name: String,
    /// First mated instance identifier.
    pub instance_a: InstanceId,
    /// Local datum frame on `instance_a`.
    pub frame_a: MateFrame,
    /// Second mated instance identifier.
    pub instance_b: InstanceId,
    /// Local datum frame on `instance_b`.
    pub frame_b: MateFrame,
    /// Constraint relation type and parameters.
    pub kind: MateKind,
    /// Whether this mate participates in solving.
    pub enabled: bool,
}

/// Kinematic joint variants and SI limits exported to URDF descriptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum KinematicJointKind {
    /// Rigid fixed weld connection between parent and child links.
    Fixed,
    /// Bounded rotary joint rotating around `axis_local`.
    Revolute {
        /// Lower joint limit in radians.
        lower: f64,
        /// Upper joint limit in radians.
        upper: f64,
        /// Maximum joint torque in N*m.
        effort: f64,
        /// Maximum angular velocity in rad/s.
        velocity: f64,
    },
    /// Unbounded continuous rotary joint rotating around `axis_local`.
    Continuous {
        /// Maximum joint torque in N*m.
        effort: f64,
        /// Maximum angular velocity in rad/s.
        velocity: f64,
    },
    /// Bounded sliding linear joint translating along `axis_local`.
    Prismatic {
        /// Lower translation limit in metres.
        lower: f64,
        /// Upper translation limit in metres.
        upper: f64,
        /// Maximum force in N.
        effort: f64,
        /// Maximum linear speed in m/s.
        velocity: f64,
    },
}

/// Explicit parent-child kinematic joint inside an assembly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KinematicJoint {
    /// Stable joint identifier.
    pub id: JointId,
    /// Unique URDF joint name.
    pub name: String,
    /// Parent link instance identifier.
    pub parent: InstanceId,
    /// Child link instance identifier.
    pub child: InstanceId,
    /// Joint pivot offset in `child`'s local component coordinates (mm).
    pub origin_local_mm: [f64; 3],
    /// Joint motion axis direction in `child`'s local component frame.
    pub axis_local: [f64; 3],
    /// Joint type and SI limits.
    pub kind: KinematicJointKind,
}
