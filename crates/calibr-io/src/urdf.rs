//! URDF robot description XML and companion binary STL mesh bundle exporter.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::MassProperties;

use crate::error::IoError;
use crate::math::{fmt_f64, norm3, normalize_or_default, xml_escape};
use crate::model::{IoColorRgba, IoMesh, IoUnit};
use crate::stl::export_stl_binary;

/// Kinematic joint types supported in exported URDF descriptions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UrdfJointKind {
    /// Rigid fixed connection between parent and child links.
    Fixed,
    /// Bounded rotary joint rotating around `axis`.
    Revolute {
        /// Lower joint angle limit in radians.
        lower: f64,
        /// Upper joint angle limit in radians.
        upper: f64,
        /// Maximum joint torque/effort in N·m.
        effort: f64,
        /// Maximum joint angular velocity in rad/s.
        velocity: f64,
    },
    /// Unbounded continuous rotary joint rotating around `axis`.
    Continuous {
        /// Maximum joint torque/effort in N·m.
        effort: f64,
        /// Maximum joint angular velocity in rad/s.
        velocity: f64,
    },
    /// Bounded sliding linear joint translating along `axis`.
    Prismatic {
        /// Lower translation limit in metres.
        lower: f64,
        /// Upper translation limit in metres.
        upper: f64,
        /// Maximum joint force in N.
        effort: f64,
        /// Maximum linear velocity in m/s.
        velocity: f64,
    },
}

/// Rigid link specification combining B-Rep mass properties and visual/collision geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct UrdfLinkSpec {
    /// Unique URDF link name.
    pub name: String,
    /// Filename of the companion binary STL mesh referenced in `<mesh filename="..."/>`.
    pub mesh_filename: String,
    /// Solid mass properties computed by `BrepModel::mass_properties(solid, density_kg_m3)` in `source_unit`.
    pub mass_props_mm: MassProperties,
    /// Triangle mesh in `source_unit` coordinates exported as the companion STL in metres.
    pub visual_mesh: IoMesh,
    /// Optional RGBA material color for `<visual><material>`.
    pub color: Option<IoColorRgba>,
}

/// Kinematic joint connecting a `parent` link to a `child` link in SI metres and radians.
#[derive(Debug, Clone, PartialEq)]
pub struct UrdfJointSpec {
    /// Unique URDF joint name.
    pub name: String,
    /// Kinematic joint variant and motion limits.
    pub kind: UrdfJointKind,
    /// Name of the parent link.
    pub parent: String,
    /// Name of the child link.
    pub child: String,
    /// Joint origin offset `[x, y, z]` in metres relative to the parent link frame.
    pub origin_xyz_m: [f64; 3],
    /// Joint origin orientation `[roll, pitch, yaw]` in radians.
    pub origin_rpy_rad: [f64; 3],
    /// Joint motion axis direction vector in the child link frame.
    pub axis: [f64; 3],
}

/// Self-contained URDF XML string paired with companion binary STL mesh files (in metres).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UrdfBundle {
    /// Deterministic URDF XML document using SI units (`kg`, `m`, `kg*m^2`, `rad`).
    pub urdf_xml: String,
    /// Binary STL payloads in metres keyed deterministically by `mesh_filename`.
    pub meshes: BTreeMap<String, Vec<u8>>,
}

/// Exports a deterministic URDF robot description and companion SI-metre binary STL meshes.
///
/// Converts `mass_props_mm` (`centroid`, `mass`, `inertia_centroid`) and `visual_mesh` coordinates
/// from `source_unit` into SI metres (`kg`, `m`, `kg*m^2`).
pub fn export_urdf_robot(
    robot_name: &str,
    source_unit: IoUnit,
    links: &[UrdfLinkSpec],
    joints: &[UrdfJointSpec],
) -> Result<UrdfBundle, IoError> {
    let robot_trimmed = robot_name.trim();
    if robot_trimmed.is_empty() {
        return Err(IoError::InvalidInput(
            "URDF robot_name cannot be empty".to_string(),
        ));
    }
    if links.is_empty() {
        return Err(IoError::InvalidInput(
            "URDF robot must contain at least one link".to_string(),
        ));
    }

    let s = source_unit.scale_to_m();
    let s3 = s * s * s;
    let s5 = s3 * s * s;

    let mut link_names = BTreeSet::new();
    let mut meshes: BTreeMap<String, Vec<u8>> = BTreeMap::new();

    for link in links {
        if link.name.trim().is_empty() {
            return Err(IoError::InvalidInput(
                "URDF link name cannot be empty".to_string(),
            ));
        }
        if !link_names.insert(link.name.clone()) {
            return Err(IoError::InvalidInput(format!(
                "duplicate URDF link name '{}'",
                link.name
            )));
        }
        if link.mesh_filename.trim().is_empty() {
            return Err(IoError::InvalidInput(format!(
                "URDF link '{}' mesh_filename cannot be empty",
                link.name
            )));
        }
        validate_mass_props(&link.name, &link.mass_props_mm)?;
        link.visual_mesh.validate()?;

        let mut scaled_mesh = link.visual_mesh.clone();
        for p in &mut scaled_mesh.positions {
            p[0] *= s;
            p[1] *= s;
            p[2] *= s;
        }
        let stl_bytes = export_stl_binary(&scaled_mesh)?;
        if let Some(existing) = meshes.get(&link.mesh_filename) {
            if *existing != stl_bytes {
                return Err(IoError::InvalidInput(format!(
                    "conflicting STL payloads for duplicate URDF mesh_filename '{}'",
                    link.mesh_filename
                )));
            }
        } else {
            meshes.insert(link.mesh_filename.clone(), stl_bytes);
        }
    }

    validate_joints(&link_names, joints)?;

    let mut xml = String::with_capacity(1024 + links.len() * 640 + joints.len() * 320);
    xml.push_str("<?xml version=\"1.0\"?>\n");
    xml.push_str(&format!("<robot name=\"{}\">\n", xml_escape(robot_trimmed)));

    for link in links {
        let mp = &link.mass_props_mm;
        let cx = mp.centroid[0] * s;
        let cy = mp.centroid[1] * s;
        let cz = mp.centroid[2] * s;
        let mass_kg = mp.mass * s3;
        let ixx = mp.inertia_centroid[0][0] * s5;
        let ixy = mp.inertia_centroid[0][1] * s5;
        let ixz = mp.inertia_centroid[0][2] * s5;
        let iyy = mp.inertia_centroid[1][1] * s5;
        let iyz = mp.inertia_centroid[1][2] * s5;
        let izz = mp.inertia_centroid[2][2] * s5;

        let link_esc = xml_escape(&link.name);
        let mesh_esc = xml_escape(&link.mesh_filename);

        xml.push_str(&format!("  <link name=\"{link_esc}\">\n"));
        xml.push_str("    <inertial>\n");
        xml.push_str(&format!(
            "      <origin xyz=\"{} {} {}\" rpy=\"0 0 0\"/>\n",
            fmt_f64(cx),
            fmt_f64(cy),
            fmt_f64(cz)
        ));
        xml.push_str(&format!("      <mass value=\"{}\"/>\n", fmt_f64(mass_kg)));
        xml.push_str(&format!(
            "      <inertia ixx=\"{}\" ixy=\"{}\" ixz=\"{}\" iyy=\"{}\" iyz=\"{}\" izz=\"{}\"/>\n",
            fmt_f64(ixx),
            fmt_f64(ixy),
            fmt_f64(ixz),
            fmt_f64(iyy),
            fmt_f64(iyz),
            fmt_f64(izz)
        ));
        xml.push_str("    </inertial>\n");

        xml.push_str("    <visual>\n");
        xml.push_str("      <origin xyz=\"0 0 0\" rpy=\"0 0 0\"/>\n");
        xml.push_str(&format!(
            "      <geometry>\n        <mesh filename=\"{mesh_esc}\"/>\n      </geometry>\n"
        ));
        if let Some(c) = link.color.or(link.visual_mesh.color) {
            xml.push_str(&format!(
                "      <material name=\"{link_esc}_material\">\n        <color rgba=\"{} {} {} {}\"/>\n      </material>\n",
                fmt_f64(f64::from(c.r)),
                fmt_f64(f64::from(c.g)),
                fmt_f64(f64::from(c.b)),
                fmt_f64(f64::from(c.a)),
            ));
        }
        xml.push_str("    </visual>\n");

        xml.push_str("    <collision>\n");
        xml.push_str("      <origin xyz=\"0 0 0\" rpy=\"0 0 0\"/>\n");
        xml.push_str(&format!(
            "      <geometry>\n        <mesh filename=\"{mesh_esc}\"/>\n      </geometry>\n"
        ));
        xml.push_str("    </collision>\n");
        xml.push_str("  </link>\n");
    }

    for joint in joints {
        let kind_str = match joint.kind {
            UrdfJointKind::Fixed => "fixed",
            UrdfJointKind::Revolute { .. } => "revolute",
            UrdfJointKind::Continuous { .. } => "continuous",
            UrdfJointKind::Prismatic { .. } => "prismatic",
        };
        xml.push_str(&format!(
            "  <joint name=\"{}\" type=\"{kind_str}\">\n",
            xml_escape(&joint.name)
        ));
        xml.push_str(&format!(
            "    <parent link=\"{}\"/>\n",
            xml_escape(&joint.parent)
        ));
        xml.push_str(&format!(
            "    <child link=\"{}\"/>\n",
            xml_escape(&joint.child)
        ));
        xml.push_str(&format!(
            "    <origin xyz=\"{} {} {}\" rpy=\"{} {} {}\"/>\n",
            fmt_f64(joint.origin_xyz_m[0]),
            fmt_f64(joint.origin_xyz_m[1]),
            fmt_f64(joint.origin_xyz_m[2]),
            fmt_f64(joint.origin_rpy_rad[0]),
            fmt_f64(joint.origin_rpy_rad[1]),
            fmt_f64(joint.origin_rpy_rad[2]),
        ));

        match joint.kind {
            UrdfJointKind::Fixed => {}
            UrdfJointKind::Revolute {
                lower,
                upper,
                effort,
                velocity,
            }
            | UrdfJointKind::Prismatic {
                lower,
                upper,
                effort,
                velocity,
            } => {
                let ax = normalize_or_default(joint.axis, [0.0, 0.0, 1.0]);
                xml.push_str(&format!(
                    "    <axis xyz=\"{} {} {}\"/>\n",
                    fmt_f64(ax[0]),
                    fmt_f64(ax[1]),
                    fmt_f64(ax[2])
                ));
                xml.push_str(&format!(
                    "    <limit lower=\"{}\" upper=\"{}\" effort=\"{}\" velocity=\"{}\"/>\n",
                    fmt_f64(lower),
                    fmt_f64(upper),
                    fmt_f64(effort),
                    fmt_f64(velocity)
                ));
            }
            UrdfJointKind::Continuous { effort, velocity } => {
                let ax = normalize_or_default(joint.axis, [0.0, 0.0, 1.0]);
                xml.push_str(&format!(
                    "    <axis xyz=\"{} {} {}\"/>\n",
                    fmt_f64(ax[0]),
                    fmt_f64(ax[1]),
                    fmt_f64(ax[2])
                ));
                xml.push_str(&format!(
                    "    <limit effort=\"{}\" velocity=\"{}\"/>\n",
                    fmt_f64(effort),
                    fmt_f64(velocity)
                ));
            }
        }
        xml.push_str("  </joint>\n");
    }

    xml.push_str("</robot>\n");

    Ok(UrdfBundle {
        urdf_xml: xml,
        meshes,
    })
}

fn validate_mass_props(link_name: &str, mp: &MassProperties) -> Result<(), IoError> {
    if !mp.mass.is_finite() || mp.mass <= 0.0 {
        return Err(IoError::InvalidInput(format!(
            "URDF link '{link_name}' mass must be finite and positive, got {}",
            mp.mass
        )));
    }
    if mp.centroid.iter().any(|v| !v.is_finite()) {
        return Err(IoError::InvalidInput(format!(
            "URDF link '{link_name}' centroid contains non-finite values"
        )));
    }
    if mp.inertia_centroid.iter().flatten().any(|v| !v.is_finite()) {
        return Err(IoError::InvalidInput(format!(
            "URDF link '{link_name}' inertia tensor contains non-finite values"
        )));
    }
    for (k, row) in mp.inertia_centroid.iter().enumerate() {
        if row[k] <= 0.0 {
            return Err(IoError::InvalidInput(format!(
                "URDF link '{link_name}' diagonal inertia [{k}][{k}] must be positive"
            )));
        }
    }
    Ok(())
}

fn validate_joints(link_names: &BTreeSet<String>, joints: &[UrdfJointSpec]) -> Result<(), IoError> {
    let mut joint_names = BTreeSet::new();
    let mut child_to_parent: BTreeMap<&str, &str> = BTreeMap::new();

    for joint in joints {
        if joint.name.trim().is_empty() {
            return Err(IoError::InvalidInput(
                "URDF joint name cannot be empty".to_string(),
            ));
        }
        if !joint_names.insert(joint.name.clone()) {
            return Err(IoError::InvalidInput(format!(
                "duplicate URDF joint name '{}'",
                joint.name
            )));
        }
        if !link_names.contains(&joint.parent) {
            return Err(IoError::InvalidInput(format!(
                "URDF joint '{}' references unknown parent link '{}'",
                joint.name, joint.parent
            )));
        }
        if !link_names.contains(&joint.child) {
            return Err(IoError::InvalidInput(format!(
                "URDF joint '{}' references unknown child link '{}'",
                joint.name, joint.child
            )));
        }
        if joint.parent == joint.child {
            return Err(IoError::InvalidInput(format!(
                "URDF joint '{}' cannot connect link '{}' to itself",
                joint.name, joint.parent
            )));
        }
        if child_to_parent
            .insert(joint.child.as_str(), joint.parent.as_str())
            .is_some()
        {
            return Err(IoError::InvalidInput(format!(
                "URDF link '{}' has more than one parent joint",
                joint.child
            )));
        }

        if joint.origin_xyz_m.iter().any(|v| !v.is_finite())
            || joint.origin_rpy_rad.iter().any(|v| !v.is_finite())
            || joint.axis.iter().any(|v| !v.is_finite())
        {
            return Err(IoError::InvalidInput(format!(
                "URDF joint '{}' origin or axis contains non-finite values",
                joint.name
            )));
        }

        match joint.kind {
            UrdfJointKind::Fixed => {}
            UrdfJointKind::Revolute {
                lower,
                upper,
                effort,
                velocity,
            }
            | UrdfJointKind::Prismatic {
                lower,
                upper,
                effort,
                velocity,
            } => {
                if norm3(joint.axis) <= 1e-12 {
                    return Err(IoError::InvalidInput(format!(
                        "URDF joint '{}' axis cannot be zero",
                        joint.name
                    )));
                }
                if !lower.is_finite()
                    || !upper.is_finite()
                    || lower > upper
                    || !effort.is_finite()
                    || effort < 0.0
                    || !velocity.is_finite()
                    || velocity < 0.0
                {
                    return Err(IoError::InvalidInput(format!(
                        "URDF joint '{}' has invalid motion limits",
                        joint.name
                    )));
                }
            }
            UrdfJointKind::Continuous { effort, velocity } => {
                if norm3(joint.axis) <= 1e-12 {
                    return Err(IoError::InvalidInput(format!(
                        "URDF joint '{}' axis cannot be zero",
                        joint.name
                    )));
                }
                if !effort.is_finite() || effort < 0.0 || !velocity.is_finite() || velocity < 0.0 {
                    return Err(IoError::InvalidInput(format!(
                        "URDF joint '{}' has invalid effort or velocity limit",
                        joint.name
                    )));
                }
            }
        }
    }

    // Cycle check across kinematic parent links.
    for &start_child in child_to_parent.keys() {
        let mut cur = start_child;
        let mut seen = BTreeSet::new();
        while let Some(&p) = child_to_parent.get(cur) {
            if !seen.insert(cur) {
                return Err(IoError::InvalidInput(format!(
                    "cyclic URDF kinematic chain involving link '{cur}'"
                )));
            }
            cur = p;
        }
    }

    Ok(())
}
