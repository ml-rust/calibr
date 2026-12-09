//! URDF robot description and SI-metre companion STL bundle export for kinematic assemblies.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{MassProperties, TessellationLod};
use calibr_io::{
    IoMesh, IoUnit, UrdfBundle, UrdfJointKind, UrdfJointSpec, UrdfLinkSpec, export_urdf_robot,
};

use crate::error::AssemblyError;
use crate::ids::{ComponentId, InstanceId};
use crate::mate::{KinematicJoint, KinematicJointKind};
use crate::math::{check_finite3, normalize3, rot_to_rpy, scale3, sub3, validate_bbox};
use crate::scene::{AssemblyScene, Se3};

const MM_TO_M: f64 = 0.001;
// Counteracts calibr_io::export_urdf_robot's (10^-3)^3 and (10^-3)^5 multipliers when
// mass_props_mm already holds mass in kg and inertia_centroid in kg*mm^2.
const EFFECTIVE_TO_URDF_MM_SCALE: f64 = 1e9;

/// Exports `scene` into a deterministic [`UrdfBundle`] (URDF XML in SI units plus companion STL meshes).
///
/// Maps active instances to URDF links using effective COTS or B-Rep inertial properties, maps
/// [`KinematicJoint`] entries to URDF joints in metres and radians, and shifts child link origins to
/// each incoming joint's `origin_local_mm` while keeping world placements exact.
pub fn export_assembly_urdf(
    scene: &AssemblyScene,
    robot_name: &str,
    lod: TessellationLod,
) -> Result<UrdfBundle, AssemblyError> {
    if robot_name.trim().is_empty() {
        return Err(AssemblyError::InvalidParameter(
            "URDF robot_name cannot be empty".to_string(),
        ));
    }

    let worlds = scene.world_transforms()?;
    if worlds.is_empty() {
        return Err(AssemblyError::InvalidParameter(
            "cannot export URDF for assembly with no active instances".to_string(),
        ));
    }

    let link_names = assign_unique_link_names(scene, &worlds)?;
    let child_joint = validate_kinematic_joints(scene, &worlds)?;

    let mut local_mass_cache: BTreeMap<ComponentId, MassProperties> = BTreeMap::new();
    let mut local_mesh_cache: BTreeMap<ComponentId, IoMesh> = BTreeMap::new();
    let mut link_specs = Vec::with_capacity(worlds.len());

    for &id in worlds.keys() {
        let inst = scene
            .instances
            .get(&id)
            .ok_or(AssemblyError::UnknownInstance(id.0))?;
        let comp = scene
            .components
            .get(&inst.component)
            .ok_or(AssemblyError::UnknownComponent(inst.component.0))?;
        let link_name = link_names[&id].clone();

        let base_mp = if let Some(cached) = local_mass_cache.get(&comp.id) {
            cached.clone()
        } else {
            let mp = comp.local_mass_properties()?;
            local_mass_cache.insert(comp.id, mp.clone());
            mp
        };

        let base_mesh = if let Some(cached) = local_mesh_cache.get(&comp.id) {
            cached.clone()
        } else {
            let mesh = if let Some(ref solid) = comp.solid {
                IoMesh::from_solid(
                    format!("component_{}", comp.id.0),
                    &solid.model,
                    solid.solid,
                    lod,
                    None,
                )?
            } else {
                let bbox = validate_bbox(comp.local_bbox, "URDF component local_bbox")?;
                box_io_mesh(&format!("component_{}", comp.id.0), bbox)?
            };
            local_mesh_cache.insert(comp.id, mesh.clone());
            mesh
        };

        let origin_shift = child_joint
            .get(&id)
            .map_or([0.0, 0.0, 0.0], |j| j.origin_local_mm);
        let is_zero_shift =
            origin_shift[0] == 0.0 && origin_shift[1] == 0.0 && origin_shift[2] == 0.0;

        let mut visual_mesh = base_mesh;
        visual_mesh.name = link_name.clone();
        if !is_zero_shift {
            for pos in &mut visual_mesh.positions {
                *pos = sub3(*pos, origin_shift);
            }
        }

        let mass_props_mm = scale_mass_for_urdf_export(&base_mp, origin_shift);
        let mesh_filename = if is_zero_shift {
            format!("component_{}.stl", comp.id.0)
        } else {
            format!("component_{}_inst_{}.stl", comp.id.0, id.0)
        };

        link_specs.push(UrdfLinkSpec {
            name: link_name,
            mesh_filename,
            mass_props_mm,
            visual_mesh,
            color: None,
        });
    }

    let mut joint_specs = Vec::with_capacity(scene.joints.len());
    for joint in scene.joints.values() {
        let parent_shift = child_joint
            .get(&joint.parent)
            .map_or([0.0, 0.0, 0.0], |pj| pj.origin_local_mm);
        let parent_link_world = worlds[&joint.parent].compose(&Se3::translation(parent_shift));
        let child_link_world =
            worlds[&joint.child].compose(&Se3::translation(joint.origin_local_mm));
        let rel = parent_link_world.inverse().compose(&child_link_world);

        let kind = match joint.kind {
            KinematicJointKind::Fixed => UrdfJointKind::Fixed,
            KinematicJointKind::Revolute {
                lower,
                upper,
                effort,
                velocity,
            } => UrdfJointKind::Revolute {
                lower,
                upper,
                effort,
                velocity,
            },
            KinematicJointKind::Continuous { effort, velocity } => {
                UrdfJointKind::Continuous { effort, velocity }
            }
            KinematicJointKind::Prismatic {
                lower,
                upper,
                effort,
                velocity,
            } => UrdfJointKind::Prismatic {
                lower,
                upper,
                effort,
                velocity,
            },
        };

        let axis = normalize3(joint.axis_local, "URDF joint axis_local")?;
        joint_specs.push(UrdfJointSpec {
            name: joint.name.clone(),
            kind,
            parent: link_names[&joint.parent].clone(),
            child: link_names[&joint.child].clone(),
            origin_xyz_m: scale3(rel.trans, MM_TO_M),
            origin_rpy_rad: rot_to_rpy(&rel.rot),
            axis,
        });
    }

    Ok(export_urdf_robot(
        robot_name,
        IoUnit::Millimetre,
        &link_specs,
        &joint_specs,
    )?)
}

fn assign_unique_link_names(
    scene: &AssemblyScene,
    worlds: &BTreeMap<InstanceId, Se3>,
) -> Result<BTreeMap<InstanceId, String>, AssemblyError> {
    let mut name_counts: BTreeMap<String, usize> = BTreeMap::new();
    for &id in worlds.keys() {
        let inst = scene
            .instances
            .get(&id)
            .ok_or(AssemblyError::UnknownInstance(id.0))?;
        let trimmed = inst.name.trim();
        if !trimmed.is_empty() {
            *name_counts.entry(trimmed.to_string()).or_insert(0) += 1;
        }
    }

    let mut used = BTreeSet::new();
    let mut out = BTreeMap::new();
    for &id in worlds.keys() {
        let inst = scene
            .instances
            .get(&id)
            .ok_or(AssemblyError::UnknownInstance(id.0))?;
        let trimmed = inst.name.trim();
        let mut candidate = if !trimmed.is_empty() && name_counts.get(trimmed).copied() == Some(1) {
            trimmed.to_string()
        } else if trimmed.is_empty() {
            format!("link_{}", id.0)
        } else {
            format!("{trimmed}_{}", id.0)
        };
        while !used.insert(candidate.clone()) {
            candidate = format!("{candidate}_{}", id.0);
        }
        out.insert(id, candidate);
    }
    Ok(out)
}

fn validate_kinematic_joints<'a>(
    scene: &'a AssemblyScene,
    worlds: &BTreeMap<InstanceId, Se3>,
) -> Result<BTreeMap<InstanceId, &'a KinematicJoint>, AssemblyError> {
    let mut child_joint: BTreeMap<InstanceId, &'a KinematicJoint> = BTreeMap::new();
    for joint in scene.joints.values() {
        let Some(p_node) = scene.instances.get(&joint.parent) else {
            return Err(AssemblyError::UnknownInstance(joint.parent.0));
        };
        let Some(c_node) = scene.instances.get(&joint.child) else {
            return Err(AssemblyError::UnknownInstance(joint.child.0));
        };
        if p_node.suppressed
            || c_node.suppressed
            || !worlds.contains_key(&joint.parent)
            || !worlds.contains_key(&joint.child)
        {
            return Err(AssemblyError::InvalidParameter(format!(
                "joint '{}' references suppressed instance",
                joint.name
            )));
        }
        if joint.parent == joint.child {
            return Err(AssemblyError::CyclicHierarchy(vec![joint.parent.0]));
        }
        check_finite3(joint.origin_local_mm, "joint origin_local_mm")?;
        let _ = normalize3(joint.axis_local, "joint axis_local")?;
        if child_joint.insert(joint.child, joint).is_some() {
            return Err(AssemblyError::InvalidParameter(format!(
                "instance {} has multiple parent kinematic joints",
                joint.child.0
            )));
        }
    }

    for &start_child in child_joint.keys() {
        let mut chain = Vec::new();
        let mut visited = BTreeSet::new();
        let mut cur = start_child;
        while let Some(&j) = child_joint.get(&cur) {
            if !visited.insert(cur) {
                let start = chain.iter().position(|&id| id == cur).unwrap_or(0);
                let mut cycle: Vec<u64> =
                    chain[start..].iter().map(|id: &InstanceId| id.0).collect();
                cycle.push(cur.0);
                return Err(AssemblyError::CyclicHierarchy(cycle));
            }
            chain.push(cur);
            cur = j.parent;
        }
    }

    Ok(child_joint)
}

fn scale_mass_for_urdf_export(local_mp: &MassProperties, origin_shift: [f64; 3]) -> MassProperties {
    let mut out = local_mp.clone();
    out.centroid = sub3(local_mp.centroid, origin_shift);
    out.mass = local_mp.mass * EFFECTIVE_TO_URDF_MM_SCALE;
    for row in &mut out.inertia_centroid {
        for cell in row.iter_mut() {
            *cell *= EFFECTIVE_TO_URDF_MM_SCALE;
        }
    }
    for row in &mut out.inertia_origin {
        for cell in row.iter_mut() {
            *cell *= EFFECTIVE_TO_URDF_MM_SCALE;
        }
    }
    for val in &mut out.principal_moments {
        *val *= EFFECTIVE_TO_URDF_MM_SCALE;
    }
    out
}

fn box_io_mesh(name: &str, bbox: ([f64; 3], [f64; 3])) -> Result<IoMesh, AssemblyError> {
    let (mn, mx) = bbox;
    if mx[0] <= mn[0] || mx[1] <= mn[1] || mx[2] <= mn[2] {
        return Err(AssemblyError::InvalidParameter(format!(
            "URDF box fallback for '{name}' requires positive extents"
        )));
    }
    let p000 = [mn[0], mn[1], mn[2]];
    let p100 = [mx[0], mn[1], mn[2]];
    let p110 = [mx[0], mx[1], mn[2]];
    let p010 = [mn[0], mx[1], mn[2]];
    let p001 = [mn[0], mn[1], mx[2]];
    let p101 = [mx[0], mn[1], mx[2]];
    let p111 = [mx[0], mx[1], mx[2]];
    let p011 = [mn[0], mx[1], mx[2]];

    let faces = [
        ([p000, p010, p110, p100], [0.0, 0.0, -1.0]),
        ([p001, p101, p111, p011], [0.0, 0.0, 1.0]),
        ([p000, p100, p101, p001], [0.0, -1.0, 0.0]),
        ([p100, p110, p111, p101], [1.0, 0.0, 0.0]),
        ([p110, p010, p011, p111], [0.0, 1.0, 0.0]),
        ([p010, p000, p001, p011], [-1.0, 0.0, 0.0]),
    ];

    let mut positions = Vec::with_capacity(24);
    let mut normals = Vec::with_capacity(24);
    let mut triangles = Vec::with_capacity(12);
    for (quad, n) in faces {
        let base = positions.len();
        positions.extend_from_slice(&quad);
        normals.extend_from_slice(&[n; 4]);
        triangles.push([base, base + 1, base + 2]);
        triangles.push([base, base + 2, base + 3]);
    }

    Ok(IoMesh {
        name: name.to_string(),
        positions,
        normals: Some(normals),
        uvs: Vec::new(),
        triangles,
        triangle_faces: Vec::new(),
        color: None,
        material: None,
        foreign_metadata: None,
    })
}
