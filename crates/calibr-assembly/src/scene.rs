//! Instanced assembly scene graph, `SE(3)` rigid transforms, RTE GPU matrix packing, and Steiner mass properties.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::MassProperties;
use calibr_features::{KernelSolid, KernelTransform};
use serde::{Deserialize, Serialize};

use crate::error::AssemblyError;
use crate::ids::{ComponentId, InstanceId, JointId, MateId};
use crate::mate::{KinematicJoint, MateSpec};
use crate::math::{
    add3, check_finite3, dot3, jacobi_eigen_sym3, mul_mat3, mul_mat3_vec3, neg3, norm3, normalize3,
    reorthonormalize_rot, symmetrize3, transform_bbox, transpose3, validate_bbox,
};

const KG_M3_TO_KG_MM3: f64 = 1e-9;

/// Explicit vendor mass, center of mass, and centroidal inertia overriding solid density properties.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CotsMassOverride {
    /// Specified total component mass in kilograms (`> 0`).
    pub mass_kg: f64,
    /// Center of mass `[cx, cy, cz]` in component-local coordinates (mm).
    pub centroid_mm: [f64; 3],
    /// Symmetric inertia tensor about [`Self::centroid_mm`] in `kg*mm^2`.
    pub inertia_centroid_kg_mm2: [[f64; 3]; 3],
}

/// Engineering and supply-chain metadata attached to a shared [`ComponentDef`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PartMetadata {
    /// Unique engineering part number used as BOM key.
    pub part_number: String,
    /// Human-readable component name.
    pub name: String,
    /// Revision identifier (e.g. `"A"`, `"1.2"`).
    pub revision: String,
    /// Engineering material designation.
    pub material: String,
    /// `true` for purchased COTS hardware; `false` for manufactured make parts.
    pub is_buy_cots: bool,
    /// Optional vendor catalog SKU for purchased parts.
    pub vendor_sku: Option<String>,
    /// When `true`, omits instances of this component from eBOM and mBOM tables.
    pub bom_excluded: bool,
}

/// Shared reusable component definition referenced by one or more [`InstanceNode`]s.
#[derive(Debug, Clone)]
pub struct ComponentDef {
    /// Stable component identifier.
    pub id: ComponentId,
    /// Part number, revision, material, and sourcing metadata.
    pub meta: PartMetadata,
    /// Optional shared manifold B-Rep solid in component-local coordinates (mm).
    pub solid: Option<KernelSolid>,
    /// Local-space bounding box `([min_x, min_y, min_z], [max_x, max_y, max_z])` in millimetres.
    pub local_bbox: ([f64; 3], [f64; 3]),
    /// Uniform material density in `kg/m^3` (`> 0`).
    pub density_kg_m3: f64,
    /// Optional vendor mass override bypassing solid volume integration.
    pub cots_mass_override: Option<CotsMassOverride>,
    /// `true` when this component represents standard fastening hardware.
    pub is_fastener: bool,
}

impl ComponentDef {
    /// Constructs a [`ComponentDef`] from a validated [`KernelSolid`], populating `local_bbox` automatically.
    pub fn from_solid(
        id: ComponentId,
        meta: PartMetadata,
        solid: KernelSolid,
        density_kg_m3: f64,
        is_fastener: bool,
    ) -> Result<Self, AssemblyError> {
        if !density_kg_m3.is_finite() || density_kg_m3 <= 0.0 {
            return Err(AssemblyError::InvalidParameter(format!(
                "component {} density_kg_m3 must be finite and positive, got {density_kg_m3}",
                id.0
            )));
        }
        solid.validate()?;
        let local_bbox = solid.bounding_box()?;
        Ok(Self {
            id,
            meta,
            solid: Some(solid),
            local_bbox,
            density_kg_m3,
            cots_mass_override: None,
            is_fastener,
        })
    }

    pub(crate) fn effective_local_bbox(&self) -> Result<([f64; 3], [f64; 3]), AssemblyError> {
        let bbox = validate_bbox(self.local_bbox, "component local_bbox")?;
        let span_nonzero = (bbox.1[0] - bbox.0[0]) > 0.0
            || (bbox.1[1] - bbox.0[1]) > 0.0
            || (bbox.1[2] - bbox.0[2]) > 0.0;
        if !span_nonzero && let Some(ref solid) = self.solid {
            return Ok(solid.bounding_box()?);
        }
        Ok(bbox)
    }

    pub(crate) fn local_mass_properties(&self) -> Result<MassProperties, AssemblyError> {
        if let Some(ov) = self.cots_mass_override {
            return cots_local_mass_properties(self, &ov);
        }
        if !self.density_kg_m3.is_finite() || self.density_kg_m3 <= 0.0 {
            return Err(AssemblyError::InvalidParameter(format!(
                "component {} density_kg_m3 must be finite and positive, got {}",
                self.id.0, self.density_kg_m3
            )));
        }
        let Some(ref solid) = self.solid else {
            return Err(AssemblyError::InvalidParameter(format!(
                "component {} has neither solid geometry nor COTS mass override",
                self.id.0
            )));
        };
        Ok(solid.mass_properties(self.density_kg_m3 * KG_M3_TO_KG_MM3)?)
    }
}

fn cots_local_mass_properties(
    comp: &ComponentDef,
    ov: &CotsMassOverride,
) -> Result<MassProperties, AssemblyError> {
    if !ov.mass_kg.is_finite() || ov.mass_kg <= 0.0 {
        return Err(AssemblyError::InvalidParameter(format!(
            "COTS override mass_kg on component {} must be finite and positive, got {}",
            comp.id.0, ov.mass_kg
        )));
    }
    check_finite3(ov.centroid_mm, "COTS override centroid_mm")?;
    for row in &ov.inertia_centroid_kg_mm2 {
        check_finite3(*row, "COTS override inertia_centroid_kg_mm2")?;
    }
    let mut inertia_c = ov.inertia_centroid_kg_mm2;
    for (k, row) in inertia_c.iter().enumerate() {
        if row[k] <= 0.0 {
            return Err(AssemblyError::InvalidParameter(format!(
                "COTS override diagonal inertia [{k}][{k}] on component {} must be positive, got {}",
                comp.id.0, row[k]
            )));
        }
    }
    symmetrize3(&mut inertia_c);

    let (volume, surface_area, local_bbox) = if let Some(ref solid) = comp.solid {
        let smp = solid.mass_properties(1.0)?;
        (smp.volume, smp.surface_area, smp.bounding_box)
    } else {
        let bbox = comp.effective_local_bbox()?;
        let dx = bbox.1[0] - bbox.0[0];
        let dy = bbox.1[1] - bbox.0[1];
        let dz = bbox.1[2] - bbox.0[2];
        if dx <= 0.0 || dy <= 0.0 || dz <= 0.0 {
            return Err(AssemblyError::InvalidParameter(format!(
                "component {} with COTS override requires either a solid or positive-volume local_bbox",
                comp.id.0
            )));
        }
        (dx * dy * dz, 2.0 * (dx * dy + dy * dz + dz * dx), bbox)
    };

    let density = ov.mass_kg / volume;
    if !density.is_finite() || density <= 0.0 {
        return Err(AssemblyError::InvalidParameter(format!(
            "computed effective density on component {} is non-finite or non-positive",
            comp.id.0
        )));
    }

    assemble_mass_properties(
        volume,
        surface_area,
        ov.mass_kg,
        density,
        ov.centroid_mm,
        inertia_c,
        local_bbox,
    )
}

fn assemble_mass_properties(
    volume: f64,
    surface_area: f64,
    mass: f64,
    density: f64,
    centroid: [f64; 3],
    mut inertia_centroid: [[f64; 3]; 3],
    bounding_box: ([f64; 3], [f64; 3]),
) -> Result<MassProperties, AssemblyError> {
    symmetrize3(&mut inertia_centroid);
    let c2 = dot3(centroid, centroid);
    let mut inertia_origin = inertia_centroid;
    for i in 0..3 {
        for j in 0..3 {
            let steiner = if i == j {
                mass * (c2 - centroid[i] * centroid[j])
            } else {
                -mass * centroid[i] * centroid[j]
            };
            inertia_origin[i][j] += steiner;
        }
    }
    symmetrize3(&mut inertia_origin);
    let (principal_moments, principal_axes) = jacobi_eigen_sym3(inertia_centroid)?;
    Ok(MassProperties {
        volume,
        surface_area,
        mass,
        density,
        centroid,
        inertia_origin,
        inertia_centroid,
        principal_moments,
        principal_axes,
        bounding_box,
    })
}

fn transform_mass_properties(
    local: &MassProperties,
    world: &Se3,
) -> Result<MassProperties, AssemblyError> {
    let centroid = world.apply_point(local.centroid);
    let r = &world.rot;
    let rt = transpose3(r);
    let inertia_centroid = mul_mat3(&mul_mat3(r, &local.inertia_centroid), &rt);
    let bounding_box = transform_bbox(r, world.trans, local.bounding_box);
    assemble_mass_properties(
        local.volume,
        local.surface_area,
        local.mass,
        local.density,
        centroid,
        inertia_centroid,
        bounding_box,
    )
}

/// Rigid 3D transformation in `SE(3)` represented by rotation matrix `rot` (`SO(3)`) and translation `trans` (mm).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Se3 {
    /// Proper orthogonal 3x3 rotation matrix (`det = +1`).
    pub rot: [[f64; 3]; 3],
    /// Translation vector `[tx, ty, tz]` in millimetres.
    pub trans: [f64; 3],
}

impl Default for Se3 {
    #[inline]
    fn default() -> Self {
        Self::identity()
    }
}

impl Se3 {
    /// Returns the identity `SE(3)` transformation.
    #[inline]
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            trans: [0.0, 0.0, 0.0],
        }
    }

    /// Returns a pure translation `SE(3)` transformation by `delta` (mm).
    #[inline]
    #[must_use]
    pub const fn translation(delta: [f64; 3]) -> Self {
        Self {
            rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            trans: delta,
        }
    }

    /// Constructs a pure rotation around `axis` through the origin by `angle_rad` radians via Rodrigues' formula.
    pub fn rotation_axis_angle(axis: [f64; 3], angle_rad: f64) -> Result<Self, AssemblyError> {
        if !angle_rad.is_finite() {
            return Err(AssemblyError::InvalidParameter(format!(
                "rotation angle must be finite, got {angle_rad}"
            )));
        }
        let u = normalize3(axis, "rotation axis")?;
        let rot = rodrigues_rot(u, angle_rad)?;
        Ok(Self {
            rot,
            trans: [0.0, 0.0, 0.0],
        })
    }

    /// Maps a Lie-algebra twist `xi = [omega_x, omega_y, omega_z, v_x, v_y, v_z]` onto `SE(3)` via the exact exponential map.
    pub fn exp_twist(xi: [f64; 6]) -> Result<Self, AssemblyError> {
        for (i, &val) in xi.iter().enumerate() {
            if !val.is_finite() {
                return Err(AssemblyError::InvalidParameter(format!(
                    "twist component xi[{i}] must be finite, got {val}"
                )));
            }
        }
        let w = [xi[0], xi[1], xi[2]];
        let v = [xi[3], xi[4], xi[5]];
        let theta = norm3(w);

        let (a, b, c) = if theta < 1e-8 {
            let t2 = theta * theta;
            let t4 = t2 * t2;
            (
                1.0 - t2 / 6.0 + t4 / 120.0,
                0.5 - t2 / 24.0 + t4 / 720.0,
                1.0 / 6.0 - t2 / 120.0 + t4 / 5040.0,
            )
        } else {
            let s = theta.sin();
            let cs = theta.cos();
            let t2 = theta * theta;
            (s / theta, (1.0 - cs) / t2, (theta - s) / (t2 * theta))
        };

        let k = [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]];
        let k2 = mul_mat3(&k, &k);

        let mut rot = [[0.0_f64; 3]; 3];
        let mut jac_v = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let eye = if i == j { 1.0 } else { 0.0 };
                rot[i][j] = eye + a * k[i][j] + b * k2[i][j];
                jac_v[i][j] = eye + b * k[i][j] + c * k2[i][j];
            }
        }

        let rot_clean = reorthonormalize_rot(&rot)?;
        let trans = mul_mat3_vec3(&jac_v, v);
        Ok(Self {
            rot: rot_clean,
            trans,
        })
    }

    /// Composes `self` after `rhs` (`p -> self(rhs(p))`).
    #[must_use]
    pub fn compose(&self, rhs: &Self) -> Self {
        let raw_rot = mul_mat3(&self.rot, &rhs.rot);
        let rot = reorthonormalize_rot(&raw_rot).unwrap_or(raw_rot);
        let trans = add3(mul_mat3_vec3(&self.rot, rhs.trans), self.trans);
        Self { rot, trans }
    }

    /// Returns the exact inverse `SE(3)` transformation.
    #[must_use]
    pub fn inverse(&self) -> Self {
        let rt = transpose3(&self.rot);
        let trans = neg3(mul_mat3_vec3(&rt, self.trans));
        Self { rot: rt, trans }
    }

    /// Transforms a 3D point `p` (`rot * p + trans`).
    #[inline]
    #[must_use]
    pub fn apply_point(&self, p: [f64; 3]) -> [f64; 3] {
        add3(mul_mat3_vec3(&self.rot, p), self.trans)
    }

    /// Transforms a free 3D direction vector `d` (`rot * d`).
    #[inline]
    #[must_use]
    pub fn apply_dir(&self, d: [f64; 3]) -> [f64; 3] {
        mul_mat3_vec3(&self.rot, d)
    }

    /// Converts this transformation into a [`KernelTransform`].
    pub fn to_kernel_transform(&self) -> Result<KernelTransform, AssemblyError> {
        Ok(KernelTransform::from_matrix([
            [
                self.rot[0][0],
                self.rot[0][1],
                self.rot[0][2],
                self.trans[0],
            ],
            [
                self.rot[1][0],
                self.rot[1][1],
                self.rot[1][2],
                self.trans[1],
            ],
            [
                self.rot[2][0],
                self.rot[2][1],
                self.rot[2][2],
                self.trans[2],
            ],
            [0.0, 0.0, 0.0, 1.0],
        ])?)
    }

    /// Packs this transform into a column-major Relative-To-Eye (RTE) `f32` 4x4 GPU matrix.
    ///
    /// Subtracts `camera_origin` in `f64` before casting to `f32` to prevent world-coordinate jitter.
    #[must_use]
    pub fn to_rte_mat4_f32(&self, camera_origin: [f64; 3]) -> [[f32; 4]; 4] {
        [
            [
                self.rot[0][0] as f32,
                self.rot[1][0] as f32,
                self.rot[2][0] as f32,
                0.0,
            ],
            [
                self.rot[0][1] as f32,
                self.rot[1][1] as f32,
                self.rot[2][1] as f32,
                0.0,
            ],
            [
                self.rot[0][2] as f32,
                self.rot[1][2] as f32,
                self.rot[2][2] as f32,
                0.0,
            ],
            [
                (self.trans[0] - camera_origin[0]) as f32,
                (self.trans[1] - camera_origin[1]) as f32,
                (self.trans[2] - camera_origin[2]) as f32,
                1.0,
            ],
        ]
    }
}

fn rodrigues_rot(u: [f64; 3], angle_rad: f64) -> Result<[[f64; 3]; 3], AssemblyError> {
    let (s, c) = angle_rad.sin_cos();
    let ic = 1.0 - c;
    let [ux, uy, uz] = u;
    let raw = [
        [
            c + ux * ux * ic,
            ux * uy * ic - uz * s,
            ux * uz * ic + uy * s,
        ],
        [
            uy * ux * ic + uz * s,
            c + uy * uy * ic,
            uy * uz * ic - ux * s,
        ],
        [
            uz * ux * ic - uy * s,
            uz * uy * ic + ux * s,
            c + uz * uz * ic,
        ],
    ];
    reorthonormalize_rot(&raw)
}

/// Packed GPU instance entry `(instance_id, component_id, rte_model_matrix_col_major_f32)`.
pub type RteInstanceMatrix = (InstanceId, ComponentId, [[f32; 4]; 4]);

/// Directed instance placement inside an [`AssemblyScene`] referencing a shared [`ComponentDef`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InstanceNode {
    /// Stable instance identifier.
    pub id: InstanceId,
    /// Shared component definition referenced by this instance.
    pub component: ComponentId,
    /// Optional parent instance identifier forming the scene DAG.
    pub parent: Option<InstanceId>,
    /// Optional `FamilyTable` configuration identifier overriding this instance's variant.
    #[serde(default)]
    pub config_id: Option<calibr_model::ConfigId>,
    /// Transform relative to [`Self::parent`] (or world origin when `parent` is `None`).
    pub local_se3: Se3,
    /// When `true`, anchors this instance rigidly as a boundary condition during mate solving.
    pub grounded: bool,
    /// When `true`, excludes this instance from active rendering, BOM, mass, mates, and interference checks.
    pub suppressed: bool,
    /// Human-readable instance label.
    pub name: String,
}

/// Top-level instanced mechanical assembly graph with mates and kinematic joints.
#[derive(Debug, Clone, Default)]
pub struct AssemblyScene {
    /// Reusable component definitions keyed deterministically by [`ComponentId`].
    pub components: BTreeMap<ComponentId, ComponentDef>,
    /// Component instances keyed deterministically by [`InstanceId`].
    pub instances: BTreeMap<InstanceId, InstanceNode>,
    /// Geometric assembly mates keyed deterministically by [`MateId`].
    pub mates: BTreeMap<MateId, MateSpec>,
    /// Kinematic joints keyed deterministically by [`JointId`].
    pub joints: BTreeMap<JointId, KinematicJoint>,
}

impl AssemblyScene {
    /// Creates an empty [`AssemblyScene`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces a component definition keyed by `component.id`.
    pub fn add_component(&mut self, component: ComponentDef) {
        self.components.insert(component.id, component);
    }

    /// Inserts or replaces an instance node keyed by `instance.id`.
    pub fn add_instance(&mut self, instance: InstanceNode) {
        self.instances.insert(instance.id, instance);
    }

    /// Inserts or replaces a mate specification keyed by `mate.id`.
    pub fn add_mate(&mut self, mate: MateSpec) {
        self.mates.insert(mate.id, mate);
    }

    /// Inserts or replaces a kinematic joint keyed by `joint.id`.
    pub fn add_joint(&mut self, joint: KinematicJoint) {
        self.joints.insert(joint.id, joint);
    }

    /// Resolves world-space [`Se3`] transforms for all active (non-suppressed) instances in canonical [`InstanceId`] order.
    ///
    /// Rejects missing component or instance references, suppressed parent chains, and cyclic parent hierarchies.
    pub fn world_transforms(&self) -> Result<BTreeMap<InstanceId, Se3>, AssemblyError> {
        for (&id, inst) in &self.instances {
            if !self.components.contains_key(&inst.component) {
                return Err(AssemblyError::UnknownComponent(inst.component.0));
            }
            if let Some(pid) = inst.parent {
                let parent = self
                    .instances
                    .get(&pid)
                    .ok_or(AssemblyError::UnknownInstance(pid.0))?;
                if !inst.suppressed && parent.suppressed {
                    return Err(AssemblyError::InvalidParameter(format!(
                        "active instance {} references suppressed parent {}",
                        id.0, pid.0
                    )));
                }
            }
        }

        // Iterative post-order traversal handles arbitrary hierarchy depths without stack overflow.
        let mut state: BTreeMap<InstanceId, u8> = BTreeMap::new();
        let mut all_world: BTreeMap<InstanceId, Se3> = BTreeMap::new();

        for &root_id in self.instances.keys() {
            if state.get(&root_id).copied() == Some(2) {
                continue;
            }
            let mut chain: Vec<InstanceId> = Vec::new();
            let mut cur_opt = Some(root_id);

            while let Some(cur) = cur_opt {
                match state.get(&cur).copied().unwrap_or(0) {
                    2 => break,
                    1 => {
                        let start = chain.iter().position(|&x| x == cur).unwrap_or(0);
                        let mut cycle: Vec<u64> = chain[start..].iter().map(|id| id.0).collect();
                        cycle.push(cur.0);
                        return Err(AssemblyError::CyclicHierarchy(cycle));
                    }
                    _ => {
                        state.insert(cur, 1);
                        chain.push(cur);
                        cur_opt = self.instances.get(&cur).and_then(|n| n.parent);
                    }
                }
            }

            while let Some(id) = chain.pop() {
                if let Some(node) = self.instances.get(&id) {
                    let world = match node.parent {
                        Some(pid) => {
                            let p_world = all_world
                                .get(&pid)
                                .copied()
                                .ok_or(AssemblyError::UnknownInstance(pid.0))?;
                            p_world.compose(&node.local_se3)
                        }
                        None => node.local_se3,
                    };
                    all_world.insert(id, world);
                    state.insert(id, 2);
                }
            }
        }

        let mut active_world = BTreeMap::new();
        for (id, world) in all_world {
            if let Some(node) = self.instances.get(&id)
                && !node.suppressed
            {
                active_world.insert(id, world);
            }
        }
        Ok(active_world)
    }

    /// Packs active instance transforms as column-major RTE `f32` 4x4 matrices ordered by [`InstanceId`].
    pub fn pack_rte_instance_matrices(
        &self,
        camera_origin: [f64; 3],
    ) -> Result<Vec<RteInstanceMatrix>, AssemblyError> {
        check_finite3(camera_origin, "camera origin")?;
        let worlds = self.world_transforms()?;
        let mut packed = Vec::with_capacity(worlds.len());
        for (id, world) in worlds {
            let inst = self
                .instances
                .get(&id)
                .ok_or(AssemblyError::UnknownInstance(id.0))?;
            packed.push((id, inst.component, world.to_rte_mat4_f32(camera_origin)));
        }
        Ok(packed)
    }

    /// Computes world-space mass properties for instance `id` using its COTS override (when set)
    /// or its component's B-Rep solid, shifted to world coordinates via Steiner's parallel-axis theorem.
    pub fn effective_instance_mass(&self, id: InstanceId) -> Result<MassProperties, AssemblyError> {
        let inst = self
            .instances
            .get(&id)
            .ok_or(AssemblyError::UnknownInstance(id.0))?;
        if inst.suppressed {
            return Err(AssemblyError::InvalidParameter(format!(
                "cannot compute mass properties for suppressed instance {}",
                id.0
            )));
        }
        let comp = self
            .components
            .get(&inst.component)
            .ok_or(AssemblyError::UnknownComponent(inst.component.0))?;
        let world_se3 = self.single_world_transform(id)?;
        let local_mp = comp.local_mass_properties()?;
        transform_mass_properties(&local_mp, &world_se3)
    }

    /// Combines effective world-space mass properties across all active instances via `kernel_combine_mass`.
    pub fn total_mass_properties(&self) -> Result<MassProperties, AssemblyError> {
        let worlds = self.world_transforms()?;
        if worlds.is_empty() {
            return Err(AssemblyError::InvalidParameter(
                "assembly contains no active instances".to_string(),
            ));
        }

        let mut local_cache: BTreeMap<ComponentId, MassProperties> = BTreeMap::new();
        let mut instance_masses = Vec::with_capacity(worlds.len());

        for (id, world_se3) in worlds {
            let inst = self
                .instances
                .get(&id)
                .ok_or(AssemblyError::UnknownInstance(id.0))?;
            if let Some(cached) = local_cache.get(&inst.component) {
                instance_masses.push(transform_mass_properties(cached, &world_se3)?);
            } else {
                let comp = self
                    .components
                    .get(&inst.component)
                    .ok_or(AssemblyError::UnknownComponent(inst.component.0))?;
                let local_mp = comp.local_mass_properties()?;
                let world_mp = transform_mass_properties(&local_mp, &world_se3)?;
                local_cache.insert(inst.component, local_mp);
                instance_masses.push(world_mp);
            }
        }

        Ok(calibr_features::kernel_combine_mass(&instance_masses)?)
    }

    fn single_world_transform(&self, target: InstanceId) -> Result<Se3, AssemblyError> {
        let mut chain: Vec<InstanceId> = Vec::new();
        let mut visited: BTreeSet<InstanceId> = BTreeSet::new();
        let mut cur_opt = Some(target);

        while let Some(cur) = cur_opt {
            if !visited.insert(cur) {
                let start = chain.iter().position(|&x| x == cur).unwrap_or(0);
                let mut cycle: Vec<u64> = chain[start..].iter().map(|id| id.0).collect();
                cycle.push(cur.0);
                return Err(AssemblyError::CyclicHierarchy(cycle));
            }
            let node = self
                .instances
                .get(&cur)
                .ok_or(AssemblyError::UnknownInstance(cur.0))?;
            if !self.components.contains_key(&node.component) {
                return Err(AssemblyError::UnknownComponent(node.component.0));
            }
            if node.suppressed {
                return Err(AssemblyError::InvalidParameter(format!(
                    "instance {} depends on suppressed instance {}",
                    target.0, cur.0
                )));
            }
            chain.push(cur);
            cur_opt = node.parent;
        }

        let mut acc = Se3::identity();
        for id in chain.into_iter().rev() {
            let node = self
                .instances
                .get(&id)
                .ok_or(AssemblyError::UnknownInstance(id.0))?;
            acc = acc.compose(&node.local_se3);
        }
        Ok(acc)
    }
}
