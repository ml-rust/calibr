//! Calibr-to-`femr` conversion of 6-DOF beam and triangular shell models: nodes, Euler-Bernoulli
//! beams, DKT shells, their materials and sections, supports with prescribed values, nodal forces
//! and moments, and shell pressures.

use std::collections::BTreeMap;

use femr::core::{
    BeamSection, DofMask, Element, ElementId, ElementKind, LoadCase, LoadCaseId, Material,
    MaterialId, MaterialKind, NodalLoad, Node, NodeId, Section, SectionId,
    ShellPressureLoad as FemrShellPressure, StructuralModel, TriShellFormulation,
};

use super::inputs::{MM_TO_M, MM2_TO_M2, MM4_TO_M4, MPA_TO_PA, point_m, sim_error};
use crate::error::{SimError, dot3, norm3, scale3, sub3};
use crate::multiphysics::{
    Beam3dElement, DirichletBc6, NodalLoad6, ShellPressureLoad, ShellTri3Element,
};

/// Fixed mask and prescribed values (`mm`, `rad`) of one node after merging every support on it.
type NodeSupport = ([bool; 6], [f64; 6]);

/// Prescribed values (`m`, `rad`) on restrained DOFs, keyed by `femr` node.
pub(crate) type FemrPrescribed = BTreeMap<NodeId, [Option<f64>; 6]>;

/// Converts a Calibr index to a `femr` `u32` identifier.
fn femr_index(index: usize, what: &str) -> Result<u32, SimError> {
    u32::try_from(index).map_err(|_| {
        SimError::InvalidParameter(format!(
            "{what} index {index} exceeds the femr identifier range"
        ))
    })
}

/// `femr` node identifier of Calibr node `index` (node `i` maps to `NodeId(i)`).
pub(super) fn node_id(index: usize) -> Result<NodeId, SimError> {
    femr_index(index, "node").map(NodeId::new)
}

/// Checks that `index` names one of `n_nodes` nodes and returns its `femr` identifier.
fn checked_node(index: usize, n_nodes: usize, owner: &str) -> Result<NodeId, SimError> {
    if index >= n_nodes {
        return Err(SimError::InvalidParameter(format!(
            "{owner} references node {index} >= {n_nodes}"
        )));
    }
    node_id(index)
}

/// Calibr's beam orientation reference: `ref_up` unless it is zero, non-finite, or within
/// `|cos| > 0.999` of the beam axis; then global `Z`, or global `Y` when the axis has
/// `|x_z| >= 0.9`. Passing this vector explicitly keeps `femr`'s own default from applying; both
/// kernels then build local `y = normalize(ref x x)` and `z = x x y`. Coordinates are in `mm`;
/// the result is a direction and needs no unit conversion. A zero-length beam returns `ref_up`
/// unchanged and is rejected by `femr`.
fn beam_ref_vector(p0_mm: [f64; 3], p1_mm: [f64; 3], ref_up: [f64; 3]) -> [f64; 3] {
    let axis = sub3(p1_mm, p0_mm);
    let len = norm3(axis);
    if !(len.is_finite() && len > 0.0) {
        return ref_up;
    }
    let ex = scale3(axis, len.recip());
    let ref_len = norm3(ref_up);
    let usable = ref_len.is_finite()
        && ref_len > 1e-12
        && dot3(ex, scale3(ref_up, ref_len.recip())).abs() <= 0.999;
    if usable {
        ref_up
    } else if ex[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Isotropic `femr` material (`Pa`) with zero density and thermal expansion; static analysis
/// reads neither.
fn femr_elastic_material(id: u32, e_mpa: f64, nu: f64) -> Result<Material, SimError> {
    Material::new(
        MaterialId::new(id),
        format!("calibr-{id}"),
        MaterialKind::Isotropic {
            elastic_modulus_pa: e_mpa * MPA_TO_PA,
            poisson_ratio: nu,
            density_kg_m3: 0.0,
            thermal_coeff_per_k: 0.0,
        },
    )
    .map_err(sim_error)
}

/// Orthotropic `femr` material (`Pa`) for a beam: `Ex = Ey = Ez = E`, `Gxy = Gyz = Gxz = G`,
/// zero Poisson ratios, zero density. The orthotropic form is used because it carries the
/// independent shear modulus exactly. The Euler-Bernoulli beam reads `Ex` and the mean of `Gxy`
/// and `Gxz`.
fn femr_beam_material(id: u32, e_mpa: f64, g_mpa: f64) -> Result<Material, SimError> {
    let e_pa = e_mpa * MPA_TO_PA;
    let g_pa = g_mpa * MPA_TO_PA;
    Material::new(
        MaterialId::new(id),
        format!("calibr-{id}"),
        MaterialKind::Orthotropic {
            ex_pa: e_pa,
            ey_pa: e_pa,
            ez_pa: e_pa,
            nu_xy: 0.0,
            nu_yz: 0.0,
            nu_xz: 0.0,
            g_xy_pa: g_pa,
            g_yz_pa: g_pa,
            g_xz_pa: g_pa,
            density_kg_m3: 0.0,
        },
    )
    .map_err(sim_error)
}

/// Adds beam `id` (`mm`, `mm^2`, `mm^4`, `MPa`) as an Euler-Bernoulli `femr` `Beam2` (`m`,
/// `m^2`, `m^4`, `Pa`) with its own material and section.
///
/// The material is `femr` orthotropic with `Ex = Ey = Ez = E`, `Gxy = Gyz = Gxz = G`, and zero
/// Poisson ratios. Unlike an isotropic material, whose shear modulus is tied to `E` and `nu`,
/// this carries the independent shear modulus `G` exactly, for any `E > 0` and `G > 0`. Other
/// inputs are rejected with [`SimError::InvalidParameter`].
fn add_beam(
    model: &mut StructuralModel,
    id: u32,
    nodes_mm: &[[f64; 3]],
    beam: &Beam3dElement,
) -> Result<(), SimError> {
    let owner = "Beam3dElement";
    let [i0, i1] = beam.nodes;
    let ids = [
        checked_node(i0, nodes_mm.len(), owner)?,
        checked_node(i1, nodes_mm.len(), owner)?,
    ];
    let e = beam.youngs_modulus_mpa;
    let g = beam.shear_modulus_mpa;
    model
        .add_material(femr_beam_material(id, e, g)?)
        .map_err(sim_error)?;
    // Under Euler-Bernoulli theory the static stiffness reads neither the Timoshenko shear
    // factors nor the design section moduli. `femr` still requires them positive, and Calibr has
    // no such inputs, so they are set to 1.
    let section = BeamSection {
        area_m2: beam.area_mm2 * MM2_TO_M2,
        iy_m4: beam.iy_mm4 * MM4_TO_M4,
        iz_m4: beam.iz_mm4 * MM4_TO_M4,
        j_torsion_m4: beam.j_mm4 * MM4_TO_M4,
        ky_shear: 1.0,
        kz_shear: 1.0,
        zy_m3: 1.0,
        zz_m3: 1.0,
    };
    model
        .add_section(
            Section::beam(SectionId::new(id), format!("calibr-beam-{id}"), section)
                .map_err(sim_error)?,
        )
        .map_err(sim_error)?;
    let ref_vector = beam_ref_vector(nodes_mm[i0], nodes_mm[i1], beam.ref_up);
    model
        .add_element(Element::new(
            ElementId::new(id),
            ElementKind::Beam2 {
                nodes: ids,
                section: SectionId::new(id),
                material: MaterialId::new(id),
                ref_vector: Some(ref_vector),
                timoshenko: false,
            },
        ))
        .map_err(sim_error)
}

/// Adds shell `id` (`mm`, `MPa`) as a DKT `femr` `Shell3` (`m`, `Pa`) with its own material and
/// thickness section.
fn add_shell(
    model: &mut StructuralModel,
    id: u32,
    n_nodes: usize,
    shell: &ShellTri3Element,
) -> Result<(), SimError> {
    let owner = "ShellTri3Element";
    let [i0, i1, i2] = shell.nodes;
    let ids = [
        checked_node(i0, n_nodes, owner)?,
        checked_node(i1, n_nodes, owner)?,
        checked_node(i2, n_nodes, owner)?,
    ];
    model
        .add_material(femr_elastic_material(
            id,
            shell.youngs_modulus_mpa,
            shell.poisson_ratio,
        )?)
        .map_err(sim_error)?;
    model
        .add_section(
            Section::shell(
                SectionId::new(id),
                format!("calibr-shell-{id}"),
                shell.thickness_mm * MM_TO_M,
            )
            .map_err(sim_error)?,
        )
        .map_err(sim_error)?;
    model
        .add_element(Element::new(
            ElementId::new(id),
            ElementKind::Shell3 {
                nodes: ids,
                section: SectionId::new(id),
                material: MaterialId::new(id),
                formulation: TriShellFormulation::Dkt,
            },
        ))
        .map_err(sim_error)
}

/// Merges supports per node: a DOF is fixed if any support fixes it, and its prescribed value
/// comes from the last support that fixes it. Rejects non-finite prescribed values and
/// out-of-range nodes with [`SimError::InvalidParameter`].
fn merged_supports(
    bcs: &[DirichletBc6],
    n_nodes: usize,
) -> Result<BTreeMap<usize, NodeSupport>, SimError> {
    let mut merged: BTreeMap<usize, NodeSupport> = BTreeMap::new();
    for bc in bcs {
        if bc.prescribed.iter().any(|v| !v.is_finite()) {
            return Err(SimError::InvalidParameter(
                "DirichletBc6 contains non-finite prescribed value".to_string(),
            ));
        }
        for &ni in &bc.nodes {
            checked_node(ni, n_nodes, "DirichletBc6")?;
            let (fixed, values) = merged.entry(ni).or_insert(([false; 6], [0.0; 6]));
            let requested = bc.fix_dofs.iter().zip(bc.prescribed.iter());
            for ((slot_fixed, slot_value), (&fix, &value)) in
                fixed.iter_mut().zip(values.iter_mut()).zip(requested)
            {
                if fix {
                    *slot_fixed = true;
                    *slot_value = value;
                }
            }
        }
    }
    Ok(merged)
}

/// Converts the prescribed values of one node: translations `mm` to `m`, rotations unchanged.
fn prescribed_si(support: &NodeSupport) -> [Option<f64>; 6] {
    let (fixed, values) = support;
    std::array::from_fn(|d| match (fixed[d], d < 3) {
        (false, _) => None,
        (true, true) => Some(values[d] * MM_TO_M),
        (true, false) => Some(values[d]),
    })
}

/// Converts a load `[Fx, Fy, Fz, Mx, My, Mz]` from `N` and `N*mm` to `N` and `N*m`.
fn load_si(load: [f64; 6]) -> [f64; 6] {
    std::array::from_fn(|d| if d < 3 { load[d] } else { load[d] * MM_TO_M })
}

/// Appends one `femr` shell pressure (`Pa`) per Calibr shell pressure (`MPa`). Positive pressure
/// acts along the shell normal `normalize((p1 - p0) x (p2 - p0))`, the same convention as `femr`.
/// Shell `k` is `femr` element `first_shell_id + k`.
fn push_shell_pressures(
    first_shell_id: usize,
    shells_len: usize,
    pressures: &[ShellPressureLoad],
    out: &mut Vec<FemrShellPressure>,
) -> Result<(), SimError> {
    for sp in pressures {
        if sp.shell_index >= shells_len {
            return Err(SimError::InvalidParameter(format!(
                "ShellPressureLoad references shell {} >= {shells_len}",
                sp.shell_index
            )));
        }
        if !sp.pressure_mpa.is_finite() {
            return Err(SimError::InvalidParameter(
                "ShellPressureLoad contains non-finite pressure".to_string(),
            ));
        }
        out.push(FemrShellPressure {
            element: ElementId::new(femr_index(first_shell_id + sp.shell_index, "element")?),
            pressure_pa: sp.pressure_mpa * MPA_TO_PA,
        });
    }
    Ok(())
}

/// Builds the load case: nodal forces and moments, and shell pressures.
fn frame_load_case(
    nodes_mm: &[[f64; 3]],
    n_beams: usize,
    n_shells: usize,
    loads: &[NodalLoad6],
    pressures: &[ShellPressureLoad],
) -> Result<LoadCase, SimError> {
    let mut load_case = LoadCase::new(LoadCaseId::new(0), "calibr-beam-shell");
    for load in loads {
        if load.load.iter().any(|v| !v.is_finite()) {
            return Err(SimError::InvalidParameter(
                "NodalLoad6 contains non-finite load component".to_string(),
            ));
        }
        load_case.nodal_loads.push(NodalLoad {
            node: checked_node(load.node, nodes_mm.len(), "NodalLoad6")?,
            forces_nm: load_si(load.load),
        });
    }
    push_shell_pressures(
        n_beams,
        n_shells,
        pressures,
        &mut load_case.shell_pressure_loads,
    )?;
    Ok(load_case)
}

/// Beam and shell model converted to SI: the `femr` structural model, its load case, and the
/// prescribed support values.
pub(crate) struct FemrFrame {
    model: StructuralModel,
    load_case: LoadCase,
    prescribed: FemrPrescribed,
}

impl FemrFrame {
    /// Converts nodes (`mm`), beams and shells (`mm`, `MPa`), supports (`mm`, `rad`), nodal loads
    /// (`N`, `N*mm`), and shell pressures (`MPa`) to a `femr` model in `m`, `Pa`, `N`, and `N*m`.
    /// Node `i` becomes `NodeId(i)`; beams take element IDs `0..beams.len()` and shells follow.
    ///
    /// Out-of-range indices and non-finite loads or prescribed values are
    /// [`SimError::InvalidParameter`]; other inputs are validated by `femr`.
    pub(crate) fn convert(
        nodes_mm: &[[f64; 3]],
        beams: &[Beam3dElement],
        shells: &[ShellTri3Element],
        bcs: &[DirichletBc6],
        loads: &[NodalLoad6],
        pressures: &[ShellPressureLoad],
    ) -> Result<Self, SimError> {
        let n_nodes = nodes_mm.len();
        let supports = merged_supports(bcs, n_nodes)?;
        let mut model = StructuralModel::new();
        let mut prescribed = FemrPrescribed::new();
        for (ni, &p_mm) in nodes_mm.iter().enumerate() {
            let id = node_id(ni)?;
            let fixed = supports.get(&ni).map_or([false; 6], |s| s.0);
            let [ux, uy, uz, rx, ry, rz] = fixed;
            let restraint = DofMask {
                ux,
                uy,
                uz,
                rx,
                ry,
                rz,
            };
            model
                .add_node(Node::with_restraint(id, point_m(p_mm), restraint))
                .map_err(sim_error)?;
            if let Some(support) = supports.get(&ni) {
                prescribed.insert(id, prescribed_si(support));
            }
        }
        for (k, beam) in beams.iter().enumerate() {
            add_beam(&mut model, femr_index(k, "element")?, nodes_mm, beam)?;
        }
        for (k, shell) in shells.iter().enumerate() {
            let id = femr_index(beams.len() + k, "element")?;
            add_shell(&mut model, id, n_nodes, shell)?;
        }
        let load_case = frame_load_case(nodes_mm, beams.len(), shells.len(), loads, pressures)?;
        Ok(Self {
            model,
            load_case,
            prescribed,
        })
    }

    /// Converted structural model (`m`, `Pa`).
    pub(crate) const fn model(&self) -> &StructuralModel {
        &self.model
    }

    /// Converted load case (`N`, `N*m`).
    pub(crate) const fn load_case(&self) -> &LoadCase {
        &self.load_case
    }

    /// Prescribed values (`m`, `rad`) on every restrained DOF.
    pub(crate) const fn prescribed(&self) -> &FemrPrescribed {
        &self.prescribed
    }
}
