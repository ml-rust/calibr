//! Tier 3 analyst handoff exporters for Gmsh MSH 4.1 and standard `.inp` solver decks.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::error::SimError;
use crate::fea::{DirichletBc, IsotropicMaterial};
use crate::mesher::{ElementOrder, TetMesh};

/// Exports `mesh` in ASCII Gmsh MSH 4.1 format (`$MeshFormat` 4.1, `$PhysicalNames`,
/// `$Entities`, `$Nodes`, `$Elements`) preserving `named_sets` and mapping `Tet4` (`4`)
/// and `Tet10` (`11`, swapping local nodes `8` and `9` to match Gmsh ordering).
pub fn export_gmsh_msh41(mesh: &TetMesh) -> Result<String, SimError> {
    validate_export_mesh(mesh)?;

    let (mut bmin, mut bmax) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for &p in &mesh.nodes {
        for d in 0..3 {
            bmin[d] = bmin[d].min(p[d]);
            bmax[d] = bmax[d].max(p[d]);
        }
    }

    let mut set_tags: BTreeMap<String, usize> = BTreeMap::new();
    let mut node_to_phys_tags: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (idx, (name, nodes)) in mesh.named_sets.iter().enumerate() {
        let tag = idx + 2;
        set_tags.insert(name.clone(), tag);
        for &ni in nodes {
            if ni < mesh.nodes.len() {
                node_to_phys_tags.entry(ni).or_default().push(tag);
            }
        }
    }

    let mut out = String::with_capacity(mesh.nodes.len() * 48 + mesh.elements.len() * 48 + 512);
    let _ = writeln!(out, "$MeshFormat");
    let _ = writeln!(out, "4.1 0 8");
    let _ = writeln!(out, "$EndMeshFormat");

    let _ = writeln!(out, "$PhysicalNames");
    let _ = writeln!(out, "{}", 1 + set_tags.len());
    let _ = writeln!(out, "3 1 \"Volume\"");
    for (name, &tag) in &set_tags {
        let clean = name.replace('"', "_");
        let _ = writeln!(out, "0 {tag} \"{clean}\"");
    }
    let _ = writeln!(out, "$EndPhysicalNames");

    // Entities: one point entity per named-set node + one volume entity (tag 1) for all tets.
    let point_entities: Vec<(usize, usize, &[usize])> = node_to_phys_tags
        .iter()
        .enumerate()
        .map(|(idx, (&ni, tags))| (idx + 1, ni, tags.as_slice()))
        .collect();
    let mut node_entity_map: BTreeMap<usize, usize> = BTreeMap::new();
    for &(pt_tag, ni, _) in &point_entities {
        node_entity_map.insert(ni, pt_tag);
    }

    let _ = writeln!(out, "$Entities");
    let _ = writeln!(out, "{} 0 0 1", point_entities.len());
    for &(pt_tag, ni, phys_tags) in &point_entities {
        let p = mesh.nodes[ni];
        let _ = write!(
            out,
            "{pt_tag} {:.12} {:.12} {:.12} {}",
            p[0],
            p[1],
            p[2],
            phys_tags.len()
        );
        for &pt in phys_tags {
            let _ = write!(out, " {pt}");
        }
        let _ = writeln!(out);
    }
    let _ = writeln!(
        out,
        "1 {:.12} {:.12} {:.12} {:.12} {:.12} {:.12} 1 1 0",
        bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]
    );
    let _ = writeln!(out, "$EndEntities");

    // Nodes: emit point-entity blocks first, followed by remaining nodes in volume entity 1.
    let mut vol_nodes: Vec<usize> = (0..mesh.nodes.len())
        .filter(|ni| !node_entity_map.contains_key(ni))
        .collect();
    let num_blocks = point_entities.len() + usize::from(!vol_nodes.is_empty());
    let _ = writeln!(out, "$Nodes");
    let _ = writeln!(
        out,
        "{num_blocks} {} 1 {}",
        mesh.nodes.len(),
        mesh.nodes.len()
    );
    for &(pt_tag, ni, _) in &point_entities {
        let _ = writeln!(out, "0 {pt_tag} 0 1");
        let _ = writeln!(out, "{}", ni + 1);
        let p = mesh.nodes[ni];
        let _ = writeln!(out, "{:.12} {:.12} {:.12}", p[0], p[1], p[2]);
    }
    if !vol_nodes.is_empty() {
        vol_nodes.sort_unstable();
        let _ = writeln!(out, "3 1 0 {}", vol_nodes.len());
        for &ni in &vol_nodes {
            let _ = writeln!(out, "{}", ni + 1);
        }
        for &ni in &vol_nodes {
            let p = mesh.nodes[ni];
            let _ = writeln!(out, "{:.12} {:.12} {:.12}", p[0], p[1], p[2]);
        }
    }
    let _ = writeln!(out, "$EndNodes");

    let gmsh_elem_type = match mesh.order {
        ElementOrder::Tet4 => 4,
        ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => 11,
    };
    let _ = writeln!(out, "$Elements");
    let _ = writeln!(out, "1 {} 1 {}", mesh.elements.len(), mesh.elements.len());
    let _ = writeln!(out, "3 1 {gmsh_elem_type} {}", mesh.elements.len());
    for (ei, elem) in mesh.elements.iter().enumerate() {
        let _ = write!(out, "{}", ei + 1);
        match mesh.order {
            ElementOrder::Tet4 => {
                for &ni in elem.iter().take(4) {
                    let _ = write!(out, " {}", ni + 1);
                }
            }
            ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => {
                // Gmsh MSH 4.1 Tet10 swaps local edge nodes 8:(1,3) and 9:(2,3).
                let gmsh_order = [
                    elem[0], elem[1], elem[2], elem[3], elem[4], elem[5], elem[6], elem[7],
                    elem[9], elem[8],
                ];
                for ni in gmsh_order {
                    let _ = write!(out, " {}", ni + 1);
                }
            }
        }
        let _ = writeln!(out);
    }
    let _ = writeln!(out, "$EndElements");

    Ok(out)
}

/// Exports `mesh`, isotropic elastic/thermal `material`, and `bcs` as a neutral `.inp` finite-element
/// input deck (`*NODE`, `*ELEMENT`, `*NSET`, `*MATERIAL`, `*ELASTIC`, `*BOUNDARY`, `*STEP`) in
/// consistent `mm`, `MPa`, and `tonne` units.
pub fn export_inp(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
) -> Result<String, SimError> {
    validate_export_mesh(mesh)?;
    material.validate()?;
    for bc in bcs {
        for &ni in &bc.nodes {
            if ni >= mesh.nodes.len() {
                return Err(SimError::Export(format!(
                    "DirichletBc references out-of-range node {ni} >= {}",
                    mesh.nodes.len()
                )));
            }
        }
    }

    let mut out = String::with_capacity(mesh.nodes.len() * 48 + mesh.elements.len() * 48 + 512);
    let _ = writeln!(out, "*HEADING");
    let _ = writeln!(
        out,
        "Calibr structural finite-element deck (units: mm, MPa, tonne, N)"
    );

    let _ = writeln!(out, "*NODE, NSET=NALL");
    for (idx, p) in mesh.nodes.iter().enumerate() {
        let _ = writeln!(out, "{}, {:.12}, {:.12}, {:.12}", idx + 1, p[0], p[1], p[2]);
    }

    let elem_type = match mesh.order {
        ElementOrder::Tet4 => "C3D4",
        ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => "C3D10",
    };
    let _ = writeln!(out, "*ELEMENT, TYPE={elem_type}, ELSET=EALL");
    for (ei, elem) in mesh.elements.iter().enumerate() {
        let _ = write!(out, "{}", ei + 1);
        for &ni in elem {
            let _ = write!(out, ", {}", ni + 1);
        }
        let _ = writeln!(out);
    }

    for (name, nodes) in &mesh.named_sets {
        let clean_name = sanitize_inp_set_name(name);
        let _ = writeln!(out, "*NSET, NSET={clean_name}");
        let ids: Vec<usize> = nodes.iter().copied().collect();
        for chunk in ids.chunks(12) {
            for (k, &ni) in chunk.iter().enumerate() {
                if k > 0 {
                    let _ = write!(out, ", ");
                }
                let _ = write!(out, "{}", ni + 1);
            }
            let _ = writeln!(out);
        }
    }

    let _ = writeln!(out, "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT1");
    let _ = writeln!(out, "*MATERIAL, NAME=MAT1");
    let _ = writeln!(out, "*ELASTIC");
    let _ = writeln!(
        out,
        "{:.12}, {:.12}",
        material.youngs_modulus_mpa, material.poisson_ratio
    );
    let _ = writeln!(out, "*DENSITY");
    let _ = writeln!(out, "{:.12e}", material.density_kg_m3 * 1e-12);
    let _ = writeln!(out, "*CONDUCTIVITY");
    let _ = writeln!(out, "{:.12}", material.thermal_conductivity_w_mk * 1e-3);

    let _ = writeln!(out, "*STEP");
    let _ = writeln!(out, "*STATIC");
    if !bcs.is_empty() {
        let _ = writeln!(out, "*BOUNDARY");
        let mut emitted: BTreeSet<(usize, usize)> = BTreeSet::new();
        for bc in bcs {
            for &ni in &bc.nodes {
                for d in 0..3 {
                    if bc.fix_xyz[d] && emitted.insert((ni, d)) {
                        let dof = d + 1;
                        let _ = writeln!(
                            out,
                            "{}, {}, {}, {:.12}",
                            ni + 1,
                            dof,
                            dof,
                            bc.prescribed_mm[d]
                        );
                    }
                }
            }
        }
    }
    let _ = writeln!(out, "*END STEP");
    Ok(out)
}

fn validate_export_mesh(mesh: &TetMesh) -> Result<(), SimError> {
    if mesh.nodes.is_empty() || mesh.elements.is_empty() {
        return Err(SimError::Export(
            "cannot export empty finite-element mesh".to_string(),
        ));
    }
    let expected = match mesh.order {
        ElementOrder::Tet4 => 4,
        ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => 10,
    };
    for (ei, elem) in mesh.elements.iter().enumerate() {
        if elem.len() != expected || elem.iter().any(|&ni| ni >= mesh.nodes.len()) {
            return Err(SimError::Export(format!(
                "element {ei} has invalid node count {} or out-of-range node index",
                elem.len()
            )));
        }
    }
    Ok(())
}

fn sanitize_inp_set_name(raw: &str) -> String {
    let clean: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if clean.is_empty() {
        "SET_UNNAMED".to_string()
    } else {
        clean
    }
}
