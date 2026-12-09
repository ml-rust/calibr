//! Wavefront OBJ multi-object triangle mesh import and export.

use std::collections::BTreeMap;

use crate::error::IoError;
use crate::math::{
    canon_f64, compute_smooth_vertex_normals, fmt_f64, normalize_or_default, sanitize_token,
};
use crate::model::IoMesh;

/// Exports `meshes` into a deterministic Wavefront OBJ string with `o`/`g` groups and `f v//vn` faces.
pub fn export_obj(meshes: &[IoMesh]) -> Result<String, IoError> {
    for mesh in meshes {
        mesh.validate()?;
    }

    let mut out = String::from("# calibr-io Wavefront OBJ\n");
    let mut v_offset = 1usize;
    let mut vn_offset = 1usize;

    for (mesh_idx, mesh) in meshes.iter().enumerate() {
        let fallback = format!("object_{}", mesh_idx + 1);
        let group_name = sanitize_token(&mesh.name, &fallback);
        out.push_str("o ");
        out.push_str(&group_name);
        out.push_str("\ng ");
        out.push_str(&group_name);
        out.push('\n');

        for &p in &mesh.positions {
            out.push_str("v ");
            out.push_str(&fmt_f64(p[0]));
            out.push(' ');
            out.push_str(&fmt_f64(p[1]));
            out.push(' ');
            out.push_str(&fmt_f64(p[2]));
            out.push('\n');
        }

        let computed_normals;
        let normals: &[[f64; 3]] = match &mesh.normals {
            Some(n) => n,
            None => {
                computed_normals = compute_smooth_vertex_normals(&mesh.positions, &mesh.triangles);
                &computed_normals
            }
        };

        for &n in normals {
            let unit = normalize_or_default(n, [0.0, 0.0, 1.0]);
            out.push_str("vn ");
            out.push_str(&fmt_f64(unit[0]));
            out.push(' ');
            out.push_str(&fmt_f64(unit[1]));
            out.push(' ');
            out.push_str(&fmt_f64(unit[2]));
            out.push('\n');
        }

        for &[a, b, c] in &mesh.triangles {
            let va = v_offset + a;
            let vb = v_offset + b;
            let vc = v_offset + c;
            let na = vn_offset + a;
            let nb = vn_offset + b;
            let nc = vn_offset + c;
            out.push_str(&format!("f {va}//{na} {vb}//{nb} {vc}//{nc}\n"));
        }

        v_offset = v_offset
            .checked_add(mesh.positions.len())
            .ok_or_else(|| IoError::InvalidInput("OBJ vertex count overflow".to_string()))?;
        vn_offset = vn_offset
            .checked_add(normals.len())
            .ok_or_else(|| IoError::InvalidInput("OBJ normal count overflow".to_string()))?;
    }

    Ok(out)
}

struct ObjGroup {
    name: String,
    tris: Vec<[(usize, Option<usize>); 3]>,
}

/// Imports a Wavefront OBJ string into one or more [`IoMesh`] groups.
///
/// Supports `v`, `vn`, `o`, `g`, `f v`, `f v/vt`, `f v//vn`, `f v/vt/vn`, negative relative
/// indices, and fan triangulation of planar n-gon faces.
pub fn import_obj(input: &str) -> Result<Vec<IoMesh>, IoError> {
    let mut global_v: Vec<[f64; 3]> = Vec::new();
    let mut global_vn: Vec<[f64; 3]> = Vec::new();

    let mut groups: Vec<ObjGroup> = Vec::new();
    let mut current_name: Option<String> = None;
    let mut current_tris: Vec<[(usize, Option<usize>); 3]> = Vec::new();

    let logical_lines = join_obj_continuations(input);
    for (line_num, raw) in logical_lines {
        let no_comment = match raw.find('#') {
            Some(pos) => &raw[..pos],
            None => raw.as_str(),
        };
        let line = no_comment.trim();
        if line.is_empty() {
            continue;
        }

        let mut parts = line.split_whitespace();
        let Some(cmd) = parts.next() else {
            continue;
        };

        match cmd {
            "v" => {
                let p = parse_obj_vec3(parts, line_num, "vertex")?;
                global_v.push(p);
            }
            "vn" => {
                let n = parse_obj_vec3(parts, line_num, "normal")?;
                global_vn.push(normalize_or_default(n, [0.0, 0.0, 1.0]));
            }
            "vt" | "mtllib" | "usemtl" | "s" | "l" | "p" | "vp" => {}
            "o" | "g" => {
                let rest = line[cmd.len()..].trim();
                let next_name = if rest.is_empty() {
                    format!("object_{}", groups.len() + 1)
                } else {
                    rest.to_string()
                };
                if !current_tris.is_empty() {
                    let grp_name = current_name
                        .take()
                        .unwrap_or_else(|| format!("object_{}", groups.len() + 1));
                    groups.push(ObjGroup {
                        name: grp_name,
                        tris: std::mem::take(&mut current_tris),
                    });
                }
                current_name = Some(next_name);
            }
            "f" => {
                let mut corners: Vec<(usize, Option<usize>)> = Vec::new();
                for token in parts {
                    corners.push(parse_face_vertex(
                        token,
                        global_v.len(),
                        global_vn.len(),
                        line_num,
                    )?);
                }
                if corners.len() < 3 {
                    return Err(IoError::Parse {
                        format: "OBJ".to_string(),
                        message: format!(
                            "line {line_num}: face requires at least 3 vertices, got {}",
                            corners.len()
                        ),
                    });
                }
                for k in 1..corners.len() - 1 {
                    current_tris.push([corners[0], corners[k], corners[k + 1]]);
                }
            }
            _ => {}
        }
    }

    if !current_tris.is_empty() {
        let grp_name = current_name.unwrap_or_else(|| format!("object_{}", groups.len() + 1));
        groups.push(ObjGroup {
            name: grp_name,
            tris: current_tris,
        });
    }

    let mut out = Vec::with_capacity(groups.len());
    for grp in groups {
        out.push(build_obj_group(grp.name, &grp.tris, &global_v, &global_vn)?);
    }
    Ok(out)
}

fn join_obj_continuations(input: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut acc = String::new();
    let mut start_line = 1usize;

    for (idx, raw_line) in input.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed_end = raw_line.trim_end();
        if acc.is_empty() {
            start_line = line_no;
        } else {
            acc.push(' ');
        }
        if let Some(without_slash) = trimmed_end.strip_suffix('\\') {
            acc.push_str(without_slash);
        } else {
            acc.push_str(trimmed_end);
            out.push((start_line, std::mem::take(&mut acc)));
        }
    }
    if !acc.is_empty() {
        out.push((start_line, acc));
    }
    out
}

fn parse_obj_vec3<'a, I>(mut parts: I, line_num: usize, label: &str) -> Result<[f64; 3], IoError>
where
    I: Iterator<Item = &'a str>,
{
    let sx = parts.next().ok_or_else(|| IoError::Parse {
        format: "OBJ".to_string(),
        message: format!("line {line_num}: missing {label} x coordinate"),
    })?;
    let sy = parts.next().ok_or_else(|| IoError::Parse {
        format: "OBJ".to_string(),
        message: format!("line {line_num}: missing {label} y coordinate"),
    })?;
    let sz = parts.next().ok_or_else(|| IoError::Parse {
        format: "OBJ".to_string(),
        message: format!("line {line_num}: missing {label} z coordinate"),
    })?;

    let x: f64 = sx.parse().map_err(|_| IoError::Parse {
        format: "OBJ".to_string(),
        message: format!("line {line_num}: invalid {label} float '{sx}'"),
    })?;
    let y: f64 = sy.parse().map_err(|_| IoError::Parse {
        format: "OBJ".to_string(),
        message: format!("line {line_num}: invalid {label} float '{sy}'"),
    })?;
    let z: f64 = sz.parse().map_err(|_| IoError::Parse {
        format: "OBJ".to_string(),
        message: format!("line {line_num}: invalid {label} float '{sz}'"),
    })?;

    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return Err(IoError::Parse {
            format: "OBJ".to_string(),
            message: format!("line {line_num}: non-finite {label} coordinates"),
        });
    }
    Ok([canon_f64(x), canon_f64(y), canon_f64(z)])
}

fn parse_face_vertex(
    token: &str,
    v_len: usize,
    vn_len: usize,
    line_num: usize,
) -> Result<(usize, Option<usize>), IoError> {
    let mut segs = token.split('/');
    let v_str = segs.next().ok_or_else(|| IoError::Parse {
        format: "OBJ".to_string(),
        message: format!("line {line_num}: empty face vertex token"),
    })?;
    let _vt_str = segs.next();
    let vn_str = segs.next();
    if segs.next().is_some() {
        return Err(IoError::Parse {
            format: "OBJ".to_string(),
            message: format!("line {line_num}: invalid face vertex syntax '{token}'"),
        });
    }

    let v_idx = resolve_obj_index(v_str, v_len, line_num, "vertex")?;
    let vn_idx = match vn_str {
        Some("") => {
            return Err(IoError::Parse {
                format: "OBJ".to_string(),
                message: format!("line {line_num}: empty normal index in '{token}'"),
            });
        }
        Some(s) => Some(resolve_obj_index(s, vn_len, line_num, "normal")?),
        None => None,
    };
    Ok((v_idx, vn_idx))
}

fn resolve_obj_index(
    raw: &str,
    pool_len: usize,
    line_num: usize,
    kind: &str,
) -> Result<usize, IoError> {
    let idx: isize = raw.parse().map_err(|_| IoError::Parse {
        format: "OBJ".to_string(),
        message: format!("line {line_num}: invalid {kind} index '{raw}'"),
    })?;
    if idx == 0 {
        return Err(IoError::Parse {
            format: "OBJ".to_string(),
            message: format!("line {line_num}: OBJ {kind} index cannot be 0"),
        });
    }
    let resolved = if idx > 0 {
        (idx - 1) as usize
    } else {
        let len_i = isize::try_from(pool_len).map_err(|_| IoError::Parse {
            format: "OBJ".to_string(),
            message: format!("line {line_num}: OBJ {kind} pool overflows isize"),
        })?;
        let signed = len_i + idx;
        if signed < 0 {
            return Err(IoError::Parse {
                format: "OBJ".to_string(),
                message: format!(
                    "line {line_num}: relative OBJ {kind} index {idx} out of bounds for pool size {pool_len}"
                ),
            });
        }
        signed as usize
    };
    if resolved >= pool_len {
        return Err(IoError::Parse {
            format: "OBJ".to_string(),
            message: format!(
                "line {line_num}: OBJ {kind} index {idx} out of bounds for pool size {pool_len}"
            ),
        });
    }
    Ok(resolved)
}

fn build_obj_group(
    name: String,
    raw_tris: &[[(usize, Option<usize>); 3]],
    global_v: &[[f64; 3]],
    global_vn: &[[f64; 3]],
) -> Result<IoMesh, IoError> {
    let has_any_normal = raw_tris
        .iter()
        .flat_map(|t| t.iter())
        .any(|(_, vn)| vn.is_some());
    let has_all_normals = raw_tris
        .iter()
        .flat_map(|t| t.iter())
        .all(|(_, vn)| vn.is_some());

    let mut remap: BTreeMap<(usize, Option<usize>), usize> = BTreeMap::new();
    let mut positions: Vec<[f64; 3]> = Vec::new();
    let mut normals: Vec<[f64; 3]> = Vec::new();
    let mut triangles: Vec<[usize; 3]> = Vec::with_capacity(raw_tris.len());

    for &tri in raw_tris {
        let mut out_tri = [0usize; 3];
        for (corner_idx, &(vi, vni)) in tri.iter().enumerate() {
            let key = if has_all_normals {
                (vi, vni)
            } else {
                (vi, None)
            };
            let local_idx = if let Some(&existing) = remap.get(&key) {
                existing
            } else {
                let pos = *global_v.get(vi).ok_or_else(|| IoError::Parse {
                    format: "OBJ".to_string(),
                    message: "vertex index out of range".to_string(),
                })?;
                let next_idx = positions.len();
                positions.push(pos);
                if has_any_normal {
                    let n = vni
                        .and_then(|ni| global_vn.get(ni).copied())
                        .unwrap_or([0.0, 0.0, 1.0]);
                    normals.push(n);
                }
                remap.insert(key, next_idx);
                next_idx
            };
            out_tri[corner_idx] = local_idx;
        }
        if out_tri[0] == out_tri[1] || out_tri[1] == out_tri[2] || out_tri[2] == out_tri[0] {
            return Err(IoError::Parse {
                format: "OBJ".to_string(),
                message: format!("degenerate triangle in OBJ group '{name}'"),
            });
        }
        triangles.push(out_tri);
    }

    let final_normals = if has_all_normals {
        Some(normals)
    } else if has_any_normal {
        Some(compute_smooth_vertex_normals(&positions, &triangles))
    } else {
        None
    };

    let mesh = IoMesh {
        name,
        positions,
        normals: final_normals,
        triangles,
        triangle_faces: Vec::new(),
        color: None,
        uvs: Vec::new(),
        material: None,
        foreign_metadata: None,
    };
    mesh.validate()?;
    Ok(mesh)
}
