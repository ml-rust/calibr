//! Binary and ASCII STL triangle mesh import and export.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::IoError;
use crate::math::{
    canon_f32, canon_f64, cross3, fmt_f64, norm3, sanitize_token, sub3, triangle_face_normal,
};
use crate::model::IoMesh;

const QUANT_SCALE: f64 = 1e11;
const QUANT_LIMIT: f64 = 4e7;
const DEGEN_AREA_X2_TOL: f64 = 1e-24;
const MAX_STL_TRIANGLES: usize = 10_000_000;
const MAX_STL_VERTICES: usize = 10_000_000;

/// Result returned by [`import_stl_with_report`] including skipped-degenerate diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct StlImportReport {
    /// Welded, validated triangle mesh with degenerate triangles omitted.
    pub mesh: IoMesh,
    /// Number of degenerate (collapsed or zero-area) triangles skipped during import.
    pub skipped_degenerate_triangles: usize,
    /// Non-fatal diagnostic warnings emitted during STL import.
    pub warnings: Vec<String>,
}

/// STL encoding format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StlFormat {
    /// Little-endian IEEE-754 binary STL.
    Binary,
    /// Human-readable ASCII STL (`solid ... endsolid`).
    Ascii,
}

/// Exports `mesh` as a little-endian binary STL byte buffer.
pub fn export_stl_binary(mesh: &IoMesh) -> Result<Vec<u8>, IoError> {
    mesh.validate()?;
    let tri_count = u32::try_from(mesh.triangles.len()).map_err(|_| {
        IoError::InvalidInput(format!(
            "STL triangle count {} exceeds u32::MAX",
            mesh.triangles.len()
        ))
    })?;

    let total_len = mesh
        .triangles
        .len()
        .checked_mul(50)
        .and_then(|n| n.checked_add(84))
        .ok_or_else(|| IoError::InvalidInput("binary STL byte size overflows usize".to_string()))?;
    let mut out = Vec::with_capacity(total_len);

    // Never start a binary STL header with "solid" so naive readers never mistake it for ASCII.
    let mut header = [0u8; 80];
    let label = format!(
        "calibr-io binary stl: {}",
        sanitize_token(&mesh.name, "mesh")
    );
    for (dst, &src) in header.iter_mut().zip(label.as_bytes().iter()) {
        *dst = src;
    }
    out.extend_from_slice(&header);
    out.extend_from_slice(&tri_count.to_le_bytes());

    for &[ia, ib, ic] in &mesh.triangles {
        let pa = *mesh
            .positions
            .get(ia)
            .ok_or_else(|| IoError::InvalidInput("triangle vertex index out of range".into()))?;
        let pb = *mesh
            .positions
            .get(ib)
            .ok_or_else(|| IoError::InvalidInput("triangle vertex index out of range".into()))?;
        let pc = *mesh
            .positions
            .get(ic)
            .ok_or_else(|| IoError::InvalidInput("triangle vertex index out of range".into()))?;
        let n = triangle_face_normal(pa, pb, pc);
        write_f32_3(&mut out, n);
        write_f32_3(&mut out, pa);
        write_f32_3(&mut out, pb);
        write_f32_3(&mut out, pc);
        out.extend_from_slice(&0u16.to_le_bytes());
    }

    Ok(out)
}

/// Exports `mesh` as a deterministic ASCII STL string.
pub fn export_stl_ascii(mesh: &IoMesh) -> Result<String, IoError> {
    mesh.validate()?;
    let solid_name = sanitize_token(&mesh.name, "calibr_mesh");
    let mut out =
        String::with_capacity(64usize.saturating_add(mesh.triangles.len().saturating_mul(192)));
    out.push_str("solid ");
    out.push_str(&solid_name);
    out.push('\n');

    for &[ia, ib, ic] in &mesh.triangles {
        let pa = *mesh
            .positions
            .get(ia)
            .ok_or_else(|| IoError::InvalidInput("triangle vertex index out of range".into()))?;
        let pb = *mesh
            .positions
            .get(ib)
            .ok_or_else(|| IoError::InvalidInput("triangle vertex index out of range".into()))?;
        let pc = *mesh
            .positions
            .get(ic)
            .ok_or_else(|| IoError::InvalidInput("triangle vertex index out of range".into()))?;
        let n = triangle_face_normal(pa, pb, pc);

        out.push_str("  facet normal ");
        push_vec3_ascii(&mut out, n);
        out.push_str("\n    outer loop\n");
        for p in [pa, pb, pc] {
            out.push_str("      vertex ");
            push_vec3_ascii(&mut out, p);
            out.push('\n');
        }
        out.push_str("    endloop\n  endfacet\n");
    }

    out.push_str("endsolid ");
    out.push_str(&solid_name);
    out.push('\n');
    Ok(out)
}

/// Imports a binary or ASCII STL payload, disambiguating `"solid"` headers, welding shared
/// vertices, and skipping degenerate (collapsed or zero-area) triangles cleanly.
pub fn import_stl(bytes: &[u8]) -> Result<IoMesh, IoError> {
    import_stl_with_report(bytes).map(|report| report.mesh)
}

/// Imports a binary or ASCII STL payload and returns both the welded [`IoMesh`] and a
/// [`StlImportReport`] counting any skipped degenerate triangles and warnings.
pub fn import_stl_with_report(bytes: &[u8]) -> Result<StlImportReport, IoError> {
    if bytes.is_empty() {
        return Err(IoError::Parse {
            format: "STL".to_string(),
            message: "empty STL input".to_string(),
        });
    }

    if bytes.len() >= 84 {
        let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if let Some(expected_len) = tri_count.checked_mul(50).and_then(|n| n.checked_add(84))
            && expected_len == bytes.len()
        {
            return parse_binary_stl(bytes, tri_count);
        }
    }

    let trimmed = trim_ascii_start(bytes);
    if starts_with_solid_keyword(trimmed) {
        return parse_ascii_stl(bytes);
    }

    if bytes.len() >= 84 {
        let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        let remaining = bytes.len() - 84;
        if tri_count > MAX_STL_TRIANGLES
            || tri_count.saturating_mul(50) > remaining.saturating_add(4096)
        {
            check_binary_stl_bounds(tri_count, remaining)?;
        }
    }

    Err(IoError::Parse {
        format: "STL".to_string(),
        message: "truncated or malformed binary STL (length does not match 84 + 50 * count)"
            .to_string(),
    })
}

fn check_binary_stl_bounds(tri_count: usize, remaining_bytes: usize) -> Result<(), IoError> {
    if tri_count > MAX_STL_TRIANGLES {
        return Err(IoError::AllocationLimitExceeded {
            context: "binary STL triangle count".to_string(),
            requested: tri_count,
            limit: MAX_STL_TRIANGLES,
        });
    }
    if tri_count.saturating_mul(50) > remaining_bytes {
        return Err(IoError::AllocationLimitExceeded {
            context: "binary STL triangle count exceeds payload size".to_string(),
            requested: tri_count,
            limit: remaining_bytes / 50,
        });
    }
    Ok(())
}

fn parse_binary_stl(bytes: &[u8], tri_count: usize) -> Result<StlImportReport, IoError> {
    check_binary_stl_bounds(tri_count, bytes.len().saturating_sub(84))?;
    let header_slice = bytes.get(0..80).ok_or_else(|| IoError::Parse {
        format: "STL".to_string(),
        message: "truncated binary STL header".to_string(),
    })?;
    let name_bytes = match header_slice.iter().position(|&b| b == 0) {
        Some(nul) => &header_slice[..nul],
        None => header_slice,
    };
    let name = std::str::from_utf8(name_bytes)
        .ok()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("stl_mesh")
        .to_string();

    let mut builder = WeldedMeshBuilder::new(name);
    let mut offset = 84usize;
    for t_idx in 0..tri_count {
        let rec = bytes
            .get(offset..offset + 50)
            .ok_or_else(|| IoError::Parse {
                format: "STL".to_string(),
                message: format!("truncated binary STL facet at index {t_idx}"),
            })?;
        // Validate facet normal floats are finite when present.
        let _normal = read_f32_3(&rec[0..12], "normal", t_idx)?;
        let p0 = read_f32_3(&rec[12..24], "vertex 0", t_idx)?;
        let p1 = read_f32_3(&rec[24..36], "vertex 1", t_idx)?;
        let p2 = read_f32_3(&rec[36..48], "vertex 2", t_idx)?;
        builder.push_triangle(p0, p1, p2)?;
        offset += 50;
    }

    builder.finish()
}

fn parse_ascii_stl(bytes: &[u8]) -> Result<StlImportReport, IoError> {
    let text = std::str::from_utf8(bytes).map_err(|e| IoError::Parse {
        format: "STL".to_string(),
        message: format!("ASCII STL is not valid UTF-8: {e}"),
    })?;

    let mut lines = text.lines().enumerate();
    let mut solid_name = "stl_mesh".to_string();
    let mut found_solid = false;
    for (_, raw) in lines.by_ref() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = strip_keyword_ci(line, "solid") {
            let trimmed_name = rest.trim();
            if !trimmed_name.is_empty() {
                solid_name = trimmed_name.to_string();
            }
            found_solid = true;
            break;
        }
        return Err(IoError::Parse {
            format: "STL".to_string(),
            message: format!("expected 'solid' header, got '{line}'"),
        });
    }
    if !found_solid {
        return Err(IoError::Parse {
            format: "STL".to_string(),
            message: "missing 'solid' header in ASCII STL".to_string(),
        });
    }

    let mut builder = WeldedMeshBuilder::new(solid_name);
    let mut found_endsolid = false;
    let mut facet_count: usize = 0;

    while let Some((line_idx, raw)) = lines.next() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if strip_keyword_ci(line, "endsolid").is_some() {
            found_endsolid = true;
            break;
        }
        let Some(normal_rest) = strip_keyword_ci(line, "facet") else {
            return Err(IoError::Parse {
                format: "STL".to_string(),
                message: format!(
                    "line {}: expected 'facet normal' or 'endsolid', got '{line}'",
                    line_idx + 1
                ),
            });
        };
        let Some(normal_coords) = strip_keyword_ci(normal_rest.trim_start(), "normal") else {
            return Err(IoError::Parse {
                format: "STL".to_string(),
                message: format!("line {}: expected 'normal' after 'facet'", line_idx + 1),
            });
        };
        let _n = parse_vec3_str(normal_coords, line_idx + 1)?;

        facet_count = facet_count.saturating_add(1);
        if facet_count > MAX_STL_TRIANGLES {
            return Err(IoError::AllocationLimitExceeded {
                context: "ASCII STL triangle count".to_string(),
                requested: facet_count,
                limit: MAX_STL_TRIANGLES,
            });
        }

        expect_keyword_line(&mut lines, "outer", Some("loop"), line_idx + 1)?;
        let v0 = expect_vertex_line(&mut lines, line_idx + 1)?;
        let v1 = expect_vertex_line(&mut lines, line_idx + 1)?;
        let v2 = expect_vertex_line(&mut lines, line_idx + 1)?;
        expect_keyword_line(&mut lines, "endloop", None, line_idx + 1)?;
        expect_keyword_line(&mut lines, "endfacet", None, line_idx + 1)?;
        builder.push_triangle(v0, v1, v2)?;
    }

    if !found_endsolid {
        return Err(IoError::Parse {
            format: "STL".to_string(),
            message: "truncated ASCII STL: missing 'endsolid'".to_string(),
        });
    }

    for (line_idx, raw) in lines {
        if !raw.trim().is_empty() {
            return Err(IoError::Parse {
                format: "STL".to_string(),
                message: format!(
                    "line {}: unexpected trailing data after 'endsolid'",
                    line_idx + 1
                ),
            });
        }
    }

    builder.finish()
}

struct WeldedMeshBuilder {
    name: String,
    positions: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
    vertex_map: BTreeMap<[(u8, u64); 3], usize>,
    skipped_degenerate: usize,
}

impl WeldedMeshBuilder {
    fn new(name: String) -> Self {
        Self {
            name,
            positions: Vec::new(),
            triangles: Vec::new(),
            vertex_map: BTreeMap::new(),
            skipped_degenerate: 0,
        }
    }

    fn intern(&mut self, p: [f64; 3]) -> Result<usize, IoError> {
        let key = quantized_bit_key(p);
        if let Some(&idx) = self.vertex_map.get(&key) {
            return Ok(idx);
        }
        if self.positions.len() >= MAX_STL_VERTICES {
            return Err(IoError::AllocationLimitExceeded {
                context: "STL vertex count".to_string(),
                requested: self.positions.len().saturating_add(1),
                limit: MAX_STL_VERTICES,
            });
        }
        let idx = self.positions.len();
        self.positions
            .push([canon_f64(p[0]), canon_f64(p[1]), canon_f64(p[2])]);
        self.vertex_map.insert(key, idx);
        Ok(idx)
    }

    fn push_triangle(&mut self, p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]) -> Result<(), IoError> {
        let k0 = quantized_bit_key(p0);
        let k1 = quantized_bit_key(p1);
        let k2 = quantized_bit_key(p2);
        let area_x2 = norm3(cross3(sub3(p1, p0), sub3(p2, p0)));
        if k0 == k1 || k1 == k2 || k2 == k0 || !area_x2.is_finite() || area_x2 <= DEGEN_AREA_X2_TOL
        {
            self.skipped_degenerate += 1;
            return Ok(());
        }
        if self.triangles.len() >= MAX_STL_TRIANGLES {
            return Err(IoError::AllocationLimitExceeded {
                context: "STL triangle count".to_string(),
                requested: self.triangles.len().saturating_add(1),
                limit: MAX_STL_TRIANGLES,
            });
        }
        let i0 = self.intern(p0)?;
        let i1 = self.intern(p1)?;
        let i2 = self.intern(p2)?;
        self.triangles.push([i0, i1, i2]);
        Ok(())
    }

    fn finish(self) -> Result<StlImportReport, IoError> {
        let mut warnings = Vec::new();
        if self.skipped_degenerate > 0 {
            warnings.push(format!(
                "skipped {} degenerate triangle(s) in STL '{}'",
                self.skipped_degenerate, self.name
            ));
        }
        let mesh = IoMesh {
            name: self.name,
            positions: self.positions,
            normals: None,
            triangles: self.triangles,
            triangle_faces: Vec::new(),
            color: None,
            uvs: Vec::new(),
            material: None,
            foreign_metadata: None,
        };
        mesh.validate()?;
        Ok(StlImportReport {
            mesh,
            skipped_degenerate_triangles: self.skipped_degenerate,
            warnings,
        })
    }
}

fn quantized_bit_key(p: [f64; 3]) -> [(u8, u64); 3] {
    p.map(|v| {
        let c = canon_f64(v);
        if c.abs() <= QUANT_LIMIT {
            let q = (c * QUANT_SCALE).round() as i64;
            let q_norm = if q == 0 { 0i64 } else { q };
            (0u8, q_norm as u64)
        } else {
            (1u8, c.to_bits())
        }
    })
}

fn write_f32_3(out: &mut Vec<u8>, v: [f64; 3]) {
    for coord in v {
        let f = canon_f32(coord as f32);
        out.extend_from_slice(&f.to_le_bytes());
    }
}

fn read_f32_3(slice: &[u8], label: &str, tri_idx: usize) -> Result<[f64; 3], IoError> {
    if slice.len() < 12 {
        return Err(IoError::Parse {
            format: "STL".to_string(),
            message: format!("truncated binary STL {label} at facet {tri_idx}"),
        });
    }
    let x = f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as f64;
    let y = f32::from_le_bytes([slice[4], slice[5], slice[6], slice[7]]) as f64;
    let z = f32::from_le_bytes([slice[8], slice[9], slice[10], slice[11]]) as f64;
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return Err(IoError::Parse {
            format: "STL".to_string(),
            message: format!("non-finite {label} coordinates in binary STL facet {tri_idx}"),
        });
    }
    Ok([canon_f64(x), canon_f64(y), canon_f64(z)])
}

fn push_vec3_ascii(out: &mut String, v: [f64; 3]) {
    out.push_str(&fmt_f64(v[0]));
    out.push(' ');
    out.push_str(&fmt_f64(v[1]));
    out.push(' ');
    out.push_str(&fmt_f64(v[2]));
}

fn trim_ascii_start(mut bytes: &[u8]) -> &[u8] {
    while let Some(&first) = bytes.first() {
        if first.is_ascii_whitespace() {
            bytes = &bytes[1..];
        } else {
            break;
        }
    }
    bytes
}

fn starts_with_solid_keyword(trimmed: &[u8]) -> bool {
    if trimmed.len() < 5 {
        return false;
    }
    trimmed[..5].eq_ignore_ascii_case(b"solid")
        && (trimmed.len() == 5 || trimmed[5].is_ascii_whitespace())
}

fn strip_keyword_ci<'a>(line: &'a str, kw: &str) -> Option<&'a str> {
    let bytes = line.as_bytes();
    let kw_bytes = kw.as_bytes();
    if bytes.len() < kw_bytes.len() || !bytes[..kw_bytes.len()].eq_ignore_ascii_case(kw_bytes) {
        return None;
    }
    if bytes.len() == kw_bytes.len() || bytes[kw_bytes.len()].is_ascii_whitespace() {
        Some(&line[kw_bytes.len()..])
    } else {
        None
    }
}

fn next_non_empty_line<'a, I>(
    lines: &mut I,
    context_line: usize,
    expected: &str,
) -> Result<(usize, &'a str), IoError>
where
    I: Iterator<Item = (usize, &'a str)>,
{
    for (idx, raw) in lines {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return Ok((idx + 1, trimmed));
        }
    }
    Err(IoError::Parse {
        format: "STL".to_string(),
        message: format!("truncated ASCII STL near line {context_line}: expected '{expected}'"),
    })
}

fn expect_keyword_line<'a, I>(
    lines: &mut I,
    first_kw: &str,
    second_kw: Option<&str>,
    context_line: usize,
) -> Result<(), IoError>
where
    I: Iterator<Item = (usize, &'a str)>,
{
    let (ln, line) = next_non_empty_line(lines, context_line, first_kw)?;
    let rest = strip_keyword_ci(line, first_kw).ok_or_else(|| IoError::Parse {
        format: "STL".to_string(),
        message: format!("line {ln}: expected '{first_kw}', got '{line}'"),
    })?;
    if let Some(kw2) = second_kw {
        let trailing = strip_keyword_ci(rest.trim_start(), kw2).ok_or_else(|| IoError::Parse {
            format: "STL".to_string(),
            message: format!("line {ln}: expected '{first_kw} {kw2}', got '{line}'"),
        })?;
        if !trailing.trim().is_empty() {
            return Err(IoError::Parse {
                format: "STL".to_string(),
                message: format!("line {ln}: unexpected trailing tokens on '{first_kw} {kw2}'"),
            });
        }
    } else if !rest.trim().is_empty() {
        return Err(IoError::Parse {
            format: "STL".to_string(),
            message: format!("line {ln}: unexpected trailing tokens after '{first_kw}'"),
        });
    }
    Ok(())
}

fn expect_vertex_line<'a, I>(lines: &mut I, context_line: usize) -> Result<[f64; 3], IoError>
where
    I: Iterator<Item = (usize, &'a str)>,
{
    let (ln, line) = next_non_empty_line(lines, context_line, "vertex")?;
    let coords = strip_keyword_ci(line, "vertex").ok_or_else(|| IoError::Parse {
        format: "STL".to_string(),
        message: format!("line {ln}: expected 'vertex', got '{line}'"),
    })?;
    parse_vec3_str(coords, ln)
}

fn parse_vec3_str(coords: &str, line_num: usize) -> Result<[f64; 3], IoError> {
    let mut iter = coords.split_whitespace();
    let sx = iter.next().ok_or_else(|| IoError::Parse {
        format: "STL".to_string(),
        message: format!("line {line_num}: expected 3 coordinates"),
    })?;
    let sy = iter.next().ok_or_else(|| IoError::Parse {
        format: "STL".to_string(),
        message: format!("line {line_num}: expected 3 coordinates"),
    })?;
    let sz = iter.next().ok_or_else(|| IoError::Parse {
        format: "STL".to_string(),
        message: format!("line {line_num}: expected 3 coordinates"),
    })?;
    if iter.next().is_some() {
        return Err(IoError::Parse {
            format: "STL".to_string(),
            message: format!("line {line_num}: unexpected extra coordinate tokens"),
        });
    }
    let x: f64 = sx.parse().map_err(|_| IoError::Parse {
        format: "STL".to_string(),
        message: format!("line {line_num}: invalid float '{sx}'"),
    })?;
    let y: f64 = sy.parse().map_err(|_| IoError::Parse {
        format: "STL".to_string(),
        message: format!("line {line_num}: invalid float '{sy}'"),
    })?;
    let z: f64 = sz.parse().map_err(|_| IoError::Parse {
        format: "STL".to_string(),
        message: format!("line {line_num}: invalid float '{sz}'"),
    })?;
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return Err(IoError::Parse {
            format: "STL".to_string(),
            message: format!("line {line_num}: non-finite float coordinates"),
        });
    }
    Ok([canon_f64(x), canon_f64(y), canon_f64(z)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn import_stl_skips_degenerate_triangles_with_report_warning()
    -> Result<(), Box<dyn std::error::Error>> {
        // ASCII STL containing 1 valid triangle, 1 collapsed triangle (v0 == v1), and 1 collinear zero-area triangle.
        let ascii = concat!(
            "solid tolerant_test\n",
            "  facet normal 0 0 1\n",
            "    outer loop\n",
            "      vertex 0 0 0\n",
            "      vertex 10 0 0\n",
            "      vertex 0 10 0\n",
            "    endloop\n",
            "  endfacet\n",
            "  facet normal 0 0 1\n",
            "    outer loop\n",
            "      vertex 1 1 0\n",
            "      vertex 1 1 0\n",
            "      vertex 5 5 0\n",
            "    endloop\n",
            "  endfacet\n",
            "  facet normal 0 0 1\n",
            "    outer loop\n",
            "      vertex 0 0 0\n",
            "      vertex 5 0 0\n",
            "      vertex 10 0 0\n",
            "    endloop\n",
            "  endfacet\n",
            "endsolid tolerant_test\n",
        );
        let mesh = import_stl(ascii.as_bytes())?;
        assert_eq!(mesh.triangles.len(), 1);
        assert_eq!(mesh.positions.len(), 3);

        let report = import_stl_with_report(ascii.as_bytes())?;
        assert_eq!(report.mesh.triangles.len(), 1);
        assert_eq!(report.skipped_degenerate_triangles, 2);
        assert_eq!(report.warnings.len(), 1);
        assert!(report.warnings[0].contains("2 degenerate triangle(s)"));

        // Binary STL with 1 valid + 1 collapsed triangle.
        let mut bin = vec![0u8; 80];
        bin[..10].copy_from_slice(b"bin_degen\0");
        bin.extend_from_slice(&2u32.to_le_bytes());
        // Valid facet
        write_f32_3(&mut bin, [0.0, 0.0, 1.0]);
        write_f32_3(&mut bin, [0.0, 0.0, 0.0]);
        write_f32_3(&mut bin, [4.0, 0.0, 0.0]);
        write_f32_3(&mut bin, [0.0, 4.0, 0.0]);
        bin.extend_from_slice(&0u16.to_le_bytes());
        // Degenerate facet
        write_f32_3(&mut bin, [0.0, 0.0, 1.0]);
        write_f32_3(&mut bin, [2.0, 2.0, 0.0]);
        write_f32_3(&mut bin, [2.0, 2.0, 0.0]);
        write_f32_3(&mut bin, [3.0, 3.0, 0.0]);
        bin.extend_from_slice(&0u16.to_le_bytes());

        let bin_report = import_stl_with_report(&bin)?;
        assert_eq!(bin_report.mesh.triangles.len(), 1);
        assert_eq!(bin_report.skipped_degenerate_triangles, 1);
        assert_eq!(bin_report.warnings.len(), 1);
        Ok(())
    }

    #[test]
    fn stl_rejects_oversized_binary_triangle_count() {
        let mut buf = vec![0u8; 84];
        buf[..8].copy_from_slice(b"oom_test");
        buf[80..84].copy_from_slice(&9_000_000u32.to_le_bytes());

        let err = import_stl(&buf);
        assert!(matches!(err, Err(IoError::AllocationLimitExceeded { .. })));
    }
}
