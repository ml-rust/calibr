//! Pure-Rust OpenNURBS `.3dm` (v5–v8) binary chunk importer and minimal exporter.

use std::collections::BTreeMap;

use cadr::brep::TessellatedMesh;
use cadr::nurbs::{NurbsCurve, NurbsSurface};
use serde::{Deserialize, Serialize};

use crate::error::IoError;
use crate::math::{canon_f64, triangle_face_normal};

const MAGIC_PREFIX: &[u8; 23] = b"3D Geometry File Format";
const HEADER_LEN: usize = 32;
const CHUNK_HEADER_LEN: usize = 12;

/// Short-chunk flag bit in OpenNURBS TCODE headers (payload is stored inline in the 8-byte value).
const TCODE_SHORT: u32 = 0x8000_0000;
const TCODE_ENDOFTABLE: u32 = 0xFFFF_FFFF;
const TCODE_ENDOFFILE: u32 = 0x0000_7FFF;

const TCODE_PROPERTIES_TABLE: u32 = 0x0000_7000;
const TCODE_PROPERTIES_OPENNURBS_VERSION: u32 = 0x8001_7024;

const TCODE_LAYER_TABLE: u32 = 0x0000_7200;
const TCODE_LAYER_RECORD: u32 = 0x0001_7200;

const TCODE_OBJECT_TABLE: u32 = 0x0000_7500;
const TCODE_OBJECT_RECORD: u32 = 0x0001_7500;

const TCODE_OPENNURBS_CLASS: u32 = 0x0002_0000;
const TCODE_OPENNURBS_CLASS_UUID: u32 = 0x0002_0001;
const TCODE_OPENNURBS_CLASS_DATA: u32 = 0x0002_0002;
const TCODE_OPENNURBS_CLASS_END: u32 = 0x8002_0003;

/// OpenNURBS class UUID for `ON_NurbsCurve` (`4ED7D4DD-E947-11d3-BFE5-0010830122F0`).
const UUID_ON_NURBS_CURVE: [u8; 16] = [
    0xDD, 0xD4, 0xD7, 0x4E, 0x47, 0xE9, 0xD3, 0x11, 0xBF, 0xE5, 0x00, 0x10, 0x83, 0x01, 0x22, 0xF0,
];

/// OpenNURBS class UUID for `ON_NurbsSurface` (`4ED7D4DE-E947-11d3-BFE5-0010830122F0`).
const UUID_ON_NURBS_SURFACE: [u8; 16] = [
    0xDE, 0xD4, 0xD7, 0x4E, 0x47, 0xE9, 0xD3, 0x11, 0xBF, 0xE5, 0x00, 0x10, 0x83, 0x01, 0x22, 0xF0,
];

/// OpenNURBS class UUID for `ON_Mesh` (`4ED7D4DC-E947-11d3-BFE5-0010830122F0`).
const UUID_ON_MESH: [u8; 16] = [
    0xDC, 0xD4, 0xD7, 0x4E, 0x47, 0xE9, 0xD3, 0x11, 0xBF, 0xE5, 0x00, 0x10, 0x83, 0x01, 0x22, 0xF0,
];

/// OpenNURBS class UUID for `ON_Layer` (`82545724-E978-11d3-BFE5-0010830122F0`).
const UUID_ON_LAYER: [u8; 16] = [
    0x24, 0x57, 0x54, 0x82, 0x78, 0xE9, 0xD3, 0x11, 0xBF, 0xE5, 0x00, 0x10, 0x83, 0x01, 0x22, 0xF0,
];

const MAX_3DM_ITEMS: usize = 10_000_000;
const MAX_3DM_TOTAL_ITEMS: usize = 10_000_000;

/// Layer definition extracted from an OpenNURBS `.3dm` `TCODE_LAYER_TABLE`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreeDmLayer {
    /// Zero-based layer index in the document table.
    pub index: i32,
    /// Human-readable layer name.
    pub name: String,
    /// Display color `[r, g, b, a]` in `0..=255`.
    pub color_rgba: [u8; 4],
    /// Whether the layer is visible.
    pub visible: bool,
    /// Whether the layer is locked.
    pub locked: bool,
}

/// Parsed OpenNURBS `.3dm` (v5–v8) document containing layers, NURBS geometry, and meshes.
#[derive(Debug, Clone, PartialEq)]
pub struct ThreeDmDocument {
    /// OpenNURBS archive version (`50`, `60`, `70`, or `80`).
    pub version: u32,
    /// Extracted layer records in table order.
    pub layers: Vec<ThreeDmLayer>,
    /// Imported 3D NURBS curves (`ON_NurbsCurve`).
    pub curves: Vec<NurbsCurve>,
    /// Imported 3D NURBS surfaces (`ON_NurbsSurface`).
    pub surfaces: Vec<NurbsSurface>,
    /// Imported triangle meshes (`ON_Mesh`).
    pub meshes: Vec<TessellatedMesh>,
    /// Non-fatal import diagnostics (such as skipped unknown chunks or object classes).
    pub warnings: Vec<String>,
}

/// Imports an OpenNURBS `.3dm` (v5–v8) binary archive from raw bytes.
pub fn import_3dm_bytes(bytes: &[u8]) -> Result<ThreeDmDocument, IoError> {
    if bytes.len() < HEADER_LEN {
        return Err(parse_err(
            "truncated .3dm file header (< 32 bytes)".to_string(),
        ));
    }
    if &bytes[..23] != MAGIC_PREFIX || (bytes[23] != b' ' && bytes[23] != 0) {
        return Err(parse_err(
            "invalid .3dm magic header (expected '3D Geometry File Format ')".to_string(),
        ));
    }

    let version_str = std::str::from_utf8(&bytes[24..32])
        .map_err(|e| parse_err(format!("invalid UTF-8 in .3dm version field: {e}")))?
        .trim_matches(|c: char| c.is_ascii_whitespace() || c == '\0');
    let version = version_str
        .parse::<u32>()
        .map_err(|_| parse_err(format!("invalid .3dm version number '{version_str}'")))?;
    if !matches!(version, 50 | 60 | 70 | 80) {
        return Err(IoError::UnsupportedFormat(format!(
            "unsupported .3dm version {version} (expected 50, 60, 70, or 80)"
        )));
    }

    let mut doc = ThreeDmDocument {
        version,
        layers: Vec::new(),
        curves: Vec::new(),
        surfaces: Vec::new(),
        meshes: Vec::new(),
        warnings: Vec::new(),
    };

    let mut cur = HEADER_LEN;
    let mut total_items = 0usize;
    while cur < bytes.len() {
        let chunk = read_chunk(bytes, &mut cur)?;
        if chunk.tcode == TCODE_ENDOFFILE || chunk.tcode == TCODE_ENDOFTABLE {
            break;
        }
        match chunk.tcode {
            TCODE_PROPERTIES_TABLE => {
                if let Some(body) = chunk.body {
                    parse_properties_table(body, &mut doc.warnings)?;
                }
            }
            TCODE_LAYER_TABLE => {
                if let Some(body) = chunk.body {
                    parse_layer_table(body, &mut doc.layers, &mut doc.warnings)?;
                }
            }
            TCODE_OBJECT_TABLE => {
                if let Some(body) = chunk.body {
                    parse_object_table(body, &mut doc, &mut total_items)?;
                }
            }
            other => {
                doc.warnings.push(format!(
                    "skipped unknown top-level .3dm chunk {other:#010x}"
                ));
            }
        }
    }

    Ok(doc)
}

/// Encodes a deterministic minimal OpenNURBS `.3dm` (v5–v8) binary archive for round-trip
/// verification and interchange.
pub fn export_minimal_3dm(
    version: u32,
    layers: &[ThreeDmLayer],
    curves: &[NurbsCurve],
    surfaces: &[NurbsSurface],
    meshes: &[TessellatedMesh],
) -> Result<Vec<u8>, IoError> {
    if !matches!(version, 50 | 60 | 70 | 80) {
        return Err(IoError::InvalidInput(format!(
            "unsupported .3dm export version {version} (expected 50, 60, 70, or 80)"
        )));
    }

    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(MAGIC_PREFIX);
    out.push(b' ');
    out.extend_from_slice(format!("{version:>8}").as_bytes());

    // Properties table
    let mut props_body = Vec::new();
    write_short_chunk(
        &mut props_body,
        TCODE_PROPERTIES_OPENNURBS_VERSION,
        u64::from(version),
    );
    write_short_chunk(&mut props_body, TCODE_ENDOFTABLE, 0);
    write_long_chunk(&mut out, TCODE_PROPERTIES_TABLE, &props_body);

    // Layer table
    let mut layer_table_body = Vec::new();
    for layer in layers {
        let mut layer_data = Vec::new();
        layer_data.push(1u8); // major
        layer_data.push(0u8); // minor
        layer_data.extend_from_slice(&layer.index.to_le_bytes());
        layer_data.extend_from_slice(&layer.color_rgba);
        layer_data.push(u8::from(layer.visible));
        layer_data.push(u8::from(layer.locked));
        write_len_prefixed_utf8(&mut layer_data, &layer.name)?;

        let class_body = wrap_opennurbs_class(&UUID_ON_LAYER, &layer_data);
        write_long_chunk(&mut layer_table_body, TCODE_LAYER_RECORD, &class_body);
    }
    write_short_chunk(&mut layer_table_body, TCODE_ENDOFTABLE, 0);
    write_long_chunk(&mut out, TCODE_LAYER_TABLE, &layer_table_body);

    // Object table
    let mut obj_table_body = Vec::new();
    for curve in curves {
        let data = encode_nurbs_curve(curve)?;
        let class_body = wrap_opennurbs_class(&UUID_ON_NURBS_CURVE, &data);
        write_long_chunk(&mut obj_table_body, TCODE_OBJECT_RECORD, &class_body);
    }
    for surface in surfaces {
        let data = encode_nurbs_surface(surface)?;
        let class_body = wrap_opennurbs_class(&UUID_ON_NURBS_SURFACE, &data);
        write_long_chunk(&mut obj_table_body, TCODE_OBJECT_RECORD, &class_body);
    }
    for mesh in meshes {
        let data = encode_mesh(mesh)?;
        let class_body = wrap_opennurbs_class(&UUID_ON_MESH, &data);
        write_long_chunk(&mut obj_table_body, TCODE_OBJECT_RECORD, &class_body);
    }
    write_short_chunk(&mut obj_table_body, TCODE_ENDOFTABLE, 0);
    write_long_chunk(&mut out, TCODE_OBJECT_TABLE, &obj_table_body);

    write_short_chunk(&mut out, TCODE_ENDOFFILE, 0);
    Ok(out)
}

/// Deterministic helper emitting a valid OpenNURBS v7 (`70`) `.3dm` byte stream.
pub fn write_minimal_3dm_v7_test_bytes(
    layers: &[ThreeDmLayer],
    curves: &[NurbsCurve],
    surfaces: &[NurbsSurface],
    meshes: &[TessellatedMesh],
) -> Result<Vec<u8>, IoError> {
    export_minimal_3dm(70, layers, curves, surfaces, meshes)
}

#[derive(Debug, Clone, Copy)]
struct RawChunk<'a> {
    tcode: u32,
    body: Option<&'a [u8]>,
}

fn read_chunk<'a>(bytes: &'a [u8], cur: &mut usize) -> Result<RawChunk<'a>, IoError> {
    let header_end = cur
        .checked_add(CHUNK_HEADER_LEN)
        .ok_or_else(|| parse_err("chunk header offset overflow".to_string()))?;
    if header_end > bytes.len() {
        return Err(parse_err(
            "unexpected EOF while reading .3dm chunk header".to_string(),
        ));
    }
    let tcode = u32::from_le_bytes([
        bytes[*cur],
        bytes[*cur + 1],
        bytes[*cur + 2],
        bytes[*cur + 3],
    ]);
    let raw_val = i64::from_le_bytes([
        bytes[*cur + 4],
        bytes[*cur + 5],
        bytes[*cur + 6],
        bytes[*cur + 7],
        bytes[*cur + 8],
        bytes[*cur + 9],
        bytes[*cur + 10],
        bytes[*cur + 11],
    ]);
    *cur = header_end;

    if (tcode & TCODE_SHORT) != 0 || tcode == TCODE_ENDOFFILE || tcode == TCODE_ENDOFTABLE {
        return Ok(RawChunk { tcode, body: None });
    }

    if raw_val < 0 {
        return Err(parse_err(format!(
            "negative chunk length {raw_val} for TCODE {tcode:#010x}"
        )));
    }
    let len = usize::try_from(raw_val).map_err(|_| {
        parse_err(format!(
            "chunk length {raw_val} overflows usize for TCODE {tcode:#010x}"
        ))
    })?;
    let body_end = cur
        .checked_add(len)
        .ok_or_else(|| parse_err(format!("chunk body overflow for TCODE {tcode:#010x}")))?;
    let body = bytes.get(*cur..body_end).ok_or_else(|| {
        parse_err(format!(
            "truncated chunk body for TCODE {tcode:#010x}: need {len} bytes"
        ))
    })?;
    *cur = body_end;
    Ok(RawChunk {
        tcode,
        body: Some(body),
    })
}

fn parse_properties_table(body: &[u8], warnings: &mut Vec<String>) -> Result<(), IoError> {
    let mut cur = 0usize;
    while cur < body.len() {
        let chunk = read_chunk(body, &mut cur)?;
        if chunk.tcode == TCODE_ENDOFTABLE {
            break;
        }
        if chunk.tcode != TCODE_PROPERTIES_OPENNURBS_VERSION {
            warnings.push(format!("skipped properties subchunk {:#010x}", chunk.tcode));
        }
    }
    Ok(())
}

fn parse_layer_table(
    body: &[u8],
    layers: &mut Vec<ThreeDmLayer>,
    warnings: &mut Vec<String>,
) -> Result<(), IoError> {
    let mut cur = 0usize;
    while cur < body.len() {
        let chunk = read_chunk(body, &mut cur)?;
        if chunk.tcode == TCODE_ENDOFTABLE {
            break;
        }
        if chunk.tcode == TCODE_LAYER_RECORD {
            if let Some(rec_body) = chunk.body
                && let Some(layer) = parse_layer_record(rec_body, warnings)?
            {
                layers.push(layer);
            }
        } else {
            warnings.push(format!(
                "skipped unknown layer-table chunk {:#010x}",
                chunk.tcode
            ));
        }
    }
    Ok(())
}

fn parse_layer_record(
    rec_body: &[u8],
    warnings: &mut Vec<String>,
) -> Result<Option<ThreeDmLayer>, IoError> {
    let mut cur = 0usize;
    while cur < rec_body.len() {
        let chunk = read_chunk(rec_body, &mut cur)?;
        if chunk.tcode == TCODE_OPENNURBS_CLASS
            && let Some(class_body) = chunk.body
            && let Some((uuid, data)) = unwrap_opennurbs_class(class_body)?
        {
            if uuid == UUID_ON_LAYER {
                return Ok(Some(decode_layer(data)?));
            }
            warnings.push("skipped non-layer OpenNURBS class inside layer record".to_string());
        }
    }
    Ok(None)
}

fn parse_object_table(
    body: &[u8],
    doc: &mut ThreeDmDocument,
    total_items: &mut usize,
) -> Result<(), IoError> {
    let mut cur = 0usize;
    while cur < body.len() {
        let chunk = read_chunk(body, &mut cur)?;
        if chunk.tcode == TCODE_ENDOFTABLE {
            break;
        }
        if chunk.tcode == TCODE_OBJECT_RECORD {
            if let Some(rec_body) = chunk.body {
                parse_object_record(rec_body, doc, total_items)?;
            }
        } else {
            doc.warnings.push(format!(
                "skipped unknown object-table chunk {:#010x}",
                chunk.tcode
            ));
        }
    }
    Ok(())
}

fn parse_object_record(
    rec_body: &[u8],
    doc: &mut ThreeDmDocument,
    total_items: &mut usize,
) -> Result<(), IoError> {
    let mut cur = 0usize;
    while cur < rec_body.len() {
        let chunk = read_chunk(rec_body, &mut cur)?;
        if chunk.tcode == TCODE_OPENNURBS_CLASS
            && let Some(class_body) = chunk.body
            && let Some((uuid, data)) = unwrap_opennurbs_class(class_body)?
        {
            if uuid == UUID_ON_NURBS_CURVE {
                doc.curves.push(decode_nurbs_curve(data, total_items)?);
            } else if uuid == UUID_ON_NURBS_SURFACE {
                doc.surfaces.push(decode_nurbs_surface(data, total_items)?);
            } else if uuid == UUID_ON_MESH {
                doc.meshes.push(decode_mesh(data, total_items)?);
            } else {
                doc.warnings
                    .push("skipped unsupported OpenNURBS object class UUID".to_string());
            }
        }
    }
    Ok(())
}

type OpenNurbsClassPayload<'a> = ([u8; 16], &'a [u8]);

fn unwrap_opennurbs_class(class_body: &[u8]) -> Result<Option<OpenNurbsClassPayload<'_>>, IoError> {
    let mut cur = 0usize;
    let mut uuid: Option<[u8; 16]> = None;
    let mut data: Option<&[u8]> = None;
    while cur < class_body.len() {
        let chunk = read_chunk(class_body, &mut cur)?;
        if chunk.tcode == TCODE_OPENNURBS_CLASS_END {
            break;
        }
        if chunk.tcode == TCODE_OPENNURBS_CLASS_UUID {
            let b = chunk
                .body
                .ok_or_else(|| parse_err("missing UUID body in OpenNURBS class".to_string()))?;
            if b.len() < 16 {
                return Err(parse_err(
                    "truncated UUID in OpenNURBS class chunk".to_string(),
                ));
            }
            let mut arr = [0u8; 16];
            arr.copy_from_slice(&b[..16]);
            uuid = Some(arr);
        } else if chunk.tcode == TCODE_OPENNURBS_CLASS_DATA {
            data = chunk.body;
        }
    }
    Ok(match (uuid, data) {
        (Some(u), Some(d)) => Some((u, d)),
        _ => None,
    })
}

fn wrap_opennurbs_class(uuid: &[u8; 16], data: &[u8]) -> Vec<u8> {
    let mut inner = Vec::with_capacity(64 + data.len());
    write_long_chunk(&mut inner, TCODE_OPENNURBS_CLASS_UUID, uuid);
    write_long_chunk(&mut inner, TCODE_OPENNURBS_CLASS_DATA, data);
    write_short_chunk(&mut inner, TCODE_OPENNURBS_CLASS_END, 0);

    let mut outer = Vec::with_capacity(CHUNK_HEADER_LEN + inner.len());
    write_long_chunk(&mut outer, TCODE_OPENNURBS_CLASS, &inner);
    outer
}

fn write_long_chunk(out: &mut Vec<u8>, tcode: u32, body: &[u8]) {
    out.extend_from_slice(&tcode.to_le_bytes());
    out.extend_from_slice(&(body.len() as u64).to_le_bytes());
    out.extend_from_slice(body);
}

fn write_short_chunk(out: &mut Vec<u8>, tcode: u32, value: u64) {
    out.extend_from_slice(&tcode.to_le_bytes());
    out.extend_from_slice(&value.to_le_bytes());
}

fn write_len_prefixed_utf8(out: &mut Vec<u8>, s: &str) -> Result<(), IoError> {
    let len = u32::try_from(s.len())
        .map_err(|_| IoError::InvalidInput("string length exceeds u32::MAX".to_string()))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

fn decode_layer(data: &[u8]) -> Result<ThreeDmLayer, IoError> {
    let mut r = ByteReader::new(data);
    let _major = r.read_u8()?;
    let _minor = r.read_u8()?;
    let index = r.read_i32()?;
    let color_rgba = [r.read_u8()?, r.read_u8()?, r.read_u8()?, r.read_u8()?];
    let visible = r.read_u8()? != 0;
    let locked = r.read_u8()? != 0;
    let name = r.read_len_prefixed_utf8()?;
    Ok(ThreeDmLayer {
        index,
        name,
        color_rgba,
        visible,
        locked,
    })
}

fn encode_nurbs_curve(curve: &NurbsCurve) -> Result<Vec<u8>, IoError> {
    let order = curve.degree() + 1;
    let cv_count = curve.num_control_points();
    let full_knots = curve.knots();
    if full_knots.len() != cv_count + order {
        return Err(IoError::InvalidInput(
            "NURBS curve knot vector length mismatch".to_string(),
        ));
    }
    // OpenNURBS stores cv_count + order - 2 knots (omitting first and last clamped duplicates).
    let on_knots = &full_knots[1..full_knots.len() - 1];
    let is_rat = curve
        .control_points()
        .iter()
        .any(|p| (p[3] - 1.0).abs() > 1e-12);

    let mut out = Vec::with_capacity(32 + on_knots.len() * 8 + cv_count * 32);
    out.push(1u8); // major
    out.push(0u8); // minor
    out.extend_from_slice(&3i32.to_le_bytes()); // dim
    out.extend_from_slice(&i32::from(is_rat).to_le_bytes());
    out.extend_from_slice(&(order as i32).to_le_bytes());
    out.extend_from_slice(&(cv_count as i32).to_le_bytes());
    out.extend_from_slice(&(on_knots.len() as u32).to_le_bytes());
    for &k in on_knots {
        out.extend_from_slice(&k.to_le_bytes());
    }
    for &[wx, wy, wz, w] in curve.control_points() {
        if is_rat {
            out.extend_from_slice(&wx.to_le_bytes());
            out.extend_from_slice(&wy.to_le_bytes());
            out.extend_from_slice(&wz.to_le_bytes());
            out.extend_from_slice(&w.to_le_bytes());
        } else {
            out.extend_from_slice(&(wx / w).to_le_bytes());
            out.extend_from_slice(&(wy / w).to_le_bytes());
            out.extend_from_slice(&(wz / w).to_le_bytes());
        }
    }
    Ok(out)
}

fn decode_nurbs_curve(data: &[u8], total_items: &mut usize) -> Result<NurbsCurve, IoError> {
    let mut r = ByteReader::new(data);
    let _major = r.read_u8()?;
    let _minor = r.read_u8()?;
    let dim = r.read_i32()?;
    if dim != 3 {
        return Err(parse_err(format!(
            "unsupported ON_NurbsCurve dimension {dim} (expected 3)"
        )));
    }
    let is_rat = r.read_i32()? != 0;
    let order = read_positive_usize(r.read_i32()?, "ON_NurbsCurve order")?;
    if order < 2 {
        return Err(parse_err(format!(
            "ON_NurbsCurve order must be >= 2, got {order}"
        )));
    }
    let degree = order - 1;
    let cv_count = read_positive_usize(r.read_i32()?, "ON_NurbsCurve cv_count")?;
    let cv_stride = if is_rat { 32 } else { 24 };
    check_3dm_alloc("ON_NurbsCurve cv_count", cv_count, cv_stride, r.remaining())?;

    let knot_count = r.read_u32()? as usize;
    check_3dm_alloc("ON_NurbsCurve knot_count", knot_count, 8, r.remaining())?;
    check_3dm_total_items("ON_NurbsCurve knot_count", total_items, knot_count)?;
    let mut raw_knots = Vec::with_capacity(knot_count);
    for _ in 0..knot_count {
        raw_knots.push(r.read_f64()?);
    }
    let clamped_knots = normalize_opennurbs_knots(&raw_knots, degree, cv_count)?;

    check_3dm_alloc("ON_NurbsCurve cv_count", cv_count, cv_stride, r.remaining())?;
    check_3dm_total_items("ON_NurbsCurve cv_count", total_items, cv_count)?;
    let mut ctrl_pts = Vec::with_capacity(cv_count);
    for _ in 0..cv_count {
        if is_rat {
            let wx = r.read_f64()?;
            let wy = r.read_f64()?;
            let wz = r.read_f64()?;
            let w = r.read_f64()?;
            ctrl_pts.push([wx, wy, wz, w]);
        } else {
            let x = r.read_f64()?;
            let y = r.read_f64()?;
            let z = r.read_f64()?;
            ctrl_pts.push([x, y, z, 1.0]);
        }
    }
    Ok(NurbsCurve::new(degree, clamped_knots, ctrl_pts)?)
}

fn encode_nurbs_surface(surface: &NurbsSurface) -> Result<Vec<u8>, IoError> {
    let order_u = surface.degree_u() + 1;
    let order_v = surface.degree_v() + 1;
    let num_u = surface.num_u();
    let num_v = surface.num_v();
    let ku = surface.knots_u();
    let kv = surface.knots_v();
    if ku.len() != num_u + order_u || kv.len() != num_v + order_v {
        return Err(IoError::InvalidInput(
            "NURBS surface knot vector length mismatch".to_string(),
        ));
    }
    let on_ku = &ku[1..ku.len() - 1];
    let on_kv = &kv[1..kv.len() - 1];
    let is_rat = surface
        .control_points()
        .iter()
        .any(|p| (p[3] - 1.0).abs() > 1e-12);

    let mut out = Vec::with_capacity(48 + (on_ku.len() + on_kv.len()) * 8 + num_u * num_v * 32);
    out.push(1u8); // major
    out.push(0u8); // minor
    out.extend_from_slice(&3i32.to_le_bytes()); // dim
    out.extend_from_slice(&i32::from(is_rat).to_le_bytes());
    out.extend_from_slice(&(order_u as i32).to_le_bytes());
    out.extend_from_slice(&(order_v as i32).to_le_bytes());
    out.extend_from_slice(&(num_u as i32).to_le_bytes());
    out.extend_from_slice(&(num_v as i32).to_le_bytes());
    out.extend_from_slice(&(on_ku.len() as u32).to_le_bytes());
    for &k in on_ku {
        out.extend_from_slice(&k.to_le_bytes());
    }
    out.extend_from_slice(&(on_kv.len() as u32).to_le_bytes());
    for &k in on_kv {
        out.extend_from_slice(&k.to_le_bytes());
    }
    for &[wx, wy, wz, w] in surface.control_points() {
        if is_rat {
            out.extend_from_slice(&wx.to_le_bytes());
            out.extend_from_slice(&wy.to_le_bytes());
            out.extend_from_slice(&wz.to_le_bytes());
            out.extend_from_slice(&w.to_le_bytes());
        } else {
            out.extend_from_slice(&(wx / w).to_le_bytes());
            out.extend_from_slice(&(wy / w).to_le_bytes());
            out.extend_from_slice(&(wz / w).to_le_bytes());
        }
    }
    Ok(out)
}

fn decode_nurbs_surface(data: &[u8], total_items: &mut usize) -> Result<NurbsSurface, IoError> {
    let mut r = ByteReader::new(data);
    let _major = r.read_u8()?;
    let _minor = r.read_u8()?;
    let dim = r.read_i32()?;
    if dim != 3 {
        return Err(parse_err(format!(
            "unsupported ON_NurbsSurface dimension {dim} (expected 3)"
        )));
    }
    let is_rat = r.read_i32()? != 0;
    let order_u = read_positive_usize(r.read_i32()?, "ON_NurbsSurface order_u")?;
    let order_v = read_positive_usize(r.read_i32()?, "ON_NurbsSurface order_v")?;
    if order_u < 2 || order_v < 2 {
        return Err(parse_err(format!(
            "ON_NurbsSurface orders must be >= 2, got ({order_u}, {order_v})"
        )));
    }
    let deg_u = order_u - 1;
    let deg_v = order_v - 1;
    let num_u = read_positive_usize(r.read_i32()?, "ON_NurbsSurface num_u")?;
    let num_v = read_positive_usize(r.read_i32()?, "ON_NurbsSurface num_v")?;
    let total_cvs = num_u
        .checked_mul(num_v)
        .ok_or_else(|| IoError::AllocationLimitExceeded {
            context: "ON_NurbsSurface control-point count overflow".to_string(),
            requested: usize::MAX,
            limit: MAX_3DM_ITEMS,
        })?;
    let cv_stride = if is_rat { 32 } else { 24 };
    check_3dm_alloc(
        "ON_NurbsSurface control points",
        total_cvs,
        cv_stride,
        r.remaining(),
    )?;

    let ku_count = r.read_u32()? as usize;
    check_3dm_alloc("ON_NurbsSurface ku_count", ku_count, 8, r.remaining())?;
    check_3dm_total_items("ON_NurbsSurface ku_count", total_items, ku_count)?;
    let mut raw_ku = Vec::with_capacity(ku_count);
    for _ in 0..ku_count {
        raw_ku.push(r.read_f64()?);
    }

    let kv_count = r.read_u32()? as usize;
    check_3dm_alloc("ON_NurbsSurface kv_count", kv_count, 8, r.remaining())?;
    check_3dm_total_items("ON_NurbsSurface kv_count", total_items, kv_count)?;
    let mut raw_kv = Vec::with_capacity(kv_count);
    for _ in 0..kv_count {
        raw_kv.push(r.read_f64()?);
    }

    let clamped_u = normalize_opennurbs_knots(&raw_ku, deg_u, num_u)?;
    let clamped_v = normalize_opennurbs_knots(&raw_kv, deg_v, num_v)?;

    check_3dm_alloc(
        "ON_NurbsSurface control points",
        total_cvs,
        cv_stride,
        r.remaining(),
    )?;
    check_3dm_total_items("ON_NurbsSurface control points", total_items, total_cvs)?;
    let mut ctrl_pts = Vec::with_capacity(total_cvs);
    for _ in 0..total_cvs {
        if is_rat {
            let wx = r.read_f64()?;
            let wy = r.read_f64()?;
            let wz = r.read_f64()?;
            let w = r.read_f64()?;
            ctrl_pts.push([wx, wy, wz, w]);
        } else {
            let x = r.read_f64()?;
            let y = r.read_f64()?;
            let z = r.read_f64()?;
            ctrl_pts.push([x, y, z, 1.0]);
        }
    }

    Ok(NurbsSurface::new(
        deg_u, deg_v, clamped_u, clamped_v, num_u, num_v, ctrl_pts,
    )?)
}

fn encode_mesh(mesh: &TessellatedMesh) -> Result<Vec<u8>, IoError> {
    let v_count = u32::try_from(mesh.welded_positions.len())
        .map_err(|_| IoError::InvalidInput("mesh vertex count exceeds u32::MAX".to_string()))?;
    let f_count = u32::try_from(mesh.welded_triangles.len())
        .map_err(|_| IoError::InvalidInput("mesh triangle count exceeds u32::MAX".to_string()))?;

    let mut out = Vec::with_capacity(
        16 + mesh.welded_positions.len() * 24 + mesh.welded_triangles.len() * 16,
    );
    out.push(1u8); // major
    out.push(0u8); // minor
    out.push(1u8); // double-precision vertices flag
    out.extend_from_slice(&v_count.to_le_bytes());
    for &[x, y, z] in &mesh.welded_positions {
        out.extend_from_slice(&x.to_le_bytes());
        out.extend_from_slice(&y.to_le_bytes());
        out.extend_from_slice(&z.to_le_bytes());
    }
    out.extend_from_slice(&f_count.to_le_bytes());
    for &[a, b, c] in &mesh.welded_triangles {
        let ia = u32::try_from(a).map_err(|_| {
            IoError::InvalidInput("mesh triangle index exceeds u32::MAX".to_string())
        })?;
        let ib = u32::try_from(b).map_err(|_| {
            IoError::InvalidInput("mesh triangle index exceeds u32::MAX".to_string())
        })?;
        let ic = u32::try_from(c).map_err(|_| {
            IoError::InvalidInput("mesh triangle index exceeds u32::MAX".to_string())
        })?;
        // OpenNURBS triangle convention: ON_MeshFace { vi: [a, b, c, c] }.
        out.extend_from_slice(&ia.to_le_bytes());
        out.extend_from_slice(&ib.to_le_bytes());
        out.extend_from_slice(&ic.to_le_bytes());
        out.extend_from_slice(&ic.to_le_bytes());
    }
    Ok(out)
}

fn decode_mesh(data: &[u8], total_items: &mut usize) -> Result<TessellatedMesh, IoError> {
    let mut r = ByteReader::new(data);
    let _major = r.read_u8()?;
    let _minor = r.read_u8()?;
    let is_double = r.read_u8()? != 0;
    let v_count = r.read_u32()? as usize;
    let v_stride = if is_double { 24 } else { 12 };
    check_3dm_alloc("ON_Mesh vertices", v_count, v_stride, r.remaining())?;
    check_3dm_total_items("ON_Mesh vertices", total_items, v_count)?;

    let mut positions = Vec::with_capacity(v_count);
    for _ in 0..v_count {
        let p = if is_double {
            [r.read_f64()?, r.read_f64()?, r.read_f64()?]
        } else {
            [
                f64::from(r.read_f32()?),
                f64::from(r.read_f32()?),
                f64::from(r.read_f32()?),
            ]
        };
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(parse_err("ON_Mesh contains non-finite vertex".to_string()));
        }
        positions.push([canon_f64(p[0]), canon_f64(p[1]), canon_f64(p[2])]);
    }

    let f_count = r.read_u32()? as usize;
    check_3dm_alloc("ON_Mesh faces", f_count, 16, r.remaining())?;
    check_3dm_total_items("ON_Mesh faces", total_items, f_count)?;

    let mut triangles = Vec::with_capacity(f_count);
    let mut face_normals = Vec::with_capacity(f_count);

    for _ in 0..f_count {
        let i0 = r.read_u32()? as usize;
        let i1 = r.read_u32()? as usize;
        let i2 = r.read_u32()? as usize;
        let i3 = r.read_u32()? as usize;
        for &idx in &[i0, i1, i2, i3] {
            if idx >= positions.len() {
                return Err(parse_err(format!(
                    "ON_Mesh face index {idx} out of range (vertex count {})",
                    positions.len()
                )));
            }
        }
        let n0 = triangle_face_normal(positions[i0], positions[i1], positions[i2]);
        triangles.push([i0, i1, i2]);
        face_normals.push([n0, n0, n0]);

        if i2 != i3 {
            let n1 = triangle_face_normal(positions[i0], positions[i2], positions[i3]);
            triangles.push([i0, i2, i3]);
            face_normals.push([n1, n1, n1]);
        }
    }

    Ok(TessellatedMesh {
        welded_positions: positions,
        welded_triangles: triangles,
        face_normals,
        triangle_faces: Vec::new(),
        edges: Vec::new(),
        vertices: BTreeMap::new(),
    })
}

fn check_3dm_alloc(
    context: &str,
    count: usize,
    min_bytes_per_item: usize,
    remaining_bytes: usize,
) -> Result<(), IoError> {
    if count > MAX_3DM_ITEMS {
        return Err(IoError::AllocationLimitExceeded {
            context: context.to_string(),
            requested: count,
            limit: MAX_3DM_ITEMS,
        });
    }
    if min_bytes_per_item > 0 && count.saturating_mul(min_bytes_per_item) > remaining_bytes {
        return Err(IoError::AllocationLimitExceeded {
            context: format!("{context} (exceeds remaining payload bytes)"),
            requested: count,
            limit: remaining_bytes / min_bytes_per_item,
        });
    }
    Ok(())
}

fn check_3dm_total_items(context: &str, cumulative: &mut usize, add: usize) -> Result<(), IoError> {
    let next = cumulative.saturating_add(add);
    if next > MAX_3DM_TOTAL_ITEMS {
        return Err(IoError::AllocationLimitExceeded {
            context: format!("{context} (cumulative .3dm items)"),
            requested: next,
            limit: MAX_3DM_TOTAL_ITEMS,
        });
    }
    *cumulative = next;
    Ok(())
}

fn normalize_opennurbs_knots(
    raw: &[f64],
    degree: usize,
    cv_count: usize,
) -> Result<Vec<f64>, IoError> {
    let full_len = cv_count
        .checked_add(degree)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| parse_err("NURBS knot vector length overflow".to_string()))?;
    let on_len = full_len.saturating_sub(2);
    if raw.len() == full_len {
        return Ok(raw.to_vec());
    }
    if raw.len() == on_len && !raw.is_empty() {
        let mut out = Vec::with_capacity(full_len);
        out.push(raw[0]);
        out.extend_from_slice(raw);
        out.push(raw[raw.len() - 1]);
        return Ok(out);
    }
    Err(parse_err(format!(
        "unexpected NURBS knot count {} (expected {on_len} or {full_len} for degree {degree}, cv_count {cv_count})",
        raw.len()
    )))
}

fn read_positive_usize(val: i32, label: &str) -> Result<usize, IoError> {
    if val <= 0 {
        return Err(parse_err(format!("{label} must be positive, got {val}")));
    }
    usize::try_from(val).map_err(|_| parse_err(format!("{label} overflow")))
}

fn parse_err(message: String) -> IoError {
    IoError::Parse {
        format: "3DM".to_string(),
        message,
    }
}

struct ByteReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], IoError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| parse_err("byte reader offset overflow".to_string()))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| parse_err(format!("unexpected EOF reading {n} bytes")))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, IoError> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, IoError> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, IoError> {
        let s = self.take(4)?;
        Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_f32(&mut self) -> Result<f32, IoError> {
        let s = self.take(4)?;
        Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_f64(&mut self) -> Result<f64, IoError> {
        let s = self.take(8)?;
        Ok(f64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn read_len_prefixed_utf8(&mut self) -> Result<String, IoError> {
        let len = self.read_u32()? as usize;
        check_3dm_alloc("3DM UTF-8 string length", len, 1, self.remaining())?;
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(str::to_string)
            .map_err(|e| parse_err(format!("invalid UTF-8 string in .3dm record: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_box_mesh() -> TessellatedMesh {
        let positions = vec![
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 10.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 10.0],
            [10.0, 0.0, 10.0],
            [10.0, 10.0, 10.0],
            [0.0, 10.0, 10.0],
        ];
        let triangles = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ];
        let face_normals = triangles
            .iter()
            .map(|&[a, b, c]| {
                let n = triangle_face_normal(positions[a], positions[b], positions[c]);
                [n, n, n]
            })
            .collect();
        TessellatedMesh {
            welded_positions: positions,
            welded_triangles: triangles,
            face_normals,
            triangle_faces: Vec::new(),
            edges: Vec::new(),
            vertices: BTreeMap::new(),
        }
    }

    #[test]
    fn three_dm_import_reads_v7_layers_nurbs_surface_and_mesh()
    -> Result<(), Box<dyn std::error::Error>> {
        let layers = vec![ThreeDmLayer {
            index: 0,
            name: "PrimaryGeometry".to_string(),
            color_rgba: [64, 128, 255, 255],
            visible: true,
            locked: false,
        }];

        let curve = NurbsCurve::from_cartesian_weights(
            3,
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            &[
                [0.0, 0.0, 0.0],
                [1.0, 2.0, 0.0],
                [3.0, 2.0, 0.0],
                [4.0, 0.0, 0.0],
            ],
            &[1.0, 1.0, 1.0, 1.0],
        )?;

        let surface = NurbsSurface::from_cartesian_weights(
            1,
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            2,
            2,
            &[
                [0.0, 0.0, 0.0],
                [0.0, 5.0, 0.0],
                [10.0, 0.0, 0.0],
                [10.0, 5.0, 2.0],
            ],
            &[1.0, 1.0, 1.0, 1.0],
        )?;

        let mesh = unit_box_mesh();

        let mut bytes = write_minimal_3dm_v7_test_bytes(&layers, &[curve], &[surface], &[mesh])?;

        // Inject an unknown top-level chunk before TCODE_ENDOFFILE to verify clean skipping.
        let eof_pos = bytes.len() - CHUNK_HEADER_LEN;
        let eof_tail = bytes.split_off(eof_pos);
        write_long_chunk(&mut bytes, 0x0000_7E01, b"unknown_payload_bytes");
        bytes.extend_from_slice(&eof_tail);

        let doc = import_3dm_bytes(&bytes)?;
        assert_eq!(doc.version, 70);
        assert_eq!(doc.layers.len(), 1);
        assert_eq!(doc.layers[0].name, "PrimaryGeometry");
        assert_eq!(doc.layers[0].color_rgba, [64, 128, 255, 255]);
        assert!(doc.layers[0].visible);
        assert!(!doc.layers[0].locked);

        assert_eq!(doc.curves.len(), 1);
        let c_mid = doc.curves[0].eval(0.5)?;
        assert!((c_mid[0] - 2.0).abs() < 1e-12);
        assert!((c_mid[1] - 1.5).abs() < 1e-12);
        assert!(c_mid[2].abs() < 1e-12);

        assert_eq!(doc.surfaces.len(), 1);
        let s_mid = doc.surfaces[0].eval(0.5, 0.5)?;
        assert!((s_mid[0] - 5.0).abs() < 1e-12);
        assert!((s_mid[1] - 2.5).abs() < 1e-12);
        assert!((s_mid[2] - 0.5).abs() < 1e-12);

        assert_eq!(doc.meshes.len(), 1);
        assert_eq!(doc.meshes[0].welded_positions.len(), 8);
        assert_eq!(doc.meshes[0].welded_triangles.len(), 12);

        // Unknown chunk was skipped cleanly with a non-fatal warning.
        assert_eq!(doc.warnings.len(), 1);
        Ok(())
    }

    #[test]
    fn three_dm_rejects_oversized_cv_count_without_allocating() {
        let mut curve_data = Vec::new();
        curve_data.push(1u8); // major
        curve_data.push(0u8); // minor
        curve_data.extend_from_slice(&3i32.to_le_bytes()); // dim = 3
        curve_data.extend_from_slice(&0i32.to_le_bytes()); // non-rational
        curve_data.extend_from_slice(&4i32.to_le_bytes()); // order = 4
        curve_data.extend_from_slice(&9_000_000i32.to_le_bytes()); // cv_count = 9_000_000
        curve_data.extend_from_slice(&0u32.to_le_bytes()); // knot_count = 0

        let class_body = wrap_opennurbs_class(&UUID_ON_NURBS_CURVE, &curve_data);
        let mut obj_table = Vec::new();
        write_long_chunk(&mut obj_table, TCODE_OBJECT_RECORD, &class_body);
        write_short_chunk(&mut obj_table, TCODE_ENDOFTABLE, 0);

        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC_PREFIX);
        bytes.push(b' ');
        bytes.extend_from_slice(b"      70");
        write_long_chunk(&mut bytes, TCODE_OBJECT_TABLE, &obj_table);
        write_short_chunk(&mut bytes, TCODE_ENDOFFILE, 0);

        assert!(bytes.len() < 1024);
        let err = import_3dm_bytes(&bytes);
        assert!(matches!(err, Err(IoError::AllocationLimitExceeded { .. })));
    }

    #[test]
    fn three_dm_rejects_oversized_mesh_vertex_count_without_allocating() {
        let mut mesh_data = Vec::new();
        mesh_data.push(1u8); // major
        mesh_data.push(0u8); // minor
        mesh_data.push(1u8); // double-precision vertices
        mesh_data.extend_from_slice(&9_000_000u32.to_le_bytes()); // v_count = 9_000_000

        let class_body = wrap_opennurbs_class(&UUID_ON_MESH, &mesh_data);
        let mut obj_table = Vec::new();
        write_long_chunk(&mut obj_table, TCODE_OBJECT_RECORD, &class_body);
        write_short_chunk(&mut obj_table, TCODE_ENDOFTABLE, 0);

        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC_PREFIX);
        bytes.push(b' ');
        bytes.extend_from_slice(b"      70");
        write_long_chunk(&mut bytes, TCODE_OBJECT_TABLE, &obj_table);
        write_short_chunk(&mut bytes, TCODE_ENDOFFILE, 0);

        assert!(bytes.len() < 1024);
        let err = import_3dm_bytes(&bytes);
        assert!(matches!(err, Err(IoError::AllocationLimitExceeded { .. })));
    }
}
