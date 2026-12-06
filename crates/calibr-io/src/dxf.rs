//! True-arc ASCII DXF 2D profile import and export (`LINE`, `CIRCLE`, `ARC`, `SPLINE`, `LWPOLYLINE`).

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};
use std::fmt::Write as _;

use cadr::brep::{Profile2d, ProfileLoop2d, ProfileSegment2d};
use cadr::nurbs::NurbsCurve2d;
use serde::{Deserialize, Serialize};

use crate::error::IoError;
use crate::math::{canon_f64, fmt_f64};
use crate::model::IoUnit;

const CHAIN_TOL: f64 = 1e-6;
const SNAP_MIN_GAP: f64 = 1e-12;
const BUCKET_SIZE: f64 = 1e-5;

/// DXF `LAYER` table record (`0 LAYER`, `2` name, `62` ACI color, `6` linetype, `70` flags).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DxfLayerDef {
    /// Layer name (group code `2`).
    pub name: String,
    /// Color index (group code `62`, negative indicates layer off).
    pub color_aci: i16,
    /// Linetype name (group code `6`, for example `"CONTINUOUS"`, `"DASHED"`, `"CENTER"`).
    pub linetype: String,
    /// Standard DXF layer flags (group code `70`: bit 1 frozen, bit 4 locked).
    pub flags: i32,
}

impl DxfLayerDef {
    /// Constructs a visible, unlocked [`DxfLayerDef`].
    #[must_use]
    pub fn new(name: impl Into<String>, color_aci: i16, linetype: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            color_aci,
            linetype: linetype.into(),
            flags: 0,
        }
    }
}

/// DXF `LTYPE` table record (`0 LTYPE`, `2` name, `3` description, `49` dash/gap pattern).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DxfLinetypeDef {
    /// Linetype name (group code `2`).
    pub name: String,
    /// Human-readable description (group code `3`).
    pub description: String,
    /// Ordered dash (`> 0`), dot (`0`), and gap (`< 0`) lengths in millimetres (group code `49`).
    pub pattern_mm: Vec<f64>,
}

/// Vertex in a DXF `LWPOLYLINE` entity with optional arc bulge (`42`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DxfLwVertex {
    /// 2D vertex coordinates `[x, y]`.
    pub point: [f64; 2],
    /// Bulge `tan(sweep / 4)` for the segment leaving this vertex (`0.0` for straight line).
    pub bulge: f64,
}

/// Analytic 2D DXF entity preserved during structured document round-trip.
#[derive(Debug, Clone, PartialEq)]
pub enum DxfEntity {
    /// Straight `LINE` segment (`10`/`20` -> `11`/`21`).
    Line {
        /// Owning layer name (`8`).
        layer: String,
        /// Start point `[x, y]`.
        start: [f64; 2],
        /// End point `[x, y]`.
        end: [f64; 2],
    },
    /// Analytic full `CIRCLE` (`10`/`20` center, `40` radius).
    Circle {
        /// Owning layer name (`8`).
        layer: String,
        /// Circle center `[x, y]`.
        center: [f64; 2],
        /// Positive radius.
        radius: f64,
    },
    /// Analytic circular `ARC` (`10`/`20` center, `40` radius, `50`/`51` angles).
    Arc {
        /// Owning layer name (`8`).
        layer: String,
        /// Arc center `[x, y]`.
        center: [f64; 2],
        /// Positive radius.
        radius: f64,
        /// Start angle in radians.
        start_angle_rad: f64,
        /// Signed angular sweep in radians.
        sweep_rad: f64,
    },
    /// Analytic rational B-spline `SPLINE` entity.
    Spline {
        /// Owning layer name (`8`).
        layer: String,
        /// Underlying 2D NURBS curve.
        curve: NurbsCurve2d,
    },
    /// `LWPOLYLINE` entity with optional bulge (`42`) arc segments.
    LwPolyline {
        /// Owning layer name (`8`).
        layer: String,
        /// Whether flag bit `1` (`70`) closes the last vertex back to the first.
        closed: bool,
        /// Ordered polyline vertices with optional bulges.
        vertices: Vec<DxfLwVertex>,
    },
}

/// Reusable `BLOCK`..`ENDBLK` definition in a [`DxfDocument`].
#[derive(Debug, Clone, PartialEq)]
pub struct DxfBlockDef {
    /// Block name (group code `2`).
    pub name: String,
    /// Local reference origin `[x, y]` (`10`/`20`).
    pub base_point: [f64; 2],
    /// Local entities contained in the block definition.
    pub entities: Vec<DxfEntity>,
}

/// Placed `INSERT` entity referencing a [`DxfBlockDef`] by name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DxfBlockInsert {
    /// Referenced block name (group code `2`).
    pub block_name: String,
    /// Owning layer name (group code `8`).
    pub layer: String,
    /// Insertion position `[x, y]` (`10`/`20`).
    pub position: [f64; 2],
    /// Scale factors `[sx, sy]` (`41`/`42`).
    pub scale: [f64; 2],
    /// Counter-clockwise rotation angle in degrees (`50`).
    pub rotation_deg: f64,
}

/// Full structured ASCII DXF document preserving `LTYPE`, `LAYER`, `BLOCKS`, `ENTITIES`, and `INSERT`.
#[derive(Debug, Clone, PartialEq)]
pub struct DxfDocument {
    /// Drawing linear unit (`$INSUNITS` / `$MEASUREMENT`).
    pub unit: IoUnit,
    /// `LAYER` table keyed deterministically by layer name.
    pub layers: BTreeMap<String, DxfLayerDef>,
    /// `LTYPE` table keyed deterministically by linetype name.
    pub linetypes: BTreeMap<String, DxfLinetypeDef>,
    /// `BLOCK` definitions keyed deterministically by block name.
    pub blocks: BTreeMap<String, DxfBlockDef>,
    /// Top-level model-space entities in `ENTITIES`.
    pub entities: Vec<DxfEntity>,
    /// Placed `INSERT` block instances in `ENTITIES`.
    pub inserts: Vec<DxfBlockInsert>,
}

impl Default for DxfDocument {
    fn default() -> Self {
        let mut layers = BTreeMap::new();
        layers.insert("0".to_string(), DxfLayerDef::new("0", 7, "CONTINUOUS"));
        let mut linetypes = BTreeMap::new();
        linetypes.insert(
            "CONTINUOUS".to_string(),
            DxfLinetypeDef {
                name: "CONTINUOUS".to_string(),
                description: "Solid line".to_string(),
                pattern_mm: Vec::new(),
            },
        );
        Self {
            unit: IoUnit::Millimetre,
            layers,
            linetypes,
            blocks: BTreeMap::new(),
            entities: Vec::new(),
            inserts: Vec::new(),
        }
    }
}

/// Exports a full structured [`DxfDocument`] with `LTYPE`, `LAYER`, `BLOCKS`, `ENTITIES`,
/// `INSERT`, and bulged `LWPOLYLINE` support.
pub fn export_dxf_document(doc: &DxfDocument) -> Result<String, IoError> {
    let (insunits, measurement) = match doc.unit {
        IoUnit::Millimetre => (4, 1),
        IoUnit::Metre => (6, 1),
        IoUnit::Inch => (1, 0),
    };

    let mut out = String::with_capacity(2048 + doc.entities.len() * 128 + doc.inserts.len() * 96);
    out.push_str("0\nSECTION\n2\nHEADER\n");
    out.push_str("9\n$ACADVER\n1\nAC1015\n");
    let _ = writeln!(out, "9\n$INSUNITS\n70\n{insunits}");
    let _ = writeln!(out, "9\n$MEASUREMENT\n70\n{measurement}");
    out.push_str("0\nENDSEC\n");

    // TABLES section (LTYPE + LAYER)
    out.push_str("0\nSECTION\n2\nTABLES\n");

    let mut ltypes = doc.linetypes.clone();
    ltypes
        .entry("CONTINUOUS".to_string())
        .or_insert_with(|| DxfLinetypeDef {
            name: "CONTINUOUS".to_string(),
            description: "Solid line".to_string(),
            pattern_mm: Vec::new(),
        });
    let _ = writeln!(out, "0\nTABLE\n2\nLTYPE\n70\n{}", ltypes.len());
    for lt in ltypes.values() {
        let name = sanitize_dxf_layer(&lt.name);
        let desc = lt.description.replace(['\n', '\r'], " ");
        let total_len: f64 = lt.pattern_mm.iter().map(|v| v.abs()).sum();
        let _ = writeln!(
            out,
            "0\nLTYPE\n2\n{name}\n70\n0\n3\n{desc}\n72\n65\n73\n{}\n40\n{}",
            lt.pattern_mm.len(),
            fmt_f64(total_len)
        );
        for &elem in &lt.pattern_mm {
            let _ = writeln!(out, "49\n{}", fmt_f64(elem));
        }
    }
    out.push_str("0\nENDTAB\n");

    let mut layers = doc.layers.clone();
    layers
        .entry("0".to_string())
        .or_insert_with(|| DxfLayerDef::new("0", 7, "CONTINUOUS"));
    let _ = writeln!(out, "0\nTABLE\n2\nLAYER\n70\n{}", layers.len());
    for layer in layers.values() {
        let name = sanitize_dxf_layer(&layer.name);
        let lt = sanitize_dxf_layer(&layer.linetype);
        let _ = writeln!(
            out,
            "0\nLAYER\n2\n{name}\n70\n{}\n62\n{}\n6\n{lt}",
            layer.flags, layer.color_aci
        );
    }
    out.push_str("0\nENDTAB\n0\nENDSEC\n");

    // BLOCKS section
    if !doc.blocks.is_empty() {
        out.push_str("0\nSECTION\n2\nBLOCKS\n");
        for blk in doc.blocks.values() {
            let name = sanitize_dxf_layer(&blk.name);
            let _ = writeln!(
                out,
                "0\nBLOCK\n8\n0\n2\n{name}\n70\n0\n10\n{}\n20\n{}\n30\n0.0",
                fmt_f64(blk.base_point[0]),
                fmt_f64(blk.base_point[1])
            );
            for ent in &blk.entities {
                write_dxf_entity(&mut out, ent)?;
            }
            out.push_str("0\nENDBLK\n8\n0\n");
        }
        out.push_str("0\nENDSEC\n");
    }

    // ENTITIES section
    out.push_str("0\nSECTION\n2\nENTITIES\n");
    for ent in &doc.entities {
        write_dxf_entity(&mut out, ent)?;
    }
    for ins in &doc.inserts {
        let layer = sanitize_dxf_layer(&ins.layer);
        let bname = sanitize_dxf_layer(&ins.block_name);
        let _ = writeln!(
            out,
            "0\nINSERT\n8\n{layer}\n2\n{bname}\n10\n{}\n20\n{}\n30\n0.0\n41\n{}\n42\n{}\n43\n1.0\n50\n{}",
            fmt_f64(ins.position[0]),
            fmt_f64(ins.position[1]),
            fmt_f64(ins.scale[0]),
            fmt_f64(ins.scale[1]),
            fmt_f64(ins.rotation_deg)
        );
    }
    out.push_str("0\nENDSEC\n0\nEOF\n");
    Ok(out)
}

/// Imports a full structured [`DxfDocument`] preserving `LTYPE`, `LAYER`, `BLOCK`, `INSERT`,
/// analytic `LINE`/`CIRCLE`/`ARC`/`SPLINE`, and bulged `LWPOLYLINE` entities.
pub fn import_dxf_document(input: &str) -> Result<DxfDocument, IoError> {
    let pairs = parse_dxf_pairs(input)?;
    let mut doc = DxfDocument {
        unit: IoUnit::Millimetre,
        layers: BTreeMap::new(),
        linetypes: BTreeMap::new(),
        blocks: BTreeMap::new(),
        entities: Vec::new(),
        inserts: Vec::new(),
    };

    let has_sections = pairs
        .iter()
        .any(|&(c, v)| c == 0 && v.eq_ignore_ascii_case("SECTION"));

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        None,
        Header,
        Tables,
        Blocks,
        Entities,
    }

    let mut section = if has_sections {
        Section::None
    } else {
        Section::Entities
    };
    let mut expecting_section_name = false;
    let mut header_var: Option<&str> = None;

    // TABLE state
    let mut table_kind: Option<&str> = None;
    let mut expecting_table_name = false;
    let mut cur_table_rec: Option<RawEntity<'_>> = None;

    // BLOCKS state
    let mut active_block: Option<DxfBlockDef> = None;
    let mut in_block_header = false;
    let mut cur_block_ent: Option<RawEntity<'_>> = None;

    // ENTITIES state
    let mut cur_ent: Option<RawEntity<'_>> = None;

    let flush_table_rec = |rec: Option<RawEntity<'_>>,
                           kind: Option<&str>,
                           doc: &mut DxfDocument|
     -> Result<(), IoError> {
        let Some(r) = rec else {
            return Ok(());
        };
        if kind.is_some_and(|k| k.eq_ignore_ascii_case("LAYER"))
            && r.kind.eq_ignore_ascii_case("LAYER")
        {
            if let Some(layer) = decode_dxf_layer(&r.pairs)? {
                doc.layers.insert(layer.name.clone(), layer);
            }
        } else if kind.is_some_and(|k| k.eq_ignore_ascii_case("LTYPE"))
            && r.kind.eq_ignore_ascii_case("LTYPE")
            && let Some(lt) = decode_dxf_ltype(&r.pairs)?
        {
            doc.linetypes.insert(lt.name.clone(), lt);
        }
        Ok(())
    };

    let flush_entity = |rec: Option<RawEntity<'_>>,
                        entities: &mut Vec<DxfEntity>,
                        inserts: Option<&mut Vec<DxfBlockInsert>>|
     -> Result<(), IoError> {
        let Some(r) = rec else {
            return Ok(());
        };
        if r.kind.eq_ignore_ascii_case("INSERT") {
            if let Some(ins_vec) = inserts
                && let Some(ins) = decode_dxf_insert(&r.pairs)?
            {
                ins_vec.push(ins);
            }
        } else if let Some(ent) = decode_dxf_doc_entity(&r)? {
            entities.push(ent);
        }
        Ok(())
    };

    for &(code, val) in &pairs {
        if has_sections {
            if code == 0 && val.eq_ignore_ascii_case("SECTION") {
                flush_table_rec(cur_table_rec.take(), table_kind, &mut doc)?;
                flush_entity(cur_ent.take(), &mut doc.entities, Some(&mut doc.inserts))?;
                expecting_section_name = true;
                section = Section::None;
                continue;
            }
            if expecting_section_name {
                expecting_section_name = false;
                if code == 2 {
                    section = if val.eq_ignore_ascii_case("HEADER") {
                        Section::Header
                    } else if val.eq_ignore_ascii_case("TABLES") {
                        Section::Tables
                    } else if val.eq_ignore_ascii_case("BLOCKS") {
                        Section::Blocks
                    } else if val.eq_ignore_ascii_case("ENTITIES") {
                        Section::Entities
                    } else {
                        Section::None
                    };
                    continue;
                }
            }
            if code == 0 && (val.eq_ignore_ascii_case("ENDSEC") || val.eq_ignore_ascii_case("EOF"))
            {
                flush_table_rec(cur_table_rec.take(), table_kind, &mut doc)?;
                if let Some(mut blk) = active_block.take() {
                    flush_entity(cur_block_ent.take(), &mut blk.entities, None)?;
                    if !blk.name.is_empty() {
                        doc.blocks.insert(blk.name.clone(), blk);
                    }
                }
                flush_entity(cur_ent.take(), &mut doc.entities, Some(&mut doc.inserts))?;
                section = Section::None;
                table_kind = None;
                continue;
            }
        } else if code == 0 && val.eq_ignore_ascii_case("EOF") {
            break;
        }

        match section {
            Section::None => {}
            Section::Header => {
                if code == 9 {
                    header_var = Some(val);
                } else if code == 70 && header_var == Some("$INSUNITS") {
                    match val.parse::<i32>() {
                        Ok(1) => doc.unit = IoUnit::Inch,
                        Ok(6) => doc.unit = IoUnit::Metre,
                        _ => doc.unit = IoUnit::Millimetre,
                    }
                }
            }
            Section::Tables => {
                if code == 0 && val.eq_ignore_ascii_case("TABLE") {
                    flush_table_rec(cur_table_rec.take(), table_kind, &mut doc)?;
                    expecting_table_name = true;
                    table_kind = None;
                    continue;
                }
                if expecting_table_name {
                    expecting_table_name = false;
                    if code == 2 {
                        table_kind = Some(val);
                    }
                    continue;
                }
                if code == 0 && val.eq_ignore_ascii_case("ENDTAB") {
                    flush_table_rec(cur_table_rec.take(), table_kind, &mut doc)?;
                    table_kind = None;
                    continue;
                }
                if code == 0 {
                    flush_table_rec(cur_table_rec.take(), table_kind, &mut doc)?;
                    cur_table_rec = Some(RawEntity {
                        kind: val,
                        pairs: Vec::new(),
                    });
                } else if let Some(r) = cur_table_rec.as_mut() {
                    r.pairs.push((code, val));
                }
            }
            Section::Blocks => {
                if code == 0 && val.eq_ignore_ascii_case("BLOCK") {
                    if let Some(mut blk) = active_block.take() {
                        flush_entity(cur_block_ent.take(), &mut blk.entities, None)?;
                        if !blk.name.is_empty() {
                            doc.blocks.insert(blk.name.clone(), blk);
                        }
                    }
                    active_block = Some(DxfBlockDef {
                        name: String::new(),
                        base_point: [0.0, 0.0],
                        entities: Vec::new(),
                    });
                    in_block_header = true;
                    continue;
                }
                if code == 0 && val.eq_ignore_ascii_case("ENDBLK") {
                    if let Some(mut blk) = active_block.take() {
                        flush_entity(cur_block_ent.take(), &mut blk.entities, None)?;
                        if !blk.name.is_empty() {
                            doc.blocks.insert(blk.name.clone(), blk);
                        }
                    }
                    in_block_header = false;
                    continue;
                }
                if let Some(blk) = active_block.as_mut() {
                    if code == 0 {
                        in_block_header = false;
                        flush_entity(cur_block_ent.take(), &mut blk.entities, None)?;
                        cur_block_ent = Some(RawEntity {
                            kind: val,
                            pairs: Vec::new(),
                        });
                    } else if in_block_header {
                        match code {
                            2 => blk.name = val.to_string(),
                            10 => blk.base_point[0] = parse_dxf_f64(val, "BLOCK base_x")?,
                            20 => blk.base_point[1] = parse_dxf_f64(val, "BLOCK base_y")?,
                            _ => {}
                        }
                    } else if let Some(ent) = cur_block_ent.as_mut() {
                        ent.pairs.push((code, val));
                    }
                }
            }
            Section::Entities => {
                if code == 0 {
                    flush_entity(cur_ent.take(), &mut doc.entities, Some(&mut doc.inserts))?;
                    cur_ent = Some(RawEntity {
                        kind: val,
                        pairs: Vec::new(),
                    });
                } else if let Some(ent) = cur_ent.as_mut() {
                    ent.pairs.push((code, val));
                }
            }
        }
    }

    flush_table_rec(cur_table_rec.take(), table_kind, &mut doc)?;
    if let Some(mut blk) = active_block.take() {
        flush_entity(cur_block_ent.take(), &mut blk.entities, None)?;
        if !blk.name.is_empty() {
            doc.blocks.insert(blk.name.clone(), blk);
        }
    }
    flush_entity(cur_ent.take(), &mut doc.entities, Some(&mut doc.inserts))?;

    Ok(doc)
}

fn write_dxf_entity(out: &mut String, ent: &DxfEntity) -> Result<(), IoError> {
    match ent {
        DxfEntity::Line { layer, start, end } => {
            let l = sanitize_dxf_layer(layer);
            write_dxf_segment(
                out,
                &ProfileSegment2d::Line {
                    start: *start,
                    end: *end,
                },
                &l,
            )
        }
        DxfEntity::Circle {
            layer,
            center,
            radius,
        } => {
            let l = sanitize_dxf_layer(layer);
            write_dxf_circle(out, *center, *radius, &l);
            Ok(())
        }
        DxfEntity::Arc {
            layer,
            center,
            radius,
            start_angle_rad,
            sweep_rad,
        } => {
            let l = sanitize_dxf_layer(layer);
            write_dxf_segment(
                out,
                &ProfileSegment2d::Arc {
                    center: *center,
                    radius: *radius,
                    start_angle: *start_angle_rad,
                    sweep: *sweep_rad,
                },
                &l,
            )
        }
        DxfEntity::Spline { layer, curve } => {
            let l = sanitize_dxf_layer(layer);
            write_dxf_segment(out, &ProfileSegment2d::Nurbs(curve.clone()), &l)
        }
        DxfEntity::LwPolyline {
            layer,
            closed,
            vertices,
        } => {
            let l = sanitize_dxf_layer(layer);
            let flags = if *closed { 1u32 } else { 0u32 };
            let _ = writeln!(
                out,
                "0\nLWPOLYLINE\n8\n{l}\n90\n{}\n70\n{flags}",
                vertices.len()
            );
            for v in vertices {
                let _ = writeln!(
                    out,
                    "10\n{}\n20\n{}",
                    fmt_f64(v.point[0]),
                    fmt_f64(v.point[1])
                );
                if v.bulge.abs() > 1e-12 {
                    let _ = writeln!(out, "42\n{}", fmt_f64(v.bulge));
                }
            }
            Ok(())
        }
    }
}

fn decode_dxf_layer(pairs: &[(i32, &str)]) -> Result<Option<DxfLayerDef>, IoError> {
    let mut name: Option<String> = None;
    let mut color_aci: i16 = 7;
    let mut linetype = "CONTINUOUS".to_string();
    let mut flags: i32 = 0;
    for &(c, v) in pairs {
        match c {
            2 => name = Some(v.to_string()),
            6 => linetype = v.to_string(),
            62 => {
                color_aci = v.parse().map_err(|_| IoError::Parse {
                    format: "DXF".to_string(),
                    message: format!("invalid LAYER color ACI '{v}'"),
                })?;
            }
            70 => {
                flags = v.parse().map_err(|_| IoError::Parse {
                    format: "DXF".to_string(),
                    message: format!("invalid LAYER flags '{v}'"),
                })?;
            }
            _ => {}
        }
    }
    Ok(name.map(|n| DxfLayerDef {
        name: n,
        color_aci,
        linetype,
        flags,
    }))
}

fn decode_dxf_ltype(pairs: &[(i32, &str)]) -> Result<Option<DxfLinetypeDef>, IoError> {
    let mut name: Option<String> = None;
    let mut description = String::new();
    let mut pattern_mm = Vec::new();
    for &(c, v) in pairs {
        match c {
            2 => name = Some(v.to_string()),
            3 => description = v.to_string(),
            49 => pattern_mm.push(parse_dxf_f64(v, "LTYPE pattern")?),
            _ => {}
        }
    }
    Ok(name.map(|n| DxfLinetypeDef {
        name: n,
        description,
        pattern_mm,
    }))
}

fn decode_dxf_insert(pairs: &[(i32, &str)]) -> Result<Option<DxfBlockInsert>, IoError> {
    let mut block_name: Option<String> = None;
    let mut layer = "0".to_string();
    let mut px = 0.0_f64;
    let mut py = 0.0_f64;
    let mut sx = 1.0_f64;
    let mut sy = 1.0_f64;
    let mut rot = 0.0_f64;
    for &(c, v) in pairs {
        match c {
            2 => block_name = Some(v.to_string()),
            8 => layer = v.to_string(),
            10 => px = parse_dxf_f64(v, "INSERT x")?,
            20 => py = parse_dxf_f64(v, "INSERT y")?,
            41 => sx = parse_dxf_f64(v, "INSERT sx")?,
            42 => sy = parse_dxf_f64(v, "INSERT sy")?,
            50 => rot = parse_dxf_f64(v, "INSERT rotation")?,
            _ => {}
        }
    }
    Ok(block_name.map(|b| DxfBlockInsert {
        block_name: b,
        layer,
        position: [px, py],
        scale: [sx, sy],
        rotation_deg: rot,
    }))
}

fn decode_dxf_doc_entity(ent: &RawEntity<'_>) -> Result<Option<DxfEntity>, IoError> {
    let layer = ent
        .pairs
        .iter()
        .find(|&&(c, _)| c == 8)
        .map_or_else(|| "0".to_string(), |&(_, v)| v.to_string());

    if ent.kind.eq_ignore_ascii_case("LINE") {
        let mut x0 = None;
        let mut y0 = None;
        let mut x1 = None;
        let mut y1 = None;
        for &(c, v) in &ent.pairs {
            match c {
                10 => x0 = Some(parse_dxf_f64(v, "LINE x0")?),
                20 => y0 = Some(parse_dxf_f64(v, "LINE y0")?),
                11 => x1 = Some(parse_dxf_f64(v, "LINE x1")?),
                21 => y1 = Some(parse_dxf_f64(v, "LINE y1")?),
                _ => {}
            }
        }
        let start = [
            x0.ok_or_else(|| dxf_missing("LINE", 10))?,
            y0.ok_or_else(|| dxf_missing("LINE", 20))?,
        ];
        let end = [
            x1.ok_or_else(|| dxf_missing("LINE", 11))?,
            y1.ok_or_else(|| dxf_missing("LINE", 21))?,
        ];
        Ok(Some(DxfEntity::Line { layer, start, end }))
    } else if ent.kind.eq_ignore_ascii_case("CIRCLE") {
        let mut cx = None;
        let mut cy = None;
        let mut r = None;
        for &(c, v) in &ent.pairs {
            match c {
                10 => cx = Some(parse_dxf_f64(v, "CIRCLE cx")?),
                20 => cy = Some(parse_dxf_f64(v, "CIRCLE cy")?),
                40 => r = Some(parse_dxf_f64(v, "CIRCLE radius")?),
                _ => {}
            }
        }
        let center = [
            cx.ok_or_else(|| dxf_missing("CIRCLE", 10))?,
            cy.ok_or_else(|| dxf_missing("CIRCLE", 20))?,
        ];
        let radius = r.ok_or_else(|| dxf_missing("CIRCLE", 40))?;
        Ok(Some(DxfEntity::Circle {
            layer,
            center,
            radius,
        }))
    } else if ent.kind.eq_ignore_ascii_case("ARC") {
        let mut cx = None;
        let mut cy = None;
        let mut r = None;
        let mut a0_deg = None;
        let mut a1_deg = None;
        for &(c, v) in &ent.pairs {
            match c {
                10 => cx = Some(parse_dxf_f64(v, "ARC cx")?),
                20 => cy = Some(parse_dxf_f64(v, "ARC cy")?),
                40 => r = Some(parse_dxf_f64(v, "ARC radius")?),
                50 => a0_deg = Some(parse_dxf_f64(v, "ARC start_angle")?),
                51 => a1_deg = Some(parse_dxf_f64(v, "ARC end_angle")?),
                _ => {}
            }
        }
        let center = [
            cx.ok_or_else(|| dxf_missing("ARC", 10))?,
            cy.ok_or_else(|| dxf_missing("ARC", 20))?,
        ];
        let radius = r.ok_or_else(|| dxf_missing("ARC", 40))?;
        let start_angle_rad = a0_deg.ok_or_else(|| dxf_missing("ARC", 50))?.to_radians();
        let end_angle_rad = a1_deg.ok_or_else(|| dxf_missing("ARC", 51))?.to_radians();
        let mut sweep_rad = (end_angle_rad - start_angle_rad).rem_euclid(TAU);
        if sweep_rad <= 1e-12 {
            sweep_rad = TAU;
        }
        Ok(Some(DxfEntity::Arc {
            layer,
            center,
            radius,
            start_angle_rad,
            sweep_rad,
        }))
    } else if ent.kind.eq_ignore_ascii_case("SPLINE") {
        let mut closed = Vec::new();
        let mut open = Vec::new();
        decode_dxf_spline(&ent.pairs, &mut closed, &mut open)?;
        if let Some(ProfileSegment2d::Nurbs(curve)) = open.into_iter().next().or_else(|| {
            closed
                .into_iter()
                .next()
                .and_then(|lp| lp.segments.into_iter().next())
        }) {
            Ok(Some(DxfEntity::Spline { layer, curve }))
        } else {
            Ok(None)
        }
    } else if ent.kind.eq_ignore_ascii_case("LWPOLYLINE") {
        let (closed, vertices) = parse_lwpolyline_vertices(&ent.pairs)?;
        Ok(Some(DxfEntity::LwPolyline {
            layer,
            closed,
            vertices,
        }))
    } else {
        Ok(None)
    }
}

fn parse_lwpolyline_vertices(pairs: &[(i32, &str)]) -> Result<(bool, Vec<DxfLwVertex>), IoError> {
    let mut is_closed = false;
    let mut verts: Vec<DxfLwVertex> = Vec::new();
    let mut cur_x: Option<f64> = None;
    let mut cur_y: Option<f64> = None;
    let mut cur_bulge = 0.0_f64;

    for &(c, v) in pairs {
        match c {
            70 => {
                let flags: u32 = v.parse().map_err(|_| IoError::Parse {
                    format: "DXF".to_string(),
                    message: format!("invalid LWPOLYLINE flags '{v}'"),
                })?;
                is_closed = (flags & 1) != 0;
            }
            10 => {
                if let (Some(x), Some(y)) = (cur_x, cur_y) {
                    verts.push(DxfLwVertex {
                        point: [x, y],
                        bulge: cur_bulge,
                    });
                    cur_bulge = 0.0;
                    cur_y = None;
                } else if cur_x.is_some() {
                    return Err(IoError::Parse {
                        format: "DXF".to_string(),
                        message: "LWPOLYLINE vertex missing Y coordinate (20)".to_string(),
                    });
                }
                cur_x = Some(parse_dxf_f64(v, "LWPOLYLINE x")?);
            }
            20 => cur_y = Some(parse_dxf_f64(v, "LWPOLYLINE y")?),
            42 => cur_bulge = parse_dxf_f64(v, "LWPOLYLINE bulge")?,
            _ => {}
        }
    }
    if let (Some(x), Some(y)) = (cur_x, cur_y) {
        verts.push(DxfLwVertex {
            point: [x, y],
            bulge: cur_bulge,
        });
    } else if cur_x.is_some() {
        return Err(IoError::Parse {
            format: "DXF".to_string(),
            message: "trailing LWPOLYLINE vertex missing Y coordinate (20)".to_string(),
        });
    }
    Ok((is_closed, verts))
}

/// Configuration options controlling true-arc DXF 2D profile export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxfExportConfig {
    /// DXF layer name written to group code `8`.
    pub layer: String,
    /// Unit metadata recorded in `$INSUNITS` and `$MEASUREMENT`.
    pub unit: IoUnit,
}

impl Default for DxfExportConfig {
    #[inline]
    fn default() -> Self {
        Self {
            layer: "0".to_string(),
            unit: IoUnit::Millimetre,
        }
    }
}

/// Exports 2D [`Profile2d`] boundaries as true-arc ASCII DXF entities (`LINE`, `CIRCLE`, `ARC`, `SPLINE`).
pub fn export_dxf_profiles(
    profiles: &[Profile2d],
    cfg: &DxfExportConfig,
) -> Result<String, IoError> {
    let layer = sanitize_dxf_layer(&cfg.layer);
    let (insunits, measurement) = match cfg.unit {
        IoUnit::Millimetre => (4, 1),
        IoUnit::Metre => (6, 1),
        IoUnit::Inch => (1, 0),
    };

    let mut out = String::with_capacity(1024 + profiles.len() * 1024);
    out.push_str("0\nSECTION\n2\nHEADER\n");
    out.push_str("9\n$ACADVER\n1\nAC1015\n");
    out.push_str(&format!("9\n$INSUNITS\n70\n{insunits}\n"));
    out.push_str(&format!("9\n$MEASUREMENT\n70\n{measurement}\n"));
    out.push_str("0\nENDSEC\n");

    out.push_str("0\nSECTION\n2\nTABLES\n0\nTABLE\n2\nLAYER\n70\n1\n");
    out.push_str(&format!(
        "0\nLAYER\n2\n{layer}\n70\n0\n62\n7\n6\nCONTINUOUS\n"
    ));
    out.push_str("0\nENDTAB\n0\nENDSEC\n");

    out.push_str("0\nSECTION\n2\nENTITIES\n");

    for profile in profiles {
        let norm = profile.validate_and_normalize()?;
        for loop_2d in std::iter::once(&norm.outer).chain(norm.holes.iter()) {
            for seg in &loop_2d.segments {
                write_dxf_segment(&mut out, seg, &layer)?;
            }
        }
    }

    out.push_str("0\nENDSEC\n0\nEOF\n");
    Ok(out)
}

/// Imports true-arc DXF geometry (`LINE`, `ARC`, `CIRCLE`, `SPLINE`, and bulged `LWPOLYLINE`)
/// and chains closed loops into nested [`Profile2d`] shapes.
pub fn import_dxf_profiles(input: &str) -> Result<Vec<Profile2d>, IoError> {
    let pairs = parse_dxf_pairs(input)?;
    let (closed_from_entities, open_segs) = parse_dxf_entities(&pairs)?;

    let mut all_loops = closed_from_entities;
    if !open_segs.is_empty() {
        let chained = chain_open_segments(open_segs)?;
        all_loops.extend(chained);
    }

    if all_loops.is_empty() {
        return Ok(Vec::new());
    }

    build_nested_profiles(all_loops)
}

fn write_dxf_segment(out: &mut String, seg: &ProfileSegment2d, layer: &str) -> Result<(), IoError> {
    match seg {
        ProfileSegment2d::Line { start, end } => {
            out.push_str("0\nLINE\n8\n");
            out.push_str(layer);
            out.push_str("\n10\n");
            out.push_str(&fmt_f64(start[0]));
            out.push_str("\n20\n");
            out.push_str(&fmt_f64(start[1]));
            out.push_str("\n30\n0.0\n11\n");
            out.push_str(&fmt_f64(end[0]));
            out.push_str("\n21\n");
            out.push_str(&fmt_f64(end[1]));
            out.push_str("\n31\n0.0\n");
        }
        ProfileSegment2d::Circle { center, radius, .. } => {
            write_dxf_circle(out, *center, *radius, layer);
        }
        ProfileSegment2d::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => {
            if (sweep.abs() - TAU).abs() <= 1e-9 {
                write_dxf_circle(out, *center, *radius, layer);
            } else {
                // DXF ARC always runs counter-clockwise from start_deg (50) to end_deg (51).
                let (a_start, a_end) = if *sweep >= 0.0 {
                    (*start_angle, *start_angle + *sweep)
                } else {
                    (*start_angle + *sweep, *start_angle)
                };
                let deg_start = normalize_deg(a_start.to_degrees());
                let deg_end = normalize_deg(a_end.to_degrees());

                out.push_str("0\nARC\n8\n");
                out.push_str(layer);
                out.push_str("\n10\n");
                out.push_str(&fmt_f64(center[0]));
                out.push_str("\n20\n");
                out.push_str(&fmt_f64(center[1]));
                out.push_str("\n30\n0.0\n40\n");
                out.push_str(&fmt_f64(*radius));
                out.push_str("\n50\n");
                out.push_str(&fmt_f64(deg_start));
                out.push_str("\n51\n");
                out.push_str(&fmt_f64(deg_end));
                out.push('\n');
            }
        }
        ProfileSegment2d::Nurbs(nc) => {
            let ctrl_h = nc.control_points();
            let knots = nc.knots();
            let is_rational = ctrl_h.iter().any(|&[_, _, w]| (w - 1.0).abs() > 1e-12);
            let flags = 8u32 | if is_rational { 4u32 } else { 0u32 };

            out.push_str("0\nSPLINE\n8\n");
            out.push_str(layer);
            out.push_str(&format!(
                "\n70\n{flags}\n71\n{}\n72\n{}\n73\n{}\n74\n0\n",
                nc.degree(),
                knots.len(),
                ctrl_h.len()
            ));
            for &k in knots {
                out.push_str("40\n");
                out.push_str(&fmt_f64(k));
                out.push('\n');
            }
            if is_rational {
                for &[_, _, w] in ctrl_h {
                    out.push_str("41\n");
                    out.push_str(&fmt_f64(w));
                    out.push('\n');
                }
            }
            for &[wx, wy, w] in ctrl_h {
                if !w.is_finite() || w <= 0.0 {
                    return Err(IoError::InvalidInput(
                        "NURBS spline control point has non-positive weight".to_string(),
                    ));
                }
                out.push_str("10\n");
                out.push_str(&fmt_f64(wx / w));
                out.push_str("\n20\n");
                out.push_str(&fmt_f64(wy / w));
                out.push_str("\n30\n0.0\n");
            }
        }
    }
    Ok(())
}

fn write_dxf_circle(out: &mut String, center: [f64; 2], radius: f64, layer: &str) {
    out.push_str("0\nCIRCLE\n8\n");
    out.push_str(layer);
    out.push_str("\n10\n");
    out.push_str(&fmt_f64(center[0]));
    out.push_str("\n20\n");
    out.push_str(&fmt_f64(center[1]));
    out.push_str("\n30\n0.0\n40\n");
    out.push_str(&fmt_f64(radius));
    out.push('\n');
}

fn sanitize_dxf_layer(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .map(|c| if c == '\n' || c == '\r' { '_' } else { c })
        .collect();
    if cleaned.is_empty() {
        "0".to_string()
    } else {
        cleaned
    }
}

fn normalize_deg(deg: f64) -> f64 {
    let wrapped = deg.rem_euclid(360.0);
    if wrapped >= 360.0 - 1e-13 || wrapped.abs() < 1e-13 {
        0.0
    } else {
        canon_f64(wrapped)
    }
}

fn parse_dxf_pairs(input: &str) -> Result<Vec<(i32, &str)>, IoError> {
    let mut lines = input.lines().enumerate();
    let mut pairs = Vec::new();
    while let Some((line_idx, code_raw)) = lines.next() {
        let code_trimmed = code_raw.trim();
        let Some((_, val_raw)) = lines.next() else {
            if code_trimmed.is_empty() {
                break;
            }
            return Err(IoError::Parse {
                format: "DXF".to_string(),
                message: format!("line {}: truncated DXF group code/value pair", line_idx + 1),
            });
        };
        let code: i32 = code_trimmed.parse().map_err(|_| IoError::Parse {
            format: "DXF".to_string(),
            message: format!(
                "line {}: invalid DXF group code '{code_trimmed}'",
                line_idx + 1
            ),
        })?;
        pairs.push((code, val_raw.trim()));
    }
    Ok(pairs)
}

#[derive(Debug, Default)]
struct RawEntity<'a> {
    kind: &'a str,
    pairs: Vec<(i32, &'a str)>,
}

fn parse_dxf_entities(
    pairs: &[(i32, &str)],
) -> Result<(Vec<ProfileLoop2d>, Vec<ProfileSegment2d>), IoError> {
    let has_sections = pairs
        .iter()
        .any(|&(c, v)| c == 0 && v.eq_ignore_ascii_case("SECTION"));
    let mut in_entities = !has_sections;
    let mut expecting_section_name = false;

    let mut raw_entities: Vec<RawEntity<'_>> = Vec::new();
    let mut current: Option<RawEntity<'_>> = None;

    for &(code, val) in pairs {
        if has_sections {
            if code == 0 && val.eq_ignore_ascii_case("SECTION") {
                if let Some(ent) = current.take() {
                    raw_entities.push(ent);
                }
                expecting_section_name = true;
                continue;
            }
            if expecting_section_name {
                expecting_section_name = false;
                if code == 2 {
                    in_entities = val.eq_ignore_ascii_case("ENTITIES");
                    continue;
                }
            }
            if code == 0 && (val.eq_ignore_ascii_case("ENDSEC") || val.eq_ignore_ascii_case("EOF"))
            {
                if let Some(ent) = current.take() {
                    raw_entities.push(ent);
                }
                in_entities = false;
                continue;
            }
            if !in_entities {
                continue;
            }
        } else if code == 0 && val.eq_ignore_ascii_case("EOF") {
            break;
        }

        if code == 0 {
            if let Some(ent) = current.take() {
                raw_entities.push(ent);
            }
            current = Some(RawEntity {
                kind: val,
                pairs: Vec::new(),
            });
        } else if let Some(ent) = current.as_mut() {
            ent.pairs.push((code, val));
        }
    }
    if let Some(ent) = current {
        raw_entities.push(ent);
    }

    let mut closed_loops = Vec::new();
    let mut open_segs = Vec::new();
    for ent in raw_entities {
        decode_dxf_entity(ent, &mut closed_loops, &mut open_segs)?;
    }

    Ok((closed_loops, open_segs))
}

fn decode_dxf_entity(
    ent: RawEntity<'_>,
    closed_loops: &mut Vec<ProfileLoop2d>,
    open_segs: &mut Vec<ProfileSegment2d>,
) -> Result<(), IoError> {
    if ent.kind.eq_ignore_ascii_case("LINE") {
        let mut x0 = None;
        let mut y0 = None;
        let mut x1 = None;
        let mut y1 = None;
        for (c, v) in ent.pairs {
            match c {
                10 => x0 = Some(parse_dxf_f64(v, "LINE x0")?),
                20 => y0 = Some(parse_dxf_f64(v, "LINE y0")?),
                11 => x1 = Some(parse_dxf_f64(v, "LINE x1")?),
                21 => y1 = Some(parse_dxf_f64(v, "LINE y1")?),
                _ => {}
            }
        }
        let start = [
            x0.ok_or_else(|| dxf_missing("LINE", 10))?,
            y0.ok_or_else(|| dxf_missing("LINE", 20))?,
        ];
        let end = [
            x1.ok_or_else(|| dxf_missing("LINE", 11))?,
            y1.ok_or_else(|| dxf_missing("LINE", 21))?,
        ];
        if dist2(start, end) > SNAP_MIN_GAP {
            open_segs.push(ProfileSegment2d::Line { start, end });
        }
    } else if ent.kind.eq_ignore_ascii_case("CIRCLE") {
        let mut cx = None;
        let mut cy = None;
        let mut r = None;
        for (c, v) in ent.pairs {
            match c {
                10 => cx = Some(parse_dxf_f64(v, "CIRCLE cx")?),
                20 => cy = Some(parse_dxf_f64(v, "CIRCLE cy")?),
                40 => r = Some(parse_dxf_f64(v, "CIRCLE radius")?),
                _ => {}
            }
        }
        let center = [
            cx.ok_or_else(|| dxf_missing("CIRCLE", 10))?,
            cy.ok_or_else(|| dxf_missing("CIRCLE", 20))?,
        ];
        let radius = r.ok_or_else(|| dxf_missing("CIRCLE", 40))?;
        closed_loops.push(ProfileLoop2d::circle(center, radius)?);
    } else if ent.kind.eq_ignore_ascii_case("ARC") {
        let mut cx = None;
        let mut cy = None;
        let mut r = None;
        let mut a0_deg = None;
        let mut a1_deg = None;
        for (c, v) in ent.pairs {
            match c {
                10 => cx = Some(parse_dxf_f64(v, "ARC cx")?),
                20 => cy = Some(parse_dxf_f64(v, "ARC cy")?),
                40 => r = Some(parse_dxf_f64(v, "ARC radius")?),
                50 => a0_deg = Some(parse_dxf_f64(v, "ARC start_angle")?),
                51 => a1_deg = Some(parse_dxf_f64(v, "ARC end_angle")?),
                _ => {}
            }
        }
        let center = [
            cx.ok_or_else(|| dxf_missing("ARC", 10))?,
            cy.ok_or_else(|| dxf_missing("ARC", 20))?,
        ];
        let radius = r.ok_or_else(|| dxf_missing("ARC", 40))?;
        let start_deg = a0_deg.ok_or_else(|| dxf_missing("ARC", 50))?;
        let end_deg = a1_deg.ok_or_else(|| dxf_missing("ARC", 51))?;
        let start_angle = start_deg.to_radians();
        let end_angle = end_deg.to_radians();
        let sweep = (end_angle - start_angle).rem_euclid(TAU);
        if sweep <= 1e-12 || (sweep - TAU).abs() <= 1e-12 {
            closed_loops.push(ProfileLoop2d::circle(center, radius)?);
        } else {
            open_segs.push(ProfileSegment2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            });
        }
    } else if ent.kind.eq_ignore_ascii_case("SPLINE") {
        decode_dxf_spline(&ent.pairs, closed_loops, open_segs)?;
    } else if ent.kind.eq_ignore_ascii_case("LWPOLYLINE") {
        decode_dxf_lwpolyline(&ent.pairs, open_segs)?;
    }
    Ok(())
}

fn decode_dxf_spline(
    pairs: &[(i32, &str)],
    closed_loops: &mut Vec<ProfileLoop2d>,
    open_segs: &mut Vec<ProfileSegment2d>,
) -> Result<(), IoError> {
    let mut degree: Option<usize> = None;
    let mut knots: Vec<f64> = Vec::new();
    let mut weights: Vec<f64> = Vec::new();
    let mut ctrl_pts: Vec<[f64; 2]> = Vec::new();
    let mut pending_x: Option<f64> = None;

    for &(c, v) in pairs {
        match c {
            71 => {
                degree = Some(v.parse().map_err(|_| IoError::Parse {
                    format: "DXF".to_string(),
                    message: format!("invalid SPLINE degree '{v}'"),
                })?);
            }
            40 => knots.push(parse_dxf_f64(v, "SPLINE knot")?),
            41 => weights.push(parse_dxf_f64(v, "SPLINE weight")?),
            10 => {
                if pending_x.is_some() {
                    return Err(IoError::Parse {
                        format: "DXF".to_string(),
                        message: "SPLINE control point missing Y coordinate (20)".to_string(),
                    });
                }
                pending_x = Some(parse_dxf_f64(v, "SPLINE ctrl_x")?);
            }
            20 => {
                let x = pending_x.take().ok_or_else(|| IoError::Parse {
                    format: "DXF".to_string(),
                    message: "SPLINE Y coordinate (20) without preceding X (10)".to_string(),
                })?;
                let y = parse_dxf_f64(v, "SPLINE ctrl_y")?;
                ctrl_pts.push([x, y]);
            }
            _ => {}
        }
    }
    if pending_x.is_some() {
        return Err(IoError::Parse {
            format: "DXF".to_string(),
            message: "trailing SPLINE control point missing Y coordinate (20)".to_string(),
        });
    }

    let deg = degree.ok_or_else(|| dxf_missing("SPLINE", 71))?;
    if ctrl_pts.is_empty() {
        return Err(IoError::Parse {
            format: "DXF".to_string(),
            message: "SPLINE contains no control points (only fit-point splines unsupported)"
                .to_string(),
        });
    }
    if weights.is_empty() {
        weights.resize(ctrl_pts.len(), 1.0);
    } else if weights.len() != ctrl_pts.len() {
        return Err(IoError::Parse {
            format: "DXF".to_string(),
            message: format!(
                "SPLINE weight count ({}) != control point count ({})",
                weights.len(),
                ctrl_pts.len()
            ),
        });
    }

    let nc = NurbsCurve2d::from_cartesian_weights(deg, knots, &ctrl_pts, &weights)?;
    let seg = ProfileSegment2d::Nurbs(nc);
    let p0 = seg.start_point()?;
    let p1 = seg.end_point()?;
    if dist2(p0, p1) <= 1e-9 {
        closed_loops.push(ProfileLoop2d::from_segments(vec![seg])?);
    } else {
        open_segs.push(seg);
    }
    Ok(())
}

fn decode_dxf_lwpolyline(
    pairs: &[(i32, &str)],
    open_segs: &mut Vec<ProfileSegment2d>,
) -> Result<(), IoError> {
    #[derive(Clone, Copy)]
    struct LwVert {
        pt: [f64; 2],
        bulge: f64,
    }

    let mut is_closed = false;
    let mut verts: Vec<LwVert> = Vec::new();
    let mut cur_x: Option<f64> = None;
    let mut cur_y: Option<f64> = None;
    let mut cur_bulge = 0.0_f64;

    for &(c, v) in pairs {
        match c {
            70 => {
                let flags: u32 = v.parse().map_err(|_| IoError::Parse {
                    format: "DXF".to_string(),
                    message: format!("invalid LWPOLYLINE flags '{v}'"),
                })?;
                is_closed = (flags & 1) != 0;
            }
            10 => {
                if let (Some(x), Some(y)) = (cur_x, cur_y) {
                    verts.push(LwVert {
                        pt: [x, y],
                        bulge: cur_bulge,
                    });
                    cur_bulge = 0.0;
                    cur_y = None;
                } else if cur_x.is_some() {
                    return Err(IoError::Parse {
                        format: "DXF".to_string(),
                        message: "LWPOLYLINE vertex missing Y coordinate (20)".to_string(),
                    });
                }
                cur_x = Some(parse_dxf_f64(v, "LWPOLYLINE x")?);
            }
            20 => {
                cur_y = Some(parse_dxf_f64(v, "LWPOLYLINE y")?);
            }
            42 => {
                cur_bulge = parse_dxf_f64(v, "LWPOLYLINE bulge")?;
            }
            _ => {}
        }
    }
    if let (Some(x), Some(y)) = (cur_x, cur_y) {
        verts.push(LwVert {
            pt: [x, y],
            bulge: cur_bulge,
        });
    } else if cur_x.is_some() {
        return Err(IoError::Parse {
            format: "DXF".to_string(),
            message: "trailing LWPOLYLINE vertex missing Y coordinate (20)".to_string(),
        });
    }

    if verts.len() < 2 {
        return Ok(());
    }

    let edge_count = if is_closed {
        verts.len()
    } else {
        verts.len() - 1
    };
    for i in 0..edge_count {
        let a = verts[i];
        let b = verts[(i + 1) % verts.len()];
        let dx = b.pt[0] - a.pt[0];
        let dy = b.pt[1] - a.pt[1];
        let chord = dx.hypot(dy);
        if chord <= SNAP_MIN_GAP {
            continue;
        }
        if a.bulge.abs() <= 1e-12 {
            open_segs.push(ProfileSegment2d::Line {
                start: a.pt,
                end: b.pt,
            });
        } else {
            let bul = a.bulge;
            let h = 0.5 * chord;
            let ux = dx / chord;
            let uy = dy / chord;
            let nx = -uy;
            let ny = ux;
            let offset = h * (1.0 - bul * bul) / (2.0 * bul);
            let cx = 0.5 * (a.pt[0] + b.pt[0]) + offset * nx;
            let cy = 0.5 * (a.pt[1] + b.pt[1]) + offset * ny;
            let radius = h * (1.0 + bul * bul) / (2.0 * bul.abs());
            let start_angle = (a.pt[1] - cy).atan2(a.pt[0] - cx);
            let sweep = 4.0 * bul.atan();
            open_segs.push(ProfileSegment2d::Arc {
                center: [canon_f64(cx), canon_f64(cy)],
                radius,
                start_angle,
                sweep,
            });
        }
    }

    Ok(())
}

fn chain_open_segments(segs: Vec<ProfileSegment2d>) -> Result<Vec<ProfileLoop2d>, IoError> {
    let n = segs.len();
    let mut ends = Vec::with_capacity(n);
    let mut buckets: BTreeMap<[i64; 2], Vec<(usize, bool)>> = BTreeMap::new();

    for (idx, seg) in segs.iter().enumerate() {
        let s = seg.start_point()?;
        let e = seg.end_point()?;
        ends.push((s, e));
        buckets.entry(quant_2d(s)).or_default().push((idx, true));
        buckets.entry(quant_2d(e)).or_default().push((idx, false));
    }

    let mut used = vec![false; n];
    let mut loops = Vec::new();

    for start_idx in 0..n {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;
        let mut chain = vec![segs[start_idx].clone()];
        let loop_start = ends[start_idx].0;
        let mut curr_end = ends[start_idx].1;

        while dist2(curr_end, loop_start) > CHAIN_TOL {
            let Some((next_idx, forward)) = find_next_segment(curr_end, &ends, &used, &buckets)?
            else {
                return Err(IoError::Parse {
                    format: "DXF".to_string(),
                    message: format!(
                        "unclosed 2D DXF contour ending at [{:.6}, {:.6}]",
                        curr_end[0], curr_end[1]
                    ),
                });
            };
            used[next_idx] = true;
            let (seg, next_end) = if forward {
                (segs[next_idx].clone(), ends[next_idx].1)
            } else {
                (segs[next_idx].reversed(), ends[next_idx].0)
            };
            chain.push(seg);
            curr_end = next_end;
        }

        snap_chain_gaps(&mut chain)?;
        loops.push(ProfileLoop2d::from_segments(chain)?);
    }

    Ok(loops)
}

fn find_next_segment(
    pt: [f64; 2],
    ends: &[([f64; 2], [f64; 2])],
    used: &[bool],
    buckets: &BTreeMap<[i64; 2], Vec<(usize, bool)>>,
) -> Result<Option<(usize, bool)>, IoError> {
    let base = quant_2d(pt);
    let mut best: Option<(f64, usize, bool)> = None;

    for dx in -1..=1 {
        for dy in -1..=1 {
            let key = [base[0] + dx, base[1] + dy];
            if let Some(candidates) = buckets.get(&key) {
                for &(idx, forward) in candidates {
                    if used[idx] {
                        continue;
                    }
                    let cand_pt = if forward { ends[idx].0 } else { ends[idx].1 };
                    let d = dist2(pt, cand_pt);
                    if d <= CHAIN_TOL {
                        match best {
                            None => best = Some((d, idx, forward)),
                            Some((bd, b_idx, _))
                                if d < bd - 1e-15 || ((d - bd).abs() <= 1e-15 && idx < b_idx) =>
                            {
                                best = Some((d, idx, forward));
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    Ok(best.map(|(_, idx, fwd)| (idx, fwd)))
}

fn snap_chain_gaps(chain: &mut [ProfileSegment2d]) -> Result<(), IoError> {
    let m = chain.len();
    if m < 2 {
        return Ok(());
    }
    for i in 0..m {
        let next = (i + 1) % m;
        let end_p = chain[i].end_point()?;
        let start_p = chain[next].start_point()?;
        let gap = dist2(end_p, start_p);
        if gap > SNAP_MIN_GAP && gap <= CHAIN_TOL {
            let cur_is_line = matches!(chain[i], ProfileSegment2d::Line { .. });
            let next_is_line = matches!(chain[next], ProfileSegment2d::Line { .. });
            if cur_is_line && next_is_line {
                let mid = [0.5 * (end_p[0] + start_p[0]), 0.5 * (end_p[1] + start_p[1])];
                if let ProfileSegment2d::Line { end, .. } = &mut chain[i] {
                    *end = mid;
                }
                if let ProfileSegment2d::Line { start, .. } = &mut chain[next] {
                    *start = mid;
                }
            } else if cur_is_line {
                if let ProfileSegment2d::Line { end, .. } = &mut chain[i] {
                    *end = start_p;
                }
            } else if next_is_line && let ProfileSegment2d::Line { start, .. } = &mut chain[next] {
                *start = end_p;
            }
        }
    }
    Ok(())
}

pub(crate) fn build_nested_profiles(loops: Vec<ProfileLoop2d>) -> Result<Vec<Profile2d>, IoError> {
    let mut with_areas: Vec<(f64, ProfileLoop2d)> = Vec::with_capacity(loops.len());
    for lp in loops {
        let area = lp.signed_area()?.abs();
        with_areas.push((area, lp));
    }
    with_areas.sort_by(|a, b| b.0.total_cmp(&a.0));

    let ordered: Vec<ProfileLoop2d> = with_areas.into_iter().map(|(_, lp)| lp).collect();
    let n = ordered.len();
    let mut parent: Vec<Option<usize>> = vec![None; n];

    for i in 0..n {
        let probe = loop_interior_probe(&ordered[i])?;
        for j in (0..i).rev() {
            if loop_contains_point(&ordered[j], probe)? {
                parent[i] = Some(j);
                break;
            }
        }
    }

    let mut depth = vec![0usize; n];
    for i in 0..n {
        if let Some(p) = parent[i] {
            depth[i] = depth[p] + 1;
        }
    }

    let mut profiles = Vec::new();
    for i in 0..n {
        if depth[i].is_multiple_of(2) {
            let mut holes = Vec::new();
            for j in (i + 1)..n {
                if parent[j] == Some(i) {
                    holes.push(ordered[j].clone());
                }
            }
            profiles.push(Profile2d::xy(ordered[i].clone(), holes)?);
        }
    }
    Ok(profiles)
}

fn loop_interior_probe(lp: &ProfileLoop2d) -> Result<[f64; 2], IoError> {
    let first = lp.segments.first().ok_or_else(|| IoError::Parse {
        format: "DXF".to_string(),
        message: "empty loop encountered during nesting".to_string(),
    })?;
    let (t0, t1) = first.domain();
    Ok(first.eval(0.5 * (t0 + t1))?)
}

fn loop_contains_point(lp: &ProfileLoop2d, pt: [f64; 2]) -> Result<bool, IoError> {
    if let [ProfileSegment2d::Circle { center, radius, .. }] = lp.segments.as_slice() {
        let d = (pt[0] - center[0]).hypot(pt[1] - center[1]);
        return Ok(d < *radius - 1e-10);
    }

    let poly = sample_loop_polygon(lp)?;
    if poly.len() < 3 {
        return Ok(false);
    }
    let mut inside = false;
    let m = poly.len();
    for i in 0..m {
        let a = poly[i];
        let b = poly[(i + 1) % m];
        let cond_a = a[1] > pt[1];
        let cond_b = b[1] > pt[1];
        if cond_a != cond_b {
            let x_int = a[0] + (pt[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if pt[0] < x_int {
                inside = !inside;
            }
        }
    }
    Ok(inside)
}

fn sample_loop_polygon(lp: &ProfileLoop2d) -> Result<Vec<[f64; 2]>, IoError> {
    let mut pts = Vec::new();
    for seg in &lp.segments {
        match seg {
            ProfileSegment2d::Line { start, .. } => pts.push(*start),
            ProfileSegment2d::Arc { sweep, .. } => {
                let divs = ((sweep.abs() / (PI / 32.0)).ceil() as usize).clamp(8, 256);
                let (t0, t1) = seg.domain();
                for k in 0..divs {
                    let t = t0 + (t1 - t0) * (k as f64) / (divs as f64);
                    pts.push(seg.eval(t)?);
                }
            }
            ProfileSegment2d::Circle { .. } => {
                let divs = 64usize;
                for k in 0..divs {
                    pts.push(seg.eval((k as f64) / (divs as f64))?);
                }
            }
            ProfileSegment2d::Nurbs(nc) => {
                let (t0, t1) = nc.domain();
                let divs = (nc.knots().len() * 12).clamp(24, 256);
                for k in 0..divs {
                    let t = t0 + (t1 - t0) * (k as f64) / (divs as f64);
                    pts.push(nc.eval(t.clamp(t0, t1))?);
                }
            }
        }
    }
    Ok(pts)
}

#[inline]
fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

#[inline]
fn quant_2d(p: [f64; 2]) -> [i64; 2] {
    [
        (p[0] / BUCKET_SIZE).round() as i64,
        (p[1] / BUCKET_SIZE).round() as i64,
    ]
}

fn parse_dxf_f64(raw: &str, label: &str) -> Result<f64, IoError> {
    let v: f64 = raw.parse().map_err(|_| IoError::Parse {
        format: "DXF".to_string(),
        message: format!("invalid {label} float '{raw}'"),
    })?;
    if !v.is_finite() {
        return Err(IoError::Parse {
            format: "DXF".to_string(),
            message: format!("non-finite {label} float"),
        });
    }
    Ok(canon_f64(v))
}

#[inline]
fn dxf_missing(entity: &str, code: i32) -> IoError {
    IoError::Parse {
        format: "DXF".to_string(),
        message: format!("DXF {entity} missing required group code {code}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dxf_500_entity_roundtrip_preserves_layers_blocks_inserts_and_analytic_circles()
    -> Result<(), IoError> {
        let mut doc = DxfDocument::default();
        doc.linetypes.insert(
            "DASHED".to_string(),
            DxfLinetypeDef {
                name: "DASHED".to_string(),
                description: "Dashed __ __".to_string(),
                pattern_mm: vec![4.0, -2.0],
            },
        );
        doc.linetypes.insert(
            "CENTER".to_string(),
            DxfLinetypeDef {
                name: "CENTER".to_string(),
                description: "Center ____ _ ____".to_string(),
                pattern_mm: vec![6.0, -2.0, 1.0, -2.0],
            },
        );

        let layer_names = ["OUTLINE", "HIDDEN", "CENTER", "HOLES", "BLOCKS"];
        for (idx, &lname) in layer_names.iter().enumerate() {
            let ltype = match idx {
                1 => "DASHED",
                2 => "CENTER",
                _ => "CONTINUOUS",
            };
            doc.layers.insert(
                lname.to_string(),
                DxfLayerDef::new(lname, (idx as i16) + 1, ltype),
            );
        }

        // Define 5 reusable blocks containing analytic circles and lines.
        for b in 0..5usize {
            let bname = format!("FASTENER_{b}");
            doc.blocks.insert(
                bname.clone(),
                DxfBlockDef {
                    name: bname,
                    base_point: [0.0, 0.0],
                    entities: vec![
                        DxfEntity::Circle {
                            layer: "HOLES".to_string(),
                            center: [0.0, 0.0],
                            radius: 3.0 + (b as f64) * 0.5,
                        },
                        DxfEntity::Line {
                            layer: "CENTER".to_string(),
                            start: [-5.0, 0.0],
                            end: [5.0, 0.0],
                        },
                    ],
                },
            );
        }

        // Populate 500 top-level entities: 200 lines, 120 circles, 100 arcs, 30 bulged lwpolylines, 50 inserts.
        for i in 0..200usize {
            let x = (i as f64) * 10.0;
            doc.entities.push(DxfEntity::Line {
                layer: "OUTLINE".to_string(),
                start: [x, 0.0],
                end: [x + 8.0, 5.0],
            });
        }
        for i in 0..120usize {
            let x = (i as f64) * 15.0;
            doc.entities.push(DxfEntity::Circle {
                layer: "HOLES".to_string(),
                center: [x, 25.0],
                radius: 4.5,
            });
        }
        for i in 0..100usize {
            let x = (i as f64) * 12.0;
            doc.entities.push(DxfEntity::Arc {
                layer: "HIDDEN".to_string(),
                center: [x, 50.0],
                radius: 5.0,
                start_angle_rad: 0.0,
                sweep_rad: PI * 0.5,
            });
        }
        for i in 0..30usize {
            let x = (i as f64) * 20.0;
            doc.entities.push(DxfEntity::LwPolyline {
                layer: "OUTLINE".to_string(),
                closed: true,
                vertices: vec![
                    DxfLwVertex {
                        point: [x, 80.0],
                        bulge: 0.0,
                    },
                    DxfLwVertex {
                        point: [x + 10.0, 80.0],
                        bulge: 1.0,
                    },
                    DxfLwVertex {
                        point: [x + 10.0, 90.0],
                        bulge: 0.0,
                    },
                    DxfLwVertex {
                        point: [x, 90.0],
                        bulge: 0.0,
                    },
                ],
            });
        }
        for i in 0..50usize {
            doc.inserts.push(DxfBlockInsert {
                block_name: format!("FASTENER_{}", i % 5),
                layer: "BLOCKS".to_string(),
                position: [(i as f64) * 25.0, 120.0],
                scale: [1.0, 1.0],
                rotation_deg: ((i * 15) % 360) as f64,
            });
        }

        assert_eq!(doc.entities.len() + doc.inserts.len(), 500);

        let dxf_text = export_dxf_document(&doc)?;
        let parsed = import_dxf_document(&dxf_text)?;

        assert_eq!(parsed.layers.len(), doc.layers.len());
        assert_eq!(parsed.linetypes.len(), doc.linetypes.len());
        assert_eq!(parsed.blocks.len(), doc.blocks.len());
        assert_eq!(parsed.entities.len(), doc.entities.len());
        assert_eq!(parsed.inserts.len(), doc.inserts.len());

        let circle_count = parsed
            .entities
            .iter()
            .filter(|e| matches!(e, DxfEntity::Circle { .. }))
            .count();
        let arc_count = parsed
            .entities
            .iter()
            .filter(|e| matches!(e, DxfEntity::Arc { .. }))
            .count();
        let lw_count = parsed
            .entities
            .iter()
            .filter(|e| matches!(e, DxfEntity::LwPolyline { .. }))
            .count();

        // 100% analytic circles & arcs preserved; zero circles tessellated into polylines.
        assert_eq!(circle_count, 120);
        assert_eq!(arc_count, 100);
        assert_eq!(lw_count, 30);

        // Verify bulge value survived round-trip on LWPOLYLINE.
        if let Some(DxfEntity::LwPolyline { vertices, .. }) = parsed
            .entities
            .iter()
            .find(|e| matches!(e, DxfEntity::LwPolyline { .. }))
        {
            assert!((vertices[1].bulge - 1.0).abs() < 1e-12);
        }

        Ok(())
    }
}
