//! Pure-Rust 3MF (3D Manufacturing Format) OPC ZIP reader and writer.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};

use flate2::Compression;
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;

use crate::error::IoError;
use crate::math::{canon_f64, cross3, dot3, fmt_f64, xml_escape, xml_unescape};
use crate::model::{IoColorRgba, IoMesh, IoUnit};

const METHOD_STORED: u16 = 0;
const METHOD_DEFLATED: u16 = 8;
const DOS_TIME_FIXED: u16 = 0x0000;
const DOS_DATE_FIXED: u16 = 0x0021; // 1980-01-01
const ZIP_UTF8_FLAG: u16 = 0x0800;
const ZIP_VERSION: u16 = 20;
pub(crate) const MAX_ZIP_ENTRIES: usize = 4_096;
pub(crate) const MAX_ZIP_TOTAL_BYTES: usize = 512 * 1024 * 1024;
const MAX_ZIP_ENTRY_BYTES: usize = 512 * 1024 * 1024;
const MAX_XML_DEPTH: usize = 128;
const MAX_XML_NODES: usize = 500_000;

const SIG_LOCAL_FILE: u32 = 0x0403_4B50;
const SIG_CENTRAL_DIR: u32 = 0x0201_4B50;
const SIG_EOCD: u32 = 0x0605_4B50;

const CRC32_TABLE: [u32; 256] = make_crc32_table();

const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0usize;
        while bit < 8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    crc ^ 0xFFFF_FFFF
}

/// Configuration options controlling 3MF package export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThreeMfConfig {
    /// Length unit recorded on `<model unit="...">`.
    pub unit: IoUnit,
    /// Document title written as `<metadata name="Title">`.
    pub title: String,
    /// Author or designer written as `<metadata name="Designer">`.
    pub designer: String,
}

impl Default for ThreeMfConfig {
    #[inline]
    fn default() -> Self {
        Self {
            unit: IoUnit::Millimetre,
            title: "calibr_model".to_string(),
            designer: "calibr".to_string(),
        }
    }
}

/// Exports `meshes` as a DEFLATE-compressed 3MF OPC ZIP package.
pub fn export_3mf(meshes: &[IoMesh], cfg: &ThreeMfConfig) -> Result<Vec<u8>, IoError> {
    export_3mf_with_compression(meshes, cfg, true)
}

pub(crate) fn export_3mf_with_compression(
    meshes: &[IoMesh],
    cfg: &ThreeMfConfig,
    use_deflate: bool,
) -> Result<Vec<u8>, IoError> {
    for mesh in meshes {
        mesh.validate()?;
    }

    let model_xml = build_3dmodel_xml(meshes, cfg)?;
    let content_types_xml = "\
<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\n\
  <Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\n\
  <Default Extension=\"model\" ContentType=\"application/vnd.ms-package.3dmanufacturing-3dmodel+xml\"/>\n\
</Types>\n";
    let rels_xml = "\
<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n\
  <Relationship Target=\"/3D/3dmodel.model\" Id=\"rel0\" Type=\"http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel\"/>\n\
</Relationships>\n";

    let mut entries = BTreeMap::new();
    entries.insert("3D/3dmodel.model".to_string(), model_xml.into_bytes());
    entries.insert(
        "[Content_Types].xml".to_string(),
        content_types_xml.as_bytes().to_vec(),
    );
    entries.insert("_rels/.rels".to_string(), rels_xml.as_bytes().to_vec());

    write_zip_entries(&entries, use_deflate)
}

/// Imports a 3MF OPC ZIP package (stored or deflated), returning `(unit, meshes)`.
pub fn import_3mf(bytes: &[u8]) -> Result<(IoUnit, Vec<IoMesh>), IoError> {
    let entries = read_zip_entries(bytes)?;
    let model_path = resolve_model_path_from_rels(&entries)?;
    let model_bytes = entries
        .get(&model_path)
        .or_else(|| entries.get("3D/3dmodel.model"))
        .ok_or_else(|| IoError::Parse {
            format: "3MF".to_string(),
            message: format!("missing 3D model entry '{model_path}' in 3MF archive"),
        })?;
    let xml_str = std::str::from_utf8(model_bytes).map_err(|e| IoError::Parse {
        format: "3MF".to_string(),
        message: format!("3D model XML is not valid UTF-8: {e}"),
    })?;
    parse_3dmodel_xml(xml_str)
}

fn build_3dmodel_xml(meshes: &[IoMesh], cfg: &ThreeMfConfig) -> Result<String, IoError> {
    let unit_str = match cfg.unit {
        IoUnit::Millimetre => "millimeter",
        IoUnit::Metre => "meter",
        IoUnit::Inch => "inch",
    };

    let mut out =
        String::with_capacity(1024usize.saturating_add(meshes.len().saturating_mul(2048)));
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str(&format!(
        "<model unit=\"{unit_str}\" xml:lang=\"en-US\" xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\">\n"
    ));

    if !cfg.title.trim().is_empty() {
        out.push_str("  <metadata name=\"Title\">");
        out.push_str(&xml_escape(cfg.title.trim()));
        out.push_str("</metadata>\n");
    }
    if !cfg.designer.trim().is_empty() {
        out.push_str("  <metadata name=\"Designer\">");
        out.push_str(&xml_escape(cfg.designer.trim()));
        out.push_str("</metadata>\n");
    }

    let mut base_colors: Vec<(String, IoColorRgba)> = Vec::new();
    let mut mesh_color_indices: Vec<Option<usize>> = Vec::with_capacity(meshes.len());
    for mesh in meshes {
        if let Some(c) = mesh.color {
            let idx = base_colors.len();
            base_colors.push((format!("{}_mat", mesh.name), c));
            mesh_color_indices.push(Some(idx));
        } else {
            mesh_color_indices.push(None);
        }
    }

    out.push_str("  <resources>\n");
    if !base_colors.is_empty() {
        out.push_str("    <basematerials id=\"1\">\n");
        for (mat_name, c) in &base_colors {
            let r = (c.r.clamp(0.0, 1.0) * 255.0).round() as u8;
            let g = (c.g.clamp(0.0, 1.0) * 255.0).round() as u8;
            let b = (c.b.clamp(0.0, 1.0) * 255.0).round() as u8;
            let a = (c.a.clamp(0.0, 1.0) * 255.0).round() as u8;
            out.push_str(&format!(
                "      <base name=\"{}\" displaycolor=\"#{r:02X}{g:02X}{b:02X}{a:02X}\"/>\n",
                xml_escape(mat_name)
            ));
        }
        out.push_str("    </basematerials>\n");
    }

    let mut object_ids = Vec::with_capacity(meshes.len());
    for (idx, mesh) in meshes.iter().enumerate() {
        let obj_id = idx + 2;
        object_ids.push(obj_id);
        let mat_attr = match mesh_color_indices.get(idx).copied().flatten() {
            Some(pidx) => format!(" pid=\"1\" pindex=\"{pidx}\""),
            None => String::new(),
        };
        out.push_str(&format!(
            "    <object id=\"{obj_id}\" type=\"model\" name=\"{}\"{mat_attr}>\n",
            xml_escape(&mesh.name)
        ));
        out.push_str("      <mesh>\n        <vertices>\n");
        for &p in &mesh.positions {
            out.push_str("          <vertex x=\"");
            out.push_str(&fmt_f64(p[0]));
            out.push_str("\" y=\"");
            out.push_str(&fmt_f64(p[1]));
            out.push_str("\" z=\"");
            out.push_str(&fmt_f64(p[2]));
            out.push_str("\"/>\n");
        }
        out.push_str("        </vertices>\n        <triangles>\n");
        for &[v1, v2, v3] in &mesh.triangles {
            out.push_str(&format!(
                "          <triangle v1=\"{v1}\" v2=\"{v2}\" v3=\"{v3}\"/>\n"
            ));
        }
        out.push_str("        </triangles>\n      </mesh>\n    </object>\n");
    }

    out.push_str("  </resources>\n  <build>\n");
    for obj_id in object_ids {
        out.push_str(&format!("    <item objectid=\"{obj_id}\"/>\n"));
    }
    out.push_str("  </build>\n</model>\n");
    Ok(out)
}

pub(crate) fn write_zip_entries(
    entries: &BTreeMap<String, Vec<u8>>,
    use_deflate: bool,
) -> Result<Vec<u8>, IoError> {
    struct CdRecord {
        name: String,
        method: u16,
        crc: u32,
        comp_size: u32,
        uncomp_size: u32,
        local_offset: u32,
    }

    let mut out = Vec::new();
    let mut cd_records = Vec::with_capacity(entries.len());

    for (name, data) in entries {
        let name_bytes = name.as_bytes();
        let name_len = u16::try_from(name_bytes.len()).map_err(|_| {
            IoError::InvalidInput(format!("ZIP entry name '{name}' exceeds u16::MAX bytes"))
        })?;
        let uncomp_size = u32::try_from(data.len()).map_err(|_| {
            IoError::InvalidInput(format!("ZIP entry '{name}' exceeds 4 GiB limit"))
        })?;
        let crc = crc32(data);
        let (method, payload): (u16, Vec<u8>) = if use_deflate {
            let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
            encoder.write_all(data).map_err(|e| {
                IoError::InvalidInput(format!("DEFLATE compression failed for '{name}': {e}"))
            })?;
            let deflated = encoder.finish().map_err(|e| {
                IoError::InvalidInput(format!("DEFLATE finish failed for '{name}': {e}"))
            })?;
            (METHOD_DEFLATED, deflated)
        } else {
            (METHOD_STORED, data.clone())
        };
        let comp_size = u32::try_from(payload.len()).map_err(|_| {
            IoError::InvalidInput(format!("compressed ZIP entry '{name}' exceeds 4 GiB limit"))
        })?;
        let local_offset = u32::try_from(out.len()).map_err(|_| {
            IoError::InvalidInput("ZIP archive offset exceeds 4 GiB limit".to_string())
        })?;

        out.extend_from_slice(&SIG_LOCAL_FILE.to_le_bytes());
        out.extend_from_slice(&ZIP_VERSION.to_le_bytes());
        out.extend_from_slice(&ZIP_UTF8_FLAG.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&DOS_TIME_FIXED.to_le_bytes());
        out.extend_from_slice(&DOS_DATE_FIXED.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&comp_size.to_le_bytes());
        out.extend_from_slice(&uncomp_size.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(&payload);

        cd_records.push(CdRecord {
            name: name.clone(),
            method,
            crc,
            comp_size,
            uncomp_size,
            local_offset,
        });
    }

    let cd_offset = u32::try_from(out.len())
        .map_err(|_| IoError::InvalidInput("ZIP central directory exceeds 4 GiB".to_string()))?;
    for rec in &cd_records {
        let name_bytes = rec.name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| IoError::InvalidInput("ZIP entry name exceeds u16::MAX".to_string()))?;
        out.extend_from_slice(&SIG_CENTRAL_DIR.to_le_bytes());
        out.extend_from_slice(&ZIP_VERSION.to_le_bytes());
        out.extend_from_slice(&ZIP_VERSION.to_le_bytes());
        out.extend_from_slice(&ZIP_UTF8_FLAG.to_le_bytes());
        out.extend_from_slice(&rec.method.to_le_bytes());
        out.extend_from_slice(&DOS_TIME_FIXED.to_le_bytes());
        out.extend_from_slice(&DOS_DATE_FIXED.to_le_bytes());
        out.extend_from_slice(&rec.crc.to_le_bytes());
        out.extend_from_slice(&rec.comp_size.to_le_bytes());
        out.extend_from_slice(&rec.uncomp_size.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&rec.local_offset.to_le_bytes());
        out.extend_from_slice(name_bytes);
    }
    let cd_size = u32::try_from(out.len() - cd_offset as usize)
        .map_err(|_| IoError::InvalidInput("ZIP central directory size overflow".to_string()))?;
    let entry_count = u16::try_from(cd_records.len())
        .map_err(|_| IoError::InvalidInput("ZIP entry count exceeds u16::MAX".to_string()))?;

    out.extend_from_slice(&SIG_EOCD.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());

    Ok(out)
}

pub(crate) fn read_zip_entries(bytes: &[u8]) -> Result<BTreeMap<String, Vec<u8>>, IoError> {
    if bytes.len() < 22 {
        return Err(IoError::Parse {
            format: "3MF".to_string(),
            message: "truncated ZIP archive (< 22 bytes)".to_string(),
        });
    }

    let min_pos = bytes.len().saturating_sub(22 + 65_535);
    let mut eocd_pos = None;
    let mut pos = bytes.len() - 22;
    loop {
        if read_u32_le(bytes, pos)? == SIG_EOCD {
            let comment_len = read_u16_le(bytes, pos + 20)? as usize;
            if pos.checked_add(22).and_then(|n| n.checked_add(comment_len)) == Some(bytes.len()) {
                eocd_pos = Some(pos);
                break;
            }
        }
        if pos <= min_pos {
            break;
        }
        pos -= 1;
    }

    let eocd = eocd_pos.ok_or_else(|| IoError::Parse {
        format: "3MF".to_string(),
        message: "missing ZIP End-of-Central-Directory record".to_string(),
    })?;

    let disk_num = read_u16_le(bytes, eocd + 4)?;
    let cd_disk = read_u16_le(bytes, eocd + 6)?;
    let disk_entries = read_u16_le(bytes, eocd + 8)?;
    let total_entries = read_u16_le(bytes, eocd + 10)?;
    if disk_num != 0 || cd_disk != 0 || disk_entries != total_entries {
        return Err(IoError::Parse {
            format: "3MF".to_string(),
            message: "multi-disk ZIP archives are unsupported".to_string(),
        });
    }
    if usize::from(total_entries) > MAX_ZIP_ENTRIES {
        return Err(IoError::AllocationLimitExceeded {
            context: "ZIP archive entry count".to_string(),
            requested: usize::from(total_entries),
            limit: MAX_ZIP_ENTRIES,
        });
    }

    let cd_size = read_u32_le(bytes, eocd + 12)? as usize;
    let cd_offset = read_u32_le(bytes, eocd + 16)? as usize;
    let cd_end = cd_offset
        .checked_add(cd_size)
        .ok_or_else(|| IoError::Parse {
            format: "3MF".to_string(),
            message: "ZIP central directory range overflow".to_string(),
        })?;
    if cd_end > eocd {
        return Err(IoError::Parse {
            format: "3MF".to_string(),
            message: "ZIP central directory extends past EOCD".to_string(),
        });
    }

    let mut entries = BTreeMap::new();
    let mut cumulative_bytes: usize = 0;
    let mut cur = cd_offset;
    for idx in 0..total_entries {
        if entries.len() >= MAX_ZIP_ENTRIES {
            return Err(IoError::AllocationLimitExceeded {
                context: "ZIP archive entry count".to_string(),
                requested: entries.len().saturating_add(1),
                limit: MAX_ZIP_ENTRIES,
            });
        }
        if read_u32_le(bytes, cur)? != SIG_CENTRAL_DIR {
            return Err(IoError::Parse {
                format: "3MF".to_string(),
                message: format!("invalid central directory signature at entry {idx}"),
            });
        }
        let flags = read_u16_le(bytes, cur + 8)?;
        if (flags & 0x0001) != 0 {
            return Err(IoError::Parse {
                format: "3MF".to_string(),
                message: "encrypted 3MF ZIP entries are unsupported".to_string(),
            });
        }
        let method = read_u16_le(bytes, cur + 10)?;
        let expected_crc = read_u32_le(bytes, cur + 16)?;
        let comp_size = read_u32_le(bytes, cur + 20)? as usize;
        let uncomp_size = read_u32_le(bytes, cur + 24)? as usize;
        let name_len = read_u16_le(bytes, cur + 28)? as usize;
        let extra_len = read_u16_le(bytes, cur + 30)? as usize;
        let comment_len = read_u16_le(bytes, cur + 32)? as usize;
        let local_offset = read_u32_le(bytes, cur + 42)? as usize;

        let name_start = cur + 46;
        let name_end = name_start
            .checked_add(name_len)
            .ok_or_else(|| IoError::Parse {
                format: "3MF".to_string(),
                message: "ZIP entry name length overflow".to_string(),
            })?;
        let next_cur = name_end
            .checked_add(extra_len)
            .and_then(|n| n.checked_add(comment_len))
            .ok_or_else(|| IoError::Parse {
                format: "3MF".to_string(),
                message: "ZIP central directory header overflow".to_string(),
            })?;
        if next_cur > cd_end {
            return Err(IoError::Parse {
                format: "3MF".to_string(),
                message: "truncated ZIP central directory record".to_string(),
            });
        }
        let name_slice = bytes
            .get(name_start..name_end)
            .ok_or_else(|| IoError::Parse {
                format: "3MF".to_string(),
                message: "ZIP entry name out of bounds".to_string(),
            })?;
        let raw_name = std::str::from_utf8(name_slice).map_err(|e| IoError::Parse {
            format: "3MF".to_string(),
            message: format!("invalid UTF-8 ZIP entry name: {e}"),
        })?;
        let norm_name = normalize_zip_path(raw_name);
        cur = next_cur;

        if uncomp_size > MAX_ZIP_ENTRY_BYTES {
            return Err(IoError::AllocationLimitExceeded {
                context: format!("ZIP entry '{norm_name}' uncompressed size"),
                requested: uncomp_size,
                limit: MAX_ZIP_ENTRY_BYTES,
            });
        }
        let projected_total = cumulative_bytes.saturating_add(uncomp_size);
        if projected_total > MAX_ZIP_TOTAL_BYTES {
            return Err(IoError::AllocationLimitExceeded {
                context: format!("ZIP archive cumulative decompressed bytes at '{norm_name}'"),
                requested: projected_total,
                limit: MAX_ZIP_TOTAL_BYTES,
            });
        }

        if read_u32_le(bytes, local_offset)? != SIG_LOCAL_FILE {
            return Err(IoError::Parse {
                format: "3MF".to_string(),
                message: format!("invalid local file header for ZIP entry '{norm_name}'"),
            });
        }
        let l_name_len = read_u16_le(bytes, local_offset + 26)? as usize;
        let l_extra_len = read_u16_le(bytes, local_offset + 28)? as usize;
        let data_start = local_offset
            .checked_add(30)
            .and_then(|n| n.checked_add(l_name_len))
            .and_then(|n| n.checked_add(l_extra_len))
            .ok_or_else(|| IoError::Parse {
                format: "3MF".to_string(),
                message: "ZIP local file header offset overflow".to_string(),
            })?;
        let data_end = data_start
            .checked_add(comp_size)
            .ok_or_else(|| IoError::Parse {
                format: "3MF".to_string(),
                message: "ZIP entry payload size overflow".to_string(),
            })?;
        let comp_bytes = bytes
            .get(data_start..data_end)
            .ok_or_else(|| IoError::Parse {
                format: "3MF".to_string(),
                message: format!("truncated payload for ZIP entry '{norm_name}'"),
            })?;

        let decoded = match method {
            METHOD_STORED => {
                if comp_size != uncomp_size {
                    return Err(IoError::Parse {
                        format: "3MF".to_string(),
                        message: format!(
                            "stored ZIP entry '{norm_name}' compressed size {comp_size} != uncompressed size {uncomp_size}"
                        ),
                    });
                }
                comp_bytes.to_vec()
            }
            METHOD_DEFLATED => {
                let remaining_budget = MAX_ZIP_TOTAL_BYTES.saturating_sub(cumulative_bytes);
                let entry_limit = remaining_budget.min(MAX_ZIP_ENTRY_BYTES);
                let mut decoder = DeflateDecoder::new(comp_bytes);
                let mut out =
                    Vec::with_capacity(uncomp_size.min(entry_limit).min(16 * 1024 * 1024));
                let mut buf = [0u8; 8192];
                loop {
                    let n = decoder.read(&mut buf).map_err(|e| IoError::Parse {
                        format: "3MF".to_string(),
                        message: format!("DEFLATE error in '{norm_name}': {e}"),
                    })?;
                    if n == 0 {
                        break;
                    }
                    let next_entry_len = out.len().saturating_add(n);
                    let next_total = cumulative_bytes.saturating_add(next_entry_len);
                    if next_total > MAX_ZIP_TOTAL_BYTES {
                        return Err(IoError::AllocationLimitExceeded {
                            context: format!(
                                "ZIP archive cumulative decompressed bytes in '{norm_name}'"
                            ),
                            requested: next_total,
                            limit: MAX_ZIP_TOTAL_BYTES,
                        });
                    }
                    if next_entry_len > MAX_ZIP_ENTRY_BYTES {
                        return Err(IoError::AllocationLimitExceeded {
                            context: format!("ZIP entry '{norm_name}' decompressed size"),
                            requested: next_entry_len,
                            limit: MAX_ZIP_ENTRY_BYTES,
                        });
                    }
                    out.extend_from_slice(&buf[..n]);
                }
                if out.len() != uncomp_size {
                    return Err(IoError::Parse {
                        format: "3MF".to_string(),
                        message: format!(
                            "deflated ZIP entry '{norm_name}' decoded {} bytes, expected {uncomp_size}",
                            out.len()
                        ),
                    });
                }
                out
            }
            _ => {
                return Err(IoError::Parse {
                    format: "3MF".to_string(),
                    message: format!(
                        "unsupported ZIP compression method {method} in '{norm_name}'"
                    ),
                });
            }
        };

        let actual_crc = crc32(&decoded);
        if actual_crc != expected_crc {
            return Err(IoError::Parse {
                format: "3MF".to_string(),
                message: format!(
                    "CRC-32 mismatch for '{norm_name}': expected {expected_crc:#010x}, got {actual_crc:#010x}"
                ),
            });
        }
        cumulative_bytes = cumulative_bytes.saturating_add(decoded.len());
        entries.insert(norm_name, decoded);
    }

    Ok(entries)
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, IoError> {
    let end = off.checked_add(2).ok_or_else(|| IoError::Parse {
        format: "3MF".to_string(),
        message: "offset overflow reading u16 in ZIP".to_string(),
    })?;
    let s = bytes.get(off..end).ok_or_else(|| IoError::Parse {
        format: "3MF".to_string(),
        message: "unexpected EOF reading u16 in ZIP".to_string(),
    })?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, IoError> {
    let end = off.checked_add(4).ok_or_else(|| IoError::Parse {
        format: "3MF".to_string(),
        message: "offset overflow reading u32 in ZIP".to_string(),
    })?;
    let s = bytes.get(off..end).ok_or_else(|| IoError::Parse {
        format: "3MF".to_string(),
        message: "unexpected EOF reading u32 in ZIP".to_string(),
    })?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn normalize_zip_path(raw: &str) -> String {
    raw.replace('\\', "/").trim_start_matches('/').to_string()
}

fn resolve_model_path_from_rels(entries: &BTreeMap<String, Vec<u8>>) -> Result<String, IoError> {
    if let Some(rels_bytes) = entries.get("_rels/.rels")
        && let Ok(rels_str) = std::str::from_utf8(rels_bytes)
    {
        match parse_xml_root(rels_str) {
            Ok(root) => {
                for child in &root.children {
                    if child.name == "Relationship"
                        && child
                            .attrs
                            .get("Type")
                            .is_some_and(|t| t.ends_with("/3dmodel"))
                        && let Some(target) = child.attrs.get("Target")
                    {
                        let norm = normalize_zip_path(target);
                        if !norm.is_empty() {
                            return Ok(norm);
                        }
                    }
                }
            }
            Err(err @ IoError::AllocationLimitExceeded { .. }) => return Err(err),
            Err(_) => {}
        }
    }
    Ok("3D/3dmodel.model".to_string())
}

#[derive(Debug, Clone)]
pub(crate) struct XmlNode {
    pub(crate) name: String,
    pub(crate) attrs: BTreeMap<String, String>,
    pub(crate) children: Vec<XmlNode>,
}

pub(crate) fn parse_xml_root(input: &str) -> Result<XmlNode, IoError> {
    let mut rest = input.trim_start_matches('\u{FEFF}');
    let mut stack: Vec<XmlNode> = Vec::new();
    let mut root: Option<XmlNode> = None;
    let mut node_count: usize = 0;

    while let Some(lt_idx) = rest.find('<') {
        rest = &rest[lt_idx + 1..];

        if let Some(after_pi) = rest.strip_prefix('?') {
            let end_pi = after_pi.find("?>").ok_or_else(|| IoError::Parse {
                format: "3MF".to_string(),
                message: "unclosed XML processing instruction".to_string(),
            })?;
            rest = &after_pi[end_pi + 2..];
            continue;
        }
        if let Some(after_cmt) = rest.strip_prefix("!--") {
            let end_cmt = after_cmt.find("-->").ok_or_else(|| IoError::Parse {
                format: "3MF".to_string(),
                message: "unclosed XML comment".to_string(),
            })?;
            rest = &after_cmt[end_cmt + 3..];
            continue;
        }
        if let Some(after_cdata) = rest.strip_prefix("![CDATA[") {
            let end_cd = after_cdata.find("]]>").ok_or_else(|| IoError::Parse {
                format: "3MF".to_string(),
                message: "unclosed XML CDATA block".to_string(),
            })?;
            rest = &after_cdata[end_cd + 3..];
            continue;
        }
        if rest.starts_with('!') {
            let end_decl = rest.find('>').ok_or_else(|| IoError::Parse {
                format: "3MF".to_string(),
                message: "unclosed XML declaration".to_string(),
            })?;
            rest = &rest[end_decl + 1..];
            continue;
        }

        if let Some(after_slash) = rest.strip_prefix('/') {
            let end_tag = after_slash.find('>').ok_or_else(|| IoError::Parse {
                format: "3MF".to_string(),
                message: "unclosed XML closing tag".to_string(),
            })?;
            let raw_name = after_slash[..end_tag].trim();
            let local_name = strip_xml_ns(raw_name);
            rest = &after_slash[end_tag + 1..];

            let completed = stack.pop().ok_or_else(|| IoError::Parse {
                format: "3MF".to_string(),
                message: format!("unexpected closing tag '</{raw_name}>'"),
            })?;
            if completed.name != local_name {
                return Err(IoError::Parse {
                    format: "3MF".to_string(),
                    message: format!(
                        "mismatched XML closing tag '</{local_name}>' for '<{}>'",
                        completed.name
                    ),
                });
            }
            if let Some(parent) = stack.last_mut() {
                parent.children.push(completed);
            } else {
                root = Some(completed);
            }
            continue;
        }

        let (tag_body, after_tag, self_closing) = split_xml_open_tag(rest)?;
        rest = after_tag;
        let (local_name, attrs) = parse_tag_header(tag_body)?;

        node_count = node_count.saturating_add(1);
        if node_count > MAX_XML_NODES {
            return Err(IoError::AllocationLimitExceeded {
                context: "XML node count".to_string(),
                requested: node_count,
                limit: MAX_XML_NODES,
            });
        }
        let depth = stack.len().saturating_add(1);
        if depth > MAX_XML_DEPTH {
            return Err(IoError::AllocationLimitExceeded {
                context: "XML nesting depth".to_string(),
                requested: depth,
                limit: MAX_XML_DEPTH,
            });
        }

        let node = XmlNode {
            name: local_name,
            attrs,
            children: Vec::new(),
        };

        if self_closing {
            if let Some(parent) = stack.last_mut() {
                parent.children.push(node);
            } else {
                root = Some(node);
            }
        } else {
            stack.push(node);
        }
    }

    if !stack.is_empty() {
        return Err(IoError::Parse {
            format: "3MF".to_string(),
            message: "unclosed XML element(s) in 3MF document".to_string(),
        });
    }

    root.ok_or_else(|| IoError::Parse {
        format: "3MF".to_string(),
        message: "empty XML document in 3MF".to_string(),
    })
}

fn split_xml_open_tag(s: &str) -> Result<(&str, &str, bool), IoError> {
    let mut quote: Option<u8> = None;
    let bytes = s.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        match quote {
            Some(q) => {
                if b == q {
                    quote = None;
                }
            }
            None => {
                if b == b'"' || b == b'\'' {
                    quote = Some(b);
                } else if b == b'>' {
                    let body_raw = &s[..idx];
                    let trimmed = body_raw.trim_end();
                    let (body, self_closing) = match trimmed.strip_suffix('/') {
                        Some(stripped) => (stripped, true),
                        None => (body_raw, false),
                    };
                    return Ok((body, &s[idx + 1..], self_closing));
                }
            }
        }
    }
    Err(IoError::Parse {
        format: "3MF".to_string(),
        message: "unclosed XML start tag".to_string(),
    })
}

fn parse_tag_header(body: &str) -> Result<(String, BTreeMap<String, String>), IoError> {
    let mut rest = body.trim();
    let name_end = rest
        .find(|c: char| c.is_ascii_whitespace())
        .unwrap_or(rest.len());
    let raw_name = &rest[..name_end];
    if raw_name.is_empty() {
        return Err(IoError::Parse {
            format: "3MF".to_string(),
            message: "empty XML tag name".to_string(),
        });
    }
    let name = strip_xml_ns(raw_name).to_string();
    rest = rest[name_end..].trim_start();

    let mut attrs = BTreeMap::new();
    while !rest.is_empty() {
        let eq_idx = rest.find('=').ok_or_else(|| IoError::Parse {
            format: "3MF".to_string(),
            message: format!("malformed XML attribute in '<{name}>'"),
        })?;
        let attr_name_raw = rest[..eq_idx].trim();
        let attr_name = strip_xml_ns(attr_name_raw).to_string();
        rest = rest[eq_idx + 1..].trim_start();
        let quote_char = if rest.starts_with('"') {
            '"'
        } else if rest.starts_with('\'') {
            '\''
        } else {
            return Err(IoError::Parse {
                format: "3MF".to_string(),
                message: format!("unquoted XML attribute '{attr_name_raw}'"),
            });
        };
        rest = &rest[1..];
        let val_end = rest.find(quote_char).ok_or_else(|| IoError::Parse {
            format: "3MF".to_string(),
            message: format!("unterminated XML attribute '{attr_name_raw}'"),
        })?;
        let attr_val = xml_unescape(&rest[..val_end]);
        attrs.insert(attr_name, attr_val);
        rest = rest[val_end + 1..].trim_start();
    }
    Ok((name, attrs))
}

#[inline]
fn strip_xml_ns(name: &str) -> &str {
    match name.rsplit_once(':') {
        Some((_, local)) => local,
        None => name,
    }
}

#[derive(Debug, Clone)]
struct ThreeMfMeshData {
    positions: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
}

#[derive(Debug, Clone)]
struct ThreeMfObject {
    id: u32,
    name: Option<String>,
    color: Option<IoColorRgba>,
    mesh: Option<ThreeMfMeshData>,
    components: Vec<(u32, [f64; 12])>,
}

fn parse_3dmodel_xml(xml: &str) -> Result<(IoUnit, Vec<IoMesh>), IoError> {
    let root = parse_xml_root(xml)?;
    if root.name != "model" {
        return Err(IoError::Parse {
            format: "3MF".to_string(),
            message: format!("expected root <model> element, got <{}>", root.name),
        });
    }

    let unit = match root.attrs.get("unit").map(String::as_str) {
        None | Some("millimeter") | Some("millimetre") => IoUnit::Millimetre,
        Some("meter") | Some("metre") => IoUnit::Metre,
        Some("inch") => IoUnit::Inch,
        Some(other) => {
            return Err(IoError::Parse {
                format: "3MF".to_string(),
                message: format!("unsupported 3MF unit '{other}'"),
            });
        }
    };

    let mut base_materials: BTreeMap<u32, Vec<IoColorRgba>> = BTreeMap::new();
    let mut objects: BTreeMap<u32, ThreeMfObject> = BTreeMap::new();
    let mut build_items: Vec<(u32, [f64; 12])> = Vec::new();

    for child in &root.children {
        match child.name.as_str() {
            "resources" => {
                for res in &child.children {
                    if res.name == "basematerials" {
                        let mat_id = parse_u32_attr(res, "id")?;
                        let mut colors = Vec::new();
                        for base in &res.children {
                            if base.name == "base" {
                                let hex = base
                                    .attrs
                                    .get("displaycolor")
                                    .map(String::as_str)
                                    .unwrap_or("#CCCCCCFF");
                                colors.push(parse_hex_rgba(hex)?);
                            }
                        }
                        base_materials.insert(mat_id, colors);
                    }
                }
                for res in &child.children {
                    if res.name == "object" {
                        let obj = parse_3mf_object(res, &base_materials)?;
                        objects.insert(obj.id, obj);
                    }
                }
            }
            "build" => {
                for item in &child.children {
                    if item.name == "item" {
                        let obj_id = parse_u32_attr(item, "objectid")?;
                        let xform = match item.attrs.get("transform") {
                            Some(s) => parse_3mf_transform(s)?,
                            None => identity_3mf_transform(),
                        };
                        build_items.push((obj_id, xform));
                    }
                }
            }
            _ => {}
        }
    }

    let mut out_meshes = Vec::new();
    if build_items.is_empty() {
        for (obj_id, obj) in &objects {
            if obj.mesh.is_some() || !obj.components.is_empty() {
                let mut stack = BTreeSet::new();
                let mut positions = Vec::new();
                let mut triangles = Vec::new();
                let mut first_color = None;
                instantiate_object(
                    &objects,
                    *obj_id,
                    &identity_3mf_transform(),
                    &mut stack,
                    &mut positions,
                    &mut triangles,
                    &mut first_color,
                )?;
                let name = obj
                    .name
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| format!("object_{obj_id}"));
                let mesh = IoMesh {
                    name,
                    positions,
                    normals: None,
                    triangles,
                    triangle_faces: Vec::new(),
                    color: first_color,
                    uvs: Vec::new(),
                    material: None,
                    foreign_metadata: None,
                };
                mesh.validate()?;
                out_meshes.push(mesh);
            }
        }
    } else {
        for (item_idx, (obj_id, xform)) in build_items.into_iter().enumerate() {
            let obj = objects.get(&obj_id).ok_or_else(|| IoError::Parse {
                format: "3MF".to_string(),
                message: format!("build item references missing objectid {obj_id}"),
            })?;
            let mut stack = BTreeSet::new();
            let mut positions = Vec::new();
            let mut triangles = Vec::new();
            let mut first_color = None;
            instantiate_object(
                &objects,
                obj_id,
                &xform,
                &mut stack,
                &mut positions,
                &mut triangles,
                &mut first_color,
            )?;
            let name = obj
                .name
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| format!("object_{}", item_idx + 1));
            let mesh = IoMesh {
                name,
                positions,
                normals: None,
                triangles,
                triangle_faces: Vec::new(),
                color: first_color,
                uvs: Vec::new(),
                material: None,
                foreign_metadata: None,
            };
            mesh.validate()?;
            out_meshes.push(mesh);
        }
    }

    Ok((unit, out_meshes))
}

fn parse_3mf_object(
    node: &XmlNode,
    base_materials: &BTreeMap<u32, Vec<IoColorRgba>>,
) -> Result<ThreeMfObject, IoError> {
    let id = parse_u32_attr(node, "id")?;
    let name = node.attrs.get("name").cloned();

    let mut color = None;
    if let (Some(pid_str), Some(pidx_str)) = (node.attrs.get("pid"), node.attrs.get("pindex")) {
        let pid: u32 = pid_str.parse().map_err(|_| IoError::Parse {
            format: "3MF".to_string(),
            message: format!("invalid object pid '{pid_str}'"),
        })?;
        let pidx: usize = pidx_str.parse().map_err(|_| IoError::Parse {
            format: "3MF".to_string(),
            message: format!("invalid object pindex '{pidx_str}'"),
        })?;
        if let Some(mats) = base_materials.get(&pid)
            && let Some(&c) = mats.get(pidx)
        {
            color = Some(c);
        }
    }

    let mut mesh_data = None;
    let mut components = Vec::new();

    for child in &node.children {
        match child.name.as_str() {
            "mesh" => {
                let (parsed_mesh, tri_color) = parse_3mf_mesh(child, base_materials)?;
                if color.is_none() {
                    color = tri_color;
                }
                mesh_data = Some(parsed_mesh);
            }
            "components" => {
                for comp in &child.children {
                    if comp.name == "component" {
                        let comp_id = parse_u32_attr(comp, "objectid")?;
                        let xform = match comp.attrs.get("transform") {
                            Some(s) => parse_3mf_transform(s)?,
                            None => identity_3mf_transform(),
                        };
                        components.push((comp_id, xform));
                    }
                }
            }
            _ => {}
        }
    }

    Ok(ThreeMfObject {
        id,
        name,
        color,
        mesh: mesh_data,
        components,
    })
}

fn parse_3mf_mesh(
    node: &XmlNode,
    base_materials: &BTreeMap<u32, Vec<IoColorRgba>>,
) -> Result<(ThreeMfMeshData, Option<IoColorRgba>), IoError> {
    let mut positions = Vec::new();
    let mut triangles = Vec::new();
    let mut first_tri_color = None;

    for child in &node.children {
        match child.name.as_str() {
            "vertices" => {
                for v in &child.children {
                    if v.name == "vertex" {
                        let x = parse_f64_attr(v, "x")?;
                        let y = parse_f64_attr(v, "y")?;
                        let z = parse_f64_attr(v, "z")?;
                        positions.push([canon_f64(x), canon_f64(y), canon_f64(z)]);
                    }
                }
            }
            "triangles" => {
                for t in &child.children {
                    if t.name == "triangle" {
                        let v1 = parse_usize_attr(t, "v1")?;
                        let v2 = parse_usize_attr(t, "v2")?;
                        let v3 = parse_usize_attr(t, "v3")?;
                        triangles.push([v1, v2, v3]);
                        if first_tri_color.is_none()
                            && let (Some(pid_str), Some(p1_str)) =
                                (t.attrs.get("pid"), t.attrs.get("p1"))
                            && let (Ok(pid), Ok(p1)) =
                                (pid_str.parse::<u32>(), p1_str.parse::<usize>())
                            && let Some(mats) = base_materials.get(&pid)
                        {
                            first_tri_color = mats.get(p1).copied();
                        }
                    }
                }
            }
            _ => {}
        }
    }

    for &[a, b, c] in &triangles {
        if a >= positions.len() || b >= positions.len() || c >= positions.len() {
            return Err(IoError::Parse {
                format: "3MF".to_string(),
                message: format!(
                    "triangle index [{a}, {b}, {c}] out of bounds for {} vertices",
                    positions.len()
                ),
            });
        }
    }

    Ok((
        ThreeMfMeshData {
            positions,
            triangles,
        },
        first_tri_color,
    ))
}

fn instantiate_object(
    objects: &BTreeMap<u32, ThreeMfObject>,
    obj_id: u32,
    world_xform: &[f64; 12],
    active_stack: &mut BTreeSet<u32>,
    out_positions: &mut Vec<[f64; 3]>,
    out_triangles: &mut Vec<[usize; 3]>,
    out_color: &mut Option<IoColorRgba>,
) -> Result<(), IoError> {
    if !active_stack.insert(obj_id) {
        return Err(IoError::Parse {
            format: "3MF".to_string(),
            message: format!("cyclic 3MF component reference at object {obj_id}"),
        });
    }
    let obj = objects.get(&obj_id).ok_or_else(|| IoError::Parse {
        format: "3MF".to_string(),
        message: format!("missing 3MF object {obj_id}"),
    })?;
    if out_color.is_none() {
        *out_color = obj.color;
    }

    if let Some(mesh_data) = &obj.mesh {
        let base_v = out_positions.len();
        for &p in &mesh_data.positions {
            out_positions.push(apply_3mf_transform(world_xform, p));
        }
        let flip = det_3mf_transform(world_xform) < 0.0;
        for &[a, b, c] in &mesh_data.triangles {
            let (ib, ic) = if flip { (c, b) } else { (b, c) };
            out_triangles.push([base_v + a, base_v + ib, base_v + ic]);
        }
    }

    for &(child_id, child_xform) in &obj.components {
        let composed = compose_3mf_transform(&child_xform, world_xform);
        instantiate_object(
            objects,
            child_id,
            &composed,
            active_stack,
            out_positions,
            out_triangles,
            out_color,
        )?;
    }

    active_stack.remove(&obj_id);
    Ok(())
}

fn parse_u32_attr(node: &XmlNode, attr: &str) -> Result<u32, IoError> {
    let raw = node.attrs.get(attr).ok_or_else(|| IoError::Parse {
        format: "3MF".to_string(),
        message: format!("<{}> missing required attribute '{attr}'", node.name),
    })?;
    raw.parse().map_err(|_| IoError::Parse {
        format: "3MF".to_string(),
        message: format!("<{}> invalid u32 attribute '{attr}' = '{raw}'", node.name),
    })
}

fn parse_usize_attr(node: &XmlNode, attr: &str) -> Result<usize, IoError> {
    let raw = node.attrs.get(attr).ok_or_else(|| IoError::Parse {
        format: "3MF".to_string(),
        message: format!("<{}> missing required attribute '{attr}'", node.name),
    })?;
    raw.parse().map_err(|_| IoError::Parse {
        format: "3MF".to_string(),
        message: format!(
            "<{}> invalid integer attribute '{attr}' = '{raw}'",
            node.name
        ),
    })
}

fn parse_f64_attr(node: &XmlNode, attr: &str) -> Result<f64, IoError> {
    let raw = node.attrs.get(attr).ok_or_else(|| IoError::Parse {
        format: "3MF".to_string(),
        message: format!("<{}> missing required attribute '{attr}'", node.name),
    })?;
    let val: f64 = raw.parse().map_err(|_| IoError::Parse {
        format: "3MF".to_string(),
        message: format!("<{}> invalid float attribute '{attr}' = '{raw}'", node.name),
    })?;
    if !val.is_finite() {
        return Err(IoError::Parse {
            format: "3MF".to_string(),
            message: format!("<{}> non-finite float '{attr}'", node.name),
        });
    }
    Ok(val)
}

fn parse_hex_rgba(hex: &str) -> Result<IoColorRgba, IoError> {
    let trimmed = hex.trim();
    let digits = trimmed.strip_prefix('#').ok_or_else(|| IoError::Parse {
        format: "3MF".to_string(),
        message: format!("invalid displaycolor '{hex}' (expected #RRGGBB or #RRGGBBAA)"),
    })?;
    if !digits.is_ascii() || (digits.len() != 6 && digits.len() != 8) {
        return Err(IoError::Parse {
            format: "3MF".to_string(),
            message: format!("invalid displaycolor '{hex}'"),
        });
    }
    let r = u8::from_str_radix(&digits[0..2], 16).map_err(|_| IoError::Parse {
        format: "3MF".to_string(),
        message: format!("invalid hex color '{hex}'"),
    })?;
    let g = u8::from_str_radix(&digits[2..4], 16).map_err(|_| IoError::Parse {
        format: "3MF".to_string(),
        message: format!("invalid hex color '{hex}'"),
    })?;
    let b = u8::from_str_radix(&digits[4..6], 16).map_err(|_| IoError::Parse {
        format: "3MF".to_string(),
        message: format!("invalid hex color '{hex}'"),
    })?;
    let a = if digits.len() == 8 {
        u8::from_str_radix(&digits[6..8], 16).map_err(|_| IoError::Parse {
            format: "3MF".to_string(),
            message: format!("invalid hex color '{hex}'"),
        })?
    } else {
        255
    };
    Ok(IoColorRgba::new(
        f32::from(r) / 255.0,
        f32::from(g) / 255.0,
        f32::from(b) / 255.0,
        f32::from(a) / 255.0,
    ))
}

#[inline]
const fn identity_3mf_transform() -> [f64; 12] {
    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
}

fn parse_3mf_transform(raw: &str) -> Result<[f64; 12], IoError> {
    let mut vals = [0.0_f64; 12];
    let mut count = 0usize;
    for tok in raw.split_whitespace() {
        if count >= 12 {
            return Err(IoError::Parse {
                format: "3MF".to_string(),
                message: "3MF transform attribute has more than 12 numbers".to_string(),
            });
        }
        let v: f64 = tok.parse().map_err(|_| IoError::Parse {
            format: "3MF".to_string(),
            message: format!("invalid float '{tok}' in 3MF transform"),
        })?;
        if !v.is_finite() {
            return Err(IoError::Parse {
                format: "3MF".to_string(),
                message: "non-finite number in 3MF transform".to_string(),
            });
        }
        vals[count] = v;
        count += 1;
    }
    if count != 12 {
        return Err(IoError::Parse {
            format: "3MF".to_string(),
            message: format!("3MF transform requires 12 numbers, got {count}"),
        });
    }
    Ok(vals)
}

#[inline]
fn apply_3mf_transform(m: &[f64; 12], p: [f64; 3]) -> [f64; 3] {
    [
        canon_f64(p[0] * m[0] + p[1] * m[3] + p[2] * m[6] + m[9]),
        canon_f64(p[0] * m[1] + p[1] * m[4] + p[2] * m[7] + m[10]),
        canon_f64(p[0] * m[2] + p[1] * m[5] + p[2] * m[8] + m[11]),
    ]
}

#[inline]
fn det_3mf_transform(m: &[f64; 12]) -> f64 {
    dot3(
        [m[0], m[1], m[2]],
        cross3([m[3], m[4], m[5]], [m[6], m[7], m[8]]),
    )
}

fn compose_3mf_transform(local: &[f64; 12], parent: &[f64; 12]) -> [f64; 12] {
    let mut out = [0.0_f64; 12];
    for r in 0..3 {
        for c in 0..3 {
            out[r * 3 + c] = local[r * 3] * parent[c]
                + local[r * 3 + 1] * parent[3 + c]
                + local[r * 3 + 2] * parent[6 + c];
        }
    }
    for c in 0..3 {
        out[9 + c] = local[9] * parent[c]
            + local[10] * parent[3 + c]
            + local[11] * parent[6 + c]
            + parent[9 + c];
    }
    out
}

#[cfg(test)]
mod tests {
    use cadr::brep::{BrepModel, TessellationLod};

    use super::*;

    #[test]
    fn threemf_stored_and_deflated_roundtrip() -> Result<(), IoError> {
        let mut model = BrepModel::new();
        let b1 = model.make_box([0.0, 0.0, 0.0], [10.0, 20.0, 30.0])?;
        let b2 = model.make_box([50.0, 0.0, 0.0], [5.0, 5.0, 5.0])?;
        let m1 = IoMesh::from_solid(
            "block_a",
            &model,
            b1,
            TessellationLod::Fine,
            Some(IoColorRgba::rgb(0.2, 0.6, 0.8)),
        )?;
        let m2 = IoMesh::from_solid("block_b", &model, b2, TessellationLod::Fine, None)?;
        let cfg = ThreeMfConfig {
            unit: IoUnit::Millimetre,
            title: "Two Blocks".to_string(),
            designer: "calibr".to_string(),
        };

        for use_deflate in [false, true] {
            let zip_bytes =
                export_3mf_with_compression(&[m1.clone(), m2.clone()], &cfg, use_deflate)?;
            let (unit, imported) = import_3mf(&zip_bytes)?;
            assert_eq!(unit, IoUnit::Millimetre);
            assert_eq!(imported.len(), 2);
            assert_eq!(imported[0].name, "block_a");
            assert_eq!(imported[1].name, "block_b");
            assert!((imported[0].signed_volume() - 6000.0).abs() < 1e-6);
            assert!((imported[1].signed_volume() - 125.0).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn zip_rejects_excessive_entry_count() {
        let mut eocd = Vec::with_capacity(22);
        eocd.extend_from_slice(&SIG_EOCD.to_le_bytes());
        eocd.extend_from_slice(&0u16.to_le_bytes()); // disk number
        eocd.extend_from_slice(&0u16.to_le_bytes()); // cd disk
        let too_many = (MAX_ZIP_ENTRIES + 1) as u16;
        eocd.extend_from_slice(&too_many.to_le_bytes());
        eocd.extend_from_slice(&too_many.to_le_bytes());
        eocd.extend_from_slice(&0u32.to_le_bytes()); // cd size
        eocd.extend_from_slice(&0u32.to_le_bytes()); // cd offset
        eocd.extend_from_slice(&0u16.to_le_bytes()); // comment len

        let err = read_zip_entries(&eocd);
        assert!(matches!(err, Err(IoError::AllocationLimitExceeded { .. })));
    }

    #[test]
    fn zip_rejects_excessive_cumulative_bytes() -> Result<(), IoError> {
        // Build a valid 2-entry stored ZIP, then patch entry 2's central-directory
        // uncompressed size to MAX_ZIP_TOTAL_BYTES so cumulative (entry1 + entry2) exceeds the cap.
        let mut map = BTreeMap::new();
        map.insert("a.txt".to_string(), b"0123456789".to_vec());
        map.insert("b.txt".to_string(), b"x".to_vec());
        let mut zip_bytes = write_zip_entries(&map, false)?;

        // Locate EOCD at the end (no comment).
        let eocd = zip_bytes.len() - 22;
        let cd_offset = read_u32_le(&zip_bytes, eocd + 16)? as usize;
        // Skip first central directory header to reach second entry.
        let first_name_len = read_u16_le(&zip_bytes, cd_offset + 28)? as usize;
        let first_extra_len = read_u16_le(&zip_bytes, cd_offset + 30)? as usize;
        let first_comment_len = read_u16_le(&zip_bytes, cd_offset + 32)? as usize;
        let second_cd = cd_offset + 46 + first_name_len + first_extra_len + first_comment_len;
        let claimed = MAX_ZIP_TOTAL_BYTES as u32;
        zip_bytes[second_cd + 24..second_cd + 28].copy_from_slice(&claimed.to_le_bytes());

        let err = read_zip_entries(&zip_bytes);
        assert!(matches!(err, Err(IoError::AllocationLimitExceeded { .. })));
        Ok(())
    }

    #[test]
    fn xml_rejects_excessive_nesting_depth() {
        let depth = MAX_XML_DEPTH + 2;
        let mut xml = String::with_capacity(depth * 7);
        for _ in 0..depth {
            xml.push_str("<x>");
        }
        for _ in 0..depth {
            xml.push_str("</x>");
        }
        let err = parse_xml_root(&xml);
        assert!(matches!(err, Err(IoError::AllocationLimitExceeded { .. })));
    }
}
