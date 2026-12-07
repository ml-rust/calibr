//! External reference (XREF) disk loading, transformation, cycle detection, and hot-reload.
//!
//! Supports `.dxf`, `.svg`, and `.json` external reference files for 2D drawing sheets.

use std::collections::BTreeSet;
use std::f64::consts::TAU;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::sheet::XrefSheet;
use crate::util::canon_f64;
use crate::view::{DrawingCurve, DrawingLayer, ViewCurve2d};

/// Errors returned while loading or resolving external reference files.
#[derive(Debug, Error)]
pub enum XrefError {
    /// Filesystem I/O failure other than a missing file.
    #[error("XREF I/O error for `{path}`: {message}")]
    Io {
        /// File path that failed to read.
        path: String,
        /// Underlying OS error message.
        message: String,
    },
    /// File extension is not one of `.dxf`, `.svg`, or `.json`.
    #[error("unsupported XREF format for `{0}` (expected .dxf, .svg, or .json)")]
    UnsupportedFormat(String),
    /// Malformed DXF, SVG, or JSON payload.
    #[error("XREF {format} parse error in `{path}`: {message}")]
    Parse {
        /// File path that failed to parse.
        path: String,
        /// Format name (`DXF`, `SVG`, or `JSON`).
        format: String,
        /// Diagnostic message.
        message: String,
    },
    /// Circular reference detected across nested XREF files.
    #[error("circular XREF reference detected at `{path}` (chain: {})", chain.join(" -> "))]
    CircularReference {
        /// Repeated canonical file path.
        path: String,
        /// Reference chain leading to the cycle.
        chain: Vec<String>,
    },
    /// Attachment translation, rotation, or scale is non-finite or invalid.
    #[error("invalid XREF transform: {0}")]
    InvalidTransform(String),
}

/// Resolution status of an [`XrefAttachment`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum XrefStatus {
    /// Not yet loaded from disk.
    #[default]
    Unloaded,
    /// Successfully loaded and transformed from disk.
    Loaded,
    /// File path does not exist on disk.
    Missing,
    /// Loading failed with a diagnostic error.
    Error(String),
}

/// 2D drafting entity loaded from a `.dxf`, `.svg`, or `.json` external reference file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DraftingEntity {
    /// Straight 2D line segment.
    Line {
        /// Source or prefixed layer name.
        layer: String,
        /// Start point `[x_mm, y_mm]`.
        start: [f64; 2],
        /// End point `[x_mm, y_mm]`.
        end: [f64; 2],
    },
    /// Full 2D circle.
    Circle {
        /// Source or prefixed layer name.
        layer: String,
        /// Center point `[x_mm, y_mm]`.
        center: [f64; 2],
        /// Radius in millimetres.
        radius: f64,
    },
    /// Circular 2D arc.
    Arc {
        /// Source or prefixed layer name.
        layer: String,
        /// Center point `[x_mm, y_mm]`.
        center: [f64; 2],
        /// Radius in millimetres.
        radius: f64,
        /// Start angle in radians.
        start_angle_rad: f64,
        /// Counter-clockwise sweep angle in radians.
        sweep_rad: f64,
    },
    /// Open or closed 2D polyline.
    Polyline {
        /// Source or prefixed layer name.
        layer: String,
        /// Ordered vertex coordinates `[x_mm, y_mm]`.
        points: Vec<[f64; 2]>,
        /// Whether the final vertex closes back to the first vertex.
        closed: bool,
    },
    /// 2D text entity.
    Text {
        /// Source or prefixed layer name.
        layer: String,
        /// Anchor position `[x_mm, y_mm]`.
        position: [f64; 2],
        /// Character height in millimetres.
        height_mm: f64,
        /// Counter-clockwise rotation angle in degrees.
        rotation_deg: f64,
        /// Text string payload.
        content: String,
    },
}

impl DraftingEntity {
    /// Returns the layer name of this entity.
    #[inline]
    #[must_use]
    pub fn layer(&self) -> &str {
        match self {
            Self::Line { layer, .. }
            | Self::Circle { layer, .. }
            | Self::Arc { layer, .. }
            | Self::Polyline { layer, .. }
            | Self::Text { layer, .. } => layer.as_str(),
        }
    }

    /// Applies uniform scale, rotation about the origin, translation, and layer prefixing in place.
    pub fn apply_transform(
        &mut self,
        translation_mm: [f64; 2],
        rotation_deg: f64,
        scale: f64,
        layer_prefix: &str,
    ) {
        let rot_rad = rotation_deg.to_radians();
        let (sin_r, cos_r) = rot_rad.sin_cos();
        let xform_pt = |p: [f64; 2]| -> [f64; 2] {
            let sx = p[0] * scale;
            let sy = p[1] * scale;
            [
                canon_f64(sx * cos_r - sy * sin_r + translation_mm[0]),
                canon_f64(sx * sin_r + sy * cos_r + translation_mm[1]),
            ]
        };

        match self {
            Self::Line { layer, start, end } => {
                prefix_layer(layer, layer_prefix);
                *start = xform_pt(*start);
                *end = xform_pt(*end);
            }
            Self::Circle {
                layer,
                center,
                radius,
            } => {
                prefix_layer(layer, layer_prefix);
                *center = xform_pt(*center);
                *radius = canon_f64(*radius * scale);
            }
            Self::Arc {
                layer,
                center,
                radius,
                start_angle_rad,
                ..
            } => {
                prefix_layer(layer, layer_prefix);
                *center = xform_pt(*center);
                *radius = canon_f64(*radius * scale);
                *start_angle_rad = canon_f64((*start_angle_rad + rot_rad).rem_euclid(TAU));
            }
            Self::Polyline { layer, points, .. } => {
                prefix_layer(layer, layer_prefix);
                for pt in points.iter_mut() {
                    *pt = xform_pt(*pt);
                }
            }
            Self::Text {
                layer,
                position,
                height_mm,
                rotation_deg: text_rot,
                ..
            } => {
                prefix_layer(layer, layer_prefix);
                *position = xform_pt(*position);
                *height_mm = canon_f64(*height_mm * scale);
                *text_rot = canon_f64(*text_rot + rotation_deg);
            }
        }
    }

    /// Converts geometric entities into sheet [`DrawingCurve`] items on `default_layer`.
    #[must_use]
    pub fn to_drawing_curves(&self, default_layer: DrawingLayer) -> Vec<DrawingCurve> {
        match self {
            Self::Line { start, end, .. } => vec![DrawingCurve {
                layer: default_layer,
                curve: ViewCurve2d::Line { a: *start, b: *end },
                source_edge: None,
            }],
            Self::Circle { center, radius, .. } => vec![DrawingCurve {
                layer: default_layer,
                curve: ViewCurve2d::Circle {
                    center: *center,
                    radius: *radius,
                },
                source_edge: None,
            }],
            Self::Arc {
                center,
                radius,
                start_angle_rad,
                sweep_rad,
                ..
            } => vec![DrawingCurve {
                layer: default_layer,
                curve: ViewCurve2d::Arc {
                    center: *center,
                    radius: *radius,
                    start_angle: *start_angle_rad,
                    sweep: *sweep_rad,
                },
                source_edge: None,
            }],
            Self::Polyline { points, closed, .. } => {
                let mut out = Vec::new();
                for pair in points.windows(2) {
                    out.push(DrawingCurve {
                        layer: default_layer,
                        curve: ViewCurve2d::Line {
                            a: pair[0],
                            b: pair[1],
                        },
                        source_edge: None,
                    });
                }
                if *closed
                    && points.len() >= 3
                    && let (Some(&first), Some(&last)) = (points.first(), points.last())
                {
                    out.push(DrawingCurve {
                        layer: default_layer,
                        curve: ViewCurve2d::Line { a: last, b: first },
                        source_edge: None,
                    });
                }
                out
            }
            Self::Text { .. } => Vec::new(),
        }
    }
}

fn prefix_layer(layer: &mut String, prefix: &str) {
    if !prefix.is_empty() {
        *layer = format!("{prefix}{layer}");
    }
}

/// JSON external reference document carrying 2D drafting entities and optional nested XREFs.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct XrefJsonDocument {
    /// 2D drafting entities defined directly in this JSON file.
    #[serde(default)]
    pub entities: Vec<DraftingEntity>,
    /// Optional nested external reference attachments.
    #[serde(default)]
    pub xrefs: Vec<XrefAttachment>,
}

/// External reference attachment with placement transform, change-tracking metadata, and loaded entities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XrefAttachment {
    /// Logical attachment name.
    pub name: String,
    /// Path to the external `.dxf`, `.svg`, or `.json` file.
    pub path: PathBuf,
    /// Placement translation `[dx_mm, dy_mm]` in sheet millimetres.
    #[serde(default)]
    pub translation_mm: [f64; 2],
    /// Counter-clockwise rotation angle in degrees.
    #[serde(default)]
    pub rotation_deg: f64,
    /// Uniform positive scale factor.
    #[serde(default = "default_scale")]
    pub scale: f64,
    /// Prefix prepended to all loaded entity layer names.
    #[serde(default)]
    pub layer_prefix: String,
    /// Current load status.
    #[serde(default)]
    pub status: XrefStatus,
    /// Recorded file modification time in whole seconds since Unix epoch.
    #[serde(default)]
    pub file_mtime_secs: Option<u64>,
    /// Recorded hex-encoded BLAKE3 digest of the raw file bytes.
    #[serde(default)]
    pub content_hash: Option<String>,
    /// Loaded and transformed 2D entities (including flattened nested XREF entities).
    #[serde(default)]
    pub entities: Vec<DraftingEntity>,
    /// Nested XREF attachments loaded from JSON external references.
    #[serde(default)]
    pub child_xrefs: Vec<XrefAttachment>,
}

const fn default_scale() -> f64 {
    1.0
}

impl XrefAttachment {
    /// Creates an unloaded [`XrefAttachment`] with identity transform (`scale = 1.0`).
    #[must_use]
    pub fn new(name: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        Self {
            name: name.into(),
            path: path.into(),
            translation_mm: [0.0, 0.0],
            rotation_deg: 0.0,
            scale: 1.0,
            layer_prefix: String::new(),
            status: XrefStatus::Unloaded,
            file_mtime_secs: None,
            content_hash: None,
            entities: Vec::new(),
            child_xrefs: Vec::new(),
        }
    }

    /// Converts a sheet-level [`XrefSheet`] descriptor into an [`XrefAttachment`].
    #[must_use]
    pub fn from_xref_sheet(xref: &XrefSheet) -> Self {
        Self {
            name: xref.name.clone(),
            path: PathBuf::from(&xref.path),
            translation_mm: xref.offset_mm,
            rotation_deg: 0.0,
            scale: xref.scale,
            layer_prefix: format!("{}_", xref.name),
            status: if xref.loaded {
                XrefStatus::Loaded
            } else {
                XrefStatus::Unloaded
            },
            file_mtime_secs: None,
            content_hash: if xref.content_blake3.is_empty() {
                None
            } else {
                Some(xref.content_blake3.clone())
            },
            entities: Vec::new(),
            child_xrefs: Vec::new(),
        }
    }

    /// Validates that translation, rotation, and scale are finite and scale is positive.
    pub fn validate_transform(&self) -> Result<(), XrefError> {
        if !self.translation_mm[0].is_finite() || !self.translation_mm[1].is_finite() {
            return Err(XrefError::InvalidTransform(format!(
                "XREF '{}' has non-finite translation_mm",
                self.name
            )));
        }
        if !self.rotation_deg.is_finite() {
            return Err(XrefError::InvalidTransform(format!(
                "XREF '{}' has non-finite rotation_deg",
                self.name
            )));
        }
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err(XrefError::InvalidTransform(format!(
                "XREF '{}' scale must be finite and positive, got {}",
                self.name, self.scale
            )));
        }
        Ok(())
    }
}

/// Loads an external reference file from disk into `attachment`, applying its transform and layer prefix.
///
/// Missing files are marked cleanly as [`XrefStatus::Missing`] without returning an error.
/// Circular nested references return [`XrefError::CircularReference`].
pub fn load_xref_from_path(attachment: &mut XrefAttachment) -> Result<(), XrefError> {
    let mut visited = BTreeSet::new();
    let mut chain = Vec::new();
    load_xref_recursive(attachment, None, &mut visited, &mut chain)
}

/// Resolves all external references in `attachments`, returning the count of loaded attachments.
pub fn resolve_xrefs(attachments: &mut [XrefAttachment]) -> Result<usize, XrefError> {
    let mut loaded_count = 0usize;
    for att in attachments.iter_mut() {
        load_xref_from_path(att)?;
        if att.status == XrefStatus::Loaded {
            loaded_count += 1;
        }
    }
    Ok(loaded_count)
}

/// Checks each attachment on disk and reloads only those whose modification time or BLAKE3 content hash changed.
///
/// Returns the names of attachments that were reloaded (or transitioned to [`XrefStatus::Missing`]).
pub fn reload_changed_xrefs(attachments: &mut [XrefAttachment]) -> Result<Vec<String>, XrefError> {
    let mut reloaded = Vec::new();
    for att in attachments.iter_mut() {
        let meta = match fs::metadata(&att.path) {
            Ok(m) => m,
            Err(e) if e.kind() == ErrorKind::NotFound => {
                if att.status != XrefStatus::Missing {
                    att.status = XrefStatus::Missing;
                    att.file_mtime_secs = None;
                    att.content_hash = None;
                    att.entities.clear();
                    att.child_xrefs.clear();
                    reloaded.push(att.name.clone());
                }
                continue;
            }
            Err(e) => {
                return Err(XrefError::Io {
                    path: att.path.display().to_string(),
                    message: e.to_string(),
                });
            }
        };

        let disk_mtime = metadata_mtime_secs(&meta);
        let bytes = fs::read(&att.path).map_err(|e| XrefError::Io {
            path: att.path.display().to_string(),
            message: e.to_string(),
        })?;
        let disk_hash = blake3::hash(&bytes).to_hex().to_string();

        let needs_reload = att.status != XrefStatus::Loaded
            || att.file_mtime_secs != disk_mtime
            || att.content_hash.as_deref() != Some(disk_hash.as_str());

        if needs_reload {
            load_xref_from_path(att)?;
            reloaded.push(att.name.clone());
        }
    }
    Ok(reloaded)
}

fn load_xref_recursive(
    attachment: &mut XrefAttachment,
    base_dir: Option<&Path>,
    visited: &mut BTreeSet<PathBuf>,
    chain: &mut Vec<String>,
) -> Result<(), XrefError> {
    attachment.validate_transform()?;

    let resolved_path = if attachment.path.is_relative()
        && let Some(dir) = base_dir
    {
        dir.join(&attachment.path)
    } else {
        attachment.path.clone()
    };

    let meta = match fs::metadata(&resolved_path) {
        Ok(m) => m,
        Err(e) if e.kind() == ErrorKind::NotFound => {
            attachment.status = XrefStatus::Missing;
            attachment.file_mtime_secs = None;
            attachment.content_hash = None;
            attachment.entities.clear();
            attachment.child_xrefs.clear();
            return Ok(());
        }
        Err(e) => {
            attachment.status = XrefStatus::Error(e.to_string());
            return Err(XrefError::Io {
                path: resolved_path.display().to_string(),
                message: e.to_string(),
            });
        }
    };

    let canonical = fs::canonicalize(&resolved_path).unwrap_or_else(|_| resolved_path.clone());
    let canonical_str = canonical.display().to_string();
    if visited.contains(&canonical) {
        let mut cycle_chain = chain.clone();
        cycle_chain.push(canonical_str.clone());
        attachment.status = XrefStatus::Error(format!("circular reference: {canonical_str}"));
        return Err(XrefError::CircularReference {
            path: canonical_str,
            chain: cycle_chain,
        });
    }

    visited.insert(canonical.clone());
    chain.push(canonical_str);

    let result = (|| -> Result<(), XrefError> {
        let bytes = fs::read(&resolved_path).map_err(|e| XrefError::Io {
            path: resolved_path.display().to_string(),
            message: e.to_string(),
        })?;
        let content_hash = blake3::hash(&bytes).to_hex().to_string();
        let mtime_secs = metadata_mtime_secs(&meta);

        let ext = resolved_path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();

        let (mut parsed_entities, mut nested_xrefs) = match ext.as_str() {
            "dxf" => {
                let text = String::from_utf8(bytes).map_err(|e| XrefError::Parse {
                    path: resolved_path.display().to_string(),
                    format: "DXF".to_string(),
                    message: e.to_string(),
                })?;
                (parse_dxf_entities(&text), Vec::new())
            }
            "svg" => {
                let text = String::from_utf8(bytes).map_err(|e| XrefError::Parse {
                    path: resolved_path.display().to_string(),
                    format: "SVG".to_string(),
                    message: e.to_string(),
                })?;
                (parse_svg_entities(&text), Vec::new())
            }
            "json" => {
                let text = String::from_utf8(bytes).map_err(|e| XrefError::Parse {
                    path: resolved_path.display().to_string(),
                    format: "JSON".to_string(),
                    message: e.to_string(),
                })?;
                parse_json_xref(&text, &resolved_path)?
            }
            _ => {
                return Err(XrefError::UnsupportedFormat(
                    resolved_path.display().to_string(),
                ));
            }
        };

        let parent_dir = resolved_path.parent();
        for child in &mut nested_xrefs {
            load_xref_recursive(child, parent_dir, visited, chain)?;
            parsed_entities.extend(child.entities.iter().cloned());
        }

        for ent in &mut parsed_entities {
            ent.apply_transform(
                attachment.translation_mm,
                attachment.rotation_deg,
                attachment.scale,
                &attachment.layer_prefix,
            );
        }

        attachment.file_mtime_secs = mtime_secs;
        attachment.content_hash = Some(content_hash);
        attachment.entities = parsed_entities;
        attachment.child_xrefs = nested_xrefs;
        attachment.status = XrefStatus::Loaded;
        Ok(())
    })();

    chain.pop();
    visited.remove(&canonical);

    if let Err(ref err) = result {
        attachment.status = XrefStatus::Error(err.to_string());
    }
    result
}

fn metadata_mtime_secs(meta: &fs::Metadata) -> Option<u64> {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
}

fn parse_json_xref(
    text: &str,
    path: &Path,
) -> Result<(Vec<DraftingEntity>, Vec<XrefAttachment>), XrefError> {
    if let Ok(doc) = serde_json::from_str::<XrefJsonDocument>(text) {
        return Ok((doc.entities, doc.xrefs));
    }
    if let Ok(entities) = serde_json::from_str::<Vec<DraftingEntity>>(text) {
        return Ok((entities, Vec::new()));
    }
    // Fallback: accept serialized XrefSheet or DrawingSheet-like JSON objects with an `xrefs` array.
    let val: serde_json::Value = serde_json::from_str(text).map_err(|e| XrefError::Parse {
        path: path.display().to_string(),
        format: "JSON".to_string(),
        message: e.to_string(),
    })?;
    let mut nested = Vec::new();
    if let Some(arr) = val.get("xrefs").and_then(serde_json::Value::as_array) {
        for item in arr {
            if let Ok(att) = serde_json::from_value::<XrefAttachment>(item.clone()) {
                nested.push(att);
            } else if let Ok(xs) = serde_json::from_value::<XrefSheet>(item.clone()) {
                nested.push(XrefAttachment::from_xref_sheet(&xs));
            }
        }
    }
    Ok((Vec::new(), nested))
}

fn parse_dxf_entities(input: &str) -> Vec<DraftingEntity> {
    let lines: Vec<&str> = input.lines().map(|l| l.trim_end_matches('\r')).collect();
    let mut pairs: Vec<(i32, &str)> = Vec::with_capacity(lines.len() / 2);
    let mut idx = 0;
    while idx + 1 < lines.len() {
        if let Ok(code) = lines[idx].trim().parse::<i32>() {
            pairs.push((code, lines[idx + 1].trim()));
        }
        idx += 2;
    }

    let mut in_entities = false;
    let mut entities = Vec::new();
    let mut i = 0;
    while i < pairs.len() {
        let (code, val) = pairs[i];
        if code == 0 && val.eq_ignore_ascii_case("SECTION") {
            if i + 1 < pairs.len()
                && pairs[i + 1].0 == 2
                && pairs[i + 1].1.eq_ignore_ascii_case("ENTITIES")
            {
                in_entities = true;
                i += 2;
                continue;
            }
        } else if code == 0 && val.eq_ignore_ascii_case("ENDSEC") && in_entities {
            break;
        }

        if !in_entities {
            i += 1;
            continue;
        }

        if code == 0 {
            let kind = val.to_ascii_uppercase();
            let start_i = i + 1;
            let mut end_i = start_i;
            while end_i < pairs.len() && pairs[end_i].0 != 0 {
                end_i += 1;
            }
            let body = &pairs[start_i..end_i];
            if let Some(ent) = parse_single_dxf_entity(&kind, body) {
                entities.push(ent);
            }
            i = end_i;
        } else {
            i += 1;
        }
    }
    entities
}

fn parse_single_dxf_entity(kind: &str, pairs: &[(i32, &str)]) -> Option<DraftingEntity> {
    let mut layer = "0".to_string();
    let mut x0 = 0.0_f64;
    let mut y0 = 0.0_f64;
    let mut x1 = 0.0_f64;
    let mut y1 = 0.0_f64;
    let mut r = 0.0_f64;
    let mut a0_deg = 0.0_f64;
    let mut a1_deg = 0.0_f64;
    let mut flags = 0i32;
    let mut text = String::new();
    let mut poly_pts: Vec<[f64; 2]> = Vec::new();
    let mut pending_x: Option<f64> = None;

    for &(code, val) in pairs {
        match code {
            8 => layer = val.to_string(),
            10 => {
                if let Ok(v) = val.parse::<f64>() {
                    x0 = v;
                    if kind == "LWPOLYLINE" {
                        pending_x = Some(v);
                    }
                }
            }
            20 => {
                if let Ok(v) = val.parse::<f64>() {
                    y0 = v;
                    if kind == "LWPOLYLINE"
                        && let Some(px) = pending_x.take()
                    {
                        poly_pts.push([px, v]);
                    }
                }
            }
            11 => {
                if let Ok(v) = val.parse::<f64>() {
                    x1 = v;
                }
            }
            21 => {
                if let Ok(v) = val.parse::<f64>() {
                    y1 = v;
                }
            }
            40 => {
                if let Ok(v) = val.parse::<f64>() {
                    r = v;
                }
            }
            50 => {
                if let Ok(v) = val.parse::<f64>() {
                    a0_deg = v;
                }
            }
            51 => {
                if let Ok(v) = val.parse::<f64>() {
                    a1_deg = v;
                }
            }
            70 => {
                if let Ok(v) = val.parse::<i32>() {
                    flags = v;
                }
            }
            1 => text = val.to_string(),
            _ => {}
        }
    }

    match kind {
        "LINE" => Some(DraftingEntity::Line {
            layer,
            start: [x0, y0],
            end: [x1, y1],
        }),
        "CIRCLE" if r > 0.0 => Some(DraftingEntity::Circle {
            layer,
            center: [x0, y0],
            radius: r,
        }),
        "ARC" if r > 0.0 => {
            let start_rad = a0_deg.to_radians();
            let mut sweep_deg = (a1_deg - a0_deg).rem_euclid(360.0);
            if sweep_deg <= 1e-12 {
                sweep_deg = 360.0;
            }
            Some(DraftingEntity::Arc {
                layer,
                center: [x0, y0],
                radius: r,
                start_angle_rad: start_rad,
                sweep_rad: sweep_deg.to_radians(),
            })
        }
        "LWPOLYLINE" if poly_pts.len() >= 2 => Some(DraftingEntity::Polyline {
            layer,
            points: poly_pts,
            closed: (flags & 1) != 0,
        }),
        "TEXT" | "MTEXT" => Some(DraftingEntity::Text {
            layer,
            position: [x0, y0],
            height_mm: if r > 0.0 { r } else { 2.5 },
            rotation_deg: a0_deg,
            content: text,
        }),
        _ => None,
    }
}

fn parse_svg_entities(input: &str) -> Vec<DraftingEntity> {
    let mut entities = Vec::new();
    let mut layer_stack: Vec<String> = vec!["0".to_string()];
    let bytes = input.as_bytes();
    let mut pos = 0;

    while pos < bytes.len() {
        let Some(lt_rel) = input[pos..].find('<') else {
            break;
        };
        let lt = pos + lt_rel;
        let Some(gt_rel) = input[lt..].find('>') else {
            break;
        };
        let gt = lt + gt_rel;
        let tag_inner = input[lt + 1..gt].trim();
        pos = gt + 1;

        if tag_inner.is_empty() || tag_inner.starts_with('?') || tag_inner.starts_with('!') {
            continue;
        }

        if let Some(close_name) = tag_inner.strip_prefix('/') {
            if close_name.trim().eq_ignore_ascii_case("g") && layer_stack.len() > 1 {
                layer_stack.pop();
            }
            continue;
        }

        let self_closing = tag_inner.ends_with('/');
        let tag_body = tag_inner.trim_end_matches('/').trim();
        let mut parts = tag_body.splitn(2, char::is_whitespace);
        let tag_name = parts.next().unwrap_or("").to_ascii_lowercase();
        let attr_str = parts.next().unwrap_or("");
        let attrs = parse_xml_attrs(attr_str);
        let current_layer = layer_stack
            .last()
            .cloned()
            .unwrap_or_else(|| "0".to_string());

        match tag_name.as_str() {
            "g" => {
                if !self_closing {
                    let next_layer = attrs
                        .iter()
                        .find(|(k, _)| k == "id")
                        .map(|(_, v)| v.clone())
                        .unwrap_or(current_layer);
                    layer_stack.push(next_layer);
                }
            }
            "line" => {
                if let (Some(x1), Some(y1), Some(x2), Some(y2)) = (
                    attr_f64(&attrs, "x1"),
                    attr_f64(&attrs, "y1"),
                    attr_f64(&attrs, "x2"),
                    attr_f64(&attrs, "y2"),
                ) {
                    entities.push(DraftingEntity::Line {
                        layer: current_layer,
                        start: [x1, y1],
                        end: [x2, y2],
                    });
                }
            }
            "circle" => {
                if let (Some(cx), Some(cy), Some(r)) = (
                    attr_f64(&attrs, "cx"),
                    attr_f64(&attrs, "cy"),
                    attr_f64(&attrs, "r"),
                ) && r > 0.0
                {
                    entities.push(DraftingEntity::Circle {
                        layer: current_layer,
                        center: [cx, cy],
                        radius: r,
                    });
                }
            }
            "rect" => {
                if let (Some(x), Some(y), Some(w), Some(h)) = (
                    attr_f64(&attrs, "x"),
                    attr_f64(&attrs, "y"),
                    attr_f64(&attrs, "width"),
                    attr_f64(&attrs, "height"),
                ) && w > 0.0
                    && h > 0.0
                {
                    entities.push(DraftingEntity::Polyline {
                        layer: current_layer,
                        points: vec![[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                        closed: true,
                    });
                }
            }
            "polyline" | "polygon" => {
                if let Some(pts_str) = attr_str_val(&attrs, "points") {
                    let pts = parse_svg_points(pts_str);
                    if pts.len() >= 2 {
                        entities.push(DraftingEntity::Polyline {
                            layer: current_layer,
                            points: pts,
                            closed: tag_name == "polygon",
                        });
                    }
                }
            }
            "path" => {
                if let Some(d_str) = attr_str_val(&attrs, "d") {
                    entities.extend(parse_svg_path_lines(&current_layer, d_str));
                }
            }
            "text" if !self_closing => {
                let x = attr_f64(&attrs, "x").unwrap_or(0.0);
                let y = attr_f64(&attrs, "y").unwrap_or(0.0);
                let height_mm = attr_f64(&attrs, "font-size").unwrap_or(2.5);
                if let Some(end_rel) = input[pos..].find("</text>") {
                    let content = input[pos..pos + end_rel].trim().to_string();
                    pos += end_rel + "</text>".len();
                    if !content.is_empty() {
                        entities.push(DraftingEntity::Text {
                            layer: current_layer,
                            position: [x, y],
                            height_mm,
                            rotation_deg: 0.0,
                            content,
                        });
                    }
                }
            }
            _ => {}
        }
    }

    entities
}

fn parse_xml_attrs(s: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let key_start = i;
        while i < bytes.len() && bytes[i] != b'=' && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let key = s[key_start..i].to_ascii_lowercase();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            continue;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let quote = bytes[i];
        if quote == b'"' || quote == b'\'' {
            i += 1;
            let val_start = i;
            while i < bytes.len() && bytes[i] != quote {
                i += 1;
            }
            let val = s[val_start..i].to_string();
            if i < bytes.len() {
                i += 1;
            }
            if !key.is_empty() {
                out.push((key, val));
            }
        }
    }
    out
}

fn attr_str_val<'a>(attrs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    attrs
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

fn attr_f64(attrs: &[(String, String)], key: &str) -> Option<f64> {
    let raw = attr_str_val(attrs, key)?;
    let trimmed = raw
        .trim()
        .trim_end_matches("mm")
        .trim_end_matches("px")
        .trim();
    trimmed.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_svg_points(s: &str) -> Vec<[f64; 2]> {
    let nums: Vec<f64> = s
        .split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|tok| !tok.is_empty())
        .filter_map(|tok| tok.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .collect();
    nums.as_chunks::<2>().0.to_vec()
}

fn parse_svg_path_lines(layer: &str, d: &str) -> Vec<DraftingEntity> {
    let mut tokens: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in d.chars() {
        if ch.is_ascii_alphabetic() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            tokens.push(ch.to_string());
        } else if ch.is_ascii_whitespace() || ch == ',' {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }

    let mut out = Vec::new();
    let mut pts: Vec<[f64; 2]> = Vec::new();
    let mut cur_pt = [0.0_f64, 0.0_f64];
    let mut i = 0;
    let mut cmd = '\0';

    while i < tokens.len() {
        if tokens[i].len() == 1
            && let Some(c) = tokens[i].chars().next()
            && c.is_ascii_alphabetic()
        {
            cmd = c;
            i += 1;
            if cmd == 'Z' || cmd == 'z' {
                if pts.len() >= 2 {
                    out.push(DraftingEntity::Polyline {
                        layer: layer.to_string(),
                        points: std::mem::take(&mut pts),
                        closed: true,
                    });
                }
                continue;
            }
        }

        match cmd {
            'M' | 'm' => {
                if pts.len() >= 2 {
                    out.push(DraftingEntity::Polyline {
                        layer: layer.to_string(),
                        points: std::mem::take(&mut pts),
                        closed: false,
                    });
                }
                if i + 1 < tokens.len()
                    && let (Ok(x), Ok(y)) = (tokens[i].parse::<f64>(), tokens[i + 1].parse::<f64>())
                {
                    cur_pt = if cmd == 'm' {
                        [cur_pt[0] + x, cur_pt[1] + y]
                    } else {
                        [x, y]
                    };
                    pts.push(cur_pt);
                    i += 2;
                    cmd = if cmd == 'm' { 'l' } else { 'L' };
                } else {
                    break;
                }
            }
            'L' | 'l' => {
                if i + 1 < tokens.len()
                    && let (Ok(x), Ok(y)) = (tokens[i].parse::<f64>(), tokens[i + 1].parse::<f64>())
                {
                    cur_pt = if cmd == 'l' {
                        [cur_pt[0] + x, cur_pt[1] + y]
                    } else {
                        [x, y]
                    };
                    pts.push(cur_pt);
                    i += 2;
                } else {
                    break;
                }
            }
            'H' | 'h' => {
                if let Ok(x) = tokens[i].parse::<f64>() {
                    cur_pt[0] = if cmd == 'h' { cur_pt[0] + x } else { x };
                    pts.push(cur_pt);
                    i += 1;
                } else {
                    break;
                }
            }
            'V' | 'v' => {
                if let Ok(y) = tokens[i].parse::<f64>() {
                    cur_pt[1] = if cmd == 'v' { cur_pt[1] + y } else { y };
                    pts.push(cur_pt);
                    i += 1;
                } else {
                    break;
                }
            }
            _ => {
                i += 1;
            }
        }
    }

    if pts.len() >= 2 {
        out.push(DraftingEntity::Polyline {
            layer: layer.to_string(),
            points: pts,
            closed: false,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    fn unique_temp_dir(tag: &str) -> Result<PathBuf, std::io::Error> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "calibr_draw_xref_{tag}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    #[test]
    fn loads_dxf_and_svg_xrefs_with_transform_and_layer_prefix()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = unique_temp_dir("dxf_svg")?;
        let dxf_path = dir.join("base.dxf");
        let dxf_content = "\
0\nSECTION\n2\nENTITIES\n\
0\nLINE\n8\nVISIBLE\n10\n10.0\n20\n0.0\n11\n20.0\n21\n0.0\n\
0\nCIRCLE\n8\nCENTER\n10\n5.0\n20\n0.0\n40\n2.5\n\
0\nENDSEC\n0\nEOF\n";
        fs::write(&dxf_path, dxf_content)?;

        let svg_path = dir.join("overlay.svg");
        let svg_content = r#"<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="100mm">
  <g id="OUTLINE">
    <line x1="0" y1="0" x2="10" y2="5"/>
    <circle cx="4" cy="6" r="3"/>
  </g>
</svg>"#;
        fs::write(&svg_path, svg_content)?;

        let mut dxf_att = XrefAttachment::new("BASE-DXF", &dxf_path);
        dxf_att.translation_mm = [100.0, 50.0];
        dxf_att.rotation_deg = 90.0;
        dxf_att.scale = 2.0;
        dxf_att.layer_prefix = "XREF_".to_string();

        let mut svg_att = XrefAttachment::new("OVERLAY-SVG", &svg_path);
        svg_att.translation_mm = [10.0, 20.0];
        svg_att.scale = 1.0;
        svg_att.layer_prefix = "SVG:".to_string();

        let mut list = [dxf_att, svg_att];
        let count = resolve_xrefs(&mut list)?;
        assert_eq!(count, 2);

        // DXF: line (10,0)->(20,0) scaled by 2 => (20,0)->(40,0), rotated +90 deg => (0,20)->(0,40),
        // translated by (100,50) => (100,70)->(100,90).
        assert_eq!(list[0].status, XrefStatus::Loaded);
        assert!(list[0].file_mtime_secs.is_some());
        assert!(list[0].content_hash.is_some());
        assert_eq!(list[0].entities.len(), 2);
        match &list[0].entities[0] {
            DraftingEntity::Line { layer, start, end } => {
                assert_eq!(layer, "XREF_VISIBLE");
                assert!((start[0] - 100.0).abs() < 1e-6);
                assert!((start[1] - 70.0).abs() < 1e-6);
                assert!((end[0] - 100.0).abs() < 1e-6);
                assert!((end[1] - 90.0).abs() < 1e-6);
            }
            other => return Err(format!("expected Line, got {other:?}").into()),
        }
        match &list[0].entities[1] {
            DraftingEntity::Circle {
                layer,
                center,
                radius,
            } => {
                assert_eq!(layer, "XREF_CENTER");
                assert!((center[0] - 100.0).abs() < 1e-6);
                assert!((center[1] - 60.0).abs() < 1e-6);
                assert!((*radius - 5.0).abs() < 1e-6);
            }
            other => return Err(format!("expected Circle, got {other:?}").into()),
        }

        // SVG entities loaded and translated.
        assert_eq!(list[1].status, XrefStatus::Loaded);
        assert_eq!(list[1].entities.len(), 2);
        assert_eq!(list[1].entities[0].layer(), "SVG:OUTLINE");

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn hot_reloads_only_modified_xrefs_and_marks_missing_cleanly()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = unique_temp_dir("reload_missing")?;
        let dxf_a = dir.join("part_a.dxf");
        let dxf_b = dir.join("part_b.dxf");
        let missing_path = dir.join("does_not_exist.dxf");

        fs::write(
            &dxf_a,
            "0\nSECTION\n2\nENTITIES\n0\nLINE\n8\nL1\n10\n0\n20\n0\n11\n10\n21\n0\n0\nENDSEC\n0\nEOF\n",
        )?;
        fs::write(
            &dxf_b,
            "0\nSECTION\n2\nENTITIES\n0\nCIRCLE\n8\nL2\n10\n5\n20\n5\n40\n2\n0\nENDSEC\n0\nEOF\n",
        )?;

        let mut xrefs = vec![
            XrefAttachment::new("PART-A", &dxf_a),
            XrefAttachment::new("PART-B", &dxf_b),
            XrefAttachment::new("MISSING-C", &missing_path),
        ];

        let loaded = resolve_xrefs(&mut xrefs)?;
        assert_eq!(loaded, 2);
        assert_eq!(xrefs[0].status, XrefStatus::Loaded);
        assert_eq!(xrefs[1].status, XrefStatus::Loaded);
        assert_eq!(xrefs[2].status, XrefStatus::Missing);
        assert!(xrefs[2].entities.is_empty());

        // No file modified => reload_changed_xrefs returns empty list.
        let reloaded_none = reload_changed_xrefs(&mut xrefs)?;
        assert!(reloaded_none.is_empty());

        // Modify only PART-A => only PART-A reloads.
        let hash_before = xrefs[0].content_hash.clone();
        fs::write(
            &dxf_a,
            "0\nSECTION\n2\nENTITIES\n0\nLINE\n8\nL1\n10\n0\n20\n0\n11\n42\n21\n0\n0\nENDSEC\n0\nEOF\n",
        )?;
        let reloaded = reload_changed_xrefs(&mut xrefs)?;
        assert_eq!(reloaded, vec!["PART-A".to_string()]);
        assert_ne!(xrefs[0].content_hash, hash_before);
        match &xrefs[0].entities[0] {
            DraftingEntity::Line { end, .. } => assert!((end[0] - 42.0).abs() < 1e-6),
            other => return Err(format!("expected updated Line, got {other:?}").into()),
        }

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn detects_circular_json_xref_references() -> Result<(), Box<dyn std::error::Error>> {
        let dir = unique_temp_dir("circular")?;
        let file_a = dir.join("a.json");
        let file_b = dir.join("b.json");

        let doc_a = XrefJsonDocument {
            entities: vec![DraftingEntity::Line {
                layer: "A".to_string(),
                start: [0.0, 0.0],
                end: [10.0, 0.0],
            }],
            xrefs: vec![XrefAttachment::new("REF-B", "b.json")],
        };
        let doc_b = XrefJsonDocument {
            entities: vec![DraftingEntity::Line {
                layer: "B".to_string(),
                start: [0.0, 0.0],
                end: [0.0, 10.0],
            }],
            xrefs: vec![XrefAttachment::new("REF-A", "a.json")],
        };

        fs::write(&file_a, serde_json::to_string_pretty(&doc_a)?)?;
        fs::write(&file_b, serde_json::to_string_pretty(&doc_b)?)?;

        let mut root = XrefAttachment::new("ROOT-A", &file_a);
        let err = load_xref_from_path(&mut root);
        match err {
            Err(XrefError::CircularReference { chain, .. }) => {
                assert!(chain.len() >= 3);
            }
            other => return Err(format!("expected CircularReference, got {other:?}").into()),
        }

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
