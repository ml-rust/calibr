//! 2D DXF and SVG sketch importer producing a shared [`ImportedSketch2d`] DTO
//! and canonical `.calibr` CST sketch syntax.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use cadr::brep::{Profile2d, ProfileLoop2d, ProfileSegment2d};
use serde::{Deserialize, Serialize};

use crate::error::IoError;
use crate::math::{canon_f64, fmt_f64};
use crate::svg::import_svg_profiles;

/// Single 2D vertex inside an imported `LWPOLYLINE` entity with optional arc bulge (`42`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SketchPolylineVertex {
    /// 2D vertex coordinates `[x, y]` in millimetres.
    pub point: [f64; 2],
    /// Bulge `tan(sweep / 4)` for the segment leaving this vertex (`0.0` for straight line).
    pub bulge: f64,
}

/// 2D geometric entity extracted from an ASCII DXF or SVG sketch import.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SketchImportEntity {
    /// Straight `LINE` segment (`10`/`20` -> `11`/`21`).
    Line {
        /// Owning layer name (`8`).
        layer: String,
        /// Start point `[x, y]`.
        start: [f64; 2],
        /// End point `[x, y]`.
        end: [f64; 2],
    },
    /// Circular `ARC` (`10`/`20` center, `40` radius, `50`/`51` angles).
    Arc {
        /// Owning layer name (`8`).
        layer: String,
        /// Arc center `[x, y]`.
        center: [f64; 2],
        /// Positive radius.
        radius: f64,
        /// Start angle in degrees.
        start_angle_deg: f64,
        /// Signed angular sweep in degrees (positive counter-clockwise).
        sweep_deg: f64,
    },
    /// Full analytic `CIRCLE` (`10`/`20` center, `40` radius).
    Circle {
        /// Owning layer name (`8`).
        layer: String,
        /// Circle center `[x, y]`.
        center: [f64; 2],
        /// Positive radius.
        radius: f64,
    },
    /// Lightweight polyline (`LWPOLYLINE`) with optional bulge (`42`) arc segments.
    LwPolyline {
        /// Owning layer name (`8`).
        layer: String,
        /// `true` when closed flag bit `1` (`70`) is set.
        closed: bool,
        /// Ordered polyline vertices.
        vertices: Vec<SketchPolylineVertex>,
    },
    /// B-spline / NURBS `SPLINE` curve.
    Spline {
        /// Owning layer name (`8`).
        layer: String,
        /// Polynomial degree (`71`).
        degree: usize,
        /// De-homogenized 2D control points `[x, y]`.
        control_points: Vec<[f64; 2]>,
        /// Knot vector (`40`).
        knots: Vec<f64>,
        /// Per-control-point rational weights (`41`, all `1.0` when non-rational).
        weights: Vec<f64>,
    },
}

impl SketchImportEntity {
    /// Returns the owning layer name for this entity.
    #[must_use]
    pub fn layer(&self) -> &str {
        match self {
            Self::Line { layer, .. }
            | Self::Arc { layer, .. }
            | Self::Circle { layer, .. }
            | Self::LwPolyline { layer, .. }
            | Self::Spline { layer, .. } => layer,
        }
    }
}

/// Shared 2D sketch import DTO populated from ASCII DXF `ENTITIES` or SVG profiles.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ImportedSketch2d {
    /// Ordered 2D sketch entities preserving source order.
    pub entities: Vec<SketchImportEntity>,
    /// Deterministic sorted set of layer names encountered during import.
    pub layers: BTreeSet<String>,
    /// Non-fatal diagnostics collected for skipped or degenerate records.
    pub warnings: Vec<String>,
}

impl ImportedSketch2d {
    /// Converts closed 2D [`Profile2d`] shapes (for example from [`import_svg_profiles`])
    /// into an [`ImportedSketch2d`] DTO on the specified `layer`.
    #[must_use]
    pub fn from_svg_profiles(profiles: &[Profile2d], layer: &str) -> Self {
        let layer_name = sanitize_layer(layer);
        let mut sketch = Self::default();
        if !profiles.is_empty() {
            sketch.layers.insert(layer_name.clone());
        }
        for profile in profiles {
            push_profile_loop(&profile.outer, &layer_name, &mut sketch.entities);
            for hole in &profile.holes {
                push_profile_loop(hole, &layer_name, &mut sketch.entities);
            }
        }
        sketch
    }

    /// Parses an SVG document via [`import_svg_profiles`] and converts it into [`ImportedSketch2d`].
    pub fn from_svg(svg_text: &str) -> Result<Self, IoError> {
        let profiles = import_svg_profiles(svg_text)?;
        Ok(Self::from_svg_profiles(&profiles, "SVG"))
    }

    /// Emits a valid `.calibr` CST sketch document containing all imported 2D entities.
    #[must_use]
    pub fn to_calibr_sketch_cst(&self, sketch_name: &str) -> String {
        let escaped_name = escape_cst_string(sketch_name);
        let mut out = String::with_capacity(256 + self.entities.len() * 96);
        out.push_str("calibr 1\n");
        out.push_str("units mm\n");
        out.push_str("lifecycle in_work\n\n");
        let _ = writeln!(out, "feature 1 sketch \"{escaped_name}\" {{");
        out.push_str("    plane = xy\n");

        if !self.layers.is_empty() {
            let layer_list = self
                .layers
                .iter()
                .map(|l| format!("\"{}\"", escape_cst_string(l)))
                .collect::<Vec<_>>()
                .join(", ");
            let _ = writeln!(out, "    layers = [{layer_list}]");
        }

        for (idx, entity) in self.entities.iter().enumerate() {
            let layer_tag = sanitize_comment(entity.layer());
            match entity {
                SketchImportEntity::Line { start, end, .. } => {
                    let _ = writeln!(
                        out,
                        "    e{idx} = line({}, {}, {}, {}) # layer={layer_tag}",
                        fmt_f64(start[0]),
                        fmt_f64(start[1]),
                        fmt_f64(end[0]),
                        fmt_f64(end[1]),
                    );
                }
                SketchImportEntity::Arc {
                    center,
                    radius,
                    start_angle_deg,
                    sweep_deg,
                    ..
                } => {
                    let _ = writeln!(
                        out,
                        "    e{idx} = arc({}, {}, {}, {}, {}) # layer={layer_tag}",
                        fmt_f64(center[0]),
                        fmt_f64(center[1]),
                        fmt_f64(*radius),
                        fmt_f64(*start_angle_deg),
                        fmt_f64(*sweep_deg),
                    );
                }
                SketchImportEntity::Circle { center, radius, .. } => {
                    let _ = writeln!(
                        out,
                        "    e{idx} = circle({}, {}, {}) # layer={layer_tag}",
                        fmt_f64(center[0]),
                        fmt_f64(center[1]),
                        fmt_f64(*radius),
                    );
                }
                SketchImportEntity::LwPolyline {
                    closed, vertices, ..
                } => {
                    let pts = vertices
                        .iter()
                        .map(|v| {
                            format!(
                                "[{}, {}, {}]",
                                fmt_f64(v.point[0]),
                                fmt_f64(v.point[1]),
                                fmt_f64(v.bulge),
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(", ");
                    let _ = writeln!(
                        out,
                        "    e{idx} = lwpolyline(closed={closed}, pts=[{pts}]) # layer={layer_tag}",
                    );
                }
                SketchImportEntity::Spline {
                    degree,
                    control_points,
                    ..
                } => {
                    let pts = control_points
                        .iter()
                        .map(|p| format!("[{}, {}]", fmt_f64(p[0]), fmt_f64(p[1])))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let _ = writeln!(
                        out,
                        "    e{idx} = spline(degree={degree}, pts=[{pts}]) # layer={layer_tag}",
                    );
                }
            }
        }

        out.push_str("}\n");
        out
    }
}

/// Imports 2D sketch geometry (`LINE`, `ARC`, `CIRCLE`, `LWPOLYLINE`, `SPLINE`) from an ASCII
/// DXF `ENTITIES` section into an [`ImportedSketch2d`] DTO.
pub fn import_dxf_sketch(input: &str) -> Result<ImportedSketch2d, IoError> {
    let pairs = parse_group_pairs(input)?;
    let has_sections = pairs
        .iter()
        .any(|&(code, val)| code == 0 && val.eq_ignore_ascii_case("SECTION"));

    let mut in_entities = !has_sections;
    let mut expecting_section_name = false;
    let mut cur_kind: Option<&str> = None;
    let mut cur_pairs: Vec<(i32, &str)> = Vec::new();
    let mut sketch = ImportedSketch2d::default();

    for &(code, val) in &pairs {
        if has_sections {
            if code == 0 && val.eq_ignore_ascii_case("SECTION") {
                if let Some(kind) = cur_kind.take() {
                    decode_entity(kind, &cur_pairs, &mut sketch)?;
                    cur_pairs.clear();
                }
                expecting_section_name = true;
                in_entities = false;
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
                if let Some(kind) = cur_kind.take() {
                    decode_entity(kind, &cur_pairs, &mut sketch)?;
                    cur_pairs.clear();
                }
                in_entities = false;
                continue;
            }
        } else if code == 0 && val.eq_ignore_ascii_case("EOF") {
            break;
        }

        if !in_entities {
            continue;
        }

        if code == 0 {
            if let Some(kind) = cur_kind.take() {
                decode_entity(kind, &cur_pairs, &mut sketch)?;
                cur_pairs.clear();
            }
            cur_kind = Some(val);
        } else if cur_kind.is_some() {
            cur_pairs.push((code, val));
        }
    }

    if let Some(kind) = cur_kind.take() {
        decode_entity(kind, &cur_pairs, &mut sketch)?;
    }

    Ok(sketch)
}

/// Imports 2D sketch geometry from an SVG document into the shared [`ImportedSketch2d`] DTO.
pub fn import_svg_sketch(svg_text: &str) -> Result<ImportedSketch2d, IoError> {
    ImportedSketch2d::from_svg(svg_text)
}

fn push_profile_loop(lp: &ProfileLoop2d, layer: &str, out: &mut Vec<SketchImportEntity>) {
    for seg in &lp.segments {
        match seg {
            ProfileSegment2d::Line { start, end } => {
                out.push(SketchImportEntity::Line {
                    layer: layer.to_string(),
                    start: [canon_f64(start[0]), canon_f64(start[1])],
                    end: [canon_f64(end[0]), canon_f64(end[1])],
                });
            }
            ProfileSegment2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                out.push(SketchImportEntity::Arc {
                    layer: layer.to_string(),
                    center: [canon_f64(center[0]), canon_f64(center[1])],
                    radius: canon_f64(*radius),
                    start_angle_deg: canon_f64(start_angle.to_degrees()),
                    sweep_deg: canon_f64(sweep.to_degrees()),
                });
            }
            ProfileSegment2d::Circle { center, radius, .. } => {
                out.push(SketchImportEntity::Circle {
                    layer: layer.to_string(),
                    center: [canon_f64(center[0]), canon_f64(center[1])],
                    radius: canon_f64(*radius),
                });
            }
            ProfileSegment2d::Nurbs(curve) => {
                let mut control_points = Vec::with_capacity(curve.control_points().len());
                let mut weights = Vec::with_capacity(curve.control_points().len());
                for &[wx, wy, w] in curve.control_points() {
                    let inv_w = if w.abs() > 1e-15 { 1.0 / w } else { 1.0 };
                    control_points.push([canon_f64(wx * inv_w), canon_f64(wy * inv_w)]);
                    weights.push(canon_f64(w));
                }
                out.push(SketchImportEntity::Spline {
                    layer: layer.to_string(),
                    degree: curve.degree(),
                    control_points,
                    knots: curve.knots().iter().map(|&k| canon_f64(k)).collect(),
                    weights,
                });
            }
        }
    }
}

fn parse_group_pairs(input: &str) -> Result<Vec<(i32, &str)>, IoError> {
    let mut lines = input.lines();
    let mut pairs = Vec::new();
    let mut line_no = 0usize;

    while let Some(code_raw) = lines.next() {
        line_no += 1;
        let code_str = code_raw.trim();
        if code_str.is_empty() {
            continue;
        }
        let code = code_str.parse::<i32>().map_err(|_| IoError::Parse {
            format: "DXF".to_string(),
            message: format!("invalid group code '{code_str}' at line {line_no}"),
        })?;
        let Some(val_raw) = lines.next() else {
            return Err(IoError::Parse {
                format: "DXF".to_string(),
                message: format!("missing value for group code {code} at line {line_no}"),
            });
        };
        line_no += 1;
        pairs.push((code, val_raw.trim()));
    }

    Ok(pairs)
}

fn decode_entity(
    kind: &str,
    pairs: &[(i32, &str)],
    out: &mut ImportedSketch2d,
) -> Result<(), IoError> {
    let layer = extract_layer(pairs);

    if kind.eq_ignore_ascii_case("LINE") {
        let x0 = req_f64(pairs, 10, "LINE x0")?;
        let y0 = req_f64(pairs, 20, "LINE y0")?;
        let x1 = req_f64(pairs, 11, "LINE x1")?;
        let y1 = req_f64(pairs, 21, "LINE y1")?;
        out.layers.insert(layer.clone());
        out.entities.push(SketchImportEntity::Line {
            layer,
            start: [canon_f64(x0), canon_f64(y0)],
            end: [canon_f64(x1), canon_f64(y1)],
        });
        return Ok(());
    }

    if kind.eq_ignore_ascii_case("CIRCLE") {
        let cx = req_f64(pairs, 10, "CIRCLE cx")?;
        let cy = req_f64(pairs, 20, "CIRCLE cy")?;
        let r = req_f64(pairs, 40, "CIRCLE radius")?;
        if r <= 0.0 {
            out.warnings
                .push(format!("skipped degenerate CIRCLE with radius {r}"));
            return Ok(());
        }
        out.layers.insert(layer.clone());
        out.entities.push(SketchImportEntity::Circle {
            layer,
            center: [canon_f64(cx), canon_f64(cy)],
            radius: canon_f64(r),
        });
        return Ok(());
    }

    if kind.eq_ignore_ascii_case("ARC") {
        let cx = req_f64(pairs, 10, "ARC cx")?;
        let cy = req_f64(pairs, 20, "ARC cy")?;
        let r = req_f64(pairs, 40, "ARC radius")?;
        let start_deg = req_f64(pairs, 50, "ARC start_angle")?;
        let end_deg = req_f64(pairs, 51, "ARC end_angle")?;
        if r <= 0.0 {
            out.warnings
                .push(format!("skipped degenerate ARC with radius {r}"));
            return Ok(());
        }
        let mut sweep_deg = (end_deg - start_deg).rem_euclid(360.0);
        if sweep_deg.abs() <= 1e-12 {
            sweep_deg = 360.0;
        }
        out.layers.insert(layer.clone());
        out.entities.push(SketchImportEntity::Arc {
            layer,
            center: [canon_f64(cx), canon_f64(cy)],
            radius: canon_f64(r),
            start_angle_deg: canon_f64(start_deg),
            sweep_deg: canon_f64(sweep_deg),
        });
        return Ok(());
    }

    if kind.eq_ignore_ascii_case("LWPOLYLINE") {
        let mut closed = false;
        let mut vertices = Vec::new();
        let mut cur_x: Option<f64> = None;
        let mut cur_y: Option<f64> = None;
        let mut cur_bulge = 0.0_f64;

        for &(code, val) in pairs {
            match code {
                70 => {
                    let flags = val.parse::<i32>().map_err(|_| IoError::Parse {
                        format: "DXF".to_string(),
                        message: format!("invalid LWPOLYLINE flags '{val}'"),
                    })?;
                    closed = (flags & 1) != 0;
                }
                10 => {
                    if let (Some(x), Some(y)) = (cur_x, cur_y) {
                        vertices.push(SketchPolylineVertex {
                            point: [canon_f64(x), canon_f64(y)],
                            bulge: canon_f64(cur_bulge),
                        });
                        cur_y = None;
                        cur_bulge = 0.0;
                    } else if cur_x.is_some() {
                        return Err(IoError::Parse {
                            format: "DXF".to_string(),
                            message: "LWPOLYLINE vertex missing Y coordinate (20)".to_string(),
                        });
                    }
                    cur_x = Some(parse_f64(val, "LWPOLYLINE x")?);
                }
                20 => {
                    cur_y = Some(parse_f64(val, "LWPOLYLINE y")?);
                }
                42 => {
                    cur_bulge = parse_f64(val, "LWPOLYLINE bulge")?;
                }
                _ => {}
            }
        }
        if let (Some(x), Some(y)) = (cur_x, cur_y) {
            vertices.push(SketchPolylineVertex {
                point: [canon_f64(x), canon_f64(y)],
                bulge: canon_f64(cur_bulge),
            });
        } else if cur_x.is_some() {
            return Err(IoError::Parse {
                format: "DXF".to_string(),
                message: "trailing LWPOLYLINE vertex missing Y coordinate (20)".to_string(),
            });
        }

        if vertices.len() < 2 {
            out.warnings.push(format!(
                "skipped degenerate LWPOLYLINE with {} vertices",
                vertices.len()
            ));
            return Ok(());
        }
        out.layers.insert(layer.clone());
        out.entities.push(SketchImportEntity::LwPolyline {
            layer,
            closed,
            vertices,
        });
        return Ok(());
    }

    if kind.eq_ignore_ascii_case("SPLINE") {
        let mut degree: usize = 3;
        let mut knots: Vec<f64> = Vec::new();
        let mut weights: Vec<f64> = Vec::new();
        let mut xs: Vec<f64> = Vec::new();
        let mut ys: Vec<f64> = Vec::new();

        for &(code, val) in pairs {
            match code {
                71 => {
                    degree = val.parse::<usize>().map_err(|_| IoError::Parse {
                        format: "DXF".to_string(),
                        message: format!("invalid SPLINE degree '{val}'"),
                    })?;
                }
                40 => knots.push(canon_f64(parse_f64(val, "SPLINE knot")?)),
                41 => weights.push(canon_f64(parse_f64(val, "SPLINE weight")?)),
                10 => xs.push(canon_f64(parse_f64(val, "SPLINE x")?)),
                20 => ys.push(canon_f64(parse_f64(val, "SPLINE y")?)),
                _ => {}
            }
        }
        if xs.len() != ys.len() {
            return Err(IoError::Parse {
                format: "DXF".to_string(),
                message: format!("SPLINE X/Y count mismatch ({} vs {})", xs.len(), ys.len()),
            });
        }
        if xs.len() < 2 {
            out.warnings.push(format!(
                "skipped degenerate SPLINE with {} control points",
                xs.len()
            ));
            return Ok(());
        }
        let control_points: Vec<[f64; 2]> = xs.into_iter().zip(ys).map(|(x, y)| [x, y]).collect();
        if weights.is_empty() {
            weights = vec![1.0; control_points.len()];
        } else if weights.len() != control_points.len() {
            return Err(IoError::Parse {
                format: "DXF".to_string(),
                message: format!(
                    "SPLINE weight count ({}) does not match control point count ({})",
                    weights.len(),
                    control_points.len()
                ),
            });
        }
        out.layers.insert(layer.clone());
        out.entities.push(SketchImportEntity::Spline {
            layer,
            degree,
            control_points,
            knots,
            weights,
        });
        return Ok(());
    }

    out.warnings
        .push(format!("ignored unsupported DXF entity '{kind}'"));
    Ok(())
}

fn extract_layer(pairs: &[(i32, &str)]) -> String {
    pairs
        .iter()
        .find(|&&(c, _)| c == 8)
        .map(|&(_, v)| sanitize_layer(v))
        .unwrap_or_else(|| "0".to_string())
}

fn sanitize_layer(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

fn req_f64(pairs: &[(i32, &str)], code: i32, label: &str) -> Result<f64, IoError> {
    let raw = pairs
        .iter()
        .find(|&&(c, _)| c == code)
        .map(|&(_, v)| v)
        .ok_or_else(|| IoError::Parse {
            format: "DXF".to_string(),
            message: format!("missing group code {code} ({label})"),
        })?;
    parse_f64(raw, label)
}

fn parse_f64(raw: &str, label: &str) -> Result<f64, IoError> {
    let v = raw.parse::<f64>().map_err(|_| IoError::Parse {
        format: "DXF".to_string(),
        message: format!("invalid float '{raw}' for {label}"),
    })?;
    if !v.is_finite() {
        return Err(IoError::Parse {
            format: "DXF".to_string(),
            message: format!("non-finite float for {label}"),
        });
    }
    Ok(v)
}

fn escape_cst_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' | '\r' => out.push(' '),
            _ => out.push(ch),
        }
    }
    out
}

fn sanitize_comment(raw: &str) -> String {
    raw.chars()
        .map(|c| if c == '\n' || c == '\r' { '_' } else { c })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use calibr_model::CstDocument;

    #[test]
    fn dxf_import_lines_arcs_circles_and_emits_calibr_cst() -> Result<(), Box<dyn std::error::Error>>
    {
        let dxf = concat!(
            "0\nSECTION\n2\nENTITIES\n",
            "0\nLINE\n8\nOUTLINE\n10\n0.0\n20\n0.0\n11\n40.0\n21\n0.0\n",
            "0\nARC\n8\nFILLETS\n10\n40.0\n20\n5.0\n40\n5.0\n50\n270.0\n51\n360.0\n",
            "0\nCIRCLE\n8\nHOLES\n10\n10.0\n20\n10.0\n40\n2.5\n",
            "0\nLWPOLYLINE\n8\nCUTOUT\n90\n4\n70\n1\n",
            "10\n20.0\n20\n5.0\n42\n0.0\n",
            "10\n30.0\n20\n5.0\n42\n0.5\n",
            "10\n30.0\n20\n15.0\n42\n0.0\n",
            "10\n20.0\n20\n15.0\n42\n0.0\n",
            "0\nENDSEC\n0\nEOF\n",
        );

        let imported = import_dxf_sketch(dxf)?;
        assert!(imported.warnings.is_empty());
        assert_eq!(imported.entities.len(), 4);
        assert_eq!(imported.layers.len(), 4);
        assert!(imported.layers.contains("OUTLINE"));
        assert!(imported.layers.contains("FILLETS"));
        assert!(imported.layers.contains("HOLES"));
        assert!(imported.layers.contains("CUTOUT"));

        assert_eq!(
            imported.entities[0],
            SketchImportEntity::Line {
                layer: "OUTLINE".to_string(),
                start: [0.0, 0.0],
                end: [40.0, 0.0],
            }
        );
        assert_eq!(
            imported.entities[1],
            SketchImportEntity::Arc {
                layer: "FILLETS".to_string(),
                center: [40.0, 5.0],
                radius: 5.0,
                start_angle_deg: 270.0,
                sweep_deg: 90.0,
            }
        );
        assert_eq!(
            imported.entities[2],
            SketchImportEntity::Circle {
                layer: "HOLES".to_string(),
                center: [10.0, 10.0],
                radius: 2.5,
            }
        );
        if let SketchImportEntity::LwPolyline {
            layer,
            closed,
            vertices,
        } = &imported.entities[3]
        {
            assert_eq!(layer, "CUTOUT");
            assert!(*closed);
            assert_eq!(vertices.len(), 4);
            assert!((vertices[1].bulge - 0.5).abs() < 1e-12);
        } else {
            return Err("expected LwPolyline at index 3".into());
        }

        let cst_text = imported.to_calibr_sketch_cst("Imported DXF Sketch");
        let cst_doc = CstDocument::parse(&cst_text)?;
        assert_eq!(cst_doc.features().len(), 1);
        let feat = &cst_doc.features()[0];
        assert_eq!(feat.kind, "sketch");
        assert_eq!(feat.name, "Imported DXF Sketch");
        assert!(feat.params.contains_key("e0"));
        assert!(feat.params.contains_key("e1"));
        assert!(feat.params.contains_key("e2"));
        assert!(feat.params.contains_key("e3"));

        // Verify shared SVG -> ImportedSketch2d conversion helper.
        let svg = concat!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 50 50\">",
            "<rect x=\"0\" y=\"0\" width=\"20\" height=\"10\"/>",
            "<circle cx=\"10\" cy=\"5\" r=\"2\"/>",
            "</svg>"
        );
        let svg_sketch = import_svg_sketch(svg)?;
        assert!(svg_sketch.layers.contains("SVG"));
        assert!(
            svg_sketch
                .entities
                .iter()
                .any(|e| matches!(e, SketchImportEntity::Circle { .. }))
        );
        let svg_cst = svg_sketch.to_calibr_sketch_cst("Imported SVG Sketch");
        let svg_doc = CstDocument::parse(&svg_cst)?;
        assert_eq!(svg_doc.features().len(), 1);

        Ok(())
    }
}
