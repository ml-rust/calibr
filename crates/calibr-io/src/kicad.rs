//! Deterministic pure-Rust KiCad 6/7/8 `.kicad_pcb` S-expression importer and B-Rep builder.

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use cadr::brep::{
    BrepModel, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, ProfileSegment2d, SolidId,
    extrude_profile,
};
use serde::{Deserialize, Serialize};

use crate::error::IoError;
use crate::math::canon_f64;

const CHAIN_TOL_MM: f64 = 1e-4;
const BUCKET_SIZE_MM: f64 = 1e-3;

/// Board outline primitive extracted from the KiCad `Edge.Cuts` layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum KicadOutlineEntity {
    /// Axis-aligned rectangle (`gr_rect`).
    Rect {
        /// First corner `[x, y]` in millimetres.
        start: [f64; 2],
        /// Opposite corner `[x, y]` in millimetres.
        end: [f64; 2],
    },
    /// Straight segment (`gr_line`).
    Line {
        /// Start point `[x, y]` in millimetres.
        start: [f64; 2],
        /// End point `[x, y]` in millimetres.
        end: [f64; 2],
    },
    /// Three-point circular arc (`gr_arc` with `start`, `mid`, `end`).
    Arc {
        /// Start point `[x, y]` in millimetres.
        start: [f64; 2],
        /// Interior midpoint `[x, y]` in millimetres.
        mid: [f64; 2],
        /// End point `[x, y]` in millimetres.
        end: [f64; 2],
    },
    /// Full circle (`gr_circle`).
    Circle {
        /// Circle center `[x, y]` in millimetres.
        center: [f64; 2],
        /// Positive radius in millimetres.
        radius: f64,
    },
    /// Closed polygon (`gr_poly`).
    Poly {
        /// Ordered polygon vertices `[x, y]` in millimetres.
        points: Vec<[f64; 2]>,
    },
}

/// Plated or non-plated mounting/through-hole extracted from a footprint pad.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KicadDrillHole {
    /// Board-space hole center `[x, y]` in millimetres.
    pub position_mm: [f64; 2],
    /// Circular drill diameter in millimetres.
    pub diameter_mm: f64,
    /// `true` for `thru_hole` (plated), `false` for `np_thru_hole` (non-plated).
    pub plated: bool,
    /// Pad identifier string (may be empty for mechanical mounting holes).
    pub pad_number: String,
    /// Owning footprint reference designator.
    pub footprint_ref: String,
}

/// Copper pad extracted from a footprint (`smd`, `thru_hole`, or `connect`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KicadCopperPad {
    /// Pad identifier string.
    pub number: String,
    /// KiCad pad type (`"smd"`, `"thru_hole"`, `"connect"`).
    pub pad_type: String,
    /// KiCad pad shape (`"rect"`, `"roundrect"`, `"circle"`, `"oval"`, etc.).
    pub shape: String,
    /// Board-space pad center `[x, y]` in millimetres.
    pub position_mm: [f64; 2],
    /// Pad extents `[width, height]` in millimetres.
    pub size_mm: [f64; 2],
    /// Pad rotation in degrees.
    pub rotation_deg: f64,
    /// Layer list declared on the pad.
    pub layers: Vec<String>,
    /// Owning footprint reference designator.
    pub footprint_ref: String,
}

/// Rule keepout zone extracted from `(zone ... (keepout ...) (polygon ...))`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KicadKeepoutZone {
    /// Layers covered by the keepout zone.
    pub layers: Vec<String>,
    /// Closed boundary polygon vertices `[x, y]` in millimetres.
    pub polygon_mm: Vec<[f64; 2]>,
    /// Whether tracks are permitted inside this zone.
    pub tracks_allowed: bool,
    /// Whether vias are permitted inside this zone.
    pub vias_allowed: bool,
    /// Whether pads are permitted inside this zone.
    pub pads_allowed: bool,
    /// Whether copper pours are permitted inside this zone.
    pub copperpour_allowed: bool,
    /// Whether footprints are permitted inside this zone.
    pub footprints_allowed: bool,
}

/// Placed component footprint with optional 3D model reference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KicadComponent {
    /// Library footprint identifier (for example `"Package_BGA:BGA-256"`).
    pub footprint: String,
    /// Reference designator (for example `"U1"`, `"J1"`).
    pub reference: String,
    /// Component value string (empty if omitted).
    pub value: String,
    /// Placement copper layer (for example `"F.Cu"` or `"B.Cu"`).
    pub layer: String,
    /// Board-space placement origin `[x, y]` in millimetres.
    pub position_mm: [f64; 2],
    /// Footprint rotation in degrees.
    pub rotation_deg: f64,
    /// Primary 3D model path declared in `(model "...")`, if present.
    pub model_path: Option<String>,
    /// All 3D model paths declared on this footprint.
    pub model_paths: Vec<String>,
}

/// Structured board data extracted from a KiCad 6/7/8 `.kicad_pcb` file.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct KicadBoard {
    /// Optional KiCad file format version integer from `(version ...)`.
    pub version: Option<u32>,
    /// Optional nominal board thickness in millimetres from `(general (thickness ...))`.
    pub thickness_mm: Option<f64>,
    /// `Edge.Cuts` outline primitives.
    pub outline: Vec<KicadOutlineEntity>,
    /// Extracted through-hole and non-plated mounting holes.
    pub mounting_holes: Vec<KicadDrillHole>,
    /// Extracted copper pads (`smd`, `thru_hole`, `connect`).
    pub copper_pads: Vec<KicadCopperPad>,
    /// Extracted keepout zones.
    pub keepout_zones: Vec<KicadKeepoutZone>,
    /// Extracted component footprints (excluding pure mechanical mounting-hole footprints).
    pub components: Vec<KicadComponent>,
}

impl KicadBoard {
    /// Computes the 2D axis-aligned bounding box `([min_x, min_y], [max_x, max_y])`
    /// of the `Edge.Cuts` board outline in millimetres.
    #[must_use]
    pub fn bounds_mm(&self) -> Option<([f64; 2], [f64; 2])> {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;

        let mut expand = |p: [f64; 2]| {
            min_x = min_x.min(p[0]);
            min_y = min_y.min(p[1]);
            max_x = max_x.max(p[0]);
            max_y = max_y.max(p[1]);
        };

        for ent in &self.outline {
            match ent {
                KicadOutlineEntity::Rect { start, end }
                | KicadOutlineEntity::Line { start, end } => {
                    expand(*start);
                    expand(*end);
                }
                KicadOutlineEntity::Arc { start, mid, end } => {
                    expand(*start);
                    expand(*mid);
                    expand(*end);
                }
                KicadOutlineEntity::Circle { center, radius } => {
                    expand([center[0] - radius, center[1] - radius]);
                    expand([center[0] + radius, center[1] + radius]);
                }
                KicadOutlineEntity::Poly { points } => {
                    for &p in points {
                        expand(p);
                    }
                }
            }
        }

        if min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite() {
            Some((
                [canon_f64(min_x), canon_f64(min_y)],
                [canon_f64(max_x), canon_f64(max_y)],
            ))
        } else {
            None
        }
    }

    /// Returns overall `[width_mm, height_mm]` of the `Edge.Cuts` board outline.
    #[must_use]
    pub fn dimensions_mm(&self) -> Option<[f64; 2]> {
        let (min_pt, max_pt) = self.bounds_mm()?;
        Some([
            canon_f64(max_pt[0] - min_pt[0]),
            canon_f64(max_pt[1] - min_pt[1]),
        ])
    }
}

/// Parses a KiCad 6/7/8 `.kicad_pcb` S-expression payload into a structured [`KicadBoard`].
pub fn import_kicad_pcb(src: &str) -> Result<KicadBoard, IoError> {
    let root = parse_sexpr(src)?;
    let items = root
        .as_list()
        .ok_or_else(|| kicad_err("expected top-level list"))?;
    let head = items
        .first()
        .and_then(SExpr::as_atom)
        .ok_or_else(|| kicad_err("missing root tag"))?;
    if head != "kicad_pcb" {
        return Err(kicad_err(format!(
            "expected root tag 'kicad_pcb', found '{head}'"
        )));
    }

    let mut board = KicadBoard::default();
    for node in items.iter().skip(1) {
        let Some(list) = node.as_list() else {
            continue;
        };
        let Some(tag) = list.first().and_then(SExpr::as_atom) else {
            continue;
        };
        match tag {
            "version" => {
                if let Some(raw) = list.get(1).and_then(SExpr::as_atom)
                    && let Ok(v) = raw.parse::<u32>()
                {
                    board.version = Some(v);
                }
            }
            "general" => {
                if let Some(thick_node) = find_child(list, "thickness")
                    && let Some(raw) = thick_node.get(1).and_then(SExpr::as_atom)
                {
                    board.thickness_mm = Some(parse_kicad_f64(raw, "general thickness")?);
                }
            }
            "gr_rect" => {
                if is_edge_cuts(list) {
                    let start = req_xy_child(list, "start")?;
                    let end = req_xy_child(list, "end")?;
                    board.outline.push(KicadOutlineEntity::Rect { start, end });
                }
            }
            "gr_line" => {
                if is_edge_cuts(list) {
                    let start = req_xy_child(list, "start")?;
                    let end = req_xy_child(list, "end")?;
                    board.outline.push(KicadOutlineEntity::Line { start, end });
                }
            }
            "gr_arc" => {
                if is_edge_cuts(list) {
                    let start = req_xy_child(list, "start")?;
                    let mid = req_xy_child(list, "mid")?;
                    let end = req_xy_child(list, "end")?;
                    board
                        .outline
                        .push(KicadOutlineEntity::Arc { start, mid, end });
                }
            }
            "gr_circle" => {
                if is_edge_cuts(list) {
                    let center = req_xy_child(list, "center")?;
                    let end = req_xy_child(list, "end")?;
                    let radius = (end[0] - center[0]).hypot(end[1] - center[1]);
                    if radius > 1e-9 {
                        board.outline.push(KicadOutlineEntity::Circle {
                            center,
                            radius: canon_f64(radius),
                        });
                    }
                }
            }
            "gr_poly" => {
                if is_edge_cuts(list) {
                    let points = extract_pts_list(list)?;
                    if points.len() >= 3 {
                        board.outline.push(KicadOutlineEntity::Poly { points });
                    }
                }
            }
            "footprint" | "module" => {
                parse_footprint(list, &mut board)?;
            }
            "zone" => {
                if let Some(kz) = parse_keepout_zone(list)? {
                    board.keepout_zones.push(kz);
                }
            }
            _ => {}
        }
    }

    Ok(board)
}

/// Builds a watertight extruded B-Rep solid from a [`KicadBoard`]'s `Edge.Cuts` outline and
/// mounting holes at the given `thickness_mm`.
pub fn kicad_board_to_brep(
    board: &KicadBoard,
    thickness_mm: f64,
) -> Result<(BrepModel, SolidId), IoError> {
    if !thickness_mm.is_finite() || thickness_mm <= 0.0 {
        return Err(IoError::InvalidInput(format!(
            "PCB thickness_mm must be finite and positive, got {thickness_mm}"
        )));
    }
    if board.outline.is_empty() {
        return Err(IoError::InvalidInput(
            "KiCad board contains no Edge.Cuts outline geometry".to_string(),
        ));
    }

    let mut closed_loops: Vec<ProfileLoop2d> = Vec::new();
    let mut open_segs: Vec<ProfileSegment2d> = Vec::new();

    for ent in &board.outline {
        match ent {
            KicadOutlineEntity::Rect { start, end } => {
                let x0 = start[0].min(end[0]);
                let x1 = start[0].max(end[0]);
                let y0 = start[1].min(end[1]);
                let y1 = start[1].max(end[1]);
                if (x1 - x0) <= 1e-9 || (y1 - y0) <= 1e-9 {
                    return Err(IoError::InvalidInput(
                        "degenerate Edge.Cuts gr_rect with zero area".to_string(),
                    ));
                }
                closed_loops.push(ProfileLoop2d::from_segments(vec![
                    ProfileSegment2d::Line {
                        start: [x0, y0],
                        end: [x1, y0],
                    },
                    ProfileSegment2d::Line {
                        start: [x1, y0],
                        end: [x1, y1],
                    },
                    ProfileSegment2d::Line {
                        start: [x1, y1],
                        end: [x0, y1],
                    },
                    ProfileSegment2d::Line {
                        start: [x0, y1],
                        end: [x0, y0],
                    },
                ])?);
            }
            KicadOutlineEntity::Circle { center, radius } => {
                closed_loops.push(ProfileLoop2d::from_segments(vec![
                    ProfileSegment2d::Circle {
                        center: *center,
                        radius: *radius,
                        ccw: true,
                    },
                ])?);
            }
            KicadOutlineEntity::Poly { points } => {
                closed_loops.push(ProfileLoop2d::polygon(points)?);
            }
            KicadOutlineEntity::Line { start, end } => {
                if (end[0] - start[0]).hypot(end[1] - start[1]) > 1e-12 {
                    open_segs.push(ProfileSegment2d::Line {
                        start: *start,
                        end: *end,
                    });
                }
            }
            KicadOutlineEntity::Arc { start, mid, end } => {
                open_segs.push(three_point_arc_segment(*start, *mid, *end));
            }
        }
    }

    if !open_segs.is_empty() {
        let chained = chain_outline_segments(&open_segs)?;
        closed_loops.extend(chained);
    }

    if closed_loops.is_empty() {
        return Err(IoError::InvalidInput(
            "Edge.Cuts outline produced zero closed loops".to_string(),
        ));
    }

    // Select the loop with maximum absolute enclosed area as the board outer boundary;
    // any remaining Edge.Cuts loops act as interior board cutouts.
    let mut best_idx = 0usize;
    let mut best_area = -1.0_f64;
    for (idx, lp) in closed_loops.iter().enumerate() {
        let area = lp.signed_area()?.abs();
        if area > best_area {
            best_area = area;
            best_idx = idx;
        }
    }

    let outer = closed_loops.swap_remove(best_idx);
    let mut holes = closed_loops;

    for hole in &board.mounting_holes {
        if hole.diameter_mm.is_finite() && hole.diameter_mm > 1e-6 {
            let radius = 0.5 * hole.diameter_mm;
            holes.push(ProfileLoop2d::from_segments(vec![
                ProfileSegment2d::Circle {
                    center: hole.position_mm,
                    radius,
                    ccw: false,
                },
            ])?);
        }
    }

    let profile = Profile2d::new(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        outer,
        holes,
    )?
    .validate_and_normalize()?;

    let mut model = BrepModel::new();
    let (solid, _hist) = extrude_profile(
        &mut model,
        &profile,
        ExtrudeConfig::new(thickness_mm, false, OriginFeature::new(1, 0)),
    )?;
    model.check_manifold_and_euler(solid)?;

    Ok((model, solid))
}

fn parse_footprint(list: &[SExpr], board: &mut KicadBoard) -> Result<(), IoError> {
    let fp_name = list
        .get(1)
        .and_then(SExpr::as_atom)
        .unwrap_or_default()
        .to_string();
    let layer = find_child(list, "layer")
        .and_then(|c| c.get(1))
        .and_then(SExpr::as_atom)
        .unwrap_or("F.Cu")
        .to_string();

    let (fp_pos, fp_rot_deg) = if let Some(at_node) = find_child(list, "at") {
        parse_at(at_node)?
    } else {
        ([0.0, 0.0], 0.0)
    };

    let mut reference = String::new();
    let mut value = String::new();
    let mut model_paths = Vec::new();
    let mut has_copper_pad = false;
    let mut has_any_pad = false;

    for child in list.iter().skip(2) {
        let Some(sub) = child.as_list() else {
            continue;
        };
        let Some(tag) = sub.first().and_then(SExpr::as_atom) else {
            continue;
        };
        match tag {
            "fp_text" => {
                if let (Some(kind), Some(text)) = (
                    sub.get(1).and_then(SExpr::as_atom),
                    sub.get(2).and_then(SExpr::as_atom),
                ) {
                    if kind == "reference" && reference.is_empty() {
                        reference = text.to_string();
                    } else if kind == "value" && value.is_empty() {
                        value = text.to_string();
                    }
                }
            }
            "property" => {
                if let (Some(key), Some(val)) = (
                    sub.get(1).and_then(SExpr::as_atom),
                    sub.get(2).and_then(SExpr::as_atom),
                ) {
                    if key == "Reference" && reference.is_empty() {
                        reference = val.to_string();
                    } else if key == "Value" && value.is_empty() {
                        value = val.to_string();
                    }
                }
            }
            "model" => {
                if let Some(path) = sub.get(1).and_then(SExpr::as_atom)
                    && !path.is_empty()
                {
                    model_paths.push(path.to_string());
                }
            }
            _ => {}
        }
    }

    for child in list.iter().skip(2) {
        let Some(sub) = child.as_list() else {
            continue;
        };
        if sub.first().and_then(SExpr::as_atom) != Some("pad") {
            continue;
        }
        has_any_pad = true;
        let pad_num = sub
            .get(1)
            .and_then(SExpr::as_atom)
            .unwrap_or_default()
            .to_string();
        let pad_type = sub
            .get(2)
            .and_then(SExpr::as_atom)
            .unwrap_or_default()
            .to_string();
        let shape = sub
            .get(3)
            .and_then(SExpr::as_atom)
            .unwrap_or_default()
            .to_string();

        let (local_pos, pad_rot) = if let Some(at_node) = find_child(sub, "at") {
            parse_at(at_node)?
        } else {
            ([0.0, 0.0], 0.0)
        };
        let board_pos = transform_footprint_point(fp_pos, fp_rot_deg, local_pos);

        let size_mm = if let Some(sz) = find_child(sub, "size") {
            parse_xy_args(sz, "pad size")?
        } else {
            [0.0, 0.0]
        };

        let layers = find_child(sub, "layers")
            .map(|l| {
                l.iter()
                    .skip(1)
                    .filter_map(SExpr::as_atom)
                    .map(ToOwned::to_owned)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        if (pad_type == "np_thru_hole" || pad_type == "thru_hole")
            && let Some(drill_node) = find_child(sub, "drill")
            && let Some(dia) = parse_drill_diameter(drill_node)?
            && dia > 0.0
        {
            board.mounting_holes.push(KicadDrillHole {
                position_mm: board_pos,
                diameter_mm: canon_f64(dia),
                plated: pad_type == "thru_hole",
                pad_number: pad_num.clone(),
                footprint_ref: reference.clone(),
            });
        }

        if pad_type != "np_thru_hole" {
            has_copper_pad = true;
            board.copper_pads.push(KicadCopperPad {
                number: pad_num,
                pad_type,
                shape,
                position_mm: board_pos,
                size_mm,
                rotation_deg: canon_f64(pad_rot),
                layers,
                footprint_ref: reference.clone(),
            });
        }
    }

    // Pure mechanical mounting holes have only np_thru_hole pads and no 3D model.
    let is_pure_mounting_hole = has_any_pad && !has_copper_pad && model_paths.is_empty();
    if !is_pure_mounting_hole {
        let model_path = model_paths.first().cloned();
        board.components.push(KicadComponent {
            footprint: fp_name,
            reference,
            value,
            layer,
            position_mm: fp_pos,
            rotation_deg: fp_rot_deg,
            model_path,
            model_paths,
        });
    }

    Ok(())
}

fn parse_keepout_zone(list: &[SExpr]) -> Result<Option<KicadKeepoutZone>, IoError> {
    let Some(keepout) = find_child(list, "keepout") else {
        return Ok(None);
    };

    let mut layers = Vec::new();
    if let Some(layer_node) = find_child(list, "layer")
        && let Some(l) = layer_node.get(1).and_then(SExpr::as_atom)
    {
        layers.push(l.to_string());
    }
    if let Some(layers_node) = find_child(list, "layers") {
        for item in layers_node.iter().skip(1) {
            if let Some(l) = item.as_atom() {
                layers.push(l.to_string());
            }
        }
    }

    let polygon_mm = if let Some(poly) = find_child(list, "polygon") {
        extract_pts_list(poly)?
    } else {
        Vec::new()
    };

    Ok(Some(KicadKeepoutZone {
        layers,
        polygon_mm,
        tracks_allowed: parse_keepout_flag(keepout, "tracks"),
        vias_allowed: parse_keepout_flag(keepout, "vias"),
        pads_allowed: parse_keepout_flag(keepout, "pads"),
        copperpour_allowed: parse_keepout_flag(keepout, "copperpour"),
        footprints_allowed: parse_keepout_flag(keepout, "footprints"),
    }))
}

fn parse_keepout_flag(keepout: &[SExpr], key: &str) -> bool {
    find_child(keepout, key)
        .and_then(|c| c.get(1))
        .and_then(SExpr::as_atom)
        .is_none_or(|val| val == "allowed")
}

fn parse_drill_diameter(drill_node: &[SExpr]) -> Result<Option<f64>, IoError> {
    let Some(first) = drill_node.get(1).and_then(SExpr::as_atom) else {
        return Ok(None);
    };
    if first == "oval" {
        let Some(dx_raw) = drill_node.get(2).and_then(SExpr::as_atom) else {
            return Ok(None);
        };
        let dx = parse_kicad_f64(dx_raw, "oval drill dx")?;
        let dy = if let Some(dy_raw) = drill_node.get(3).and_then(SExpr::as_atom) {
            parse_kicad_f64(dy_raw, "oval drill dy")?
        } else {
            dx
        };
        Ok(Some(dx.min(dy)))
    } else {
        Ok(Some(parse_kicad_f64(first, "drill diameter")?))
    }
}

fn transform_footprint_point(fp_pos: [f64; 2], fp_rot_deg: f64, local: [f64; 2]) -> [f64; 2] {
    if local[0].abs() <= 1e-15 && local[1].abs() <= 1e-15 {
        return [canon_f64(fp_pos[0]), canon_f64(fp_pos[1])];
    }
    let rad = fp_rot_deg.to_radians();
    let (s, c) = rad.sin_cos();
    let x = fp_pos[0] + local[0] * c + local[1] * s;
    let y = fp_pos[1] - local[0] * s + local[1] * c;
    [canon_f64(x), canon_f64(y)]
}

fn is_edge_cuts(list: &[SExpr]) -> bool {
    find_child(list, "layer")
        .and_then(|c| c.get(1))
        .and_then(SExpr::as_atom)
        .is_some_and(|l| l == "Edge.Cuts")
}

fn find_child<'a>(list: &'a [SExpr], name: &str) -> Option<&'a [SExpr]> {
    list.iter().skip(1).find_map(|node| {
        let sub = node.as_list()?;
        if sub.first().and_then(SExpr::as_atom) == Some(name) {
            Some(sub)
        } else {
            None
        }
    })
}

fn req_xy_child(list: &[SExpr], name: &str) -> Result<[f64; 2], IoError> {
    let child =
        find_child(list, name).ok_or_else(|| kicad_err(format!("missing '({name} x y)' child")))?;
    parse_xy_args(child, name)
}

fn parse_xy_args(node: &[SExpr], label: &str) -> Result<[f64; 2], IoError> {
    let x_raw = node
        .get(1)
        .and_then(SExpr::as_atom)
        .ok_or_else(|| kicad_err(format!("missing x coordinate in '{label}'")))?;
    let y_raw = node
        .get(2)
        .and_then(SExpr::as_atom)
        .ok_or_else(|| kicad_err(format!("missing y coordinate in '{label}'")))?;
    Ok([
        canon_f64(parse_kicad_f64(x_raw, label)?),
        canon_f64(parse_kicad_f64(y_raw, label)?),
    ])
}

fn parse_at(at_node: &[SExpr]) -> Result<([f64; 2], f64), IoError> {
    let pos = parse_xy_args(at_node, "at")?;
    let rot = if let Some(rot_raw) = at_node.get(3).and_then(SExpr::as_atom) {
        canon_f64(parse_kicad_f64(rot_raw, "at rotation")?)
    } else {
        0.0
    };
    Ok((pos, rot))
}

fn extract_pts_list(parent: &[SExpr]) -> Result<Vec<[f64; 2]>, IoError> {
    let Some(pts_node) = find_child(parent, "pts") else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for item in pts_node.iter().skip(1) {
        if let Some(sub) = item.as_list()
            && sub.first().and_then(SExpr::as_atom) == Some("xy")
        {
            out.push(parse_xy_args(sub, "xy")?);
        }
    }
    Ok(out)
}

fn three_point_arc_segment(p1: [f64; 2], p2: [f64; 2], p3: [f64; 2]) -> ProfileSegment2d {
    let d = 2.0 * (p1[0] * (p2[1] - p3[1]) + p2[0] * (p3[1] - p1[1]) + p3[0] * (p1[1] - p2[1]));
    if d.abs() <= 1e-12 {
        return ProfileSegment2d::Line { start: p1, end: p3 };
    }
    let a2 = p1[0] * p1[0] + p1[1] * p1[1];
    let b2 = p2[0] * p2[0] + p2[1] * p2[1];
    let c2 = p3[0] * p3[0] + p3[1] * p3[1];
    let cx = (a2 * (p2[1] - p3[1]) + b2 * (p3[1] - p1[1]) + c2 * (p1[1] - p2[1])) / d;
    let cy = (a2 * (p3[0] - p2[0]) + b2 * (p1[0] - p3[0]) + c2 * (p2[0] - p1[0])) / d;
    let radius = (p1[0] - cx).hypot(p1[1] - cy);

    let a1 = (p1[1] - cy).atan2(p1[0] - cx);
    let a_mid = (p2[1] - cy).atan2(p2[0] - cx);
    let a3 = (p3[1] - cy).atan2(p3[0] - cx);

    let ccw_end = (a3 - a1).rem_euclid(TAU);
    let ccw_mid = (a_mid - a1).rem_euclid(TAU);
    let sweep = if ccw_mid <= ccw_end {
        ccw_end
    } else {
        ccw_end - TAU
    };

    ProfileSegment2d::Arc {
        center: [canon_f64(cx), canon_f64(cy)],
        radius,
        start_angle: a1,
        sweep,
    }
}

fn chain_outline_segments(segs: &[ProfileSegment2d]) -> Result<Vec<ProfileLoop2d>, IoError> {
    let n = segs.len();
    let mut ends: Vec<([f64; 2], [f64; 2])> = Vec::with_capacity(n);
    let mut buckets: BTreeMap<[i64; 2], Vec<(usize, bool)>> = BTreeMap::new();

    for (idx, seg) in segs.iter().enumerate() {
        let s = seg.start_point()?;
        let e = seg.end_point()?;
        ends.push((s, e));
        buckets.entry(quant_pt(s)).or_default().push((idx, true));
        buckets.entry(quant_pt(e)).or_default().push((idx, false));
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

        while dist_2d(curr_end, loop_start) > CHAIN_TOL_MM {
            let base = quant_pt(curr_end);
            let mut best: Option<(f64, usize, bool)> = None;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    if let Some(cands) = buckets.get(&[base[0] + dx, base[1] + dy]) {
                        for &(idx, forward) in cands {
                            if used[idx] {
                                continue;
                            }
                            let cand_pt = if forward { ends[idx].0 } else { ends[idx].1 };
                            let d = dist_2d(curr_end, cand_pt);
                            if d <= CHAIN_TOL_MM {
                                match best {
                                    None => best = Some((d, idx, forward)),
                                    Some((bd, b_idx, _))
                                        if d < bd - 1e-15
                                            || ((d - bd).abs() <= 1e-15 && idx < b_idx) =>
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
            let Some((_, next_idx, forward)) = best else {
                return Err(kicad_err(format!(
                    "unclosed Edge.Cuts outline ending at [{:.4}, {:.4}]",
                    curr_end[0], curr_end[1]
                )));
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

        loops.push(ProfileLoop2d::from_segments(chain)?);
    }

    Ok(loops)
}

#[inline]
fn quant_pt(p: [f64; 2]) -> [i64; 2] {
    [
        (p[0] / BUCKET_SIZE_MM).round() as i64,
        (p[1] / BUCKET_SIZE_MM).round() as i64,
    ]
}

#[inline]
fn dist_2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn parse_kicad_f64(raw: &str, label: &str) -> Result<f64, IoError> {
    let v = raw
        .parse::<f64>()
        .map_err(|_| kicad_err(format!("invalid float '{raw}' for {label}")))?;
    if !v.is_finite() {
        return Err(kicad_err(format!("non-finite float for {label}")));
    }
    Ok(v)
}

fn kicad_err(msg: impl Into<String>) -> IoError {
    IoError::Parse {
        format: "KiCad".to_string(),
        message: msg.into(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SExpr {
    Atom(String),
    List(Vec<SExpr>),
}

impl SExpr {
    fn as_atom(&self) -> Option<&str> {
        match self {
            Self::Atom(s) => Some(s.as_str()),
            Self::List(_) => None,
        }
    }

    fn as_list(&self) -> Option<&[SExpr]> {
        match self {
            Self::List(items) => Some(items.as_slice()),
            Self::Atom(_) => None,
        }
    }
}

fn parse_sexpr(src: &str) -> Result<SExpr, IoError> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut stack: Vec<Vec<SExpr>> = Vec::new();
    let mut root: Option<SExpr> = None;

    while i < n {
        while i < n && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        match bytes[i] {
            b'(' => {
                stack.push(Vec::new());
                i += 1;
            }
            b')' => {
                let Some(finished) = stack.pop() else {
                    return Err(kicad_err(format!("unexpected ')' at byte {i}")));
                };
                let expr = SExpr::List(finished);
                if let Some(parent) = stack.last_mut() {
                    parent.push(expr);
                } else if root.is_none() {
                    root = Some(expr);
                } else {
                    return Err(kicad_err("multiple top-level S-expressions"));
                }
                i += 1;
            }
            b'"' => {
                i += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < n {
                    if bytes[i] == b'\\' {
                        i += 1;
                        if i >= n {
                            return Err(kicad_err("unterminated escape in quoted string"));
                        }
                        match bytes[i] {
                            b'n' => s.push('\n'),
                            b'r' => s.push('\r'),
                            b't' => s.push('\t'),
                            b'"' => s.push('"'),
                            b'\\' => s.push('\\'),
                            other => s.push(other as char),
                        }
                        i += 1;
                    } else if bytes[i] == b'"' {
                        closed = true;
                        i += 1;
                        break;
                    } else {
                        let ch_start = i;
                        while i < n && bytes[i] != b'"' && bytes[i] != b'\\' {
                            i += 1;
                        }
                        s.push_str(&src[ch_start..i]);
                    }
                }
                if !closed {
                    return Err(kicad_err("unterminated quoted string"));
                }
                let expr = SExpr::Atom(s);
                if let Some(parent) = stack.last_mut() {
                    parent.push(expr);
                } else {
                    return Err(kicad_err("unexpected string outside top-level list"));
                }
            }
            _ => {
                let start = i;
                while i < n
                    && !bytes[i].is_ascii_whitespace()
                    && bytes[i] != b'('
                    && bytes[i] != b')'
                    && bytes[i] != b'"'
                {
                    i += 1;
                }
                let expr = SExpr::Atom(src[start..i].to_string());
                if let Some(parent) = stack.last_mut() {
                    parent.push(expr);
                } else {
                    return Err(kicad_err("unexpected atom outside top-level list"));
                }
            }
        }
    }

    if !stack.is_empty() {
        return Err(kicad_err("unclosed '(' in S-expression"));
    }

    root.ok_or_else(|| kicad_err("empty KiCad PCB payload"))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    #[test]
    fn kicad_pcb_import_extracts_outline_drills_components_and_builds_brep()
    -> Result<(), Box<dyn std::error::Error>> {
        let pcb = r#"(kicad_pcb
  (version 20240108)
  (generator "pcbnew")
  (general
    (thickness 1.6)
  )
  (gr_rect
    (start 0 0)
    (end 85 56)
    (stroke (width 0.1) (type default))
    (fill none)
    (layer "Edge.Cuts")
  )
  (footprint "MountingHole:MountingHole_2.75mm"
    (layer "F.Cu")
    (at 3.5 3.5)
    (property "Reference" "H1")
    (pad "" np_thru_hole circle (at 0 0) (size 2.75 2.75) (drill 2.75) (layers "*.Cu" "*.Mask"))
  )
  (footprint "MountingHole:MountingHole_2.75mm"
    (layer "F.Cu")
    (at 61.5 3.5)
    (property "Reference" "H2")
    (pad "" np_thru_hole circle (at 0 0) (size 2.75 2.75) (drill 2.75) (layers "*.Cu" "*.Mask"))
  )
  (footprint "MountingHole:MountingHole_2.75mm"
    (layer "F.Cu")
    (at 3.5 52.5)
    (property "Reference" "H3")
    (pad "" np_thru_hole circle (at 0 0) (size 2.75 2.75) (drill 2.75) (layers "*.Cu" "*.Mask"))
  )
  (footprint "MountingHole:MountingHole_2.75mm"
    (layer "F.Cu")
    (at 61.5 52.5)
    (property "Reference" "H4")
    (pad "" np_thru_hole circle (at 0 0) (size 2.75 2.75) (drill 2.75) (layers "*.Cu" "*.Mask"))
  )
  (footprint "Package_BGA:BGA-256_14x14mm"
    (layer "F.Cu")
    (at 30 28 90)
    (fp_text reference "U1" (at 0 -8) (layer "F.SilkS"))
    (fp_text value "SOC_MAIN" (at 0 8) (layer "F.Fab"))
    (pad "A1" smd circle (at -6 -6) (size 0.45 0.45) (layers "F.Cu" "F.Paste" "F.Mask"))
    (pad "A2" smd circle (at -5 -6) (size 0.45 0.45) (layers "F.Cu" "F.Paste" "F.Mask"))
    (model "${KICAD8_3DMODEL_DIR}/Package_BGA.3dshapes/BGA-256_14x14mm.step"
      (offset (xyz 0 0 0))
      (scale (xyz 1 1 1))
      (rotate (xyz 0 0 0))
    )
  )
  (footprint "Connector_USB:USB_C_Receptacle"
    (layer "F.Cu")
    (at 11.2 53.5 180)
    (property "Reference" "J1")
    (property "Value" "USB_C")
    (pad "1" smd roundrect (at -2.5 0) (size 0.6 1.2) (layers "F.Cu" "F.Paste" "F.Mask"))
    (model "${KICAD8_3DMODEL_DIR}/Connector_USB.3dshapes/USB_C_Receptacle.step")
  )
  (zone
    (net 0)
    (net_name "")
    (layer "F.Cu")
    (keepout
      (tracks not_allowed)
      (vias not_allowed)
      (pads allowed)
      (copperpour not_allowed)
      (footprints not_allowed)
    )
    (polygon
      (pts
        (xy 70 5)
        (xy 82 5)
        (xy 82 20)
        (xy 70 20)
      )
    )
  )
)"#;

        let board = import_kicad_pcb(pcb)?;
        assert_eq!(board.version, Some(20240108));
        assert_eq!(board.thickness_mm, Some(1.6));

        let dims = board
            .dimensions_mm()
            .ok_or("expected non-empty board dimensions")?;
        assert!((dims[0] - 85.0).abs() < 1e-9);
        assert!((dims[1] - 56.0).abs() < 1e-9);

        assert_eq!(board.mounting_holes.len(), 4);
        for hole in &board.mounting_holes {
            assert!(!hole.plated);
            assert!((hole.diameter_mm - 2.75).abs() < 1e-9);
        }

        assert_eq!(board.components.len(), 2);
        assert_eq!(board.components[0].reference, "U1");
        assert_eq!(board.components[0].rotation_deg, 90.0);
        assert!(
            board.components[0]
                .model_path
                .as_deref()
                .is_some_and(|p| p.ends_with("BGA-256_14x14mm.step"))
        );
        assert_eq!(board.components[1].reference, "J1");
        assert_eq!(board.components[1].rotation_deg, 180.0);
        assert!(
            board.components[1]
                .model_path
                .as_deref()
                .is_some_and(|p| p.ends_with("USB_C_Receptacle.step"))
        );

        assert_eq!(board.copper_pads.len(), 3);
        assert_eq!(board.keepout_zones.len(), 1);
        assert!(!board.keepout_zones[0].tracks_allowed);
        assert!(!board.keepout_zones[0].vias_allowed);
        assert!(board.keepout_zones[0].pads_allowed);
        assert!(!board.keepout_zones[0].copperpour_allowed);
        assert!(!board.keepout_zones[0].footprints_allowed);
        assert_eq!(board.keepout_zones[0].polygon_mm.len(), 4);

        let (model, solid) = kicad_board_to_brep(&board, 1.6)?;
        let report = model.check_manifold_and_euler(solid)?;
        let expected_vol = (85.0 * 56.0 - 4.0 * PI * 1.375_f64.powi(2)) * 1.6;
        let rel_err = (report.volume - expected_vol).abs() / expected_vol;
        assert!(
            rel_err < 0.01,
            "expected PCB volume {expected_vol:.4} mm^3, got {:.4} mm^3 (rel_err={rel_err:.6})",
            report.volume
        );

        Ok(())
    }
}
