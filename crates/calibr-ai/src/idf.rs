//! Pure-Rust IDF 3.0 ECAD interchange (`.emn` board and `.emp` footprint library) and
//! parametric `.calibr` CST compilation.

use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::fmt;

use calibr_model::CstDocument;
use calibr_sketch::{Sketch2d, extract_profiles};
use serde::{Deserialize, Serialize};

use crate::error::AiError;

const THOU_TO_MM: f64 = 0.0254;
const LOOP_CLOSE_TOL_MM: f64 = 1e-9;
const MIN_POLY_AREA_MM2: f64 = 1e-9;
const ZERO_SNAP_TOL: f64 = 1e-12;

/// Length unit declared by an IDF 3.0 `.emn` board or `.emp` footprint section.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum IdfUnit {
    /// Millimeters (`MM`, `1.0 mm`).
    Millimetre,
    /// Thousandths of an inch (`THOU`, `0.0254 mm`).
    Thou,
}

impl IdfUnit {
    /// Returns the multiplicative conversion factor from `self` into millimeters.
    #[inline]
    pub const fn to_mm_scale(self) -> f64 {
        match self {
            Self::Millimetre => 1.0,
            Self::Thou => THOU_TO_MM,
        }
    }

    /// Returns the canonical IDF 3.0 unit keyword (`MM` or `THOU`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Millimetre => "MM",
            Self::Thou => "THOU",
        }
    }
}

impl fmt::Display for IdfUnit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// PCB outer perimeter and uniform board thickness in millimeters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdfBoardOutline {
    /// Uniform substrate thickness in millimeters (`> 0`).
    pub thickness_mm: f64,
    /// Closed outer 2D polygon vertices `[x, y]` in millimeters.
    pub loop_2d: Vec<[f64; 2]>,
}

/// Drilled mounting or component hole on the PCB substrate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdfDrilledHole {
    /// Hole diameter in millimeters (`> 0`).
    pub diameter_mm: f64,
    /// Board X coordinate in millimeters.
    pub x_mm: f64,
    /// Board Y coordinate in millimeters.
    pub y_mm: f64,
    /// Plating mode (`PTH` or `NPTH`).
    pub plating: String,
    /// Owning discipline (`ECAD`, `MCAD`, or `UNOWNED`).
    pub owner: String,
}

/// Placed ECAD component instance referencing an [`IdfFootprint`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdfPlacement {
    /// Footprint geometry name matching an `.emp` entry.
    pub package_name: String,
    /// Electrical/mechanical part number.
    pub part_number: String,
    /// Component reference designator (for example `U1`, `R12`).
    pub ref_des: String,
    /// Placement origin X coordinate on the PCB in millimeters.
    pub x_mm: f64,
    /// Placement origin Y coordinate on the PCB in millimeters.
    pub y_mm: f64,
    /// Counter-clockwise board rotation angle in degrees.
    pub rotation_deg: f64,
    /// `true` when mounted on the top (`+Z`) side, `false` when mounted on the bottom (`-Z`) side.
    pub side_top: bool,
}

/// Component placement keepout region on the top or bottom side of the PCB.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdfKeepout {
    /// Maximum allowed height in millimeters (`0.0` denotes unrestricted/full exclusion).
    pub height_mm: f64,
    /// Closed 2D keepout boundary polygon `[x, y]` in millimeters.
    pub loop_2d: Vec<[f64; 2]>,
    /// `true` for top-side keepout, `false` for bottom-side keepout.
    pub side_top: bool,
}

/// Reusable ECAD component footprint geometry from an IDF 3.0 `.emp` library file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdfFootprint {
    /// Package / geometry identifier.
    pub package_name: String,
    /// Manufacturer or CAD part number.
    pub part_number: String,
    /// Extruded component height in millimeters (`>= 0`).
    pub height_mm: f64,
    /// Local 2D footprint outline `[u, v]` in millimeters relative to placement origin.
    pub outline_2d: Vec<[f64; 2]>,
}

/// Complete parsed IDF 3.0 board interchange assembly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdfBoard {
    /// Board name from the `.HEADER` section.
    pub board_name: String,
    /// Source file display/export unit.
    pub unit: IdfUnit,
    /// PCB outline and substrate thickness.
    pub outline: IdfBoardOutline,
    /// Drilled mounting and tooling holes.
    pub holes: Vec<IdfDrilledHole>,
    /// Placement keepout zones.
    pub keepouts: Vec<IdfKeepout>,
    /// Component placement instances.
    pub placements: Vec<IdfPlacement>,
}

/// Parses an IDF 3.0 `.emn` board file into an [`IdfBoard`].
pub fn parse_idf_emn(src: &str) -> Result<IdfBoard, AiError> {
    let lines = collect_nonempty_lines(src)?;
    let mut idx = 0usize;

    let mut header: Option<(String, IdfUnit)> = None;
    let mut outline: Option<IdfBoardOutline> = None;
    let mut holes = Vec::new();
    let mut keepouts = Vec::new();
    let mut placements = Vec::new();

    while idx < lines.len() {
        let (line_no, tokens) = &lines[idx];
        let kw = tokens[0].to_ascii_uppercase();
        match kw.as_str() {
            ".HEADER" => {
                if header.is_some() {
                    return Err(AiError::Idf(format!(
                        "line {line_no}: duplicate `.HEADER` section"
                    )));
                }
                let (h, next_idx) = parse_emn_header(&lines, idx)?;
                header = Some(h);
                idx = next_idx;
            }
            ".BOARD_OUTLINE" => {
                let (_, unit) = header.as_ref().ok_or_else(|| {
                    AiError::Idf(format!(
                        "line {line_no}: `.BOARD_OUTLINE` encountered before `.HEADER`"
                    ))
                })?;
                if outline.is_some() {
                    return Err(AiError::Idf(format!(
                        "line {line_no}: duplicate `.BOARD_OUTLINE` section"
                    )));
                }
                let (parsed_outline, next_idx) = parse_board_outline(&lines, idx, *unit)?;
                outline = Some(parsed_outline);
                idx = next_idx;
            }
            ".DRILLED_HOLES" => {
                let (_, unit) = header.as_ref().ok_or_else(|| {
                    AiError::Idf(format!(
                        "line {line_no}: `.DRILLED_HOLES` encountered before `.HEADER`"
                    ))
                })?;
                let next_idx = parse_drilled_holes(&lines, idx, *unit, &mut holes)?;
                idx = next_idx;
            }
            ".PLACE_KEEPOUT" => {
                let (_, unit) = header.as_ref().ok_or_else(|| {
                    AiError::Idf(format!(
                        "line {line_no}: `.PLACE_KEEPOUT` encountered before `.HEADER`"
                    ))
                })?;
                let (keepout, next_idx) = parse_place_keepout(&lines, idx, *unit)?;
                keepouts.push(keepout);
                idx = next_idx;
            }
            ".PLACEMENT" => {
                let (_, unit) = header.as_ref().ok_or_else(|| {
                    AiError::Idf(format!(
                        "line {line_no}: `.PLACEMENT` encountered before `.HEADER`"
                    ))
                })?;
                let next_idx = parse_placements(&lines, idx, *unit, &mut placements)?;
                idx = next_idx;
            }
            other if other.starts_with('.') => {
                idx = skip_idf_section(&lines, idx, other)?;
            }
            other => {
                return Err(AiError::Idf(format!(
                    "line {line_no}: unexpected token `{other}` outside IDF section"
                )));
            }
        }
    }

    let (board_name, unit) =
        header.ok_or_else(|| AiError::Idf("missing required `.HEADER` section".to_string()))?;
    let outline = outline
        .ok_or_else(|| AiError::Idf("missing required `.BOARD_OUTLINE` section".to_string()))?;

    Ok(IdfBoard {
        board_name,
        unit,
        outline,
        holes,
        keepouts,
        placements,
    })
}

/// Parses an IDF 3.0 `.emp` library file into deterministic footprints keyed by `package_name`.
pub fn parse_idf_emp(src: &str) -> Result<BTreeMap<String, IdfFootprint>, AiError> {
    let lines = collect_nonempty_lines(src)?;
    let mut idx = 0usize;
    let mut saw_header = false;
    let mut out = BTreeMap::new();

    while idx < lines.len() {
        let (line_no, tokens) = &lines[idx];
        let kw = tokens[0].to_ascii_uppercase();
        match kw.as_str() {
            ".HEADER" => {
                if saw_header {
                    return Err(AiError::Idf(format!(
                        "line {line_no}: duplicate `.HEADER` section"
                    )));
                }
                idx = parse_emp_header(&lines, idx)?;
                saw_header = true;
            }
            ".ELECTRICAL" | ".MECHANICAL" => {
                let (fp, next_idx) = parse_footprint_section(&lines, idx, &kw)?;
                out.insert(fp.package_name.clone(), fp);
                idx = next_idx;
            }
            other if other.starts_with('.') => {
                idx = skip_idf_section(&lines, idx, other)?;
            }
            other => {
                return Err(AiError::Idf(format!(
                    "line {line_no}: unexpected token `{other}` outside IDF library section"
                )));
            }
        }
    }

    if !saw_header {
        return Err(AiError::Idf(
            "missing required `.HEADER` section in `.emp` library".to_string(),
        ));
    }

    Ok(out)
}

/// Serializes an [`IdfBoard`] into an IDF 3.0 `.emn` board string.
pub fn write_idf_emn(board: &IdfBoard) -> String {
    let inv_scale = 1.0 / board.unit.to_mm_scale();
    let mut out = String::new();

    out.push_str(".HEADER\n");
    out.push_str("BOARD_FILE 3.0 \"CALIBR\" 2026/01/01.00:00:00 1\n");
    out.push_str(&format!(
        "{} {}\n",
        format_idf_token(&board.board_name),
        board.unit.as_str()
    ));
    out.push_str(".END_HEADER\n");

    out.push_str(".BOARD_OUTLINE ECAD\n");
    out.push_str(&format!(
        "{}\n",
        fmt_idf_num(board.outline.thickness_mm * inv_scale)
    ));
    write_idf_loop_records(&board.outline.loop_2d, 0, inv_scale, &mut out);
    out.push_str(".END_BOARD_OUTLINE\n");

    for keepout in &board.keepouts {
        out.push_str(".PLACE_KEEPOUT ECAD\n");
        let side = if keepout.side_top { "TOP" } else { "BOTTOM" };
        out.push_str(&format!(
            "{side} {}\n",
            fmt_idf_num(keepout.height_mm * inv_scale)
        ));
        write_idf_loop_records(&keepout.loop_2d, 0, inv_scale, &mut out);
        out.push_str(".END_PLACE_KEEPOUT\n");
    }

    if !board.holes.is_empty() {
        out.push_str(".DRILLED_HOLES\n");
        for hole in &board.holes {
            let plating = if hole.plating.trim().is_empty() {
                "NPTH"
            } else {
                hole.plating.as_str()
            };
            let owner = if hole.owner.trim().is_empty() {
                "ECAD"
            } else {
                hole.owner.as_str()
            };
            out.push_str(&format!(
                "{} {} {} {} BOARD MTG {}\n",
                fmt_idf_num(hole.diameter_mm * inv_scale),
                fmt_idf_num(hole.x_mm * inv_scale),
                fmt_idf_num(hole.y_mm * inv_scale),
                format_idf_token(plating),
                format_idf_token(owner),
            ));
        }
        out.push_str(".END_DRILLED_HOLES\n");
    }

    if !board.placements.is_empty() {
        out.push_str(".PLACEMENT\n");
        for p in &board.placements {
            out.push_str(&format!(
                "{} {} {}\n",
                format_idf_token(&p.package_name),
                format_idf_token(&p.part_number),
                format_idf_token(&p.ref_des),
            ));
            let side = if p.side_top { "TOP" } else { "BOTTOM" };
            out.push_str(&format!(
                "{} {} 0 {} {} PLACED\n",
                fmt_idf_num(p.x_mm * inv_scale),
                fmt_idf_num(p.y_mm * inv_scale),
                fmt_idf_num(p.rotation_deg),
                side,
            ));
        }
        out.push_str(".END_PLACEMENT\n");
    }

    out
}

/// Serializes an IDF 3.0 footprint library into an `.emp` string in deterministic key order.
pub fn write_idf_emp(lib: &BTreeMap<String, IdfFootprint>) -> String {
    let mut out = String::new();
    out.push_str(".HEADER\n");
    out.push_str("LIBRARY_FILE 3.0 \"CALIBR\" 2026/01/01.00:00:00 1\n");
    out.push_str(".END_HEADER\n");

    for fp in lib.values() {
        out.push_str(".ELECTRICAL\n");
        out.push_str(&format!(
            "{} {} MM {}\n",
            format_idf_token(&fp.package_name),
            format_idf_token(&fp.part_number),
            fmt_idf_num(fp.height_mm),
        ));
        write_idf_loop_records(&fp.outline_2d, 0, 1.0, &mut out);
        out.push_str(".END_ELECTRICAL\n");
    }

    out
}

/// Compiles an [`IdfBoard`] and footprint library into a multi-body parametric [`CstDocument`].
///
/// Body `1` represents the PCB substrate with all drilled holes subtracted; subsequent bodies
/// represent placed component height blocks positioned on the top or bottom board surface.
pub fn idf_to_cst_document(
    board: &IdfBoard,
    lib: &BTreeMap<String, IdfFootprint>,
) -> Result<CstDocument, AiError> {
    if !board.outline.thickness_mm.is_finite() || board.outline.thickness_mm <= 0.0 {
        return Err(AiError::Idf(format!(
            "board thickness must be finite and positive, got {}",
            board.outline.thickness_mm
        )));
    }
    let board_poly = clean_and_validate_polygon(&board.outline.loop_2d, "board outline")?;

    let mut cst = String::new();
    cst.push_str("calibr 1\n");
    cst.push_str("units mm\n");
    cst.push_str("lifecycle in_work\n");
    cst.push_str(&format!(
        "param board_thickness = {} mm\n",
        fmt_idf_num(board.outline.thickness_mm)
    ));

    let board_label = if board.board_name.trim().is_empty() {
        "PCB_Board"
    } else {
        board.board_name.trim()
    };
    cst.push_str(&format!("body 1 {}\n", format_cst_quoted(board_label)));

    struct ComponentBlock {
        body_id: u64,
        feature_name: String,
        plane: String,
        height_mm: f64,
        polygon: Vec<[f64; 2]>,
    }

    let mut comp_blocks = Vec::new();
    let mut next_body_id = 2_u64;

    for placement in &board.placements {
        if !placement.x_mm.is_finite()
            || !placement.y_mm.is_finite()
            || !placement.rotation_deg.is_finite()
        {
            return Err(AiError::Idf(format!(
                "placement `{}` has non-finite coordinates or rotation",
                placement.ref_des
            )));
        }
        let fp = resolve_footprint(lib, placement)?;
        if !fp.height_mm.is_finite() || fp.height_mm < 0.0 {
            return Err(AiError::Idf(format!(
                "footprint `{}` has invalid height {}",
                fp.package_name, fp.height_mm
            )));
        }
        if fp.height_mm <= LOOP_CLOSE_TOL_MM {
            continue;
        }

        let local_poly = clean_and_validate_polygon(&fp.outline_2d, &fp.package_name)?;
        let (sin_t, cos_t) = clean_sin_cos_deg(placement.rotation_deg);
        let mut world_poly = Vec::with_capacity(local_poly.len());
        for &[u, v] in &local_poly {
            let u_side = if placement.side_top { u } else { -u };
            let wx = snap_zero(placement.x_mm + u_side * cos_t - v * sin_t);
            let wy = snap_zero(placement.y_mm + u_side * sin_t + v * cos_t);
            world_poly.push([wx, wy]);
        }
        // Validate world polygon after placement transform as well.
        let world_poly = clean_and_validate_polygon(&world_poly, &placement.ref_des)?;

        let ref_label = if placement.ref_des.trim().is_empty() {
            format!("Comp_{next_body_id}")
        } else {
            placement.ref_des.trim().to_string()
        };
        let feature_name = if placement.package_name.trim().is_empty() {
            ref_label.clone()
        } else {
            format!("{ref_label}:{}", placement.package_name.trim())
        };
        let plane = if placement.side_top {
            "xy@board_thickness".to_string()
        } else {
            format!("xy@-{} mm", fmt_idf_num(fp.height_mm))
        };

        cst.push_str(&format!(
            "body {next_body_id} {}\n",
            format_cst_quoted(&ref_label)
        ));
        comp_blocks.push(ComponentBlock {
            body_id: next_body_id,
            feature_name,
            plane,
            height_mm: fp.height_mm,
            polygon: world_poly,
        });
        next_body_id += 1;
    }

    cst.push_str("feature 1 extrude \"PCB_Substrate\" body=1 {\n");
    cst.push_str("    plane = xy\n");
    cst.push_str(&format!(
        "    points = {}\n",
        format_cst_points(&board_poly)
    ));
    cst.push_str("    distance = board_thickness\n");
    cst.push_str("}\n");

    let mut next_feat_id = 2_u64;
    let mut prev_board_feat = 1_u64;
    for (idx, hole) in board.holes.iter().enumerate() {
        if !hole.diameter_mm.is_finite()
            || hole.diameter_mm <= 0.0
            || !hole.x_mm.is_finite()
            || !hole.y_mm.is_finite()
        {
            return Err(AiError::Idf(format!(
                "drilled hole #{} has non-finite or non-positive geometry",
                idx + 1
            )));
        }
        cst.push_str(&format!(
            "feature {next_feat_id} hole {} body=1 deps={prev_board_feat} {{\n",
            format_cst_quoted(&format!("Hole_{}", idx + 1))
        ));
        cst.push_str(&format!(
            "    entry_point = [{} mm, {} mm, board_thickness]\n",
            fmt_idf_num(hole.x_mm),
            fmt_idf_num(hole.y_mm)
        ));
        cst.push_str("    direction = -z\n");
        cst.push_str(&format!(
            "    diameter = {} mm\n",
            fmt_idf_num(hole.diameter_mm)
        ));
        cst.push_str("    depth = through\n");
        cst.push_str("}\n");
        prev_board_feat = next_feat_id;
        next_feat_id += 1;
    }

    for block in comp_blocks {
        cst.push_str(&format!(
            "feature {next_feat_id} extrude {} body={} {{\n",
            format_cst_quoted(&block.feature_name),
            block.body_id
        ));
        cst.push_str(&format!("    plane = {}\n", block.plane));
        cst.push_str(&format!(
            "    points = {}\n",
            format_cst_points(&block.polygon)
        ));
        cst.push_str(&format!(
            "    distance = {} mm\n",
            fmt_idf_num(block.height_mm)
        ));
        cst.push_str("}\n");
        next_feat_id += 1;
    }

    Ok(CstDocument::parse(&cst)?)
}

fn resolve_footprint<'a>(
    lib: &'a BTreeMap<String, IdfFootprint>,
    placement: &IdfPlacement,
) -> Result<&'a IdfFootprint, AiError> {
    if let Some(fp) = lib.get(&placement.package_name) {
        return Ok(fp);
    }
    if !placement.part_number.is_empty()
        && let Some(fp) = lib
            .values()
            .find(|fp| fp.part_number == placement.part_number)
    {
        return Ok(fp);
    }
    Err(AiError::Idf(format!(
        "missing footprint `{}` (part `{}`) for placement `{}`",
        placement.package_name, placement.part_number, placement.ref_des
    )))
}

fn collect_nonempty_lines(src: &str) -> Result<Vec<(usize, Vec<String>)>, AiError> {
    let mut out = Vec::new();
    for (idx, raw) in src.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let tokens = tokenize_idf_line(trimmed, line_no)?;
        if !tokens.is_empty() {
            out.push((line_no, tokens));
        }
    }
    Ok(out)
}

fn tokenize_idf_line(line: &str, line_no: usize) -> Result<Vec<String>, AiError> {
    let mut tokens = Vec::new();
    let mut chars = line.chars().peekable();
    while let Some(&ch) = chars.peek() {
        if ch.is_whitespace() {
            chars.next();
            continue;
        }
        if ch == '"' {
            chars.next();
            let mut buf = String::new();
            let mut closed = false;
            while let Some(c) = chars.next() {
                if c == '\\' {
                    if let Some(next_c) = chars.next() {
                        buf.push(next_c);
                    } else {
                        return Err(AiError::Idf(format!(
                            "line {line_no}: trailing backslash in quoted token"
                        )));
                    }
                } else if c == '"' {
                    closed = true;
                    break;
                } else {
                    buf.push(c);
                }
            }
            if !closed {
                return Err(AiError::Idf(format!(
                    "line {line_no}: unterminated quoted string"
                )));
            }
            tokens.push(buf);
        } else {
            let mut buf = String::new();
            while let Some(&c) = chars.peek() {
                if c.is_whitespace() {
                    break;
                }
                buf.push(c);
                chars.next();
            }
            tokens.push(buf);
        }
    }
    Ok(tokens)
}

fn parse_emn_header(
    lines: &[(usize, Vec<String>)],
    start: usize,
) -> Result<((String, IdfUnit), usize), AiError> {
    let start_line = lines[start].0;
    let mut cur = start + 1;
    let mut file_ok = false;
    let mut board_info: Option<(String, IdfUnit)> = None;

    while cur < lines.len() {
        let (line_no, tokens) = &lines[cur];
        if tokens[0].eq_ignore_ascii_case(".END_HEADER") {
            let info = board_info.ok_or_else(|| {
                AiError::Idf(format!(
                    "line {start_line}: `.HEADER` missing board name and unit record"
                ))
            })?;
            return Ok((info, cur + 1));
        }
        if !file_ok {
            if !tokens[0].eq_ignore_ascii_case("BOARD_FILE") {
                return Err(AiError::Idf(format!(
                    "line {line_no}: expected `BOARD_FILE` in `.emn` `.HEADER`, got `{}`",
                    tokens[0]
                )));
            }
            file_ok = true;
        } else if board_info.is_none() {
            if tokens.len() < 2 {
                return Err(AiError::Idf(format!(
                    "line {line_no}: expected `<board_name> <units>` in `.HEADER`"
                )));
            }
            let unit = parse_idf_unit(&tokens[1], *line_no)?;
            board_info = Some((tokens[0].clone(), unit));
        } else {
            return Err(AiError::Idf(format!(
                "line {line_no}: unexpected extra record inside `.HEADER`"
            )));
        }
        cur += 1;
    }

    Err(AiError::Idf(format!(
        "line {start_line}: unterminated `.HEADER` section"
    )))
}

fn parse_emp_header(lines: &[(usize, Vec<String>)], start: usize) -> Result<usize, AiError> {
    let start_line = lines[start].0;
    let mut cur = start + 1;
    let mut file_ok = false;

    while cur < lines.len() {
        let (line_no, tokens) = &lines[cur];
        if tokens[0].eq_ignore_ascii_case(".END_HEADER") {
            if !file_ok {
                return Err(AiError::Idf(format!(
                    "line {start_line}: empty `.HEADER` in `.emp` library"
                )));
            }
            return Ok(cur + 1);
        }
        if !file_ok {
            if !tokens[0].eq_ignore_ascii_case("LIBRARY_FILE") {
                return Err(AiError::Idf(format!(
                    "line {line_no}: expected `LIBRARY_FILE` in `.emp` `.HEADER`, got `{}`",
                    tokens[0]
                )));
            }
            file_ok = true;
        }
        cur += 1;
    }

    Err(AiError::Idf(format!(
        "line {start_line}: unterminated `.HEADER` section"
    )))
}

fn parse_board_outline(
    lines: &[(usize, Vec<String>)],
    start: usize,
    unit: IdfUnit,
) -> Result<(IdfBoardOutline, usize), AiError> {
    let start_line = lines[start].0;
    let scale = unit.to_mm_scale();
    let mut cur = start + 1;
    let mut thickness_mm: Option<f64> = None;
    let mut loops: BTreeMap<i64, Vec<LoopRecord>> = BTreeMap::new();

    while cur < lines.len() {
        let (line_no, tokens) = &lines[cur];
        if tokens[0].eq_ignore_ascii_case(".END_BOARD_OUTLINE") {
            let thickness_mm = thickness_mm.ok_or_else(|| {
                AiError::Idf(format!(
                    "line {start_line}: `.BOARD_OUTLINE` missing thickness"
                ))
            })?;
            let loop_2d = finalize_idf_loops(&loops, start_line, "board outline")?;
            return Ok((
                IdfBoardOutline {
                    thickness_mm,
                    loop_2d,
                },
                cur + 1,
            ));
        }

        if thickness_mm.is_none() {
            let t = parse_idf_f64(&tokens[0], *line_no, "board thickness")? * scale;
            if !t.is_finite() || t <= 0.0 {
                return Err(AiError::Idf(format!(
                    "line {line_no}: board thickness must be positive, got {t}"
                )));
            }
            thickness_mm = Some(t);
        } else {
            let (label, rec) = parse_loop_record(tokens, *line_no, scale)?;
            loops.entry(label).or_default().push(rec);
        }
        cur += 1;
    }

    Err(AiError::Idf(format!(
        "line {start_line}: unterminated `.BOARD_OUTLINE` section"
    )))
}

fn parse_drilled_holes(
    lines: &[(usize, Vec<String>)],
    start: usize,
    unit: IdfUnit,
    out: &mut Vec<IdfDrilledHole>,
) -> Result<usize, AiError> {
    let start_line = lines[start].0;
    let scale = unit.to_mm_scale();
    let mut cur = start + 1;

    while cur < lines.len() {
        let (line_no, tokens) = &lines[cur];
        if tokens[0].eq_ignore_ascii_case(".END_DRILLED_HOLES") {
            return Ok(cur + 1);
        }
        if tokens.len() < 4 {
            return Err(AiError::Idf(format!(
                "line {line_no}: `.DRILLED_HOLES` record requires at least 4 fields"
            )));
        }
        let diameter_mm = parse_idf_f64(&tokens[0], *line_no, "hole diameter")? * scale;
        let x_mm = parse_idf_f64(&tokens[1], *line_no, "hole x")? * scale;
        let y_mm = parse_idf_f64(&tokens[2], *line_no, "hole y")? * scale;
        let plating = tokens[3].clone();
        let owner = if tokens.len() >= 7 {
            tokens[6].clone()
        } else if tokens.len() >= 5 {
            tokens[tokens.len() - 1].clone()
        } else {
            "ECAD".to_string()
        };
        out.push(IdfDrilledHole {
            diameter_mm,
            x_mm,
            y_mm,
            plating,
            owner,
        });
        cur += 1;
    }

    Err(AiError::Idf(format!(
        "line {start_line}: unterminated `.DRILLED_HOLES` section"
    )))
}

fn parse_place_keepout(
    lines: &[(usize, Vec<String>)],
    start: usize,
    unit: IdfUnit,
) -> Result<(IdfKeepout, usize), AiError> {
    let start_line = lines[start].0;
    let scale = unit.to_mm_scale();
    let mut cur = start + 1;
    let mut meta: Option<(bool, f64)> = None;
    let mut loops: BTreeMap<i64, Vec<LoopRecord>> = BTreeMap::new();

    while cur < lines.len() {
        let (line_no, tokens) = &lines[cur];
        if tokens[0].eq_ignore_ascii_case(".END_PLACE_KEEPOUT") {
            let (side_top, height_mm) = meta.ok_or_else(|| {
                AiError::Idf(format!(
                    "line {start_line}: `.PLACE_KEEPOUT` missing side/height header"
                ))
            })?;
            let loop_2d = finalize_idf_loops(&loops, start_line, "place keepout")?;
            return Ok((
                IdfKeepout {
                    height_mm,
                    loop_2d,
                    side_top,
                },
                cur + 1,
            ));
        }

        if meta.is_none() {
            if tokens.len() < 2 {
                return Err(AiError::Idf(format!(
                    "line {line_no}: `.PLACE_KEEPOUT` expects `<side> <height>`"
                )));
            }
            let side_top = parse_side(&tokens[0], *line_no)?;
            let height_mm = parse_idf_f64(&tokens[1], *line_no, "keepout height")? * scale;
            meta = Some((side_top, height_mm));
        } else {
            let (label, rec) = parse_loop_record(tokens, *line_no, scale)?;
            loops.entry(label).or_default().push(rec);
        }
        cur += 1;
    }

    Err(AiError::Idf(format!(
        "line {start_line}: unterminated `.PLACE_KEEPOUT` section"
    )))
}

fn parse_placements(
    lines: &[(usize, Vec<String>)],
    start: usize,
    unit: IdfUnit,
    out: &mut Vec<IdfPlacement>,
) -> Result<usize, AiError> {
    let start_line = lines[start].0;
    let scale = unit.to_mm_scale();
    let mut cur = start + 1;

    while cur < lines.len() {
        let (line_a, tok_a) = &lines[cur];
        if tok_a[0].eq_ignore_ascii_case(".END_PLACEMENT") {
            return Ok(cur + 1);
        }
        if tok_a.len() < 3 {
            return Err(AiError::Idf(format!(
                "line {line_a}: `.PLACEMENT` record 1 expects `<package> <part_number> <ref_des>`"
            )));
        }
        cur += 1;
        if cur >= lines.len() {
            return Err(AiError::Idf(format!(
                "line {line_a}: `.PLACEMENT` entry missing placement coordinate record"
            )));
        }
        let (line_b, tok_b) = &lines[cur];
        if tok_b[0].eq_ignore_ascii_case(".END_PLACEMENT") {
            return Err(AiError::Idf(format!(
                "line {line_a}: `.PLACEMENT` entry truncated before `.END_PLACEMENT`"
            )));
        }

        let (x_mm, y_mm, rotation_deg, side_top) = if tok_b.len() >= 6 {
            let x = parse_idf_f64(&tok_b[0], *line_b, "placement x")? * scale;
            let y = parse_idf_f64(&tok_b[1], *line_b, "placement y")? * scale;
            let _z_off = parse_idf_f64(&tok_b[2], *line_b, "placement z offset")?;
            let rot = parse_idf_f64(&tok_b[3], *line_b, "placement rotation")?;
            let side = parse_side(&tok_b[4], *line_b)?;
            (x, y, rot, side)
        } else if tok_b.len() == 5 {
            let x = parse_idf_f64(&tok_b[0], *line_b, "placement x")? * scale;
            let y = parse_idf_f64(&tok_b[1], *line_b, "placement y")? * scale;
            let rot = parse_idf_f64(&tok_b[2], *line_b, "placement rotation")?;
            let side = parse_side(&tok_b[3], *line_b)?;
            (x, y, rot, side)
        } else {
            return Err(AiError::Idf(format!(
                "line {line_b}: `.PLACEMENT` record 2 expects `<x> <y> <z_off> <rot> <side> <status>`"
            )));
        };

        out.push(IdfPlacement {
            package_name: tok_a[0].clone(),
            part_number: tok_a[1].clone(),
            ref_des: tok_a[2].clone(),
            x_mm,
            y_mm,
            rotation_deg,
            side_top,
        });
        cur += 1;
    }

    Err(AiError::Idf(format!(
        "line {start_line}: unterminated `.PLACEMENT` section"
    )))
}

fn parse_footprint_section(
    lines: &[(usize, Vec<String>)],
    start: usize,
    section_kw: &str,
) -> Result<(IdfFootprint, usize), AiError> {
    let start_line = lines[start].0;
    let end_kw = format!(".END_{}", section_kw.trim_start_matches('.'));
    let mut cur = start + 1;
    let mut meta: Option<(String, String, IdfUnit, f64)> = None;
    let mut loops: BTreeMap<i64, Vec<LoopRecord>> = BTreeMap::new();

    while cur < lines.len() {
        let (line_no, tokens) = &lines[cur];
        if tokens[0].eq_ignore_ascii_case(&end_kw) {
            let (package_name, part_number, _, height_mm) = meta.ok_or_else(|| {
                AiError::Idf(format!(
                    "line {start_line}: `{section_kw}` missing footprint header line"
                ))
            })?;
            let outline_2d = finalize_idf_loops(&loops, start_line, &package_name)?;
            return Ok((
                IdfFootprint {
                    package_name,
                    part_number,
                    height_mm,
                    outline_2d,
                },
                cur + 1,
            ));
        }

        if let Some((_, _, unit, _)) = &meta {
            let (label, rec) = parse_loop_record(tokens, *line_no, unit.to_mm_scale())?;
            loops.entry(label).or_default().push(rec);
        } else {
            if tokens.len() < 4 {
                return Err(AiError::Idf(format!(
                    "line {line_no}: `{section_kw}` expects `<package_name> <part_number> <units> <height>`"
                )));
            }
            let unit = parse_idf_unit(&tokens[2], *line_no)?;
            let height_mm =
                parse_idf_f64(&tokens[3], *line_no, "footprint height")? * unit.to_mm_scale();
            meta = Some((tokens[0].clone(), tokens[1].clone(), unit, height_mm));
        }
        cur += 1;
    }

    Err(AiError::Idf(format!(
        "line {start_line}: unterminated `{section_kw}` section"
    )))
}

fn skip_idf_section(
    lines: &[(usize, Vec<String>)],
    start: usize,
    section_kw: &str,
) -> Result<usize, AiError> {
    let start_line = lines[start].0;
    let end_kw = format!(".END_{}", section_kw.trim_start_matches('.'));
    let mut cur = start + 1;
    while cur < lines.len() {
        if lines[cur].1[0].eq_ignore_ascii_case(&end_kw) {
            return Ok(cur + 1);
        }
        cur += 1;
    }
    Err(AiError::Idf(format!(
        "line {start_line}: unterminated `{section_kw}` section"
    )))
}

#[derive(Debug, Clone, Copy)]
struct LoopRecord {
    xy_mm: [f64; 2],
    included_angle_deg: f64,
}

fn parse_loop_record(
    tokens: &[String],
    line_no: usize,
    scale: f64,
) -> Result<(i64, LoopRecord), AiError> {
    if tokens.len() < 4 {
        return Err(AiError::Idf(format!(
            "line {line_no}: outline record expects `<loop_label> <x> <y> <included_angle>`"
        )));
    }
    let label = tokens[0].parse::<i64>().map_err(|_| {
        AiError::Idf(format!(
            "line {line_no}: invalid loop label `{}`",
            tokens[0]
        ))
    })?;
    let x = parse_idf_f64(&tokens[1], line_no, "outline x")? * scale;
    let y = parse_idf_f64(&tokens[2], line_no, "outline y")? * scale;
    let angle = parse_idf_f64(&tokens[3], line_no, "included angle")?;
    Ok((
        label,
        LoopRecord {
            xy_mm: [x, y],
            included_angle_deg: angle,
        },
    ))
}

fn finalize_idf_loops(
    loops: &BTreeMap<i64, Vec<LoopRecord>>,
    start_line: usize,
    label_name: &str,
) -> Result<Vec<[f64; 2]>, AiError> {
    let records = loops
        .get(&0)
        .or_else(|| loops.values().next())
        .ok_or_else(|| {
            AiError::Idf(format!(
                "line {start_line}: `{label_name}` contains no outline vertices"
            ))
        })?;

    let mut pts: Vec<[f64; 2]> = Vec::new();
    for &rec in records {
        if rec.included_angle_deg.abs() <= 1e-9 {
            push_if_distinct(&mut pts, rec.xy_mm);
        } else if (rec.included_angle_deg.abs() - 360.0).abs() <= 1e-6 {
            let center = pts.pop().ok_or_else(|| {
                AiError::Idf(format!(
                    "line {start_line}: 360-degree circle in `{label_name}` missing center point"
                ))
            })?;
            let dx = rec.xy_mm[0] - center[0];
            let dy = rec.xy_mm[1] - center[1];
            let radius = dx.hypot(dy);
            if radius <= LOOP_CLOSE_TOL_MM {
                return Err(AiError::Idf(format!(
                    "line {start_line}: degenerate zero-radius circle in `{label_name}`"
                )));
            }
            let start_ang = dy.atan2(dx);
            let sign = if rec.included_angle_deg >= 0.0 {
                1.0
            } else {
                -1.0
            };
            const SEGMENTS: usize = 32;
            for k in 0..SEGMENTS {
                let ang = start_ang + sign * TAU * ((k as f64) / (SEGMENTS as f64));
                let (s, c) = ang.sin_cos();
                push_if_distinct(&mut pts, [center[0] + radius * c, center[1] + radius * s]);
            }
        } else {
            let prev = pts.last().copied().ok_or_else(|| {
                AiError::Idf(format!(
                    "line {start_line}: arc in `{label_name}` missing previous point"
                ))
            })?;
            sample_arc_points(prev, rec.xy_mm, rec.included_angle_deg, &mut pts)?;
        }
    }

    if let (Some(&first), Some(&last)) = (pts.first(), pts.last())
        && dist_2d(first, last) <= LOOP_CLOSE_TOL_MM
    {
        pts.pop();
    }

    if pts.len() < 3 {
        return Err(AiError::Idf(format!(
            "line {start_line}: `{label_name}` has fewer than 3 distinct vertices"
        )));
    }
    Ok(pts)
}

fn sample_arc_points(
    p0: [f64; 2],
    p1: [f64; 2],
    included_deg: f64,
    pts: &mut Vec<[f64; 2]>,
) -> Result<(), AiError> {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let chord = dx.hypot(dy);
    if chord <= LOOP_CLOSE_TOL_MM {
        return Ok(());
    }
    let theta = included_deg.to_radians();
    let half = 0.5 * theta;
    let tan_half = half.tan();
    if !tan_half.is_finite() || tan_half.abs() <= 1e-12 {
        push_if_distinct(pts, p1);
        return Ok(());
    }
    let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
    let left_n = [-dy / chord, dx / chord];
    let h = chord / (2.0 * tan_half);
    let center = [mid[0] + h * left_n[0], mid[1] + h * left_n[1]];
    let radius = dist_2d(p0, center);
    if !radius.is_finite() || radius <= LOOP_CLOSE_TOL_MM {
        return Err(AiError::Idf("degenerate IDF arc geometry".to_string()));
    }
    let start_ang = (p0[1] - center[1]).atan2(p0[0] - center[0]);
    let steps = ((included_deg.abs() / 15.0).ceil() as usize).clamp(2, 32);
    for k in 1..steps {
        let ang = start_ang + theta * ((k as f64) / (steps as f64));
        let (s, c) = ang.sin_cos();
        push_if_distinct(pts, [center[0] + radius * c, center[1] + radius * s]);
    }
    push_if_distinct(pts, p1);
    Ok(())
}

fn clean_and_validate_polygon(pts: &[[f64; 2]], label: &str) -> Result<Vec<[f64; 2]>, AiError> {
    let mut cleaned = Vec::with_capacity(pts.len());
    for &pt in pts {
        if !pt[0].is_finite() || !pt[1].is_finite() {
            return Err(AiError::Idf(format!(
                "polygon `{label}` contains non-finite coordinates"
            )));
        }
        push_if_distinct(&mut cleaned, [snap_zero(pt[0]), snap_zero(pt[1])]);
    }
    if let (Some(&first), Some(&last)) = (cleaned.first(), cleaned.last())
        && dist_2d(first, last) <= LOOP_CLOSE_TOL_MM
    {
        cleaned.pop();
    }
    if cleaned.len() < 3 {
        return Err(AiError::Idf(format!(
            "polygon `{label}` requires at least 3 distinct vertices, got {}",
            cleaned.len()
        )));
    }
    let area = signed_polygon_area(&cleaned).abs();
    if !area.is_finite() || area <= MIN_POLY_AREA_MM2 {
        return Err(AiError::Idf(format!(
            "polygon `{label}` has degenerate area {area}"
        )));
    }

    let mut sk = Sketch2d::xy();
    for idx in 0..cleaned.len() {
        let a = cleaned[idx];
        let b = cleaned[(idx + 1) % cleaned.len()];
        sk.add_line(a, b, true, false)
            .map_err(|e| AiError::Idf(format!("polygon `{label}` invalid edge: {e}")))?;
    }
    let extracted = extract_profiles(&sk)
        .map_err(|e| AiError::Idf(format!("polygon `{label}` failed profile extraction: {e}")))?;
    if extracted.is_empty() {
        return Err(AiError::Idf(format!(
            "polygon `{label}` produced no closed 2D profile"
        )));
    }

    Ok(cleaned)
}

fn signed_polygon_area(pts: &[[f64; 2]]) -> f64 {
    let mut sum = 0.0;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

fn push_if_distinct(pts: &mut Vec<[f64; 2]>, pt: [f64; 2]) {
    if let Some(&last) = pts.last()
        && dist_2d(last, pt) <= LOOP_CLOSE_TOL_MM
    {
        return;
    }
    pts.push(pt);
}

#[inline]
fn dist_2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn parse_idf_unit(tok: &str, line_no: usize) -> Result<IdfUnit, AiError> {
    match tok.trim().to_ascii_uppercase().as_str() {
        "MM" => Ok(IdfUnit::Millimetre),
        "THOU" => Ok(IdfUnit::Thou),
        other => Err(AiError::Idf(format!(
            "line {line_no}: unsupported IDF unit `{other}` (expected MM or THOU)"
        ))),
    }
}

fn parse_side(tok: &str, line_no: usize) -> Result<bool, AiError> {
    match tok.trim().to_ascii_uppercase().as_str() {
        "TOP" | "BOTH" => Ok(true),
        "BOTTOM" | "BOT" => Ok(false),
        other => Err(AiError::Idf(format!(
            "line {line_no}: invalid IDF board side `{other}` (expected TOP or BOTTOM)"
        ))),
    }
}

fn parse_idf_f64(tok: &str, line_no: usize, label: &str) -> Result<f64, AiError> {
    let val = tok
        .trim()
        .parse::<f64>()
        .map_err(|_| AiError::Idf(format!("line {line_no}: invalid numeric {label} `{tok}`")))?;
    if !val.is_finite() {
        return Err(AiError::Idf(format!(
            "line {line_no}: non-finite {label} `{tok}`"
        )));
    }
    Ok(val)
}

fn write_idf_loop_records(pts: &[[f64; 2]], label: i64, inv_scale: f64, out: &mut String) {
    if pts.is_empty() {
        return;
    }
    for &[x, y] in pts {
        out.push_str(&format!(
            "{label} {} {} 0\n",
            fmt_idf_num(x * inv_scale),
            fmt_idf_num(y * inv_scale)
        ));
    }
    if let (Some(&first), Some(&last)) = (pts.first(), pts.last())
        && dist_2d(first, last) > LOOP_CLOSE_TOL_MM
    {
        out.push_str(&format!(
            "{label} {} {} 0\n",
            fmt_idf_num(first[0] * inv_scale),
            fmt_idf_num(first[1] * inv_scale)
        ));
    }
}

fn format_idf_token(tok: &str) -> String {
    if tok.is_empty() || tok.chars().any(|c| c.is_whitespace() || c == '"') {
        let escaped = tok.replace('"', "\\\"");
        format!("\"{escaped}\"")
    } else {
        tok.to_string()
    }
}

fn format_cst_quoted(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

fn format_cst_points(pts: &[[f64; 2]]) -> String {
    let mut out = String::from("[");
    for (idx, &[x, y]) in pts.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        out.push_str(&format!("[{} mm, {} mm]", fmt_idf_num(x), fmt_idf_num(y)));
    }
    out.push(']');
    out
}

#[inline]
fn snap_zero(v: f64) -> f64 {
    if v.abs() < ZERO_SNAP_TOL { 0.0 } else { v }
}

fn fmt_idf_num(v: f64) -> String {
    let clean = snap_zero(v);
    format!("{clean}")
}

fn clean_sin_cos_deg(deg: f64) -> (f64, f64) {
    let q = (deg / 90.0).round();
    if (deg - q * 90.0).abs() <= 1e-12 {
        return match (q as i64).rem_euclid(4) {
            0 => (0.0, 1.0),
            1 => (1.0, 0.0),
            2 => (0.0, -1.0),
            _ => (-1.0, 0.0),
        };
    }
    let (s, c) = deg.to_radians().sin_cos();
    (snap_zero(s), snap_zero(c))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idf_thou_converts_accurately_to_mm() -> Result<(), Box<dyn std::error::Error>> {
        let emn = concat!(
            ".HEADER\n",
            "BOARD_FILE 3.0 \"ECAD\" 2026/01/01.00:00:00 1\n",
            "\"THOU_BOARD\" THOU\n",
            ".END_HEADER\n",
            ".BOARD_OUTLINE ECAD\n",
            "62.99212598425197\n",
            "0 0 0 0\n",
            "0 1000 0 0\n",
            "0 1000 1000 0\n",
            "0 0 1000 0\n",
            "0 0 0 0\n",
            ".END_BOARD_OUTLINE\n",
        );
        let board = parse_idf_emn(emn)?;
        assert_eq!(board.unit, IdfUnit::Thou);
        assert!((board.outline.thickness_mm - 1.6).abs() < 1e-9);
        assert_eq!(board.outline.loop_2d.len(), 4);
        assert!((board.outline.loop_2d[1][0] - 25.4).abs() < 1e-9);
        Ok(())
    }
}
