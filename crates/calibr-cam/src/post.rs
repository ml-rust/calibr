//! Modal G-code post-processors and syntax verification for standard CNC controller dialects.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::error::{CamError, check_finite};
use crate::indexed::IndexedOperation;
use crate::toolpath::{CamProgram, MachiningPlane, ToolMove, ToolpathOperation};
use crate::tools::WorkCoordinateSystem;

/// Supported CNC controller G-code post-processor dialects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PostDialect {
    /// Fanuc ISO milling/turning controller dialect (`Oxxxx`, `G28 G91 Z0`, `G43 Hxx`).
    Fanuc,
    /// Haas NGC controller dialect (`Oxxxxx`, `G53 G00 Z0`, `G43 Hxx`).
    Haas,
    /// Siemens Sinumerik controller dialect (`; comments`, `T.. D1`, `SUPA G00 Z0 D0`).
    Siemens,
    /// Grbl lightweight ISO controller dialect (expands canned drill cycles to `G00`/`G01`).
    Grbl,
    /// LinuxCNC RS274NGC controller dialect (`G53 G00 Z0`, `G43 Hxx`, `G68.2`/`G69`).
    LinuxCnc,
}

/// Summary extracted by [`validate_gcode`] when parsing generated G-code text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GcodeSummary {
    /// Total non-empty lines parsed.
    pub line_count: usize,
    /// Distinct G-codes encountered (e.g., `"G00"`, `"G01"`, `"G17"`, `"G18"`, `"G54"`, `"G83"`).
    pub g_codes: BTreeSet<String>,
    /// Distinct M-codes encountered (e.g., `"M03"`, `"M05"`, `"M06"`, `"M08"`, `"M09"`, `"M30"`).
    pub m_codes: BTreeSet<String>,
    /// `true` when the program starts and ends with `%` framing lines.
    pub has_percent_framing: bool,
    /// `true` when `M30` program end was encountered.
    pub has_program_end: bool,
    /// `true` when a safe machine-coordinate retract (`G28`, `G53`, or `SUPA`) was encountered.
    pub has_safe_retract: bool,
}

/// Safety lint report produced by [`lint_gcode_safety`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GcodeLintReport {
    /// Lexical and modal syntax summary from [`validate_gcode`].
    pub summary: GcodeSummary,
    /// Lowest work-coordinate Z elevation observed on non-home `G00` rapid moves, if any.
    pub min_observed_rapid_z_mm: Option<f64>,
    /// Number of non-home `G00` rapid moves violating `min_rapid_z_mm`.
    pub low_rapid_count: usize,
    /// Number of cutting moves (`G01`/`G02`/`G03`/`G81`/`G83`) executed with the spindle off.
    pub spindle_off_cut_count: usize,
    /// Number of indexing blocks (`G68.2`, `CYCLE800(...)`, or rotary `G00 A/B/C`) missing a
    /// preceding machine-home retract (`G28`, `G53`, or `SUPA`).
    pub missing_safe_retract_before_index_count: usize,
    /// Number of unbalanced tilted-workplane activations or cancellations (`G68.2`/`G69` or
    /// `CYCLE800(...)`/`CYCLE800()`).
    pub unbalanced_workplane_count: usize,
    /// `true` when spindle start (`M03`/`M04`) remained active at program end without `M05`.
    pub missing_spindle_stop: bool,
    /// `true` when coolant start (`M08`/`M07`) remained active at program end without `M09`.
    pub missing_coolant_off: bool,
    /// Human-readable descriptions of every detected safety violation.
    pub warnings: Vec<String>,
    /// `true` when zero safety violations were detected.
    pub passed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LintMotion {
    Rapid,
    Linear,
    ArcCw,
    ArcCcw,
    Drill,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModalMotion {
    Rapid,
    Linear,
    ArcCw,
    ArcCcw,
}

impl ModalMotion {
    fn code(self) -> &'static str {
        match self {
            Self::Rapid => "G00",
            Self::Linear => "G01",
            Self::ArcCw => "G02",
            Self::ArcCcw => "G03",
        }
    }
}

/// Post-processes a validated [`CamProgram`] into modal G-code text for the selected controller
/// [`PostDialect`].
pub fn post_process_gcode(program: &CamProgram, dialect: PostDialect) -> Result<String, CamError> {
    program.validate()?;

    let mut out = String::with_capacity(4096);
    emit_program_header(
        &mut out,
        program.program_number,
        &program.name,
        &program.wcs,
        dialect,
    )?;

    let mut active_plane = MachiningPlane::Xy;

    for op in &program.operations {
        let op_comment = sanitize_comment(&op.name);
        match dialect {
            PostDialect::Siemens => writeln!(out, "; OP {op_comment}").map_err(fmt_err)?,
            _ => writeln!(out, "({op_comment})").map_err(fmt_err)?,
        }

        if op.plane != active_plane {
            writeln!(out, "{}", op.plane.gcode()).map_err(fmt_err)?;
            active_plane = op.plane;
        }

        emit_tool_change(&mut out, op, dialect)?;
        emit_operation_body(&mut out, op, dialect)?;
    }

    emit_program_footer(&mut out, dialect)?;

    Ok(out)
}

/// Post-processes a sequence of 3+2 [`IndexedOperation`]s into modal G-code text, emitting
/// safe machine retracts, `G68.2` tilted working plane activation, rotary `G00 A... B... C...`
/// positioning blocks, local 3-axis toolpath moves, and `G69` cancel blocks.
pub fn post_process_indexed_gcode(
    program_number: u32,
    name: &str,
    wcs: &WorkCoordinateSystem,
    operations: &[IndexedOperation],
    dialect: PostDialect,
) -> Result<String, CamError> {
    wcs.validate()?;
    if operations.is_empty() {
        return Err(CamError::Toolpath(
            "indexed CAM program contains no operations".to_string(),
        ));
    }
    for op in operations {
        op.validate()?;
    }

    let mut out = String::with_capacity(4096);
    emit_program_header(&mut out, program_number, name, wcs, dialect)?;

    for indexed_op in operations {
        let wp = &indexed_op.workplane;
        let op = &indexed_op.local_operation;
        let op_comment = sanitize_comment(&op.name);
        let wp_comment = sanitize_comment(&wp.name);
        match dialect {
            PostDialect::Siemens => {
                writeln!(out, "; OP {op_comment} WORKPLANE {wp_comment}").map_err(fmt_err)?;
            }
            _ => {
                writeln!(out, "({op_comment} - {wp_comment})").map_err(fmt_err)?;
            }
        }

        emit_safe_retract(&mut out, dialect)?;
        emit_tool_change(&mut out, op, dialect)?;

        // Indexed 3+2 tilted working plane activation and rotary positioning.
        let tilted = wp.is_tilted();
        if tilted {
            match dialect {
                PostDialect::Fanuc | PostDialect::Haas => {
                    writeln!(
                        out,
                        "G68.2 X{} Y{} Z{} I{} J{} K{}",
                        fmt_finite(wp.origin_mm[0], 3)?,
                        fmt_finite(wp.origin_mm[1], 3)?,
                        fmt_finite(wp.origin_mm[2], 3)?,
                        fmt_finite(wp.a_deg, 3)?,
                        fmt_finite(wp.b_deg, 3)?,
                        fmt_finite(wp.c_deg, 3)?,
                    )
                    .map_err(fmt_err)?;
                    writeln!(out, "G53.1").map_err(fmt_err)?;
                    writeln!(
                        out,
                        "G00 A{} B{} C{}",
                        fmt_finite(wp.a_deg, 3)?,
                        fmt_finite(wp.b_deg, 3)?,
                        fmt_finite(wp.c_deg, 3)?,
                    )
                    .map_err(fmt_err)?;
                }
                PostDialect::Siemens => {
                    writeln!(
                        out,
                        "CYCLE800(1,\"TABLE\",100000,57,{},{},{},{},{},{},0,0,0,-1)",
                        fmt_finite(wp.origin_mm[0], 3)?,
                        fmt_finite(wp.origin_mm[1], 3)?,
                        fmt_finite(wp.origin_mm[2], 3)?,
                        fmt_finite(wp.a_deg, 3)?,
                        fmt_finite(wp.b_deg, 3)?,
                        fmt_finite(wp.c_deg, 3)?,
                    )
                    .map_err(fmt_err)?;
                }
                PostDialect::LinuxCnc => {
                    writeln!(
                        out,
                        "(G68.2 X{} Y{} Z{} I{} J{} K{})",
                        fmt_finite(wp.origin_mm[0], 3)?,
                        fmt_finite(wp.origin_mm[1], 3)?,
                        fmt_finite(wp.origin_mm[2], 3)?,
                        fmt_finite(wp.a_deg, 3)?,
                        fmt_finite(wp.b_deg, 3)?,
                        fmt_finite(wp.c_deg, 3)?,
                    )
                    .map_err(fmt_err)?;
                    writeln!(
                        out,
                        "G10 L2 P1 X{} Y{} Z{}",
                        fmt_finite(wp.origin_mm[0], 3)?,
                        fmt_finite(wp.origin_mm[1], 3)?,
                        fmt_finite(wp.origin_mm[2], 3)?,
                    )
                    .map_err(fmt_err)?;
                    writeln!(
                        out,
                        "G00 A{} B{} C{}",
                        fmt_finite(wp.a_deg, 3)?,
                        fmt_finite(wp.b_deg, 3)?,
                        fmt_finite(wp.c_deg, 3)?,
                    )
                    .map_err(fmt_err)?;
                }
                PostDialect::Grbl => {
                    writeln!(
                        out,
                        "(INDEXED WORKPLANE X{} Y{} Z{} A{} B{} C{})",
                        fmt_finite(wp.origin_mm[0], 3)?,
                        fmt_finite(wp.origin_mm[1], 3)?,
                        fmt_finite(wp.origin_mm[2], 3)?,
                        fmt_finite(wp.a_deg, 3)?,
                        fmt_finite(wp.b_deg, 3)?,
                        fmt_finite(wp.c_deg, 3)?,
                    )
                    .map_err(fmt_err)?;
                    writeln!(
                        out,
                        "G00 A{} B{} C{}",
                        fmt_finite(wp.a_deg, 3)?,
                        fmt_finite(wp.b_deg, 3)?,
                        fmt_finite(wp.c_deg, 3)?,
                    )
                    .map_err(fmt_err)?;
                }
            }
        }

        emit_operation_body(&mut out, op, dialect)?;

        if tilted {
            match dialect {
                PostDialect::Fanuc | PostDialect::Haas => {
                    writeln!(out, "G69").map_err(fmt_err)?;
                }
                PostDialect::Siemens => {
                    writeln!(out, "CYCLE800()").map_err(fmt_err)?;
                }
                PostDialect::LinuxCnc => {
                    writeln!(out, "(G69)").map_err(fmt_err)?;
                    writeln!(out, "G10 L2 P1 X0.000 Y0.000 Z0.000").map_err(fmt_err)?;
                }
                PostDialect::Grbl => {}
            }
        }
    }

    emit_program_footer(&mut out, dialect)?;

    Ok(out)
}

/// Parses generated G-code text, verifying zero `NaN`/`inf` literals, valid word syntax, framing,
/// safe retract commands, and program end.
pub fn validate_gcode(gcode: &str) -> Result<GcodeSummary, CamError> {
    if gcode.contains("NaN") || gcode.contains("nan") || gcode.contains("inf") {
        return Err(CamError::PostProcess(
            "G-code contains non-finite numeric literal".to_string(),
        ));
    }

    let lines: Vec<&str> = gcode
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.is_empty() {
        return Err(CamError::PostProcess("G-code output is empty".to_string()));
    }

    let has_percent_framing = lines.first() == Some(&"%") && lines.last() == Some(&"%");
    let mut g_codes = BTreeSet::new();
    let mut m_codes = BTreeSet::new();
    let mut has_safe_retract = false;

    for (line_idx, &line) in lines.iter().enumerate() {
        if line == "%" || line.starts_with(';') || line.starts_with('(') {
            continue;
        }
        // Strip inline parenthesized or semicolon comments.
        let code_part = strip_comments(line);
        for token in code_part.split_whitespace() {
            if token == "SUPA" {
                has_safe_retract = true;
                continue;
            }
            if token == "CYCLE800" {
                continue;
            }
            let Some(letter) = token.chars().next() else {
                continue;
            };
            let rest = &token[letter.len_utf8()..];
            if !letter.is_ascii_alphabetic() {
                return Err(CamError::PostProcess(format!(
                    "invalid G-code token '{token}' on line {}",
                    line_idx + 1
                )));
            }
            let val: f64 = rest.parse().map_err(|_| {
                CamError::PostProcess(format!(
                    "unparseable numeric value in token '{token}' on line {}",
                    line_idx + 1
                ))
            })?;
            if !val.is_finite() {
                return Err(CamError::PostProcess(format!(
                    "non-finite value in token '{token}' on line {}",
                    line_idx + 1
                )));
            }
            match letter {
                'G' => {
                    if token == "G28" || token == "G53" {
                        has_safe_retract = true;
                    }
                    g_codes.insert(token.to_string());
                }
                'M' => {
                    m_codes.insert(token.to_string());
                }
                'O' | 'T' | 'H' | 'D' | 'S' | 'F' | 'X' | 'Y' | 'Z' | 'I' | 'J' | 'K' | 'R'
                | 'Q' | 'A' | 'B' | 'C' | 'L' | 'P' => {}
                other => {
                    return Err(CamError::PostProcess(format!(
                        "unexpected G-code address '{other}' in '{token}' on line {}",
                        line_idx + 1
                    )));
                }
            }
        }
    }

    let has_program_end = m_codes.contains("M30") || m_codes.contains("M02");
    Ok(GcodeSummary {
        line_count: lines.len(),
        g_codes,
        m_codes,
        has_percent_framing,
        has_program_end,
        has_safe_retract,
    })
}

/// Validates G-code syntax via [`validate_gcode`] and audits modal safety rules across rapid
/// heights (`min_rapid_z_mm`, exempting `G28`/`G53`/`SUPA`), spindle-on cutting, safe retracts
/// prior to 3+2 indexing, balanced `G68.2`/`G69` and `CYCLE800(...)`/`CYCLE800()` blocks, and
/// `M05`/`M09` shutdown before program end.
pub fn lint_gcode_safety(
    gcode: &str,
    min_rapid_z_mm: f64,
    expect_indexed_planes: bool,
) -> Result<GcodeLintReport, CamError> {
    check_finite(min_rapid_z_mm, "lint.min_rapid_z_mm")?;
    let summary = validate_gcode(gcode)?;

    let mut min_observed_rapid_z_mm: Option<f64> = None;
    let mut low_rapid_count = 0_usize;
    let mut spindle_off_cut_count = 0_usize;
    let mut missing_safe_retract_before_index_count = 0_usize;
    let mut unbalanced_workplane_count = 0_usize;
    let mut missing_spindle_stop = false;
    let mut missing_coolant_off = false;
    let mut warnings = Vec::new();

    let mut spindle_on = false;
    let mut coolant_on = false;
    let mut modal_motion: Option<LintMotion> = None;
    let mut incremental_mode = false;
    let mut canned_retract_to_r = false;
    let mut current_z: Option<f64> = None;
    let mut safe_retract_armed = false;
    let mut g68_depth = 0_usize;
    let mut cycle800_depth = 0_usize;
    let mut ended_with_program_end = false;

    for (line_idx, raw_line) in gcode.lines().enumerate() {
        let line_no = line_idx + 1;
        let line = raw_line.trim();
        if line.is_empty() || line == "%" || line.starts_with(';') || line.starts_with('(') {
            continue;
        }

        // Inspect raw line BEFORE strip_comments to distinguish CYCLE800(...) from CYCLE800().
        let raw_no_semicolon = strip_semicolon_outside_quotes_and_parens(line);
        if let Some(is_activate) = detect_cycle800(raw_no_semicolon) {
            if is_activate {
                if !safe_retract_armed {
                    missing_safe_retract_before_index_count += 1;
                    warnings.push(format!(
                        "line {line_no}: CYCLE800 activation without preceding safe machine retract (G28/G53/SUPA)"
                    ));
                }
                if cycle800_depth > 0 {
                    unbalanced_workplane_count += 1;
                    warnings.push(format!(
                        "line {line_no}: duplicate CYCLE800(...) activation without prior CYCLE800()"
                    ));
                } else {
                    cycle800_depth = 1;
                }
            } else if cycle800_depth == 0 {
                unbalanced_workplane_count += 1;
                warnings.push(format!(
                    "line {line_no}: CYCLE800() cancel without active CYCLE800(...)"
                ));
            } else {
                cycle800_depth -= 1;
            }
        }

        let code_part = strip_comments(line);
        let mut has_safe_retract_cmd = false;
        let mut has_non_motion_g = false;
        let mut has_g68_2 = false;
        let mut has_g69 = false;
        let mut has_g80 = false;
        let mut has_program_end_cmd = false;
        let mut has_x = false;
        let mut has_y = false;
        let mut has_z = false;
        let mut z_val: Option<f64> = None;
        let mut r_val: Option<f64> = None;
        let mut has_rotary = false;
        let mut has_arc_ijk = false;

        for token in code_part.split_whitespace() {
            if token == "SUPA" {
                has_safe_retract_cmd = true;
                continue;
            }
            if token == "CYCLE800" {
                has_non_motion_g = true;
                continue;
            }
            let Some(letter) = token.chars().next() else {
                continue;
            };
            let Ok(val) = token[letter.len_utf8()..].parse::<f64>() else {
                continue;
            };
            match letter {
                'G' => {
                    if (val - 0.0).abs() < 1.0e-6 {
                        modal_motion = Some(LintMotion::Rapid);
                    } else if (val - 1.0).abs() < 1.0e-6 {
                        modal_motion = Some(LintMotion::Linear);
                    } else if (val - 2.0).abs() < 1.0e-6 {
                        modal_motion = Some(LintMotion::ArcCw);
                    } else if (val - 3.0).abs() < 1.0e-6 {
                        modal_motion = Some(LintMotion::ArcCcw);
                    } else if (val - 81.0).abs() < 1.0e-6 || (val - 83.0).abs() < 1.0e-6 {
                        modal_motion = Some(LintMotion::Drill);
                    } else if (val - 80.0).abs() < 1.0e-6 {
                        modal_motion = None;
                        has_g80 = true;
                    } else if (val - 28.0).abs() < 1.0e-6 || (val - 53.0).abs() < 1.0e-6 {
                        has_safe_retract_cmd = true;
                    } else if (val - 68.2).abs() < 1.0e-6 {
                        has_g68_2 = true;
                        has_non_motion_g = true;
                    } else if (val - 69.0).abs() < 1.0e-6 {
                        has_g69 = true;
                        has_non_motion_g = true;
                    } else if (val - 10.0).abs() < 1.0e-6
                        || (val - 43.0).abs() < 1.0e-6
                        || (val - 92.0).abs() < 1.0e-6
                        || (val - 4.0).abs() < 1.0e-6
                        || (val - 53.1).abs() < 1.0e-6
                    {
                        has_non_motion_g = true;
                    } else if (val - 90.0).abs() < 1.0e-6 {
                        incremental_mode = false;
                    } else if (val - 91.0).abs() < 1.0e-6 {
                        incremental_mode = true;
                    } else if (val - 98.0).abs() < 1.0e-6 {
                        canned_retract_to_r = false;
                    } else if (val - 99.0).abs() < 1.0e-6 {
                        canned_retract_to_r = true;
                    }
                }
                'M' => {
                    if (val - 3.0).abs() < 1.0e-6 || (val - 4.0).abs() < 1.0e-6 {
                        spindle_on = true;
                    } else if (val - 5.0).abs() < 1.0e-6 {
                        spindle_on = false;
                    } else if (val - 7.0).abs() < 1.0e-6 || (val - 8.0).abs() < 1.0e-6 {
                        coolant_on = true;
                    } else if (val - 9.0).abs() < 1.0e-6 {
                        coolant_on = false;
                    } else if (val - 30.0).abs() < 1.0e-6 || (val - 2.0).abs() < 1.0e-6 {
                        has_program_end_cmd = true;
                    }
                }
                'X' => has_x = true,
                'Y' => has_y = true,
                'Z' => {
                    has_z = true;
                    z_val = Some(val);
                }
                'R' => r_val = Some(val),
                'A' | 'B' | 'C' => has_rotary = true,
                'I' | 'J' | 'K' => has_arc_ijk = true,
                _ => {}
            }
        }

        if has_safe_retract_cmd {
            safe_retract_armed = true;
            current_z = None;
        }

        if has_g68_2 {
            if !safe_retract_armed {
                missing_safe_retract_before_index_count += 1;
                warnings.push(format!(
                    "line {line_no}: G68.2 activation without preceding safe machine retract (G28/G53/SUPA)"
                ));
            }
            if g68_depth > 0 {
                unbalanced_workplane_count += 1;
                warnings.push(format!(
                    "line {line_no}: duplicate G68.2 activation without prior G69"
                ));
            } else {
                g68_depth = 1;
            }
        }

        if has_g69 {
            if g68_depth == 0 {
                unbalanced_workplane_count += 1;
                warnings.push(format!("line {line_no}: G69 cancel without active G68.2"));
            } else {
                g68_depth -= 1;
            }
        }

        let has_xyz = has_x || has_y || has_z;
        let has_motion_coords = has_xyz || has_rotary || has_arc_ijk;
        if !has_safe_retract_cmd && !has_non_motion_g && !has_g80 && has_motion_coords {
            match modal_motion {
                Some(LintMotion::Rapid) => {
                    if has_rotary && expect_indexed_planes && !safe_retract_armed {
                        missing_safe_retract_before_index_count += 1;
                        warnings.push(format!(
                            "line {line_no}: rotary G00 index without preceding safe machine retract (G28/G53/SUPA)"
                        ));
                    }
                    if has_xyz && !incremental_mode {
                        safe_retract_armed = false;
                        if let Some(z) = z_val {
                            min_observed_rapid_z_mm =
                                Some(min_observed_rapid_z_mm.map_or(z, |m| m.min(z)));
                            if z < min_rapid_z_mm - 1.0e-9 {
                                low_rapid_count += 1;
                                warnings.push(format!(
                                    "line {line_no}: rapid G00 Z{z:.3} below min_rapid_z_mm ({min_rapid_z_mm:.3})"
                                ));
                            }
                            current_z = Some(z);
                        } else if let Some(cur_z) = current_z {
                            min_observed_rapid_z_mm =
                                Some(min_observed_rapid_z_mm.map_or(cur_z, |m| m.min(cur_z)));
                            if cur_z < min_rapid_z_mm - 1.0e-9 {
                                low_rapid_count += 1;
                                warnings.push(format!(
                                    "line {line_no}: lateral G00 XY rapid at modal Z{cur_z:.3} below min_rapid_z_mm ({min_rapid_z_mm:.3})"
                                ));
                            }
                        }
                    }
                }
                Some(LintMotion::Linear | LintMotion::ArcCw | LintMotion::ArcCcw) => {
                    safe_retract_armed = false;
                    if !spindle_on {
                        spindle_off_cut_count += 1;
                        warnings.push(format!(
                            "line {line_no}: cutting move executed with spindle off"
                        ));
                    }
                    if !incremental_mode && let Some(z) = z_val {
                        current_z = Some(z);
                    }
                }
                Some(LintMotion::Drill) => {
                    safe_retract_armed = false;
                    if !spindle_on {
                        spindle_off_cut_count += 1;
                        warnings.push(format!(
                            "line {line_no}: canned drill cycle executed with spindle off"
                        ));
                    }
                    if !incremental_mode {
                        if canned_retract_to_r {
                            if let Some(r) = r_val {
                                current_z = Some(r);
                            }
                        } else {
                            current_z = match (current_z, r_val) {
                                (Some(iz), Some(r)) => Some(iz.max(r)),
                                (Some(iz), None) => Some(iz),
                                (None, Some(r)) => Some(r),
                                (None, None) => None,
                            };
                        }
                    }
                }
                None => {}
            }
        }

        if has_program_end_cmd {
            ended_with_program_end = true;
            if spindle_on {
                missing_spindle_stop = true;
                warnings.push(format!(
                    "line {line_no}: program end reached with spindle still on (missing M05)"
                ));
            }
            if coolant_on {
                missing_coolant_off = true;
                warnings.push(format!(
                    "line {line_no}: program end reached with coolant still on (missing M09)"
                ));
            }
            break;
        }
    }

    if !ended_with_program_end {
        if spindle_on {
            missing_spindle_stop = true;
            warnings.push("program ended with spindle still on (missing M05)".to_string());
        }
        if coolant_on {
            missing_coolant_off = true;
            warnings.push("program ended with coolant still on (missing M09)".to_string());
        }
    }
    if g68_depth > 0 {
        unbalanced_workplane_count += g68_depth;
        warnings.push("unbalanced G68.2 without matching G69 cancel".to_string());
    }
    if cycle800_depth > 0 {
        unbalanced_workplane_count += cycle800_depth;
        warnings.push("unbalanced CYCLE800(...) without matching CYCLE800() cancel".to_string());
    }

    let passed = low_rapid_count == 0
        && spindle_off_cut_count == 0
        && missing_safe_retract_before_index_count == 0
        && unbalanced_workplane_count == 0
        && !missing_spindle_stop
        && !missing_coolant_off;

    Ok(GcodeLintReport {
        summary,
        min_observed_rapid_z_mm,
        low_rapid_count,
        spindle_off_cut_count,
        missing_safe_retract_before_index_count,
        unbalanced_workplane_count,
        missing_spindle_stop,
        missing_coolant_off,
        warnings,
        passed,
    })
}

fn emit_safe_retract(out: &mut String, dialect: PostDialect) -> Result<(), CamError> {
    match dialect {
        PostDialect::Fanuc => {
            writeln!(out, "G28 G91 Z0.000").map_err(fmt_err)?;
            writeln!(out, "G90").map_err(fmt_err)?;
        }
        PostDialect::Haas | PostDialect::Grbl | PostDialect::LinuxCnc => {
            writeln!(out, "G53 G00 Z0.000").map_err(fmt_err)?;
        }
        PostDialect::Siemens => {
            writeln!(out, "SUPA G00 Z0.000 D0").map_err(fmt_err)?;
        }
    }
    Ok(())
}

fn emit_program_header(
    out: &mut String,
    program_number: u32,
    name: &str,
    wcs: &WorkCoordinateSystem,
    dialect: PostDialect,
) -> Result<(), CamError> {
    let safe_name = sanitize_comment(name);
    writeln!(out, "%").map_err(fmt_err)?;
    match dialect {
        PostDialect::Fanuc => {
            writeln!(out, "O{:04} ({safe_name})", program_number % 10_000).map_err(fmt_err)?;
            writeln!(out, "G90 G21 G17 G40 G49 G80").map_err(fmt_err)?;
            writeln!(out, "{}", wcs.offset.gcode()).map_err(fmt_err)?;
        }
        PostDialect::Haas => {
            writeln!(out, "O{:05} ({safe_name})", program_number % 100_000).map_err(fmt_err)?;
            writeln!(out, "G90 G21 G17 G40 G49 G80").map_err(fmt_err)?;
            writeln!(out, "{}", wcs.offset.gcode()).map_err(fmt_err)?;
        }
        PostDialect::Siemens => {
            writeln!(out, "; PROGRAM O{program_number:04} {safe_name}").map_err(fmt_err)?;
            writeln!(out, "G90 G21 G17 G40 G80").map_err(fmt_err)?;
            writeln!(out, "{}", wcs.offset.gcode()).map_err(fmt_err)?;
        }
        PostDialect::Grbl => {
            writeln!(out, "({safe_name})").map_err(fmt_err)?;
            writeln!(out, "G90 G21 G17 {}", wcs.offset.gcode()).map_err(fmt_err)?;
        }
        PostDialect::LinuxCnc => {
            writeln!(out, "({safe_name})").map_err(fmt_err)?;
            writeln!(out, "G90 G21 G17 G40 G49 G80").map_err(fmt_err)?;
            writeln!(out, "{}", wcs.offset.gcode()).map_err(fmt_err)?;
        }
    }
    emit_safe_retract(out, dialect)
}

fn emit_program_footer(out: &mut String, dialect: PostDialect) -> Result<(), CamError> {
    emit_safe_retract(out, dialect)?;
    writeln!(out, "M30").map_err(fmt_err)?;
    writeln!(out, "%").map_err(fmt_err)?;
    Ok(())
}

fn emit_tool_change(
    out: &mut String,
    op: &ToolpathOperation,
    dialect: PostDialect,
) -> Result<(), CamError> {
    match dialect {
        PostDialect::Fanuc | PostDialect::Haas | PostDialect::LinuxCnc => {
            writeln!(out, "T{:02} M06", op.tool.id).map_err(fmt_err)?;
            if op.plane == MachiningPlane::Xy {
                writeln!(out, "G43 H{:02}", op.tool.id).map_err(fmt_err)?;
            }
        }
        PostDialect::Siemens => {
            writeln!(out, "T{} D1", op.tool.id).map_err(fmt_err)?;
            writeln!(out, "M06").map_err(fmt_err)?;
        }
        PostDialect::Grbl => {
            writeln!(out, "T{} M06", op.tool.id).map_err(fmt_err)?;
        }
    }
    Ok(())
}

fn emit_operation_body(
    out: &mut String,
    op: &ToolpathOperation,
    dialect: PostDialect,
) -> Result<(), CamError> {
    writeln!(out, "S{} M03", fmt_finite(op.tool.rpm.round(), 0)?).map_err(fmt_err)?;
    if op.coolant {
        writeln!(out, "M08").map_err(fmt_err)?;
    }

    let mut in_drill_cycle = false;
    let mut active_motion: Option<ModalMotion> = None;
    let mut active_feed: Option<f64> = None;

    for mv in &op.moves {
        let is_drill = matches!(mv, ToolMove::DrillCycle { .. });
        if in_drill_cycle && !is_drill {
            writeln!(out, "G80").map_err(fmt_err)?;
            in_drill_cycle = false;
            active_motion = None;
        }

        match *mv {
            ToolMove::Rapid { target, axis } => {
                emit_motion_line(
                    out,
                    ModalMotion::Rapid,
                    &mut active_motion,
                    &mut active_feed,
                    op.plane,
                    target,
                    None,
                    None,
                    axis,
                )?;
            }
            ToolMove::Linear {
                target,
                feed_mm_min,
                axis,
            } => {
                emit_motion_line(
                    out,
                    ModalMotion::Linear,
                    &mut active_motion,
                    &mut active_feed,
                    op.plane,
                    target,
                    None,
                    Some(feed_mm_min),
                    axis,
                )?;
            }
            ToolMove::ArcCw {
                target,
                center_offset,
                feed_mm_min,
                axis,
            } => {
                emit_motion_line(
                    out,
                    ModalMotion::ArcCw,
                    &mut active_motion,
                    &mut active_feed,
                    op.plane,
                    target,
                    Some(center_offset),
                    Some(feed_mm_min),
                    axis,
                )?;
            }
            ToolMove::ArcCcw {
                target,
                center_offset,
                feed_mm_min,
                axis,
            } => {
                emit_motion_line(
                    out,
                    ModalMotion::ArcCcw,
                    &mut active_motion,
                    &mut active_feed,
                    op.plane,
                    target,
                    Some(center_offset),
                    Some(feed_mm_min),
                    axis,
                )?;
            }
            ToolMove::DrillCycle {
                x,
                y,
                z_bottom,
                retract_z,
                peck_depth_mm,
                feed_mm_min,
                ..
            } => {
                if dialect == PostDialect::Grbl {
                    // Grbl does not implement G81/G83 canned cycles: expand to G00/G01.
                    emit_expanded_drill(
                        out,
                        x,
                        y,
                        z_bottom,
                        retract_z,
                        peck_depth_mm,
                        feed_mm_min,
                        &mut active_motion,
                        &mut active_feed,
                    )?;
                } else {
                    let cycle_code = if peck_depth_mm.is_some() {
                        "G83"
                    } else {
                        "G81"
                    };
                    write!(
                        out,
                        "{cycle_code} G98 X{} Y{} Z{} R{}",
                        fmt_finite(x, 3)?,
                        fmt_finite(y, 3)?,
                        fmt_finite(z_bottom, 3)?,
                        fmt_finite(retract_z, 3)?
                    )
                    .map_err(fmt_err)?;
                    if let Some(q) = peck_depth_mm {
                        write!(out, " Q{}", fmt_finite(q, 3)?).map_err(fmt_err)?;
                    }
                    writeln!(out, " F{}", fmt_finite(feed_mm_min, 1)?).map_err(fmt_err)?;
                    in_drill_cycle = true;
                    active_motion = None;
                    active_feed = Some(feed_mm_min);
                }
            }
        }
    }

    if in_drill_cycle {
        writeln!(out, "G80").map_err(fmt_err)?;
    }
    if op.coolant {
        writeln!(out, "M09").map_err(fmt_err)?;
    }
    writeln!(out, "M05").map_err(fmt_err)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_motion_line(
    out: &mut String,
    motion: ModalMotion,
    active_motion: &mut Option<ModalMotion>,
    active_feed: &mut Option<f64>,
    plane: MachiningPlane,
    target: [f64; 3],
    center_offset: Option<[f64; 2]>,
    feed: Option<f64>,
    axis: [f64; 3],
) -> Result<(), CamError> {
    let mut first_word = true;
    if *active_motion != Some(motion) {
        write!(out, "{}", motion.code()).map_err(fmt_err)?;
        *active_motion = Some(motion);
        first_word = false;
    }

    let mut push_word =
        |buf: &mut String, prefix: char, val: f64, prec: usize| -> Result<(), CamError> {
            if !first_word {
                buf.push(' ');
            }
            first_word = false;
            let s = fmt_finite(val, prec)?;
            write!(buf, "{prefix}{s}").map_err(fmt_err)
        };

    match plane {
        MachiningPlane::Xy => {
            push_word(out, 'X', target[0], 3)?;
            push_word(out, 'Y', target[1], 3)?;
            push_word(out, 'Z', target[2], 3)?;
            if let Some(off) = center_offset {
                push_word(out, 'I', off[0], 3)?;
                push_word(out, 'J', off[1], 3)?;
            }
            if is_tilted_five_axis(axis) {
                let (b_deg, c_deg) = axis_to_bc_deg(axis);
                push_word(out, 'B', b_deg, 3)?;
                push_word(out, 'C', c_deg, 3)?;
            }
        }
        MachiningPlane::Xz => {
            push_word(out, 'X', target[0], 3)?;
            push_word(out, 'Z', target[2], 3)?;
            if let Some(off) = center_offset {
                push_word(out, 'I', off[0], 3)?;
                push_word(out, 'K', off[1], 3)?;
            }
        }
    }

    if let Some(f) = feed {
        let need_feed = match *active_feed {
            Some(prev) => (prev - f).abs() > 1.0e-3,
            None => true,
        };
        if need_feed {
            push_word(out, 'F', f, 1)?;
            *active_feed = Some(f);
        }
    }

    writeln!(out).map_err(fmt_err)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_expanded_drill(
    out: &mut String,
    x: f64,
    y: f64,
    z_bottom: f64,
    retract_z: f64,
    peck_depth_mm: Option<f64>,
    feed_mm_min: f64,
    active_motion: &mut Option<ModalMotion>,
    active_feed: &mut Option<f64>,
) -> Result<(), CamError> {
    emit_motion_line(
        out,
        ModalMotion::Rapid,
        active_motion,
        active_feed,
        MachiningPlane::Xy,
        [x, y, retract_z],
        None,
        None,
        [0.0, 0.0, 1.0],
    )?;

    match peck_depth_mm {
        Some(q) => {
            let mut cur_z = retract_z;
            while cur_z > z_bottom + 1.0e-6 {
                cur_z = (cur_z - q).max(z_bottom);
                emit_motion_line(
                    out,
                    ModalMotion::Linear,
                    active_motion,
                    active_feed,
                    MachiningPlane::Xy,
                    [x, y, cur_z],
                    None,
                    Some(feed_mm_min),
                    [0.0, 0.0, 1.0],
                )?;
                emit_motion_line(
                    out,
                    ModalMotion::Rapid,
                    active_motion,
                    active_feed,
                    MachiningPlane::Xy,
                    [x, y, retract_z],
                    None,
                    None,
                    [0.0, 0.0, 1.0],
                )?;
            }
        }
        None => {
            emit_motion_line(
                out,
                ModalMotion::Linear,
                active_motion,
                active_feed,
                MachiningPlane::Xy,
                [x, y, z_bottom],
                None,
                Some(feed_mm_min),
                [0.0, 0.0, 1.0],
            )?;
            emit_motion_line(
                out,
                ModalMotion::Rapid,
                active_motion,
                active_feed,
                MachiningPlane::Xy,
                [x, y, retract_z],
                None,
                None,
                [0.0, 0.0, 1.0],
            )?;
        }
    }
    Ok(())
}

fn is_tilted_five_axis(axis: [f64; 3]) -> bool {
    axis[0].abs() > 1.0e-5 || axis[1].abs() > 1.0e-5 || (axis[2] - 1.0).abs() > 1.0e-5
}

fn axis_to_bc_deg(axis: [f64; 3]) -> (f64, f64) {
    let b_deg = axis[2].clamp(-1.0, 1.0).acos().to_degrees();
    let c_deg = axis[1].atan2(axis[0]).to_degrees();
    (b_deg, c_deg)
}

fn fmt_finite(val: f64, precision: usize) -> Result<String, CamError> {
    if !val.is_finite() {
        return Err(CamError::PostProcess(format!(
            "cannot format non-finite value {val}"
        )));
    }
    let clean = if val.abs() < 1.0e-9 { 0.0 } else { val };
    Ok(format!("{clean:.precision$}"))
}

fn sanitize_comment(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '(' | ')' | ';' | '%' | '\n' | '\r' => ' ',
            other => other,
        })
        .collect()
}

fn strip_semicolon_outside_quotes_and_parens(line: &str) -> &str {
    let mut in_quotes = false;
    let mut paren_depth = 0_usize;
    for (idx, ch) in line.char_indices() {
        match ch {
            '"' if paren_depth == 0 => in_quotes = !in_quotes,
            '(' if !in_quotes => paren_depth += 1,
            ')' if !in_quotes && paren_depth > 0 => paren_depth -= 1,
            ';' if !in_quotes && paren_depth == 0 => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn detect_cycle800(line: &str) -> Option<bool> {
    let bytes = line.as_bytes();
    let mut i = 0_usize;
    while i < bytes.len() {
        if bytes[i] == b'(' {
            i += 1;
            let mut depth = 1_usize;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'(' {
                    depth += 1;
                } else if bytes[i] == b')' {
                    depth -= 1;
                }
                i += 1;
            }
            continue;
        }
        if !line.is_char_boundary(i) {
            i += 1;
            continue;
        }
        if line[i..].starts_with("CYCLE800(") {
            let start = i + "CYCLE800(".len();
            let mut j = start;
            let mut in_quotes = false;
            while j < bytes.len() {
                if bytes[j] == b'"' {
                    in_quotes = !in_quotes;
                } else if bytes[j] == b')' && !in_quotes {
                    let inner = line[start..j].trim();
                    return Some(!inner.is_empty());
                }
                j += 1;
            }
            return Some(true);
        }
        i += 1;
    }
    None
}

fn strip_comments(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut in_paren = false;
    for ch in line.chars() {
        if ch == ';' && !in_paren {
            break;
        }
        if ch == '(' {
            in_paren = true;
            continue;
        }
        if ch == ')' {
            in_paren = false;
            continue;
        }
        if !in_paren {
            out.push(ch);
        }
    }
    out
}

fn fmt_err(err: std::fmt::Error) -> CamError {
    CamError::PostProcess(err.to_string())
}

#[cfg(test)]
mod tests {
    use super::{PostDialect, post_process_indexed_gcode, validate_gcode};
    use crate::indexed::{IndexedOperation, IndexedWorkPlane};
    use crate::toolpath::{Contour2dConfig, ContourSide, generate_contour_2d};
    use crate::tools::{ToolSpec, WorkCoordinateSystem};

    fn sample_indexed_op() -> Result<IndexedOperation, Box<dyn std::error::Error>> {
        let endmill = ToolSpec::flat_endmill(1, 8.0, 24.0, 10_000.0, 1200.0, 300.0);
        let contour = generate_contour_2d(
            &endmill,
            &Contour2dConfig {
                name: "FACE_CONTOUR".to_string(),
                profile_xy: vec![[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]],
                side: ContourSide::Outer,
                top_z_mm: 5.0,
                bottom_z_mm: 0.0,
                safe_z_mm: 15.0,
                stepdown_mm: 5.0,
                lead_radius_mm: 2.0,
                stock_to_leave_mm: 0.0,
            },
        )?;
        Ok(IndexedOperation {
            workplane: IndexedWorkPlane {
                name: "TILTED_30_45".to_string(),
                origin_mm: [12.0, 8.0, 5.0],
                a_deg: 30.0,
                b_deg: 45.0,
                c_deg: 15.0,
            },
            local_operation: contour,
            clearance_sphere_radius_mm: 120.0,
        })
    }

    #[test]
    fn indexed_post_emits_native_dialect_workplane_blocks() -> Result<(), Box<dyn std::error::Error>>
    {
        let op = sample_indexed_op()?;
        let ops = std::slice::from_ref(&op);
        let wcs = WorkCoordinateSystem::default();

        for dialect in [PostDialect::Fanuc, PostDialect::Haas] {
            let gcode = post_process_indexed_gcode(1001, "PART", &wcs, ops, dialect)?;
            let summary = validate_gcode(&gcode)?;
            assert!(summary.has_percent_framing);
            assert!(summary.has_program_end);
            assert!(summary.has_safe_retract);
            assert!(gcode.contains("G68.2 X12.000 Y8.000 Z5.000 I30.000 J45.000 K15.000"));
            assert!(gcode.contains("G53.1"));
            assert!(summary.g_codes.contains("G68.2"));
            assert!(summary.g_codes.contains("G53.1"));
            assert!(summary.g_codes.contains("G69"));
        }

        let siemens = post_process_indexed_gcode(1001, "PART", &wcs, ops, PostDialect::Siemens)?;
        let siemens_summary = validate_gcode(&siemens)?;
        assert!(siemens_summary.has_percent_framing);
        assert!(siemens_summary.has_program_end);
        assert!(siemens_summary.has_safe_retract);
        assert!(siemens.contains(
            "CYCLE800(1,\"TABLE\",100000,57,12.000,8.000,5.000,30.000,45.000,15.000,0,0,0,-1)"
        ));
        assert!(siemens.contains("CYCLE800()"));
        assert!(!siemens.contains("G68.2"));

        let linuxcnc = post_process_indexed_gcode(1001, "PART", &wcs, ops, PostDialect::LinuxCnc)?;
        let linux_summary = validate_gcode(&linuxcnc)?;
        assert!(linux_summary.has_program_end);
        assert!(linuxcnc.contains("(G68.2 X12.000 Y8.000 Z5.000 I30.000 J45.000 K15.000)"));
        assert!(linuxcnc.contains("G10 L2 P1 X12.000 Y8.000 Z5.000"));
        assert!(linuxcnc.contains("G00 A30.000 B45.000 C15.000"));
        assert!(linux_summary.g_codes.contains("G10"));

        let grbl = post_process_indexed_gcode(1001, "PART", &wcs, ops, PostDialect::Grbl)?;
        let grbl_summary = validate_gcode(&grbl)?;
        assert!(grbl_summary.has_program_end);
        assert!(grbl.contains("G00 A30.000 B45.000 C15.000"));
        assert!(!grbl.contains("G68.2"));
        Ok(())
    }
}
