//! Pure-Rust IGES 5.3 reader reconstructing `BrepModel` solids and open shells
//! from `S`/`G`/`D`/`P`/`T` sections with unit conversion and tolerant B-Rep healing.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;

use cadr::brep::{BrepModel, Curve, Curve2d, EdgeId, FaceId, ShellId, SolidId, Surface, VertexId};
use cadr::nurbs::{NurbsCurve, NurbsCurve2d, NurbsSurface};
use calibr_step::{StepImportConfig, StepLengthUnit, heal_imported_faces};

use crate::error::IoError;
use crate::iges::{IgesConfig, IgesImportReport, iges_unit_flag_to_mm_scale};
use crate::math::{cross3, dot3, norm3, normalize_or_default, sub3};

/// Imports an IGES 5.3 string into millimetres using default [`IgesConfig`].
pub fn import_iges(input: &str) -> Result<IgesImportReport, IoError> {
    import_iges_with_config(input, &IgesConfig::default())
}

/// Imports an IGES 5.3 string into millimetres according to `config`.
pub fn import_iges_with_config(
    input: &str,
    config: &IgesConfig,
) -> Result<IgesImportReport, IoError> {
    let parsed = parse_iges_document(input)?;
    let mut importer = IgesImporter::new(&parsed, config);
    importer.decode_all()?;
    Ok(IgesImportReport {
        model: importer.model,
        solids: importer.solids,
        open_shells: importer.open_shells,
        source_unit_flag: parsed.global.unit_flag,
        unit_scale_to_mm: parsed.global.unit_scale_to_mm,
        entity_count: parsed.entries.len(),
        warnings: importer.warnings,
    })
}

#[derive(Debug, Clone)]
struct GlobalSection {
    param_delim: char,
    record_delim: char,
    model_space_scale: f64,
    unit_flag: i32,
    unit_scale_to_mm: f64,
    warnings: Vec<String>,
}

#[derive(Debug, Clone)]
struct DirectoryEntry {
    entity_type: i32,
    xform_ptr: usize,
    #[allow(dead_code)]
    form: i32,
}

type DecodedCurveSegment = (Curve, (f64, f64), [f64; 3], [f64; 3]);

#[derive(Debug, Clone)]
struct ParsedIges {
    global: GlobalSection,
    entries: BTreeMap<usize, DirectoryEntry>,
    params: BTreeMap<usize, Vec<String>>,
}

#[derive(Debug, Clone, Copy)]
struct Affine3 {
    rot: [[f64; 3]; 3],
    trans: [f64; 3],
}

impl Affine3 {
    const fn identity() -> Self {
        Self {
            rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            trans: [0.0, 0.0, 0.0],
        }
    }

    fn from_translation_scale(trans: [f64; 3], scale: f64) -> Self {
        Self {
            rot: [[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, scale]],
            trans,
        }
    }

    fn apply_point(&self, p: [f64; 3]) -> [f64; 3] {
        [
            self.rot[0][0] * p[0] + self.rot[0][1] * p[1] + self.rot[0][2] * p[2] + self.trans[0],
            self.rot[1][0] * p[0] + self.rot[1][1] * p[1] + self.rot[1][2] * p[2] + self.trans[1],
            self.rot[2][0] * p[0] + self.rot[2][1] * p[1] + self.rot[2][2] * p[2] + self.trans[2],
        ]
    }

    fn apply_vec(&self, v: [f64; 3]) -> [f64; 3] {
        [
            self.rot[0][0] * v[0] + self.rot[0][1] * v[1] + self.rot[0][2] * v[2],
            self.rot[1][0] * v[0] + self.rot[1][1] * v[1] + self.rot[1][2] * v[2],
            self.rot[2][0] * v[0] + self.rot[2][1] * v[1] + self.rot[2][2] * v[2],
        ]
    }

    fn compose(&self, inner: &Self) -> Self {
        let mut rot = [[0.0; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                rot[r][c] = self.rot[r][0] * inner.rot[0][c]
                    + self.rot[r][1] * inner.rot[1][c]
                    + self.rot[r][2] * inner.rot[2][c];
            }
        }
        let trans = self.apply_point(inner.trans);
        Self { rot, trans }
    }

    fn uniform_scale(&self) -> f64 {
        let c0 = [self.rot[0][0], self.rot[1][0], self.rot[2][0]];
        let c1 = [self.rot[0][1], self.rot[1][1], self.rot[2][1]];
        let c2 = [self.rot[0][2], self.rot[1][2], self.rot[2][2]];
        let det = dot3(c0, cross3(c1, c2)).abs();
        if det.is_finite() && det > 1e-24 {
            det.cbrt()
        } else {
            1.0
        }
    }
}

fn parse_err(msg: impl Into<String>) -> IoError {
    IoError::Parse {
        format: "IGES".to_string(),
        message: msg.into(),
    }
}

fn parse_iges_document(input: &str) -> Result<ParsedIges, IoError> {
    let mut s_count = 0usize;
    let mut g_count = 0usize;
    let mut d_count = 0usize;
    let mut p_count = 0usize;
    let mut t_seen = false;

    let mut global_raw = String::new();
    let mut d_lines: Vec<String> = Vec::new();
    let mut p_raw_by_de: BTreeMap<usize, String> = BTreeMap::new();

    for (line_idx, raw_line) in input.lines().enumerate() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.is_empty() {
            continue;
        }
        if line.len() < 73 {
            return Err(parse_err(format!(
                "line {}: expected at least 73 columns, got {}",
                line_idx + 1,
                line.len()
            )));
        }
        let sec = line.as_bytes()[72] as char;
        match sec {
            'S' => {
                s_count += 1;
            }
            'G' => {
                g_count += 1;
                global_raw.push_str(&line[0..72]);
            }
            'D' => {
                d_count += 1;
                d_lines.push(line.to_string());
            }
            'P' => {
                p_count += 1;
                let de_str = line[65..72].trim();
                let de_ptr: usize = de_str.parse().map_err(|_| {
                    parse_err(format!(
                        "line {}: invalid P-section DE back-pointer '{de_str}'",
                        line_idx + 1
                    ))
                })?;
                p_raw_by_de
                    .entry(de_ptr)
                    .or_default()
                    .push_str(&line[0..64]);
            }
            'T' => {
                t_seen = true;
                validate_terminate_line(line, s_count, g_count, d_count, p_count)?;
            }
            other => {
                return Err(parse_err(format!(
                    "line {}: unknown IGES section code '{other}'",
                    line_idx + 1
                )));
            }
        }
    }

    if !t_seen {
        return Err(parse_err("missing Terminate (T) section".to_string()));
    }
    if !d_count.is_multiple_of(2) {
        return Err(parse_err(format!(
            "Directory Entry (D) section has odd line count ({d_count})"
        )));
    }

    let global = parse_global_section(&global_raw)?;

    let mut entries = BTreeMap::new();
    for pair in d_lines.as_chunks::<2>().0 {
        let l1 = &pair[0];
        let l2 = &pair[1];
        let de_seq: usize = l1[73..l1.len().min(80)]
            .trim()
            .parse()
            .map_err(|_| parse_err("invalid D-section sequence number".to_string()))?;
        let entity_type: i32 = parse_de_int(&l1[0..8]).unwrap_or(0);
        let xform_ptr: usize = parse_de_int(&l1[48..56])
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0);
        let form: i32 = parse_de_int(&l2[32..40]).unwrap_or(0);

        entries.insert(
            de_seq,
            DirectoryEntry {
                entity_type,
                xform_ptr,
                form,
            },
        );
    }

    let mut params = BTreeMap::new();
    for (de_ptr, raw) in p_raw_by_de {
        let fields = split_iges_fields(&raw, global.param_delim, global.record_delim);
        params.insert(de_ptr, fields);
    }

    Ok(ParsedIges {
        global,
        entries,
        params,
    })
}

fn validate_terminate_line(
    line: &str,
    s_count: usize,
    g_count: usize,
    d_count: usize,
    p_count: usize,
) -> Result<(), IoError> {
    if line.len() < 32 {
        return Err(parse_err("Terminate (T) line is truncated".to_string()));
    }
    let parse_sec = |start: usize, expected_ch: char| -> Result<usize, IoError> {
        let ch = line.as_bytes()[start] as char;
        if ch != expected_ch {
            return Err(parse_err(format!(
                "Terminate line expected '{expected_ch}' at col {}, got '{ch}'",
                start + 1
            )));
        }
        line[start + 1..start + 8]
            .trim()
            .parse::<usize>()
            .map_err(|_| parse_err(format!("invalid Terminate count for '{expected_ch}'")))
    };

    let ts = parse_sec(0, 'S')?;
    let tg = parse_sec(8, 'G')?;
    let td = parse_sec(16, 'D')?;
    let tp = parse_sec(24, 'P')?;

    if ts != s_count || tg != g_count || td != d_count || tp != p_count {
        return Err(parse_err(format!(
            "Terminate section counts (S={ts}, G={tg}, D={td}, P={tp}) do not match actual lines (S={s_count}, G={g_count}, D={d_count}, P={p_count})"
        )));
    }
    Ok(())
}

fn parse_de_int(slice: &str) -> Option<i32> {
    let trimmed = slice.trim();
    if trimmed.is_empty() {
        None
    } else {
        trimmed.parse::<i32>().ok()
    }
}

fn parse_global_section(raw: &str) -> Result<GlobalSection, IoError> {
    let trimmed = raw.trim_start();
    let (param_delim, rest_after_p) = if let Some(after) = trimmed.strip_prefix("1H") {
        let ch = after.chars().next().unwrap_or(',');
        let rest = &after[ch.len_utf8()..];
        (ch, rest.strip_prefix(ch).unwrap_or(rest))
    } else if let Some(rest) = trimmed.strip_prefix(',') {
        (',', rest)
    } else {
        (',', trimmed)
    };

    let record_delim = if let Some(after) = rest_after_p.trim_start().strip_prefix("1H") {
        after.chars().next().unwrap_or(';')
    } else {
        ';'
    };

    let fields = split_iges_fields(raw, param_delim, record_delim);
    let mut warnings = Vec::new();

    let model_space_scale = fields
        .get(12)
        .and_then(|s| parse_iges_f64(s))
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0);

    let unit_flag = fields.get(13).and_then(|s| parse_iges_i32(s)).unwrap_or(2);

    let unit_scale_to_mm = if let Some(scale) = iges_unit_flag_to_mm_scale(unit_flag) {
        scale
    } else {
        warnings.push(format!(
            "unrecognized IGES unit flag {unit_flag}; defaulting to millimetres (1.0)"
        ));
        1.0
    };

    Ok(GlobalSection {
        param_delim,
        record_delim,
        model_space_scale,
        unit_flag,
        unit_scale_to_mm,
        warnings,
    })
}

/// Splits an IGES free-format Global or Parameter record into trimmed fields, honoring Hollerith strings.
fn split_iges_fields(raw: &str, param_delim: char, record_delim: char) -> Vec<String> {
    let mut fields = Vec::new();
    let bytes = raw.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }
        let ch = bytes[i] as char;
        if ch == record_delim {
            break;
        }
        if ch == param_delim {
            fields.push(String::new());
            i += 1;
            continue;
        }

        // Check for Hollerith literal `<digits>H<payload>`.
        let start = i;
        let mut digit_end = i;
        while digit_end < len && bytes[digit_end].is_ascii_digit() {
            digit_end += 1;
        }
        if digit_end > start
            && digit_end < len
            && bytes[digit_end] == b'H'
            && let Ok(h_len) = raw[start..digit_end].parse::<usize>()
        {
            let payload_start = digit_end + 1;
            let payload_end = (payload_start + h_len).min(len);
            fields.push(raw[payload_start..payload_end].to_string());
            i = payload_end;
            while i < len && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < len && (bytes[i] as char) == param_delim {
                i += 1;
            } else if i < len && (bytes[i] as char) == record_delim {
                break;
            }
            continue;
        }

        // Standard numeric/token field up to delimiter.
        while i < len {
            let c = bytes[i] as char;
            if c == param_delim || c == record_delim {
                break;
            }
            i += 1;
        }
        fields.push(raw[start..i].trim().to_string());
        if i < len && (bytes[i] as char) == param_delim {
            i += 1;
        } else if i < len && (bytes[i] as char) == record_delim {
            break;
        }
    }

    fields
}

fn parse_iges_i32(s: &str) -> Option<i32> {
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    t.parse::<i32>()
        .ok()
        .or_else(|| parse_iges_f64(t).map(|f| f.round() as i32))
}

fn parse_iges_usize(s: &str) -> Option<usize> {
    parse_iges_i32(s).and_then(|v| usize::try_from(v).ok())
}

fn parse_iges_f64(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    if t.contains('D') || t.contains('d') {
        let normalized = t.replace(['D', 'd'], "E");
        normalized.parse::<f64>().ok().filter(|v| v.is_finite())
    } else {
        t.parse::<f64>().ok().filter(|v| v.is_finite())
    }
}

struct IgesImporter<'a> {
    doc: &'a ParsedIges,
    config: &'a IgesConfig,
    coord_scale: f64,
    model: BrepModel,
    solids: Vec<SolidId>,
    open_shells: Vec<ShellId>,
    warnings: Vec<String>,
}

impl<'a> IgesImporter<'a> {
    fn new(doc: &'a ParsedIges, config: &'a IgesConfig) -> Self {
        Self {
            doc,
            config,
            coord_scale: doc.global.unit_scale_to_mm * doc.global.model_space_scale,
            model: BrepModel::new(),
            solids: Vec::new(),
            open_shells: Vec::new(),
            warnings: doc.global.warnings.clone(),
        }
    }

    fn params(&self, de: usize) -> Result<&'a [String], IoError> {
        self.doc
            .params
            .get(&de)
            .map(Vec::as_slice)
            .ok_or_else(|| parse_err(format!("missing parameter data for DE {de}")))
    }

    fn entry(&self, de: usize) -> Result<&'a DirectoryEntry, IoError> {
        self.doc
            .entries
            .get(&de)
            .ok_or_else(|| parse_err(format!("dangling DE reference {de}")))
    }

    fn entity_xform(&self, de: usize, parent: &Affine3) -> Result<Affine3, IoError> {
        let ent = self.entry(de)?;
        if ent.xform_ptr == 0 {
            return Ok(*parent);
        }
        let local = self.decode_xform_124(ent.xform_ptr)?;
        Ok(parent.compose(&local))
    }

    fn decode_xform_124(&self, de: usize) -> Result<Affine3, IoError> {
        let p = self.params(de)?;
        if p.len() < 13 {
            return Err(parse_err(format!(
                "Type 124 (DE {de}) expected 12 matrix entries, got {}",
                p.len().saturating_sub(1)
            )));
        }
        let f = |idx: usize| -> Result<f64, IoError> {
            parse_iges_f64(&p[idx])
                .ok_or_else(|| parse_err(format!("Type 124 (DE {de}) invalid float at {idx}")))
        };
        let s = self.coord_scale;
        Ok(Affine3 {
            rot: [
                [f(1)?, f(2)?, f(3)?],
                [f(5)?, f(6)?, f(7)?],
                [f(9)?, f(10)?, f(11)?],
            ],
            trans: [f(4)? * s, f(8)? * s, f(12)? * s],
        })
    }

    fn decode_all(&mut self) -> Result<(), IoError> {
        // 1. Identify all Type 308 subfigure definitions owned by Type 408 instances.
        let mut subfig_owned: BTreeSet<usize> = BTreeSet::new();
        let mut instances_408: Vec<usize> = Vec::new();

        for (&de, ent) in &self.doc.entries {
            if ent.entity_type == 408 {
                instances_408.push(de);
            }
        }

        for &inst_de in &instances_408 {
            let p = self.params(inst_de)?;
            let def_de = p
                .get(1)
                .and_then(|s| parse_iges_usize(s))
                .ok_or_else(|| parse_err(format!("Type 408 (DE {inst_de}) missing 308 pointer")))?;
            let tx = p.get(2).and_then(|s| parse_iges_f64(s)).unwrap_or(0.0) * self.coord_scale;
            let ty = p.get(3).and_then(|s| parse_iges_f64(s)).unwrap_or(0.0) * self.coord_scale;
            let tz = p.get(4).and_then(|s| parse_iges_f64(s)).unwrap_or(0.0) * self.coord_scale;
            let sc = p
                .get(5)
                .and_then(|s| parse_iges_f64(s))
                .filter(|v| *v > 0.0)
                .unwrap_or(1.0);

            let inst_xf = self.entity_xform(inst_de, &Affine3::identity())?;
            let combined = inst_xf.compose(&Affine3::from_translation_scale([tx, ty, tz], sc));

            let members = self.decode_subfigure_308_members(def_de)?;
            for &m in &members {
                subfig_owned.insert(m);
            }
            self.decode_entity_group(&members, &combined)?;
        }

        // 2. Decode remaining top-level 186 solids and unconsumed 144 trimmed surfaces.
        let top_level: Vec<usize> = self
            .doc
            .entries
            .iter()
            .filter(|(de, ent)| !subfig_owned.contains(de) && matches!(ent.entity_type, 186 | 144))
            .map(|(&de, _)| de)
            .collect();

        if !top_level.is_empty() {
            self.decode_entity_group(&top_level, &Affine3::identity())?;
        }

        Ok(())
    }

    fn decode_subfigure_308_members(&self, def_de: usize) -> Result<Vec<usize>, IoError> {
        let p = self.params(def_de)?;
        let count = p
            .get(3)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 308 (DE {def_de}) missing entity count")))?;
        let mut out = Vec::with_capacity(count);
        for k in 0..count {
            if let Some(m_de) = p.get(4 + k).and_then(|s| parse_iges_usize(s)) {
                out.push(m_de);
            }
        }
        Ok(out)
    }

    fn decode_entity_group(
        &mut self,
        member_des: &[usize],
        xform: &Affine3,
    ) -> Result<(), IoError> {
        let mut consumed_surfaces: BTreeSet<usize> = BTreeSet::new();

        // Pass 1: decode Type 186 Manifold Solid B-Rep Objects.
        for &de in member_des {
            let Ok(ent) = self.entry(de) else {
                continue;
            };
            if ent.entity_type == 186 {
                let xf = self.entity_xform(de, xform)?;
                self.decode_msbo_186(de, &xf, &mut consumed_surfaces)?;
            }
        }

        // Pass 2: decode Type 144 Trimmed Parametric Surfaces not already covered by a 186 solid.
        let mut trimmed_des = Vec::new();
        for &de in member_des {
            let Ok(ent) = self.entry(de) else {
                continue;
            };
            if ent.entity_type == 144 {
                let p = self.params(de)?;
                let surf_de = p.get(1).and_then(|s| parse_iges_usize(s)).unwrap_or(0);
                if surf_de != 0 && !consumed_surfaces.contains(&surf_de) {
                    trimmed_des.push(de);
                }
            }
        }

        if !trimmed_des.is_empty() {
            let (tmp_solid, brep_sh) = self.model.create_solid_shell();
            self.model.solids.remove(tmp_solid);
            let mut face_ids = Vec::with_capacity(trimmed_des.len());
            for t_de in trimmed_des {
                let xf = self.entity_xform(t_de, xform)?;
                match self.decode_trimmed_surface_144(t_de, brep_sh, &xf) {
                    Ok(fid) => face_ids.push(fid),
                    Err(err) => {
                        self.warnings
                            .push(format!("skipped Type 144 (DE {t_de}): {err}"));
                    }
                }
            }
            self.finalize_body(None, vec![brep_sh], &face_ids)?;
        }

        Ok(())
    }

    fn decode_msbo_186(
        &mut self,
        msbo_de: usize,
        xform: &Affine3,
        consumed_surfaces: &mut BTreeSet<usize>,
    ) -> Result<(), IoError> {
        let p = self.params(msbo_de)?;
        let outer_shell_de = p
            .get(1)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 186 (DE {msbo_de}) missing outer shell DE")))?;
        let outer_of = p.get(2).and_then(|s| parse_iges_i32(s)).unwrap_or(1) != 0;
        let num_voids = p.get(3).and_then(|s| parse_iges_usize(s)).unwrap_or(0);

        let (solid_id, outer_brep_sh) = self.model.create_solid_shell();
        let mut pre_shells = vec![outer_brep_sh];
        let mut all_faces = Vec::new();
        let mut vtx_cache: BTreeMap<(usize, usize), VertexId> = BTreeMap::new();
        let mut edge_cache: BTreeMap<(usize, usize), EdgeId> = BTreeMap::new();

        let outer_faces = self.decode_shell_514(
            outer_shell_de,
            outer_brep_sh,
            outer_of,
            xform,
            &mut vtx_cache,
            &mut edge_cache,
            consumed_surfaces,
        )?;
        all_faces.extend(outer_faces);

        for k in 0..num_voids {
            let v_sh_de = p
                .get(4 + 2 * k)
                .and_then(|s| parse_iges_usize(s))
                .ok_or_else(|| parse_err(format!("Type 186 (DE {msbo_de}) missing void shell")))?;
            let v_of = p
                .get(5 + 2 * k)
                .and_then(|s| parse_iges_i32(s))
                .unwrap_or(1)
                != 0;
            let void_brep_sh = self.model.add_void_shell(solid_id)?;
            pre_shells.push(void_brep_sh);
            let v_faces = self.decode_shell_514(
                v_sh_de,
                void_brep_sh,
                v_of,
                xform,
                &mut vtx_cache,
                &mut edge_cache,
                consumed_surfaces,
            )?;
            all_faces.extend(v_faces);
        }

        self.finalize_body(Some(solid_id), pre_shells, &all_faces)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_shell_514(
        &mut self,
        shell_de: usize,
        brep_shell: ShellId,
        shell_orient: bool,
        xform: &Affine3,
        vtx_cache: &mut BTreeMap<(usize, usize), VertexId>,
        edge_cache: &mut BTreeMap<(usize, usize), EdgeId>,
        consumed_surfaces: &mut BTreeSet<usize>,
    ) -> Result<Vec<FaceId>, IoError> {
        let p = self.params(shell_de)?;
        let n_faces = p
            .get(1)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 514 (DE {shell_de}) missing face count")))?;
        let mut out = Vec::with_capacity(n_faces);

        for k in 0..n_faces {
            let face_de = p
                .get(2 + 2 * k)
                .and_then(|s| parse_iges_usize(s))
                .ok_or_else(|| parse_err(format!("Type 514 (DE {shell_de}) missing face DE")))?;
            let face_of = p
                .get(3 + 2 * k)
                .and_then(|s| parse_iges_i32(s))
                .unwrap_or(1)
                != 0;
            let sense = face_of == shell_orient;
            let fid = self.decode_face_510(
                face_de,
                brep_shell,
                sense,
                xform,
                vtx_cache,
                edge_cache,
                consumed_surfaces,
            )?;
            out.push(fid);
        }

        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_face_510(
        &mut self,
        face_de: usize,
        brep_shell: ShellId,
        sense: bool,
        xform: &Affine3,
        vtx_cache: &mut BTreeMap<(usize, usize), VertexId>,
        edge_cache: &mut BTreeMap<(usize, usize), EdgeId>,
        consumed_surfaces: &mut BTreeSet<usize>,
    ) -> Result<FaceId, IoError> {
        let p = self.params(face_de)?;
        let surf_de = p
            .get(1)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 510 (DE {face_de}) missing surface DE")))?;
        let n_loops = p
            .get(2)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 510 (DE {face_de}) missing loop count")))?;
        if n_loops == 0 {
            return Err(parse_err(format!("Type 510 (DE {face_de}) has zero loops")));
        }

        consumed_surfaces.insert(surf_de);
        let surf_xf = self.entity_xform(surf_de, xform)?;
        let surface = self.decode_surface_128(surf_de, &surf_xf)?;

        let mut loops: Vec<Vec<(EdgeId, bool, Option<Curve2d>)>> = Vec::with_capacity(n_loops);
        for k in 0..n_loops {
            let loop_de = p
                .get(4 + k)
                .and_then(|s| parse_iges_usize(s))
                .ok_or_else(|| parse_err(format!("Type 510 (DE {face_de}) missing loop DE")))?;
            let ces = self.decode_loop_508(loop_de, xform, vtx_cache, edge_cache)?;
            if !ces.is_empty() {
                loops.push(ces);
            }
        }
        if loops.is_empty() {
            return Err(parse_err(format!(
                "Type 510 (DE {face_de}) decoded zero non-empty loops"
            )));
        }

        let outer = loops.remove(0);
        let fid = self
            .model
            .add_face_with_loops(brep_shell, surface, sense, &outer, &loops)?;
        Ok(fid)
    }

    fn decode_loop_508(
        &mut self,
        loop_de: usize,
        xform: &Affine3,
        vtx_cache: &mut BTreeMap<(usize, usize), VertexId>,
        edge_cache: &mut BTreeMap<(usize, usize), EdgeId>,
    ) -> Result<Vec<(EdgeId, bool, Option<Curve2d>)>, IoError> {
        let p = self.params(loop_de)?;
        let n_tuples = p
            .get(1)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 508 (DE {loop_de}) missing tuple count")))?;

        let mut idx = 2usize;
        let mut out = Vec::with_capacity(n_tuples);
        for _ in 0..n_tuples {
            let kind = p.get(idx).and_then(|s| parse_iges_i32(s)).unwrap_or(0);
            let list_de = p
                .get(idx + 1)
                .and_then(|s| parse_iges_usize(s))
                .ok_or_else(|| {
                    parse_err(format!("Type 508 (DE {loop_de}) missing edge list DE"))
                })?;
            let ndx = p
                .get(idx + 2)
                .and_then(|s| parse_iges_usize(s))
                .ok_or_else(|| parse_err(format!("Type 508 (DE {loop_de}) missing edge index")))?;
            let orient = p.get(idx + 3).and_then(|s| parse_iges_i32(s)).unwrap_or(1) != 0;
            let k_pcurves = p
                .get(idx + 4)
                .and_then(|s| parse_iges_usize(s))
                .unwrap_or(0);
            idx += 5;

            let mut pcurve_opt = None;
            for _ in 0..k_pcurves {
                let pc_de = p
                    .get(idx + 1)
                    .and_then(|s| parse_iges_usize(s))
                    .unwrap_or(0);
                if pcurve_opt.is_none()
                    && pc_de != 0
                    && let Ok(c2) = self.decode_curve2d_126(pc_de)
                {
                    pcurve_opt = Some(c2);
                }
                idx += 2;
            }

            if kind == 0 {
                let eid = self.decode_edge_from_504(list_de, ndx, xform, vtx_cache, edge_cache)?;
                out.push((eid, orient, pcurve_opt));
            }
        }
        Ok(out)
    }

    fn decode_vertex_from_502(
        &mut self,
        vlist_de: usize,
        ndx: usize,
        xform: &Affine3,
        vtx_cache: &mut BTreeMap<(usize, usize), VertexId>,
    ) -> Result<VertexId, IoError> {
        if let Some(&vid) = vtx_cache.get(&(vlist_de, ndx)) {
            return Ok(vid);
        }
        if ndx == 0 {
            return Err(parse_err(format!(
                "Type 502 (DE {vlist_de}) vertex index must be >= 1"
            )));
        }
        let p = self.params(vlist_de)?;
        let base = 2 + (ndx - 1) * 3;
        let x = p
            .get(base)
            .and_then(|s| parse_iges_f64(s))
            .ok_or_else(|| parse_err(format!("Type 502 (DE {vlist_de}) missing X for v{ndx}")))?;
        let y = p
            .get(base + 1)
            .and_then(|s| parse_iges_f64(s))
            .ok_or_else(|| parse_err(format!("Type 502 (DE {vlist_de}) missing Y for v{ndx}")))?;
        let z = p
            .get(base + 2)
            .and_then(|s| parse_iges_f64(s))
            .ok_or_else(|| parse_err(format!("Type 502 (DE {vlist_de}) missing Z for v{ndx}")))?;

        let s = self.coord_scale;
        let pt = xform.apply_point([x * s, y * s, z * s]);
        let vid = self.model.add_vertex(pt)?;
        vtx_cache.insert((vlist_de, ndx), vid);
        Ok(vid)
    }

    fn decode_edge_from_504(
        &mut self,
        elist_de: usize,
        ndx: usize,
        xform: &Affine3,
        vtx_cache: &mut BTreeMap<(usize, usize), VertexId>,
        edge_cache: &mut BTreeMap<(usize, usize), EdgeId>,
    ) -> Result<EdgeId, IoError> {
        if let Some(&eid) = edge_cache.get(&(elist_de, ndx)) {
            return Ok(eid);
        }
        if ndx == 0 {
            return Err(parse_err(format!(
                "Type 504 (DE {elist_de}) edge index must be >= 1"
            )));
        }
        let p = self.params(elist_de)?;
        let base = 2 + (ndx - 1) * 5;
        let curve_de = p
            .get(base)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 504 (DE {elist_de}) missing curve DE")))?;
        let svp = p
            .get(base + 1)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 504 (DE {elist_de}) missing SVP")))?;
        let sv = p
            .get(base + 2)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 504 (DE {elist_de}) missing SV")))?;
        let tvp = p
            .get(base + 3)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 504 (DE {elist_de}) missing TVP")))?;
        let tv = p
            .get(base + 4)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 504 (DE {elist_de}) missing TV")))?;

        let v_start = self.decode_vertex_from_502(svp, sv, xform, vtx_cache)?;
        let v_end = self.decode_vertex_from_502(tvp, tv, xform, vtx_cache)?;
        let curve_xf = self.entity_xform(curve_de, xform)?;
        let (curve, t_range) = self.decode_curve_3d(curve_de, &curve_xf)?;

        let eid = self.model.add_edge(v_start, v_end, curve, t_range);
        edge_cache.insert((elist_de, ndx), eid);
        Ok(eid)
    }

    fn decode_trimmed_surface_144(
        &mut self,
        trim_de: usize,
        brep_shell: ShellId,
        xform: &Affine3,
    ) -> Result<FaceId, IoError> {
        let p = self.params(trim_de)?;
        let surf_de = p
            .get(1)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 144 (DE {trim_de}) missing surface DE")))?;
        let n1 = p.get(2).and_then(|s| parse_iges_i32(s)).unwrap_or(0);
        let n2 = p.get(3).and_then(|s| parse_iges_usize(s)).unwrap_or(0);
        let pto = p.get(4).and_then(|s| parse_iges_usize(s)).unwrap_or(0);

        let surf_xf = self.entity_xform(surf_de, xform)?;
        let surface = self.decode_surface_128(surf_de, &surf_xf)?;

        let outer = if n1 != 0 && pto != 0 {
            self.decode_curve_on_surface_142(pto, xform)?
        } else {
            return Err(parse_err(format!(
                "Type 144 (DE {trim_de}) without explicit outer boundary curve 142 is unsupported"
            )));
        };

        let mut inners = Vec::with_capacity(n2);
        for k in 0..n2 {
            if let Some(pti) = p.get(5 + k).and_then(|s| parse_iges_usize(s))
                && pti != 0
            {
                let inner_loop = self.decode_curve_on_surface_142(pti, xform)?;
                if !inner_loop.is_empty() {
                    inners.push(inner_loop);
                }
            }
        }

        let fid = self
            .model
            .add_face_with_loops(brep_shell, surface, true, &outer, &inners)?;
        Ok(fid)
    }

    fn decode_curve_on_surface_142(
        &mut self,
        cos_de: usize,
        xform: &Affine3,
    ) -> Result<Vec<(EdgeId, bool, Option<Curve2d>)>, IoError> {
        let p = self.params(cos_de)?;
        let cptr = p
            .get(4)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 142 (DE {cos_de}) missing 3D curve CPTR")))?;
        if cptr == 0 {
            return Err(parse_err(format!(
                "Type 142 (DE {cos_de}) has null 3D curve CPTR"
            )));
        }

        let curve_des = self.expand_curve_or_composite(cptr)?;
        let mut raw_segments: Vec<DecodedCurveSegment> = Vec::with_capacity(curve_des.len());
        for c_de in curve_des {
            let c_xf = self.entity_xform(c_de, xform)?;
            let (curve, t_range) = self.decode_curve_3d(c_de, &c_xf)?;
            let ps = curve.eval(t_range.0);
            let pe = curve.eval(t_range.1);
            raw_segments.push((curve, t_range, ps, pe));
        }

        if raw_segments.is_empty() {
            return Err(parse_err(format!(
                "Type 142 (DE {cos_de}) produced zero boundary curves"
            )));
        }

        // Orient consecutive curves head-to-tail into a continuous loop.
        let mut coedges = Vec::with_capacity(raw_segments.len());
        let mut prev_end: Option<[f64; 3]> = None;

        for (idx, (curve, t_range, ps, pe)) in raw_segments.iter().enumerate() {
            let sense = if let Some(prev) = prev_end {
                let d_fwd = norm3(sub3(*ps, prev));
                let d_rev = norm3(sub3(*pe, prev));
                d_fwd <= d_rev
            } else if raw_segments.len() > 1 {
                let (_, _, next_s, next_e) = &raw_segments[1];
                let d_fwd = norm3(sub3(*pe, *next_s)).min(norm3(sub3(*pe, *next_e)));
                let d_rev = norm3(sub3(*ps, *next_s)).min(norm3(sub3(*ps, *next_e)));
                d_fwd <= d_rev
            } else {
                true
            };

            let v_s = self.model.add_vertex(*ps)?;
            let v_e = if norm3(sub3(*ps, *pe)) < 1e-7 && raw_segments.len() == 1 {
                v_s
            } else {
                self.model.add_vertex(*pe)?
            };
            let eid = self.model.add_edge(v_s, v_e, curve.clone(), *t_range);
            coedges.push((eid, sense, None));
            prev_end = Some(if sense { *pe } else { *ps });
            let _ = idx;
        }

        Ok(coedges)
    }

    fn expand_curve_or_composite(&self, de: usize) -> Result<Vec<usize>, IoError> {
        let ent = self.entry(de)?;
        if ent.entity_type == 102 {
            let p = self.params(de)?;
            let n = p
                .get(1)
                .and_then(|s| parse_iges_usize(s))
                .ok_or_else(|| parse_err(format!("Type 102 (DE {de}) missing curve count")))?;
            let mut out = Vec::with_capacity(n);
            for k in 0..n {
                if let Some(sub_de) = p.get(2 + k).and_then(|s| parse_iges_usize(s)) {
                    out.extend(self.expand_curve_or_composite(sub_de)?);
                }
            }
            Ok(out)
        } else {
            Ok(vec![de])
        }
    }

    fn decode_curve_3d(&self, de: usize, xform: &Affine3) -> Result<(Curve, (f64, f64)), IoError> {
        let ent = self.entry(de)?;
        match ent.entity_type {
            110 => self.decode_line_110(de, xform),
            100 => self.decode_arc_100(de, xform),
            126 => self.decode_nurbs_curve_126(de, xform),
            other => Err(parse_err(format!(
                "unsupported 3D curve entity type {other} at DE {de}"
            ))),
        }
    }

    fn decode_line_110(&self, de: usize, xform: &Affine3) -> Result<(Curve, (f64, f64)), IoError> {
        let p = self.params(de)?;
        if p.len() < 7 {
            return Err(parse_err(format!("Type 110 (DE {de}) missing coordinates")));
        }
        let s = self.coord_scale;
        let f = |i: usize| -> Result<f64, IoError> {
            parse_iges_f64(&p[i])
                .ok_or_else(|| parse_err(format!("Type 110 (DE {de}) invalid float at {i}")))
        };
        let p0 = xform.apply_point([f(1)? * s, f(2)? * s, f(3)? * s]);
        let p1 = xform.apply_point([f(4)? * s, f(5)? * s, f(6)? * s]);
        let delta = sub3(p1, p0);
        let len = norm3(delta);
        if len <= 1e-12 {
            return Err(parse_err(format!("Type 110 (DE {de}) has zero length")));
        }
        let dir = [delta[0] / len, delta[1] / len, delta[2] / len];
        Ok((Curve::line(p0, dir)?, (0.0, len)))
    }

    fn decode_arc_100(&self, de: usize, xform: &Affine3) -> Result<(Curve, (f64, f64)), IoError> {
        let p = self.params(de)?;
        if p.len() < 8 {
            return Err(parse_err(format!("Type 100 (DE {de}) missing parameters")));
        }
        let s = self.coord_scale;
        let f = |i: usize| -> Result<f64, IoError> {
            parse_iges_f64(&p[i])
                .ok_or_else(|| parse_err(format!("Type 100 (DE {de}) invalid float at {i}")))
        };
        let zt = f(1)? * s;
        let cx = f(2)? * s;
        let cy = f(3)? * s;
        let sx = f(4)? * s;
        let sy = f(5)? * s;
        let ex = f(6)? * s;
        let ey = f(7)? * s;

        let dx0 = sx - cx;
        let dy0 = sy - cy;
        let r_local = dx0.hypot(dy0);
        if r_local <= 1e-12 {
            return Err(parse_err(format!("Type 100 (DE {de}) has zero arc radius")));
        }

        let a0 = dy0.atan2(dx0);
        let a1 = (ey - cy).atan2(ex - cx);
        let chord = (ex - sx).hypot(ey - sy);
        let delta = if chord <= 1e-9 * r_local.max(1.0) {
            TAU
        } else {
            let mut d = a1 - a0;
            if d <= 0.0 {
                d += TAU;
            }
            d
        };

        let world_center = xform.apply_point([cx, cy, zt]);
        let world_x =
            normalize_or_default(xform.apply_vec([a0.cos(), a0.sin(), 0.0]), [1.0, 0.0, 0.0]);
        let world_z = normalize_or_default(xform.apply_vec([0.0, 0.0, 1.0]), [0.0, 0.0, 1.0]);
        let world_r = r_local * xform.uniform_scale();

        let curve = Curve::circle(world_center, world_z, Some(world_x), world_r)?;
        Ok((curve, (0.0, delta)))
    }

    fn decode_nurbs_curve_126(
        &self,
        de: usize,
        xform: &Affine3,
    ) -> Result<(Curve, (f64, f64)), IoError> {
        let p = self.params(de)?;
        let k = p
            .get(1)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 126 (DE {de}) missing K")))?;
        let m = p
            .get(2)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 126 (DE {de}) missing M")))?;
        let n_pts = k + 1;
        let n_knots = k + m + 2;

        let mut idx = 7usize; // skip entity_type, K, M, PROP1..PROP4
        let mut knots = Vec::with_capacity(n_knots);
        for _ in 0..n_knots {
            let kv = p
                .get(idx)
                .and_then(|s| parse_iges_f64(s))
                .ok_or_else(|| parse_err(format!("Type 126 (DE {de}) missing knot at {idx}")))?;
            knots.push(kv);
            idx += 1;
        }
        let mut weights = Vec::with_capacity(n_pts);
        for _ in 0..n_pts {
            let w = p
                .get(idx)
                .and_then(|s| parse_iges_f64(s))
                .filter(|w| *w > 0.0)
                .ok_or_else(|| parse_err(format!("Type 126 (DE {de}) invalid weight at {idx}")))?;
            weights.push(w);
            idx += 1;
        }
        let s = self.coord_scale;
        let mut ctrl = Vec::with_capacity(n_pts);
        for &w in &weights {
            let x = p
                .get(idx)
                .and_then(|v| parse_iges_f64(v))
                .ok_or_else(|| parse_err(format!("Type 126 (DE {de}) missing X at {idx}")))?;
            let y = p
                .get(idx + 1)
                .and_then(|v| parse_iges_f64(v))
                .ok_or_else(|| parse_err(format!("Type 126 (DE {de}) missing Y at {idx}")))?;
            let z = p
                .get(idx + 2)
                .and_then(|v| parse_iges_f64(v))
                .ok_or_else(|| parse_err(format!("Type 126 (DE {de}) missing Z at {idx}")))?;
            let wp = xform.apply_point([x * s, y * s, z * s]);
            ctrl.push([wp[0] * w, wp[1] * w, wp[2] * w, w]);
            idx += 3;
        }

        let nc = NurbsCurve::new(m, knots, ctrl)?;
        let dom = nc.domain();
        let v0 = p
            .get(idx)
            .and_then(|v| parse_iges_f64(v))
            .map(|v| v.clamp(dom.0, dom.1))
            .unwrap_or(dom.0);
        let v1 = p
            .get(idx + 1)
            .and_then(|v| parse_iges_f64(v))
            .map(|v| v.clamp(dom.0, dom.1))
            .unwrap_or(dom.1);
        let t_range = if v1 > v0 + 1e-12 { (v0, v1) } else { dom };
        Ok((Curve::Nurbs(nc), t_range))
    }

    fn decode_curve2d_126(&self, de: usize) -> Result<Curve2d, IoError> {
        let p = self.params(de)?;
        let k = p
            .get(1)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 126 2D (DE {de}) missing K")))?;
        let m = p
            .get(2)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 126 2D (DE {de}) missing M")))?;
        let n_pts = k + 1;
        let n_knots = k + m + 2;

        let mut idx = 7usize;
        let mut knots = Vec::with_capacity(n_knots);
        for _ in 0..n_knots {
            let kv = p
                .get(idx)
                .and_then(|s| parse_iges_f64(s))
                .ok_or_else(|| parse_err(format!("Type 126 2D (DE {de}) missing knot")))?;
            knots.push(kv);
            idx += 1;
        }
        let mut weights = Vec::with_capacity(n_pts);
        for _ in 0..n_pts {
            let w = p
                .get(idx)
                .and_then(|s| parse_iges_f64(s))
                .filter(|w| *w > 0.0)
                .ok_or_else(|| parse_err(format!("Type 126 2D (DE {de}) invalid weight")))?;
            weights.push(w);
            idx += 1;
        }
        let mut ctrl = Vec::with_capacity(n_pts);
        for &w in &weights {
            let u = p
                .get(idx)
                .and_then(|v| parse_iges_f64(v))
                .ok_or_else(|| parse_err(format!("Type 126 2D (DE {de}) missing U")))?;
            let v = p
                .get(idx + 1)
                .and_then(|v| parse_iges_f64(v))
                .ok_or_else(|| parse_err(format!("Type 126 2D (DE {de}) missing V")))?;
            ctrl.push([u * w, v * w, w]);
            idx += 3;
        }
        Ok(Curve2d::Nurbs(NurbsCurve2d::new(m, knots, ctrl)?))
    }

    fn decode_surface_128(&self, de: usize, xform: &Affine3) -> Result<Surface, IoError> {
        let ent = self.entry(de)?;
        if ent.entity_type != 128 {
            return Err(parse_err(format!(
                "expected Type 128 NURBS surface at DE {de}, got {}",
                ent.entity_type
            )));
        }
        let p = self.params(de)?;
        let k1 = p
            .get(1)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 128 (DE {de}) missing K1")))?;
        let k2 = p
            .get(2)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 128 (DE {de}) missing K2")))?;
        let m1 = p
            .get(3)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 128 (DE {de}) missing M1")))?;
        let m2 = p
            .get(4)
            .and_then(|s| parse_iges_usize(s))
            .ok_or_else(|| parse_err(format!("Type 128 (DE {de}) missing M2")))?;

        let num_u = k1 + 1;
        let num_v = k2 + 1;
        let n_knots_u = k1 + m1 + 2;
        let n_knots_v = k2 + m2 + 2;
        let total_pts = num_u
            .checked_mul(num_v)
            .ok_or_else(|| parse_err(format!("Type 128 (DE {de}) control net overflow")))?;

        let mut idx = 10usize; // skip type, K1, K2, M1, M2, PROP1..PROP5
        let mut knots_u = Vec::with_capacity(n_knots_u);
        for _ in 0..n_knots_u {
            let kv = p
                .get(idx)
                .and_then(|s| parse_iges_f64(s))
                .ok_or_else(|| parse_err(format!("Type 128 (DE {de}) missing U knot at {idx}")))?;
            knots_u.push(kv);
            idx += 1;
        }
        let mut knots_v = Vec::with_capacity(n_knots_v);
        for _ in 0..n_knots_v {
            let kv = p
                .get(idx)
                .and_then(|s| parse_iges_f64(s))
                .ok_or_else(|| parse_err(format!("Type 128 (DE {de}) missing V knot at {idx}")))?;
            knots_v.push(kv);
            idx += 1;
        }

        let mut weights_ufast = Vec::with_capacity(total_pts);
        for _ in 0..total_pts {
            let w = p
                .get(idx)
                .and_then(|s| parse_iges_f64(s))
                .filter(|w| *w > 0.0)
                .ok_or_else(|| parse_err(format!("Type 128 (DE {de}) invalid weight at {idx}")))?;
            weights_ufast.push(w);
            idx += 1;
        }

        // Convert IGES U-fastest (j outer, i inner) into cadr row-major [i * num_v + j].
        let s = self.coord_scale;
        let mut ctrl = vec![[0.0_f64; 4]; total_pts];
        for j in 0..num_v {
            for i in 0..num_u {
                let ufast_idx = j * num_u + i;
                let w = weights_ufast[ufast_idx];
                let x = p
                    .get(idx)
                    .and_then(|v| parse_iges_f64(v))
                    .ok_or_else(|| parse_err(format!("Type 128 (DE {de}) missing X at {idx}")))?;
                let y = p
                    .get(idx + 1)
                    .and_then(|v| parse_iges_f64(v))
                    .ok_or_else(|| parse_err(format!("Type 128 (DE {de}) missing Y at {idx}")))?;
                let z = p
                    .get(idx + 2)
                    .and_then(|v| parse_iges_f64(v))
                    .ok_or_else(|| parse_err(format!("Type 128 (DE {de}) missing Z at {idx}")))?;
                let wp = xform.apply_point([x * s, y * s, z * s]);
                ctrl[i * num_v + j] = [wp[0] * w, wp[1] * w, wp[2] * w, w];
                idx += 3;
            }
        }

        let ns = NurbsSurface::new(m1, m2, knots_u, knots_v, num_u, num_v, ctrl)?;
        Ok(Surface::Nurbs(ns))
    }

    fn finalize_body(
        &mut self,
        pre_solid: Option<SolidId>,
        pre_shells: Vec<ShellId>,
        all_faces: &[FaceId],
    ) -> Result<(), IoError> {
        if all_faces.is_empty() {
            if let Some(ps) = pre_solid {
                self.model.solids.remove(ps);
            }
            for sh in pre_shells {
                self.model.shells.remove(sh);
            }
            return Ok(());
        }

        let step_cfg = StepImportConfig {
            target_unit: StepLengthUnit::Millimetre,
            heal: self.config.heal_on_import,
            sew_max_tolerance_mm: self.config.tolerance_mm.max(1e-3),
            ..StepImportConfig::default()
        };

        let heal = heal_imported_faces(&mut self.model, all_faces, &step_cfg)?;

        if let Some(ps) = pre_solid
            && !heal.solids.contains(&ps)
        {
            self.model.solids.remove(ps);
            for sh in pre_shells {
                self.model.shells.remove(sh);
            }
        } else if pre_solid.is_none() {
            for sh in pre_shells {
                if !heal.open_shells.contains(&sh) {
                    self.model.shells.remove(sh);
                }
            }
        }

        self.warnings.extend(heal.warnings);
        self.solids.extend(heal.solids);
        self.open_shells.extend(heal.open_shells);
        Ok(())
    }
}
