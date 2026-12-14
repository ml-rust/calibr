//! Lossless CST parser for header directives, parameters, features, and assembly items.

use std::collections::BTreeMap;

use crate::error::ModelError;
use crate::expr::{Expr, is_valid_param_name};
use crate::ids::{BodyId, ConfigId, FeatureId};

use super::types::{
    BlockLine, BlockMeta, BlockStyle, ComponentDecl, ConfigDecl, ExternalLinkDecl, FeatureDecl,
    MateDecl, ModelStateDecl, RawSpan, Trivia, TriviaKind,
};

pub(super) fn parse_err(line: usize, message: impl Into<String>) -> ModelError {
    ModelError::CstParse {
        line,
        message: message.into(),
    }
}

pub(super) fn split_lines_preserving_eol(src: &str) -> Vec<(usize, usize, &str)> {
    let mut out = Vec::new();
    let bytes = src.as_bytes();
    let mut start = 0;
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            let end = idx + 1;
            out.push((start, end, &src[start..end]));
            start = end;
        }
    }
    if start < src.len() {
        out.push((start, src.len(), &src[start..]));
    }
    out
}

pub(super) fn split_eol(raw: &str) -> (&str, &str) {
    if let Some(stripped) = raw.strip_suffix("\r\n") {
        (stripped, "\r\n")
    } else if let Some(stripped) = raw.strip_suffix('\n') {
        (stripped, "\n")
    } else {
        (raw, "")
    }
}

pub(super) fn split_leading_ws(s: &str) -> (&str, &str) {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
        i += 1;
    }
    (&s[..i], &s[i..])
}

pub(super) fn split_inline_comment(s: &str) -> (&str, &str) {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in s.char_indices() {
        if in_quotes {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_quotes = false;
            }
        } else if ch == '"' {
            in_quotes = true;
        } else if ch == '#' {
            let bytes = s.as_bytes();
            let mut ws_start = idx;
            while ws_start > 0 && (bytes[ws_start - 1] == b' ' || bytes[ws_start - 1] == b'\t') {
                ws_start -= 1;
            }
            return (&s[..ws_start], &s[ws_start..]);
        }
    }
    (s, "")
}

pub(super) fn split_first_token(s: &str) -> (&str, &str) {
    let trimmed = s.trim_start();
    for (idx, ch) in trimmed.char_indices() {
        if ch.is_ascii_whitespace() {
            return (&trimmed[..idx], &trimmed[idx..]);
        }
    }
    (trimmed, "")
}

pub(super) fn parse_quoted_string(s: &str) -> Result<(String, &str), String> {
    let mut chars = s.char_indices();
    let Some((_, '"')) = chars.next() else {
        return Err("expected opening `\"` for quoted string".to_string());
    };
    let mut out = String::new();
    let mut escaped = false;
    for (idx, ch) in chars {
        if escaped {
            match ch {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '\\' => out.push('\\'),
                '"' => out.push('"'),
                other => {
                    return Err(format!("unknown escape sequence `\\{other}`"));
                }
            }
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Ok((out, &s[idx + 1..]));
        } else {
            out.push(ch);
        }
    }
    Err("unterminated quoted string".to_string())
}

pub(crate) fn format_quoted_string(s: &str) -> String {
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

pub(super) fn parse_param_assignment(
    tail: &str,
    line_no: usize,
) -> Result<(String, String), ModelError> {
    let Some((lhs, rhs)) = tail.split_once('=') else {
        return Err(parse_err(line_no, "expected `param <name> = <expr>`"));
    };
    let name = lhs.trim();
    if !is_valid_param_name(name) {
        return Err(parse_err(
            line_no,
            format!("invalid parameter name `{name}`"),
        ));
    }
    let expr_text = rhs.trim();
    if expr_text.is_empty() {
        return Err(parse_err(
            line_no,
            format!("missing expression for parameter `{name}`"),
        ));
    }
    Expr::parse(expr_text)?;
    Ok((name.to_string(), expr_text.to_string()))
}

fn split_block_open(tail: &str) -> (&str, Option<&str>) {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in tail.char_indices() {
        if in_quotes {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_quotes = false;
            }
        } else if ch == '"' {
            in_quotes = true;
        } else if ch == '{' {
            return (tail[..idx].trim(), Some(&tail[idx + 1..]));
        }
    }
    (tail.trim(), None)
}

pub(super) fn parse_feature_decl(
    lines: &[(usize, usize, &str)],
    start_idx: usize,
    indent: &str,
    code: &str,
    comment_suffix: &str,
    eol: &str,
) -> Result<(FeatureDecl, usize), ModelError> {
    let line_no = start_idx + 1;
    let (start_byte, first_end, first_raw) = lines[start_idx];
    let (_, rest) = split_first_token(code);
    let (id_str, rest) = split_first_token(rest.trim());
    let id = id_str
        .parse::<u64>()
        .map(FeatureId)
        .map_err(|_| parse_err(line_no, "invalid `feature` id"))?;
    let (kind_str, rest) = split_first_token(rest.trim());
    if kind_str.is_empty() {
        return Err(parse_err(line_no, "missing `feature` kind"));
    }
    let kind = kind_str.to_string();
    let (name, after_name) =
        parse_quoted_string(rest.trim()).map_err(|msg| parse_err(line_no, msg))?;

    let (modifiers_str, brace_tail) = split_block_open(after_name);
    let mut suppressed = false;
    let mut body: Option<BodyId> = None;
    let mut deps: Vec<FeatureId> = Vec::new();
    let mut saw_body = false;
    let mut saw_deps = false;

    let mut mod_rest = modifiers_str;
    while !mod_rest.is_empty() {
        let (tok, next_rest) = split_first_token(mod_rest);
        if tok == "suppressed" {
            if suppressed {
                return Err(parse_err(line_no, "duplicate `suppressed` modifier"));
            }
            suppressed = true;
        } else if let Some(bid_str) = tok.strip_prefix("body=") {
            if saw_body {
                return Err(parse_err(line_no, "duplicate `body=` modifier"));
            }
            saw_body = true;
            let bid = bid_str
                .parse::<u64>()
                .map(BodyId)
                .map_err(|_| parse_err(line_no, format!("invalid `body=` id `{bid_str}`")))?;
            body = Some(bid);
        } else if let Some(deps_str) = tok.strip_prefix("deps=") {
            if saw_deps {
                return Err(parse_err(line_no, "duplicate `deps=` modifier"));
            }
            saw_deps = true;
            if !deps_str.is_empty() {
                for part in deps_str.split(',') {
                    let dep_id = part.parse::<u64>().map(FeatureId).map_err(|_| {
                        parse_err(line_no, format!("invalid dependency id `{part}`"))
                    })?;
                    deps.push(dep_id);
                }
            }
        } else {
            return Err(parse_err(
                line_no,
                format!("unknown feature modifier `{tok}`"),
            ));
        }
        mod_rest = next_rest.trim();
    }

    let mut params = BTreeMap::new();
    match brace_tail {
        None => {
            let meta = BlockMeta {
                style: BlockStyle::None,
                indent: indent.to_string(),
                open_comment_suffix: comment_suffix.to_string(),
                open_eol: eol.to_string(),
                lines: Vec::new(),
                close_raw: String::new(),
                close_eol: String::new(),
                child_indent: format!("{indent}    "),
            };
            Ok((
                FeatureDecl {
                    id,
                    kind,
                    name,
                    suppressed,
                    body,
                    deps,
                    params,
                    raw: first_raw.to_string(),
                    span: RawSpan {
                        start: start_byte,
                        end: first_end,
                    },
                    meta,
                },
                start_idx + 1,
            ))
        }
        Some(after_open) => {
            let inner_trimmed = after_open.trim();
            if let Some(inside) = inner_trimmed.strip_suffix('}') {
                let inside_trimmed = inside.trim();
                let style = if inside_trimmed.is_empty() {
                    BlockStyle::SingleLineEmpty
                } else {
                    let feature_label = format!("feature `{id}`");
                    insert_kv_entries(inside_trimmed, line_no, &feature_label, &mut params)?;
                    BlockStyle::SingleLineInline
                };
                let meta = BlockMeta {
                    style,
                    indent: indent.to_string(),
                    open_comment_suffix: comment_suffix.to_string(),
                    open_eol: eol.to_string(),
                    lines: Vec::new(),
                    close_raw: String::new(),
                    close_eol: String::new(),
                    child_indent: format!("{indent}    "),
                };
                return Ok((
                    FeatureDecl {
                        id,
                        kind,
                        name,
                        suppressed,
                        body,
                        deps,
                        params,
                        raw: first_raw.to_string(),
                        span: RawSpan {
                            start: start_byte,
                            end: first_end,
                        },
                        meta,
                    },
                    start_idx + 1,
                ));
            }
            if !inner_trimmed.is_empty() {
                return Err(parse_err(
                    line_no,
                    format!(
                        "unexpected trailing text `{inner_trimmed}` after `{{` in feature `{id}`; close with `}}` on this line or place entries on following lines"
                    ),
                ));
            }

            let block = parse_multiline_feature_block(
                lines,
                start_idx,
                indent,
                first_raw,
                id,
                &mut params,
            )?;
            let meta = BlockMeta {
                style: BlockStyle::MultiLine,
                indent: indent.to_string(),
                open_comment_suffix: comment_suffix.to_string(),
                open_eol: eol.to_string(),
                lines: block.lines,
                close_raw: block.close_raw,
                close_eol: block.close_eol,
                child_indent: block.child_indent,
            };
            Ok((
                FeatureDecl {
                    id,
                    kind,
                    name,
                    suppressed,
                    body,
                    deps,
                    params,
                    raw: block.raw,
                    span: RawSpan {
                        start: start_byte,
                        end: block.end_byte,
                    },
                    meta,
                },
                block.next_idx,
            ))
        }
    }
}

fn parse_block_trivia(raw: &str, start: usize, end: usize, trimmed: &str) -> Option<BlockLine> {
    let kind = if trimmed.is_empty() {
        TriviaKind::Blank
    } else if trimmed.starts_with('#') {
        TriviaKind::Comment
    } else {
        return None;
    };
    Some(BlockLine::Trivia(Trivia {
        kind,
        raw: raw.to_string(),
        span: RawSpan { start, end },
    }))
}

struct ParsedMultilineBlock {
    lines: Vec<BlockLine>,
    raw: String,
    close_raw: String,
    close_eol: String,
    child_indent: String,
    end_byte: usize,
    next_idx: usize,
}

fn parse_multiline_feature_block(
    lines: &[(usize, usize, &str)],
    start_idx: usize,
    indent: &str,
    first_raw: &str,
    id: FeatureId,
    params: &mut BTreeMap<String, String>,
) -> Result<ParsedMultilineBlock, ModelError> {
    let line_no = start_idx + 1;
    let mut block_lines = Vec::new();
    let mut raw = String::from(first_raw);
    let mut child_indent = format!("{indent}    ");
    let mut cur = start_idx + 1;

    while cur < lines.len() {
        let cur_line_no = cur + 1;
        let (b_start, b_end, b_raw) = lines[cur];
        raw.push_str(b_raw);
        let (b_no_eol, b_eol) = split_eol(b_raw);
        let (b_indent, b_rest) = split_leading_ws(b_no_eol);
        let b_trimmed = b_rest.trim();

        if let Some(trivia) = parse_block_trivia(b_raw, b_start, b_end, b_trimmed) {
            block_lines.push(trivia);
            cur += 1;
            continue;
        }

        let (b_code_part, b_comment_suffix) = split_inline_comment(b_rest);
        let b_code = b_code_part.trim();
        if b_code == "}" {
            return Ok(ParsedMultilineBlock {
                lines: block_lines,
                raw,
                close_raw: b_raw.to_string(),
                close_eol: b_eol.to_string(),
                child_indent,
                end_byte: b_end,
                next_idx: cur + 1,
            });
        }

        if !b_indent.is_empty() {
            child_indent = b_indent.to_string();
        }
        let feature_label = format!("feature `{id}`");
        let parsed_pairs = insert_kv_entries(b_code, cur_line_no, &feature_label, params)?;
        push_parsed_block_lines(
            &mut block_lines,
            &parsed_pairs,
            b_raw,
            b_indent,
            b_comment_suffix,
            b_eol,
        );
        cur += 1;
    }

    Err(parse_err(
        line_no,
        format!("unterminated block for feature `{id}`; missing closing `}}`"),
    ))
}

pub(super) fn parse_config_decl(
    lines: &[(usize, usize, &str)],
    start_idx: usize,
    indent: &str,
    code: &str,
    comment_suffix: &str,
    eol: &str,
) -> Result<(ConfigDecl, usize), ModelError> {
    let line_no = start_idx + 1;
    let (start_byte, first_end, first_raw) = lines[start_idx];
    let (_, rest) = split_first_token(code);
    let (id_str, rest) = split_first_token(rest.trim());
    let id = id_str
        .parse::<u64>()
        .map(ConfigId)
        .map_err(|_| parse_err(line_no, "invalid `config` id"))?;
    let (name, after_name) =
        parse_quoted_string(rest.trim()).map_err(|msg| parse_err(line_no, msg))?;

    let (before_brace, brace_tail) = split_block_open(after_name);
    if !before_brace.is_empty() {
        return Err(parse_err(
            line_no,
            format!("unexpected tokens before `{{` in config `{id}`: `{before_brace}`"),
        ));
    }

    let mut decl = ConfigDecl {
        id,
        name,
        param_overrides: BTreeMap::new(),
        suppress_overrides: BTreeMap::new(),
        material: None,
        part_number: None,
        bom_excluded: false,
        fea_defeature_min_radius_mm: None,
        raw: first_raw.to_string(),
        span: RawSpan {
            start: start_byte,
            end: first_end,
        },
        meta: BlockMeta::new_empty(false),
    };
    decl.meta.indent = indent.to_string();
    decl.meta.open_comment_suffix = comment_suffix.to_string();
    decl.meta.open_eol = eol.to_string();
    decl.meta.child_indent = format!("{indent}    ");

    match brace_tail {
        None => {
            decl.meta.style = BlockStyle::None;
            Ok((decl, start_idx + 1))
        }
        Some(after_open) => {
            let trimmed = after_open.trim();
            if let Some(inside) = trimmed.strip_suffix('}') {
                let inside_trimmed = inside.trim();
                if inside_trimmed.is_empty() {
                    decl.meta.style = BlockStyle::SingleLineEmpty;
                } else {
                    for seg in inside_trimmed.split(';') {
                        let seg_trimmed = seg.trim();
                        if !seg_trimmed.is_empty() {
                            parse_config_entry(seg_trimmed, line_no, &mut decl)?;
                        }
                    }
                    decl.meta.style = BlockStyle::SingleLineInline;
                }
                return Ok((decl, start_idx + 1));
            }
            if !trimmed.is_empty() {
                return Err(parse_err(
                    line_no,
                    "unexpected trailing tokens after `{` on config block",
                ));
            }

            parse_multiline_config_block(lines, start_idx, start_byte, indent, first_raw, decl)
        }
    }
}

fn parse_multiline_config_block(
    lines: &[(usize, usize, &str)],
    start_idx: usize,
    start_byte: usize,
    indent: &str,
    first_raw: &str,
    mut decl: ConfigDecl,
) -> Result<(ConfigDecl, usize), ModelError> {
    let line_no = start_idx + 1;
    let mut block_lines = Vec::new();
    let mut raw = String::from(first_raw);
    let mut child_indent = format!("{indent}    ");
    let mut cur = start_idx + 1;

    while cur < lines.len() {
        let cur_line_no = cur + 1;
        let (b_start, b_end, b_raw) = lines[cur];
        raw.push_str(b_raw);
        let (b_no_eol, b_eol) = split_eol(b_raw);
        let (b_indent, b_rest) = split_leading_ws(b_no_eol);
        let b_trimmed = b_rest.trim();

        if let Some(trivia) = parse_block_trivia(b_raw, b_start, b_end, b_trimmed) {
            block_lines.push(trivia);
            cur += 1;
            continue;
        }

        let (b_code_part, b_comment_suffix) = split_inline_comment(b_rest);
        let b_code = b_code_part.trim();
        if b_code == "}" {
            decl.raw = raw;
            decl.span = RawSpan {
                start: start_byte,
                end: b_end,
            };
            decl.meta.style = BlockStyle::MultiLine;
            decl.meta.lines = block_lines;
            decl.meta.close_raw = b_raw.to_string();
            decl.meta.close_eol = b_eol.to_string();
            decl.meta.child_indent = child_indent;
            return Ok((decl, cur + 1));
        }

        if !b_indent.is_empty() {
            child_indent = b_indent.to_string();
        }
        let entry_key = parse_config_entry(b_code, cur_line_no, &mut decl)?;
        block_lines.push(BlockLine::Entry {
            key: entry_key,
            raw: b_raw.to_string(),
            indent: b_indent.to_string(),
            comment_suffix: b_comment_suffix.to_string(),
            eol: b_eol.to_string(),
        });
        cur += 1;
    }

    Err(parse_err(
        line_no,
        format!("unterminated block for config `{}`", decl.id),
    ))
}

fn parse_config_entry(
    stmt: &str,
    line_no: usize,
    decl: &mut ConfigDecl,
) -> Result<String, ModelError> {
    let (kw, rest) = split_first_token(stmt);
    if kw == "param" {
        let (name, expr_text) = parse_param_assignment(rest, line_no)?;
        if decl
            .param_overrides
            .insert(name.clone(), expr_text)
            .is_some()
        {
            return Err(parse_err(
                line_no,
                format!("duplicate param override `{name}` in config `{}`", decl.id),
            ));
        }
        return Ok(format!("param:{name}"));
    }
    if let Some(param_name) = kw.strip_prefix("param.") {
        let rest_trimmed = rest.trim();
        let Some(expr_part) = rest_trimmed.strip_prefix('=') else {
            return Err(parse_err(line_no, "expected `param.<name> = <expr>`"));
        };
        let (name, expr_text) =
            parse_param_assignment(&format!("{param_name} = {expr_part}"), line_no)?;
        if decl
            .param_overrides
            .insert(name.clone(), expr_text)
            .is_some()
        {
            return Err(parse_err(
                line_no,
                format!("duplicate param override `{name}` in config `{}`", decl.id),
            ));
        }
        return Ok(format!("param:{name}"));
    }
    if kw == "suppress" {
        let trimmed = rest.trim();
        let (fid, val) = if let Some((id_part, bool_part)) = trimmed.split_once('=') {
            let fid = id_part
                .trim()
                .parse::<u64>()
                .map(FeatureId)
                .map_err(|_| parse_err(line_no, "invalid feature id in `suppress`"))?;
            let b = bool_part
                .trim()
                .parse::<bool>()
                .map_err(|_| parse_err(line_no, "invalid boolean in `suppress`"))?;
            (fid, b)
        } else {
            let fid = trimmed
                .parse::<u64>()
                .map(FeatureId)
                .map_err(|_| parse_err(line_no, "invalid feature id in `suppress`"))?;
            (fid, true)
        };
        if decl.suppress_overrides.insert(fid, val).is_some() {
            return Err(parse_err(
                line_no,
                format!(
                    "duplicate suppress override `{fid}` in config `{}`",
                    decl.id
                ),
            ));
        }
        return Ok(format!("suppress:{fid}"));
    }
    if kw == "unsuppress" {
        let fid = rest
            .trim()
            .parse::<u64>()
            .map(FeatureId)
            .map_err(|_| parse_err(line_no, "invalid feature id in `unsuppress`"))?;
        if decl.suppress_overrides.insert(fid, false).is_some() {
            return Err(parse_err(
                line_no,
                format!(
                    "duplicate suppress override `{fid}` in config `{}`",
                    decl.id
                ),
            ));
        }
        return Ok(format!("suppress:{fid}"));
    }

    let Some((lhs, rhs)) = stmt.split_once('=') else {
        return Err(parse_err(line_no, format!("invalid config entry `{stmt}`")));
    };
    let key = lhs.trim();
    let val = rhs.trim();
    match key {
        "material" => {
            let parsed = parse_string_or_bare(val, line_no)?;
            decl.material = Some(parsed);
            Ok("material".to_string())
        }
        "part_number" => {
            let parsed = parse_string_or_bare(val, line_no)?;
            decl.part_number = Some(parsed);
            Ok("part_number".to_string())
        }
        "bom_excluded" => {
            let b = val
                .parse::<bool>()
                .map_err(|_| parse_err(line_no, "expected boolean for `bom_excluded`"))?;
            decl.bom_excluded = b;
            Ok("bom_excluded".to_string())
        }
        "fea_defeature_min_radius_mm" => {
            let r = val.parse::<f64>().map_err(|_| {
                parse_err(line_no, "expected number for `fea_defeature_min_radius_mm`")
            })?;
            if !r.is_finite() || r < 0.0 {
                return Err(parse_err(
                    line_no,
                    "`fea_defeature_min_radius_mm` must be finite and non-negative",
                ));
            }
            decl.fea_defeature_min_radius_mm = Some(r);
            Ok("fea_defeature_min_radius_mm".to_string())
        }
        _ => Err(parse_err(
            line_no,
            format!("unknown config property `{key}`"),
        )),
    }
}

fn parse_string_or_bare(val: &str, line_no: usize) -> Result<String, ModelError> {
    if val.starts_with('"') {
        let (s, trailing) = parse_quoted_string(val).map_err(|msg| parse_err(line_no, msg))?;
        if !trailing.trim().is_empty() {
            return Err(parse_err(
                line_no,
                "unexpected trailing tokens after string",
            ));
        }
        Ok(s)
    } else if val.is_empty() {
        Err(parse_err(line_no, "empty config string property"))
    } else {
        Ok(val.to_string())
    }
}

struct ParsedKvBlock {
    entries: BTreeMap<String, String>,
    raw: String,
    span: RawSpan,
    meta: BlockMeta,
    next_idx: usize,
}

fn parse_optional_kv_block(
    lines: &[(usize, usize, &str)],
    start_idx: usize,
    indent: &str,
    comment_suffix: &str,
    eol: &str,
    brace_tail: Option<&str>,
    label: &str,
) -> Result<ParsedKvBlock, ModelError> {
    let line_no = start_idx + 1;
    let (start_byte, first_end, first_raw) = lines[start_idx];
    let mut entries = BTreeMap::new();

    match brace_tail {
        None => Ok(ParsedKvBlock {
            entries,
            raw: first_raw.to_string(),
            span: RawSpan {
                start: start_byte,
                end: first_end,
            },
            meta: BlockMeta {
                style: BlockStyle::None,
                indent: indent.to_string(),
                open_comment_suffix: comment_suffix.to_string(),
                open_eol: eol.to_string(),
                lines: Vec::new(),
                close_raw: String::new(),
                close_eol: String::new(),
                child_indent: format!("{indent}    "),
            },
            next_idx: start_idx + 1,
        }),
        Some(after_open) => {
            let inner_trimmed = after_open.trim();
            if let Some(inside) = inner_trimmed.strip_suffix('}') {
                let inside_trimmed = inside.trim();
                let style = if inside_trimmed.is_empty() {
                    BlockStyle::SingleLineEmpty
                } else {
                    insert_kv_entries(inside_trimmed, line_no, label, &mut entries)?;
                    BlockStyle::SingleLineInline
                };
                return Ok(ParsedKvBlock {
                    entries,
                    raw: first_raw.to_string(),
                    span: RawSpan {
                        start: start_byte,
                        end: first_end,
                    },
                    meta: BlockMeta {
                        style,
                        indent: indent.to_string(),
                        open_comment_suffix: comment_suffix.to_string(),
                        open_eol: eol.to_string(),
                        lines: Vec::new(),
                        close_raw: String::new(),
                        close_eol: String::new(),
                        child_indent: format!("{indent}    "),
                    },
                    next_idx: start_idx + 1,
                });
            }
            if !inner_trimmed.is_empty() {
                return Err(parse_err(
                    line_no,
                    format!(
                        "unexpected trailing text `{inner_trimmed}` after `{{` in {label} block; close with `}}` on this line or place entries on following lines"
                    ),
                ));
            }

            let mut block_lines = Vec::new();
            let mut raw = String::from(first_raw);
            let mut child_indent = format!("{indent}    ");
            let mut cur = start_idx + 1;

            while cur < lines.len() {
                let cur_line_no = cur + 1;
                let (b_start, b_end, b_raw) = lines[cur];
                raw.push_str(b_raw);
                let (b_no_eol, b_eol) = split_eol(b_raw);
                let (b_indent, b_rest) = split_leading_ws(b_no_eol);
                let b_trimmed = b_rest.trim();

                if let Some(trivia) = parse_block_trivia(b_raw, b_start, b_end, b_trimmed) {
                    block_lines.push(trivia);
                    cur += 1;
                    continue;
                }

                let (b_code_part, b_comment_suffix) = split_inline_comment(b_rest);
                let b_code = b_code_part.trim();
                if b_code == "}" {
                    return Ok(ParsedKvBlock {
                        entries,
                        raw,
                        span: RawSpan {
                            start: start_byte,
                            end: b_end,
                        },
                        meta: BlockMeta {
                            style: BlockStyle::MultiLine,
                            indent: indent.to_string(),
                            open_comment_suffix: comment_suffix.to_string(),
                            open_eol: eol.to_string(),
                            lines: block_lines,
                            close_raw: b_raw.to_string(),
                            close_eol: b_eol.to_string(),
                            child_indent,
                        },
                        next_idx: cur + 1,
                    });
                }

                if !b_indent.is_empty() {
                    child_indent = b_indent.to_string();
                }
                let parsed_pairs = insert_kv_entries(b_code, cur_line_no, label, &mut entries)?;
                push_parsed_block_lines(
                    &mut block_lines,
                    &parsed_pairs,
                    b_raw,
                    b_indent,
                    b_comment_suffix,
                    b_eol,
                );
                cur += 1;
            }

            Err(parse_err(
                line_no,
                format!("unterminated block for {label}; missing closing `}}`"),
            ))
        }
    }
}

/// Splits `segment` into top-level `key = value` entries delimited by `;`, or by `,`
/// when followed by another `key = ...` assignment (or trailing comma), outside
/// `(...)`, `[...]`, `{...}`, and double-quoted strings.
fn split_kv_entries(segment: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth_paren = 0usize;
    let mut depth_bracket = 0usize;
    let mut depth_brace = 0usize;
    let mut in_quotes = false;
    let mut escaped = false;
    let mut start = 0usize;

    for (idx, ch) in segment.char_indices() {
        if in_quotes {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_quotes = false;
            }
            continue;
        }
        match ch {
            '"' => in_quotes = true,
            '(' => depth_paren += 1,
            ')' => depth_paren = depth_paren.saturating_sub(1),
            '[' => depth_bracket += 1,
            ']' => depth_bracket = depth_bracket.saturating_sub(1),
            '{' => depth_brace += 1,
            '}' => depth_brace = depth_brace.saturating_sub(1),
            ';' if depth_paren == 0 && depth_bracket == 0 && depth_brace == 0 => {
                let entry = segment[start..idx].trim();
                if !entry.is_empty() {
                    out.push(entry);
                }
                start = idx + ch.len_utf8();
            }
            ',' if depth_paren == 0 && depth_bracket == 0 && depth_brace == 0 => {
                let rest = &segment[idx + ch.len_utf8()..];
                if rest.trim().is_empty() || starts_with_kv_assignment(rest) {
                    let entry = segment[start..idx].trim();
                    if !entry.is_empty() {
                        out.push(entry);
                    }
                    start = idx + ch.len_utf8();
                }
            }
            _ => {}
        }
    }
    let tail = segment[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

fn starts_with_kv_assignment(rest: &str) -> bool {
    let trimmed = rest.trim_start();
    let Some(first) = trimmed.chars().next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    let after_ident = trimmed.trim_start_matches(|c: char| c.is_ascii_alphanumeric() || c == '_');
    let after_ws = after_ident.trim_start();
    after_ws.starts_with('=') && !after_ws.starts_with("==")
}

fn insert_kv_entries<'a>(
    segment: &'a str,
    line_no: usize,
    label: &str,
    map: &mut BTreeMap<String, String>,
) -> Result<Vec<(&'a str, &'a str)>, ModelError> {
    let mut pairs = Vec::new();
    for seg in split_kv_entries(segment) {
        let Some((k, v)) = seg.split_once('=') else {
            return Err(parse_err(
                line_no,
                format!(
                    "expected `key = value` in {label} (got `{seg}`; separate multiple entries with newlines, `;`, or `,`)"
                ),
            ));
        };
        let key = k.trim();
        let val = v.trim();
        if key.is_empty() {
            return Err(parse_err(
                line_no,
                format!("empty parameter key before `= {val}` in {label}; expected `key = value`"),
            ));
        }
        if val.is_empty() {
            return Err(parse_err(
                line_no,
                format!("missing value for key `{key}` in {label}; expected `{key} = <value>`"),
            ));
        }
        if map.insert(key.to_string(), val.to_string()).is_some() {
            return Err(parse_err(
                line_no,
                format!("duplicate key `{key}` in {label}"),
            ));
        }
        pairs.push((key, val));
    }
    Ok(pairs)
}

fn push_parsed_block_lines(
    block_lines: &mut Vec<BlockLine>,
    pairs: &[(&str, &str)],
    b_raw: &str,
    b_indent: &str,
    b_comment_suffix: &str,
    b_eol: &str,
) {
    if pairs.len() == 1 {
        block_lines.push(BlockLine::Entry {
            key: pairs[0].0.to_string(),
            raw: b_raw.to_string(),
            indent: b_indent.to_string(),
            comment_suffix: b_comment_suffix.to_string(),
            eol: b_eol.to_string(),
        });
        return;
    }
    for (idx, (key, val)) in pairs.iter().enumerate() {
        let suffix = if idx + 1 == pairs.len() {
            b_comment_suffix
        } else {
            ""
        };
        let eol = if b_eol.is_empty() { "\n" } else { b_eol };
        block_lines.push(BlockLine::Entry {
            key: (*key).to_string(),
            raw: format!("{b_indent}{key} = {val}{suffix}{eol}"),
            indent: b_indent.to_string(),
            comment_suffix: suffix.to_string(),
            eol: eol.to_string(),
        });
    }
}

pub(super) fn parse_component_decl(
    lines: &[(usize, usize, &str)],
    start_idx: usize,
    indent: &str,
    code: &str,
    comment_suffix: &str,
    eol: &str,
) -> Result<(ComponentDecl, usize), ModelError> {
    let line_no = start_idx + 1;
    let (_, rest) = split_first_token(code);
    let (id_str, rest) = split_first_token(rest.trim());
    let id = id_str
        .parse::<u64>()
        .map_err(|_| parse_err(line_no, "invalid `component` id"))?;
    let (name, after_name) =
        parse_quoted_string(rest.trim()).map_err(|msg| parse_err(line_no, msg))?;

    let (modifiers_str, brace_tail) = split_block_open(after_name);
    let mut grounded = false;
    let mut parent = None;
    let mut mod_rest = modifiers_str;
    while !mod_rest.is_empty() {
        let (tok, next_rest) = split_first_token(mod_rest);
        if tok == "grounded" {
            if grounded {
                return Err(parse_err(line_no, "duplicate `grounded` modifier"));
            }
            grounded = true;
        } else if let Some(pid_str) = tok.strip_prefix("parent=") {
            if parent.is_some() {
                return Err(parse_err(line_no, "duplicate `parent=` modifier"));
            }
            let pid = pid_str
                .parse::<u64>()
                .map_err(|_| parse_err(line_no, format!("invalid `parent=` id `{pid_str}`")))?;
            parent = Some(pid);
        } else {
            return Err(parse_err(
                line_no,
                format!("unknown component modifier `{tok}`"),
            ));
        }
        mod_rest = next_rest.trim();
    }

    let label = format!("component `{id}`");
    let block = parse_optional_kv_block(
        lines,
        start_idx,
        indent,
        comment_suffix,
        eol,
        brace_tail,
        &label,
    )?;
    Ok((
        ComponentDecl {
            id,
            name,
            grounded,
            parent,
            properties: block.entries,
            raw: block.raw,
            span: block.span,
            meta: block.meta,
        },
        block.next_idx,
    ))
}

pub(super) fn parse_mate_decl(
    lines: &[(usize, usize, &str)],
    start_idx: usize,
    indent: &str,
    code: &str,
    comment_suffix: &str,
    eol: &str,
) -> Result<(MateDecl, usize), ModelError> {
    let line_no = start_idx + 1;
    let (_, rest) = split_first_token(code);
    let (id_str, rest) = split_first_token(rest.trim());
    let id = id_str
        .parse::<u64>()
        .map_err(|_| parse_err(line_no, "invalid `mate` id"))?;
    let (kind_str, rest) = split_first_token(rest.trim());
    if kind_str.is_empty() {
        return Err(parse_err(line_no, "missing `mate` kind"));
    }
    let kind = kind_str.to_string();
    let (name, after_name) =
        parse_quoted_string(rest.trim()).map_err(|msg| parse_err(line_no, msg))?;

    let (modifiers_str, brace_tail) = split_block_open(after_name);
    let mut suppressed = false;
    let mut mod_rest = modifiers_str;
    while !mod_rest.is_empty() {
        let (tok, next_rest) = split_first_token(mod_rest);
        if tok == "suppressed" {
            if suppressed {
                return Err(parse_err(line_no, "duplicate `suppressed` modifier"));
            }
            suppressed = true;
        } else {
            return Err(parse_err(line_no, format!("unknown mate modifier `{tok}`")));
        }
        mod_rest = next_rest.trim();
    }

    let label = format!("mate `{id}`");
    let block = parse_optional_kv_block(
        lines,
        start_idx,
        indent,
        comment_suffix,
        eol,
        brace_tail,
        &label,
    )?;
    Ok((
        MateDecl {
            id,
            kind,
            name,
            suppressed,
            params: block.entries,
            raw: block.raw,
            span: block.span,
            meta: block.meta,
        },
        block.next_idx,
    ))
}

pub(super) fn parse_model_state_decl(
    lines: &[(usize, usize, &str)],
    start_idx: usize,
    indent: &str,
    code: &str,
    comment_suffix: &str,
    eol: &str,
) -> Result<(ModelStateDecl, usize), ModelError> {
    let line_no = start_idx + 1;
    let (_, rest) = split_first_token(code);
    let (id_str, rest) = split_first_token(rest.trim());
    let id = id_str
        .parse::<u64>()
        .map_err(|_| parse_err(line_no, "invalid `model_state` id"))?;
    let (name, after_name) =
        parse_quoted_string(rest.trim()).map_err(|msg| parse_err(line_no, msg))?;

    let (before_brace, brace_tail) = split_block_open(after_name);
    if !before_brace.is_empty() {
        return Err(parse_err(
            line_no,
            format!("unexpected tokens before `{{` in model_state `{id}`: `{before_brace}`"),
        ));
    }

    let label = format!("model_state `{id}`");
    let block = parse_optional_kv_block(
        lines,
        start_idx,
        indent,
        comment_suffix,
        eol,
        brace_tail,
        &label,
    )?;
    Ok((
        ModelStateDecl {
            id,
            name,
            overrides: block.entries,
            raw: block.raw,
            span: block.span,
            meta: block.meta,
        },
        block.next_idx,
    ))
}

pub(super) fn parse_external_link_decl(
    lines: &[(usize, usize, &str)],
    start_idx: usize,
    indent: &str,
    code: &str,
    comment_suffix: &str,
    eol: &str,
) -> Result<(ExternalLinkDecl, usize), ModelError> {
    let line_no = start_idx + 1;
    let (_, rest) = split_first_token(code);
    let (id_str, rest) = split_first_token(rest.trim());
    let id = id_str
        .parse::<u64>()
        .map_err(|_| parse_err(line_no, "invalid `external_link` id"))?;
    let (format_str, rest) = split_first_token(rest.trim());
    if format_str.is_empty() {
        return Err(parse_err(line_no, "missing `external_link` format"));
    }
    let format = format_str.to_string();
    let (name, after_name) =
        parse_quoted_string(rest.trim()).map_err(|msg| parse_err(line_no, msg))?;
    let (path, after_path) =
        parse_quoted_string(after_name.trim()).map_err(|msg| parse_err(line_no, msg))?;

    let (modifiers_str, brace_tail) = split_block_open(after_path);
    let mut content_blake3: Option<String> = None;
    let mut mod_rest = modifiers_str;
    while !mod_rest.is_empty() {
        let (tok, next_rest) = split_first_token(mod_rest);
        if let Some(hex) = tok.strip_prefix("blake3=") {
            if content_blake3.is_some() {
                return Err(parse_err(line_no, "duplicate `blake3=` modifier"));
            }
            if hex.is_empty() {
                return Err(parse_err(line_no, "empty `blake3=` digest"));
            }
            content_blake3 = Some(hex.to_string());
        } else {
            return Err(parse_err(
                line_no,
                format!("unknown external_link modifier `{tok}`"),
            ));
        }
        mod_rest = next_rest.trim();
    }

    let label = format!("external_link `{id}`");
    let block = parse_optional_kv_block(
        lines,
        start_idx,
        indent,
        comment_suffix,
        eol,
        brace_tail,
        &label,
    )?;
    Ok((
        ExternalLinkDecl {
            id,
            name,
            path,
            format,
            content_blake3,
            params: block.entries,
            raw: block.raw,
            span: block.span,
            meta: block.meta,
        },
        block.next_idx,
    ))
}
