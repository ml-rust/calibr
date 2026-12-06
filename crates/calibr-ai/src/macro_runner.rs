//! Pure-Rust sandboxed deterministic parametric macro/script runner producing atomic CST patches.
//!
//! Macro scripts execute strictly in memory with a hard step budget ([`MAX_MACRO_STEPS`]) and
//! zero filesystem or network side effects. Export commands are recorded as declarative intents
//! inside [`MacroExecutionReport::export_requests`].

use std::collections::BTreeMap;

use calibr_model::{CstDocument, CstPatch, FeatureDecl, FeatureId, PatchOp, is_valid_param_name};
use serde::{Deserialize, Serialize};

use crate::error::AiError;

/// Maximum number of macro execution steps permitted per invocation to prevent DoS loops.
pub const MAX_MACRO_STEPS: usize = 4096;

/// Parsed deterministic macro script AST.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MacroProgram {
    /// Ordered top-level macro statements.
    pub steps: Vec<MacroStep>,
}

/// Single deterministic statement inside a [`MacroProgram`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MacroStep {
    /// Sets or updates a parametric model expression (`set param <name> = <expr>`).
    SetParam {
        /// Target parameter name.
        name: String,
        /// Parametric expression string (may reference loop variables).
        expr: String,
    },
    /// Appends a new feature node (`add feature <kind> <name> { key = value ... }`).
    AddFeature {
        /// Feature kind keyword (e.g., `extrude`, `hole`, `fillet`).
        kind: String,
        /// Feature name template (supports `${var}` and `{var}` substitution).
        name: String,
        /// Feature property bindings in deterministic key order.
        params: BTreeMap<String, String>,
    },
    /// Suppresses an existing feature by numeric identifier (`suppress <id>`).
    Suppress {
        /// Feature ID expression or integer literal.
        id_expr: String,
    },
    /// Unsuppresses an existing feature by numeric identifier (`unsuppress <id>`).
    Unsuppress {
        /// Feature ID expression or integer literal.
        id_expr: String,
    },
    /// Bounded deterministic integer loop (`for <var> in <start>..<end> { ... }`).
    ForLoop {
        /// Loop induction variable name.
        var: String,
        /// Inclusive start expression.
        start_expr: String,
        /// Exclusive end expression.
        end_expr: String,
        /// Loop body statements.
        body: Vec<MacroStep>,
    },
    /// Deterministic conditional branch (`if <cond> { ... } [else { ... }]`).
    IfBranch {
        /// Boolean condition expression.
        condition: String,
        /// Statements executed when `condition` evaluates to `true`.
        then_body: Vec<MacroStep>,
        /// Statements executed when `condition` evaluates to `false`.
        else_body: Vec<MacroStep>,
    },
    /// Declarative export intent (`export <format> <path>`), never executed inside the sandbox.
    Export {
        /// Target export format keyword (e.g., `step`, `glb`, `stl`).
        format: String,
        /// Requested output path template.
        path: String,
    },
}

/// Declarative export intent recorded during sandboxed macro execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MacroExportRequest {
    /// Export format keyword.
    pub format: String,
    /// Resolved output path string (no I/O performed by the runner).
    pub path: String,
}

/// Result of executing a deterministic macro script against a [`CstDocument`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MacroExecutionReport {
    /// Total number of macro steps executed (bounded by [`MAX_MACRO_STEPS`]).
    pub steps_executed: usize,
    /// Validated atomic CST patch ready to apply to the document.
    pub patch: CstPatch,
    /// Exact inverse patch restoring the prior CST document state.
    pub inverse_patch: CstPatch,
    /// Feature identifiers allocated by `add feature` commands in execution order.
    pub generated_features: Vec<FeatureId>,
    /// Declarative `export` commands recorded during execution (zero filesystem I/O).
    pub export_requests: Vec<MacroExportRequest>,
    /// Final deterministic scalar variable environment at script completion.
    pub variables: BTreeMap<String, f64>,
}

/// Parses a deterministic macro script string into a [`MacroProgram`].
pub fn parse_macro_script(script: &str) -> Result<MacroProgram, AiError> {
    let lines: Vec<(usize, &str)> = script
        .lines()
        .enumerate()
        .map(|(i, l)| (i + 1, strip_comment(l).trim()))
        .collect();
    let mut cursor = 0usize;
    let steps = parse_block(&lines, &mut cursor, false)?;
    Ok(MacroProgram { steps })
}

/// Parses and executes `script` inside a pure-Rust sandbox against `doc`, validating the
/// resulting atomic [`CstPatch`] on a staged clone without mutating `doc` or performing I/O.
pub fn run_macro_script(doc: &CstDocument, script: &str) -> Result<MacroExecutionReport, AiError> {
    let program = parse_macro_script(script)?;
    execute_macro_program(doc, &program)
}

/// Executes a pre-parsed [`MacroProgram`] inside the deterministic sandbox against `doc`.
pub fn execute_macro_program(
    doc: &CstDocument,
    program: &MacroProgram,
) -> Result<MacroExecutionReport, AiError> {
    let mut env: BTreeMap<String, f64> = BTreeMap::new();
    // Seed numeric literal parameters from the document when parseable as f64.
    for p in doc.params() {
        if let Ok(v) = p.expr.trim().parse::<f64>()
            && v.is_finite()
        {
            env.insert(p.name.clone(), v);
        }
    }

    let next_fid = doc
        .features()
        .iter()
        .map(|f| f.id.0)
        .max()
        .unwrap_or(0)
        .saturating_add(1);

    let mut ctx = ExecContext {
        steps_executed: 0,
        next_feature_id: next_fid,
        ops: Vec::new(),
        generated_features: Vec::new(),
        export_requests: Vec::new(),
        env,
    };

    ctx.exec_steps(&program.steps)?;

    let patch = CstPatch::new(ctx.ops);
    // Atomically validate the full patch on a staged clone of `doc`.
    let mut staged = doc.clone();
    let inverse_patch = staged.apply_patch(&patch)?;

    Ok(MacroExecutionReport {
        steps_executed: ctx.steps_executed,
        patch,
        inverse_patch,
        generated_features: ctx.generated_features,
        export_requests: ctx.export_requests,
        variables: ctx.env,
    })
}

struct ExecContext {
    steps_executed: usize,
    next_feature_id: u64,
    ops: Vec<PatchOp>,
    generated_features: Vec<FeatureId>,
    export_requests: Vec<MacroExportRequest>,
    env: BTreeMap<String, f64>,
}

impl ExecContext {
    fn bump_step(&mut self) -> Result<(), AiError> {
        self.steps_executed = self.steps_executed.saturating_add(1);
        if self.steps_executed > MAX_MACRO_STEPS {
            return Err(AiError::InvalidInput(format!(
                "macro execution exceeded step budget ({MAX_MACRO_STEPS})"
            )));
        }
        Ok(())
    }

    fn exec_steps(&mut self, steps: &[MacroStep]) -> Result<(), AiError> {
        for step in steps {
            self.bump_step()?;
            match step {
                MacroStep::SetParam { name, expr } => {
                    let resolved_name = interpolate_template(name, &self.env);
                    if !is_valid_param_name(&resolved_name) {
                        return Err(AiError::InvalidInput(format!(
                            "invalid macro parameter name '{resolved_name}'"
                        )));
                    }
                    let substituted = interpolate_template(expr, &self.env);
                    let final_expr = if let Ok(val) = eval_arith(&substituted, &self.env) {
                        self.env.insert(resolved_name.clone(), val);
                        format_number(val)
                    } else {
                        substituted
                    };
                    self.ops.push(PatchOp::UpsertParam {
                        name: resolved_name,
                        expr: final_expr,
                    });
                }
                MacroStep::AddFeature { kind, name, params } => {
                    let resolved_name = interpolate_template(name, &self.env);
                    if resolved_name.trim().is_empty() {
                        return Err(AiError::InvalidInput(
                            "macro add feature resolved to an empty name".to_string(),
                        ));
                    }
                    let mut resolved_params = BTreeMap::new();
                    for (k, v) in params {
                        let sub = interpolate_template(v, &self.env);
                        let val_str = if let Ok(num) = eval_arith(&sub, &self.env) {
                            format_number(num)
                        } else {
                            sub
                        };
                        resolved_params.insert(k.clone(), val_str);
                    }
                    let fid = FeatureId(self.next_feature_id);
                    self.next_feature_id = self.next_feature_id.saturating_add(1);
                    let decl = FeatureDecl::new(fid, kind.clone(), resolved_name)
                        .with_params(resolved_params);
                    self.generated_features.push(fid);
                    self.ops.push(PatchOp::InsertFeature {
                        before: None,
                        feature: Box::new(decl),
                    });
                }
                MacroStep::Suppress { id_expr } => {
                    let fid = self.eval_feature_id(id_expr)?;
                    self.ops.push(PatchOp::SetFeatureSuppressed {
                        feature_id: fid,
                        suppressed: true,
                    });
                }
                MacroStep::Unsuppress { id_expr } => {
                    let fid = self.eval_feature_id(id_expr)?;
                    self.ops.push(PatchOp::SetFeatureSuppressed {
                        feature_id: fid,
                        suppressed: false,
                    });
                }
                MacroStep::ForLoop {
                    var,
                    start_expr,
                    end_expr,
                    body,
                } => {
                    let start = eval_int(start_expr, &self.env)?;
                    let end = eval_int(end_expr, &self.env)?;
                    let prev = self.env.get(var).copied();
                    let mut i = start;
                    while i < end {
                        self.bump_step()?;
                        self.env.insert(var.clone(), i as f64);
                        self.exec_steps(body)?;
                        i = i.saturating_add(1);
                    }
                    match prev {
                        Some(v) => {
                            self.env.insert(var.clone(), v);
                        }
                        None => {
                            self.env.remove(var);
                        }
                    }
                }
                MacroStep::IfBranch {
                    condition,
                    then_body,
                    else_body,
                } => {
                    if eval_condition(condition, &self.env)? {
                        self.exec_steps(then_body)?;
                    } else if !else_body.is_empty() {
                        self.exec_steps(else_body)?;
                    }
                }
                MacroStep::Export { format, path } => {
                    let fmt_str = interpolate_template(format, &self.env);
                    let path_str = interpolate_template(path, &self.env);
                    if fmt_str.trim().is_empty() || path_str.trim().is_empty() {
                        return Err(AiError::InvalidInput(
                            "macro export requires non-empty format and path".to_string(),
                        ));
                    }
                    if path_str.contains('\0') || path_str.contains("..") {
                        return Err(AiError::InvalidInput(format!(
                            "macro export path '{path_str}' rejected by sandbox"
                        )));
                    }
                    self.export_requests.push(MacroExportRequest {
                        format: fmt_str,
                        path: path_str,
                    });
                }
            }
        }
        Ok(())
    }

    fn eval_feature_id(&self, id_expr: &str) -> Result<FeatureId, AiError> {
        let substituted = interpolate_template(id_expr, &self.env);
        let raw = eval_int(&substituted, &self.env)?;
        if raw <= 0 {
            return Err(AiError::InvalidInput(format!(
                "feature id must be positive, got {raw}"
            )));
        }
        Ok(FeatureId(raw as u64))
    }
}

fn strip_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            in_quotes = !in_quotes;
        } else if !in_quotes {
            if b == b'#' {
                return &line[..i];
            }
            if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
                return &line[..i];
            }
        }
        i += 1;
    }
    line
}

fn parse_block(
    lines: &[(usize, &str)],
    cursor: &mut usize,
    expect_closing_brace: bool,
) -> Result<Vec<MacroStep>, AiError> {
    let mut steps = Vec::new();
    while *cursor < lines.len() {
        let (line_no, raw) = lines[*cursor];
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            *cursor += 1;
            continue;
        }
        if trimmed == "}" {
            if expect_closing_brace {
                *cursor += 1;
                return Ok(steps);
            }
            return Err(AiError::InvalidInput(format!(
                "line {line_no}: unexpected closing '}}'"
            )));
        }
        if trimmed == "} else {" {
            if expect_closing_brace {
                return Ok(steps);
            }
            return Err(AiError::InvalidInput(format!(
                "line {line_no}: unexpected '}} else {{' outside 'if' block"
            )));
        }

        if let Some(rest) = trimmed.strip_prefix("set param ") {
            let (name, expr) = rest.split_once('=').ok_or_else(|| {
                AiError::InvalidInput(format!(
                    "line {line_no}: expected 'set param <name> = <expr>'"
                ))
            })?;
            let name = name.trim();
            let expr = expr.trim();
            if name.is_empty() || expr.is_empty() {
                return Err(AiError::InvalidInput(format!(
                    "line {line_no}: empty parameter name or expression"
                )));
            }
            steps.push(MacroStep::SetParam {
                name: name.to_string(),
                expr: expr.to_string(),
            });
            *cursor += 1;
        } else if let Some(rest) = trimmed.strip_prefix("add feature ") {
            let step = parse_add_feature(lines, cursor, line_no, rest)?;
            steps.push(step);
        } else if let Some(rest) = trimmed.strip_prefix("suppress ") {
            let id_expr = rest.trim();
            if id_expr.is_empty() {
                return Err(AiError::InvalidInput(format!(
                    "line {line_no}: expected feature id after 'suppress'"
                )));
            }
            steps.push(MacroStep::Suppress {
                id_expr: id_expr.to_string(),
            });
            *cursor += 1;
        } else if let Some(rest) = trimmed.strip_prefix("unsuppress ") {
            let id_expr = rest.trim();
            if id_expr.is_empty() {
                return Err(AiError::InvalidInput(format!(
                    "line {line_no}: expected feature id after 'unsuppress'"
                )));
            }
            steps.push(MacroStep::Unsuppress {
                id_expr: id_expr.to_string(),
            });
            *cursor += 1;
        } else if let Some(rest) = trimmed.strip_prefix("for ") {
            let step = parse_for_loop(lines, cursor, line_no, rest)?;
            steps.push(step);
        } else if let Some(rest) = trimmed.strip_prefix("if ") {
            let step = parse_if_branch(lines, cursor, line_no, rest)?;
            steps.push(step);
        } else if let Some(rest) = trimmed.strip_prefix("export ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() != 2 {
                return Err(AiError::InvalidInput(format!(
                    "line {line_no}: expected 'export <format> <path>'"
                )));
            }
            steps.push(MacroStep::Export {
                format: unquote(parts[0]),
                path: unquote(parts[1]),
            });
            *cursor += 1;
        } else {
            return Err(AiError::InvalidInput(format!(
                "line {line_no}: unrecognized macro statement '{trimmed}'"
            )));
        }
    }

    if expect_closing_brace {
        return Err(AiError::InvalidInput(
            "unexpected end of macro script: missing closing '}'".to_string(),
        ));
    }
    Ok(steps)
}

fn find_unquoted_char(s: &str, target: char) -> Option<usize> {
    let mut in_quotes = false;
    for (idx, ch) in s.char_indices() {
        if ch == '"' {
            in_quotes = !in_quotes;
        } else if !in_quotes && ch == target {
            return Some(idx);
        }
    }
    None
}

fn parse_add_feature(
    lines: &[(usize, &str)],
    cursor: &mut usize,
    line_no: usize,
    rest: &str,
) -> Result<MacroStep, AiError> {
    let (header, inline_block) = if let Some(brace_pos) = find_unquoted_char(rest, '{') {
        (&rest[..brace_pos], Some(&rest[brace_pos + 1..]))
    } else {
        (rest, None)
    };
    let header_trimmed = header.trim();
    let (kind, name_raw) = header_trimmed
        .split_once(char::is_whitespace)
        .ok_or_else(|| {
            AiError::InvalidInput(format!(
                "line {line_no}: expected 'add feature <kind> <name> {{ ... }}'"
            ))
        })?;
    let kind = kind.trim().to_string();
    let name = unquote(name_raw.trim());
    if kind.is_empty() || name.is_empty() {
        return Err(AiError::InvalidInput(format!(
            "line {line_no}: feature kind and name must be non-empty"
        )));
    }

    let mut params = BTreeMap::new();
    *cursor += 1;

    if let Some(after_open) = inline_block {
        let after_trim = after_open.trim();
        if let Some(inside) = after_trim.strip_suffix('}') {
            parse_inline_kv_list(inside, line_no, &mut params)?;
            return Ok(MacroStep::AddFeature { kind, name, params });
        }
        if !after_trim.is_empty() {
            parse_inline_kv_list(after_trim, line_no, &mut params)?;
        }
        while *cursor < lines.len() {
            let (lno, line) = lines[*cursor];
            let t = line.trim();
            if t.is_empty() {
                *cursor += 1;
                continue;
            }
            if t == "}" {
                *cursor += 1;
                return Ok(MacroStep::AddFeature { kind, name, params });
            }
            parse_inline_kv_list(t, lno, &mut params)?;
            *cursor += 1;
        }
        return Err(AiError::InvalidInput(format!(
            "line {line_no}: unclosed feature block '{{'"
        )));
    }

    Ok(MacroStep::AddFeature { kind, name, params })
}

fn parse_inline_kv_list(
    text: &str,
    line_no: usize,
    params: &mut BTreeMap<String, String>,
) -> Result<(), AiError> {
    for part in text.split(',') {
        let item = part.trim();
        if item.is_empty() {
            continue;
        }
        let (k, v) = item.split_once('=').ok_or_else(|| {
            AiError::InvalidInput(format!(
                "line {line_no}: expected 'key = value' inside feature block, got '{item}'"
            ))
        })?;
        let key = k.trim();
        let val = unquote(v.trim());
        if key.is_empty() || val.is_empty() {
            return Err(AiError::InvalidInput(format!(
                "line {line_no}: empty key or value in feature block"
            )));
        }
        params.insert(key.to_string(), val);
    }
    Ok(())
}

fn parse_for_loop(
    lines: &[(usize, &str)],
    cursor: &mut usize,
    line_no: usize,
    rest: &str,
) -> Result<MacroStep, AiError> {
    let header = rest.strip_suffix('{').ok_or_else(|| {
        AiError::InvalidInput(format!("line {line_no}: 'for' header must end with '{{'"))
    })?;
    let (var_part, range_part) = header.split_once(" in ").ok_or_else(|| {
        AiError::InvalidInput(format!(
            "line {line_no}: expected 'for <var> in <start>..<end> {{'"
        ))
    })?;
    let var = var_part.trim();
    if !is_valid_param_name(var) {
        return Err(AiError::InvalidInput(format!(
            "line {line_no}: invalid loop variable '{var}'"
        )));
    }
    let (start_s, end_s) = range_part.split_once("..").ok_or_else(|| {
        AiError::InvalidInput(format!(
            "line {line_no}: expected '<start>..<end>' range in 'for' loop"
        ))
    })?;
    let start_expr = start_s.trim().to_string();
    let end_expr = end_s.trim().to_string();
    if start_expr.is_empty() || end_expr.is_empty() {
        return Err(AiError::InvalidInput(format!(
            "line {line_no}: empty range bound in 'for' loop"
        )));
    }
    *cursor += 1;
    let body = parse_block(lines, cursor, true)?;
    Ok(MacroStep::ForLoop {
        var: var.to_string(),
        start_expr,
        end_expr,
        body,
    })
}

fn parse_if_branch(
    lines: &[(usize, &str)],
    cursor: &mut usize,
    line_no: usize,
    rest: &str,
) -> Result<MacroStep, AiError> {
    let cond = rest
        .strip_suffix('{')
        .ok_or_else(|| {
            AiError::InvalidInput(format!("line {line_no}: 'if' condition must end with '{{'"))
        })?
        .trim();
    if cond.is_empty() {
        return Err(AiError::InvalidInput(format!(
            "line {line_no}: empty 'if' condition"
        )));
    }
    *cursor += 1;
    let then_body = parse_block(lines, cursor, true)?;
    let mut else_body = Vec::new();
    if let Some(&(_, next_line)) = lines.get(*cursor) {
        let t = next_line.trim();
        if t == "else {" || t == "} else {" {
            *cursor += 1;
            else_body = parse_block(lines, cursor, true)?;
        }
    }
    Ok(MacroStep::IfBranch {
        condition: cond.to_string(),
        then_body,
        else_body,
    })
}

fn unquote(s: &str) -> String {
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}

fn format_number(v: f64) -> String {
    if (v - v.round()).abs() < 1e-12 && v.abs() < 1e15 {
        format!("{}", v.round() as i64)
    } else {
        format!("{v}")
    }
}

fn interpolate_template(template: &str, env: &BTreeMap<String, f64>) -> String {
    let mut out = template.to_string();
    for (k, &v) in env {
        let val_str = format_number(v);
        out = out.replace(&format!("${{{k}}}"), &val_str);
        out = out.replace(&format!("{{{k}}}"), &val_str);
    }
    out
}

fn eval_int(expr: &str, env: &BTreeMap<String, f64>) -> Result<i64, AiError> {
    let v = eval_arith(expr, env)?;
    if !v.is_finite() || (v - v.round()).abs() > 1e-9 {
        return Err(AiError::InvalidInput(format!(
            "expected integer expression, got {v} for '{expr}'"
        )));
    }
    Ok(v.round() as i64)
}

fn eval_condition(cond: &str, env: &BTreeMap<String, f64>) -> Result<bool, AiError> {
    let trimmed = cond.trim();
    if let Some((lhs, rhs)) = split_top_level(trimmed, "||") {
        return Ok(eval_condition(lhs, env)? || eval_condition(rhs, env)?);
    }
    if let Some((lhs, rhs)) = split_top_level(trimmed, "&&") {
        return Ok(eval_condition(lhs, env)? && eval_condition(rhs, env)?);
    }
    if let Some(inner) = trimmed.strip_prefix('!') {
        return Ok(!eval_condition(inner, env)?);
    }
    if trimmed == "true" {
        return Ok(true);
    }
    if trimmed == "false" {
        return Ok(false);
    }

    for op in ["==", "!=", "<=", ">=", "<", ">"] {
        if let Some((lhs, rhs)) = split_top_level(trimmed, op) {
            let a = eval_arith(lhs, env)?;
            let b = eval_arith(rhs, env)?;
            let res = match op {
                "==" => (a - b).abs() < 1e-9,
                "!=" => (a - b).abs() >= 1e-9,
                "<=" => a <= b + 1e-9,
                ">=" => a + 1e-9 >= b,
                "<" => a < b,
                ">" => a > b,
                _ => false,
            };
            return Ok(res);
        }
    }

    Err(AiError::InvalidInput(format!(
        "invalid macro boolean condition '{trimmed}'"
    )))
}

fn split_top_level<'a>(s: &'a str, op: &str) -> Option<(&'a str, &'a str)> {
    let bytes = s.as_bytes();
    let op_bytes = op.as_bytes();
    let mut depth = 0usize;
    let mut i = 0usize;
    while i + op_bytes.len() <= bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if depth == 0 && &bytes[i..i + op_bytes.len()] == op_bytes {
            // Avoid matching `<` inside `<=` or `>` inside `>=`.
            if (op == "<" || op == ">") && bytes.get(i + 1) == Some(&b'=') {
                i += 2;
                continue;
            }
            return Some((&s[..i], &s[i + op_bytes.len()..]));
        }
        i += 1;
    }
    None
}

fn eval_arith(expr: &str, env: &BTreeMap<String, f64>) -> Result<f64, AiError> {
    let tokens = tokenize_arith(expr)?;
    let mut pos = 0usize;
    let val = parse_add_sub(&tokens, &mut pos, env)?;
    if pos != tokens.len() {
        return Err(AiError::InvalidInput(format!(
            "unexpected trailing token in expression '{expr}'"
        )));
    }
    if !val.is_finite() {
        return Err(AiError::InvalidInput(format!(
            "non-finite result in expression '{expr}'"
        )));
    }
    Ok(val)
}

#[derive(Debug, Clone, PartialEq)]
enum ArithTok {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    LParen,
    RParen,
}

fn tokenize_arith(expr: &str) -> Result<Vec<ArithTok>, AiError> {
    let mut out = Vec::new();
    let chars: Vec<char> = expr.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if ch.is_ascii_digit() || ch == '.' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                i += 1;
            }
            let s: String = chars[start..i].iter().collect();
            let v: f64 = s
                .parse()
                .map_err(|_| AiError::InvalidInput(format!("invalid numeric literal '{s}'")))?;
            out.push(ArithTok::Num(v));
        } else if ch.is_ascii_alphabetic() || ch == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            out.push(ArithTok::Ident(ident));
        } else {
            let tok = match ch {
                '+' => ArithTok::Plus,
                '-' => ArithTok::Minus,
                '*' => ArithTok::Star,
                '/' => ArithTok::Slash,
                '%' => ArithTok::Percent,
                '(' => ArithTok::LParen,
                ')' => ArithTok::RParen,
                other => {
                    return Err(AiError::InvalidInput(format!(
                        "unexpected character '{other}' in macro expression '{expr}'"
                    )));
                }
            };
            out.push(tok);
            i += 1;
        }
    }
    Ok(out)
}

fn parse_add_sub(
    toks: &[ArithTok],
    pos: &mut usize,
    env: &BTreeMap<String, f64>,
) -> Result<f64, AiError> {
    let mut lhs = parse_mul_div(toks, pos, env)?;
    while let Some(tok) = toks.get(*pos) {
        match tok {
            ArithTok::Plus => {
                *pos += 1;
                lhs += parse_mul_div(toks, pos, env)?;
            }
            ArithTok::Minus => {
                *pos += 1;
                lhs -= parse_mul_div(toks, pos, env)?;
            }
            _ => break,
        }
    }
    Ok(lhs)
}

fn parse_mul_div(
    toks: &[ArithTok],
    pos: &mut usize,
    env: &BTreeMap<String, f64>,
) -> Result<f64, AiError> {
    let mut lhs = parse_unary(toks, pos, env)?;
    while let Some(tok) = toks.get(*pos) {
        match tok {
            ArithTok::Star => {
                *pos += 1;
                lhs *= parse_unary(toks, pos, env)?;
            }
            ArithTok::Slash => {
                *pos += 1;
                let rhs = parse_unary(toks, pos, env)?;
                if rhs.abs() <= 1e-15 {
                    return Err(AiError::InvalidInput(
                        "division by zero in macro".to_string(),
                    ));
                }
                lhs /= rhs;
            }
            ArithTok::Percent => {
                *pos += 1;
                let rhs = parse_unary(toks, pos, env)?;
                if rhs.abs() <= 1e-15 {
                    return Err(AiError::InvalidInput("modulo by zero in macro".to_string()));
                }
                lhs %= rhs;
            }
            _ => break,
        }
    }
    Ok(lhs)
}

fn parse_unary(
    toks: &[ArithTok],
    pos: &mut usize,
    env: &BTreeMap<String, f64>,
) -> Result<f64, AiError> {
    match toks.get(*pos) {
        Some(ArithTok::Minus) => {
            *pos += 1;
            Ok(-parse_unary(toks, pos, env)?)
        }
        Some(ArithTok::Plus) => {
            *pos += 1;
            parse_unary(toks, pos, env)
        }
        _ => parse_primary(toks, pos, env),
    }
}

fn parse_primary(
    toks: &[ArithTok],
    pos: &mut usize,
    env: &BTreeMap<String, f64>,
) -> Result<f64, AiError> {
    match toks.get(*pos) {
        Some(ArithTok::Num(v)) => {
            *pos += 1;
            Ok(*v)
        }
        Some(ArithTok::Ident(name)) => {
            *pos += 1;
            env.get(name)
                .copied()
                .ok_or_else(|| AiError::InvalidInput(format!("unknown macro variable '{name}'")))
        }
        Some(ArithTok::LParen) => {
            *pos += 1;
            let v = parse_add_sub(toks, pos, env)?;
            if toks.get(*pos) != Some(&ArithTok::RParen) {
                return Err(AiError::InvalidInput(
                    "missing closing ')' in macro expression".to_string(),
                ));
            }
            *pos += 1;
            Ok(v)
        }
        _ => Err(AiError::InvalidInput(
            "unexpected end of macro expression".to_string(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_doc() -> Result<CstDocument, AiError> {
        let src = "calibr 1\nunits mm\nlifecycle in_work\nparam width = 50\nfeature 1 extrude \"base\" {\n    depth = 10\n}\n";
        Ok(CstDocument::parse(src)?)
    }

    #[test]
    fn loop_generates_four_parametric_features_atomically() -> Result<(), AiError> {
        let mut doc = sample_doc()?;
        let original_text = doc.to_string();
        let script = r#"
            set param pitch = 12
            for i in 0..4 {
                add feature hole "bolt_hole_${i}" {
                    x = i * pitch
                    diameter = 6
                }
            }
        "#;

        let report = run_macro_script(&doc, script)?;
        assert_eq!(report.generated_features.len(), 4);
        assert_eq!(
            report.generated_features,
            vec![FeatureId(2), FeatureId(3), FeatureId(4), FeatureId(5)]
        );
        assert!(report.steps_executed > 0 && report.steps_executed <= MAX_MACRO_STEPS);

        // Apply atomic patch and confirm all 4 holes exist with evaluated positions.
        let inv = doc.apply_patch(&report.patch)?;
        assert_eq!(doc.features().len(), 5);
        assert_eq!(doc.features()[1].name, "bolt_hole_0");
        assert_eq!(doc.features()[4].name, "bolt_hole_3");
        assert_eq!(
            doc.features()[4].params.get("x").map(String::as_str),
            Some("36")
        );

        // Inverse patch restores the exact original document.
        doc.apply_patch(&inv)?;
        assert_eq!(doc.to_string(), original_text);
        Ok(())
    }

    #[test]
    fn conditional_branching_suppress_and_export_record() -> Result<(), AiError> {
        let doc = sample_doc()?;
        let script = r#"
            set param thicken = 1
            if width >= 40 && thicken == 1 {
                set param depth = 25
                suppress 1
                export glb "out/part.glb"
            } else {
                set param depth = 5
            }
            unsuppress 1
        "#;

        let report = run_macro_script(&doc, script)?;
        assert_eq!(report.export_requests.len(), 1);
        assert_eq!(report.export_requests[0].format, "glb");
        assert_eq!(report.export_requests[0].path, "out/part.glb");

        let mut applied = doc.clone();
        applied.apply_patch(&report.patch)?;
        assert!(!applied.features()[0].suppressed);
        let depth_param = applied
            .params()
            .into_iter()
            .find(|p| p.name == "depth")
            .ok_or_else(|| AiError::InvalidInput("missing depth param".to_string()))?;
        assert_eq!(depth_param.expr, "25");
        Ok(())
    }

    #[test]
    fn invalid_syntax_or_unknown_feature_rolls_back_atomically() -> Result<(), AiError> {
        let doc = sample_doc()?;
        let before = doc.to_string();

        // Syntax error mid-script fails cleanly.
        let bad_syntax = "set param a = 10\nbogus_command foo bar\n";
        assert!(run_macro_script(&doc, bad_syntax).is_err());
        assert_eq!(doc.to_string(), before);

        // Valid syntax but invalid feature reference fails atomic staged validation.
        let bad_ref = "set param a = 10\nsuppress 999\n";
        assert!(run_macro_script(&doc, bad_ref).is_err());
        assert_eq!(doc.to_string(), before);
        Ok(())
    }

    #[test]
    fn step_budget_protects_against_dos_loops() -> Result<(), AiError> {
        let doc = sample_doc()?;
        let dos_script = r#"
            for i in 0..10000 {
                set param p = i
            }
        "#;
        let err = run_macro_script(&doc, dos_script);
        assert!(err.is_err());
        if let Err(e) = err {
            assert!(e.to_string().contains("step budget"));
        }
        Ok(())
    }
}
