//! Pure-Rust `.calibr` CST Language Server Protocol (LSP) engine providing live diagnostics,
//! formula hover evaluation, auto-completion, and document outline symbols.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::AiError;
use calibr_features::{FeatureError, parse_feature_op};
use calibr_model::{
    CstDocument, Dimension, Expr, FamilyTable, FeatureDag, FeatureDecl, FeatureId, HeaderDirective,
    ModelError, ParamDecl, ParameterTable, Quantity, RawSpan, Unit, is_valid_param_name, to_unit,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const KEYWORDS: &[&str] = &[
    "active_config",
    "body",
    "calibr",
    "config",
    "feature",
    "lifecycle",
    "param",
    "rollback",
    "suppressed",
    "units",
];

const FEATURE_KINDS: &[&str] = &[
    "boolean",
    "box",
    "chamfer",
    "circular_pattern",
    "cut",
    "cylinder",
    "datum_axis",
    "datum_plane",
    "datum_point",
    "delete_face",
    "draft",
    "extrude",
    "extrude_rect",
    "fillet",
    "helix_thread",
    "hole",
    "linear_pattern",
    "mirror",
    "move_face",
    "nurbs_loft",
    "nurbs_sweep",
    "offset_face",
    "offset_solid",
    "revolve",
    "rib",
    "sheet_base_flange",
    "sheet_edge_flange",
    "sheet_hem",
    "sheet_jog",
    "shell",
    "sketch",
    "variable_fillet",
];

fn is_recognized_feature_kind(kind: &str) -> bool {
    let lower = kind.trim().to_ascii_lowercase();
    FEATURE_KINDS.binary_search(&lower.as_str()).is_ok()
}

/// Zero-based LSP document cursor position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LspPosition {
    /// Zero-based line index.
    pub line: u32,
    /// Zero-based character offset within the line.
    pub character: u32,
}

/// Zero-based LSP source text range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LspRange {
    /// Inclusive start position.
    pub start: LspPosition,
    /// Exclusive end position.
    pub end: LspPosition,
}

/// LSP diagnostic entry emitted for syntax, semantic, cyclic, dimensional, or feature errors.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspDiagnostic {
    /// Zero-based LSP range spanning the offending construct.
    pub range: LspRange,
    /// Exact 1-based line number of the diagnostic.
    pub line_1based: u32,
    /// LSP DiagnosticSeverity (`1` = Error, `2` = Warning, `3` = Info, `4` = Hint).
    pub severity: u32,
    /// Machine-readable error classification (`CstParse`, `DimensionMismatch`, `ParameterCycle`, etc.).
    pub code: String,
    /// Diagnostic producer name (`calibr-lsp`).
    pub source: String,
    /// Human-readable error explanation.
    pub message: String,
}

/// LSP completion suggestion item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspCompletion {
    /// Completion text inserted by the editor.
    pub label: String,
    /// LSP CompletionItemKind (`3` = FeatureKind, `6` = Parameter, `14` = Keyword).
    pub kind: u32,
    /// Optional detail string (such as raw parameter expression or category).
    pub detail: Option<String>,
}

/// LSP document outline symbol item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspSymbol {
    /// Display symbol name.
    pub name: String,
    /// Optional secondary detail string.
    pub detail: Option<String>,
    /// LSP SymbolKind (`2` = Config, `5` = Body, `12` = Feature, `13` = Parameter).
    pub kind: u32,
    /// Full symbol range.
    pub range: LspRange,
    /// Selection range targeting the symbol header.
    #[serde(rename = "selectionRange")]
    pub selection_range: LspRange,
}

/// Stateful pure-Rust `.calibr` CST Language Server managing open documents in a deterministic [`BTreeMap`].
#[derive(Debug, Clone, Default)]
pub struct LspServer {
    documents: BTreeMap<String, String>,
    shutdown_requested: bool,
}

impl LspServer {
    /// Creates an empty [`LspServer`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns all currently open document texts keyed deterministically by URI.
    pub fn documents(&self) -> &BTreeMap<String, String> {
        &self.documents
    }

    /// Returns `true` after an LSP `shutdown` request has been processed.
    pub fn is_shutdown_requested(&self) -> bool {
        self.shutdown_requested
    }

    /// Processes a raw LSP JSON-RPC 2.0 message, returning an optional serialized response or
    /// `textDocument/publishDiagnostics` notification.
    pub fn handle_message(&mut self, request_json: &str) -> Option<String> {
        let msg: Value = match serde_json::from_str(request_json) {
            Ok(v) => v,
            Err(err) => {
                return Some(encode_json(&jsonrpc_error(
                    Value::Null,
                    -32700,
                    &format!("parse error: {err}"),
                )));
            }
        };

        let Some(obj) = msg.as_object() else {
            return Some(encode_json(&jsonrpc_error(
                Value::Null,
                -32600,
                "invalid LSP request: expected JSON object",
            )));
        };

        let id = obj.get("id").cloned();
        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            return id.map(|req_id| {
                encode_json(&jsonrpc_error(
                    req_id,
                    -32600,
                    "invalid LSP request: missing string `method`",
                ))
            });
        };
        let params = obj.get("params").cloned().unwrap_or(Value::Null);

        match method {
            "initialize" => id.map(|req_id| {
                encode_json(&jsonrpc_result(
                    req_id,
                    json!({
                        "capabilities": {
                            "textDocumentSync": 1,
                            "completionProvider": {
                                "triggerCharacters": ["=", " "]
                            },
                            "hoverProvider": true,
                            "documentSymbolProvider": true
                        },
                        "serverInfo": {
                            "name": "calibr-lsp",
                            "version": env!("CARGO_PKG_VERSION")
                        }
                    }),
                ))
            }),
            "initialized" | "exit" => None,
            "shutdown" => {
                self.shutdown_requested = true;
                id.map(|req_id| encode_json(&jsonrpc_result(req_id, Value::Null)))
            }
            "textDocument/didOpen" => self.handle_did_open(&params),
            "textDocument/didChange" => self.handle_did_change(&params),
            "textDocument/didClose" => {
                if let Some(uri) = params
                    .get("textDocument")
                    .and_then(|td| td.get("uri"))
                    .and_then(Value::as_str)
                {
                    self.documents.remove(uri);
                }
                None
            }
            "textDocument/completion" => {
                let req_id = id?;
                Some(encode_json(&self.handle_completion(req_id, &params)))
            }
            "textDocument/hover" => {
                let req_id = id?;
                Some(encode_json(&self.handle_hover(req_id, &params)))
            }
            "textDocument/documentSymbol" => {
                let req_id = id?;
                Some(encode_json(&self.handle_document_symbol(req_id, &params)))
            }
            other => id.map(|req_id| {
                encode_json(&jsonrpc_error(
                    req_id,
                    -32601,
                    &format!("method not found: {other}"),
                ))
            }),
        }
    }

    fn handle_did_open(&mut self, params: &Value) -> Option<String> {
        let td = params.get("textDocument")?;
        let uri = td.get("uri").and_then(Value::as_str)?.to_string();
        let text = td.get("text").and_then(Value::as_str)?.to_string();
        let diags = diagnose_document(&text);
        self.documents.insert(uri.clone(), text);
        Some(encode_json(&publish_diagnostics_notification(&uri, &diags)))
    }

    fn handle_did_change(&mut self, params: &Value) -> Option<String> {
        let uri = params
            .get("textDocument")
            .and_then(|td| td.get("uri"))
            .and_then(Value::as_str)?
            .to_string();
        let changes = params.get("contentChanges").and_then(Value::as_array)?;
        let text_entry = self.documents.entry(uri.clone()).or_default();
        if apply_content_changes(text_entry, changes).is_err() {
            return None;
        }
        let diags = diagnose_document(text_entry);
        Some(encode_json(&publish_diagnostics_notification(&uri, &diags)))
    }

    fn handle_completion(&self, id: Value, params: &Value) -> Value {
        let Some((uri, pos)) = extract_text_doc_pos(params) else {
            return jsonrpc_error(id, -32602, "invalid completion params");
        };
        let src = self.documents.get(uri).map_or("", String::as_str);
        let items = complete_at(src, pos.line, pos.character);
        jsonrpc_result(
            id,
            json!({
                "isIncomplete": false,
                "items": items
            }),
        )
    }

    fn handle_hover(&self, id: Value, params: &Value) -> Value {
        let Some((uri, pos)) = extract_text_doc_pos(params) else {
            return jsonrpc_error(id, -32602, "invalid hover params");
        };
        let src = self.documents.get(uri).map_or("", String::as_str);
        let result = hover_at(src, pos.line, pos.character).map_or(Value::Null, |text| {
            json!({
                "contents": {
                    "kind": "markdown",
                    "value": text
                }
            })
        });
        jsonrpc_result(id, result)
    }

    fn handle_document_symbol(&self, id: Value, params: &Value) -> Value {
        let Some(uri) = params
            .get("textDocument")
            .and_then(|td| td.get("uri"))
            .and_then(Value::as_str)
        else {
            return jsonrpc_error(id, -32602, "invalid documentSymbol params");
        };
        let src = self.documents.get(uri).map_or("", String::as_str);
        let symbols = document_symbols(src);
        jsonrpc_result(id, json!(symbols))
    }
}

/// Validates a `.calibr` CST document source string and returns all syntax, parameter,
/// cyclic, dimensional, and feature diagnostics with exact 1-based line numbers.
pub fn diagnose_document(src: &str) -> Vec<LspDiagnostic> {
    let mut diags = Vec::new();
    let doc = match CstDocument::parse(src) {
        Ok(d) => d,
        Err(err) => {
            diags.push(diagnostic_from_parse_error(src, &err));
            return diags;
        }
    };

    let (valid_table, errored_params) = diagnose_parameters(src, &doc, &mut diags);

    if errored_params.is_empty()
        && let Ok(table) = FamilyTable::from_document(&doc)
    {
        for cfg in doc.configs() {
            if let Err(err) = table.resolve(&doc, Some(cfg.id)) {
                let (line_1based, range) = span_to_line_and_range(src, cfg.span);
                diags.push(make_diag(
                    range,
                    line_1based,
                    model_error_code(&err),
                    err.to_string(),
                ));
            }
        }
    }

    diagnose_dag(src, &doc, &mut diags);
    diagnose_features(src, &doc, &valid_table, &errored_params, &mut diags);

    diags.sort_by(|a, b| {
        a.line_1based
            .cmp(&b.line_1based)
            .then_with(|| a.code.cmp(&b.code))
            .then_with(|| a.message.cmp(&b.message))
    });
    diags
}

/// Computes deterministic completion items (`keywords`, `feature kinds`, and `declared parameters`)
/// matching the identifier prefix ending at 0-based `(line, col)` in `src`.
pub fn complete_at(src: &str, line: u32, col: u32) -> Vec<LspCompletion> {
    let prefix = ident_prefix_at(src, line, col).to_ascii_lowercase();
    let mut seen: BTreeSet<(u32, String)> = BTreeSet::new();
    let mut out = Vec::new();

    for (name, expr) in collect_declared_param_exprs(src) {
        if name.to_ascii_lowercase().starts_with(&prefix) && seen.insert((6, name.clone())) {
            out.push(LspCompletion {
                label: name,
                kind: 6,
                detail: Some(format!("param = {expr}")),
            });
        }
    }

    for &kw in KEYWORDS {
        if kw.starts_with(&prefix) && seen.insert((14, kw.to_string())) {
            out.push(LspCompletion {
                label: kw.to_string(),
                kind: 14,
                detail: Some("keyword".to_string()),
            });
        }
    }

    for &fk in FEATURE_KINDS {
        if fk.starts_with(&prefix) && seen.insert((3, fk.to_string())) {
            out.push(LspCompletion {
                label: fk.to_string(),
                kind: 3,
                detail: Some("feature kind".to_string()),
            });
        }
    }

    out
}

/// Evaluates the parameter identifier under 0-based `(line, col)` in `src` and formats its
/// live quantity in canonical display units (`mm` / `deg` / `kg`).
pub fn hover_at(src: &str, line: u32, col: u32) -> Option<String> {
    let ident = ident_at(src, line, col)?;
    let (table, _) = resolve_best_effort_params(src);
    let qty = table.get(&ident)?;
    let raw_expr = table.raw_exprs().get(&ident).map_or("", String::as_str);
    format_quantity_hover(&ident, qty, raw_expr)
}

/// Extracts top-level parameter, body, feature, and configuration outline symbols from `src`.
pub fn document_symbols(src: &str) -> Vec<LspSymbol> {
    let Ok(doc) = CstDocument::parse(src) else {
        return Vec::new();
    };
    let mut symbols = Vec::new();

    for p in doc.params() {
        let range = span_to_line_and_range(src, p.span).1;
        symbols.push(LspSymbol {
            name: p.name.clone(),
            detail: Some(p.expr.clone()),
            kind: 13,
            range,
            selection_range: range,
        });
    }
    for b in doc.bodies() {
        let range = span_to_line_and_range(src, b.span).1;
        symbols.push(LspSymbol {
            name: format!("body {} {}", b.id, b.name),
            detail: Some(b.name.clone()),
            kind: 5,
            range,
            selection_range: range,
        });
    }
    for f in doc.features() {
        let range = span_to_line_and_range(src, f.span).1;
        let sel = line_1based_to_range(src, range.start.line + 1);
        symbols.push(LspSymbol {
            name: format!("feature {} {} {}", f.id, f.kind, f.name),
            detail: Some(f.kind.clone()),
            kind: 12,
            range,
            selection_range: sel,
        });
    }
    for c in doc.configs() {
        let range = span_to_line_and_range(src, c.span).1;
        let sel = line_1based_to_range(src, range.start.line + 1);
        symbols.push(LspSymbol {
            name: format!("config {} {}", c.id, c.name),
            detail: Some(c.name.clone()),
            kind: 2,
            range,
            selection_range: sel,
        });
    }

    symbols.sort_by_key(|s| (s.range.start.line, s.range.start.character));
    symbols
}

fn diagnostic_from_parse_error(src: &str, err: &ModelError) -> LspDiagnostic {
    match err {
        ModelError::CstParse { line, message } => {
            let line_1based = u32::try_from((*line).max(1)).unwrap_or(1);
            make_diag(
                line_1based_to_range(src, line_1based),
                line_1based,
                "CstParse",
                message.clone(),
            )
        }
        ModelError::ExprSyntax { expr, .. } => {
            let line_1based = find_param_expr_line(src, expr).unwrap_or(1);
            make_diag(
                line_1based_to_range(src, line_1based),
                line_1based,
                "ExprSyntax",
                err.to_string(),
            )
        }
        other => make_diag(
            line_1based_to_range(src, 1),
            1,
            model_error_code(other),
            other.to_string(),
        ),
    }
}

fn diagnose_parameters(
    src: &str,
    doc: &CstDocument,
    diags: &mut Vec<LspDiagnostic>,
) -> (ParameterTable, BTreeSet<String>) {
    let decls: BTreeMap<String, &ParamDecl> = doc
        .params()
        .into_iter()
        .map(|p| (p.name.clone(), p))
        .collect();
    let mut errored_params = BTreeSet::new();
    let mut parsed_exprs: BTreeMap<String, Expr> = BTreeMap::new();
    let mut deps_map: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    for (name, decl) in &decls {
        let expr = match Expr::parse(&decl.expr) {
            Ok(e) => e,
            Err(err) => {
                let (line_1based, range) = span_to_line_and_range(src, decl.span);
                diags.push(make_diag(
                    range,
                    line_1based,
                    model_error_code(&err),
                    err.to_string(),
                ));
                errored_params.insert(name.clone());
                continue;
            }
        };

        let refs = expr.referenced_params();
        let mut missing_any = false;
        for dep in &refs {
            if !decls.contains_key(dep) {
                let (line_1based, range) = span_to_line_and_range(src, decl.span);
                diags.push(make_diag(
                    range,
                    line_1based,
                    "UnknownParameter",
                    format!("unknown parameter `{dep}` in parameter `{name}`"),
                ));
                missing_any = true;
            }
        }
        if missing_any {
            errored_params.insert(name.clone());
        } else {
            deps_map.insert(name.clone(), refs);
            parsed_exprs.insert(name.clone(), expr);
        }
    }

    let mut rev_deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut in_degree: BTreeMap<String, usize> = BTreeMap::new();
    for name in parsed_exprs.keys() {
        rev_deps.entry(name.clone()).or_default();
    }
    for (name, refs) in &deps_map {
        for dep in refs {
            if let Some(children) = rev_deps.get_mut(dep) {
                children.insert(name.clone());
            }
        }
        in_degree.insert(name.clone(), refs.len());
    }

    let mut ready: BTreeSet<String> = in_degree
        .iter()
        .filter_map(|(k, &deg)| if deg == 0 { Some(k.clone()) } else { None })
        .collect();
    let mut resolved_values: BTreeMap<String, Quantity> = BTreeMap::new();
    let mut valid_raw: BTreeMap<String, String> = BTreeMap::new();
    let mut visited = BTreeSet::new();

    while let Some(name) = ready.pop_first() {
        visited.insert(name.clone());
        if let (Some(expr), Some(decl)) = (parsed_exprs.get(&name), decls.get(&name)) {
            match expr.eval(&resolved_values) {
                Ok(qty) => {
                    resolved_values.insert(name.clone(), qty);
                    valid_raw.insert(name.clone(), decl.expr.clone());
                }
                Err(err) => {
                    let is_cascaded_missing = matches!(
                        &err,
                        ModelError::UnknownParameter(dep) if errored_params.contains(dep)
                    );
                    if !is_cascaded_missing {
                        let (line_1based, range) = span_to_line_and_range(src, decl.span);
                        diags.push(make_diag(
                            range,
                            line_1based,
                            model_error_code(&err),
                            err.to_string(),
                        ));
                    }
                    errored_params.insert(name.clone());
                }
            }
        }

        if let Some(children) = rev_deps.get(&name) {
            for child in children {
                if let Some(deg) = in_degree.get_mut(child) {
                    *deg -= 1;
                    if *deg == 0 {
                        ready.insert(child.clone());
                    }
                }
            }
        }
    }

    if visited.len() < parsed_exprs.len() {
        let cycle_raw: BTreeMap<String, String> = parsed_exprs
            .keys()
            .filter(|k| !visited.contains(*k))
            .filter_map(|k| decls.get(k).map(|d| (k.clone(), d.expr.clone())))
            .collect();
        if let Err(err) = ParameterTable::from_exprs(&cycle_raw) {
            let target_param = match &err {
                ModelError::ParameterCycle(cycle) => cycle.first().cloned(),
                _ => cycle_raw.keys().next().cloned(),
            };
            if let Some(pname) = target_param
                && let Some(decl) = decls.get(&pname)
            {
                let (line_1based, range) = span_to_line_and_range(src, decl.span);
                diags.push(make_diag(
                    range,
                    line_1based,
                    model_error_code(&err),
                    err.to_string(),
                ));
            }
        }
        for k in cycle_raw.keys() {
            errored_params.insert(k.clone());
        }
    }

    let valid_table = ParameterTable::from_exprs(&valid_raw).unwrap_or_default();
    (valid_table, errored_params)
}

fn diagnose_dag(src: &str, doc: &CstDocument, diags: &mut Vec<LspDiagnostic>) {
    let feature_map: BTreeMap<FeatureId, &FeatureDecl> =
        doc.features().into_iter().map(|f| (f.id, f)).collect();

    let dag = match FeatureDag::from_document(doc) {
        Ok(d) => d,
        Err(err) => {
            let span = locate_dag_error_span(doc, &feature_map, &err);
            let (line_1based, range) = span_to_line_and_range(src, span);
            diags.push(make_diag(
                range,
                line_1based,
                model_error_code(&err),
                err.to_string(),
            ));
            return;
        }
    };

    if let Err(err) = dag.evaluation_plan() {
        let span = locate_dag_error_span(doc, &feature_map, &err);
        let (line_1based, range) = span_to_line_and_range(src, span);
        diags.push(make_diag(
            range,
            line_1based,
            model_error_code(&err),
            err.to_string(),
        ));
    }
}

fn diagnose_features(
    src: &str,
    doc: &CstDocument,
    valid_table: &ParameterTable,
    errored_params: &BTreeSet<String>,
    diags: &mut Vec<LspDiagnostic>,
) {
    for decl in doc.features() {
        if let Err(err) = parse_feature_op(decl, valid_table) {
            if let FeatureError::Model(ModelError::UnknownParameter(pname)) = &err
                && errored_params.contains(pname)
            {
                continue;
            }
            if matches!(&err, FeatureError::UnsupportedFeature(_))
                && is_recognized_feature_kind(&decl.kind)
            {
                continue;
            }
            let (line_1based, range) = span_for_feature_error(src, decl, &err);
            diags.push(make_diag(
                range,
                line_1based,
                feature_error_code(&err),
                err.to_string(),
            ));
        }
    }
}

fn locate_dag_error_span(
    doc: &CstDocument,
    feature_map: &BTreeMap<FeatureId, &FeatureDecl>,
    err: &ModelError,
) -> RawSpan {
    match err {
        ModelError::DependencyCycle(cycle) => cycle
            .first()
            .and_then(|fid| feature_map.get(fid))
            .map_or_else(RawSpan::default, |f| f.span),
        ModelError::InactiveDependency { feature, .. }
        | ModelError::FeatureHasActiveDependents { feature, .. }
        | ModelError::SuppressedDependency { feature, .. } => feature_map
            .get(feature)
            .map_or_else(RawSpan::default, |f| f.span),
        ModelError::UnknownFeature(fid) => doc
            .features()
            .into_iter()
            .find(|f| f.deps.contains(fid))
            .map_or_else(RawSpan::default, |f| f.span),
        ModelError::UnknownBody(bid) => doc
            .features()
            .into_iter()
            .find(|f| f.body == Some(*bid))
            .map_or_else(RawSpan::default, |f| f.span),
        ModelError::InvalidRollbackCursor(_) => doc
            .items()
            .iter()
            .find_map(|item| match item {
                calibr_model::CstItem::Header(h)
                    if matches!(h.directive, HeaderDirective::Rollback(_)) =>
                {
                    Some(h.span)
                }
                _ => None,
            })
            .unwrap_or_default(),
        _ => RawSpan::default(),
    }
}

fn span_for_feature_error(src: &str, decl: &FeatureDecl, err: &FeatureError) -> (u32, LspRange) {
    let (base_line, base_range) = span_to_line_and_range(src, decl.span);
    if let FeatureError::Model(ModelError::UnknownParameter(pname)) = err {
        let start = decl.span.start.min(src.len());
        let end = decl.span.end.min(src.len());
        if let Some(sub) = src.get(start..end) {
            for (rel_idx, line_str) in sub.lines().enumerate() {
                if line_str.contains(pname) {
                    let line_1based = base_line + (rel_idx as u32);
                    return (line_1based, line_1based_to_range(src, line_1based));
                }
            }
        }
    }
    (base_line, base_range)
}

fn resolve_best_effort_params(src: &str) -> (ParameterTable, BTreeSet<String>) {
    if let Ok(doc) = CstDocument::parse(src) {
        if let Ok(table) = FamilyTable::from_document(&doc)
            && let Ok(resolved) = table.resolve(&doc, None)
        {
            return (resolved.parameters, BTreeSet::new());
        }
        let mut dummy = Vec::new();
        return diagnose_parameters(src, &doc, &mut dummy);
    }

    let raw = collect_declared_param_exprs(src);
    let mut valid_raw = BTreeMap::new();
    for (k, v) in &raw {
        if Expr::parse(v).is_ok() {
            valid_raw.insert(k.clone(), v.clone());
        }
    }
    if let Ok(table) = ParameterTable::from_exprs(&valid_raw) {
        return (table, BTreeSet::new());
    }
    (ParameterTable::default(), BTreeSet::new())
}

fn collect_declared_param_exprs(src: &str) -> BTreeMap<String, String> {
    if let Ok(doc) = CstDocument::parse(src) {
        return doc
            .params()
            .into_iter()
            .map(|p| (p.name.clone(), p.expr.clone()))
            .collect();
    }

    let mut out = BTreeMap::new();
    for raw_line in src.lines() {
        let code = raw_line.split('#').next().unwrap_or("").trim();
        if let Some(rest) = code.strip_prefix("param")
            && rest.starts_with(char::is_whitespace)
            && let Some((lhs, rhs)) = rest.split_once('=')
        {
            let name = lhs.trim();
            if is_valid_param_name(name) {
                out.insert(name.to_string(), rhs.trim().to_string());
            }
        }
    }
    out
}

fn format_quantity_hover(ident: &str, qty: Quantity, raw_expr: &str) -> Option<String> {
    let value_str = if qty.dim == Dimension::LENGTH {
        let mm = to_unit(qty, Unit::Mm).ok()?;
        format!("{} mm", format_clean_float(mm))
    } else if qty.dim == Dimension::ANGLE {
        let deg = to_unit(qty, Unit::Deg).ok()?;
        format!("{} deg", format_clean_float(deg))
    } else if qty.dim == Dimension::MASS {
        let kg = to_unit(qty, Unit::Kg).ok()?;
        format!("{} kg", format_clean_float(kg))
    } else if qty.dim == Dimension::DIMENSIONLESS {
        format_clean_float(qty.value)
    } else {
        format!("{} {}", format_clean_float(qty.value), qty.dim)
    };

    if raw_expr.is_empty() {
        Some(format!("param {ident} = {value_str}"))
    } else {
        Some(format!("param {ident} = {value_str} (`{raw_expr}`)"))
    }
}

fn format_clean_float(v: f64) -> String {
    if !v.is_finite() {
        return format!("{v}");
    }
    let clean = if v.abs() < 1e-12 { 0.0 } else { v };
    let rounded = clean.round();
    if (clean - rounded).abs() <= 1e-11 {
        let out = if rounded == 0.0 { 0.0 } else { rounded };
        return format!("{out}");
    }
    let s = format!("{clean:.9}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

fn ident_at(src: &str, line: u32, col: u32) -> Option<String> {
    let line_str = src.split('\n').nth(line as usize)?.trim_end_matches('\r');
    let chars: Vec<char> = line_str.chars().collect();
    let idx = col as usize;
    if idx >= chars.len() || !is_ident_char(chars[idx]) {
        return None;
    }
    let mut start = idx;
    while start > 0 && is_ident_char(chars[start - 1]) {
        start -= 1;
    }
    let mut end = idx + 1;
    while end < chars.len() && is_ident_char(chars[end]) {
        end += 1;
    }
    let token: String = chars[start..end].iter().collect();
    if token.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        None
    } else {
        Some(token)
    }
}

fn ident_prefix_at(src: &str, line: u32, col: u32) -> String {
    let Some(raw_line) = src.split('\n').nth(line as usize) else {
        return String::new();
    };
    let line_str = raw_line.trim_end_matches('\r');
    let chars: Vec<char> = line_str.chars().collect();
    let end = (col as usize).min(chars.len());
    let mut start = end;
    while start > 0 && is_ident_char(chars[start - 1]) {
        start -= 1;
    }
    chars[start..end].iter().collect()
}

#[inline]
fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn find_param_expr_line(src: &str, expr: &str) -> Option<u32> {
    let needle = expr.trim();
    for (idx, raw) in src.lines().enumerate() {
        let code = raw.split('#').next().unwrap_or("").trim();
        if let Some(rest) = code.strip_prefix("param")
            && rest.starts_with(char::is_whitespace)
            && let Some((_, rhs)) = rest.split_once('=')
            && rhs.trim() == needle
        {
            return Some((idx + 1) as u32);
        }
    }
    None
}

fn span_to_line_and_range(src: &str, span: RawSpan) -> (u32, LspRange) {
    let start = span.start.min(src.len());
    let mut end = span.end.min(src.len());
    while end > start {
        let last_byte = src.as_bytes()[end - 1];
        if last_byte == b'\n' || last_byte == b'\r' {
            end -= 1;
        } else {
            break;
        }
    }
    let (line_1based, start_pos) = byte_offset_to_pos(src, start);
    let (_, end_pos) = byte_offset_to_pos(src, end);
    (
        line_1based,
        LspRange {
            start: start_pos,
            end: end_pos,
        },
    )
}

fn byte_offset_to_pos(src: &str, offset: usize) -> (u32, LspPosition) {
    let mut clamped = offset.min(src.len());
    while clamped > 0 && !src.is_char_boundary(clamped) {
        clamped -= 1;
    }
    let prefix = &src[..clamped];
    let line_0 = prefix.bytes().filter(|&b| b == b'\n').count() as u32;
    let line_start = prefix.rfind('\n').map_or(0, |i| i + 1);
    let character = src[line_start..clamped].chars().count() as u32;
    (
        line_0 + 1,
        LspPosition {
            line: line_0,
            character,
        },
    )
}

fn line_1based_to_range(src: &str, line_1based: u32) -> LspRange {
    let line_0 = line_1based.saturating_sub(1);
    let char_len = src
        .split('\n')
        .nth(line_0 as usize)
        .map_or(0, |l| l.trim_end_matches('\r').chars().count() as u32);
    LspRange {
        start: LspPosition {
            line: line_0,
            character: 0,
        },
        end: LspPosition {
            line: line_0,
            character: char_len,
        },
    }
}

fn apply_content_changes(doc: &mut String, changes: &[Value]) -> Result<(), AiError> {
    for change in changes {
        let Some(new_text) = change.get("text").and_then(Value::as_str) else {
            return Err(AiError::LspProtocol(
                "contentChange missing string `text`".to_string(),
            ));
        };
        if let Some(range_val) = change.get("range")
            && !range_val.is_null()
        {
            let range: LspRange = serde_json::from_value(range_val.clone())
                .map_err(|e| AiError::LspProtocol(format!("invalid LSP change range: {e}")))?;
            let start_off = pos_to_byte_offset(doc, range.start);
            let end_off = pos_to_byte_offset(doc, range.end).max(start_off);
            doc.replace_range(start_off..end_off, new_text);
        } else {
            *doc = new_text.to_string();
        }
    }
    Ok(())
}

fn pos_to_byte_offset(src: &str, pos: LspPosition) -> usize {
    let mut cur_line = 0u32;
    let mut line_start = 0usize;
    for (idx, ch) in src.char_indices() {
        if cur_line == pos.line {
            break;
        }
        if ch == '\n' {
            cur_line += 1;
            line_start = idx + 1;
        }
    }
    if cur_line < pos.line {
        return src.len();
    }
    let rest = &src[line_start..];
    let line_end = rest.find('\n').map_or(src.len(), |rel| line_start + rel);
    let line_slice = &src[line_start..line_end];
    for (chars_seen, (rel_byte, _)) in line_slice.char_indices().enumerate() {
        if chars_seen == pos.character as usize {
            return line_start + rel_byte;
        }
    }
    line_end
}

fn extract_text_doc_pos(params: &Value) -> Option<(&str, LspPosition)> {
    let uri = params
        .get("textDocument")
        .and_then(|td| td.get("uri"))
        .and_then(Value::as_str)?;
    let pos_val = params.get("position")?.clone();
    let pos: LspPosition = serde_json::from_value(pos_val).ok()?;
    Some((uri, pos))
}

fn model_error_code(err: &ModelError) -> &'static str {
    match err {
        ModelError::CstParse { .. } => "CstParse",
        ModelError::ParameterCycle(_) => "ParameterCycle",
        ModelError::DependencyCycle(_) => "DependencyCycle",
        ModelError::DimensionMismatch { .. } => "DimensionMismatch",
        ModelError::UnknownParameter(_) => "UnknownParameter",
        ModelError::UnknownFeature(_) => "UnknownFeature",
        ModelError::UnknownBody(_) => "UnknownBody",
        ModelError::UnknownConfig(_) => "UnknownConfig",
        ModelError::ExprSyntax { .. } => "ExprSyntax",
        ModelError::ExprEval { .. } => "ExprEval",
        ModelError::DivisionByZero => "DivisionByZero",
        ModelError::NonFiniteValue => "NonFiniteValue",
        ModelError::InvalidUnit(_) => "InvalidUnit",
        ModelError::InvalidRollbackCursor(_) => "InvalidRollbackCursor",
        ModelError::InactiveDependency { .. } => "InactiveDependency",
        _ => "ModelError",
    }
}

fn feature_error_code(err: &FeatureError) -> &'static str {
    match err {
        FeatureError::Model(m) => model_error_code(m),
        FeatureError::UnsupportedFeature(_) => "UnsupportedFeature",
        FeatureError::InvalidParameter(_) => "FeatureOpError",
        _ => "FeatureOpError",
    }
}

fn make_diag(range: LspRange, line_1based: u32, code: &str, message: String) -> LspDiagnostic {
    LspDiagnostic {
        range,
        line_1based,
        severity: 1,
        code: code.to_string(),
        source: "calibr-lsp".to_string(),
        message,
    }
}

fn publish_diagnostics_notification(uri: &str, diagnostics: &[LspDiagnostic]) -> Value {
    json!({
        "jsonrpc": "2.0",
        "method": "textDocument/publishDiagnostics",
        "params": {
            "uri": uri,
            "diagnostics": diagnostics
        }
    })
}

fn jsonrpc_result(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn jsonrpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

fn encode_json(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_else(|err| {
        let msg = err.to_string().replace('"', "\\\"");
        format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{{\"code\":-32603,\"message\":\"serialization error: {msg}\"}}}}"
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lsp_diagnoses_cycles_and_cst_parse_lines() -> Result<(), Box<dyn std::error::Error>> {
        let cyc_src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "param a = b + 1 mm\n",
            "param b = a + 1 mm\n",
        );
        let diags = diagnose_document(cyc_src);
        assert!(diags.iter().any(|d| d.code == "ParameterCycle"));

        let dag_cyc = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "feature 1 sketch \"A\" deps=2\n",
            "feature 2 sketch \"B\" deps=1\n",
        );
        let dag_diags = diagnose_document(dag_cyc);
        assert!(dag_diags.iter().any(|d| d.code == "DependencyCycle"));

        let bad_cst = "calibr 1\nunits mm\nlifecycle in_work\nbogus_keyword 123\n";
        let cst_diags = diagnose_document(bad_cst);
        assert_eq!(cst_diags.len(), 1);
        assert_eq!(cst_diags[0].code, "CstParse");
        assert_eq!(cst_diags[0].line_1based, 4);
        Ok(())
    }

    #[test]
    fn lsp_recognizes_extended_cst_feature_keywords() -> Result<(), Box<dyn std::error::Error>> {
        let new_keywords = [
            "shell",
            "offset_solid",
            "variable_fillet",
            "nurbs_sweep",
            "nurbs_loft",
            "datum_plane",
            "datum_axis",
            "datum_point",
            "draft",
            "rib",
            "helix_thread",
            "sheet_base_flange",
            "sheet_edge_flange",
            "sheet_hem",
            "sheet_jog",
        ];

        // Verify FEATURE_KINDS stays sorted for binary_search and all new keywords are present in completions.
        assert!(FEATURE_KINDS.windows(2).all(|w| w[0] < w[1]));
        let all_completions = complete_at("", 0, 0);
        for kw in new_keywords {
            assert!(
                all_completions
                    .iter()
                    .any(|item| item.kind == 3 && item.label == kw),
                "missing completion for feature kind `{kw}`"
            );
        }

        // Verify none of the 15 feature kinds produce UnsupportedFeature diagnostics.
        let mut src = String::from("calibr 1\nunits mm\nlifecycle in_work\nbody 1 \"Part\"\n");
        for (idx, kw) in new_keywords.iter().enumerate() {
            let fid = idx + 1;
            src.push_str(&format!("feature {fid} {kw} \"F{fid}\" body=1\n"));
        }
        let diags = diagnose_document(&src);
        assert!(
            !diags.iter().any(|d| d.code == "UnsupportedFeature"),
            "unexpected UnsupportedFeature diagnostics: {diags:?}"
        );

        // Truly unknown feature kind still emits UnsupportedFeature.
        let unknown_src = "calibr 1\nunits mm\nlifecycle in_work\nbody 1 \"Part\"\nfeature 1 bogus_feature \"Bad\" body=1\n";
        let unknown_diags = diagnose_document(unknown_src);
        assert!(unknown_diags.iter().any(|d| d.code == "UnsupportedFeature"));
        Ok(())
    }
}
