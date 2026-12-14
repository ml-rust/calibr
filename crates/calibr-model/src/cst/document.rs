//! Document-level CST container, queries, mutations, and Display formatting.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use std::fmt;

use crate::error::ModelError;
use crate::expr::{Expr, ParameterTable};
use crate::ids::{BodyId, ConfigId, ContentHash, FeatureId};
use crate::lifecycle::LifecycleState;
use crate::units::{Unit, parse_unit};

use super::parse::{
    format_quoted_string, parse_component_decl, parse_config_decl, parse_err,
    parse_external_link_decl, parse_feature_decl, parse_mate_decl, parse_model_state_decl,
    parse_param_assignment, parse_quoted_string, split_eol, split_first_token,
    split_inline_comment, split_leading_ws, split_lines_preserving_eol,
};
use super::types::{
    BodyDecl, ComponentDecl, ConfigDecl, CstItem, DocumentHeader, ExternalLinkDecl, FeatureDecl,
    HeaderDirective, HeaderLine, MateDecl, ModelStateDecl, ParamDecl, RawSpan, Trivia, TriviaKind,
    format_deps_list,
};

/// Lossless, Git-diffable Concrete Syntax Tree representing a Calibr part document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CstDocument {
    pub(crate) items: Vec<CstItem>,
    pub(super) header: DocumentHeader,
}

impl CstDocument {
    /// Creates a minimal valid [`CstDocument`] in [`LifecycleState::InWork`] with `units`.
    pub fn new(units: Unit) -> Self {
        let items = vec![
            CstItem::Header(HeaderLine::new(HeaderDirective::Version(1))),
            CstItem::Header(HeaderLine::new(HeaderDirective::Units(units))),
            CstItem::Header(HeaderLine::new(HeaderDirective::Lifecycle(
                LifecycleState::InWork,
            ))),
        ];
        Self {
            items,
            header: DocumentHeader {
                version: 1,
                units,
                lifecycle: LifecycleState::InWork,
                active_config: None,
                rollback: None,
            },
        }
    }

    /// Parses a human-readable Calibr CST document while preserving every source byte losslessly.
    pub fn parse(src: &str) -> Result<Self, ModelError> {
        let lines = split_lines_preserving_eol(src);
        let mut items = Vec::new();

        let mut version: Option<u32> = None;
        let mut units: Option<Unit> = None;
        let mut lifecycle: Option<LifecycleState> = None;
        let mut active_config: Option<ConfigId> = None;
        let mut rollback: Option<FeatureId> = None;

        let mut seen_params = BTreeSet::new();
        let mut seen_bodies = BTreeSet::new();
        let mut seen_features = BTreeSet::new();
        let mut seen_configs = BTreeSet::new();
        let mut seen_components = BTreeSet::new();
        let mut seen_mates = BTreeSet::new();
        let mut seen_model_states = BTreeSet::new();
        let mut seen_external_links = BTreeSet::new();

        let mut idx = 0usize;
        while idx < lines.len() {
            let line_no = idx + 1;
            let (start, end, raw_line) = lines[idx];
            let (no_eol, eol) = split_eol(raw_line);
            let (indent, rest) = split_leading_ws(no_eol);
            let trimmed = rest.trim();

            if trimmed.is_empty() {
                items.push(CstItem::Trivia(Trivia {
                    kind: TriviaKind::Blank,
                    raw: raw_line.to_string(),
                    span: RawSpan { start, end },
                }));
                idx += 1;
                continue;
            }
            if trimmed.starts_with('#') {
                items.push(CstItem::Trivia(Trivia {
                    kind: TriviaKind::Comment,
                    raw: raw_line.to_string(),
                    span: RawSpan { start, end },
                }));
                idx += 1;
                continue;
            }

            let (code_part, comment_suffix) = split_inline_comment(rest);
            let code = code_part.trim();
            let (kw, tail) = split_first_token(code);

            match kw {
                "calibr" => {
                    if version.is_some() {
                        return Err(parse_err(line_no, "duplicate `calibr` version header"));
                    }
                    let ver = tail
                        .trim()
                        .parse::<u32>()
                        .map_err(|_| parse_err(line_no, "invalid `calibr` version integer"))?;
                    if ver != 1 {
                        return Err(parse_err(
                            line_no,
                            format!("unsupported `calibr` version `{ver}` (expected 1)"),
                        ));
                    }
                    version = Some(ver);
                    items.push(CstItem::Header(HeaderLine {
                        directive: HeaderDirective::Version(ver),
                        raw: raw_line.to_string(),
                        span: RawSpan { start, end },
                        indent: indent.to_string(),
                        comment_suffix: comment_suffix.to_string(),
                        eol: eol.to_string(),
                    }));
                    idx += 1;
                }
                "units" => {
                    if units.is_some() {
                        return Err(parse_err(line_no, "duplicate `units` header"));
                    }
                    let u = parse_unit(tail.trim())
                        .map_err(|err| parse_err(line_no, err.to_string()))?;
                    units = Some(u);
                    items.push(CstItem::Header(HeaderLine {
                        directive: HeaderDirective::Units(u),
                        raw: raw_line.to_string(),
                        span: RawSpan { start, end },
                        indent: indent.to_string(),
                        comment_suffix: comment_suffix.to_string(),
                        eol: eol.to_string(),
                    }));
                    idx += 1;
                }
                "lifecycle" => {
                    if lifecycle.is_some() {
                        return Err(parse_err(line_no, "duplicate `lifecycle` header"));
                    }
                    let state = LifecycleState::parse_str(tail.trim())
                        .map_err(|err| parse_err(line_no, err.to_string()))?;
                    lifecycle = Some(state);
                    items.push(CstItem::Header(HeaderLine {
                        directive: HeaderDirective::Lifecycle(state),
                        raw: raw_line.to_string(),
                        span: RawSpan { start, end },
                        indent: indent.to_string(),
                        comment_suffix: comment_suffix.to_string(),
                        eol: eol.to_string(),
                    }));
                    idx += 1;
                }
                "active_config" => {
                    if active_config.is_some() {
                        return Err(parse_err(line_no, "duplicate `active_config` header"));
                    }
                    let cid = tail
                        .trim()
                        .parse::<u64>()
                        .map(ConfigId)
                        .map_err(|_| parse_err(line_no, "invalid `active_config` id"))?;
                    active_config = Some(cid);
                    items.push(CstItem::Header(HeaderLine {
                        directive: HeaderDirective::ActiveConfig(cid),
                        raw: raw_line.to_string(),
                        span: RawSpan { start, end },
                        indent: indent.to_string(),
                        comment_suffix: comment_suffix.to_string(),
                        eol: eol.to_string(),
                    }));
                    idx += 1;
                }
                "rollback" => {
                    if rollback.is_some() {
                        return Err(parse_err(line_no, "duplicate `rollback` header"));
                    }
                    let fid = tail
                        .trim()
                        .parse::<u64>()
                        .map(FeatureId)
                        .map_err(|_| parse_err(line_no, "invalid `rollback` feature id"))?;
                    rollback = Some(fid);
                    items.push(CstItem::Header(HeaderLine {
                        directive: HeaderDirective::Rollback(fid),
                        raw: raw_line.to_string(),
                        span: RawSpan { start, end },
                        indent: indent.to_string(),
                        comment_suffix: comment_suffix.to_string(),
                        eol: eol.to_string(),
                    }));
                    idx += 1;
                }
                "param" => {
                    let (name, expr_text) = parse_param_assignment(tail, line_no)?;
                    if !seen_params.insert(name.clone()) {
                        return Err(parse_err(line_no, format!("duplicate parameter `{name}`")));
                    }
                    items.push(CstItem::Param(ParamDecl {
                        name,
                        expr: expr_text,
                        raw: raw_line.to_string(),
                        span: RawSpan { start, end },
                        indent: indent.to_string(),
                        comment_suffix: comment_suffix.to_string(),
                        eol: eol.to_string(),
                    }));
                    idx += 1;
                }
                "body" => {
                    let (id_str, after_id) = split_first_token(tail.trim());
                    let id = id_str
                        .parse::<u64>()
                        .map(BodyId)
                        .map_err(|_| parse_err(line_no, "invalid `body` id"))?;
                    if !seen_bodies.insert(id) {
                        return Err(parse_err(line_no, format!("duplicate body id `{id}`")));
                    }
                    let (name, trailing) = parse_quoted_string(after_id.trim())
                        .map_err(|msg| parse_err(line_no, msg))?;
                    if !trailing.trim().is_empty() {
                        return Err(parse_err(
                            line_no,
                            format!("unexpected trailing tokens on body `{id}`: `{trailing}`"),
                        ));
                    }
                    items.push(CstItem::Body(BodyDecl {
                        id,
                        name,
                        raw: raw_line.to_string(),
                        span: RawSpan { start, end },
                        indent: indent.to_string(),
                        comment_suffix: comment_suffix.to_string(),
                        eol: eol.to_string(),
                    }));
                    idx += 1;
                }
                "feature" => {
                    let (decl, next_idx) =
                        parse_feature_decl(&lines, idx, indent, code, comment_suffix, eol)?;
                    if !seen_features.insert(decl.id) {
                        return Err(parse_err(
                            line_no,
                            format!("duplicate feature id `{}`", decl.id),
                        ));
                    }
                    items.push(CstItem::Feature(decl));
                    idx = next_idx;
                }
                "config" => {
                    let (decl, next_idx) =
                        parse_config_decl(&lines, idx, indent, code, comment_suffix, eol)?;
                    if !seen_configs.insert(decl.id) {
                        return Err(parse_err(
                            line_no,
                            format!("duplicate config id `{}`", decl.id),
                        ));
                    }
                    items.push(CstItem::Config(decl));
                    idx = next_idx;
                }
                "component" => {
                    let (decl, next_idx) =
                        parse_component_decl(&lines, idx, indent, code, comment_suffix, eol)?;
                    if !seen_components.insert(decl.id) {
                        return Err(parse_err(
                            line_no,
                            format!("duplicate component id `{}`", decl.id),
                        ));
                    }
                    items.push(CstItem::Component(decl));
                    idx = next_idx;
                }
                "mate" => {
                    let (decl, next_idx) =
                        parse_mate_decl(&lines, idx, indent, code, comment_suffix, eol)?;
                    if !seen_mates.insert(decl.id) {
                        return Err(parse_err(
                            line_no,
                            format!("duplicate mate id `{}`", decl.id),
                        ));
                    }
                    items.push(CstItem::Mate(decl));
                    idx = next_idx;
                }
                "model_state" => {
                    let (decl, next_idx) =
                        parse_model_state_decl(&lines, idx, indent, code, comment_suffix, eol)?;
                    if !seen_model_states.insert(decl.id) {
                        return Err(parse_err(
                            line_no,
                            format!("duplicate model_state id `{}`", decl.id),
                        ));
                    }
                    items.push(CstItem::ModelState(decl));
                    idx = next_idx;
                }
                "external_link" => {
                    let (decl, next_idx) =
                        parse_external_link_decl(&lines, idx, indent, code, comment_suffix, eol)?;
                    if !seen_external_links.insert(decl.id) {
                        return Err(parse_err(
                            line_no,
                            format!("duplicate external_link id `{}`", decl.id),
                        ));
                    }
                    items.push(CstItem::ExternalLink(decl));
                    idx = next_idx;
                }
                other => {
                    return Err(parse_err(
                        line_no,
                        format!("unknown top-level directive `{other}`"),
                    ));
                }
            }
        }

        let Some(version) = version else {
            return Err(parse_err(1, "missing required `calibr 1` header"));
        };
        let Some(units) = units else {
            return Err(parse_err(1, "missing required `units` header"));
        };
        let Some(lifecycle) = lifecycle else {
            return Err(parse_err(1, "missing required `lifecycle` header"));
        };

        Ok(Self {
            items,
            header: DocumentHeader {
                version,
                units,
                lifecycle,
                active_config,
                rollback,
            },
        })
    }

    /// Reconstructs the lossless source text byte-for-byte.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        for item in &self.items {
            out.push_str(item.raw_text());
        }
        out
    }

    /// Formats the document into deterministic canonical text (without trivia/comments).
    pub fn to_canonical_text(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("calibr {}\n", self.header.version));
        out.push_str(&format!("units {}\n", self.header.units));
        out.push_str(&format!("lifecycle {}\n", self.header.lifecycle));
        if let Some(cid) = self.header.active_config {
            out.push_str(&format!("active_config {cid}\n"));
        }
        if let Some(fid) = self.header.rollback {
            out.push_str(&format!("rollback {fid}\n"));
        }
        for param in self.params() {
            let formatted =
                Expr::parse(&param.expr).map_or_else(|_| param.expr.clone(), |e| e.to_string());
            out.push_str(&format!("param {} = {}\n", param.name, formatted));
        }
        for body in self.bodies() {
            out.push_str(&format!(
                "body {} {}\n",
                body.id,
                format_quoted_string(&body.name)
            ));
        }
        for feat in self.features() {
            out.push_str(&format!(
                "feature {} {} {}",
                feat.id,
                feat.kind,
                format_quoted_string(&feat.name)
            ));
            if feat.suppressed {
                out.push_str(" suppressed");
            }
            if let Some(bid) = feat.body {
                out.push_str(&format!(" body={bid}"));
            }
            if !feat.deps.is_empty() {
                out.push_str(&format!(" deps={}", format_deps_list(&feat.deps)));
            }
            if feat.params.is_empty() {
                out.push('\n');
            } else {
                out.push_str(" {\n");
                for (k, v) in &feat.params {
                    out.push_str(&format!("    {k} = {v}\n"));
                }
                out.push_str("}\n");
            }
        }
        for cfg in self.configs() {
            out.push_str(&format!(
                "config {} {} {{\n",
                cfg.id,
                format_quoted_string(&cfg.name)
            ));
            for (name, expr) in &cfg.param_overrides {
                out.push_str(&format!("    param {name} = {expr}\n"));
            }
            for (fid, sup) in &cfg.suppress_overrides {
                out.push_str(&format!("    suppress {fid} = {sup}\n"));
            }
            if let Some(mat) = &cfg.material {
                out.push_str(&format!("    material = {}\n", format_quoted_string(mat)));
            }
            if let Some(pn) = &cfg.part_number {
                out.push_str(&format!("    part_number = {}\n", format_quoted_string(pn)));
            }
            if cfg.bom_excluded {
                out.push_str("    bom_excluded = true\n");
            }
            if let Some(r) = cfg.fea_defeature_min_radius_mm {
                out.push_str(&format!("    fea_defeature_min_radius_mm = {r}\n"));
            }
            out.push_str("}\n");
        }
        for comp in self.components() {
            out.push_str(&format!(
                "component {} {}",
                comp.id,
                format_quoted_string(&comp.name)
            ));
            if comp.grounded {
                out.push_str(" grounded");
            }
            if let Some(pid) = comp.parent {
                out.push_str(&format!(" parent={pid}"));
            }
            if comp.properties.is_empty() {
                out.push('\n');
            } else {
                out.push_str(" {\n");
                for (k, v) in &comp.properties {
                    out.push_str(&format!("    {k} = {v}\n"));
                }
                out.push_str("}\n");
            }
        }
        for mate in self.mates() {
            out.push_str(&format!(
                "mate {} {} {}",
                mate.id,
                mate.kind,
                format_quoted_string(&mate.name)
            ));
            if mate.suppressed {
                out.push_str(" suppressed");
            }
            if mate.params.is_empty() {
                out.push('\n');
            } else {
                out.push_str(" {\n");
                for (k, v) in &mate.params {
                    out.push_str(&format!("    {k} = {v}\n"));
                }
                out.push_str("}\n");
            }
        }
        for ms in self.model_states() {
            out.push_str(&format!(
                "model_state {} {}",
                ms.id,
                format_quoted_string(&ms.name)
            ));
            if ms.overrides.is_empty() {
                out.push('\n');
            } else {
                out.push_str(" {\n");
                for (k, v) in &ms.overrides {
                    out.push_str(&format!("    {k} = {v}\n"));
                }
                out.push_str("}\n");
            }
        }
        for link in self.external_links() {
            out.push_str(&format!(
                "external_link {} {} {} {}",
                link.id,
                link.format,
                format_quoted_string(&link.name),
                format_quoted_string(&link.path)
            ));
            if let Some(ref digest) = link.content_blake3 {
                out.push_str(&format!(" blake3={digest}"));
            }
            if link.params.is_empty() {
                out.push('\n');
            } else {
                out.push_str(" {\n");
                for (k, v) in &link.params {
                    out.push_str(&format!("    {k} = {v}\n"));
                }
                out.push_str("}\n");
            }
        }
        out
    }

    /// Computes the BLAKE3 [`ContentHash`] over deterministic canonical document text.
    pub fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(self.to_canonical_text().as_bytes())
    }

    /// Returns the document's structured header metadata.
    pub fn header(&self) -> DocumentHeader {
        self.header
    }

    /// Returns all top-level CST items including trivia in document order.
    pub fn items(&self) -> &[CstItem] {
        &self.items
    }

    /// Returns all parameter declarations in document order.
    pub fn params(&self) -> Vec<&ParamDecl> {
        self.items
            .iter()
            .filter_map(|item| match item {
                CstItem::Param(p) => Some(p),
                _ => None,
            })
            .collect()
    }

    /// Parses and resolves all named parameters inheriting [`DocumentHeader::units`].
    pub fn parameter_table(&self) -> Result<ParameterTable, ModelError> {
        let mut raw = BTreeMap::new();
        for p in self.params() {
            raw.insert(p.name.clone(), p.expr.clone());
        }
        ParameterTable::from_exprs_with_unit(&raw, self.header.units)
    }

    /// Returns all body declarations in document order.
    pub fn bodies(&self) -> Vec<&BodyDecl> {
        self.items
            .iter()
            .filter_map(|item| match item {
                CstItem::Body(b) => Some(b),
                _ => None,
            })
            .collect()
    }

    /// Returns all feature declarations in document order.
    pub fn features(&self) -> Vec<&FeatureDecl> {
        self.items
            .iter()
            .filter_map(|item| match item {
                CstItem::Feature(f) => Some(f),
                _ => None,
            })
            .collect()
    }

    /// Returns all configuration declarations in document order.
    pub fn configs(&self) -> Vec<&ConfigDecl> {
        self.items
            .iter()
            .filter_map(|item| match item {
                CstItem::Config(c) => Some(c),
                _ => None,
            })
            .collect()
    }

    /// Returns all declarative assembly component declarations in document order.
    pub fn components(&self) -> Vec<&ComponentDecl> {
        self.items
            .iter()
            .filter_map(|item| match item {
                CstItem::Component(c) => Some(c),
                _ => None,
            })
            .collect()
    }

    /// Returns all declarative assembly mate declarations in document order.
    pub fn mates(&self) -> Vec<&MateDecl> {
        self.items
            .iter()
            .filter_map(|item| match item {
                CstItem::Mate(m) => Some(m),
                _ => None,
            })
            .collect()
    }

    /// Returns all declarative assembly model-state declarations in document order.
    pub fn model_states(&self) -> Vec<&ModelStateDecl> {
        self.items
            .iter()
            .filter_map(|item| match item {
                CstItem::ModelState(ms) => Some(ms),
                _ => None,
            })
            .collect()
    }

    /// Returns all external associative CAD link declarations in document order.
    pub fn external_links(&self) -> Vec<&ExternalLinkDecl> {
        self.items
            .iter()
            .filter_map(|item| match item {
                CstItem::ExternalLink(el) => Some(el),
                _ => None,
            })
            .collect()
    }

    pub(crate) fn refresh_header(&mut self) {
        let mut version = 1;
        let mut units = Unit::Mm;
        let mut lifecycle = LifecycleState::InWork;
        let mut active_config = None;
        let mut rollback = None;

        for item in &self.items {
            if let CstItem::Header(h) = item {
                match h.directive {
                    HeaderDirective::Version(v) => version = v,
                    HeaderDirective::Units(u) => units = u,
                    HeaderDirective::Lifecycle(s) => lifecycle = s,
                    HeaderDirective::ActiveConfig(cid) => active_config = Some(cid),
                    HeaderDirective::Rollback(fid) => rollback = Some(fid),
                }
            }
        }
        self.header = DocumentHeader {
            version,
            units,
            lifecycle,
            active_config,
            rollback,
        };
    }

    pub(crate) fn default_eol(&self) -> &'static str {
        for item in &self.items {
            if item.raw_text().ends_with("\r\n") {
                return "\r\n";
            }
        }
        "\n"
    }

    pub(crate) fn ensure_last_item_eol(&mut self) {
        let eol = self.default_eol();
        if let Some(last) = self.items.last_mut() {
            last.ensure_eol(eol);
        }
    }

    pub(crate) fn upsert_header_directive(&mut self, directive: HeaderDirective) {
        for item in &mut self.items {
            if let CstItem::Header(h) = item
                && std::mem::discriminant(&h.directive) == std::mem::discriminant(&directive)
            {
                h.set_directive(directive);
                self.refresh_header();
                return;
            }
        }
        let mut insert_at = 0;
        for (idx, item) in self.items.iter().enumerate() {
            if matches!(item, CstItem::Header(_)) {
                insert_at = idx + 1;
            }
        }
        if insert_at == self.items.len() {
            self.ensure_last_item_eol();
        }
        self.items
            .insert(insert_at, CstItem::Header(HeaderLine::new(directive)));
        self.refresh_header();
    }

    pub(crate) fn remove_header_directive(&mut self, match_fn: impl Fn(HeaderDirective) -> bool) {
        self.items
            .retain(|item| !matches!(item, CstItem::Header(h) if match_fn(h.directive)));
        self.refresh_header();
    }
}

impl fmt::Display for CstDocument {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_text())
    }
}
