//! Lossless Git-diffable Concrete Syntax Tree (CST) IR for parametric Calibr documents.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::ModelError;
use crate::expr::{Expr, ParameterTable, is_valid_param_name};
use crate::ids::{BodyId, ConfigId, ContentHash, FeatureId};
use crate::lifecycle::LifecycleState;
use crate::units::{Unit, parse_unit};

/// Byte offset span inside the source text used to construct a parsed CST item.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct RawSpan {
    /// Inclusive starting byte offset.
    pub start: usize,
    /// Exclusive ending byte offset.
    pub end: usize,
}

/// Kind of non-semantic trivia line preserved in a [`CstDocument`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TriviaKind {
    /// Whitespace-only or empty line.
    Blank,
    /// `#` comment line.
    Comment,
}

/// Lossless non-semantic comment or blank line preserved across CST round-trips and patches.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Trivia {
    /// Trivia classification.
    pub kind: TriviaKind,
    /// Exact original text including indentation and trailing line ending.
    pub raw: String,
    /// Source byte span when parsed from text.
    pub span: RawSpan,
}

/// Semantic header metadata projected from a [`CstDocument`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocumentHeader {
    /// CST format version (currently `1`).
    pub version: u32,
    /// Default display/UI unit for the document.
    pub units: Unit,
    /// Engineering release lifecycle state.
    pub lifecycle: LifecycleState,
    /// Optional active configuration ID.
    pub active_config: Option<ConfigId>,
    /// Optional rollback cursor feature ID.
    pub rollback: Option<FeatureId>,
}

/// Header directive kind stored as an individual CST item for comment-preserving edits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HeaderDirective {
    /// `calibr <version>` directive.
    Version(u32),
    /// `units <unit>` directive.
    Units(Unit),
    /// `lifecycle <state>` directive.
    Lifecycle(LifecycleState),
    /// `active_config <id>` directive.
    ActiveConfig(ConfigId),
    /// `rollback <feature_id>` directive.
    Rollback(FeatureId),
}

/// Lossless CST representation of a single header directive line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeaderLine {
    /// Typed header directive.
    pub directive: HeaderDirective,
    /// Exact original text including indentation, inline comment, and EOL.
    pub raw: String,
    /// Source byte span.
    pub span: RawSpan,
    indent: String,
    comment_suffix: String,
    eol: String,
}

impl HeaderLine {
    fn new(directive: HeaderDirective) -> Self {
        let mut line = Self {
            directive,
            raw: String::new(),
            span: RawSpan::default(),
            indent: String::new(),
            comment_suffix: String::new(),
            eol: "\n".to_string(),
        };
        line.rerender();
        line
    }

    fn rerender(&mut self) {
        let body = match self.directive {
            HeaderDirective::Version(v) => format!("calibr {v}"),
            HeaderDirective::Units(u) => format!("units {u}"),
            HeaderDirective::Lifecycle(s) => format!("lifecycle {s}"),
            HeaderDirective::ActiveConfig(id) => format!("active_config {id}"),
            HeaderDirective::Rollback(id) => format!("rollback {id}"),
        };
        self.raw = format!("{}{}{}{}", self.indent, body, self.comment_suffix, self.eol);
    }

    pub(crate) fn set_directive(&mut self, directive: HeaderDirective) {
        self.directive = directive;
        self.rerender();
    }

    pub(crate) fn ensure_eol(&mut self, default_eol: &str) {
        if self.eol.is_empty() {
            self.eol = default_eol.to_string();
            self.rerender();
        }
    }
}

/// Parameter declaration (`param <name> = <expr>`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamDecl {
    /// Parameter identifier.
    pub name: String,
    /// Raw expression text.
    pub expr: String,
    /// Exact original text including indentation, inline comment, and EOL.
    pub raw: String,
    /// Source byte span.
    pub span: RawSpan,
    indent: String,
    comment_suffix: String,
    eol: String,
}

impl ParamDecl {
    /// Creates a new canonical [`ParamDecl`].
    pub fn new(name: impl Into<String>, expr: impl Into<String>) -> Self {
        let mut decl = Self {
            name: name.into(),
            expr: expr.into(),
            raw: String::new(),
            span: RawSpan::default(),
            indent: String::new(),
            comment_suffix: String::new(),
            eol: "\n".to_string(),
        };
        decl.rerender();
        decl
    }

    fn rerender(&mut self) {
        self.raw = format!(
            "{}param {} = {}{}{}",
            self.indent, self.name, self.expr, self.comment_suffix, self.eol
        );
    }

    pub(crate) fn set_expr(&mut self, expr: impl Into<String>) {
        self.expr = expr.into();
        self.rerender();
    }

    pub(crate) fn ensure_eol(&mut self, default_eol: &str) {
        if self.eol.is_empty() {
            self.eol = default_eol.to_string();
            self.rerender();
        }
    }
}

/// Body declaration (`body <id> "<name>"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BodyDecl {
    /// Stable body identifier.
    pub id: BodyId,
    /// Human-readable body name.
    pub name: String,
    /// Exact original text including indentation, inline comment, and EOL.
    pub raw: String,
    /// Source byte span.
    pub span: RawSpan,
    indent: String,
    comment_suffix: String,
    eol: String,
}

impl BodyDecl {
    /// Creates a new canonical [`BodyDecl`].
    pub fn new(id: BodyId, name: impl Into<String>) -> Self {
        let mut decl = Self {
            id,
            name: name.into(),
            raw: String::new(),
            span: RawSpan::default(),
            indent: String::new(),
            comment_suffix: String::new(),
            eol: "\n".to_string(),
        };
        decl.rerender();
        decl
    }

    fn rerender(&mut self) {
        self.raw = format!(
            "{}body {} {}{}{}",
            self.indent,
            self.id,
            format_quoted_string(&self.name),
            self.comment_suffix,
            self.eol
        );
    }

    pub(crate) fn set_name(&mut self, name: impl Into<String>) {
        self.name = name.into();
        self.rerender();
    }

    pub(crate) fn ensure_eol(&mut self, default_eol: &str) {
        if self.eol.is_empty() {
            self.eol = default_eol.to_string();
            self.rerender();
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum BlockStyle {
    None,
    SingleLineEmpty,
    SingleLineInline,
    MultiLine,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum BlockLine {
    Trivia(Trivia),
    Entry {
        key: String,
        raw: String,
        indent: String,
        comment_suffix: String,
        eol: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct BlockMeta {
    style: BlockStyle,
    indent: String,
    open_comment_suffix: String,
    open_eol: String,
    lines: Vec<BlockLine>,
    close_raw: String,
    close_eol: String,
    child_indent: String,
}

impl BlockMeta {
    fn new_empty(has_entries: bool) -> Self {
        Self {
            style: if has_entries {
                BlockStyle::MultiLine
            } else {
                BlockStyle::None
            },
            indent: String::new(),
            open_comment_suffix: String::new(),
            open_eol: "\n".to_string(),
            lines: Vec::new(),
            close_raw: "}\n".to_string(),
            close_eol: "\n".to_string(),
            child_indent: "    ".to_string(),
        }
    }

    fn append_body_and_close(&self, out: &mut String) {
        for line in &self.lines {
            match line {
                BlockLine::Trivia(t) => out.push_str(&t.raw),
                BlockLine::Entry { raw, .. } => out.push_str(raw),
            }
        }
        out.push_str(&self.close_raw);
    }

    fn ensure_eol(&mut self, default_eol: &str) -> Option<bool> {
        if matches!(
            self.style,
            BlockStyle::None | BlockStyle::SingleLineEmpty | BlockStyle::SingleLineInline
        ) {
            if self.open_eol.is_empty() {
                self.open_eol = default_eol.to_string();
                return Some(true);
            }
        } else if self.close_eol.is_empty() {
            self.close_eol = default_eol.to_string();
            self.close_raw.push_str(default_eol);
            return Some(false);
        }
        None
    }
}

fn format_deps_list(deps: &[FeatureId]) -> String {
    deps.iter()
        .map(|d| d.0.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

/// Parametric feature declaration (`feature <id> <kind> "<name>" ...`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureDecl {
    /// Stable feature identifier.
    pub id: FeatureId,
    /// Feature kind keyword (for example `sketch`, `extrude`, `cut`, `fillet`, `hole`).
    pub kind: String,
    /// User-visible feature name.
    pub name: String,
    /// Direct suppression flag on this feature node.
    pub suppressed: bool,
    /// Optional owning body identifier for multi-body parts.
    pub body: Option<BodyId>,
    /// Explicit upstream feature dependencies.
    pub deps: Vec<FeatureId>,
    /// Key-value parameter and property bindings inside the feature block.
    pub params: BTreeMap<String, String>,
    /// Exact original text including internal comments and formatting.
    pub raw: String,
    /// Source byte span.
    pub span: RawSpan,
    meta: BlockMeta,
}

impl FeatureDecl {
    /// Creates a canonical [`FeatureDecl`] with empty dependencies and properties.
    pub fn new(id: FeatureId, kind: impl Into<String>, name: impl Into<String>) -> Self {
        let mut decl = Self {
            id,
            kind: kind.into(),
            name: name.into(),
            suppressed: false,
            body: None,
            deps: Vec::new(),
            params: BTreeMap::new(),
            raw: String::new(),
            span: RawSpan::default(),
            meta: BlockMeta::new_empty(false),
        };
        decl.rerender_all();
        decl
    }

    /// Sets the direct suppression flag on this feature declaration.
    pub fn with_suppressed(mut self, suppressed: bool) -> Self {
        self.suppressed = suppressed;
        self.rerender_all();
        self
    }

    /// Sets the owning body identifier on this feature declaration.
    pub fn with_body(mut self, body: Option<BodyId>) -> Self {
        self.body = body;
        self.rerender_all();
        self
    }

    /// Sets the explicit upstream dependency list on this feature declaration.
    pub fn with_deps(mut self, deps: Vec<FeatureId>) -> Self {
        self.deps = deps;
        self.rerender_all();
        self
    }

    /// Inserts or replaces a key-value parameter inside this feature block.
    pub fn with_param(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        let k = key.into();
        let v = value.into();
        self.set_param_value(&k, Some(&v));
        self
    }

    /// Replaces the entire parameter map inside this feature block.
    pub fn with_params(mut self, params: BTreeMap<String, String>) -> Self {
        self.params = params;
        self.meta.lines.clear();
        self.meta.style = if self.params.is_empty() {
            BlockStyle::None
        } else {
            BlockStyle::MultiLine
        };
        self.rerender_all();
        self
    }

    fn format_header_prefix(&self) -> String {
        let mut out = format!(
            "{}feature {} {} {}",
            self.meta.indent,
            self.id,
            self.kind,
            format_quoted_string(&self.name)
        );
        if self.suppressed {
            out.push_str(" suppressed");
        }
        if let Some(body_id) = self.body {
            out.push_str(&format!(" body={body_id}"));
        }
        if !self.deps.is_empty() {
            out.push_str(&format!(" deps={}", format_deps_list(&self.deps)));
        }
        out
    }

    fn rerender_all(&mut self) {
        let prefix = self.format_header_prefix();
        if self.params.is_empty() && matches!(self.meta.style, BlockStyle::None) {
            self.raw = format!(
                "{}{}{}",
                prefix, self.meta.open_comment_suffix, self.meta.open_eol
            );
            return;
        }
        if self.params.is_empty() && matches!(self.meta.style, BlockStyle::SingleLineEmpty) {
            self.raw = format!(
                "{} {{}}{}{}",
                prefix, self.meta.open_comment_suffix, self.meta.open_eol
            );
            return;
        }
        if matches!(self.meta.style, BlockStyle::SingleLineInline) {
            let entries = self
                .params
                .iter()
                .map(|(k, v)| format!("{k} = {v}"))
                .collect::<Vec<_>>()
                .join("; ");
            if entries.is_empty() {
                self.raw = format!(
                    "{} {{}}{}{}",
                    prefix, self.meta.open_comment_suffix, self.meta.open_eol
                );
            } else {
                self.raw = format!(
                    "{} {{ {} }}{}{}",
                    prefix, entries, self.meta.open_comment_suffix, self.meta.open_eol
                );
            }
            return;
        }

        self.meta.style = BlockStyle::MultiLine;
        let mut out = format!(
            "{} {{{}{}",
            prefix, self.meta.open_comment_suffix, self.meta.open_eol
        );
        if self.meta.lines.is_empty() {
            for (k, v) in &self.params {
                let line = format!("{}{} = {}\n", self.meta.child_indent, k, v);
                self.meta.lines.push(BlockLine::Entry {
                    key: k.clone(),
                    raw: line.clone(),
                    indent: self.meta.child_indent.clone(),
                    comment_suffix: String::new(),
                    eol: "\n".to_string(),
                });
                out.push_str(&line);
            }
        } else {
            self.meta.append_body_and_close(&mut out);
        }
        self.raw = out;
    }

    pub(crate) fn rerender_header_only(&mut self) {
        if matches!(
            self.meta.style,
            BlockStyle::None | BlockStyle::SingleLineEmpty | BlockStyle::SingleLineInline
        ) {
            self.rerender_all();
            return;
        }
        let prefix = self.format_header_prefix();
        let mut out = format!(
            "{} {{{}{}",
            prefix, self.meta.open_comment_suffix, self.meta.open_eol
        );
        self.meta.append_body_and_close(&mut out);
        self.raw = out;
    }

    pub(crate) fn set_param_value(&mut self, key: &str, value: Option<&str>) {
        match value {
            Some(val) => {
                self.params.insert(key.to_string(), val.to_string());
                if matches!(
                    self.meta.style,
                    BlockStyle::None | BlockStyle::SingleLineEmpty
                ) {
                    let eol = if self.meta.open_eol.is_empty() {
                        "\n".to_string()
                    } else {
                        self.meta.open_eol.clone()
                    };
                    self.meta.style = BlockStyle::MultiLine;
                    self.meta.lines.clear();
                    self.meta.open_eol = eol.clone();
                    self.meta.close_eol = eol.clone();
                    self.meta.close_raw = format!("{}}}{eol}", self.meta.indent);
                }
                if matches!(self.meta.style, BlockStyle::MultiLine) {
                    let mut updated = false;
                    for line in &mut self.meta.lines {
                        if let BlockLine::Entry {
                            key: line_key,
                            raw,
                            indent,
                            comment_suffix,
                            eol,
                        } = line
                            && line_key == key
                        {
                            *raw = format!("{indent}{key} = {val}{comment_suffix}{eol}");
                            updated = true;
                            break;
                        }
                    }
                    if !updated {
                        let eol = if self.meta.open_eol.is_empty() {
                            "\n".to_string()
                        } else {
                            self.meta.open_eol.clone()
                        };
                        let raw = format!("{}{} = {}{}", self.meta.child_indent, key, val, eol);
                        self.meta.lines.push(BlockLine::Entry {
                            key: key.to_string(),
                            raw,
                            indent: self.meta.child_indent.clone(),
                            comment_suffix: String::new(),
                            eol,
                        });
                    }
                }
            }
            None => {
                self.params.remove(key);
                if matches!(self.meta.style, BlockStyle::MultiLine) {
                    self.meta.lines.retain(
                        |line| !matches!(line, BlockLine::Entry { key: k, .. } if k == key),
                    );
                }
            }
        }
        self.rerender_header_only();
    }

    pub(crate) fn ensure_eol(&mut self, default_eol: &str) {
        match self.meta.ensure_eol(default_eol) {
            Some(true) => self.rerender_all(),
            Some(false) => self.rerender_header_only(),
            None => {}
        }
    }
}

/// Configuration / family-table declaration (`config <id> "<name>" { ... }`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfigDecl {
    /// Stable configuration identifier.
    pub id: ConfigId,
    /// Human-readable configuration name.
    pub name: String,
    /// Parameter overrides keyed by parameter name.
    pub param_overrides: BTreeMap<String, String>,
    /// Feature suppression overrides keyed by [`FeatureId`].
    pub suppress_overrides: BTreeMap<FeatureId, bool>,
    /// Optional material designation override.
    pub material: Option<String>,
    /// Optional part number override.
    pub part_number: Option<String>,
    /// Whether this configuration is excluded from BOM rollups.
    pub bom_excluded: bool,
    /// Optional minimum fillet radius threshold (mm) for FEA defeaturing.
    pub fea_defeature_min_radius_mm: Option<f64>,
    /// Exact original text including internal comments and formatting.
    pub raw: String,
    /// Source byte span.
    pub span: RawSpan,
    meta: BlockMeta,
}

impl ConfigDecl {
    /// Creates a new [`ConfigDecl`] with default empty overrides.
    pub fn new(id: ConfigId, name: impl Into<String>) -> Self {
        let mut decl = Self {
            id,
            name: name.into(),
            param_overrides: BTreeMap::new(),
            suppress_overrides: BTreeMap::new(),
            material: None,
            part_number: None,
            bom_excluded: false,
            fea_defeature_min_radius_mm: None,
            raw: String::new(),
            span: RawSpan::default(),
            meta: BlockMeta::new_empty(false),
        };
        decl.meta.style = BlockStyle::MultiLine;
        decl.rerender_all();
        decl
    }

    pub(crate) fn rebuild_from_fields(&mut self) {
        let mut entries = Vec::new();
        for (name, expr) in &self.param_overrides {
            entries.push((format!("param:{name}"), format!("param {name} = {expr}")));
        }
        for (fid, sup) in &self.suppress_overrides {
            entries.push((format!("suppress:{fid}"), format!("suppress {fid} = {sup}")));
        }
        if let Some(material) = &self.material {
            entries.push((
                "material".to_string(),
                format!("material = {}", format_quoted_string(material)),
            ));
        }
        if let Some(part_number) = &self.part_number {
            entries.push((
                "part_number".to_string(),
                format!("part_number = {}", format_quoted_string(part_number)),
            ));
        }
        if self.bom_excluded {
            entries.push((
                "bom_excluded".to_string(),
                "bom_excluded = true".to_string(),
            ));
        }
        if let Some(min_r) = self.fea_defeature_min_radius_mm {
            entries.push((
                "fea_defeature_min_radius_mm".to_string(),
                format!("fea_defeature_min_radius_mm = {min_r}"),
            ));
        }

        if matches!(
            self.meta.style,
            BlockStyle::None | BlockStyle::SingleLineEmpty | BlockStyle::SingleLineInline
        ) && !entries.is_empty()
        {
            self.meta.style = BlockStyle::MultiLine;
            self.meta.lines.clear();
            let eol = if self.meta.open_eol.is_empty() {
                "\n".to_string()
            } else {
                self.meta.open_eol.clone()
            };
            self.meta.open_eol = eol.clone();
            self.meta.close_raw = format!("{}}}{eol}", self.meta.indent);
            self.meta.close_eol = eol;
        }

        if matches!(self.meta.style, BlockStyle::MultiLine) {
            let desired: BTreeMap<String, String> = entries.iter().cloned().collect();
            self.meta.lines.retain(|line| match line {
                BlockLine::Trivia(_) => true,
                BlockLine::Entry { key, .. } => desired.contains_key(key),
            });
            let mut present = BTreeSet::new();
            for line in &mut self.meta.lines {
                if let BlockLine::Entry {
                    key,
                    raw,
                    indent,
                    comment_suffix,
                    eol,
                } = line
                    && let Some(stmt) = desired.get(key)
                {
                    *raw = format!("{indent}{stmt}{comment_suffix}{eol}");
                    present.insert(key.clone());
                }
            }
            let eol = if self.meta.open_eol.is_empty() {
                "\n".to_string()
            } else {
                self.meta.open_eol.clone()
            };
            for (key, stmt) in entries {
                if !present.contains(&key) {
                    self.meta.lines.push(BlockLine::Entry {
                        key,
                        raw: format!("{}{}{}", self.meta.child_indent, stmt, eol),
                        indent: self.meta.child_indent.clone(),
                        comment_suffix: String::new(),
                        eol: eol.clone(),
                    });
                }
            }
        }
        self.rerender_all();
    }

    fn rerender_all(&mut self) {
        let prefix = format!(
            "{}config {} {}",
            self.meta.indent,
            self.id,
            format_quoted_string(&self.name)
        );
        if matches!(self.meta.style, BlockStyle::SingleLineEmpty) {
            self.raw = format!(
                "{} {{}}{}{}",
                prefix, self.meta.open_comment_suffix, self.meta.open_eol
            );
            return;
        }
        if matches!(self.meta.style, BlockStyle::None) {
            self.raw = format!(
                "{}{}{}",
                prefix, self.meta.open_comment_suffix, self.meta.open_eol
            );
            return;
        }
        let mut out = format!(
            "{} {{{}{}",
            prefix, self.meta.open_comment_suffix, self.meta.open_eol
        );
        self.meta.append_body_and_close(&mut out);
        self.raw = out;
    }

    pub(crate) fn ensure_eol(&mut self, default_eol: &str) {
        if self.meta.ensure_eol(default_eol).is_some() {
            self.rerender_all();
        }
    }
}

/// Declarative assembly component declaration (`component <id> "<name>" ...`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComponentDecl {
    /// Stable numeric component identifier.
    pub id: u64,
    /// User-visible component name.
    pub name: String,
    /// Whether this component is grounded in world coordinates.
    pub grounded: bool,
    /// Optional parent component identifier for nested sub-assemblies.
    pub parent: Option<u64>,
    /// Key-value component properties (for example `source`, `part_number`, `translation`).
    pub properties: BTreeMap<String, String>,
    /// Exact original text including internal comments and formatting.
    pub raw: String,
    /// Source byte span.
    pub span: RawSpan,
    meta: BlockMeta,
}

impl ComponentDecl {
    /// Creates a new canonical [`ComponentDecl`] with empty properties.
    pub fn new(id: u64, name: impl Into<String>) -> Self {
        let mut decl = Self {
            id,
            name: name.into(),
            grounded: false,
            parent: None,
            properties: BTreeMap::new(),
            raw: String::new(),
            span: RawSpan::default(),
            meta: BlockMeta::new_empty(false),
        };
        decl.rerender_all();
        decl
    }

    /// Sets whether this component is grounded.
    pub fn with_grounded(mut self, grounded: bool) -> Self {
        self.grounded = grounded;
        self.rerender_all();
        self
    }

    /// Sets the optional parent component identifier.
    pub fn with_parent(mut self, parent: Option<u64>) -> Self {
        self.parent = parent;
        self.rerender_all();
        self
    }

    /// Inserts or replaces a key-value property inside this component block.
    pub fn with_property(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.properties.insert(key.into(), value.into());
        self.meta.lines.clear();
        self.meta.style = BlockStyle::MultiLine;
        self.rerender_all();
        self
    }

    fn format_header_prefix(&self) -> String {
        let mut out = format!(
            "{}component {} {}",
            self.meta.indent,
            self.id,
            format_quoted_string(&self.name)
        );
        if self.grounded {
            out.push_str(" grounded");
        }
        if let Some(pid) = self.parent {
            out.push_str(&format!(" parent={pid}"));
        }
        out
    }

    fn rerender_all(&mut self) {
        let prefix = self.format_header_prefix();
        self.raw = render_kv_block(&prefix, &self.properties, &mut self.meta);
    }

    pub(crate) fn ensure_eol(&mut self, default_eol: &str) {
        if self.meta.ensure_eol(default_eol).is_some() {
            self.rerender_all();
        }
    }
}

/// Declarative assembly mate declaration (`mate <id> <kind> "<name>" ...`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MateDecl {
    /// Stable numeric mate identifier.
    pub id: u64,
    /// Mate kind keyword (for example `coincident`, `concentric`, `distance`, `angle`).
    pub kind: String,
    /// User-visible mate name.
    pub name: String,
    /// Whether this mate is currently suppressed.
    pub suppressed: bool,
    /// Key-value mate parameter bindings inside the mate block.
    pub params: BTreeMap<String, String>,
    /// Exact original text including internal comments and formatting.
    pub raw: String,
    /// Source byte span.
    pub span: RawSpan,
    meta: BlockMeta,
}

impl MateDecl {
    /// Creates a new canonical [`MateDecl`] with empty parameters.
    pub fn new(id: u64, kind: impl Into<String>, name: impl Into<String>) -> Self {
        let mut decl = Self {
            id,
            kind: kind.into(),
            name: name.into(),
            suppressed: false,
            params: BTreeMap::new(),
            raw: String::new(),
            span: RawSpan::default(),
            meta: BlockMeta::new_empty(false),
        };
        decl.rerender_all();
        decl
    }

    /// Sets the suppression flag on this mate declaration.
    pub fn with_suppressed(mut self, suppressed: bool) -> Self {
        self.suppressed = suppressed;
        self.rerender_all();
        self
    }

    /// Inserts or replaces a key-value parameter inside this mate block.
    pub fn with_param(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.params.insert(key.into(), value.into());
        self.meta.lines.clear();
        self.meta.style = BlockStyle::MultiLine;
        self.rerender_all();
        self
    }

    fn format_header_prefix(&self) -> String {
        let mut out = format!(
            "{}mate {} {} {}",
            self.meta.indent,
            self.id,
            self.kind,
            format_quoted_string(&self.name)
        );
        if self.suppressed {
            out.push_str(" suppressed");
        }
        out
    }

    fn rerender_all(&mut self) {
        let prefix = self.format_header_prefix();
        self.raw = render_kv_block(&prefix, &self.params, &mut self.meta);
    }

    pub(crate) fn ensure_eol(&mut self, default_eol: &str) {
        if self.meta.ensure_eol(default_eol).is_some() {
            self.rerender_all();
        }
    }
}

/// Declarative assembly model-state declaration (`model_state <id> "<name>" { ... }`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelStateDecl {
    /// Stable numeric model-state identifier.
    pub id: u64,
    /// User-visible model-state name.
    pub name: String,
    /// Key-value override bindings inside the model-state block.
    pub overrides: BTreeMap<String, String>,
    /// Exact original text including internal comments and formatting.
    pub raw: String,
    /// Source byte span.
    pub span: RawSpan,
    meta: BlockMeta,
}

impl ModelStateDecl {
    /// Creates a new canonical [`ModelStateDecl`] with empty overrides.
    pub fn new(id: u64, name: impl Into<String>) -> Self {
        let mut decl = Self {
            id,
            name: name.into(),
            overrides: BTreeMap::new(),
            raw: String::new(),
            span: RawSpan::default(),
            meta: BlockMeta::new_empty(false),
        };
        decl.rerender_all();
        decl
    }

    /// Inserts or replaces a key-value override inside this model-state block.
    pub fn with_override(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.overrides.insert(key.into(), value.into());
        self.meta.lines.clear();
        self.meta.style = BlockStyle::MultiLine;
        self.rerender_all();
        self
    }

    fn format_header_prefix(&self) -> String {
        format!(
            "{}model_state {} {}",
            self.meta.indent,
            self.id,
            format_quoted_string(&self.name)
        )
    }

    fn rerender_all(&mut self) {
        let prefix = self.format_header_prefix();
        self.raw = render_kv_block(&prefix, &self.overrides, &mut self.meta);
    }

    pub(crate) fn ensure_eol(&mut self, default_eol: &str) {
        if self.meta.ensure_eol(default_eol).is_some() {
            self.rerender_all();
        }
    }
}

/// External associative CAD reference declaration (`external_link <id> <format> "<name>" "<path>" [blake3=<hex>] [{ ... }]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalLinkDecl {
    /// Stable numeric external-link identifier.
    pub id: u64,
    /// User-visible external reference name.
    pub name: String,
    /// Relative or workspace path to the referenced external CAD asset.
    pub path: String,
    /// Interchange format tag (for example `step`, `iges`, `stl`, `obj`).
    pub format: String,
    /// Optional BLAKE3 hex digest of the referenced external asset for associative change detection.
    pub content_blake3: Option<String>,
    /// Optional key-value import and rebinding parameters inside the link block.
    pub params: BTreeMap<String, String>,
    /// Exact original text including internal comments and formatting.
    pub raw: String,
    /// Source byte span.
    pub span: RawSpan,
    meta: BlockMeta,
}

impl ExternalLinkDecl {
    /// Creates a new canonical [`ExternalLinkDecl`] with no digest and empty parameters.
    pub fn new(
        id: u64,
        format: impl Into<String>,
        name: impl Into<String>,
        path: impl Into<String>,
    ) -> Self {
        let mut decl = Self {
            id,
            name: name.into(),
            path: path.into(),
            format: format.into(),
            content_blake3: None,
            params: BTreeMap::new(),
            raw: String::new(),
            span: RawSpan::default(),
            meta: BlockMeta::new_empty(false),
        };
        decl.rerender_all();
        decl
    }

    /// Sets or clears the optional BLAKE3 content digest on this external link declaration.
    pub fn with_content_blake3(mut self, content_blake3: Option<String>) -> Self {
        self.content_blake3 = content_blake3;
        self.rerender_all();
        self
    }

    /// Inserts or replaces a key-value parameter inside this external link block.
    pub fn with_param(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.params.insert(key.into(), value.into());
        self.meta.lines.clear();
        self.meta.style = BlockStyle::MultiLine;
        self.rerender_all();
        self
    }

    fn format_header_prefix(&self) -> String {
        let mut out = format!(
            "{}external_link {} {} {} {}",
            self.meta.indent,
            self.id,
            self.format,
            format_quoted_string(&self.name),
            format_quoted_string(&self.path)
        );
        if let Some(ref digest) = self.content_blake3 {
            out.push_str(&format!(" blake3={digest}"));
        }
        out
    }

    fn rerender_all(&mut self) {
        let prefix = self.format_header_prefix();
        self.raw = render_kv_block(&prefix, &self.params, &mut self.meta);
    }

    pub(crate) fn ensure_eol(&mut self, default_eol: &str) {
        if self.meta.ensure_eol(default_eol).is_some() {
            self.rerender_all();
        }
    }
}

fn render_kv_block(
    prefix: &str,
    entries: &BTreeMap<String, String>,
    meta: &mut BlockMeta,
) -> String {
    if entries.is_empty() && matches!(meta.style, BlockStyle::None) {
        return format!("{}{}{}", prefix, meta.open_comment_suffix, meta.open_eol);
    }
    if entries.is_empty() && matches!(meta.style, BlockStyle::SingleLineEmpty) {
        return format!(
            "{} {{}}{}{}",
            prefix, meta.open_comment_suffix, meta.open_eol
        );
    }
    if matches!(meta.style, BlockStyle::SingleLineInline) {
        let body = entries
            .iter()
            .map(|(k, v)| format!("{k} = {v}"))
            .collect::<Vec<_>>()
            .join("; ");
        return if body.is_empty() {
            format!(
                "{} {{}}{}{}",
                prefix, meta.open_comment_suffix, meta.open_eol
            )
        } else {
            format!(
                "{} {{ {} }}{}{}",
                prefix, body, meta.open_comment_suffix, meta.open_eol
            )
        };
    }

    meta.style = BlockStyle::MultiLine;
    let mut out = format!("{} {{{}{}", prefix, meta.open_comment_suffix, meta.open_eol);
    if meta.lines.is_empty() {
        for (k, v) in entries {
            let line = format!("{}{} = {}\n", meta.child_indent, k, v);
            meta.lines.push(BlockLine::Entry {
                key: k.clone(),
                raw: line.clone(),
                indent: meta.child_indent.clone(),
                comment_suffix: String::new(),
                eol: "\n".to_string(),
            });
            out.push_str(&line);
        }
        out.push_str(&meta.close_raw);
    } else {
        meta.append_body_and_close(&mut out);
    }
    out
}

/// Top-level item inside a lossless [`CstDocument`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CstItem {
    /// Blank or `#` comment line.
    Trivia(Trivia),
    /// Header directive line (`calibr`, `units`, `lifecycle`, `active_config`, `rollback`).
    Header(HeaderLine),
    /// Parameter declaration (`param <name> = <expr>`).
    Param(ParamDecl),
    /// Body declaration (`body <id> "<name>"`).
    Body(BodyDecl),
    /// Parametric feature declaration (`feature ...`).
    Feature(FeatureDecl),
    /// Configuration / family-table entry (`config ...`).
    Config(ConfigDecl),
    /// Declarative assembly component (`component ...`).
    Component(ComponentDecl),
    /// Declarative assembly mate (`mate ...`).
    Mate(MateDecl),
    /// Declarative assembly model state (`model_state ...`).
    ModelState(ModelStateDecl),
    /// External associative CAD reference (`external_link ...`).
    ExternalLink(ExternalLinkDecl),
}

impl CstItem {
    /// Returns the exact raw text slice for this item.
    pub fn raw_text(&self) -> &str {
        match self {
            Self::Trivia(t) => &t.raw,
            Self::Header(h) => &h.raw,
            Self::Param(p) => &p.raw,
            Self::Body(b) => &b.raw,
            Self::Feature(f) => &f.raw,
            Self::Config(c) => &c.raw,
            Self::Component(c) => &c.raw,
            Self::Mate(m) => &m.raw,
            Self::ModelState(ms) => &ms.raw,
            Self::ExternalLink(el) => &el.raw,
        }
    }

    pub(crate) fn ensure_eol(&mut self, default_eol: &str) {
        match self {
            Self::Trivia(t) => {
                if !t.raw.ends_with('\n') {
                    t.raw.push_str(default_eol);
                }
            }
            Self::Header(h) => h.ensure_eol(default_eol),
            Self::Param(p) => p.ensure_eol(default_eol),
            Self::Body(b) => b.ensure_eol(default_eol),
            Self::Feature(f) => f.ensure_eol(default_eol),
            Self::Config(c) => c.ensure_eol(default_eol),
            Self::Component(c) => c.ensure_eol(default_eol),
            Self::Mate(m) => m.ensure_eol(default_eol),
            Self::ModelState(ms) => ms.ensure_eol(default_eol),
            Self::ExternalLink(el) => el.ensure_eol(default_eol),
        }
    }
}

/// Lossless, Git-diffable Concrete Syntax Tree representing a Calibr part document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CstDocument {
    pub(crate) items: Vec<CstItem>,
    header: DocumentHeader,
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

fn parse_err(line: usize, message: impl Into<String>) -> ModelError {
    ModelError::CstParse {
        line,
        message: message.into(),
    }
}

fn split_lines_preserving_eol(src: &str) -> Vec<(usize, usize, &str)> {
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

fn split_eol(raw: &str) -> (&str, &str) {
    if let Some(stripped) = raw.strip_suffix("\r\n") {
        (stripped, "\r\n")
    } else if let Some(stripped) = raw.strip_suffix('\n') {
        (stripped, "\n")
    } else {
        (raw, "")
    }
}

fn split_leading_ws(s: &str) -> (&str, &str) {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
        i += 1;
    }
    (&s[..i], &s[i..])
}

fn split_inline_comment(s: &str) -> (&str, &str) {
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

fn split_first_token(s: &str) -> (&str, &str) {
    let trimmed = s.trim_start();
    for (idx, ch) in trimmed.char_indices() {
        if ch.is_ascii_whitespace() {
            return (&trimmed[..idx], &trimmed[idx..]);
        }
    }
    (trimmed, "")
}

fn parse_quoted_string(s: &str) -> Result<(String, &str), String> {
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

fn parse_param_assignment(tail: &str, line_no: usize) -> Result<(String, String), ModelError> {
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

fn parse_feature_decl(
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

fn parse_config_decl(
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

fn parse_component_decl(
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

fn parse_mate_decl(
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

fn parse_model_state_decl(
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

fn parse_external_link_decl(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cst_lossless_round_trip_preserves_comments_blank_lines_and_indent()
    -> Result<(), Box<dyn std::error::Error>> {
        let src = concat!(
            "# Top-level header comment\n",
            "calibr 1\n",
            "units mm   # default UI unit\n",
            "\n",
            "  # Indented comment between header lines\n",
            "lifecycle in_work\n",
            "active_config 2\n",
            "rollback 3\n",
            "\n",
            "param width = 50 mm # plate width\n",
            "  param thickness = 0.25 in\n",
            "\n",
            "body 1 \"Base Plate\"\n",
            "body 2 \"Boss \\\"Top\\\"\"\n",
            "\n",
            "feature 1 sketch \"Base Sketch\" body=1 {\n",
            "    # inner sketch comment\n",
            "    plane = xy\n",
            "}\n",
            "\n",
            "feature 2 extrude \"Pad\" body=1 deps=1 { depth = thickness }\n",
            "feature 3 fillet \"Edge Blend\" suppressed body=1 deps=2\n",
            "\n",
            "config 2 \"Heavy\" {\n",
            "    # override width\n",
            "    param width = 80 mm\n",
            "    suppress 3 = false\n",
            "    material = \"AISI 4140\"\n",
            "    part_number = \"PLT-002\"\n",
            "    bom_excluded = true\n",
            "    fea_defeature_min_radius_mm = 1.5\n",
            "}\n",
        );

        let doc = CstDocument::parse(src)?;
        assert_eq!(doc.to_text(), src);
        assert_eq!(doc.header().version, 1);
        assert_eq!(doc.header().units, Unit::Mm);
        assert_eq!(doc.header().lifecycle, LifecycleState::InWork);
        assert_eq!(doc.header().active_config, Some(ConfigId(2)));
        assert_eq!(doc.header().rollback, Some(FeatureId(3)));
        assert_eq!(doc.params().len(), 2);
        assert_eq!(doc.bodies().len(), 2);
        assert_eq!(doc.bodies()[1].name, "Boss \"Top\"");
        assert_eq!(doc.features().len(), 3);
        assert_eq!(doc.configs().len(), 1);
        assert_eq!(doc.configs()[0].material.as_deref(), Some("AISI 4140"));
        assert!(doc.configs()[0].bom_excluded);
        assert_eq!(doc.configs()[0].fea_defeature_min_radius_mm, Some(1.5));

        let crlf = "calibr 1\r\nunits in\r\nlifecycle in_work\r\nparam x = 1 in";
        let crlf_doc = CstDocument::parse(crlf)?;
        assert_eq!(crlf_doc.to_text(), crlf);
        Ok(())
    }

    #[test]
    fn canonical_hash_ignores_trivia_and_tracks_semantics() -> Result<(), Box<dyn std::error::Error>>
    {
        let a = CstDocument::parse(
            "# comment A\ncalibr 1\nunits mm\nlifecycle in_work\nparam w = 10 mm\n",
        )?;
        let b = CstDocument::parse(
            "calibr 1\n\nunits mm\nlifecycle in_work\n  param w = 10 mm # trailing\n",
        )?;
        let c = CstDocument::parse("calibr 1\nunits mm\nlifecycle in_work\nparam w = 12 mm\n")?;
        assert_eq!(a.content_hash(), b.content_hash());
        assert_ne!(a.content_hash(), c.content_hash());
        Ok(())
    }

    #[test]
    fn cst_assembly_directives_round_trip_and_canonical_format()
    -> Result<(), Box<dyn std::error::Error>> {
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "\n",
            "component 1 \"BaseFrame\" grounded {\n",
            "    # main structural frame\n",
            "    part_number = \"FRM-100\"\n",
            "    source = \"parts/frame.calibr\"\n",
            "}\n",
            "component 2 \"ArmSub\" parent=1 { source = \"parts/arm.calibr\"; translation = [10, 0, 0] }\n",
            "component 3 \"Fastener\" parent=2\n",
            "\n",
            "mate 1 concentric \"PivotPin\" {\n",
            "    a = 1:face:1:0:side:0\n",
            "    b = 2:face:1:0:side:0\n",
            "}\n",
            "mate 2 distance \"ClearanceStop\" suppressed { offset = 5 mm }\n",
            "\n",
            "model_state 1 \"ServiceOpen\" {\n",
            "    suppress_mate = 2\n",
            "    exploded = true\n",
            "}\n",
        );

        let doc = CstDocument::parse(src)?;
        assert_eq!(doc.to_text(), src);
        assert_eq!(doc.components().len(), 3);
        assert!(doc.components()[0].grounded);
        assert_eq!(doc.components()[0].parent, None);
        assert_eq!(
            doc.components()[0]
                .properties
                .get("part_number")
                .map(String::as_str),
            Some("\"FRM-100\"")
        );
        assert_eq!(doc.components()[1].parent, Some(1));
        assert_eq!(doc.components()[2].parent, Some(2));
        assert!(doc.components()[2].properties.is_empty());

        assert_eq!(doc.mates().len(), 2);
        assert_eq!(doc.mates()[0].kind, "concentric");
        assert!(!doc.mates()[0].suppressed);
        assert_eq!(doc.mates()[1].kind, "distance");
        assert!(doc.mates()[1].suppressed);

        assert_eq!(doc.model_states().len(), 1);
        assert_eq!(doc.model_states()[0].name, "ServiceOpen");
        assert_eq!(
            doc.model_states()[0]
                .overrides
                .get("exploded")
                .map(String::as_str),
            Some("true")
        );

        let canonical = doc.to_canonical_text();
        let reparsed = CstDocument::parse(&canonical)?;
        assert_eq!(reparsed.content_hash(), doc.content_hash());
        assert_eq!(reparsed.components().len(), 3);
        assert_eq!(reparsed.mates().len(), 2);
        assert_eq!(reparsed.model_states().len(), 1);

        // Programmatic builders also serialize losslessly.
        let built_comp = ComponentDecl::new(10, "Gear")
            .with_grounded(false)
            .with_parent(Some(1))
            .with_property("teeth", "24");
        let built_mate = MateDecl::new(10, "gear", "DriveRatio")
            .with_suppressed(false)
            .with_param("ratio", "2.0");
        let built_ms = ModelStateDecl::new(10, "Compact").with_override("exploded", "false");
        let rebuilt_src = format!(
            "calibr 1\nunits mm\nlifecycle in_work\n{}{}{}",
            built_comp.raw, built_mate.raw, built_ms.raw
        );
        let rebuilt_doc = CstDocument::parse(&rebuilt_src)?;
        assert_eq!(rebuilt_doc.to_text(), rebuilt_src);
        Ok(())
    }

    #[test]
    fn cst_external_link_round_trip_and_canonical_format() -> Result<(), Box<dyn std::error::Error>>
    {
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "\n",
            "external_link 1 step \"VendorHousing\" \"vendor/housing_rev_a.step\" blake3=deadbeef01234567 {\n",
            "    # preserve associative link options\n",
            "    heal_tol = 0.02 mm\n",
            "    unit_override = mm\n",
            "}\n",
            "external_link 2 ap242 \"ActuatorBody\" \"vendor/actuator.stp\" { rebind_mode = signature }\n",
            "external_link 3 iges \"LegacyBracket\" \"vendor/bracket.igs\"\n",
        );

        let doc = CstDocument::parse(src)?;
        assert_eq!(doc.to_text(), src);
        let links = doc.external_links();
        assert_eq!(links.len(), 3);
        assert_eq!(links[0].id, 1);
        assert_eq!(links[0].format, "step");
        assert_eq!(links[0].name, "VendorHousing");
        assert_eq!(links[0].path, "vendor/housing_rev_a.step");
        assert_eq!(links[0].content_blake3.as_deref(), Some("deadbeef01234567"));
        assert_eq!(
            links[0].params.get("heal_tol").map(String::as_str),
            Some("0.02 mm")
        );
        assert_eq!(links[1].id, 2);
        assert_eq!(links[1].format, "ap242");
        assert_eq!(links[1].content_blake3, None);
        assert_eq!(
            links[1].params.get("rebind_mode").map(String::as_str),
            Some("signature")
        );
        assert_eq!(links[2].id, 3);
        assert!(links[2].params.is_empty());

        let canonical = doc.to_canonical_text();
        let reparsed = CstDocument::parse(&canonical)?;
        assert_eq!(reparsed.content_hash(), doc.content_hash());
        assert_eq!(reparsed.external_links().len(), 3);
        assert_eq!(
            reparsed.external_links()[0].content_blake3.as_deref(),
            Some("deadbeef01234567")
        );

        let built = ExternalLinkDecl::new(10, "step", "Gearbox", "external/gearbox.step")
            .with_content_blake3(Some("0123456789abcdef".to_string()))
            .with_param("heal_tol", "0.01 mm");
        let built_src = format!("calibr 1\nunits mm\nlifecycle in_work\n{}", built.raw);
        let built_doc = CstDocument::parse(&built_src)?;
        assert_eq!(built_doc.to_text(), built_src);
        assert_eq!(built_doc.external_links().len(), 1);
        assert_eq!(built_doc.external_links()[0].id, 10);

        let dup_src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "external_link 1 step \"A\" \"a.step\"\n",
            "external_link 1 step \"B\" \"b.step\"\n",
        );
        assert!(CstDocument::parse(dup_src).is_err());
        Ok(())
    }

    #[test]
    fn parses_comma_and_semicolon_kv_blocks_preserving_vectors_and_quotes()
    -> Result<(), Box<dyn std::error::Error>> {
        let src = concat!(
            "calibr 1\n",
            "units in\n",
            "lifecycle in_work\n",
            "param w = 4\n",
            "body 1 \"Bracket\"\n",
            "feature 1 box \"Base\" body=1 { width = 80, height = 20, origin = (0, 0, 0), depth = w }\n",
            "feature 2 extrude \"Profile\" body=1 deps=1 {\n",
            "    plane = \"xz\"; points = \"[(0,0),(10,0),(10,5)]\", distance = 12;\n",
            "    symmetric = false\n",
            "}\n",
        );
        let doc = CstDocument::parse(src)?;
        let table = doc.parameter_table()?;
        assert_eq!(table.default_unit(), Unit::In);
        assert_eq!(doc.features().len(), 2);

        let f1 = &doc.features()[0].params;
        assert_eq!(f1.get("width").map(String::as_str), Some("80"));
        assert_eq!(f1.get("height").map(String::as_str), Some("20"));
        assert_eq!(f1.get("origin").map(String::as_str), Some("(0, 0, 0)"));
        assert_eq!(f1.get("depth").map(String::as_str), Some("w"));

        let f2 = &doc.features()[1].params;
        assert_eq!(f2.get("plane").map(String::as_str), Some("\"xz\""));
        assert_eq!(
            f2.get("points").map(String::as_str),
            Some("\"[(0,0),(10,0),(10,5)]\"")
        );
        assert_eq!(f2.get("distance").map(String::as_str), Some("12"));
        assert_eq!(f2.get("symmetric").map(String::as_str), Some("false"));

        let list_src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "body 1 \"Part\"\n",
            "feature 1 fillet \"Blend\" body=1 { edges = edge:1:0:cap_start:0, edge:1:0:cap_start:3, radius = 2 }\n",
        );
        let list_doc = CstDocument::parse(list_src)?;
        let f_blend = &list_doc.features()[0].params;
        assert_eq!(
            f_blend.get("edges").map(String::as_str),
            Some("edge:1:0:cap_start:0, edge:1:0:cap_start:3")
        );
        assert_eq!(f_blend.get("radius").map(String::as_str), Some("2"));

        let bad_src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "body 1 \"Part\"\n",
            "feature 1 box \"Bad\" body=1 { width = 80; stray_token }\n",
        );
        let err = CstDocument::parse(bad_src)
            .err()
            .ok_or("expected parse error for missing `=`")?;
        let msg = err.to_string();
        assert!(msg.contains("5") && msg.contains("stray_token") && msg.contains("key = value"));
        Ok(())
    }
}
