//! CST node types, trivia, block metadata, and lossless item renderers.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::ids::{BodyId, ConfigId, FeatureId};
use crate::lifecycle::LifecycleState;
use crate::units::Unit;

use super::parse::format_quoted_string;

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

/// Kind of non-semantic trivia line preserved in a [`super::CstDocument`].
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

/// Semantic header metadata projected from a [`super::CstDocument`].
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
    pub(super) indent: String,
    pub(super) comment_suffix: String,
    pub(super) eol: String,
}

impl HeaderLine {
    pub(super) fn new(directive: HeaderDirective) -> Self {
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
    pub(super) indent: String,
    pub(super) comment_suffix: String,
    pub(super) eol: String,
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
    pub(super) indent: String,
    pub(super) comment_suffix: String,
    pub(super) eol: String,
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
pub(super) enum BlockStyle {
    None,
    SingleLineEmpty,
    SingleLineInline,
    MultiLine,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum BlockLine {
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
pub(super) struct BlockMeta {
    pub(super) style: BlockStyle,
    pub(super) indent: String,
    pub(super) open_comment_suffix: String,
    pub(super) open_eol: String,
    pub(super) lines: Vec<BlockLine>,
    pub(super) close_raw: String,
    pub(super) close_eol: String,
    pub(super) child_indent: String,
}

impl BlockMeta {
    pub(super) fn new_empty(has_entries: bool) -> Self {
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

    pub(super) fn ensure_eol(&mut self, default_eol: &str) -> Option<bool> {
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

pub(super) fn format_deps_list(deps: &[FeatureId]) -> String {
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
    pub(super) meta: BlockMeta,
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
    pub(super) meta: BlockMeta,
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
    pub(super) meta: BlockMeta,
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
    pub(super) meta: BlockMeta,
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
    pub(super) meta: BlockMeta,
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
    pub(super) meta: BlockMeta,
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

/// Top-level item inside a lossless [`super::CstDocument`].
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
