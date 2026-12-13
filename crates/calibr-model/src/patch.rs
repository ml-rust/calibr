//! Atomic, invertible CST patches for lossless mutations and deterministic undo/redo.

use serde::{Deserialize, Serialize};

use crate::config::Configuration;
use crate::cst::{
    BodyDecl, ConfigDecl, CstDocument, CstItem, FeatureDecl, HeaderDirective, ParamDecl,
};
use crate::error::ModelError;
use crate::expr::{Expr, is_valid_param_name};
use crate::ids::{BodyId, ConfigId, FeatureId};
use crate::lifecycle::LifecycleState;
use crate::units::Unit;

/// Atomic patch operation targeting a [`CstDocument`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PatchOp {
    /// Updates the default document unit header (`units <unit>`).
    SetHeaderUnits(Unit),
    /// Transitions the document lifecycle state (`lifecycle <state>`).
    SetLifecycle(LifecycleState),
    /// Sets or clears the active configuration header (`active_config <id>`).
    SetActiveConfig(Option<ConfigId>),
    /// Sets or clears the rollback cursor header (`rollback <feature_id>`).
    SetRollbackCursor(Option<FeatureId>),
    /// Inserts or updates a named model parameter expression (`param <name> = <expr>`).
    UpsertParam {
        /// Parameter identifier.
        name: String,
        /// Parametric expression string.
        expr: String,
    },
    /// Removes a named model parameter.
    RemoveParam(String),
    /// Inserts or renames a solid/surface body (`body <id> "<name>"`).
    UpsertBody {
        /// Body identifier.
        id: BodyId,
        /// Human-readable body name.
        name: String,
    },
    /// Removes an unused body declaration.
    RemoveBody(BodyId),
    /// Inserts a feature declaration before `before` (or at the end of features when `None`).
    InsertFeature {
        /// Target feature before which to insert (`None` appends after the last feature).
        before: Option<FeatureId>,
        /// Feature declaration to insert.
        feature: Box<FeatureDecl>,
    },
    /// Sets (`Some(value)`) or removes (`None`) a key inside a feature's property block.
    UpdateFeatureParam {
        /// Target feature identifier.
        feature_id: FeatureId,
        /// Property key name.
        key: String,
        /// New property value, or `None` to remove the key.
        value: Option<String>,
    },
    /// Removes a feature declaration by identifier.
    RemoveFeature(FeatureId),
    /// Renames a feature declaration by identifier (`feature <id> <kind> "<name>"`).
    RenameFeature {
        /// Target feature identifier.
        feature_id: FeatureId,
        /// New human-readable feature name.
        name: String,
    },
    /// Sets or clears direct suppression on a feature node.
    SetFeatureSuppressed {
        /// Target feature identifier.
        feature_id: FeatureId,
        /// New direct suppression state.
        suppressed: bool,
    },
    /// Assigns or clears the owning body of a feature node.
    SetFeatureBody {
        /// Target feature identifier.
        feature_id: FeatureId,
        /// Owning body identifier, or `None` to unassign.
        body: Option<BodyId>,
    },
    /// Reorders `feature_id` immediately before `before` (or after the last feature when `None`).
    MoveFeatureBefore {
        /// Feature to move.
        feature_id: FeatureId,
        /// Target feature before which `feature_id` is placed (`None` moves to end).
        before: Option<FeatureId>,
    },
    /// Inserts or updates a configuration / family-table entry.
    UpsertConfig(Box<Configuration>),
    /// Removes a configuration / family-table entry.
    RemoveConfig(ConfigId),
}

/// Ordered atomic batch of [`PatchOp`] mutations with lossless undo inversion.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CstPatch {
    /// Sequential patch operations applied atomically as one transaction.
    pub ops: Vec<PatchOp>,
}

impl CstPatch {
    /// Creates an empty [`CstPatch`].
    pub fn new(ops: Vec<PatchOp>) -> Self {
        Self { ops }
    }

    /// Creates a single-operation [`CstPatch`].
    pub fn single(op: PatchOp) -> Self {
        Self { ops: vec![op] }
    }

    /// Returns `true` when this patch contains no operations.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }
}

impl CstDocument {
    /// Validates and applies `patch` atomically to `self`, returning its exact inverse [`CstPatch`].
    ///
    /// On any validation, lifecycle, or reference error, `self` is left completely untouched.
    pub fn apply_patch(&mut self, patch: &CstPatch) -> Result<CstPatch, ModelError> {
        let mut staged = self.clone();
        let mut inverse_ops = Vec::with_capacity(patch.ops.len());

        for op in &patch.ops {
            let inv = apply_single_op(&mut staged, op)?;
            inverse_ops.push(inv);
        }

        validate_staged_references(&staged)?;
        inverse_ops.reverse();
        *self = staged;
        Ok(CstPatch { ops: inverse_ops })
    }
}

fn require_editable(doc: &CstDocument, action: &str) -> Result<(), ModelError> {
    let state = doc.header().lifecycle;
    if !state.is_editable() {
        return Err(ModelError::LifecycleImmutable {
            state,
            action: action.to_string(),
        });
    }
    Ok(())
}

fn apply_single_op(doc: &mut CstDocument, op: &PatchOp) -> Result<PatchOp, ModelError> {
    match op {
        PatchOp::SetHeaderUnits(units) => {
            require_editable(doc, "set header units")?;
            let old = doc.header().units;
            doc.upsert_header_directive(HeaderDirective::Units(*units));
            Ok(PatchOp::SetHeaderUnits(old))
        }
        PatchOp::SetLifecycle(next) => {
            let old = doc.header().lifecycle;
            let validated = old.transition_to(*next)?;
            doc.upsert_header_directive(HeaderDirective::Lifecycle(validated));
            Ok(PatchOp::SetLifecycle(old))
        }
        PatchOp::SetActiveConfig(cid_opt) => {
            require_editable(doc, "set active config")?;
            let old = doc.header().active_config;
            match cid_opt {
                Some(cid) => {
                    if !doc.configs().iter().any(|c| c.id == *cid) {
                        return Err(ModelError::UnknownConfig(*cid));
                    }
                    doc.upsert_header_directive(HeaderDirective::ActiveConfig(*cid));
                }
                None => {
                    doc.remove_header_directive(|d| matches!(d, HeaderDirective::ActiveConfig(_)));
                }
            }
            Ok(PatchOp::SetActiveConfig(old))
        }
        PatchOp::SetRollbackCursor(fid_opt) => {
            require_editable(doc, "set rollback cursor")?;
            let old = doc.header().rollback;
            match fid_opt {
                Some(fid) => {
                    if !doc.features().iter().any(|f| f.id == *fid) {
                        return Err(ModelError::InvalidRollbackCursor(*fid));
                    }
                    doc.upsert_header_directive(HeaderDirective::Rollback(*fid));
                }
                None => {
                    doc.remove_header_directive(|d| matches!(d, HeaderDirective::Rollback(_)));
                }
            }
            Ok(PatchOp::SetRollbackCursor(old))
        }
        PatchOp::UpsertParam { name, expr } => apply_upsert_param(doc, name, expr),
        PatchOp::RemoveParam(name) => apply_remove_param(doc, name),
        PatchOp::UpsertBody { id, name } => apply_upsert_body(doc, *id, name),
        PatchOp::RemoveBody(id) => apply_remove_body(doc, *id),
        PatchOp::InsertFeature { before, feature } => apply_insert_feature(doc, *before, feature),
        PatchOp::UpdateFeatureParam {
            feature_id,
            key,
            value,
        } => apply_update_feature_param(doc, *feature_id, key, value.as_deref()),
        PatchOp::RemoveFeature(id) => apply_remove_feature(doc, *id),
        PatchOp::RenameFeature { feature_id, name } => apply_rename_feature(doc, *feature_id, name),
        PatchOp::SetFeatureSuppressed {
            feature_id,
            suppressed,
        } => apply_set_feature_suppressed(doc, *feature_id, *suppressed),
        PatchOp::SetFeatureBody { feature_id, body } => {
            apply_set_feature_body(doc, *feature_id, *body)
        }
        PatchOp::MoveFeatureBefore { feature_id, before } => {
            apply_move_feature_before(doc, *feature_id, *before)
        }
        PatchOp::UpsertConfig(cfg) => apply_upsert_config(doc, cfg),
        PatchOp::RemoveConfig(cid) => apply_remove_config(doc, *cid),
    }
}

fn apply_upsert_param(
    doc: &mut CstDocument,
    name: &str,
    expr: &str,
) -> Result<PatchOp, ModelError> {
    require_editable(doc, "upsert parameter")?;
    if !is_valid_param_name(name) {
        return Err(ModelError::PatchError(format!(
            "invalid parameter name `{name}`"
        )));
    }
    Expr::parse(expr)?;
    for item in &mut doc.items {
        if let CstItem::Param(p) = item
            && p.name == name
        {
            let old_expr = p.expr.clone();
            p.set_expr(expr);
            return Ok(PatchOp::UpsertParam {
                name: name.to_string(),
                expr: old_expr,
            });
        }
    }
    let insert_idx = find_insert_after(doc, |i| matches!(i, CstItem::Param(_)))
        .or_else(|| find_insert_after(doc, |i| matches!(i, CstItem::Header(_))))
        .unwrap_or(0);
    if insert_idx == doc.items.len() {
        doc.ensure_last_item_eol();
    }
    doc.items
        .insert(insert_idx, CstItem::Param(ParamDecl::new(name, expr)));
    Ok(PatchOp::RemoveParam(name.to_string()))
}

fn apply_remove_param(doc: &mut CstDocument, name: &str) -> Result<PatchOp, ModelError> {
    require_editable(doc, "remove parameter")?;
    let pos = doc
        .items
        .iter()
        .position(|item| matches!(item, CstItem::Param(p) if p.name == name))
        .ok_or_else(|| ModelError::UnknownParameter(name.to_string()))?;
    let removed = doc.items.remove(pos);
    let old_expr = match removed {
        CstItem::Param(p) => p.expr,
        _ => return Err(ModelError::UnknownParameter(name.to_string())),
    };
    Ok(PatchOp::UpsertParam {
        name: name.to_string(),
        expr: old_expr,
    })
}

fn apply_upsert_body(doc: &mut CstDocument, id: BodyId, name: &str) -> Result<PatchOp, ModelError> {
    require_editable(doc, "upsert body")?;
    for item in &mut doc.items {
        if let CstItem::Body(b) = item
            && b.id == id
        {
            let old_name = b.name.clone();
            b.set_name(name);
            return Ok(PatchOp::UpsertBody { id, name: old_name });
        }
    }
    let insert_idx = find_insert_after(doc, |i| matches!(i, CstItem::Body(_)))
        .or_else(|| find_insert_after(doc, |i| matches!(i, CstItem::Param(_))))
        .or_else(|| find_insert_after(doc, |i| matches!(i, CstItem::Header(_))))
        .unwrap_or(0);
    if insert_idx == doc.items.len() {
        doc.ensure_last_item_eol();
    }
    doc.items
        .insert(insert_idx, CstItem::Body(BodyDecl::new(id, name)));
    Ok(PatchOp::RemoveBody(id))
}

fn apply_remove_body(doc: &mut CstDocument, id: BodyId) -> Result<PatchOp, ModelError> {
    require_editable(doc, "remove body")?;
    let pos = doc
        .items
        .iter()
        .position(|item| matches!(item, CstItem::Body(b) if b.id == id))
        .ok_or(ModelError::UnknownBody(id))?;
    let removed = doc.items.remove(pos);
    let old_name = match removed {
        CstItem::Body(b) => b.name,
        _ => return Err(ModelError::UnknownBody(id)),
    };
    Ok(PatchOp::UpsertBody { id, name: old_name })
}

fn apply_insert_feature(
    doc: &mut CstDocument,
    before: Option<FeatureId>,
    feature: &FeatureDecl,
) -> Result<PatchOp, ModelError> {
    require_editable(doc, "insert feature")?;
    if feature.kind.trim().is_empty() {
        return Err(ModelError::PatchError(
            "feature kind cannot be empty".to_string(),
        ));
    }
    if doc.features().iter().any(|f| f.id == feature.id) {
        return Err(ModelError::PatchError(format!(
            "duplicate feature id {}",
            feature.id
        )));
    }
    let insert_idx = find_feature_insert_idx(doc, before)?;
    if insert_idx == doc.items.len() {
        doc.ensure_last_item_eol();
    }
    doc.items
        .insert(insert_idx, CstItem::Feature(feature.clone()));
    Ok(PatchOp::RemoveFeature(feature.id))
}

fn apply_update_feature_param(
    doc: &mut CstDocument,
    feature_id: FeatureId,
    key: &str,
    value: Option<&str>,
) -> Result<PatchOp, ModelError> {
    require_editable(doc, "update feature parameter")?;
    if key.trim().is_empty() {
        return Err(ModelError::PatchError(
            "feature parameter key cannot be empty".to_string(),
        ));
    }
    if let Some(val) = value
        && val.trim().is_empty()
    {
        return Err(ModelError::PatchError(
            "feature parameter value cannot be empty".to_string(),
        ));
    }
    for item in &mut doc.items {
        if let CstItem::Feature(f) = item
            && f.id == feature_id
        {
            let old_value = f.params.get(key).cloned();
            f.set_param_value(key, value);
            return Ok(PatchOp::UpdateFeatureParam {
                feature_id,
                key: key.to_string(),
                value: old_value,
            });
        }
    }
    Err(ModelError::UnknownFeature(feature_id))
}

fn apply_remove_feature(doc: &mut CstDocument, id: FeatureId) -> Result<PatchOp, ModelError> {
    require_editable(doc, "remove feature")?;
    let pos = doc
        .items
        .iter()
        .position(|item| matches!(item, CstItem::Feature(f) if f.id == id))
        .ok_or(ModelError::UnknownFeature(id))?;
    let next_feature_id = doc.items[pos + 1..].iter().find_map(|item| match item {
        CstItem::Feature(f) => Some(f.id),
        _ => None,
    });
    let removed = doc.items.remove(pos);
    let old_feature = match removed {
        CstItem::Feature(f) => f,
        _ => return Err(ModelError::UnknownFeature(id)),
    };
    Ok(PatchOp::InsertFeature {
        before: next_feature_id,
        feature: Box::new(old_feature),
    })
}

fn apply_rename_feature(
    doc: &mut CstDocument,
    feature_id: FeatureId,
    name: &str,
) -> Result<PatchOp, ModelError> {
    require_editable(doc, "rename feature")?;
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(ModelError::PatchError(
            "feature name cannot be empty".to_string(),
        ));
    }
    for item in &mut doc.items {
        if let CstItem::Feature(f) = item
            && f.id == feature_id
        {
            let old_name = f.name.clone();
            f.name = trimmed.to_string();
            f.rerender_header_only();
            return Ok(PatchOp::RenameFeature {
                feature_id,
                name: old_name,
            });
        }
    }
    Err(ModelError::UnknownFeature(feature_id))
}

fn apply_set_feature_suppressed(
    doc: &mut CstDocument,
    feature_id: FeatureId,
    suppressed: bool,
) -> Result<PatchOp, ModelError> {
    require_editable(doc, "set feature suppressed")?;
    for item in &mut doc.items {
        if let CstItem::Feature(f) = item
            && f.id == feature_id
        {
            let old_suppressed = f.suppressed;
            f.suppressed = suppressed;
            f.rerender_header_only();
            return Ok(PatchOp::SetFeatureSuppressed {
                feature_id,
                suppressed: old_suppressed,
            });
        }
    }
    Err(ModelError::UnknownFeature(feature_id))
}

fn apply_set_feature_body(
    doc: &mut CstDocument,
    feature_id: FeatureId,
    body: Option<BodyId>,
) -> Result<PatchOp, ModelError> {
    require_editable(doc, "set feature body")?;
    if let Some(bid) = body
        && !doc.bodies().iter().any(|b| b.id == bid)
    {
        return Err(ModelError::UnknownBody(bid));
    }
    for item in &mut doc.items {
        if let CstItem::Feature(f) = item
            && f.id == feature_id
        {
            let old_body = f.body;
            f.body = body;
            f.rerender_header_only();
            return Ok(PatchOp::SetFeatureBody {
                feature_id,
                body: old_body,
            });
        }
    }
    Err(ModelError::UnknownFeature(feature_id))
}

fn apply_move_feature_before(
    doc: &mut CstDocument,
    feature_id: FeatureId,
    before: Option<FeatureId>,
) -> Result<PatchOp, ModelError> {
    require_editable(doc, "move feature")?;
    let pos = doc
        .items
        .iter()
        .position(|item| matches!(item, CstItem::Feature(f) if f.id == feature_id))
        .ok_or(ModelError::UnknownFeature(feature_id))?;
    let old_next = doc.items[pos + 1..].iter().find_map(|item| match item {
        CstItem::Feature(f) => Some(f.id),
        _ => None,
    });
    if let Some(target) = before {
        if !doc.features().iter().any(|f| f.id == target) {
            return Err(ModelError::UnknownFeature(target));
        }
        if target == feature_id {
            return Ok(PatchOp::MoveFeatureBefore {
                feature_id,
                before: old_next,
            });
        }
    }

    let moved = doc.items.remove(pos);
    let insert_idx = find_feature_insert_idx(doc, before)?;
    if insert_idx == doc.items.len() {
        doc.ensure_last_item_eol();
    }
    doc.items.insert(insert_idx, moved);
    Ok(PatchOp::MoveFeatureBefore {
        feature_id,
        before: old_next,
    })
}

fn apply_upsert_config(doc: &mut CstDocument, cfg: &Configuration) -> Result<PatchOp, ModelError> {
    require_editable(doc, "upsert configuration")?;
    validate_configuration(cfg)?;
    for item in &mut doc.items {
        if let CstItem::Config(existing) = item
            && existing.id == cfg.id
        {
            let old_cfg = Configuration::from(&*existing);
            existing.name = cfg.name.clone();
            existing.param_overrides = cfg.param_overrides.clone();
            existing.suppress_overrides = cfg.suppress_overrides.clone();
            existing.material = cfg.material.clone();
            existing.part_number = cfg.part_number.clone();
            existing.bom_excluded = cfg.bom_excluded;
            existing.fea_defeature_min_radius_mm = cfg.fea_defeature_min_radius_mm;
            existing.rebuild_from_fields();
            return Ok(PatchOp::UpsertConfig(Box::new(old_cfg)));
        }
    }
    doc.ensure_last_item_eol();
    doc.items
        .push(CstItem::Config(ConfigDecl::from(cfg.clone())));
    Ok(PatchOp::RemoveConfig(cfg.id))
}

fn apply_remove_config(doc: &mut CstDocument, cid: ConfigId) -> Result<PatchOp, ModelError> {
    require_editable(doc, "remove configuration")?;
    let pos = doc
        .items
        .iter()
        .position(|item| matches!(item, CstItem::Config(c) if c.id == cid))
        .ok_or(ModelError::UnknownConfig(cid))?;
    let removed = doc.items.remove(pos);
    let old_cfg = match removed {
        CstItem::Config(c) => Configuration::from(&c),
        _ => return Err(ModelError::UnknownConfig(cid)),
    };
    Ok(PatchOp::UpsertConfig(Box::new(old_cfg)))
}

fn find_feature_insert_idx(
    doc: &CstDocument,
    before: Option<FeatureId>,
) -> Result<usize, ModelError> {
    match before {
        Some(target) => doc
            .items
            .iter()
            .position(|item| matches!(item, CstItem::Feature(f) if f.id == target))
            .ok_or(ModelError::UnknownFeature(target)),
        None => Ok(find_insert_after(doc, |i| matches!(i, CstItem::Feature(_)))
            .or_else(|| find_insert_after(doc, |i| matches!(i, CstItem::Body(_))))
            .or_else(|| find_insert_after(doc, |i| matches!(i, CstItem::Param(_))))
            .or_else(|| find_insert_after(doc, |i| matches!(i, CstItem::Header(_))))
            .unwrap_or(doc.items.len())),
    }
}

fn find_insert_after(doc: &CstDocument, pred: impl Fn(&CstItem) -> bool) -> Option<usize> {
    let mut last = None;
    for (idx, item) in doc.items.iter().enumerate() {
        if pred(item) {
            last = Some(idx + 1);
        }
    }
    last
}

fn validate_configuration(cfg: &Configuration) -> Result<(), ModelError> {
    for (name, expr_text) in &cfg.param_overrides {
        if !is_valid_param_name(name) {
            return Err(ModelError::PatchError(format!(
                "invalid override parameter name `{name}`"
            )));
        }
        Expr::parse(expr_text)?;
    }
    if let Some(min_r) = cfg.fea_defeature_min_radius_mm
        && (!min_r.is_finite() || min_r < 0.0)
    {
        return Err(ModelError::PatchError(
            "fea_defeature_min_radius_mm must be finite and non-negative".to_string(),
        ));
    }
    Ok(())
}

fn validate_staged_references(doc: &CstDocument) -> Result<(), ModelError> {
    let hdr = doc.header();
    if let Some(cid) = hdr.active_config
        && !doc.configs().iter().any(|c| c.id == cid)
    {
        return Err(ModelError::UnknownConfig(cid));
    }
    if let Some(fid) = hdr.rollback
        && !doc.features().iter().any(|f| f.id == fid)
    {
        return Err(ModelError::InvalidRollbackCursor(fid));
    }
    for feat in doc.features() {
        if let Some(bid) = feat.body
            && !doc.bodies().iter().any(|b| b.id == bid)
        {
            return Err(ModelError::UnknownBody(bid));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_preserves_untouched_trivia_and_supports_lossless_undo_redo()
    -> Result<(), Box<dyn std::error::Error>> {
        let src = concat!(
            "# untouched header comment\n",
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "\n",
            "param width = 40 mm # untouched param comment\n",
            "body 1 \"Part\"\n",
            "feature 1 sketch \"Base\" body=1\n",
            "feature 2 extrude \"Pad\" body=1 deps=1 {\n",
            "    # keep this internal comment\n",
            "    depth = 10 mm\n",
            "}\n",
        );

        let mut doc = CstDocument::parse(src)?;
        let original_text = doc.to_text();
        let original_hash = doc.content_hash();

        let forward = CstPatch::new(vec![
            PatchOp::UpsertParam {
                name: "width".to_string(),
                expr: "60 mm".to_string(),
            },
            PatchOp::UpdateFeatureParam {
                feature_id: FeatureId(2),
                key: "depth".to_string(),
                value: Some("25 mm".to_string()),
            },
            PatchOp::UpdateFeatureParam {
                feature_id: FeatureId(2),
                key: "symmetric".to_string(),
                value: Some("true".to_string()),
            },
            PatchOp::SetFeatureSuppressed {
                feature_id: FeatureId(2),
                suppressed: true,
            },
            PatchOp::MoveFeatureBefore {
                feature_id: FeatureId(2),
                before: Some(FeatureId(1)),
            },
        ]);

        let inverse = doc.apply_patch(&forward)?;
        let mutated_text = doc.to_text();
        assert!(mutated_text.contains("# untouched header comment"));
        assert!(mutated_text.contains("# untouched param comment"));
        assert!(mutated_text.contains("# keep this internal comment"));
        assert!(mutated_text.contains("param width = 60 mm # untouched param comment"));
        assert_eq!(doc.features()[0].id, FeatureId(2));
        assert!(doc.features()[0].suppressed);
        assert_ne!(doc.content_hash(), original_hash);

        let redo = doc.apply_patch(&inverse)?;
        assert_eq!(doc.to_text(), original_text);
        assert_eq!(doc.content_hash(), original_hash);

        let _inv2 = doc.apply_patch(&redo)?;
        assert_eq!(doc.to_text(), mutated_text);
        Ok(())
    }

    #[test]
    fn patch_rolls_back_atomically_on_error_and_enforces_lifecycle()
    -> Result<(), Box<dyn std::error::Error>> {
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "param w = 10 mm\n",
            "body 1 \"Main\"\n",
            "feature 1 sketch \"S\" body=1\n",
        );
        let mut doc = CstDocument::parse(src)?;
        let snapshot = doc.to_text();

        let bad_patch = CstPatch::new(vec![
            PatchOp::UpsertParam {
                name: "w".to_string(),
                expr: "99 mm".to_string(),
            },
            PatchOp::SetRollbackCursor(Some(FeatureId(999))),
        ]);
        let err = doc.apply_patch(&bad_patch);
        assert!(matches!(
            err,
            Err(ModelError::InvalidRollbackCursor(FeatureId(999)))
        ));
        assert_eq!(doc.to_text(), snapshot);

        let to_review = CstPatch::single(PatchOp::SetLifecycle(LifecycleState::InReview));
        let _inv = doc.apply_patch(&to_review)?;
        let edit_in_review = CstPatch::single(PatchOp::UpsertParam {
            name: "w".to_string(),
            expr: "20 mm".to_string(),
        });
        assert!(matches!(
            doc.apply_patch(&edit_in_review),
            Err(ModelError::LifecycleImmutable {
                state: LifecycleState::InReview,
                ..
            })
        ));
        assert_eq!(doc.params()[0].expr, "10 mm");
        Ok(())
    }

    #[test]
    fn patch_insert_remove_feature_and_config_round_trip() -> Result<(), Box<dyn std::error::Error>>
    {
        let mut doc = CstDocument::new(Unit::Mm);
        let original = doc.to_text();

        let feature = FeatureDecl::new(FeatureId(1), "sketch", "Base").with_param("plane", "xy");
        let cfg = Configuration::new(ConfigId(1), "Default");
        let fwd = CstPatch::new(vec![
            PatchOp::InsertFeature {
                before: None,
                feature: Box::new(feature),
            },
            PatchOp::UpsertConfig(Box::new(cfg)),
            PatchOp::SetActiveConfig(Some(ConfigId(1))),
        ]);
        let inv = doc.apply_patch(&fwd)?;
        assert_eq!(doc.features().len(), 1);
        assert_eq!(doc.configs().len(), 1);
        assert_eq!(doc.header().active_config, Some(ConfigId(1)));

        let redo = doc.apply_patch(&inv)?;
        assert_eq!(doc.to_text(), original);

        let _inv2 = doc.apply_patch(&redo)?;
        assert_eq!(doc.features().len(), 1);
        assert_eq!(doc.configs().len(), 1);
        Ok(())
    }

    #[test]
    fn patch_rename_feature_round_trip_and_rejects_empty_name()
    -> Result<(), Box<dyn std::error::Error>> {
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "body 1 \"Part\"\n",
            "feature 1 sketch \"Base\" body=1\n",
            "feature 2 extrude \"Pad\" body=1 deps=1 {\n",
            "    # preserve inner comment\n",
            "    depth = 12 mm\n",
            "}\n",
        );
        let mut doc = CstDocument::parse(src)?;
        let original = doc.to_text();

        let empty_err = doc.apply_patch(&CstPatch::single(PatchOp::RenameFeature {
            feature_id: FeatureId(2),
            name: "   ".to_string(),
        }));
        assert!(empty_err.is_err());
        assert_eq!(doc.to_text(), original);

        let rename_fwd = CstPatch::single(PatchOp::RenameFeature {
            feature_id: FeatureId(2),
            name: "Main Boss".to_string(),
        });
        let rename_inv = doc.apply_patch(&rename_fwd)?;
        assert_eq!(doc.features()[1].name, "Main Boss");
        assert!(doc.to_text().contains("feature 2 extrude \"Main Boss\""));
        assert!(doc.to_text().contains("# preserve inner comment"));

        let _redo = doc.apply_patch(&rename_inv)?;
        assert_eq!(doc.to_text(), original);
        assert_eq!(doc.features()[1].name, "Pad");
        Ok(())
    }
}
