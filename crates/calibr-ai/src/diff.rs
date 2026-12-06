//! 3D visual and semantic Git diff engine comparing parametric CST revisions and dry-run patches.

use std::collections::{BTreeMap, BTreeSet};

use calibr_features::{EvaluatorConfig, PartEvaluation, evaluate_document};
use calibr_model::{BodyId, ConfigId, ContentHash, CstDocument, CstPatch, FeatureDecl, FeatureId};
use calibr_sketch::Sketch2d;
use serde::{Deserialize, Serialize};

use crate::error::AiError;

const KG_M3_TO_KG_MM3: f64 = 1e-9;

/// Change classification for a parameter, feature, or evaluated solid body between revisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DiffStatus {
    /// Entity is identical in both revisions.
    Unchanged,
    /// Entity exists only in the new revision.
    Added,
    /// Entity existed only in the old revision.
    Removed,
    /// Entity exists in both revisions with changed definition or geometry.
    Modified,
}

/// Parametric expression diff entry for a top-level model parameter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamDiff {
    /// Parameter identifier.
    pub name: String,
    /// Parameter change classification.
    pub status: DiffStatus,
    /// Expression string in the old document (`None` when added).
    pub old_expr: Option<String>,
    /// Expression string in the new document (`None` when removed).
    pub new_expr: Option<String>,
}

/// Feature-tree diff entry for a parametric feature node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureDiff {
    /// Stable feature identifier.
    pub id: FeatureId,
    /// Feature name (preferring the new revision when present).
    pub name: String,
    /// Feature kind keyword (preferring the new revision when present).
    pub kind: String,
    /// Feature change classification.
    pub status: DiffStatus,
}

/// Evaluated 3D solid body diff entry including mass and centroid deltas.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyDiff {
    /// Stable body identifier.
    pub id: BodyId,
    /// Body name (preferring the new revision when present).
    pub name: String,
    /// Solid geometry change classification.
    pub status: DiffStatus,
    /// Signed volume delta (`new - old`) in cubic millimeters.
    pub volume_delta_mm3: f64,
    /// Signed surface area delta (`new - old`) in square millimeters.
    pub surface_area_delta_mm2: f64,
    /// Signed mass delta (`new - old`) in kilograms.
    pub mass_delta_kg: f64,
    /// Centroid shift vector (`new - old`) in millimeters (`[0.0, 0.0, 0.0]` when added or removed).
    pub centroid_shift_mm: [f64; 3],
}

/// High-level summary of feature-tree changes and aggregate 3D volume/mass impact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffSummary {
    /// Number of features added in the new revision.
    pub added_features: usize,
    /// Number of features removed from the old revision.
    pub removed_features: usize,
    /// Number of features modified between revisions.
    pub modified_features: usize,
    /// Signed total solid volume delta (`new - old`) in cubic millimeters.
    pub volume_delta_mm3: f64,
    /// Signed total solid mass delta (`new - old`) in kilograms.
    pub mass_delta_kg: f64,
}

/// Complete deterministic semantic and 3D B-Rep comparison between two [`CstDocument`] revisions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelDiff {
    /// Canonical BLAKE3 hash of the old CST document.
    pub old_hash: ContentHash,
    /// Canonical BLAKE3 hash of the new CST document.
    pub new_hash: ContentHash,
    /// Aggregate feature count and volumetric/mass deltas.
    pub summary: DiffSummary,
    /// Per-parameter diffs ordered deterministically by parameter name.
    pub params: Vec<ParamDiff>,
    /// Per-feature diffs ordered deterministically by [`FeatureId`].
    pub features: Vec<FeatureDiff>,
    /// Per-body 3D B-Rep diffs ordered deterministically by [`BodyId`].
    pub bodies: Vec<BodyDiff>,
}

/// Evaluates `old_doc` and `new_doc` under `config_id` and returns their exact parametric and 3D [`ModelDiff`].
pub fn diff_documents(
    old_doc: &CstDocument,
    new_doc: &CstDocument,
    config_id: Option<ConfigId>,
    cfg: &EvaluatorConfig,
) -> Result<ModelDiff, AiError> {
    let empty_sketches: BTreeMap<String, Sketch2d> = BTreeMap::new();
    let old_eval = evaluate_document(old_doc, config_id, &empty_sketches, cfg)?;
    let new_eval = evaluate_document(new_doc, config_id, &empty_sketches, cfg)?;

    let params = diff_params(old_doc, new_doc);
    let features = diff_features(old_doc, new_doc);
    let density_mm = cfg.density_kg_m3 * KG_M3_TO_KG_MM3;
    let bodies = diff_bodies(&old_eval, &new_eval, density_mm)?;

    let mut added_features = 0usize;
    let mut removed_features = 0usize;
    let mut modified_features = 0usize;
    for feat in &features {
        match feat.status {
            DiffStatus::Added => added_features += 1,
            DiffStatus::Removed => removed_features += 1,
            DiffStatus::Modified => modified_features += 1,
            DiffStatus::Unchanged => {}
        }
    }

    let old_vol = old_eval.combined_mass.as_ref().map_or(0.0, |m| m.volume);
    let new_vol = new_eval.combined_mass.as_ref().map_or(0.0, |m| m.volume);
    let old_mass = old_eval.combined_mass.as_ref().map_or(0.0, |m| m.mass);
    let new_mass = new_eval.combined_mass.as_ref().map_or(0.0, |m| m.mass);

    let summary = DiffSummary {
        added_features,
        removed_features,
        modified_features,
        volume_delta_mm3: clean_zero(new_vol - old_vol),
        mass_delta_kg: clean_zero(new_mass - old_mass),
    };

    Ok(ModelDiff {
        old_hash: old_doc.content_hash(),
        new_hash: new_doc.content_hash(),
        summary,
        params,
        features,
        bodies,
    })
}

/// Applies `patch` non-destructively to a staged clone of `doc` and returns the exact 3D [`ModelDiff`]
/// without mutating `doc`.
pub fn preview_patch_diff(
    doc: &CstDocument,
    patch: &CstPatch,
    config_id: Option<ConfigId>,
    cfg: &EvaluatorConfig,
) -> Result<ModelDiff, AiError> {
    let mut staged = doc.clone();
    let _inverse = staged.apply_patch(patch)?;
    diff_documents(doc, &staged, config_id, cfg)
}

fn diff_params(old_doc: &CstDocument, new_doc: &CstDocument) -> Vec<ParamDiff> {
    let old_map: BTreeMap<&str, &str> = old_doc
        .params()
        .into_iter()
        .map(|p| (p.name.as_str(), p.expr.as_str()))
        .collect();
    let new_map: BTreeMap<&str, &str> = new_doc
        .params()
        .into_iter()
        .map(|p| (p.name.as_str(), p.expr.as_str()))
        .collect();

    let all_names: BTreeSet<&str> = old_map.keys().chain(new_map.keys()).copied().collect();
    let mut out = Vec::with_capacity(all_names.len());

    for name in all_names {
        let entry = match (old_map.get(name), new_map.get(name)) {
            (Some(&old_expr), Some(&new_expr)) => ParamDiff {
                name: name.to_string(),
                status: if old_expr == new_expr {
                    DiffStatus::Unchanged
                } else {
                    DiffStatus::Modified
                },
                old_expr: Some(old_expr.to_string()),
                new_expr: Some(new_expr.to_string()),
            },
            (None, Some(&new_expr)) => ParamDiff {
                name: name.to_string(),
                status: DiffStatus::Added,
                old_expr: None,
                new_expr: Some(new_expr.to_string()),
            },
            (Some(&old_expr), None) => ParamDiff {
                name: name.to_string(),
                status: DiffStatus::Removed,
                old_expr: Some(old_expr.to_string()),
                new_expr: None,
            },
            (None, None) => continue,
        };
        out.push(entry);
    }

    out
}

fn diff_features(old_doc: &CstDocument, new_doc: &CstDocument) -> Vec<FeatureDiff> {
    let old_map: BTreeMap<FeatureId, &FeatureDecl> =
        old_doc.features().into_iter().map(|f| (f.id, f)).collect();
    let new_map: BTreeMap<FeatureId, &FeatureDecl> =
        new_doc.features().into_iter().map(|f| (f.id, f)).collect();

    let all_ids: BTreeSet<FeatureId> = old_map.keys().chain(new_map.keys()).copied().collect();
    let mut out = Vec::with_capacity(all_ids.len());

    for id in all_ids {
        let entry = match (old_map.get(&id), new_map.get(&id)) {
            (Some(&old_f), Some(&new_f)) => FeatureDiff {
                id,
                name: new_f.name.clone(),
                kind: new_f.kind.clone(),
                status: if feature_semantically_equal(old_f, new_f) {
                    DiffStatus::Unchanged
                } else {
                    DiffStatus::Modified
                },
            },
            (None, Some(&new_f)) => FeatureDiff {
                id,
                name: new_f.name.clone(),
                kind: new_f.kind.clone(),
                status: DiffStatus::Added,
            },
            (Some(&old_f), None) => FeatureDiff {
                id,
                name: old_f.name.clone(),
                kind: old_f.kind.clone(),
                status: DiffStatus::Removed,
            },
            (None, None) => continue,
        };
        out.push(entry);
    }

    out
}

fn feature_semantically_equal(a: &FeatureDecl, b: &FeatureDecl) -> bool {
    a.id == b.id
        && a.kind == b.kind
        && a.name == b.name
        && a.suppressed == b.suppressed
        && a.body == b.body
        && a.deps == b.deps
        && a.params == b.params
}

fn diff_bodies(
    old_eval: &PartEvaluation,
    new_eval: &PartEvaluation,
    density_mm: f64,
) -> Result<Vec<BodyDiff>, AiError> {
    let all_ids: BTreeSet<BodyId> = old_eval
        .bodies
        .keys()
        .chain(new_eval.bodies.keys())
        .copied()
        .collect();
    let mut out = Vec::with_capacity(all_ids.len());

    for id in all_ids {
        let entry = match (old_eval.bodies.get(&id), new_eval.bodies.get(&id)) {
            (Some(old_b), Some(new_b)) => {
                let same_solid = old_b.solid.canonical_hash(density_mm)?
                    == new_b.solid.canonical_hash(density_mm)?;
                if same_solid && old_b.name == new_b.name {
                    BodyDiff {
                        id,
                        name: new_b.name.clone(),
                        status: DiffStatus::Unchanged,
                        volume_delta_mm3: 0.0,
                        surface_area_delta_mm2: 0.0,
                        mass_delta_kg: 0.0,
                        centroid_shift_mm: [0.0, 0.0, 0.0],
                    }
                } else {
                    BodyDiff {
                        id,
                        name: new_b.name.clone(),
                        status: DiffStatus::Modified,
                        volume_delta_mm3: clean_zero(new_b.mass.volume - old_b.mass.volume),
                        surface_area_delta_mm2: clean_zero(
                            new_b.mass.surface_area - old_b.mass.surface_area,
                        ),
                        mass_delta_kg: clean_zero(new_b.mass.mass - old_b.mass.mass),
                        centroid_shift_mm: [
                            clean_zero(new_b.mass.centroid[0] - old_b.mass.centroid[0]),
                            clean_zero(new_b.mass.centroid[1] - old_b.mass.centroid[1]),
                            clean_zero(new_b.mass.centroid[2] - old_b.mass.centroid[2]),
                        ],
                    }
                }
            }
            (None, Some(new_b)) => BodyDiff {
                id,
                name: new_b.name.clone(),
                status: DiffStatus::Added,
                volume_delta_mm3: clean_zero(new_b.mass.volume),
                surface_area_delta_mm2: clean_zero(new_b.mass.surface_area),
                mass_delta_kg: clean_zero(new_b.mass.mass),
                centroid_shift_mm: [0.0, 0.0, 0.0],
            },
            (Some(old_b), None) => BodyDiff {
                id,
                name: old_b.name.clone(),
                status: DiffStatus::Removed,
                volume_delta_mm3: clean_zero(-old_b.mass.volume),
                surface_area_delta_mm2: clean_zero(-old_b.mass.surface_area),
                mass_delta_kg: clean_zero(-old_b.mass.mass),
                centroid_shift_mm: [0.0, 0.0, 0.0],
            },
            (None, None) => continue,
        };
        out.push(entry);
    }

    Ok(out)
}

#[inline]
fn clean_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

#[cfg(test)]
mod tests {
    use calibr_model::{PatchOp, Unit};

    use super::*;

    #[test]
    fn preview_patch_diff_leaves_source_document_untouched()
    -> Result<(), Box<dyn std::error::Error>> {
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "param h = 10 mm\n",
            "body 1 \"Block\"\n",
            "feature 1 box \"Base\" body=1 {\n",
            "    width = 20 mm\n",
            "    depth = 10 mm\n",
            "    height = h\n",
            "}\n",
        );
        let doc = CstDocument::parse(src)?;
        let before_text = doc.to_text();
        let patch = CstPatch::single(PatchOp::UpsertParam {
            name: "h".to_string(),
            expr: "15 mm".to_string(),
        });

        let diff = preview_patch_diff(&doc, &patch, None, &EvaluatorConfig::default())?;
        assert_eq!(doc.to_text(), before_text);
        assert_eq!(doc.header().units, Unit::Mm);
        assert!((diff.summary.volume_delta_mm3 - 1000.0).abs() < 1e-6);
        assert_eq!(diff.params.len(), 1);
        assert_eq!(diff.params[0].status, DiffStatus::Modified);
        assert_eq!(diff.bodies.len(), 1);
        assert_eq!(diff.bodies[0].status, DiffStatus::Modified);
        Ok(())
    }
}
