//! Deterministic pre-release drawing review, sketch/rebuild tutor diagnostics,
//! and B-Rep / DFM hygiene auditing for Calibr copilot capabilities.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::BrepError;
use calibr::ai::CadHygieneReport;
use calibr::draw::{DimensionKind, DrawingAnchor, DrawingSheet, resolve_anchor};
use calibr::features::{
    EvaluatorConfig, FeatureOp, HoleKindSpec, PartEvaluation, evaluate_document, parse_feature_op,
};
use calibr::model::{
    ConfigId, CstDocument, CstPatch, FamilyTable, FeatureDag, FeatureId, PatchOp, Unit,
};
use calibr::sim::{DfmConfig, run_dfm_check};
use calibr::sketch::{ConflictKind, Sketch2d, SketchDiagnostics, analyze_sketch};
use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use serde::{Deserialize, Serialize};

const HOLE_DIAMETER_TOL_MM: f64 = 1e-2;
const SCALE_MATCH_TOL: f64 = 1e-3;
const SKETCH_DIAGNOSTIC_TOL: f64 = 1e-6;

/// Severity level for a pre-release drawing review finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DrawingFindingSeverity {
    /// Blocking issue that fails pre-release review.
    Error,
    /// Non-blocking notice recommended for review.
    Warning,
}

/// Functional category of a pre-release drawing review finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DrawingFindingCategory {
    /// Annotation whose PTN anchor or referenced view is broken or dangling.
    DanglingAnnotation,
    /// Hole callout or hole table disagreeing with modeled 3D hole features.
    HoleMismatch,
    /// Missing or inconsistent drawing title-block metadata field.
    TitleBlock,
}

/// Single deterministic finding produced by [`review_drawing`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrawingFinding {
    /// Stable deterministic finding identifier.
    pub id: String,
    /// Blocking error or advisory warning severity.
    pub severity: DrawingFindingSeverity,
    /// Finding category.
    pub category: DrawingFindingCategory,
    /// Human-readable diagnostic explanation.
    pub message: String,
    /// Optional drawing annotation identifier for UI jump navigation.
    pub annotation_id: Option<String>,
    /// Optional 3D model feature identifier for UI jump navigation.
    pub feature_id: Option<u64>,
}

/// Complete structured report returned by `calibr.review.drawing`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrawingReviewReport {
    /// `true` when zero `Error`-severity findings were detected.
    pub passed: bool,
    /// Deterministic ordered list of findings.
    pub findings: Vec<DrawingFinding>,
    /// Concise human-readable review summary.
    pub summary: String,
}

/// Deterministic sketch constraint or DOF diagnostic returned by [`diagnose_model`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SketchIssue {
    /// Name of the diagnosed sketch.
    pub sketch_name: String,
    /// Remaining unconstrained degrees of freedom.
    pub remaining_dof: usize,
    /// Excess over-constrained scalar equations.
    pub over_constrained: usize,
    /// Highlighted entity references (points/segments) needing attention.
    pub highlighted_entities: Vec<String>,
    /// Conflicting or redundant constraint descriptions.
    pub conflicts: Vec<String>,
    /// Root cause explanation for the student or engineer.
    pub explanation: String,
}

/// Deterministic feature-tree or parameter rebuild diagnostic returned by [`diagnose_model`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RebuildIssue {
    /// Offending feature identifier when pinpointed to a specific feature.
    pub feature_id: Option<u64>,
    /// Feature name when available.
    pub feature_name: Option<String>,
    /// Root cause explanation.
    pub root_cause: String,
    /// Highlighted entity or parameter identifiers.
    pub highlighted_entities: Vec<String>,
}

/// Complete structured diagnosis returned by `calibr.tutor.diagnose`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TutorDiagnosisReport {
    /// `true` when all sketches are well-constrained and the feature tree rebuilds cleanly.
    pub healthy: bool,
    /// Detected sketch DOF or constraint conflict issues.
    pub sketch_issues: Vec<SketchIssue>,
    /// Detected feature-tree or parameter rebuild issues.
    pub rebuild_issues: Vec<RebuildIssue>,
    /// Union of highlighted sketch/feature/parameter entity IDs for viewport/tree focus.
    pub highlighted_entities: Vec<String>,
    /// Concrete `dry_run`-previewable repair patch when an automatic fix is available.
    pub suggested_patch: Option<CstPatch>,
    /// Concise root-cause summary.
    pub explanation: String,
}

#[derive(Debug, Clone)]
struct ModeledHole {
    feature_id: u64,
    diameter_mm: f64,
}

/// Deterministically reviews `sheet` against `doc` and its active 3D `evaluation`.
///
/// Checks:
/// 1. Dangling annotations and broken PTN links across dimensions, GD&T frames, balloons,
///    cosmetic threads, and hole tables.
/// 2. Hole callouts and hole tables disagreeing with modeled `HoleOp` diameter or count.
/// 3. Missing or inconsistent title-block fields (`Title`, `Material`, `Scale`, `Units`,
///    `Rev`, `Sheet`).
pub fn review_drawing(
    doc: &CstDocument,
    evaluation: Option<&PartEvaluation>,
    sheet: Option<&DrawingSheet>,
) -> DrawingReviewReport {
    let mut findings = Vec::new();
    let Some(sheet) = sheet else {
        findings.push(DrawingFinding {
            id: "drawing:missing_sheet".to_string(),
            severity: DrawingFindingSeverity::Error,
            category: DrawingFindingCategory::TitleBlock,
            message: "No active drawing sheet is attached to the session.".to_string(),
            annotation_id: None,
            feature_id: None,
        });
        return DrawingReviewReport {
            passed: false,
            findings,
            summary: "Drawing review failed: no active drawing sheet.".to_string(),
        };
    };

    check_dangling_annotations(evaluation, sheet, &mut findings);
    check_hole_consistency(doc, sheet, &mut findings);
    check_title_block(doc, sheet, &mut findings);

    let error_count = findings
        .iter()
        .filter(|f| f.severity == DrawingFindingSeverity::Error)
        .count();
    let warning_count = findings.len().saturating_sub(error_count);
    let passed = error_count == 0;
    let summary = if passed {
        format!("Drawing review passed with 0 errors and {warning_count} warnings.")
    } else {
        format!("Drawing review failed with {error_count} errors and {warning_count} warnings.")
    };

    DrawingReviewReport {
        passed,
        findings,
        summary,
    }
}

fn anchor_feature_id(anchor: &DrawingAnchor) -> Option<u64> {
    anchor
        .target
        .persistent_ref
        .map(|pref| pref.origin.feature_id)
}

fn check_single_anchor(
    annotation_id: &str,
    anchor: &DrawingAnchor,
    evaluation: Option<&PartEvaluation>,
    sheet: &DrawingSheet,
    findings: &mut Vec<DrawingFinding>,
) {
    let feat_id = anchor_feature_id(anchor);
    let Some(view) = sheet.view_by_id(anchor.view_id) else {
        findings.push(DrawingFinding {
            id: format!("dangling:{annotation_id}:missing_view"),
            severity: DrawingFindingSeverity::Error,
            category: DrawingFindingCategory::DanglingAnnotation,
            message: format!(
                "Annotation `{annotation_id}` references missing view {}.",
                anchor.view_id
            ),
            annotation_id: Some(annotation_id.to_string()),
            feature_id: feat_id,
        });
        return;
    };

    let Some(eval) = evaluation else {
        findings.push(DrawingFinding {
            id: format!("dangling:{annotation_id}:no_model"),
            severity: DrawingFindingSeverity::Error,
            category: DrawingFindingCategory::DanglingAnnotation,
            message: format!(
                "Annotation `{annotation_id}` cannot resolve PTN anchor without an evaluated 3D model."
            ),
            annotation_id: Some(annotation_id.to_string()),
            feature_id: feat_id,
        });
        return;
    };

    let resolved_any = eval
        .bodies
        .values()
        .any(|body| resolve_anchor(anchor, &body.solid.model, &body.history, view).is_ok());
    if !resolved_any {
        findings.push(DrawingFinding {
            id: format!("dangling:{annotation_id}:broken_ptn"),
            severity: DrawingFindingSeverity::Error,
            category: DrawingFindingCategory::DanglingAnnotation,
            message: format!(
                "Annotation `{annotation_id}` has a dangling PTN anchor in view {}.",
                anchor.view_id
            ),
            annotation_id: Some(annotation_id.to_string()),
            feature_id: feat_id,
        });
    }
}

fn check_dangling_annotations(
    evaluation: Option<&PartEvaluation>,
    sheet: &DrawingSheet,
    findings: &mut Vec<DrawingFinding>,
) {
    for dim in &sheet.dimensions {
        let ann_id = format!("dim:{}", dim.id);
        check_single_anchor(&ann_id, &dim.primary, evaluation, sheet, findings);
        if let Some(sec) = &dim.secondary {
            let sec_id = format!("dim:{}:secondary", dim.id);
            check_single_anchor(&sec_id, sec, evaluation, sheet, findings);
        }
    }

    for (idx, gdt) in sheet.gdt_frames.iter().enumerate() {
        let ann_id = format!("gdt:{idx}");
        let anchor = DrawingAnchor::new(gdt.view_id, gdt.frame.target.clone());
        check_single_anchor(&ann_id, &anchor, evaluation, sheet, findings);
    }

    for balloon in &sheet.bom_balloons {
        let ann_id = format!("balloon:{}", balloon.item_no);
        check_single_anchor(&ann_id, &balloon.anchor, evaluation, sheet, findings);
    }

    for (idx, thread) in sheet.cosmetic_threads.iter().enumerate() {
        let ann_id = format!("thread:{idx}");
        check_single_anchor(&ann_id, &thread.anchor, evaluation, sheet, findings);
    }

    for (t_idx, table) in sheet.hole_tables.iter().enumerate() {
        for (tag, anchor, _callout) in &table.specs {
            let ann_id = format!("hole_table:{t_idx}:{tag}");
            check_single_anchor(&ann_id, anchor, evaluation, sheet, findings);
        }
    }
}

fn extract_modeled_holes(doc: &CstDocument) -> Vec<ModeledHole> {
    let Ok(table) = FamilyTable::from_document(doc) else {
        return Vec::new();
    };
    let Ok(resolved) = table.resolve(doc, None) else {
        return Vec::new();
    };

    let mut holes = Vec::new();
    for decl in doc.features() {
        if decl.suppressed {
            continue;
        }
        let Ok(op) = parse_feature_op(decl, &resolved.parameters) else {
            continue;
        };
        if let FeatureOp::Hole(hole_op) = op {
            let diameter_mm = match hole_op.kind {
                HoleKindSpec::Simple { diameter_mm, .. }
                | HoleKindSpec::Counterbore { diameter_mm, .. }
                | HoleKindSpec::Countersink { diameter_mm, .. } => diameter_mm,
                HoleKindSpec::Tapped {
                    minor_diameter_mm, ..
                } => minor_diameter_mm,
            };
            holes.push(ModeledHole {
                feature_id: decl.id.0,
                diameter_mm,
            });
        }
    }
    holes
}

fn parse_diameter_from_callout(text: &str) -> Option<f64> {
    let stripped = text
        .trim()
        .trim_start_matches('Ø')
        .trim_start_matches("DIA")
        .trim_start_matches("dia")
        .trim();
    let num_str: String = stripped
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    if num_str.is_empty() {
        return None;
    }
    num_str
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
}

fn check_hole_consistency(
    doc: &CstDocument,
    sheet: &DrawingSheet,
    findings: &mut Vec<DrawingFinding>,
) {
    let modeled = extract_modeled_holes(doc);
    let modeled_count = modeled.len();

    let mut table_entries: Vec<(String, f64)> = Vec::new();
    for (t_idx, table) in sheet.hole_tables.iter().enumerate() {
        for entry in &table.entries {
            table_entries.push((
                format!("hole_table:{t_idx}:{}", entry.tag),
                entry.diameter_mm,
            ));
        }
    }

    let mut dia_dims: Vec<(String, f64)> = Vec::new();
    for dim in &sheet.dimensions {
        if dim.kind == DimensionKind::Diameter {
            let value = dim
                .resolved_value
                .or_else(|| parse_diameter_from_callout(&dim.callout_text));
            if let Some(d) = value {
                dia_dims.push((format!("dim:{}", dim.id), d));
            }
        }
    }

    if !table_entries.is_empty() && table_entries.len() != modeled_count {
        findings.push(DrawingFinding {
            id: "hole:count_mismatch".to_string(),
            severity: DrawingFindingSeverity::Error,
            category: DrawingFindingCategory::HoleMismatch,
            message: format!(
                "Drawing hole table lists {} hole(s) but 3D model defines {} active HoleOp feature(s).",
                table_entries.len(),
                modeled_count
            ),
            annotation_id: Some("hole_table:0".to_string()),
            feature_id: modeled.first().map(|h| h.feature_id),
        });
    }

    for (ann_id, callout_dia) in table_entries.iter().chain(dia_dims.iter()) {
        if modeled.is_empty() {
            findings.push(DrawingFinding {
                id: format!("hole:unmodeled:{ann_id}"),
                severity: DrawingFindingSeverity::Error,
                category: DrawingFindingCategory::HoleMismatch,
                message: format!(
                    "Hole callout `{ann_id}` specifies Ø{callout_dia:.3} mm but 3D model has no active HoleOp features."
                ),
                annotation_id: Some(ann_id.clone()),
                feature_id: None,
            });
            continue;
        }

        let matched = modeled
            .iter()
            .any(|h| (h.diameter_mm - *callout_dia).abs() <= HOLE_DIAMETER_TOL_MM);
        if !matched {
            let nearest = modeled.iter().min_by(|a, b| {
                (a.diameter_mm - *callout_dia)
                    .abs()
                    .total_cmp(&(b.diameter_mm - *callout_dia).abs())
            });
            let (nearest_fid, nearest_dia) = nearest
                .map(|h| (Some(h.feature_id), h.diameter_mm))
                .unwrap_or((None, 0.0));
            findings.push(DrawingFinding {
                id: format!("hole:diameter_mismatch:{ann_id}"),
                severity: DrawingFindingSeverity::Error,
                category: DrawingFindingCategory::HoleMismatch,
                message: format!(
                    "Hole callout `{ann_id}` specifies Ø{callout_dia:.3} mm which disagrees with modeled hole Ø{nearest_dia:.3} mm."
                ),
                annotation_id: Some(ann_id.clone()),
                feature_id: nearest_fid,
            });
        }
    }

    if modeled_count > 0 && table_entries.is_empty() && dia_dims.is_empty() {
        findings.push(DrawingFinding {
            id: "hole:missing_callouts".to_string(),
            severity: DrawingFindingSeverity::Error,
            category: DrawingFindingCategory::HoleMismatch,
            message: format!(
                "3D model defines {modeled_count} active HoleOp feature(s) with no hole table or diameter callout on the drawing."
            ),
            annotation_id: None,
            feature_id: modeled.first().map(|h| h.feature_id),
        });
    }
}

fn parse_scale_ratio(label: &str) -> Option<f64> {
    let (lhs, rhs) = label.trim().split_once(':')?;
    let a = lhs.trim().parse::<f64>().ok()?;
    let b = rhs.trim().parse::<f64>().ok()?;
    if a.is_finite() && b.is_finite() && a > 0.0 && b > 0.0 {
        Some(a / b)
    } else {
        None
    }
}

fn expected_unit_label(unit: Unit) -> &'static str {
    match unit {
        Unit::Mm => "MM",
        Unit::Cm => "CM",
        Unit::M => "M",
        Unit::In => "IN",
        Unit::Ft => "FT",
        Unit::Deg => "DEG",
        Unit::Rad => "RAD",
        Unit::Kg => "KG",
        Unit::G => "G",
        Unit::Lb => "LB",
        Unit::Kelvin => "K",
        Unit::DeltaKelvin => "DK",
        Unit::DeltaCelsius => "DC",
        Unit::Second => "S",
        Unit::Newton => "N",
        Unit::Pascal => "PA",
        Unit::MegaPascal => "MPA",
        Unit::Dimensionless => "DIMENSIONLESS",
    }
}

fn check_title_block(doc: &CstDocument, sheet: &DrawingSheet, findings: &mut Vec<DrawingFinding>) {
    let meta = &sheet.metadata;

    let title = meta.title.trim();
    if title.is_empty() || title.eq_ignore_ascii_case("UNTITLED PART") {
        findings.push(DrawingFinding {
            id: "title_block:missing_title".to_string(),
            severity: DrawingFindingSeverity::Error,
            category: DrawingFindingCategory::TitleBlock,
            message: "Title block field `Title` is empty or left at default placeholder."
                .to_string(),
            annotation_id: Some("title_block:Title".to_string()),
            feature_id: None,
        });
    }

    if meta.material.trim().is_empty() {
        findings.push(DrawingFinding {
            id: "title_block:missing_material".to_string(),
            severity: DrawingFindingSeverity::Error,
            category: DrawingFindingCategory::TitleBlock,
            message: "Title block field `Material` is missing.".to_string(),
            annotation_id: Some("title_block:Material".to_string()),
            feature_id: None,
        });
    }

    let scale = meta.scale_label.trim();
    if scale.is_empty() {
        findings.push(DrawingFinding {
            id: "title_block:missing_scale".to_string(),
            severity: DrawingFindingSeverity::Error,
            category: DrawingFindingCategory::TitleBlock,
            message: "Title block field `Scale` is missing.".to_string(),
            annotation_id: Some("title_block:Scale".to_string()),
            feature_id: None,
        });
    } else if let Some(primary_view) = sheet.views.first() {
        match parse_scale_ratio(scale) {
            Some(ratio) if (ratio - primary_view.scale).abs() > SCALE_MATCH_TOL => {
                findings.push(DrawingFinding {
                    id: "title_block:scale_mismatch".to_string(),
                    severity: DrawingFindingSeverity::Error,
                    category: DrawingFindingCategory::TitleBlock,
                    message: format!(
                        "Title block `Scale` ({scale}) disagrees with primary view scale {:.3}.",
                        primary_view.scale
                    ),
                    annotation_id: Some("title_block:Scale".to_string()),
                    feature_id: None,
                });
            }
            None => {
                findings.push(DrawingFinding {
                    id: "title_block:invalid_scale".to_string(),
                    severity: DrawingFindingSeverity::Error,
                    category: DrawingFindingCategory::TitleBlock,
                    message: format!("Title block `Scale` (`{scale}`) is not a valid A:B ratio."),
                    annotation_id: Some("title_block:Scale".to_string()),
                    feature_id: None,
                });
            }
            _ => {}
        }
    }

    let units = meta.units_label.trim();
    let expected_units = expected_unit_label(doc.header().units);
    if units.is_empty() {
        findings.push(DrawingFinding {
            id: "title_block:missing_units".to_string(),
            severity: DrawingFindingSeverity::Error,
            category: DrawingFindingCategory::TitleBlock,
            message: "Title block field `Units` is missing.".to_string(),
            annotation_id: Some("title_block:Units".to_string()),
            feature_id: None,
        });
    } else if !units.eq_ignore_ascii_case(expected_units) {
        findings.push(DrawingFinding {
            id: "title_block:units_mismatch".to_string(),
            severity: DrawingFindingSeverity::Error,
            category: DrawingFindingCategory::TitleBlock,
            message: format!(
                "Title block `Units` (`{units}`) disagrees with 3D model units (`{expected_units}`)."
            ),
            annotation_id: Some("title_block:Units".to_string()),
            feature_id: None,
        });
    }

    let has_valid_rev = sheet
        .revisions
        .last()
        .is_some_and(|row| !row.rev.trim().is_empty());
    if !has_valid_rev {
        findings.push(DrawingFinding {
            id: "title_block:missing_rev".to_string(),
            severity: DrawingFindingSeverity::Error,
            category: DrawingFindingCategory::TitleBlock,
            message: "Title block field `Rev` is missing (no revision table entry).".to_string(),
            annotation_id: Some("title_block:Rev".to_string()),
            feature_id: None,
        });
    }

    if sheet.size.label().trim().is_empty() || sheet.views.is_empty() {
        findings.push(DrawingFinding {
            id: "title_block:invalid_sheet".to_string(),
            severity: DrawingFindingSeverity::Error,
            category: DrawingFindingCategory::TitleBlock,
            message: "Title block `Sheet` has no projected views placed on it.".to_string(),
            annotation_id: Some("title_block:Sheet".to_string()),
            feature_id: None,
        });
    }
}

/// Deterministically diagnoses sketch DOF/constraint conflicts and feature rebuild errors,
/// returning highlighted entity IDs, root-cause explanations, and a previewable repair patch.
pub fn diagnose_model(
    doc: &CstDocument,
    sketches: &BTreeMap<String, Sketch2d>,
    config_id: Option<ConfigId>,
    cfg: &EvaluatorConfig,
) -> TutorDiagnosisReport {
    let mut sketch_issues = Vec::new();
    let mut rebuild_issues = Vec::new();
    let mut highlighted = BTreeSet::new();
    let mut repair_ops = Vec::new();

    for (name, sketch) in sketches {
        match analyze_sketch(sketch, SKETCH_DIAGNOSTIC_TOL) {
            Ok(diag) => {
                if diag.dof.remaining > 0
                    || diag.dof.over_constrained > 0
                    || !diag.conflicts.is_empty()
                {
                    let issue = build_sketch_issue(name, &diag, &mut highlighted);
                    sketch_issues.push(issue);
                }
            }
            Err(err) => {
                let id = format!("sketch:{name}");
                highlighted.insert(id.clone());
                sketch_issues.push(SketchIssue {
                    sketch_name: name.clone(),
                    remaining_dof: 0,
                    over_constrained: 0,
                    highlighted_entities: vec![id],
                    conflicts: vec![err.to_string()],
                    explanation: format!("Sketch `{name}` failed diagnostic compilation: {err}"),
                });
            }
        }
    }

    inspect_document_rebuild(
        doc,
        sketches,
        config_id,
        cfg,
        &mut rebuild_issues,
        &mut highlighted,
        &mut repair_ops,
    );

    let healthy = sketch_issues.is_empty() && rebuild_issues.is_empty();
    let suggested_patch = if repair_ops.is_empty() {
        None
    } else {
        Some(CstPatch::new(repair_ops))
    };

    let explanation = if healthy {
        "All sketches are fully constrained without conflicts and the feature tree rebuilds cleanly."
            .to_string()
    } else {
        format!(
            "Detected {} sketch issue(s) and {} rebuild issue(s).",
            sketch_issues.len(),
            rebuild_issues.len()
        )
    };

    TutorDiagnosisReport {
        healthy,
        sketch_issues,
        rebuild_issues,
        highlighted_entities: highlighted.into_iter().collect(),
        suggested_patch,
        explanation,
    }
}

fn build_sketch_issue(
    sketch_name: &str,
    diag: &SketchDiagnostics,
    highlighted: &mut BTreeSet<String>,
) -> SketchIssue {
    let mut entities = Vec::new();
    for entity in &diag.under_constrained_entities {
        let label = format!("sketch:{sketch_name}:{entity:?}");
        highlighted.insert(label.clone());
        entities.push(label);
    }

    let mut conflicts = Vec::new();
    for conflict in &diag.conflicts {
        let kind_label = match conflict.kind {
            ConflictKind::Redundant => "redundant",
            ConflictKind::Inconsistent => "inconsistent",
        };
        let label = format!("sketch:{sketch_name}:constraint:{}", conflict.id.0);
        highlighted.insert(label);
        conflicts.push(format!(
            "constraint {} is {kind_label} (residual {:.3e})",
            conflict.id.0, conflict.residual
        ));
    }

    let explanation = if !diag.conflicts.is_empty() || diag.dof.over_constrained > 0 {
        format!(
            "Sketch `{sketch_name}` is over-constrained by {} equation(s) with {} conflict(s); remove or make driven one redundant/inconsistent constraint.",
            diag.dof.over_constrained,
            diag.conflicts.len()
        )
    } else {
        format!(
            "Sketch `{sketch_name}` has {} remaining degree(s) of freedom; add dimensions or geometric relations to the highlighted entities.",
            diag.dof.remaining
        )
    };

    SketchIssue {
        sketch_name: sketch_name.to_string(),
        remaining_dof: diag.dof.remaining,
        over_constrained: diag.dof.over_constrained,
        highlighted_entities: entities,
        conflicts,
        explanation,
    }
}

fn inspect_document_rebuild(
    doc: &CstDocument,
    sketches: &BTreeMap<String, Sketch2d>,
    config_id: Option<ConfigId>,
    cfg: &EvaluatorConfig,
    rebuild_issues: &mut Vec<RebuildIssue>,
    highlighted: &mut BTreeSet<String>,
    repair_ops: &mut Vec<PatchOp>,
) {
    if let Err(err) = FeatureDag::from_document(doc) {
        highlighted.insert("document:dag".to_string());
        rebuild_issues.push(RebuildIssue {
            feature_id: None,
            feature_name: None,
            root_cause: format!("Feature DAG validation failed: {err}"),
            highlighted_entities: vec!["document:dag".to_string()],
        });
        return;
    }

    let resolved = match FamilyTable::from_document(doc).and_then(|t| t.resolve(doc, config_id)) {
        Ok(r) => r,
        Err(err) => {
            highlighted.insert("document:params".to_string());
            rebuild_issues.push(RebuildIssue {
                feature_id: None,
                feature_name: None,
                root_cause: format!("Parameter resolution failed: {err}"),
                highlighted_entities: vec!["document:params".to_string()],
            });
            return;
        }
    };

    let mut parse_failed_ids = BTreeSet::new();
    for decl in doc.features() {
        if decl.suppressed {
            continue;
        }
        if let Err(err) = parse_feature_op(decl, &resolved.parameters) {
            parse_failed_ids.insert(decl.id);
            let entity = format!("feature:{}", decl.id.0);
            highlighted.insert(entity.clone());
            let repair = suggest_feature_repair(decl.id, decl, &err.to_string());
            repair_ops.push(repair);
            rebuild_issues.push(RebuildIssue {
                feature_id: Some(decl.id.0),
                feature_name: Some(decl.name.clone()),
                root_cause: format!(
                    "Feature `{}` (id {}) failed parameter parsing: {err}",
                    decl.name, decl.id.0
                ),
                highlighted_entities: vec![entity],
            });
        }
    }

    if !parse_failed_ids.is_empty() {
        return;
    }

    if let Err(err) = evaluate_document(doc, config_id, sketches, cfg) {
        let offending = doc.features().into_iter().rev().find(|f| !f.suppressed);
        let (feat_id, feat_name, entity) = match offending {
            Some(f) => (
                Some(f.id.0),
                Some(f.name.clone()),
                format!("feature:{}", f.id.0),
            ),
            None => (None, None, "document:eval".to_string()),
        };
        highlighted.insert(entity.clone());
        if let Some(f) = offending {
            repair_ops.push(suggest_feature_repair(f.id, f, &err.to_string()));
        }
        rebuild_issues.push(RebuildIssue {
            feature_id: feat_id,
            feature_name: feat_name,
            root_cause: format!("Feature tree evaluation failed: {err}"),
            highlighted_entities: vec![entity],
        });
    }
}

fn suggest_feature_repair(
    feature_id: FeatureId,
    decl: &calibr::model::FeatureDecl,
    error_text: &str,
) -> PatchOp {
    let lower = error_text.to_ascii_lowercase();
    for (key, default_val) in [
        ("distance", "10 mm"),
        ("width", "10 mm"),
        ("depth", "10 mm"),
        ("height", "10 mm"),
        ("radius", "2 mm"),
        ("diameter", "6 mm"),
    ] {
        if decl.params.contains_key(key)
            && (lower.contains(key) || lower.contains("positive") || lower.contains("radius"))
        {
            return PatchOp::UpdateFeatureParam {
                feature_id,
                key: key.to_string(),
                value: Some(default_val.to_string()),
            };
        }
    }

    PatchOp::SetFeatureSuppressed {
        feature_id,
        suppressed: true,
    }
}

/// Runs topology, DFM wall/draft/radius, and feature-naming hygiene checks on the active model.
pub fn audit_hygiene(doc: &CstDocument, evaluation: Option<&PartEvaluation>) -> CadHygieneReport {
    let mut non_manifold_edges = 0usize;
    let mut open_boundary_edges = 0usize;
    let mut dfm_warnings = Vec::new();
    let mut broken_xrefs = Vec::new();

    if let Some(eval) = evaluation {
        let device = CpuDevice::new();
        let client = CpuClient::new(device);
        let dfm_cfg = DfmConfig::default();

        for body in eval.bodies.values() {
            let model = &body.solid.model;
            let solid = body.solid.solid;

            match model.check_manifold_and_euler(solid) {
                Ok(_) => {}
                Err(BrepError::NonManifoldEdge(_)) => {
                    non_manifold_edges += 1;
                }
                Err(BrepError::OpenShell(_)) => {
                    open_boundary_edges += 1;
                }
                Err(other) => {
                    broken_xrefs.push(format!("body {}: {other}", body.id.0));
                }
            }

            if let Ok(report) =
                run_dfm_check::<CpuRuntime>(model, solid, &dfm_cfg, &client, DType::F64)
            {
                for finding in report.findings {
                    dfm_warnings.push(format!(
                        "body `{}` ({:?}): {}",
                        body.name, finding.kind, finding.message
                    ));
                }
            }
        }
    }

    let unnamed_features = doc
        .features()
        .into_iter()
        .filter(|f| {
            let trimmed = f.name.trim();
            trimmed.is_empty()
                || trimmed.eq_ignore_ascii_case("untitled")
                || trimmed.starts_with("Feature")
        })
        .count();

    CadHygieneReport {
        non_manifold_edges,
        open_boundary_edges,
        broken_xrefs,
        dfm_warnings,
        unnamed_features,
    }
}
