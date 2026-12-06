//! Deterministic sandboxed conditional rules engine operating on [`CstDocument`].

use std::collections::BTreeMap;

use calibr_model::{
    CstDocument, CstPatch, Dimension, FeatureId, ParameterTable, PatchOp, Quantity, Unit,
    is_valid_param_name,
};
use serde::{Deserialize, Serialize};

use crate::error::AccelError;

const EQUALITY_TOL: f64 = 1.0e-12;

/// Binary comparison operator for rule conditions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CompareOp {
    /// Strict less-than (`<`).
    Lt,
    /// Less-than-or-equal (`<=`).
    Le,
    /// Strict greater-than (`>`).
    Gt,
    /// Greater-than-or-equal (`>=`).
    Ge,
    /// Floating-point equality within `1e-12` (`==`).
    Eq,
    /// Floating-point inequality beyond `1e-12` (`!=`).
    Ne,
}

/// Binary arithmetic operator for rule value expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ArithOp {
    /// Addition (`+`).
    Add,
    /// Subtraction (`-`).
    Sub,
    /// Multiplication (`*`).
    Mul,
    /// Division (`/`).
    Div,
    /// Exponentiation (`^`).
    Pow,
}

/// Pure sandboxed scalar expression evaluated against document parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RuleValueExpr {
    /// Finite numeric literal.
    Literal(f64),
    /// Reference to a named document parameter.
    Param(String),
    /// Unary negation (`-x`).
    Neg(Box<RuleValueExpr>),
    /// Binary arithmetic expression (`lhs op rhs`).
    Binary {
        /// Operator.
        op: ArithOp,
        /// Left operand.
        lhs: Box<RuleValueExpr>,
        /// Right operand.
        rhs: Box<RuleValueExpr>,
    },
    /// Absolute value (`abs(x)`).
    Abs(Box<RuleValueExpr>),
    /// Minimum of two values (`min(a, b)`).
    Min(Box<RuleValueExpr>, Box<RuleValueExpr>),
    /// Maximum of two values (`max(a, b)`).
    Max(Box<RuleValueExpr>, Box<RuleValueExpr>),
    /// Square root (`sqrt(x)` for `x >= 0`).
    Sqrt(Box<RuleValueExpr>),
}

/// Boolean condition expression for rule branching.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RuleCond {
    /// Scalar comparison (`lhs op rhs`).
    Compare {
        /// Comparison operator.
        op: CompareOp,
        /// Left-hand scalar expression.
        lhs: RuleValueExpr,
        /// Right-hand scalar expression.
        rhs: RuleValueExpr,
    },
    /// Logical conjunction (`a && b`).
    And(Box<RuleCond>, Box<RuleCond>),
    /// Logical disjunction (`a || b`).
    Or(Box<RuleCond>, Box<RuleCond>),
    /// Logical negation (`!a`).
    Not(Box<RuleCond>),
    /// True when parameter `name` is currently defined.
    ParamExists(String),
    /// True when feature `feature_id` is currently suppressed.
    FeatureSuppressed(FeatureId),
}

/// Side-effecting rule action applied to the target [`CstDocument`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RuleAction {
    /// Sets or updates a named model parameter expression.
    SetParam {
        /// Valid parameter identifier.
        name: String,
        /// Scalar expression whose evaluated value is written to the parameter.
        value: RuleValueExpr,
        /// Optional physical unit suffix appended when formatting the parameter expression.
        unit: Option<Unit>,
    },
    /// Sets direct suppression state on an existing feature.
    SuppressFeature {
        /// Target feature identifier.
        feature_id: FeatureId,
        /// `true` to suppress, `false` to unsuppress.
        suppressed: bool,
    },
    /// Emits a structured engineering design warning without mutating the document.
    EmitWarning {
        /// Machine-readable warning code.
        code: String,
        /// Human-readable engineering diagnostic message.
        message: String,
    },
}

/// Statement in a conditional design rule tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RuleExpr {
    /// Single action statement.
    Action(RuleAction),
    /// Conditional branch (`if cond { then_branch } else { else_branch }`).
    If {
        /// Guard condition.
        cond: RuleCond,
        /// Statements executed when `cond` evaluates to `true`.
        then_branch: Vec<RuleExpr>,
        /// Statements executed when `cond` evaluates to `false`.
        else_branch: Vec<RuleExpr>,
    },
}

/// Deterministic rule set with an explicit sandbox step budget.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuleSet {
    /// Ordered top-level rule statements.
    pub rules: Vec<RuleExpr>,
    /// Maximum AST nodes/statements permitted per evaluation pass.
    pub max_steps: usize,
}

impl RuleSet {
    /// Default sandbox step budget.
    pub const DEFAULT_MAX_STEPS: usize = 10_000;

    /// Creates a [`RuleSet`] with [`Self::DEFAULT_MAX_STEPS`].
    pub fn new(rules: Vec<RuleExpr>) -> Self {
        Self {
            rules,
            max_steps: Self::DEFAULT_MAX_STEPS,
        }
    }
}

/// Warning emitted by [`RuleAction::EmitWarning`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuleWarning {
    /// Machine-readable warning code.
    pub code: String,
    /// Human-readable diagnostic message.
    pub message: String,
}

/// Result of evaluating a [`RuleSet`] against a [`CstDocument`].
#[derive(Debug, Clone, PartialEq)]
pub struct RuleEvalReport {
    /// Atomic patch applied to the document.
    pub applied_patch: CstPatch,
    /// Ordered warnings emitted during evaluation.
    pub warnings: Vec<RuleWarning>,
    /// Number of sandboxed evaluation steps executed.
    pub steps_executed: usize,
    /// Final resolved parameter values after rule evaluation.
    pub resolved_params: BTreeMap<String, f64>,
}

struct EvalContext {
    params: BTreeMap<String, f64>,
    feature_suppressed: BTreeMap<FeatureId, bool>,
    ops: Vec<PatchOp>,
    warnings: Vec<RuleWarning>,
    steps: usize,
    max_steps: usize,
}

impl EvalContext {
    fn tick(&mut self) -> Result<(), AccelError> {
        self.steps += 1;
        if self.steps > self.max_steps {
            return Err(AccelError::StepLimitExceeded(self.max_steps));
        }
        Ok(())
    }

    fn eval_value(&mut self, expr: &RuleValueExpr) -> Result<f64, AccelError> {
        self.tick()?;
        let val = match expr {
            RuleValueExpr::Literal(v) => *v,
            RuleValueExpr::Param(name) => *self
                .params
                .get(name)
                .ok_or_else(|| AccelError::UnknownParameter(name.clone()))?,
            RuleValueExpr::Neg(inner) => -self.eval_value(inner)?,
            RuleValueExpr::Binary { op, lhs, rhs } => {
                let a = self.eval_value(lhs)?;
                let b = self.eval_value(rhs)?;
                match op {
                    ArithOp::Add => a + b,
                    ArithOp::Sub => a - b,
                    ArithOp::Mul => a * b,
                    ArithOp::Div => {
                        if b.abs() <= 1.0e-15 {
                            return Err(AccelError::Arithmetic("division by zero".to_string()));
                        }
                        a / b
                    }
                    ArithOp::Pow => a.powf(b),
                }
            }
            RuleValueExpr::Abs(inner) => self.eval_value(inner)?.abs(),
            RuleValueExpr::Min(a, b) => self.eval_value(a)?.min(self.eval_value(b)?),
            RuleValueExpr::Max(a, b) => self.eval_value(a)?.max(self.eval_value(b)?),
            RuleValueExpr::Sqrt(inner) => {
                let v = self.eval_value(inner)?;
                if v < 0.0 {
                    return Err(AccelError::Arithmetic(format!(
                        "sqrt of negative value {v}"
                    )));
                }
                v.sqrt()
            }
        };
        if !val.is_finite() {
            return Err(AccelError::Arithmetic(format!(
                "non-finite rule expression value: {val}"
            )));
        }
        Ok(val)
    }

    fn eval_cond(&mut self, cond: &RuleCond) -> Result<bool, AccelError> {
        self.tick()?;
        match cond {
            RuleCond::Compare { op, lhs, rhs } => {
                let a = self.eval_value(lhs)?;
                let b = self.eval_value(rhs)?;
                Ok(match op {
                    CompareOp::Lt => a < b - EQUALITY_TOL,
                    CompareOp::Le => a <= b + EQUALITY_TOL,
                    CompareOp::Gt => a > b + EQUALITY_TOL,
                    CompareOp::Ge => a >= b - EQUALITY_TOL,
                    CompareOp::Eq => (a - b).abs() <= EQUALITY_TOL,
                    CompareOp::Ne => (a - b).abs() > EQUALITY_TOL,
                })
            }
            RuleCond::And(a, b) => {
                let lhs = self.eval_cond(a)?;
                if !lhs {
                    return Ok(false);
                }
                self.eval_cond(b)
            }
            RuleCond::Or(a, b) => {
                let lhs = self.eval_cond(a)?;
                if lhs {
                    return Ok(true);
                }
                self.eval_cond(b)
            }
            RuleCond::Not(inner) => Ok(!self.eval_cond(inner)?),
            RuleCond::ParamExists(name) => Ok(self.params.contains_key(name)),
            RuleCond::FeatureSuppressed(fid) => {
                let state = self
                    .feature_suppressed
                    .get(fid)
                    .copied()
                    .ok_or(AccelError::UnknownFeature(fid.0))?;
                Ok(state)
            }
        }
    }

    fn exec_stmt(&mut self, stmt: &RuleExpr) -> Result<(), AccelError> {
        self.tick()?;
        match stmt {
            RuleExpr::Action(action) => match action {
                RuleAction::SetParam { name, value, unit } => {
                    if !is_valid_param_name(name) {
                        return Err(AccelError::InvalidInput {
                            field: "param_name",
                            reason: format!("invalid parameter identifier '{name}'"),
                        });
                    }
                    let evaluated = self.eval_value(value)?;
                    self.params.insert(name.clone(), evaluated);
                    let expr = match unit {
                        Some(u) if *u != Unit::Dimensionless => {
                            format!("{evaluated} {}", u.as_str())
                        }
                        _ => format!("{evaluated}"),
                    };
                    self.ops.push(PatchOp::UpsertParam {
                        name: name.clone(),
                        expr,
                    });
                }
                RuleAction::SuppressFeature {
                    feature_id,
                    suppressed,
                } => {
                    let Some(slot) = self.feature_suppressed.get_mut(feature_id) else {
                        return Err(AccelError::UnknownFeature(feature_id.0));
                    };
                    *slot = *suppressed;
                    self.ops.push(PatchOp::SetFeatureSuppressed {
                        feature_id: *feature_id,
                        suppressed: *suppressed,
                    });
                }
                RuleAction::EmitWarning { code, message } => {
                    self.warnings.push(RuleWarning {
                        code: code.clone(),
                        message: message.clone(),
                    });
                }
            },
            RuleExpr::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let branch = if self.eval_cond(cond)? {
                    then_branch
                } else {
                    else_branch
                };
                for child in branch {
                    self.exec_stmt(child)?;
                }
            }
        }
        Ok(())
    }
}

fn quantity_to_doc_scalar(q: Quantity, doc_unit: Unit) -> f64 {
    if q.dim == Dimension::LENGTH && doc_unit.dimension() == Dimension::LENGTH {
        q.value / doc_unit.si_scale()
    } else if q.dim == Dimension::ANGLE {
        q.value.to_degrees()
    } else {
        q.value
    }
}

/// Evaluates `rules` deterministically against `doc`, applying all resulting parameter and
/// feature-suppression mutations as one atomic [`CstPatch`].
pub fn evaluate_rules(
    doc: &mut CstDocument,
    rules: &RuleSet,
) -> Result<RuleEvalReport, AccelError> {
    let raw_params: BTreeMap<String, String> = doc
        .params()
        .into_iter()
        .map(|p| (p.name.clone(), p.expr.clone()))
        .collect();
    let table = ParameterTable::from_exprs(&raw_params)?;
    let doc_unit = doc.header().units;

    let mut params = BTreeMap::new();
    for (name, qty) in table.values() {
        params.insert(name.clone(), quantity_to_doc_scalar(*qty, doc_unit));
    }

    let mut feature_suppressed = BTreeMap::new();
    for feat in doc.features() {
        feature_suppressed.insert(feat.id, feat.suppressed);
    }

    let mut ctx = EvalContext {
        params,
        feature_suppressed,
        ops: Vec::new(),
        warnings: Vec::new(),
        steps: 0,
        max_steps: rules.max_steps,
    };

    for stmt in &rules.rules {
        ctx.exec_stmt(stmt)?;
    }

    let applied_patch = CstPatch::new(ctx.ops);
    if !applied_patch.is_empty() {
        doc.apply_patch(&applied_patch)?;
    }

    Ok(RuleEvalReport {
        applied_patch,
        warnings: ctx.warnings,
        steps_executed: ctx.steps,
        resolved_params: ctx.params,
    })
}

#[cfg(test)]
mod tests {
    use calibr_model::{BodyId, FeatureDecl};

    use super::*;

    fn sample_doc(width_mm: f64, thickness_mm: f64) -> Result<CstDocument, AccelError> {
        let mut doc = CstDocument::new(Unit::Mm);
        let patch = CstPatch::new(vec![
            PatchOp::UpsertParam {
                name: "width".to_string(),
                expr: format!("{width_mm} mm"),
            },
            PatchOp::UpsertParam {
                name: "thickness".to_string(),
                expr: format!("{thickness_mm} mm"),
            },
            PatchOp::UpsertBody {
                id: BodyId(1),
                name: "bracket".to_string(),
            },
            PatchOp::InsertFeature {
                before: None,
                feature: Box::new(
                    FeatureDecl::new(FeatureId(10), "rib", "CenterRib").with_body(Some(BodyId(1))),
                ),
            },
        ]);
        doc.apply_patch(&patch)?;
        Ok(doc)
    }

    #[test]
    fn conditional_rules_mutate_params_suppress_features_and_emit_warnings()
    -> Result<(), AccelError> {
        let mut doc = sample_doc(240.0, 4.0)?;

        // Rule 1: If width > 200 && thickness <= 5, set rib_thickness = width * 0.05, unsuppress CenterRib, emit warning.
        // Rule 2: Else suppress CenterRib and set rib_thickness = 0.
        let rules = RuleSet::new(vec![RuleExpr::If {
            cond: RuleCond::And(
                Box::new(RuleCond::Compare {
                    op: CompareOp::Gt,
                    lhs: RuleValueExpr::Param("width".to_string()),
                    rhs: RuleValueExpr::Literal(200.0),
                }),
                Box::new(RuleCond::Compare {
                    op: CompareOp::Le,
                    lhs: RuleValueExpr::Param("thickness".to_string()),
                    rhs: RuleValueExpr::Literal(5.0),
                }),
            ),
            then_branch: vec![
                RuleExpr::Action(RuleAction::SetParam {
                    name: "rib_thickness".to_string(),
                    value: RuleValueExpr::Binary {
                        op: ArithOp::Mul,
                        lhs: Box::new(RuleValueExpr::Param("width".to_string())),
                        rhs: Box::new(RuleValueExpr::Literal(0.05)),
                    },
                    unit: Some(Unit::Mm),
                }),
                RuleExpr::Action(RuleAction::SuppressFeature {
                    feature_id: FeatureId(10),
                    suppressed: false,
                }),
                RuleExpr::Action(RuleAction::EmitWarning {
                    code: "THIN_SPAN".to_string(),
                    message: "Wide thin plate requires center stiffening rib".to_string(),
                }),
            ],
            else_branch: vec![RuleExpr::Action(RuleAction::SuppressFeature {
                feature_id: FeatureId(10),
                suppressed: true,
            })],
        }]);

        let report = evaluate_rules(&mut doc, &rules)?;
        assert_eq!(report.warnings.len(), 1);
        assert_eq!(report.warnings[0].code, "THIN_SPAN");
        assert!((report.resolved_params["rib_thickness"] - 12.0).abs() < 1.0e-12);
        assert!(doc.params().iter().any(|p| p.name == "rib_thickness"));
        assert!(!doc.features()[0].suppressed);

        // Now test the else branch on a narrow thick bracket.
        let mut narrow_doc = sample_doc(120.0, 10.0)?;
        let report2 = evaluate_rules(&mut narrow_doc, &rules)?;
        assert!(report2.warnings.is_empty());
        assert!(narrow_doc.features()[0].suppressed);
        Ok(())
    }

    #[test]
    fn sandbox_step_budget_enforced() -> Result<(), AccelError> {
        let mut doc = sample_doc(100.0, 5.0)?;
        let rules = RuleSet {
            rules: vec![RuleExpr::Action(RuleAction::EmitWarning {
                code: "W1".to_string(),
                message: "msg".to_string(),
            })],
            max_steps: 0,
        };
        let err = evaluate_rules(&mut doc, &rules);
        assert!(matches!(err, Err(AccelError::StepLimitExceeded(0))));
        Ok(())
    }
}
