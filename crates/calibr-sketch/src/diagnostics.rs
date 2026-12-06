//! Structural degrees-of-freedom analysis and over-constraint conflict classification.

use std::collections::{BTreeMap, BTreeSet};

use cadr::constraints::decompose_bipartite;
use serde::{Deserialize, Serialize};

use crate::constraints::CompiledSketchSystem;
use crate::error::SketchError;
use crate::geometry::Sketch2d;
use crate::ids::{SketchConstraintId, SketchEntityRef};

/// Degrees-of-freedom summary reported for a [`Sketch2d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SketchDof {
    /// Remaining unconstrained degrees of freedom.
    pub remaining: usize,
    /// Number of excess over-constrained scalar equations.
    pub over_constrained: usize,
    /// Total active scalar variables across non-fixed entities.
    pub total_vars: usize,
    /// Total compiled scalar constraint equations.
    pub total_equations: usize,
}

/// Constraint status of an individual sketch point or segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EntityDofStatus {
    /// All active variables of the entity belong to well-constrained rigid clusters or are fixed.
    FullyConstrained,
    /// At least one active variable of the entity belongs to the under-constrained component.
    UnderConstrained,
    /// All active variables are constrained and at least one lies in an over-constrained component.
    OverConstrained,
}

/// Classification of an equation participating in an over-constrained conflict component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ConflictKind {
    /// Over-constrained equation is geometrically satisfied within tolerance.
    Redundant,
    /// Over-constrained equation cannot be satisfied within tolerance.
    Inconsistent,
}

/// Diagnostic entry pinpointing an over-constrained or conflicting sketch constraint.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConstraintDiagnostic {
    /// Identifier of the constraint participating in the conflict component.
    pub id: SketchConstraintId,
    /// Redundant vs. inconsistent classification based on evaluated residual magnitude.
    pub kind: ConflictKind,
    /// Maximum absolute scalar residual across over-constrained equations of this constraint.
    pub residual: f64,
}

/// Complete structural and residual diagnostics for a [`Sketch2d`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SketchDiagnostics {
    /// Aggregate degrees-of-freedom and equation counts.
    pub dof: SketchDof,
    /// Per-entity constraint status keyed deterministically by [`SketchEntityRef`].
    pub entity_status: BTreeMap<SketchEntityRef, EntityDofStatus>,
    /// Deterministic set of entities retaining unconstrained degrees of freedom.
    pub under_constrained_entities: BTreeSet<SketchEntityRef>,
    /// Pinpointed redundant and inconsistent constraints from the over-constrained DM block.
    pub conflicts: Vec<ConstraintDiagnostic>,
    /// Number of strongly connected rigid clusters in the well-constrained core.
    pub well_constrained_clusters: usize,
}

/// Runs bipartite Dulmage-Mendelsohn structural decomposition on `sketch` and classifies
/// over-constrained constraints as [`ConflictKind::Redundant`] or [`ConflictKind::Inconsistent`]
/// using evaluated residual magnitudes against `tol`.
pub fn analyze_sketch(sketch: &Sketch2d, tol: f64) -> Result<SketchDiagnostics, SketchError> {
    if !tol.is_finite() || tol < 0.0 {
        return Err(SketchError::InvalidOperation(format!(
            "diagnostic tolerance must be finite and non-negative, got {tol}"
        )));
    }

    let compiled = CompiledSketchSystem::compile(sketch)?;
    let total_equations = compiled.num_equations();
    let total_vars = compiled.num_vars();

    let dm = decompose_bipartite(total_equations, total_vars, &compiled.eq_vars);
    let remaining = dm.under_vars.len().saturating_sub(dm.under_equations.len());
    let over_constrained = dm.over_equations.len().saturating_sub(dm.over_vars.len());

    let residuals = compiled.eval_residuals(&compiled.vars);
    let mut over_by_constraint: BTreeMap<SketchConstraintId, f64> = BTreeMap::new();
    for &eq_idx in &dm.over_equations {
        let cid = compiled.eq_to_constraint[eq_idx];
        let val = residuals[eq_idx].abs();
        over_by_constraint
            .entry(cid)
            .and_modify(|prev| {
                if !val.is_finite() || (prev.is_finite() && val > *prev) {
                    *prev = val;
                }
            })
            .or_insert(val);
    }

    let conflicts: Vec<ConstraintDiagnostic> = over_by_constraint
        .into_iter()
        .map(|(id, residual)| {
            let kind = if !residual.is_finite() || residual > tol {
                ConflictKind::Inconsistent
            } else {
                ConflictKind::Redundant
            };
            ConstraintDiagnostic { id, kind, residual }
        })
        .collect();

    let under_var_set: BTreeSet<usize> = dm.under_vars.iter().copied().collect();
    let over_var_set: BTreeSet<usize> = dm.over_vars.iter().copied().collect();

    let mut entity_status = BTreeMap::new();
    let mut under_constrained_entities = BTreeSet::new();

    for &pid in sketch.points.keys() {
        let entity = SketchEntityRef::Point(pid);
        classify_entity(
            &compiled,
            entity,
            &under_var_set,
            &over_var_set,
            &mut entity_status,
            &mut under_constrained_entities,
        );
    }
    for &sid in sketch.segments.keys() {
        let entity = SketchEntityRef::Segment(sid);
        classify_entity(
            &compiled,
            entity,
            &under_var_set,
            &over_var_set,
            &mut entity_status,
            &mut under_constrained_entities,
        );
    }

    Ok(SketchDiagnostics {
        dof: SketchDof {
            remaining,
            over_constrained,
            total_vars,
            total_equations,
        },
        entity_status,
        under_constrained_entities,
        conflicts,
        well_constrained_clusters: dm.well_clusters.len(),
    })
}

fn classify_entity(
    compiled: &CompiledSketchSystem,
    entity: SketchEntityRef,
    under_vars: &BTreeSet<usize>,
    over_vars: &BTreeSet<usize>,
    entity_status: &mut BTreeMap<SketchEntityRef, EntityDofStatus>,
    under_entities: &mut BTreeSet<SketchEntityRef>,
) {
    let vars = compiled.entity_var_indices(entity);
    if vars.is_empty() {
        entity_status.insert(entity, EntityDofStatus::FullyConstrained);
        return;
    }
    let has_under = vars.iter().any(|v| under_vars.contains(v));
    let has_over = vars.iter().any(|v| over_vars.contains(v));
    if has_under {
        under_entities.insert(entity);
        entity_status.insert(entity, EntityDofStatus::UnderConstrained);
    } else if has_over {
        entity_status.insert(entity, EntityDofStatus::OverConstrained);
    } else {
        entity_status.insert(entity, EntityDofStatus::FullyConstrained);
    }
}

#[cfg(test)]
mod tests {
    use super::{ConflictKind, EntityDofStatus, analyze_sketch};
    use crate::constraints::SketchConstraint;
    use crate::error::SketchError;
    use crate::geometry::Sketch2d;
    use crate::ids::{PointHandle, SketchEntityRef};

    #[test]
    fn dm_reports_exact_under_constrained_dof_and_entities() -> Result<(), SketchError> {
        let mut sk = Sketch2d::xy();
        let p0 = sk.add_point([0.0, 0.0], true, false)?;
        let p1 = sk.add_point([3.0, 0.0], false, false)?;
        let p2 = sk.add_point([3.0, 4.0], false, false)?;
        sk.add_constraint(SketchConstraint::Distance(
            PointHandle::Point(p0),
            PointHandle::Point(p1),
            3.0,
        ))?;

        let diag = analyze_sketch(&sk, 1e-9)?;
        assert_eq!(diag.dof.total_vars, 4);
        assert_eq!(diag.dof.total_equations, 1);
        assert_eq!(diag.dof.remaining, 3);
        assert_eq!(diag.dof.over_constrained, 0);
        assert!(diag.conflicts.is_empty());
        assert_eq!(
            diag.entity_status.get(&SketchEntityRef::Point(p0)),
            Some(&EntityDofStatus::FullyConstrained)
        );
        assert_eq!(
            diag.entity_status.get(&SketchEntityRef::Point(p1)),
            Some(&EntityDofStatus::UnderConstrained)
        );
        assert_eq!(
            diag.entity_status.get(&SketchEntityRef::Point(p2)),
            Some(&EntityDofStatus::UnderConstrained)
        );
        assert!(
            diag.under_constrained_entities
                .contains(&SketchEntityRef::Point(p1))
        );
        assert!(
            diag.under_constrained_entities
                .contains(&SketchEntityRef::Point(p2))
        );
        assert!(
            !diag
                .under_constrained_entities
                .contains(&SketchEntityRef::Point(p0))
        );
        Ok(())
    }

    #[test]
    fn dm_pinpoints_redundant_vs_inconsistent_conflicts() -> Result<(), SketchError> {
        // Consistent redundant constraints at solved positions.
        let mut red = Sketch2d::xy();
        let a = red.add_point([0.0, 0.0], true, false)?;
        let b = red.add_point([3.0, 0.0], true, false)?;
        let c = red.add_point([0.0, 4.0], false, false)?;
        let c0 = red.add_constraint(SketchConstraint::Distance(
            PointHandle::Point(a),
            PointHandle::Point(c),
            4.0,
        ))?;
        let c1 = red.add_constraint(SketchConstraint::Distance(
            PointHandle::Point(b),
            PointHandle::Point(c),
            5.0,
        ))?;
        let y_ref = red.add_point([0.0, 1.0], true, false)?;
        let c2 = red.add_constraint(SketchConstraint::Distance(
            PointHandle::Point(y_ref),
            PointHandle::Point(c),
            3.0,
        ))?;

        let d_red = analyze_sketch(&red, 1e-9)?;
        assert_eq!(d_red.dof.remaining, 0);
        assert_eq!(d_red.dof.over_constrained, 1);
        assert_eq!(d_red.conflicts.len(), 3);
        assert!(
            d_red
                .conflicts
                .iter()
                .all(|d| d.kind == ConflictKind::Redundant)
        );

        // Replace redundant constraint with inconsistent distance -> pinpointed as Inconsistent.
        red.remove_constraint(c2)?;
        let c_bad = red.add_constraint(SketchConstraint::Distance(
            PointHandle::Point(y_ref),
            PointHandle::Point(c),
            7.0,
        ))?;
        let d_bad = analyze_sketch(&red, 1e-9)?;
        assert_eq!(d_bad.dof.over_constrained, 1);
        let bad_entry = d_bad
            .conflicts
            .iter()
            .find(|d| d.id == c_bad)
            .ok_or_else(|| SketchError::UnknownEntity("missing conflict entry".to_string()))?;
        assert_eq!(bad_entry.kind, ConflictKind::Inconsistent);
        assert!(bad_entry.residual > 1.0);
        assert!(d_bad.conflicts.iter().any(|d| d.id == c0));
        assert!(d_bad.conflicts.iter().any(|d| d.id == c1));
        Ok(())
    }
}
