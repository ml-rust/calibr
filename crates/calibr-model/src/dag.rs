//! Multi-body, configuration-aware feature dependency DAG with rollback and suppression.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::config::Configuration;
use crate::cst::CstDocument;
use crate::error::ModelError;
use crate::ids::{BodyId, FeatureId};

/// Body metadata record inside a [`FeatureDag`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BodyRecord {
    /// Body identifier.
    pub id: BodyId,
    /// Human-readable body name.
    pub name: String,
}

/// Parametric feature node inside a [`FeatureDag`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureNode {
    /// Feature identifier.
    pub id: FeatureId,
    /// Feature kind keyword.
    pub kind: String,
    /// User-visible feature name.
    pub name: String,
    /// Optional owning body identifier.
    pub body: Option<BodyId>,
    /// Direct upstream feature dependencies.
    pub deps: BTreeSet<FeatureId>,
    /// Effective direct suppression state (including any configuration override).
    pub suppressed: bool,
    /// Feature property bindings.
    pub params: BTreeMap<String, String>,
    /// 0-based document sequence index used for rollback cursor evaluation.
    pub order_index: usize,
}

/// Non-destructive rollback cursor position within the feature tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RollbackCursor {
    /// Evaluate up to the end of the feature tree (all non-suppressed features active).
    End,
    /// Evaluate up to and including `FeatureId`; later features in tree order are rolled back.
    At(FeatureId),
}

/// Deterministic feature evaluation plan derived from a [`FeatureDag`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvaluationPlan {
    /// Topologically sorted active feature IDs to evaluate.
    pub active_order: Vec<FeatureId>,
    /// Union of all inactive feature IDs (`suppressed` U `rolled_back`).
    pub inactive: BTreeSet<FeatureId>,
    /// Features excluded directly or transitively due to suppression.
    pub suppressed: BTreeSet<FeatureId>,
    /// Features excluded without losing suppression state because they lie past the rollback cursor.
    pub rolled_back: BTreeSet<FeatureId>,
}

/// Multi-body feature dependency graph supporting rollback cursors and suppression validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeatureDag {
    /// Bodies declared in the document keyed deterministically by [`BodyId`].
    pub bodies: BTreeMap<BodyId, BodyRecord>,
    /// Feature IDs in canonical document tree order.
    pub feature_order: Vec<FeatureId>,
    /// Feature nodes keyed deterministically by [`FeatureId`].
    pub nodes: BTreeMap<FeatureId, FeatureNode>,
    /// Reverse dependency adjacency map (`upstream -> downstream dependents`).
    pub dependents: BTreeMap<FeatureId, BTreeSet<FeatureId>>,
    /// Active rollback cursor.
    pub rollback: RollbackCursor,
}

impl FeatureDag {
    /// Builds and validates a [`FeatureDag`] directly from a [`CstDocument`].
    pub fn from_document(doc: &CstDocument) -> Result<Self, ModelError> {
        Self::from_document_with_config(doc, None)
    }

    /// Builds and validates a [`FeatureDag`] from a [`CstDocument`] with optional [`Configuration`] overrides.
    pub fn from_document_with_config(
        doc: &CstDocument,
        config: Option<&Configuration>,
    ) -> Result<Self, ModelError> {
        let mut bodies = BTreeMap::new();
        for body in doc.bodies() {
            bodies.insert(
                body.id,
                BodyRecord {
                    id: body.id,
                    name: body.name.clone(),
                },
            );
        }

        let mut feature_order = Vec::new();
        let mut nodes = BTreeMap::new();
        let mut dependents: BTreeMap<FeatureId, BTreeSet<FeatureId>> = BTreeMap::new();

        for (order_index, feat) in doc.features().iter().enumerate() {
            if let Some(body_id) = feat.body
                && !bodies.contains_key(&body_id)
            {
                return Err(ModelError::UnknownBody(body_id));
            }
            let suppressed = config
                .and_then(|cfg| cfg.suppress_overrides.get(&feat.id).copied())
                .unwrap_or(feat.suppressed);

            let deps: BTreeSet<FeatureId> = feat.deps.iter().copied().collect();
            feature_order.push(feat.id);
            dependents.entry(feat.id).or_default();
            nodes.insert(
                feat.id,
                FeatureNode {
                    id: feat.id,
                    kind: feat.kind.clone(),
                    name: feat.name.clone(),
                    body: feat.body,
                    deps,
                    suppressed,
                    params: feat.params.clone(),
                    order_index,
                },
            );
        }

        if let Some(cfg) = config {
            for &fid in cfg.suppress_overrides.keys() {
                if !nodes.contains_key(&fid) {
                    return Err(ModelError::UnknownFeature(fid));
                }
            }
        }

        for (&fid, node) in &nodes {
            for &dep in &node.deps {
                if !nodes.contains_key(&dep) {
                    return Err(ModelError::UnknownFeature(dep));
                }
                if let Some(rev) = dependents.get_mut(&dep) {
                    rev.insert(fid);
                }
            }
        }

        let rollback = match doc.header().rollback {
            Some(fid) => {
                if !nodes.contains_key(&fid) {
                    return Err(ModelError::InvalidRollbackCursor(fid));
                }
                RollbackCursor::At(fid)
            }
            None => RollbackCursor::End,
        };

        let dag = Self {
            bodies,
            feature_order,
            nodes,
            dependents,
            rollback,
        };
        let _ = dag.topo_order_all()?;
        Ok(dag)
    }

    /// Computes a deterministic full topological ordering across all nodes, detecting cycles.
    pub fn topo_order_all(&self) -> Result<Vec<FeatureId>, ModelError> {
        let mut in_degree: BTreeMap<FeatureId, usize> = BTreeMap::new();
        let mut ready: BTreeSet<(usize, FeatureId)> = BTreeSet::new();

        for (&fid, node) in &self.nodes {
            let deg = node.deps.len();
            in_degree.insert(fid, deg);
            if deg == 0 {
                ready.insert((node.order_index, fid));
            }
        }

        let mut order = Vec::with_capacity(self.nodes.len());
        let mut visited = BTreeSet::new();

        while let Some((_, fid)) = ready.pop_first() {
            order.push(fid);
            visited.insert(fid);
            if let Some(children) = self.dependents.get(&fid) {
                for &child in children {
                    if let Some(deg) = in_degree.get_mut(&child) {
                        *deg -= 1;
                        if *deg == 0
                            && let Some(child_node) = self.nodes.get(&child)
                        {
                            ready.insert((child_node.order_index, child));
                        }
                    }
                }
            }
        }

        if order.len() < self.nodes.len() {
            let remaining: BTreeSet<FeatureId> = self
                .nodes
                .keys()
                .copied()
                .filter(|id| !visited.contains(id))
                .collect();
            let cycle = find_feature_cycle(&remaining, &self.nodes);
            return Err(ModelError::DependencyCycle(cycle));
        }

        Ok(order)
    }

    /// Updates the rollback cursor without deleting features or mutating their suppression flags.
    pub fn set_rollback_cursor(&mut self, cursor: RollbackCursor) -> Result<(), ModelError> {
        if let RollbackCursor::At(fid) = cursor
            && !self.nodes.contains_key(&fid)
        {
            return Err(ModelError::InvalidRollbackCursor(fid));
        }
        self.rollback = cursor;
        Ok(())
    }

    /// Returns all active transitive downstream dependents of `id` in deterministic order.
    pub fn active_dependents(&self, id: FeatureId) -> Result<Vec<FeatureId>, ModelError> {
        if !self.nodes.contains_key(&id) {
            return Err(ModelError::UnknownFeature(id));
        }
        let cursor_idx = self.cursor_order_index()?;
        let mut out = BTreeSet::new();
        let mut queue = BTreeSet::new();
        if let Some(children) = self.dependents.get(&id) {
            queue.extend(children.iter().copied());
        }
        while let Some(child) = queue.pop_first() {
            if let Some(node) = self.nodes.get(&child)
                && !node.suppressed
                && node.order_index <= cursor_idx
                && out.insert(child)
                && let Some(grand) = self.dependents.get(&child)
            {
                queue.extend(grand.iter().copied());
            }
        }
        Ok(out.into_iter().collect())
    }

    /// Suppresses or unsuppresses feature `id`.
    ///
    /// When `cascade` is `false`, suppressing a feature with active downstream dependents fails
    /// with [`ModelError::FeatureHasActiveDependents`], and unsuppressing a feature with a
    /// suppressed upstream dependency fails with [`ModelError::SuppressedDependency`]. When
    /// `cascade` is `true`, dependent or upstream features are updated cleanly and returned.
    pub fn set_suppressed(
        &mut self,
        id: FeatureId,
        suppressed: bool,
        cascade: bool,
    ) -> Result<Vec<FeatureId>, ModelError> {
        if !self.nodes.contains_key(&id) {
            return Err(ModelError::UnknownFeature(id));
        }

        let mut changed = Vec::new();
        if suppressed {
            let active_deps = self.active_dependents(id)?;
            if !cascade && !active_deps.is_empty() {
                return Err(ModelError::FeatureHasActiveDependents {
                    feature: id,
                    dependents: active_deps,
                });
            }
            if let Some(node) = self.nodes.get_mut(&id)
                && !node.suppressed
            {
                node.suppressed = true;
                changed.push(id);
            }
            if cascade {
                for dep_id in active_deps {
                    if let Some(node) = self.nodes.get_mut(&dep_id)
                        && !node.suppressed
                    {
                        node.suppressed = true;
                        changed.push(dep_id);
                    }
                }
            }
        } else {
            let mut to_unsuppress = BTreeSet::new();
            let mut stack = vec![id];
            while let Some(cur) = stack.pop() {
                if let Some(node) = self.nodes.get(&cur) {
                    for &dep in &node.deps {
                        if let Some(dep_node) = self.nodes.get(&dep)
                            && dep_node.suppressed
                        {
                            if !cascade && cur == id {
                                return Err(ModelError::SuppressedDependency {
                                    feature: id,
                                    dependency: dep,
                                });
                            }
                            if to_unsuppress.insert(dep) {
                                stack.push(dep);
                            }
                        }
                    }
                }
            }
            for dep in to_unsuppress {
                if let Some(node) = self.nodes.get_mut(&dep)
                    && node.suppressed
                {
                    node.suppressed = false;
                    changed.push(dep);
                }
            }
            if let Some(node) = self.nodes.get_mut(&id)
                && node.suppressed
            {
                node.suppressed = false;
                changed.push(id);
            }
        }
        Ok(changed)
    }

    /// Computes the deterministic [`EvaluationPlan`] applying rollback and suppression rules.
    pub fn evaluation_plan(&self) -> Result<EvaluationPlan, ModelError> {
        let topo = self.topo_order_all()?;
        let cursor_idx = self.cursor_order_index()?;

        let mut active_order = Vec::new();
        let mut inactive = BTreeSet::new();
        let mut suppressed = BTreeSet::new();
        let mut rolled_back = BTreeSet::new();

        for fid in topo {
            let Some(node) = self.nodes.get(&fid) else {
                return Err(ModelError::UnknownFeature(fid));
            };
            let is_after_cursor = node.order_index > cursor_idx;
            if is_after_cursor {
                rolled_back.insert(fid);
                inactive.insert(fid);
                continue;
            }
            if node.suppressed {
                suppressed.insert(fid);
                inactive.insert(fid);
                continue;
            }

            let mut blocked_by_rollback = false;
            let mut blocked_by_suppressed = false;
            for &dep in &node.deps {
                if rolled_back.contains(&dep) {
                    return Err(ModelError::InactiveDependency {
                        feature: fid,
                        dependency: dep,
                    });
                }
                if suppressed.contains(&dep) {
                    blocked_by_suppressed = true;
                }
                if inactive.contains(&dep) && !suppressed.contains(&dep) {
                    blocked_by_rollback = true;
                }
            }

            if blocked_by_rollback {
                rolled_back.insert(fid);
                inactive.insert(fid);
            } else if blocked_by_suppressed {
                suppressed.insert(fid);
                inactive.insert(fid);
            } else {
                active_order.push(fid);
            }
        }

        Ok(EvaluationPlan {
            active_order,
            inactive,
            suppressed,
            rolled_back,
        })
    }

    /// Returns all features assigned to `body_id` in document order.
    pub fn features_for_body(&self, body_id: BodyId) -> Result<Vec<FeatureId>, ModelError> {
        if !self.bodies.contains_key(&body_id) {
            return Err(ModelError::UnknownBody(body_id));
        }
        Ok(self
            .feature_order
            .iter()
            .copied()
            .filter(|fid| {
                self.nodes
                    .get(fid)
                    .is_some_and(|node| node.body == Some(body_id))
            })
            .collect())
    }

    fn cursor_order_index(&self) -> Result<usize, ModelError> {
        match self.rollback {
            RollbackCursor::End => Ok(usize::MAX),
            RollbackCursor::At(fid) => self
                .nodes
                .get(&fid)
                .map(|node| node.order_index)
                .ok_or(ModelError::InvalidRollbackCursor(fid)),
        }
    }
}

fn find_feature_cycle(
    remaining: &BTreeSet<FeatureId>,
    nodes: &BTreeMap<FeatureId, FeatureNode>,
) -> Vec<FeatureId> {
    let mut state: BTreeMap<FeatureId, u8> = BTreeMap::new();
    let mut stack: Vec<FeatureId> = Vec::new();

    for &start in remaining {
        if state.get(&start).copied().unwrap_or(0) == 0
            && let Some(cycle) = dfs_feature_cycle(start, remaining, nodes, &mut state, &mut stack)
        {
            return cycle;
        }
    }
    Vec::new()
}

fn dfs_feature_cycle(
    node_id: FeatureId,
    remaining: &BTreeSet<FeatureId>,
    nodes: &BTreeMap<FeatureId, FeatureNode>,
    state: &mut BTreeMap<FeatureId, u8>,
    stack: &mut Vec<FeatureId>,
) -> Option<Vec<FeatureId>> {
    state.insert(node_id, 1);
    stack.push(node_id);

    if let Some(node) = nodes.get(&node_id) {
        for &dep in &node.deps {
            if !remaining.contains(&dep) {
                continue;
            }
            match state.get(&dep).copied().unwrap_or(0) {
                1 => {
                    if let Some(pos) = stack.iter().position(|&id| id == dep) {
                        let mut cycle = stack[pos..].to_vec();
                        cycle.push(dep);
                        return Some(cycle);
                    }
                }
                0 => {
                    if let Some(cycle) = dfs_feature_cycle(dep, remaining, nodes, state, stack) {
                        return Some(cycle);
                    }
                }
                _ => {}
            }
        }
    }

    stack.pop();
    state.insert(node_id, 2);
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dag_multibody_suppress_rollback_and_cycle_detection()
    -> Result<(), Box<dyn std::error::Error>> {
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "body 1 \"Housing\"\n",
            "body 2 \"Lid\"\n",
            "feature 10 sketch \"Base\" body=1\n",
            "feature 20 extrude \"Housing Pad\" body=1 deps=10\n",
            "feature 30 fillet \"Corner Fillet\" suppressed body=1 deps=20\n",
            "feature 40 sketch \"Lid Sketch\" body=2\n",
            "feature 50 extrude \"Lid Pad\" body=2 deps=40\n",
        );
        let doc = CstDocument::parse(src)?;
        let mut dag = FeatureDag::from_document(&doc)?;

        let plan = dag.evaluation_plan()?;
        assert_eq!(
            plan.active_order,
            vec![FeatureId(10), FeatureId(20), FeatureId(40), FeatureId(50)]
        );
        assert_eq!(plan.suppressed, BTreeSet::from([FeatureId(30)]));

        assert!(matches!(
            dag.set_suppressed(FeatureId(10), true, false),
            Err(ModelError::FeatureHasActiveDependents { .. })
        ));
        assert!(matches!(
            dag.set_suppressed(FeatureId(30), false, false),
            Ok(ref ids) if ids == &[FeatureId(30)]
        ));

        dag.set_rollback_cursor(RollbackCursor::At(FeatureId(30)))?;
        let rolled = dag.evaluation_plan()?;
        assert_eq!(
            rolled.active_order,
            vec![FeatureId(10), FeatureId(20), FeatureId(30)]
        );
        assert_eq!(
            rolled.rolled_back,
            BTreeSet::from([FeatureId(40), FeatureId(50)])
        );
        assert!(
            !dag.nodes
                .get(&FeatureId(50))
                .ok_or("missing feature 50")?
                .suppressed
        );

        assert_eq!(
            dag.features_for_body(BodyId(2))?,
            vec![FeatureId(40), FeatureId(50)]
        );

        let cyclic_src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "feature 1 sketch \"A\" deps=2\n",
            "feature 2 extrude \"B\" deps=1\n",
        );
        let cyclic_doc = CstDocument::parse(cyclic_src)?;
        let err = FeatureDag::from_document(&cyclic_doc);
        assert!(matches!(
            err,
            Err(ModelError::DependencyCycle(ref path)) if path == &[FeatureId(1), FeatureId(2), FeatureId(1)]
        ));
        Ok(())
    }
}
