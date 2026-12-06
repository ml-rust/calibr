//! Exploded-view displacement scheduling and visual trail-line computation.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::AssemblyError;
use crate::ids::{ComponentId, ExplodedStepId, InstanceId};
use crate::math::{add3, normalize3, scale3};
use crate::scene::{AssemblyScene, Se3};

/// Single translation displacement step moving one or more instances along `direction`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExplodedStep {
    /// Stable exploded-step identifier.
    pub id: ExplodedStepId,
    /// Instances translated by this step.
    pub instances: Vec<InstanceId>,
    /// Translation direction vector in world coordinates.
    pub direction: [f64; 3],
    /// Signed displacement magnitude along normalized [`Self::direction`] in millimetres.
    pub distance_mm: f64,
}

/// Ordered sequence of disassembly displacement steps defining an exploded view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExplodedView {
    /// Exploded-view configuration name.
    pub name: String,
    /// Ordered sequence of explosion steps applied sequentially.
    pub steps: Vec<ExplodedStep>,
}

/// Computed exploded world transforms paired with visual explosion trail segments.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExplodedResult {
    /// Final world [`Se3`] transform for every active instance keyed by [`InstanceId`].
    pub transforms: BTreeMap<InstanceId, Se3>,
    /// Line segments `(instance_id, start_world_mm, end_world_mm)` tracing each displacement step.
    pub trail_lines: Vec<(InstanceId, [f64; 3], [f64; 3])>,
}

/// Evaluates cumulative exploded-view transforms and trail lines for `scene` under `spec`.
pub fn compute_exploded_view(
    scene: &AssemblyScene,
    spec: &ExplodedView,
) -> Result<ExplodedResult, AssemblyError> {
    let mut transforms = scene.world_transforms()?;

    let mut center_cache: BTreeMap<ComponentId, [f64; 3]> = BTreeMap::new();
    let mut anchors: BTreeMap<InstanceId, [f64; 3]> = BTreeMap::new();

    for (&id, &world) in &transforms {
        let inst = scene
            .instances
            .get(&id)
            .ok_or(AssemblyError::UnknownInstance(id.0))?;
        let local_center = if let Some(&c) = center_cache.get(&inst.component) {
            c
        } else {
            let comp = scene
                .components
                .get(&inst.component)
                .ok_or(AssemblyError::UnknownComponent(inst.component.0))?;
            let bbox = comp.effective_local_bbox()?;
            let c = [
                0.5 * (bbox.0[0] + bbox.1[0]),
                0.5 * (bbox.0[1] + bbox.1[1]),
                0.5 * (bbox.0[2] + bbox.1[2]),
            ];
            center_cache.insert(inst.component, c);
            c
        };
        anchors.insert(id, world.apply_point(local_center));
    }

    let mut seen_steps = BTreeSet::new();
    let mut trail_lines = Vec::new();

    for step in &spec.steps {
        if !seen_steps.insert(step.id) {
            return Err(AssemblyError::InvalidParameter(format!(
                "duplicate exploded step id {}",
                step.id.0
            )));
        }
        if !step.distance_mm.is_finite() {
            return Err(AssemblyError::InvalidParameter(format!(
                "exploded step {} distance_mm must be finite, got {}",
                step.id.0, step.distance_mm
            )));
        }
        let unit_dir = normalize3(step.direction, "exploded step direction")?;
        let delta = scale3(unit_dir, step.distance_mm);

        for &inst_id in &step.instances {
            let Some(node) = scene.instances.get(&inst_id) else {
                return Err(AssemblyError::UnknownInstance(inst_id.0));
            };
            if node.suppressed {
                return Err(AssemblyError::InvalidParameter(format!(
                    "exploded step {} references suppressed instance {}",
                    step.id.0, inst_id.0
                )));
            }
            let se3 = transforms
                .get_mut(&inst_id)
                .ok_or(AssemblyError::UnknownInstance(inst_id.0))?;
            se3.trans = add3(se3.trans, delta);

            let prev_anchor = anchors
                .get(&inst_id)
                .copied()
                .ok_or(AssemblyError::UnknownInstance(inst_id.0))?;
            let next_anchor = add3(prev_anchor, delta);
            anchors.insert(inst_id, next_anchor);

            if step.distance_mm.abs() > 1e-12 {
                trail_lines.push((inst_id, prev_anchor, next_anchor));
            }
        }
    }

    Ok(ExplodedResult {
        transforms,
        trail_lines,
    })
}
