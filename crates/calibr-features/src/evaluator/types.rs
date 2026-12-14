//! Evaluator configuration, datum registry, body state, and output types.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{EvolutionHistory, FaceId, MassProperties};
use calibr_model::{BodyId, ConfigId, ContentHash, FeatureId};
use calibr_sketch::Sketch2d;
use serde::{Deserialize, Serialize};

use crate::kernel::KernelSolid;
use crate::sheet_metal::{ChainedSheetMetalPart, ContourFlangeSpec, FlatPattern, SheetMetalModel};
use crate::spec::{BodyRole, FeatureOp, FeatureTargetBody, ProfileSource, SketchPlaneSpec};

const STEEL_DENSITY_KG_M3: f64 = 7850.0;

pub(super) const KG_M3_TO_KG_MM3: f64 = 1e-9;

/// Runtime configuration controlling material density, parallel execution, and validation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvaluatorConfig {
    /// Uniform material density in `kg/m^3` used for mass properties (defaults to steel `7850.0`).
    pub density_kg_m3: f64,
    /// Enables deterministic parallel execution across independent bodies and pattern instances.
    pub parallel: bool,
    /// Validates manifoldness, radial edge degree, and Euler-Poincare invariants after evaluation.
    pub validate_topology: bool,
}

impl Default for EvaluatorConfig {
    fn default() -> Self {
        Self {
            density_kg_m3: STEEL_DENSITY_KG_M3,
            parallel: true,
            validate_topology: true,
        }
    }
}

/// Resolved parametric reference datum plane stored in [`PartEvaluation`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatumPlane {
    /// Unique datum plane name.
    pub name: String,
    /// Plane origin `[x, y, z]` in millimeters.
    pub origin_mm: [f64; 3],
    /// Unit plane normal vector (`u_axis x v_axis`).
    pub normal: [f64; 3],
    /// Unit in-plane `+u` axis vector.
    pub u_axis: [f64; 3],
    /// Unit in-plane `+v` axis vector.
    pub v_axis: [f64; 3],
}

impl DatumPlane {
    /// Converts this resolved datum plane into a concrete [`SketchPlaneSpec::Custom`].
    pub fn to_sketch_plane_spec(&self) -> SketchPlaneSpec {
        SketchPlaneSpec::Custom {
            origin_mm: self.origin_mm,
            u_axis: self.u_axis,
            v_axis: self.v_axis,
        }
    }
}

/// Resolved parametric reference datum axis stored in [`PartEvaluation`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatumAxis {
    /// Unique datum axis name.
    pub name: String,
    /// Point lying on the axis in millimeters.
    pub origin_mm: [f64; 3],
    /// Unit axis direction vector.
    pub direction: [f64; 3],
}

/// Resolved parametric reference datum point stored in [`PartEvaluation`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatumPoint {
    /// Unique datum point name.
    pub name: String,
    /// 3D point coordinates `[x, y, z]` in millimeters.
    pub point_mm: [f64; 3],
}

#[derive(Debug, Clone, Default)]
pub(super) struct DatumRegistry {
    pub(super) planes: BTreeMap<String, DatumPlane>,
    pub(super) axes: BTreeMap<String, DatumAxis>,
    pub(super) points: BTreeMap<String, DatumPoint>,
}

/// Recorded thread metadata for a tapped hole feature on a solid body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TappedHoleMetadata {
    /// Feature identifier that drilled the tapped hole.
    pub feature_id: FeatureId,
    /// Thread pitch in millimeters (`> 0`).
    pub pitch_mm: f64,
    /// Tap-drill minor diameter in millimeters (`> 0`).
    pub minor_diameter_mm: f64,
    /// Optional axial blind depth in millimeters (`None` for through-hole).
    pub depth_mm: Option<f64>,
    /// Entry point `[x, y, z]` in millimeters.
    pub entry_point_mm: [f64; 3],
    /// Drilling direction vector.
    pub direction: [f64; 3],
}

/// Evaluated live B-Rep state, mass properties, and provenance chain for one solid body.
#[derive(Debug, Clone)]
pub struct BodyState {
    /// Stable body identifier.
    pub id: BodyId,
    /// Human-readable body name.
    pub name: String,
    /// Semantic solid, hole, or open surface role.
    pub role: BodyRole,
    /// Live B-Rep solid (or open shell carrier when [`Self::open_shell`] is `Some`) and its arena.
    pub solid: KernelSolid,
    /// Open shell face handles when [`Self::role`] is [`BodyRole::Surface`]; `None` for closed solids.
    pub open_shell: Option<Vec<FaceId>>,
    /// Exact mass properties (`volume` in `mm^3`, `surface_area` in `mm^2`, `mass` in `kg`).
    pub mass: MassProperties,
    /// Ordered history of modeling steps applied to produce [`Self::solid`].
    pub history: Vec<EvolutionHistory>,
    /// Unfolded true-arc sheet-metal flat pattern when this body was built from sheet-metal features.
    pub flat_pattern: Option<FlatPattern>,
    /// Thread metadata recorded for tapped holes drilled into this body.
    pub tapped_holes: Vec<TappedHoleMetadata>,
}

/// Complete deterministic result returned by regenerating a parametric Calibr document.
#[derive(Debug, Clone)]
pub struct PartEvaluation {
    /// Canonical BLAKE3 hash of the source CST document.
    pub doc_hash: ContentHash,
    /// Active configuration identifier used during evaluation, if any.
    pub active_config: Option<ConfigId>,
    /// Final evaluated solid bodies keyed deterministically by [`BodyId`].
    pub bodies: BTreeMap<BodyId, BodyState>,
    /// Parallel-axis combined mass properties across all active bodies (`None` if `bodies` is empty).
    pub combined_mass: Option<MassProperties>,
    /// Resolved reference datum planes keyed deterministically by name.
    pub datum_planes: BTreeMap<String, DatumPlane>,
    /// Resolved reference datum axes keyed deterministically by name.
    pub datum_axes: BTreeMap<String, DatumAxis>,
    /// Resolved reference datum points keyed deterministically by name.
    pub datum_points: BTreeMap<String, DatumPoint>,
    /// Unfolded true-arc flat patterns for all evaluated sheet-metal bodies keyed by [`BodyId`].
    pub flat_patterns: BTreeMap<BodyId, FlatPattern>,
    /// Evolution history steps emitted by each active feature identifier.
    pub feature_histories: BTreeMap<FeatureId, Vec<EvolutionHistory>>,
    /// Feature identifiers skipped due to suppression or rollback cursor position.
    pub skipped_features: BTreeSet<FeatureId>,
    /// Deterministic BLAKE3 digest over document identity, active features, bodies, datums, and masses.
    pub digest: ContentHash,
}

/// Cache hit/miss statistics recorded during [`super::evaluate_document_with_store`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RegenCacheStats {
    /// Number of active features satisfied directly from [`calibr_model::ModelStore`] checkpoints.
    pub cache_hits: usize,
    /// Number of active features evaluated from scratch and written to [`calibr_model::ModelStore`].
    pub cache_misses: usize,
    /// Set of feature identifiers served from cached checkpoints.
    pub hit_features: BTreeSet<FeatureId>,
    /// Set of feature identifiers evaluated from scratch.
    pub evaluated_features: BTreeSet<FeatureId>,
}

#[derive(Debug, Clone)]
pub(super) struct LiveBodySlot {
    pub(super) name: String,
    pub(super) role: BodyRole,
    pub(super) solid: KernelSolid,
    pub(super) history: Vec<EvolutionHistory>,
}

pub(crate) struct UpdatedBody {
    pub(crate) id: BodyId,
    pub(crate) name: Option<String>,
    pub(crate) role: Option<BodyRole>,
    pub(crate) solid: KernelSolid,
    pub(crate) history: Vec<EvolutionHistory>,
}

pub(crate) struct EvalOutput {
    pub(crate) feature_id: FeatureId,
    pub(crate) updated_bodies: Vec<UpdatedBody>,
    pub(crate) removed_bodies: Vec<BodyId>,
    pub(crate) emitted_histories: Vec<EvolutionHistory>,
    pub(crate) emitted_datum_plane: Option<DatumPlane>,
    pub(crate) emitted_datum_axis: Option<DatumAxis>,
    pub(crate) emitted_datum_point: Option<DatumPoint>,
    pub(crate) updated_sheet_model: Option<(BodyId, SheetMetalModel)>,
    pub(crate) updated_chained_sheet: Option<(BodyId, ChainedSheetMetalPart)>,
    pub(crate) updated_contour_sheet: Option<(BodyId, ContourFlangeSpec)>,
    pub(crate) emitted_tapped_hole: Option<(BodyId, TappedHoleMetadata)>,
}

impl EvalOutput {
    pub(super) fn empty(feature_id: FeatureId) -> Self {
        Self {
            feature_id,
            updated_bodies: Vec::new(),
            removed_bodies: Vec::new(),
            emitted_histories: Vec::new(),
            emitted_datum_plane: None,
            emitted_datum_axis: None,
            emitted_datum_point: None,
            updated_sheet_model: None,
            updated_chained_sheet: None,
            updated_contour_sheet: None,
            emitted_tapped_hole: None,
        }
    }
}

pub(super) struct BodyTouch {
    pub(super) reads: BTreeSet<BodyId>,
    pub(super) writes: BTreeSet<BodyId>,
    pub(super) global_alloc: bool,
}

impl BodyTouch {
    pub(super) fn touch_target(&mut self, target: FeatureTargetBody) {
        match target {
            FeatureTargetBody::NewBody(bid) => {
                self.writes.insert(bid);
            }
            FeatureTargetBody::MergeInto(bid) | FeatureTargetBody::Auto(bid) => {
                self.reads.insert(bid);
                self.writes.insert(bid);
            }
        }
    }

    pub(super) fn touch_pattern(
        &mut self,
        source_body: BodyId,
        target: FeatureTargetBody,
        separate_bodies: bool,
        consume_source: bool,
    ) {
        self.reads.insert(source_body);
        self.touch_target(target);
        if consume_source {
            self.writes.insert(source_body);
        }
        if separate_bodies || matches!(target, FeatureTargetBody::NewBody(_)) {
            self.global_alloc = true;
        }
    }
}

pub(super) struct DagEvalState {
    pub(super) slots: BTreeMap<BodyId, LiveBodySlot>,
    pub(super) feature_histories: BTreeMap<FeatureId, Vec<EvolutionHistory>>,
    pub(super) body_names: BTreeMap<BodyId, String>,
    pub(super) datums: DatumRegistry,
    pub(super) sheet_models: BTreeMap<BodyId, SheetMetalModel>,
    pub(super) chained_sheets: BTreeMap<BodyId, ChainedSheetMetalPart>,
    pub(super) contour_sheets: BTreeMap<BodyId, ContourFlangeSpec>,
    pub(super) tapped_holes: BTreeMap<BodyId, Vec<TappedHoleMetadata>>,
}

pub(super) struct WaveEvalCtx<'a> {
    pub(super) slots: &'a BTreeMap<BodyId, LiveBodySlot>,
    pub(super) ops: &'a BTreeMap<FeatureId, FeatureOp>,
    pub(super) sketch_registry: &'a BTreeMap<String, ProfileSource>,
    pub(super) sketches: &'a BTreeMap<String, Sketch2d>,
    pub(super) datums: &'a DatumRegistry,
    pub(super) sheet_models: &'a BTreeMap<BodyId, SheetMetalModel>,
    pub(super) chained_sheets: &'a BTreeMap<BodyId, ChainedSheetMetalPart>,
    pub(super) parallel: bool,
}

pub(super) type FinalizedBodies = (
    BTreeMap<BodyId, BodyState>,
    BTreeMap<FeatureId, Vec<EvolutionHistory>>,
    DatumRegistry,
    BTreeMap<BodyId, FlatPattern>,
);
