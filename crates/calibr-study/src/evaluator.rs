//! Evaluator trait, memoized CAD+FEA evaluator, and atomic winning-design patch generation.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::FaceId;
use calibr_features::{BodyState, EvaluatorConfig, evaluate_document};
use calibr_model::{
    ConfigId, CstDocument, CstPatch, EntityAnchor, PatchOp, PtnResolution, PtnResolver,
};
use calibr_sim::{
    DirichletBc, ElementOrder, IsotropicMaterial, NodalLoad, SimError, StaticSolverConfig,
    SurfaceTraction, TetMesh, compute_nodal_fos, generate_tet_mesh_from_solid,
    solve_tet_static_with_config,
};
use calibr_sketch::Sketch2d;
use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

use crate::spec::{CandidateMetrics, DesignCandidate, StudyError, StudyVariable};

/// Maximum Factor of Safety reported when FEA is not configured or peak stress is zero.
const MAX_FACTOR_OF_SAFETY: f64 = 99.9;

/// Evaluates a candidate parameter map and returns engineering metrics or a geometry failure reason.
///
/// Returning `Err(reason)` signals an infeasible geometry or failed simulation without aborting
/// the enclosing design study.
pub trait StudyEvaluator {
    /// Evaluates `params` and returns [`CandidateMetrics`] on success or an infeasibility reason.
    fn evaluate(&mut self, params: &BTreeMap<String, f64>) -> Result<CandidateMetrics, String>;
}

/// Callback type building boundary conditions, nodal loads, and surface tractions for a
/// regenerated candidate [`BodyState`] and its [`TetMesh`].
pub type FeaLoadBuilder<'a> = dyn Fn(
        &BodyState,
        &TetMesh,
    ) -> Result<(Vec<DirichletBc>, Vec<NodalLoad>, Vec<SurfaceTraction>), SimError>
    + 'a;

/// Resolves a persistent [`EntityAnchor`] on a regenerated candidate [`BodyState`] into its live [`FaceId`].
///
/// # Errors
///
/// Returns [`SimError::InvalidParameter`] when the anchor fails topological resolution on `body`.
pub fn resolve_face_anchor_on_body(
    body: &BodyState,
    anchor: &EntityAnchor,
) -> Result<FaceId, SimError> {
    let resolution = PtnResolver::new()
        .resolve_face_anchor_in_model(&body.solid.model, &body.history, anchor)
        .map_err(|e| SimError::InvalidParameter(format!("PTN anchor resolution failed: {e}")))?;
    match resolution {
        PtnResolution::Resolved { id, .. } => Ok(id),
        PtnResolution::Deleted { at_step } => Err(SimError::InvalidParameter(format!(
            "target face anchor was deleted at modeling step {at_step}"
        ))),
        PtnResolution::MissingHistory => Err(SimError::InvalidParameter(
            "candidate body has no modeling history for persistent face anchor resolution"
                .to_string(),
        )),
        PtnResolution::IncompatibleGeometry => Err(SimError::InvalidParameter(
            "candidate face geometry is incompatible with persistent face anchor".to_string(),
        )),
    }
}

/// Collects all boundary node indices and corner triangles belonging to `face_id` on `mesh`.
#[must_use]
pub fn collect_face_nodes_and_tris_on_mesh(
    mesh: &TetMesh,
    face_id: FaceId,
) -> (BTreeSet<usize>, Vec<[usize; 3]>) {
    let mut nodes = BTreeSet::new();
    let mut tris = Vec::new();
    if let Some(ft) = mesh.boundary_face_tris.get(&face_id) {
        for tri in ft {
            tris.push(*tri);
            nodes.extend(tri.iter().copied());
        }
    }
    if let Some(fnodes) = mesh.boundary_face_nodes.get(&face_id) {
        nodes.extend(fnodes.iter().copied());
    }
    (nodes, tris)
}

/// Optional static finite-element configuration attached to [`CadFeaEvaluator`].
pub struct FeaEvalConfig<'a> {
    /// Linear elastic isotropic material properties.
    pub material: IsotropicMaterial,
    /// Target tetrahedral element edge length in millimeters (`> 0`).
    pub target_edge_mm: f64,
    /// Tetrahedral element interpolation order (`Tet4`, `Tet10Straight`, or `Tet10Curved`).
    pub element_order: ElementOrder,
    /// Material yield strength in megapascals used for [`compute_nodal_fos`].
    pub yield_strength_mpa: f64,
    /// Preconditioner, tolerance, iteration limit, and cancellation settings for static FEA.
    pub solver_config: StaticSolverConfig,
    /// Closure resolving Dirichlet BCs and loads against each regenerated [`TetMesh`].
    pub build_bcs_and_loads: Box<FeaLoadBuilder<'a>>,
}

/// Parametric CAD regeneration and optional body-fitted static FEA evaluator with deterministic memoization.
pub struct CadFeaEvaluator<'a> {
    doc: &'a CstDocument,
    config_id: Option<ConfigId>,
    sketches: &'a BTreeMap<String, Sketch2d>,
    units_by_var: BTreeMap<String, String>,
    eval_config: EvaluatorConfig,
    fea_config: Option<FeaEvalConfig<'a>>,
    client: CpuClient,
    cache: BTreeMap<Vec<u64>, Result<CandidateMetrics, String>>,
    scratch_key: Vec<u64>,
    cache_hits: usize,
    cache_misses: usize,
}

impl<'a> CadFeaEvaluator<'a> {
    /// Creates a new geometry-only [`CadFeaEvaluator`] for `doc`, `sketches`, and `variables`.
    #[must_use]
    pub fn new(
        doc: &'a CstDocument,
        sketches: &'a BTreeMap<String, Sketch2d>,
        variables: &[StudyVariable],
        eval_config: EvaluatorConfig,
    ) -> Self {
        let units_by_var = variables
            .iter()
            .map(|v| (v.name.clone(), v.unit.clone()))
            .collect();
        let device = CpuDevice::new();
        let client = CpuClient::new(device);
        Self {
            doc,
            config_id: None,
            sketches,
            units_by_var,
            eval_config,
            fea_config: None,
            client,
            cache: BTreeMap::new(),
            scratch_key: Vec::with_capacity(variables.len()),
            cache_hits: 0,
            cache_misses: 0,
        }
    }

    /// Selects an optional configuration identifier used during [`evaluate_document`].
    #[must_use]
    pub const fn with_config_id(mut self, config_id: Option<ConfigId>) -> Self {
        self.config_id = config_id;
        self
    }

    /// Attaches static tetrahedral FEA evaluation to run after each successful CAD regeneration.
    #[must_use]
    pub fn with_fea(mut self, fea_config: FeaEvalConfig<'a>) -> Self {
        self.fea_config = Some(fea_config);
        self
    }

    /// Returns the number of parameter evaluations served from the memoization cache.
    #[must_use]
    pub const fn cache_hits(&self) -> usize {
        self.cache_hits
    }

    /// Returns the number of uncached CAD/FEA evaluations executed.
    #[must_use]
    pub const fn cache_misses(&self) -> usize {
        self.cache_misses
    }

    /// Returns the number of unique parameter vectors stored in the memoization cache.
    #[must_use]
    pub fn cache_len(&self) -> usize {
        self.cache.len()
    }

    fn evaluate_uncached(
        &self,
        params: &BTreeMap<String, f64>,
    ) -> Result<CandidateMetrics, String> {
        let mut ops = Vec::with_capacity(params.len());
        for (name, &value) in params {
            if !value.is_finite() {
                return Err(format!("non-finite parameter value for '{name}': {value}"));
            }
            let unit = self.units_by_var.get(name).map_or("", String::as_str);
            ops.push(PatchOp::UpsertParam {
                name: name.clone(),
                expr: format_param_expr(value, unit),
            });
        }

        let mut cloned = self.doc.clone();
        let patch = CstPatch::new(ops);
        cloned
            .apply_patch(&patch)
            .map_err(|e| format!("failed to apply parameter overrides: {e}"))?;

        let eval = evaluate_document(&cloned, self.config_id, self.sketches, &self.eval_config)
            .map_err(|e| format!("CAD regeneration failed: {e}"))?;

        let Some(mass_props) = eval.combined_mass else {
            return Err("CAD regeneration produced no solid geometry".to_string());
        };
        if !mass_props.volume.is_finite() || mass_props.volume <= 0.0 {
            return Err(format!(
                "CAD regeneration produced non-positive solid volume {}",
                mass_props.volume
            ));
        }

        let (max_von_mises_mpa, max_displacement_mm, min_fos) = if let Some(ref fea) =
            self.fea_config
        {
            let Some(primary_body) = eval.bodies.values().find(|body| body.open_shell.is_none())
            else {
                return Err("no closed solid body available for static FEA meshing".to_string());
            };

            let mesh = generate_tet_mesh_from_solid(
                &primary_body.solid.model,
                primary_body.solid.solid,
                fea.target_edge_mm,
                fea.element_order,
            )
            .map_err(|e| format!("tet meshing failed: {e}"))?;

            let (bcs, loads, tractions) = (fea.build_bcs_and_loads)(primary_body, &mesh)
                .map_err(|e| format!("FEA boundary condition setup failed: {e}"))?;

            let fea_result = solve_tet_static_with_config::<CpuRuntime>(
                &mesh,
                &fea.material,
                &bcs,
                &loads,
                &tractions,
                &fea.solver_config,
                &self.client,
                DType::F64,
            )
            .map_err(|e| format!("static FEA solve failed: {e}"))?;

            let (_, min_fos) = compute_nodal_fos(&fea_result, fea.yield_strength_mpa);
            let nodal_peak_vm_mpa = fea_result
                .nodal_stress_mpa
                .iter()
                .map(|&[sx, sy, sz, txy, tyz, txz]| {
                    let vm_sq = 0.5 * ((sx - sy).powi(2) + (sy - sz).powi(2) + (sz - sx).powi(2))
                        + 3.0 * (txy * txy + tyz * tyz + txz * txz);
                    vm_sq.max(0.0).sqrt()
                })
                .filter(|v| v.is_finite())
                .fold(0.0_f64, f64::max);
            let peak_vm_mpa = if nodal_peak_vm_mpa > 0.0 {
                nodal_peak_vm_mpa
            } else {
                fea_result.max_von_mises_mpa
            };
            (peak_vm_mpa, fea_result.max_displacement_mm, min_fos)
        } else {
            (0.0, 0.0, MAX_FACTOR_OF_SAFETY)
        };

        let metrics = CandidateMetrics {
            mass_kg: mass_props.mass,
            max_von_mises_mpa,
            max_displacement_mm,
            min_fos,
            volume_mm3: mass_props.volume,
            surface_area_mm2: mass_props.surface_area,
        };
        if !metrics.is_finite() {
            return Err("evaluated metrics contain non-finite values".to_string());
        }
        Ok(metrics)
    }
}

impl StudyEvaluator for CadFeaEvaluator<'_> {
    fn evaluate(&mut self, params: &BTreeMap<String, f64>) -> Result<CandidateMetrics, String> {
        fill_param_key(&mut self.scratch_key, params);
        if let Some(cached) = self.cache.get(self.scratch_key.as_slice()) {
            self.cache_hits += 1;
            return cached.clone();
        }
        self.cache_misses += 1;
        let result = self.evaluate_uncached(params);
        self.cache.insert(self.scratch_key.clone(), result.clone());
        result
    }
}

/// Builds a single atomic [`CstPatch`] of [`PatchOp::UpsertParam`] operations that applies
/// `candidate`'s parameter values to `doc`.
///
/// The generated patch is validated against a staged clone of `doc` before returning.
pub fn apply_candidate_to_document(
    doc: &CstDocument,
    variables: &[StudyVariable],
    candidate: &DesignCandidate,
) -> Result<CstPatch, StudyError> {
    if variables.is_empty() {
        return Err(StudyError::InvalidSpec(
            "variables must be non-empty when building a candidate patch".to_string(),
        ));
    }

    let mut ops = Vec::with_capacity(variables.len());
    for var in variables {
        let Some(&value) = candidate.params.get(&var.name) else {
            return Err(StudyError::InvalidSpec(format!(
                "candidate {} is missing parameter '{}'",
                candidate.id, var.name
            )));
        };
        if !value.is_finite() {
            return Err(StudyError::InvalidSpec(format!(
                "candidate {} has non-finite value {} for parameter '{}'",
                candidate.id, value, var.name
            )));
        }
        ops.push(PatchOp::UpsertParam {
            name: var.name.clone(),
            expr: format_param_expr(value, &var.unit),
        });
    }

    let patch = CstPatch::new(ops);
    let mut staged = doc.clone();
    staged
        .apply_patch(&patch)
        .map_err(|e| StudyError::Model(e.to_string()))?;

    Ok(patch)
}

/// Formats a finite scalar parameter value with its optional unit suffix.
pub(crate) fn format_param_expr(value: f64, unit: &str) -> String {
    let trimmed = unit.trim();
    if trimmed.is_empty() {
        format!("{value}")
    } else {
        format!("{value} {trimmed}")
    }
}

/// Canonicalizes an `f64` into deterministic IEEE-754 bits (normalizing `-0.0` to `+0.0`).
#[inline]
pub(crate) fn canonical_f64_bits(value: f64) -> u64 {
    if value == 0.0 {
        0.0_f64.to_bits()
    } else {
        value.to_bits()
    }
}

/// Fills `buf` with a deterministic cache key from a parameter map in `BTreeMap` key order.
pub(crate) fn fill_param_key(buf: &mut Vec<u64>, params: &BTreeMap<String, f64>) {
    buf.clear();
    buf.extend(params.values().map(|&v| canonical_f64_bits(v)));
}

/// Fills `buf` with a deterministic cache key from an ordered parameter slice.
pub(crate) fn fill_slice_key(buf: &mut Vec<u64>, values: &[f64]) {
    buf.clear();
    buf.extend(values.iter().map(|&v| canonical_f64_bits(v)));
}
