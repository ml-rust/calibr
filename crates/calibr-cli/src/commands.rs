//! Command definitions, JSON projections, and handlers for the `calibr` CLI.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use calibr::features::rayon::ThreadPoolBuilder;
use calibr::features::{EvaluatorConfig, PartEvaluation, evaluate_document};
use calibr::model::{ConfigId, CstDocument, FamilyTable, FeatureId, Unit};
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use thiserror::Error;

/// Top-level command-line interface for headless Calibr parametric CAD operations.
#[derive(Debug, Parser)]
#[command(
    name = "calibr",
    version,
    about = "Headless CLI for parametric CAD regeneration, mass properties, diffs, and checks"
)]
pub struct Cli {
    /// Subcommand to execute.
    #[command(subcommand)]
    pub command: Command,
}

/// Supported CLI subcommands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Create a starter parametric `.calibr` CST document.
    New {
        /// Destination file path for the generated `.calibr` document.
        path: PathBuf,
        /// Display unit (`mm`, `in`, or `m`).
        #[arg(long, value_enum, default_value_t = CliUnit::Mm)]
        units: CliUnit,
        /// Part or primary body name.
        #[arg(long, default_value = "Mounting Block")]
        name: String,
    },
    /// Regenerate B-Rep solids for a `.calibr` document and report topology and digest.
    Regen {
        /// Source `.calibr` document path.
        path: PathBuf,
        /// Optional configuration ID overriding `active_config`.
        #[arg(long)]
        config: Option<u64>,
        /// Optional worker thread count for deterministic parallel evaluation.
        #[arg(long)]
        threads: Option<usize>,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Compute exact per-body and combined mass properties for a `.calibr` document.
    Mass {
        /// Source `.calibr` document path.
        path: PathBuf,
        /// Optional configuration ID overriding `active_config`.
        #[arg(long)]
        config: Option<u64>,
        /// Uniform material density in kg/m^3 (defaults to 7850.0 steel).
        #[arg(long)]
        density: Option<f64>,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Compare parameters, active features, body masses, and digests between two `.calibr` files.
    Diff {
        /// Baseline `.calibr` document path.
        old_path: PathBuf,
        /// Updated `.calibr` document path.
        new_path: PathBuf,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Validate syntax, parameter DAG, feature acyclicity, full regen, manifold topology, and volume.
    Check {
        /// Source `.calibr` document path.
        path: PathBuf,
        /// Optional configuration ID overriding `active_config`.
        #[arg(long)]
        config: Option<u64>,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
}

/// Supported unit flags for `calibr new`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliUnit {
    /// Millimeters.
    Mm,
    /// International inches.
    In,
    /// Meters.
    M,
}

impl CliUnit {
    const fn to_model_unit(self) -> Unit {
        match self {
            Self::Mm => Unit::Mm,
            Self::In => Unit::In,
            Self::M => Unit::M,
        }
    }
}

/// Errors returned by CLI subcommands.
#[derive(Debug, Error)]
pub enum CliError {
    /// File system read or write failure.
    #[error("I/O error on `{path}`: {source}")]
    Io {
        /// Target file path.
        path: String,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    /// Invalid CLI flag or value.
    #[error("invalid argument: {0}")]
    InvalidArgs(String),
    /// CST parsing, expression, DAG, or configuration failure.
    #[error("model error: {0}")]
    Model(#[from] calibr::model::ModelError),
    /// 3D feature evaluation or PTN resolution failure.
    #[error("feature error: {0}")]
    Feature(#[from] calibr::features::FeatureError),
    /// Thread pool initialization failure.
    #[error("thread pool error: {0}")]
    ThreadPool(String),
    /// JSON serialization failure.
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    /// Document validation check failed.
    #[error("check failed: {0}")]
    CheckFailed(String),
}

/// Per-body summary emitted by `calibr regen`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RegenBodySummary {
    /// Body identifier.
    pub id: u64,
    /// Human-readable body name.
    pub name: String,
    /// Distinct vertex count.
    pub vertices: usize,
    /// Distinct edge count.
    pub edges: usize,
    /// Distinct face count.
    pub faces: usize,
    /// Enclosed volume in mm^3.
    pub volume_mm3: f64,
}

/// JSON report emitted by `calibr regen`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RegenReport {
    /// Path evaluated.
    pub path: String,
    /// Canonical CST document hash.
    pub doc_hash: String,
    /// Active configuration identifier used, if any.
    pub active_config: Option<u64>,
    /// BLAKE3 evaluation digest.
    pub digest: String,
    /// Inactive (suppressed or rolled-back) feature IDs.
    pub skipped_features: Vec<u64>,
    /// Evaluated solid body summaries.
    pub bodies: Vec<RegenBodySummary>,
}

/// Mass property projection used by `calibr mass`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MassPropsSummary {
    /// Enclosed volume in mm^3.
    pub volume_mm3: f64,
    /// Boundary surface area in mm^2.
    pub surface_area_mm2: f64,
    /// Total mass in kg.
    pub mass_kg: f64,
    /// Material density in kg/mm^3.
    pub density_kg_mm3: f64,
    /// Center of mass `[cx, cy, cz]` in mm.
    pub centroid_mm: [f64; 3],
    /// Principal moments of inertia `[I1, I2, I3]` about centroid.
    pub principal_moments: [f64; 3],
    /// Minimum bounding box corner `[min_x, min_y, min_z]` in mm.
    pub bbox_min_mm: [f64; 3],
    /// Maximum bounding box corner `[max_x, max_y, max_z]` in mm.
    pub bbox_max_mm: [f64; 3],
}

/// Per-body mass report entry emitted by `calibr mass`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BodyMassReport {
    /// Body identifier.
    pub id: u64,
    /// Body name.
    pub name: String,
    /// Exact mass properties for this body.
    pub properties: MassPropsSummary,
}

/// JSON report emitted by `calibr mass`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MassReport {
    /// Path evaluated.
    pub path: String,
    /// Active configuration identifier used, if any.
    pub active_config: Option<u64>,
    /// Density in kg/m^3.
    pub density_kg_m3: f64,
    /// Per-body mass properties in deterministic body order.
    pub bodies: Vec<BodyMassReport>,
    /// Parallel-axis combined mass properties across all bodies.
    pub combined: Option<MassPropsSummary>,
}

/// Parameter comparison row emitted by `calibr diff`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ParamDelta {
    /// Parameter name.
    pub name: String,
    /// Change kind (`added`, `removed`, or `changed`).
    pub status: String,
    /// Previous SI value (`None` if added).
    pub old_si: Option<f64>,
    /// New SI value (`None` if removed).
    pub new_si: Option<f64>,
}

/// Body mass comparison row emitted by `calibr diff`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BodyMassDelta {
    /// Body identifier.
    pub id: u64,
    /// Body name.
    pub name: String,
    /// Change kind (`added`, `removed`, `changed`, or `unchanged`).
    pub status: String,
    /// Previous volume in mm^3.
    pub old_volume_mm3: Option<f64>,
    /// New volume in mm^3.
    pub new_volume_mm3: Option<f64>,
    /// Previous mass in kg.
    pub old_mass_kg: Option<f64>,
    /// New mass in kg.
    pub new_mass_kg: Option<f64>,
}

/// JSON report emitted by `calibr diff`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DiffReport {
    /// Old document hash.
    pub old_doc_hash: String,
    /// New document hash.
    pub new_doc_hash: String,
    /// Old evaluation digest.
    pub old_digest: String,
    /// New evaluation digest.
    pub new_digest: String,
    /// Whether the final evaluated geometry digest changed.
    pub geometry_changed: bool,
    /// Differing resolved parameters.
    pub parameter_deltas: Vec<ParamDelta>,
    /// Features added in the new document.
    pub added_features: Vec<u64>,
    /// Features removed in the new document.
    pub removed_features: Vec<u64>,
    /// Per-body mass comparisons.
    pub body_deltas: Vec<BodyMassDelta>,
}

/// JSON report emitted by `calibr check`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CheckReport {
    /// Path checked.
    pub path: String,
    /// True when parse, DAG, regen, manifold/Euler, and volume checks all succeed.
    pub passed: bool,
    /// Canonical CST document hash.
    pub doc_hash: String,
    /// Active configuration identifier checked, if any.
    pub active_config: Option<u64>,
    /// Number of active evaluated features.
    pub active_features: usize,
    /// Number of skipped features.
    pub skipped_features: usize,
    /// Validated bodies with topology and volume counts.
    pub bodies: Vec<RegenBodySummary>,
    /// BLAKE3 evaluation digest.
    pub digest: String,
}

/// Dispatches a parsed [`Cli`] command and returns rendered stdout text.
pub fn dispatch(cli: Cli) -> Result<String, CliError> {
    match cli.command {
        Command::New { path, units, name } => cmd_new(&path, units, &name),
        Command::Regen {
            path,
            config,
            threads,
            json,
        } => cmd_regen(&path, config, threads, json),
        Command::Mass {
            path,
            config,
            density,
            json,
        } => cmd_mass(&path, config, density, json),
        Command::Diff {
            old_path,
            new_path,
            json,
        } => cmd_diff(&old_path, &new_path, json),
        Command::Check { path, config, json } => cmd_check(&path, config, json),
    }
}

/// Creates a valid starter `.calibr` CST document at `path`.
pub fn cmd_new(path: &Path, units: CliUnit, name: &str) -> Result<String, CliError> {
    let trimmed_name = name.trim();
    if trimmed_name.is_empty() {
        return Err(CliError::InvalidArgs(
            "part name must not be empty".to_string(),
        ));
    }
    let clean_name = trimmed_name.replace('"', "'");
    let model_unit = units.to_model_unit();
    let (w, d, h, bore) = match units {
        CliUnit::Mm => ("80 mm", "40 mm", "12 mm", "10 mm"),
        CliUnit::In => ("3 in", "1.5 in", "0.5 in", "0.375 in"),
        CliUnit::M => ("0.08 m", "0.04 m", "0.012 m", "0.01 m"),
    };

    let content = format!(
        concat!(
            "calibr 1\n",
            "units {unit}\n",
            "lifecycle in_work\n",
            "active_config 1\n",
            "param width = {w}\n",
            "param depth = {d}\n",
            "param height = {h}\n",
            "param hole_diameter = {bore}\n",
            "body 1 \"{name}\"\n",
            "feature 1 box \"Base Block\" body=1 {{\n",
            "    width = width\n",
            "    depth = depth\n",
            "    height = height\n",
            "}}\n",
            "feature 2 hole \"Mounting Bore\" body=1 deps=1 {{\n",
            "    on_face = face:1:0:cap_end:0\n",
            "    diameter = hole_diameter\n",
            "}}\n",
            "config 1 \"Default\" {{\n",
            "    suppress 2 = false\n",
            "}}\n",
            "config 2 \"Blank\" {{\n",
            "    suppress 2 = true\n",
            "}}\n"
        ),
        unit = model_unit,
        w = w,
        d = d,
        h = h,
        bore = bore,
        name = clean_name
    );

    // Ensure generated template parses cleanly before writing.
    let _ = CstDocument::parse(&content)?;

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| CliError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }
    fs::write(path, content).map_err(|source| CliError::Io {
        path: path.display().to_string(),
        source,
    })?;

    Ok(format!(
        "created {} (units: {model_unit}, body: \"{clean_name}\")\n",
        path.display()
    ))
}

/// Regenerates the document at `path` and returns formatted summary or JSON.
pub fn cmd_regen(
    path: &Path,
    config: Option<u64>,
    threads: Option<usize>,
    json: bool,
) -> Result<String, CliError> {
    let doc = read_and_parse(path)?;
    let mut cfg = EvaluatorConfig::default();
    if threads == Some(1) {
        cfg.parallel = false;
    }
    let eval = evaluate_with_threads(&doc, config.map(ConfigId), &cfg, threads)?;
    let report = build_regen_report(path, &eval);

    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
    }

    let mut out = format!(
        "regen {}: digest={}, bodies={}, skipped={}\n",
        report.path,
        report.digest,
        report.bodies.len(),
        report.skipped_features.len()
    );
    for b in &report.bodies {
        out.push_str(&format!(
            "  body {} \"{}\": V={} E={} F={} vol={:.6} mm^3\n",
            b.id, b.name, b.vertices, b.edges, b.faces, b.volume_mm3
        ));
    }
    Ok(out)
}

/// Evaluates the document at `path` and formats exact per-body and combined mass properties.
pub fn cmd_mass(
    path: &Path,
    config: Option<u64>,
    density: Option<f64>,
    json: bool,
) -> Result<String, CliError> {
    let doc = read_and_parse(path)?;
    let mut cfg = EvaluatorConfig::default();
    if let Some(d) = density {
        if !d.is_finite() || d <= 0.0 {
            return Err(CliError::InvalidArgs(format!(
                "density must be finite and positive, got {d}"
            )));
        }
        cfg.density_kg_m3 = d;
    }
    let eval = evaluate_document(&doc, config.map(ConfigId), &BTreeMap::new(), &cfg)?;
    macro_rules! summarize_mass {
        ($m:expr) => {{
            let m = $m;
            MassPropsSummary {
                volume_mm3: m.volume,
                surface_area_mm2: m.surface_area,
                mass_kg: m.mass,
                density_kg_mm3: m.density,
                centroid_mm: m.centroid,
                principal_moments: m.principal_moments,
                bbox_min_mm: m.bounding_box.0,
                bbox_max_mm: m.bounding_box.1,
            }
        }};
    }
    let report = MassReport {
        path: path.display().to_string(),
        active_config: eval.active_config.map(|c| c.0),
        density_kg_m3: cfg.density_kg_m3,
        bodies: eval
            .bodies
            .values()
            .map(|b| BodyMassReport {
                id: b.id.0,
                name: b.name.clone(),
                properties: summarize_mass!(&b.mass),
            })
            .collect(),
        combined: eval.combined_mass.as_ref().map(|m| summarize_mass!(m)),
    };

    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
    }

    let mut out = format!(
        "mass {} (density={:.2} kg/m^3):\n",
        report.path, report.density_kg_m3
    );
    for b in &report.bodies {
        let p = &b.properties;
        out.push_str(&format!(
            "  body {} \"{}\": vol={:.6} mm^3, area={:.6} mm^2, mass={:.6} kg, centroid=[{:.4}, {:.4}, {:.4}] mm\n",
            b.id,
            b.name,
            p.volume_mm3,
            p.surface_area_mm2,
            p.mass_kg,
            p.centroid_mm[0],
            p.centroid_mm[1],
            p.centroid_mm[2]
        ));
    }
    if let Some(c) = &report.combined {
        out.push_str(&format!(
            "  combined: vol={:.6} mm^3, area={:.6} mm^2, mass={:.6} kg, bbox=[{:.3},{:.3},{:.3}]..[{:.3},{:.3},{:.3}] mm\n",
            c.volume_mm3,
            c.surface_area_mm2,
            c.mass_kg,
            c.bbox_min_mm[0],
            c.bbox_min_mm[1],
            c.bbox_min_mm[2],
            c.bbox_max_mm[0],
            c.bbox_max_mm[1],
            c.bbox_max_mm[2]
        ));
    }
    Ok(out)
}

/// Compares two `.calibr` documents structurally and geometrically.
pub fn cmd_diff(old_path: &Path, new_path: &Path, json: bool) -> Result<String, CliError> {
    let old_doc = read_and_parse(old_path)?;
    let new_doc = read_and_parse(new_path)?;
    let old_state = FamilyTable::from_document(&old_doc)?.resolve(&old_doc, None)?;
    let new_state = FamilyTable::from_document(&new_doc)?.resolve(&new_doc, None)?;

    let cfg = EvaluatorConfig::default();
    let old_eval = evaluate_document(&old_doc, None, &BTreeMap::new(), &cfg)?;
    let new_eval = evaluate_document(&new_doc, None, &BTreeMap::new(), &cfg)?;

    let mut all_param_names = BTreeSet::new();
    all_param_names.extend(old_state.parameters.values().keys().cloned());
    all_param_names.extend(new_state.parameters.values().keys().cloned());

    let mut parameter_deltas = Vec::new();
    for name in all_param_names {
        let ov = old_state.parameters.get(&name).map(|q| q.value);
        let nv = new_state.parameters.get(&name).map(|q| q.value);
        match (ov, nv) {
            (None, Some(n)) => parameter_deltas.push(ParamDelta {
                name,
                status: "added".to_string(),
                old_si: None,
                new_si: Some(n),
            }),
            (Some(o), None) => parameter_deltas.push(ParamDelta {
                name,
                status: "removed".to_string(),
                old_si: Some(o),
                new_si: None,
            }),
            (Some(o), Some(n)) if (o - n).abs() > 1e-12 => parameter_deltas.push(ParamDelta {
                name,
                status: "changed".to_string(),
                old_si: Some(o),
                new_si: Some(n),
            }),
            _ => {}
        }
    }

    let old_fids: BTreeSet<FeatureId> = old_doc.features().into_iter().map(|f| f.id).collect();
    let new_fids: BTreeSet<FeatureId> = new_doc.features().into_iter().map(|f| f.id).collect();
    let added_features: Vec<u64> = new_fids.difference(&old_fids).map(|id| id.0).collect();
    let removed_features: Vec<u64> = old_fids.difference(&new_fids).map(|id| id.0).collect();

    let mut all_bids = BTreeSet::new();
    all_bids.extend(old_eval.bodies.keys().copied());
    all_bids.extend(new_eval.bodies.keys().copied());

    let mut body_deltas = Vec::new();
    for bid in all_bids {
        match (old_eval.bodies.get(&bid), new_eval.bodies.get(&bid)) {
            (None, Some(nb)) => body_deltas.push(BodyMassDelta {
                id: bid.0,
                name: nb.name.clone(),
                status: "added".to_string(),
                old_volume_mm3: None,
                new_volume_mm3: Some(nb.mass.volume),
                old_mass_kg: None,
                new_mass_kg: Some(nb.mass.mass),
            }),
            (Some(ob), None) => body_deltas.push(BodyMassDelta {
                id: bid.0,
                name: ob.name.clone(),
                status: "removed".to_string(),
                old_volume_mm3: Some(ob.mass.volume),
                new_volume_mm3: None,
                old_mass_kg: Some(ob.mass.mass),
                new_mass_kg: None,
            }),
            (Some(ob), Some(nb)) => {
                let dv = (nb.mass.volume - ob.mass.volume).abs();
                let changed = dv > 1e-9 || ob.mass.centroid != nb.mass.centroid;
                body_deltas.push(BodyMassDelta {
                    id: bid.0,
                    name: nb.name.clone(),
                    status: if changed {
                        "changed".to_string()
                    } else {
                        "unchanged".to_string()
                    },
                    old_volume_mm3: Some(ob.mass.volume),
                    new_volume_mm3: Some(nb.mass.volume),
                    old_mass_kg: Some(ob.mass.mass),
                    new_mass_kg: Some(nb.mass.mass),
                });
            }
            (None, None) => {}
        }
    }

    let report = DiffReport {
        old_doc_hash: old_eval.doc_hash.to_hex(),
        new_doc_hash: new_eval.doc_hash.to_hex(),
        old_digest: old_eval.digest.to_hex(),
        new_digest: new_eval.digest.to_hex(),
        geometry_changed: old_eval.digest != new_eval.digest,
        parameter_deltas,
        added_features,
        removed_features,
        body_deltas,
    };

    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
    }

    let mut out = format!(
        "diff {} -> {}: geometry_changed={}\n",
        old_path.display(),
        new_path.display(),
        report.geometry_changed
    );
    out.push_str(&format!(
        "  digest: {} -> {}\n",
        report.old_digest, report.new_digest
    ));
    for pd in &report.parameter_deltas {
        out.push_str(&format!(
            "  param {} [{}]: {:?} -> {:?} (SI)\n",
            pd.name, pd.status, pd.old_si, pd.new_si
        ));
    }
    for bd in &report.body_deltas {
        out.push_str(&format!(
            "  body {} \"{}\" [{}]: vol {:?} -> {:?} mm^3\n",
            bd.id, bd.name, bd.status, bd.old_volume_mm3, bd.new_volume_mm3
        ));
    }
    Ok(out)
}

/// Performs syntax, DAG, parameter, regeneration, manifold/Euler, and volume checks on `path`.
pub fn cmd_check(path: &Path, config: Option<u64>, json: bool) -> Result<String, CliError> {
    let doc = read_and_parse(path)?;
    let cfg_id = config.map(ConfigId);
    let resolved = FamilyTable::from_document(&doc)?.resolve(&doc, cfg_id)?;
    let eval_cfg = EvaluatorConfig {
        validate_topology: true,
        ..EvaluatorConfig::default()
    };
    let eval = evaluate_document(&doc, cfg_id, &BTreeMap::new(), &eval_cfg)?;

    if eval.bodies.is_empty() {
        return Err(CliError::CheckFailed(
            "document produced zero evaluated solid bodies".to_string(),
        ));
    }
    for (&bid, body) in &eval.bodies {
        body.solid.validate()?;
        if !body.mass.volume.is_finite() || body.mass.volume <= 0.0 {
            return Err(CliError::CheckFailed(format!(
                "body {bid} has non-positive volume {}",
                body.mass.volume
            )));
        }
    }

    let regen = build_regen_report(path, &eval);
    let report = CheckReport {
        path: path.display().to_string(),
        passed: true,
        doc_hash: regen.doc_hash,
        active_config: regen.active_config,
        active_features: resolved.plan.active_order.len(),
        skipped_features: eval.skipped_features.len(),
        bodies: regen.bodies,
        digest: regen.digest,
    };

    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
    }

    Ok(format!(
        "check OK: {} (bodies={}, active_features={}, digest={})\n",
        report.path,
        report.bodies.len(),
        report.active_features,
        report.digest
    ))
}

fn read_and_parse(path: &Path) -> Result<CstDocument, CliError> {
    let raw = fs::read_to_string(path).map_err(|source| CliError::Io {
        path: path.display().to_string(),
        source,
    })?;
    Ok(CstDocument::parse(&raw)?)
}

fn evaluate_with_threads(
    doc: &CstDocument,
    config_id: Option<ConfigId>,
    cfg: &EvaluatorConfig,
    threads: Option<usize>,
) -> Result<PartEvaluation, CliError> {
    match threads {
        Some(0) => Err(CliError::InvalidArgs(
            "thread count must be at least 1".to_string(),
        )),
        Some(n) => {
            let pool = ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .map_err(|err| CliError::ThreadPool(err.to_string()))?;
            let empty_sketches = BTreeMap::new();
            Ok(pool.install(|| evaluate_document(doc, config_id, &empty_sketches, cfg))?)
        }
        None => Ok(evaluate_document(doc, config_id, &BTreeMap::new(), cfg)?),
    }
}

fn build_regen_report(path: &Path, eval: &PartEvaluation) -> RegenReport {
    let bodies = eval
        .bodies
        .values()
        .map(|b| {
            let (v, e, f) = b.solid.topology_counts();
            RegenBodySummary {
                id: b.id.0,
                name: b.name.clone(),
                vertices: v,
                edges: e,
                faces: f,
                volume_mm3: b.mass.volume,
            }
        })
        .collect();

    RegenReport {
        path: path.display().to_string(),
        doc_hash: eval.doc_hash.to_hex(),
        active_config: eval.active_config.map(|c| c.0),
        digest: eval.digest.to_hex(),
        skipped_features: eval.skipped_features.iter().map(|f| f.0).collect(),
        bodies,
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    struct TempDirGuard(PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_temp_dir(tag: &str) -> Result<TempDirGuard, CliError> {
        let dir =
            std::env::temp_dir().join(format!("calibr_cli_test_{}_{}", tag, std::process::id()));
        fs::create_dir_all(&dir).map_err(|source| CliError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        Ok(TempDirGuard(dir))
    }

    #[test]
    fn cli_new_regen_mass_diff_and_check_end_to_end() -> Result<(), Box<dyn std::error::Error>> {
        let guard = make_temp_dir("e2e")?;
        let part_a = guard.0.join("block_a.calibr");
        let part_b = guard.0.join("block_b.calibr");

        let new_msg = cmd_new(&part_a, CliUnit::Mm, "Mounting Block")?;
        assert!(new_msg.contains("Mounting Block"));
        assert!(part_a.exists());

        let regen_1 = cmd_regen(&part_a, None, Some(1), true)?;
        let regen_4 = cmd_regen(&part_a, None, Some(4), true)?;
        assert_eq!(regen_1, regen_4);
        let parsed_regen: serde_json::Value = serde_json::from_str(&regen_1)?;
        let v_a = parsed_regen["bodies"][0]["volume_mm3"]
            .as_f64()
            .ok_or("missing volume_mm3")?;
        let expected_v = 80.0 * 40.0 * 12.0 - PI * 25.0 * 12.0;
        assert!((v_a - expected_v).abs() < 1e-4);

        let mass_json = cmd_mass(&part_a, Some(2), Some(2700.0), true)?;
        let parsed_mass: serde_json::Value = serde_json::from_str(&mass_json)?;
        let vol_blank = parsed_mass["combined"]["volume_mm3"]
            .as_f64()
            .ok_or("missing combined volume_mm3")?;
        assert!((vol_blank - 80.0 * 40.0 * 12.0).abs() < 1e-6);

        let src_a = fs::read_to_string(&part_a)?;
        let src_b = src_a.replace("param width = 80 mm", "param width = 100 mm");
        fs::write(&part_b, src_b)?;

        let diff_json = cmd_diff(&part_a, &part_b, true)?;
        let parsed_diff: serde_json::Value = serde_json::from_str(&diff_json)?;
        assert_eq!(parsed_diff["geometry_changed"], serde_json::json!(true));

        let check_msg = cmd_check(&part_b, None, true)?;
        let parsed_check: serde_json::Value = serde_json::from_str(&check_msg)?;
        assert_eq!(parsed_check["passed"], serde_json::json!(true));
        Ok(())
    }
}
