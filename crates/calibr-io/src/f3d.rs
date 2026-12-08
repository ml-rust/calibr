//! Pure-Rust `.f3d` / `.f3z` parametric archive importer, CST exporter, and B-Rep builder.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{
    BooleanOp, BrepModel, Curve, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d,
    ProfileSegment2d, SolidId, Surface, boolean_solids, extrude_profile, make_sphere,
};
use cadr::nurbs::{NurbsCurve, NurbsSurface};
use calibr_model::is_valid_param_name;
use calibr_step::{StepBodyKind, StepImportConfig};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

use crate::error::IoError;
use crate::math::{canon_f64, fmt_f64};
use crate::step::import_step;
use crate::threemf::{
    MAX_ZIP_ENTRIES, MAX_ZIP_TOTAL_BYTES, XmlNode, parse_xml_root, read_zip_entries,
};

const MAX_NESTED_ARCHIVE_DEPTH: usize = 4;
const TRANSLATE_EPS: f64 = 1e-12;

/// Feature kind in a parametric `.f3d` / `.f3z` design timeline.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum F3dFeatureKind {
    /// Axis-aligned rectangular box primitive.
    Box,
    /// Right circular cylinder primitive.
    Cylinder,
    /// Sphere primitive.
    Sphere,
    /// Linear profile extrusion.
    Extrude,
    /// Axisymmetric profile revolution.
    Revolve,
    /// Subtractive cylindrical hole feature.
    Hole,
    /// Edge fillet feature.
    Fillet,
    /// Edge chamfer feature.
    Chamfer,
    /// Unrecognized timeline feature kind.
    Unknown(String),
}

/// Single parametric feature entry extracted from an `.f3d` / `.f3z` timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct F3dFeatureEntry {
    /// Display or internal name of the timeline feature.
    pub name: String,
    /// Classified feature kind.
    pub kind: F3dFeatureKind,
    /// Numeric feature parameters (lengths scaled to millimetres).
    pub params: BTreeMap<String, f64>,
    /// Whether the feature is suppressed in the timeline.
    pub suppressed: bool,
}

/// Parsed `.f3d` / `.f3z` parametric design archive.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct F3dDocument {
    /// Design title extracted from `Manifest.dat` or design metadata.
    pub design_name: String,
    /// Scale factor converting native design length units into millimetres.
    pub unit_mm_scale: f64,
    /// Named user parameters scaled into millimetres.
    pub parameters: BTreeMap<String, f64>,
    /// Ordered parametric feature timeline.
    pub timeline: Vec<F3dFeatureEntry>,
    /// Archive entry paths of embedded `.step` / `.stp` geometry files.
    pub embedded_step_files: Vec<String>,
    /// Non-fatal import diagnostics.
    pub warnings: Vec<String>,
}

impl F3dDocument {
    /// Emits a deterministic, valid `.calibr` CST document preserving parameters and timeline.
    #[must_use]
    pub fn to_calibr_cst(&self) -> String {
        let mut out =
            String::with_capacity(512usize.saturating_add(self.timeline.len().saturating_mul(160)));
        out.push_str("calibr 1\nunits mm\nlifecycle in_work\n");

        if !self.parameters.is_empty() {
            out.push('\n');
            let mut used_names = BTreeSet::new();
            for (raw_name, &value) in &self.parameters {
                if !value.is_finite() {
                    continue;
                }
                let param_name = unique_param_name(raw_name, &mut used_names);
                out.push_str(&format!("param {param_name} = {} mm\n", fmt_f64(value)));
            }
        }

        let body_name = if self.design_name.trim().is_empty() {
            "Imported"
        } else {
            self.design_name.trim()
        };
        out.push_str(&format!("\nbody 1 {}\n", quote_cst_string(body_name)));

        if !self.timeline.is_empty() {
            out.push('\n');
        }

        let mut last_active_id: Option<u64> = None;
        for (idx, entry) in self.timeline.iter().enumerate() {
            let feat_id = (idx as u64) + 1;
            let kind_kw = cst_kind_keyword(&entry.kind);

            let mut kvs: BTreeMap<String, String> = BTreeMap::new();
            kvs.insert("source_name".to_string(), quote_cst_string(&entry.name));
            if let F3dFeatureKind::Unknown(raw) = &entry.kind {
                kvs.insert("original_kind".to_string(), quote_cst_string(raw));
            }
            let mut used_keys = BTreeSet::new();
            for existing_key in kvs.keys() {
                used_keys.insert(existing_key.clone());
            }
            for (raw_key, &val) in &entry.params {
                if !val.is_finite() {
                    continue;
                }
                let key = unique_param_name(raw_key, &mut used_keys);
                if is_dimensionless_param_key(raw_key) {
                    kvs.insert(key, fmt_f64(val));
                } else {
                    kvs.insert(key, format!("{} mm", fmt_f64(val)));
                }
            }

            let dep_id = if matches!(
                entry.kind,
                F3dFeatureKind::Hole | F3dFeatureKind::Fillet | F3dFeatureKind::Chamfer
            ) {
                last_active_id
            } else {
                None
            };

            out.push_str(&format!(
                "feature {feat_id} {kind_kw} {}",
                quote_cst_string(&entry.name)
            ));
            if entry.suppressed {
                out.push_str(" suppressed");
            }
            out.push_str(" body=1");
            if let Some(prev_id) = dep_id {
                out.push_str(&format!(" deps={prev_id}"));
            }
            out.push_str(" {\n");
            for (k, v) in &kvs {
                out.push_str(&format!("    {k} = {v}\n"));
            }
            out.push_str("}\n");

            if !entry.suppressed {
                last_active_id = Some(feat_id);
            }
        }

        out
    }
}

/// Imports an `.f3d` or `.f3z` ZIP archive from raw bytes.
///
/// Unpacks nested `.f3d` archives inside `.f3z` assembly packages, parses `Manifest.dat`
/// and XML/JSON design metadata, and detects any embedded `.step` / `.stp` geometry files.
pub fn import_f3d_bytes(bytes: &[u8]) -> Result<F3dDocument, IoError> {
    let mut entries = BTreeMap::new();
    let mut warnings = Vec::new();
    let mut total_bytes = 0usize;
    unpack_f3d_archive_entries(bytes, "", 0, &mut total_bytes, &mut entries, &mut warnings)?;

    if entries.is_empty() {
        return Err(IoError::Parse {
            format: "F3D".to_string(),
            message: "archive contains no entries".to_string(),
        });
    }

    let mut design_name = String::new();
    let mut manifest_unit_scale: Option<f64> = None;
    let mut design_unit_scale: Option<f64> = None;
    let mut parameters: BTreeMap<String, f64> = BTreeMap::new();
    let mut timeline: Vec<F3dFeatureEntry> = Vec::new();
    let mut embedded_step_files: Vec<String> = Vec::new();

    // First pass: collect embedded STEP paths and parse Manifest.dat files
    // (top-level manifests before nested ones so outer assembly titles win).
    let mut manifest_paths: Vec<String> = Vec::new();
    let mut design_xml_paths: Vec<String> = Vec::new();
    let mut design_json_paths: Vec<String> = Vec::new();

    for path in entries.keys() {
        let lower = path.to_ascii_lowercase();
        let file_name = entry_basename(&lower);
        if lower.ends_with(".step") || lower.ends_with(".stp") {
            embedded_step_files.push(path.clone());
        } else if file_name == "manifest.dat"
            || file_name == "manifest.xml"
            || file_name == "manifest.json"
        {
            manifest_paths.push(path.clone());
        } else if lower.ends_with(".xml") && is_design_metadata_name(file_name) {
            design_xml_paths.push(path.clone());
        } else if lower.ends_with(".json") && is_design_metadata_name(file_name) {
            design_json_paths.push(path.clone());
        }
    }

    // Sort manifests by nesting depth (fewer "!/" separators first) then lexicographically.
    manifest_paths.sort_by(|a, b| {
        let da = a.matches("!/").count();
        let db = b.matches("!/").count();
        da.cmp(&db).then_with(|| a.cmp(b))
    });

    for path in &manifest_paths {
        let Some(data) = entries.get(path) else {
            continue;
        };
        let Ok(text) = std::str::from_utf8(data) else {
            warnings.push(format!("manifest entry '{path}' is not valid UTF-8"));
            continue;
        };
        parse_manifest_text(
            text,
            path,
            &mut design_name,
            &mut manifest_unit_scale,
            &mut parameters,
            &mut timeline,
            &mut warnings,
        )?;
    }

    let base_scale = manifest_unit_scale.unwrap_or(1.0);

    for path in &design_xml_paths {
        let Some(data) = entries.get(path) else {
            continue;
        };
        let text = std::str::from_utf8(data).map_err(|e| IoError::Parse {
            format: "F3D".to_string(),
            message: format!("design XML '{path}' is not valid UTF-8: {e}"),
        })?;
        let root = parse_xml_root(text).map_err(remap_f3d_error)?;
        parse_design_xml_node(
            &root,
            base_scale,
            &mut design_name,
            &mut design_unit_scale,
            &mut parameters,
            &mut timeline,
            &mut warnings,
        );
    }

    for path in &design_json_paths {
        let Some(data) = entries.get(path) else {
            continue;
        };
        let text = std::str::from_utf8(data).map_err(|e| IoError::Parse {
            format: "F3D".to_string(),
            message: format!("design JSON '{path}' is not valid UTF-8: {e}"),
        })?;
        let json: JsonValue = serde_json::from_str(text)?;
        parse_design_json_value(
            &json,
            base_scale,
            &mut design_name,
            &mut design_unit_scale,
            &mut parameters,
            &mut timeline,
            &mut warnings,
        );
    }

    if manifest_paths.is_empty()
        && design_xml_paths.is_empty()
        && design_json_paths.is_empty()
        && embedded_step_files.is_empty()
    {
        return Err(IoError::Parse {
            format: "F3D".to_string(),
            message: "archive contains no Manifest.dat, design metadata, or embedded STEP geometry"
                .to_string(),
        });
    }

    if design_name.trim().is_empty() {
        design_name = "Untitled".to_string();
    }

    let unit_mm_scale = design_unit_scale.or(manifest_unit_scale).unwrap_or(1.0);

    Ok(F3dDocument {
        design_name,
        unit_mm_scale: canon_f64(unit_mm_scale),
        parameters,
        timeline,
        embedded_step_files,
        warnings,
    })
}

/// Builds closed B-Rep solids from an [`F3dDocument`].
///
/// When `doc.embedded_step_files` is non-empty and `archive_bytes` is provided, imports
/// the embedded STEP solids directly via `calibr-step`. Otherwise reconstructs B-Rep
/// solids from the parsed parametric timeline (`Box`, `Cylinder`, `Sphere`, `Extrude`, `Hole`).
pub fn f3d_to_brep(
    doc: &F3dDocument,
    archive_bytes: Option<&[u8]>,
) -> Result<(BrepModel, Vec<SolidId>), IoError> {
    if !doc.embedded_step_files.is_empty()
        && let Some(bytes) = archive_bytes
    {
        let mut entries = BTreeMap::new();
        let mut unpack_warnings = Vec::new();
        let mut total_bytes = 0usize;
        unpack_f3d_archive_entries(
            bytes,
            "",
            0,
            &mut total_bytes,
            &mut entries,
            &mut unpack_warnings,
        )?;

        let mut combined = BrepModel::new();
        let mut solids = Vec::new();
        let step_cfg = StepImportConfig::default();

        for step_path in &doc.embedded_step_files {
            let Some(step_bytes) = entries.get(step_path) else {
                continue;
            };
            let step_str = std::str::from_utf8(step_bytes).map_err(|e| IoError::Parse {
                format: "F3D".to_string(),
                message: format!("embedded STEP '{step_path}' is not valid UTF-8: {e}"),
            })?;
            let step_doc = import_step(step_str, &step_cfg)?;
            for body in &step_doc.bodies {
                if let StepBodyKind::ClosedSolid(src_solid) = body.kind {
                    let new_solid =
                        copy_solid_into(&step_doc.model, src_solid, &mut combined, None)?;
                    combined.check_manifold_and_euler(new_solid)?;
                    solids.push(new_solid);
                }
            }
        }

        if !solids.is_empty() {
            return Ok((combined, solids));
        }
    }

    reconstruct_timeline_brep(doc)
}

fn reconstruct_timeline_brep(doc: &F3dDocument) -> Result<(BrepModel, Vec<SolidId>), IoError> {
    let mut built_solids: Vec<(BrepModel, SolidId)> = Vec::new();

    for (idx, entry) in doc.timeline.iter().enumerate() {
        if entry.suppressed {
            continue;
        }
        let feat_id = (idx as u64) + 1;
        match &entry.kind {
            F3dFeatureKind::Box => {
                let width = resolve_feature_dim(
                    &entry.params,
                    &doc.parameters,
                    &["width", "length", "x_size", "dx"],
                    &["width", "length"],
                )
                .ok_or_else(|| {
                    IoError::InvalidInput(format!(
                        "Box '{}' is missing width parameter",
                        entry.name
                    ))
                })?;
                let depth = resolve_feature_dim(
                    &entry.params,
                    &doc.parameters,
                    &["depth", "y_size", "dy"],
                    &["depth"],
                )
                .ok_or_else(|| {
                    IoError::InvalidInput(format!(
                        "Box '{}' is missing depth parameter",
                        entry.name
                    ))
                })?;
                let height = resolve_feature_dim(
                    &entry.params,
                    &doc.parameters,
                    &["height", "thickness", "z_size", "dz"],
                    &["height", "thickness"],
                )
                .ok_or_else(|| {
                    IoError::InvalidInput(format!(
                        "Box '{}' is missing height parameter",
                        entry.name
                    ))
                })?;
                let origin = feature_origin(&entry.params);
                let solid_pair = build_box_solid(width, depth, height, origin, feat_id)?;
                built_solids.push(solid_pair);
            }
            F3dFeatureKind::Cylinder => {
                let radius = resolve_radius(&entry.params, &doc.parameters).ok_or_else(|| {
                    IoError::InvalidInput(format!(
                        "Cylinder '{}' is missing radius or diameter parameter",
                        entry.name
                    ))
                })?;
                let height = resolve_feature_dim(
                    &entry.params,
                    &doc.parameters,
                    &["height", "depth", "length"],
                    &["height", "depth"],
                )
                .ok_or_else(|| {
                    IoError::InvalidInput(format!(
                        "Cylinder '{}' is missing height parameter",
                        entry.name
                    ))
                })?;
                let origin = feature_origin(&entry.params);
                let solid_pair = build_cylinder_solid(radius, height, origin, feat_id)?;
                built_solids.push(solid_pair);
            }
            F3dFeatureKind::Sphere => {
                let radius = resolve_radius(&entry.params, &doc.parameters).ok_or_else(|| {
                    IoError::InvalidInput(format!(
                        "Sphere '{}' is missing radius or diameter parameter",
                        entry.name
                    ))
                })?;
                let origin = feature_origin(&entry.params);
                let solid_pair = build_sphere_solid(radius, origin)?;
                built_solids.push(solid_pair);
            }
            F3dFeatureKind::Extrude => {
                let height = resolve_feature_dim(
                    &entry.params,
                    &doc.parameters,
                    &["distance", "height", "depth", "length"],
                    &["height", "depth", "distance"],
                )
                .ok_or_else(|| {
                    IoError::InvalidInput(format!(
                        "Extrude '{}' is missing distance/height parameter",
                        entry.name
                    ))
                })?;
                let origin = feature_origin(&entry.params);
                let solid_pair =
                    if let Some(radius) = resolve_radius(&entry.params, &BTreeMap::new()) {
                        build_cylinder_solid(radius, height, origin, feat_id)?
                    } else {
                        let width = resolve_feature_dim(
                            &entry.params,
                            &doc.parameters,
                            &["width", "length", "x_size"],
                            &["width"],
                        )
                        .ok_or_else(|| {
                            IoError::InvalidInput(format!(
                                "Extrude '{}' is missing profile width or radius",
                                entry.name
                            ))
                        })?;
                        let depth = resolve_feature_dim(
                            &entry.params,
                            &doc.parameters,
                            &["depth", "y_size"],
                            &["depth"],
                        )
                        .ok_or_else(|| {
                            IoError::InvalidInput(format!(
                                "Extrude '{}' is missing profile depth",
                                entry.name
                            ))
                        })?;
                        build_box_solid(width, depth, height, origin, feat_id)?
                    };
                built_solids.push(solid_pair);
            }
            F3dFeatureKind::Hole => {
                let Some((base_model, base_solid)) = built_solids.pop() else {
                    return Err(IoError::InvalidInput(format!(
                        "Hole '{}' has no preceding base solid in timeline",
                        entry.name
                    )));
                };
                let radius =
                    resolve_hole_radius(&entry.params, &doc.parameters).ok_or_else(|| {
                        IoError::InvalidInput(format!(
                            "Hole '{}' is missing radius or diameter parameter",
                            entry.name
                        ))
                    })?;
                let (bmin, bmax) = model_vertex_bounds(&base_model);
                let depth = resolve_feature_dim(
                    &entry.params,
                    &doc.parameters,
                    &["depth", "height", "length"],
                    &["hole_depth", "height"],
                )
                .unwrap_or_else(|| (bmax[2] - bmin[2]).max(1.0));

                let cx = first_param(&entry.params, &["x", "cx", "origin_x"])
                    .unwrap_or_else(|| 0.5 * (bmin[0] + bmax[0]));
                let cy = first_param(&entry.params, &["y", "cy", "origin_y"])
                    .unwrap_or_else(|| 0.5 * (bmin[1] + bmax[1]));
                let cz = first_param(&entry.params, &["z", "cz", "origin_z"]).unwrap_or(bmin[2]);

                let (tool_model, tool_solid) =
                    build_cylinder_solid(radius, depth, [cx, cy, cz], feat_id)?;
                let (res_model, _hist) = match boolean_solids(
                    &base_model,
                    base_solid,
                    &tool_model,
                    tool_solid,
                    BooleanOp::Difference,
                ) {
                    Ok(ok) => ok,
                    Err(first_err) => {
                        if let Some((ext_model, ext_solid)) = try_overhang_coplanar_hole(
                            &base_model,
                            radius,
                            depth,
                            [cx, cy, cz],
                            feat_id,
                        )? {
                            boolean_solids(
                                &base_model,
                                base_solid,
                                &ext_model,
                                ext_solid,
                                BooleanOp::Difference,
                            )?
                        } else {
                            return Err(first_err.into());
                        }
                    }
                };
                let res_solid = first_solid(&res_model, &entry.name)?;
                built_solids.push((res_model, res_solid));
            }
            F3dFeatureKind::Revolve
            | F3dFeatureKind::Fillet
            | F3dFeatureKind::Chamfer
            | F3dFeatureKind::Unknown(_) => {}
        }
    }

    let mut combined = BrepModel::new();
    let mut top_solids = Vec::with_capacity(built_solids.len());
    for (src_model, src_solid) in &built_solids {
        let new_solid = copy_solid_into(src_model, *src_solid, &mut combined, None)?;
        combined.check_manifold_and_euler(new_solid)?;
        top_solids.push(new_solid);
    }

    Ok((combined, top_solids))
}

fn unpack_f3d_archive_entries(
    bytes: &[u8],
    prefix: &str,
    depth: usize,
    total_bytes: &mut usize,
    out: &mut BTreeMap<String, Vec<u8>>,
    warnings: &mut Vec<String>,
) -> Result<(), IoError> {
    let entries = read_zip_entries(bytes).map_err(remap_f3d_error)?;
    for (path, data) in entries {
        let full_key = if prefix.is_empty() {
            path.clone()
        } else {
            format!("{prefix}!/{path}")
        };
        let lower = path.to_ascii_lowercase();
        if (lower.ends_with(".f3d") || lower.ends_with(".f3z")) && depth < MAX_NESTED_ARCHIVE_DEPTH
        {
            match unpack_f3d_archive_entries(
                &data,
                &full_key,
                depth + 1,
                total_bytes,
                out,
                warnings,
            ) {
                Ok(()) => {}
                Err(err @ IoError::AllocationLimitExceeded { .. }) => return Err(err),
                Err(err) => {
                    warnings.push(format!(
                        "failed to unpack nested archive '{full_key}': {err}"
                    ));
                }
            }
        } else {
            if out.len() >= MAX_ZIP_ENTRIES {
                return Err(IoError::AllocationLimitExceeded {
                    context: "F3D archive cumulative entry count".to_string(),
                    requested: out.len().saturating_add(1),
                    limit: MAX_ZIP_ENTRIES,
                });
            }
            let next_total = total_bytes.saturating_add(data.len());
            if next_total > MAX_ZIP_TOTAL_BYTES {
                return Err(IoError::AllocationLimitExceeded {
                    context: format!("F3D archive cumulative unpacked bytes at '{full_key}'"),
                    requested: next_total,
                    limit: MAX_ZIP_TOTAL_BYTES,
                });
            }
            *total_bytes = next_total;
            out.insert(full_key, data);
        }
    }
    Ok(())
}

fn remap_f3d_error(err: IoError) -> IoError {
    match err {
        IoError::Parse { message, .. } => IoError::Parse {
            format: "F3D".to_string(),
            message,
        },
        other => other,
    }
}

fn entry_basename(path: &str) -> &str {
    let after_nested = path.rsplit("!/").next().unwrap_or(path);
    after_nested.rsplit('/').next().unwrap_or(after_nested)
}

fn is_design_metadata_name(file_name_lower: &str) -> bool {
    file_name_lower.contains("design")
        || file_name_lower.contains("param")
        || file_name_lower.contains("timeline")
        || file_name_lower == "model.xml"
        || file_name_lower == "model.json"
}

fn parse_unit_mm_scale(raw: &str) -> Option<f64> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "mm" | "millimeter" | "millimeters" | "millimetre" | "millimetres" => Some(1.0),
        "cm" | "centimeter" | "centimeters" | "centimetre" | "centimetres" => Some(10.0),
        "m" | "meter" | "meters" | "metre" | "metres" => Some(1000.0),
        "in" | "inch" | "inches" => Some(25.4),
        "ft" | "foot" | "feet" => Some(304.8),
        _ => None,
    }
}

fn parse_manifest_text(
    raw_text: &str,
    path: &str,
    design_name: &mut String,
    unit_scale: &mut Option<f64>,
    parameters: &mut BTreeMap<String, f64>,
    timeline: &mut Vec<F3dFeatureEntry>,
    warnings: &mut Vec<String>,
) -> Result<(), IoError> {
    let trimmed = raw_text.trim_start_matches('\u{FEFF}').trim();
    if trimmed.is_empty() {
        return Ok(());
    }

    if trimmed.starts_with('{') {
        match serde_json::from_str::<JsonValue>(trimmed) {
            Ok(json) => {
                parse_design_json_value(
                    &json,
                    unit_scale.unwrap_or(1.0),
                    design_name,
                    unit_scale,
                    parameters,
                    timeline,
                    warnings,
                );
            }
            Err(err) => {
                warnings.push(format!("failed to parse JSON manifest '{path}': {err}"));
            }
        }
        return Ok(());
    }

    if trimmed.starts_with('<') {
        match parse_xml_root(trimmed) {
            Ok(root) => {
                if design_name.is_empty()
                    && let Some(n) =
                        find_attr_ci(&root.attrs, &["design_name", "designname", "name", "title"])
                {
                    *design_name = n.to_string();
                }
                if unit_scale.is_none()
                    && let Some(u) =
                        find_attr_ci(&root.attrs, &["units", "unit", "lengthunit", "length_unit"])
                {
                    *unit_scale = parse_unit_mm_scale(u);
                }
                for child in &root.children {
                    let lname = child.name.to_ascii_lowercase();
                    if design_name.is_empty()
                        && matches!(
                            lname.as_str(),
                            "designname" | "design_name" | "name" | "title"
                        )
                        && let Some(v) = find_attr_ci(&child.attrs, &["value", "name"])
                    {
                        *design_name = v.to_string();
                    } else if unit_scale.is_none()
                        && matches!(
                            lname.as_str(),
                            "units" | "unit" | "lengthunit" | "length_unit"
                        )
                        && let Some(v) = find_attr_ci(&child.attrs, &["value", "unit", "units"])
                    {
                        *unit_scale = parse_unit_mm_scale(v);
                    }
                }
            }
            Err(err @ IoError::AllocationLimitExceeded { .. }) => return Err(remap_f3d_error(err)),
            Err(err) => {
                warnings.push(format!("failed to parse XML manifest '{path}': {err}"));
            }
        }
        return Ok(());
    }

    for line in trimmed.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        let sep = line.find('=').or_else(|| line.find(':'));
        let Some(idx) = sep else {
            continue;
        };
        let key = line[..idx].trim().to_ascii_lowercase();
        let val = line[idx + 1..].trim().trim_matches('"');
        if val.is_empty() {
            continue;
        }
        match key.as_str() {
            "designname" | "design_name" | "name" | "title" => {
                if design_name.is_empty() {
                    *design_name = val.to_string();
                }
            }
            "units" | "unit" | "lengthunit" | "length_unit" if unit_scale.is_none() => {
                if let Some(scale) = parse_unit_mm_scale(val) {
                    *unit_scale = Some(scale);
                } else {
                    warnings.push(format!("unrecognized unit '{val}' in '{path}'"));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn parse_design_xml_node(
    root: &XmlNode,
    default_scale: f64,
    design_name: &mut String,
    design_unit_scale: &mut Option<f64>,
    parameters: &mut BTreeMap<String, f64>,
    timeline: &mut Vec<F3dFeatureEntry>,
    warnings: &mut Vec<String>,
) {
    if design_name.is_empty()
        && let Some(n) = find_attr_ci(&root.attrs, &["design_name", "designname", "name", "title"])
        && !n.trim().is_empty()
    {
        *design_name = n.trim().to_string();
    }

    let local_scale = find_attr_ci(&root.attrs, &["units", "unit", "lengthunit", "length_unit"])
        .and_then(|u| {
            let parsed = parse_unit_mm_scale(u);
            if parsed.is_none() {
                warnings.push(format!("unrecognized design XML unit '{u}'"));
            }
            parsed
        })
        .unwrap_or(default_scale);

    if find_attr_ci(&root.attrs, &["units", "unit", "lengthunit", "length_unit"]).is_some()
        && design_unit_scale.is_none()
    {
        *design_unit_scale = Some(local_scale);
    }

    // Pass 1: parameters first so timeline expressions can resolve parameter names.
    for child in &root.children {
        let lname = child.name.to_ascii_lowercase();
        if matches!(lname.as_str(), "parameters" | "userparameters" | "params") {
            for pnode in &child.children {
                extract_xml_parameter(pnode, local_scale, parameters, warnings);
            }
        } else if matches!(lname.as_str(), "parameter" | "param") {
            extract_xml_parameter(child, local_scale, parameters, warnings);
        }
    }

    // Pass 2: timeline features.
    for child in &root.children {
        let lname = child.name.to_ascii_lowercase();
        if matches!(lname.as_str(), "timeline" | "features") {
            for fnode in &child.children {
                if let Some(entry) =
                    extract_xml_feature(fnode, local_scale, parameters, timeline.len(), warnings)
                {
                    timeline.push(entry);
                }
            }
        } else if lname == "feature"
            && let Some(entry) =
                extract_xml_feature(child, local_scale, parameters, timeline.len(), warnings)
        {
            timeline.push(entry);
        }
    }
}

fn extract_xml_parameter(
    node: &XmlNode,
    default_scale: f64,
    parameters: &mut BTreeMap<String, f64>,
    warnings: &mut Vec<String>,
) {
    let Some(name) = find_attr_ci(&node.attrs, &["name", "id"]) else {
        return;
    };
    let trimmed_name = name.trim();
    if trimmed_name.is_empty() {
        return;
    }
    let Some(raw_val) = find_attr_ci(&node.attrs, &["value", "expression", "val"]) else {
        warnings.push(format!("parameter '{trimmed_name}' is missing a value"));
        return;
    };
    let explicit_unit_scale =
        find_attr_ci(&node.attrs, &["unit", "units"]).and_then(parse_unit_mm_scale);
    let scale = explicit_unit_scale.unwrap_or(default_scale);

    if let Some(v) = parse_quantity_mm(raw_val, scale, parameters, false) {
        parameters.insert(trimmed_name.to_string(), canon_f64(v));
    } else {
        warnings.push(format!(
            "parameter '{trimmed_name}' has non-numeric value '{raw_val}'"
        ));
    }
}

fn extract_xml_feature(
    node: &XmlNode,
    default_scale: f64,
    parameters: &BTreeMap<String, f64>,
    index: usize,
    warnings: &mut Vec<String>,
) -> Option<F3dFeatureEntry> {
    let raw_kind = find_attr_ci(&node.attrs, &["kind", "type"]).unwrap_or(node.name.as_str());
    let kind = parse_feature_kind(raw_kind);
    let name = find_attr_ci(&node.attrs, &["name", "id"])
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| format!("{raw_kind}_{}", index + 1));
    let suppressed = find_attr_ci(
        &node.attrs,
        &["suppressed", "is_suppressed", "issuppressed"],
    )
    .is_some_and(parse_bool_str);
    let feat_scale = find_attr_ci(&node.attrs, &["unit", "units"])
        .and_then(parse_unit_mm_scale)
        .unwrap_or(default_scale);

    let mut params = BTreeMap::new();
    for (k, v) in &node.attrs {
        let lk = k.to_ascii_lowercase();
        if matches!(
            lk.as_str(),
            "name"
                | "id"
                | "kind"
                | "type"
                | "suppressed"
                | "is_suppressed"
                | "issuppressed"
                | "unit"
                | "units"
        ) {
            continue;
        }
        let dimensionless = is_dimensionless_param_key(&lk);
        if let Some(num) = parse_quantity_mm(v, feat_scale, parameters, dimensionless) {
            params.insert(k.clone(), canon_f64(num));
        } else {
            warnings.push(format!(
                "feature '{name}' parameter '{k}' could not be evaluated from '{v}'"
            ));
        }
    }

    for child in &node.children {
        let lc = child.name.to_ascii_lowercase();
        if matches!(lc.as_str(), "param" | "parameter" | "arg")
            && let (Some(k), Some(v)) = (
                find_attr_ci(&child.attrs, &["name", "key"]),
                find_attr_ci(&child.attrs, &["value", "expression", "val"]),
            )
        {
            let child_scale = find_attr_ci(&child.attrs, &["unit", "units"])
                .and_then(parse_unit_mm_scale)
                .unwrap_or(feat_scale);
            let dimensionless = is_dimensionless_param_key(k);
            if let Some(num) = parse_quantity_mm(v, child_scale, parameters, dimensionless) {
                params.insert(k.trim().to_string(), canon_f64(num));
            } else {
                warnings.push(format!(
                    "feature '{name}' child parameter '{k}' could not be evaluated from '{v}'"
                ));
            }
        }
    }

    Some(F3dFeatureEntry {
        name,
        kind,
        params,
        suppressed,
    })
}

fn parse_design_json_value(
    json: &JsonValue,
    default_scale: f64,
    design_name: &mut String,
    design_unit_scale: &mut Option<f64>,
    parameters: &mut BTreeMap<String, f64>,
    timeline: &mut Vec<F3dFeatureEntry>,
    warnings: &mut Vec<String>,
) {
    let Some(obj) = json.as_object() else {
        return;
    };

    if design_name.is_empty() {
        for key in ["design_name", "designName", "name", "title"] {
            if let Some(s) = obj.get(key).and_then(JsonValue::as_str)
                && !s.trim().is_empty()
            {
                *design_name = s.trim().to_string();
                break;
            }
        }
    }

    let mut local_scale = default_scale;
    for key in ["units", "unit", "lengthUnit", "length_unit"] {
        if let Some(u) = obj.get(key).and_then(JsonValue::as_str) {
            if let Some(scale) = parse_unit_mm_scale(u) {
                local_scale = scale;
                if design_unit_scale.is_none() {
                    *design_unit_scale = Some(scale);
                }
            } else {
                warnings.push(format!("unrecognized JSON unit '{u}'"));
            }
            break;
        }
    }

    if let Some(params_val) = obj.get("parameters").or_else(|| obj.get("userParameters")) {
        match params_val {
            JsonValue::Object(map) => {
                for (k, v) in map {
                    if let Some(num) = parse_json_quantity_mm(v, local_scale, parameters, false) {
                        parameters.insert(k.clone(), canon_f64(num));
                    }
                }
            }
            JsonValue::Array(arr) => {
                for item in arr {
                    if let Some(pobj) = item.as_object()
                        && let Some(k) = pobj.get("name").and_then(JsonValue::as_str)
                        && let Some(v) = pobj.get("value").or_else(|| pobj.get("expression"))
                    {
                        let pscale = pobj
                            .get("unit")
                            .and_then(JsonValue::as_str)
                            .and_then(parse_unit_mm_scale)
                            .unwrap_or(local_scale);
                        if let Some(num) = parse_json_quantity_mm(v, pscale, parameters, false) {
                            parameters.insert(k.trim().to_string(), canon_f64(num));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if let Some(items) = obj
        .get("timeline")
        .or_else(|| obj.get("features"))
        .and_then(JsonValue::as_array)
    {
        for (idx, item) in items.iter().enumerate() {
            let Some(fobj) = item.as_object() else {
                continue;
            };
            let raw_kind = fobj
                .get("kind")
                .or_else(|| fobj.get("type"))
                .and_then(JsonValue::as_str)
                .unwrap_or("Unknown");
            let kind = parse_feature_kind(raw_kind);
            let name = fobj
                .get("name")
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|| format!("{raw_kind}_{}", idx + 1));
            let suppressed = fobj
                .get("suppressed")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let mut params = BTreeMap::new();
            if let Some(pmap) = fobj.get("params").and_then(JsonValue::as_object) {
                for (k, v) in pmap {
                    let dimensionless = is_dimensionless_param_key(k);
                    if let Some(num) =
                        parse_json_quantity_mm(v, local_scale, parameters, dimensionless)
                    {
                        params.insert(k.clone(), canon_f64(num));
                    }
                }
            }
            timeline.push(F3dFeatureEntry {
                name,
                kind,
                params,
                suppressed,
            });
        }
    }
}

fn parse_json_quantity_mm(
    val: &JsonValue,
    default_scale: f64,
    parameters: &BTreeMap<String, f64>,
    dimensionless: bool,
) -> Option<f64> {
    match val {
        JsonValue::Number(n) => {
            let v = n.as_f64()?;
            if !v.is_finite() {
                return None;
            }
            Some(if dimensionless { v } else { v * default_scale })
        }
        JsonValue::String(s) => parse_quantity_mm(s, default_scale, parameters, dimensionless),
        _ => None,
    }
}

fn parse_quantity_mm(
    raw: &str,
    default_scale: f64,
    parameters: &BTreeMap<String, f64>,
    dimensionless: bool,
) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(v) = trimmed.parse::<f64>()
        && v.is_finite()
    {
        return Some(if dimensionless { v } else { v * default_scale });
    }
    if let Some(&param_val) = parameters.get(trimmed) {
        return Some(param_val);
    }
    // Try "<number> <unit>" or "<number><unit>" suffix.
    let split_idx = trimmed
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(trimmed.len());
    if split_idx > 0 && split_idx < trimmed.len() {
        let num_part = trimmed[..split_idx].trim();
        let unit_part = trimmed[split_idx..].trim();
        if let Ok(v) = num_part.parse::<f64>()
            && v.is_finite()
        {
            if let Some(u_scale) = parse_unit_mm_scale(unit_part) {
                return Some(v * u_scale);
            }
            if matches!(unit_part.to_ascii_lowercase().as_str(), "deg" | "rad") {
                return Some(v);
            }
        }
    }
    None
}

fn parse_feature_kind(raw: &str) -> F3dFeatureKind {
    match raw.trim().to_ascii_lowercase().as_str() {
        "box" | "block" | "cuboid" => F3dFeatureKind::Box,
        "cylinder" | "cyl" => F3dFeatureKind::Cylinder,
        "sphere" => F3dFeatureKind::Sphere,
        "extrude" | "extrusion" | "pad" => F3dFeatureKind::Extrude,
        "revolve" | "revolution" => F3dFeatureKind::Revolve,
        "hole" | "bore" | "drill" => F3dFeatureKind::Hole,
        "fillet" | "round" => F3dFeatureKind::Fillet,
        "chamfer" | "bevel" => F3dFeatureKind::Chamfer,
        _ => F3dFeatureKind::Unknown(raw.trim().to_string()),
    }
}

fn parse_bool_str(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "true" | "1" | "yes"
    )
}

fn is_dimensionless_param_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "angle" | "angle_deg" | "count" | "instances" | "taper_deg"
    )
}

fn find_attr_ci<'a>(attrs: &'a BTreeMap<String, String>, candidates: &[&str]) -> Option<&'a str> {
    for &cand in candidates {
        if let Some(v) = attrs.get(cand) {
            return Some(v.as_str());
        }
    }
    for (k, v) in attrs {
        let lk = k.to_ascii_lowercase();
        if candidates.iter().any(|&c| lk == c) {
            return Some(v.as_str());
        }
    }
    None
}

fn first_param(params: &BTreeMap<String, f64>, keys: &[&str]) -> Option<f64> {
    for &key in keys {
        if let Some(&val) = params.get(key)
            && val.is_finite()
        {
            return Some(val);
        }
    }
    for (k, &val) in params {
        if !val.is_finite() {
            continue;
        }
        let lk = k.to_ascii_lowercase();
        if keys.iter().any(|&cand| lk == cand) {
            return Some(val);
        }
    }
    None
}

fn resolve_feature_dim(
    feature_params: &BTreeMap<String, f64>,
    doc_params: &BTreeMap<String, f64>,
    feature_keys: &[&str],
    doc_keys: &[&str],
) -> Option<f64> {
    first_param(feature_params, feature_keys).or_else(|| first_param(doc_params, doc_keys))
}

fn resolve_radius(
    feature_params: &BTreeMap<String, f64>,
    doc_params: &BTreeMap<String, f64>,
) -> Option<f64> {
    if let Some(r) = first_param(feature_params, &["radius", "r"]) {
        return Some(r);
    }
    if let Some(d) = first_param(feature_params, &["diameter", "dia", "d"]) {
        return Some(d * 0.5);
    }
    if let Some(r) = first_param(doc_params, &["radius"]) {
        return Some(r);
    }
    first_param(doc_params, &["diameter"]).map(|d| d * 0.5)
}

fn resolve_hole_radius(
    feature_params: &BTreeMap<String, f64>,
    doc_params: &BTreeMap<String, f64>,
) -> Option<f64> {
    if let Some(r) = first_param(feature_params, &["radius", "r"]) {
        return Some(r);
    }
    if let Some(d) = first_param(feature_params, &["diameter", "dia", "d"]) {
        return Some(d * 0.5);
    }
    if let Some(r) = first_param(doc_params, &["hole_radius"]) {
        return Some(r);
    }
    first_param(doc_params, &["hole_diameter"]).map(|d| d * 0.5)
}

fn feature_origin(params: &BTreeMap<String, f64>) -> [f64; 3] {
    [
        first_param(params, &["x", "origin_x", "cx"]).unwrap_or(0.0),
        first_param(params, &["y", "origin_y", "cy"]).unwrap_or(0.0),
        first_param(params, &["z", "origin_z", "cz"]).unwrap_or(0.0),
    ]
}

fn check_positive(val: f64, label: &str) -> Result<f64, IoError> {
    if !val.is_finite() || val <= 0.0 {
        return Err(IoError::InvalidInput(format!(
            "{label} must be finite and positive, got {val}"
        )));
    }
    Ok(val)
}

fn build_box_solid(
    width: f64,
    depth: f64,
    height: f64,
    origin: [f64; 3],
    feat_id: u64,
) -> Result<(BrepModel, SolidId), IoError> {
    let w = check_positive(width, "Box width")?;
    let d = check_positive(depth, "Box depth")?;
    let h = check_positive(height, "Box height")?;
    let outer = ProfileLoop2d::from_segments(vec![
        ProfileSegment2d::Line {
            start: [0.0, 0.0],
            end: [w, 0.0],
        },
        ProfileSegment2d::Line {
            start: [w, 0.0],
            end: [w, d],
        },
        ProfileSegment2d::Line {
            start: [w, d],
            end: [0.0, d],
        },
        ProfileSegment2d::Line {
            start: [0.0, d],
            end: [0.0, 0.0],
        },
    ])?;
    let profile = Profile2d::new(origin, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], outer, Vec::new())?
        .validate_and_normalize()?;
    let mut model = BrepModel::new();
    let (solid, _hist) = extrude_profile(
        &mut model,
        &profile,
        ExtrudeConfig::new(h, false, OriginFeature::new(feat_id, 0)),
    )?;
    Ok((model, solid))
}

fn build_cylinder_solid(
    radius: f64,
    height: f64,
    origin: [f64; 3],
    feat_id: u64,
) -> Result<(BrepModel, SolidId), IoError> {
    let r = check_positive(radius, "Cylinder radius")?;
    let h = check_positive(height, "Cylinder height")?;
    let outer = ProfileLoop2d::from_segments(vec![ProfileSegment2d::Circle {
        center: [0.0, 0.0],
        radius: r,
        ccw: true,
    }])?;
    let profile = Profile2d::new(origin, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], outer, Vec::new())?
        .validate_and_normalize()?;
    let mut model = BrepModel::new();
    let (solid, _hist) = extrude_profile(
        &mut model,
        &profile,
        ExtrudeConfig::new(h, false, OriginFeature::new(feat_id, 0)),
    )?;
    Ok((model, solid))
}

fn build_sphere_solid(radius: f64, center: [f64; 3]) -> Result<(BrepModel, SolidId), IoError> {
    let r = check_positive(radius, "Sphere radius")?;
    let (model, solid) = make_sphere(r)?;
    if center[0].abs() <= TRANSLATE_EPS
        && center[1].abs() <= TRANSLATE_EPS
        && center[2].abs() <= TRANSLATE_EPS
    {
        return Ok((model, solid));
    }
    let mut dst = BrepModel::new();
    let translated = copy_solid_into(&model, solid, &mut dst, Some(center))?;
    Ok((dst, translated))
}

fn model_vertex_bounds(model: &BrepModel) -> ([f64; 3], [f64; 3]) {
    let mut min_pt = [f64::INFINITY; 3];
    let mut max_pt = [f64::NEG_INFINITY; 3];
    for (_, v) in model.vertices.iter() {
        for i in 0..3 {
            if v.point[i] < min_pt[i] {
                min_pt[i] = v.point[i];
            }
            if v.point[i] > max_pt[i] {
                max_pt[i] = v.point[i];
            }
        }
    }
    if !min_pt[0].is_finite() {
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    } else {
        (min_pt, max_pt)
    }
}

fn try_overhang_coplanar_hole(
    base_model: &BrepModel,
    radius: f64,
    depth: f64,
    origin: [f64; 3],
    feat_id: u64,
) -> Result<Option<(BrepModel, SolidId)>, IoError> {
    let (bmin, bmax) = model_vertex_bounds(base_model);
    let overhang = (depth * 1e-3).clamp(1e-3, 1.0);
    let ext_start = if (origin[2] - bmin[2]).abs() <= 1e-5 {
        overhang
    } else {
        0.0
    };
    let ext_end = if ((origin[2] + depth) - bmax[2]).abs() <= 1e-5 {
        overhang
    } else {
        0.0
    };
    if ext_start == 0.0 && ext_end == 0.0 {
        return Ok(None);
    }
    let shifted = [origin[0], origin[1], origin[2] - ext_start];
    let pair = build_cylinder_solid(radius, depth + ext_start + ext_end, shifted, feat_id)?;
    Ok(Some(pair))
}

fn first_solid(model: &BrepModel, label: &str) -> Result<SolidId, IoError> {
    model
        .solids
        .iter()
        .next()
        .map(|(id, _)| id)
        .ok_or_else(|| IoError::InvalidInput(format!("feature '{label}' produced an empty solid")))
}

fn translate_point(p: [f64; 3], delta: [f64; 3]) -> [f64; 3] {
    [
        canon_f64(p[0] + delta[0]),
        canon_f64(p[1] + delta[1]),
        canon_f64(p[2] + delta[2]),
    ]
}

fn translate_curve(curve: &Curve, delta: [f64; 3]) -> Result<Curve, IoError> {
    match curve {
        Curve::Line { origin, dir } => Ok(Curve::line(translate_point(*origin, delta), *dir)?),
        Curve::Circle {
            center,
            axis,
            ref_dir,
            radius,
        } => Ok(Curve::circle(
            translate_point(*center, delta),
            *axis,
            Some(*ref_dir),
            *radius,
        )?),
        Curve::Ellipse {
            center,
            axis,
            major_dir,
            major_radius,
            minor_radius,
        } => Ok(Curve::ellipse(
            translate_point(*center, delta),
            *axis,
            *major_dir,
            *major_radius,
            *minor_radius,
        )?),
        Curve::Nurbs(nc) => {
            let mut pts = Vec::with_capacity(nc.control_points().len());
            for &[wx, wy, wz, w] in nc.control_points() {
                let p = translate_point([wx / w, wy / w, wz / w], delta);
                pts.push([p[0] * w, p[1] * w, p[2] * w, w]);
            }
            Ok(Curve::Nurbs(NurbsCurve::new(
                nc.degree(),
                nc.knots().to_vec(),
                pts,
            )?))
        }
    }
}

fn translate_surface(surface: &Surface, delta: [f64; 3]) -> Result<Surface, IoError> {
    match surface {
        Surface::Plane {
            origin,
            normal,
            u_axis,
            ..
        } => Ok(Surface::plane_with_u(
            translate_point(*origin, delta),
            *normal,
            *u_axis,
        )?),
        Surface::Cylinder {
            origin,
            axis,
            ref_dir,
            radius,
        } => Ok(Surface::cylinder(
            translate_point(*origin, delta),
            *axis,
            Some(*ref_dir),
            *radius,
        )?),
        Surface::Cone {
            apex,
            axis,
            ref_dir,
            half_angle,
        } => Ok(Surface::cone(
            translate_point(*apex, delta),
            *axis,
            Some(*ref_dir),
            *half_angle,
        )?),
        Surface::Sphere {
            center,
            axis,
            ref_dir,
            radius,
        } => Ok(Surface::sphere(
            translate_point(*center, delta),
            *axis,
            Some(*ref_dir),
            *radius,
        )?),
        Surface::Torus {
            center,
            axis,
            ref_dir,
            major_radius,
            minor_radius,
        } => Ok(Surface::torus(
            translate_point(*center, delta),
            *axis,
            Some(*ref_dir),
            *major_radius,
            *minor_radius,
        )?),
        Surface::Nurbs(ns) => {
            let mut pts = Vec::with_capacity(ns.control_points().len());
            for &[wx, wy, wz, w] in ns.control_points() {
                let p = translate_point([wx / w, wy / w, wz / w], delta);
                pts.push([p[0] * w, p[1] * w, p[2] * w, w]);
            }
            Ok(Surface::Nurbs(NurbsSurface::new(
                ns.degree_u(),
                ns.degree_v(),
                ns.knots_u().to_vec(),
                ns.knots_v().to_vec(),
                ns.num_u(),
                ns.num_v(),
                pts,
            )?))
        }
    }
}

fn copy_solid_into(
    src: &BrepModel,
    src_solid_id: SolidId,
    dst: &mut BrepModel,
    translation: Option<[f64; 3]>,
) -> Result<SolidId, IoError> {
    let src_solid = src
        .solids
        .get(src_solid_id)
        .ok_or_else(|| IoError::InvalidInput(format!("missing source solid {src_solid_id:?}")))?;
    let (dst_solid_id, dst_outer_shell) = dst.create_solid_shell();

    let mut shell_pairs = Vec::with_capacity(1 + src_solid.inner_shells.len());
    shell_pairs.push((src_solid.outer_shell, dst_outer_shell));
    for &src_inner in &src_solid.inner_shells {
        let dst_inner = dst.add_void_shell(dst_solid_id)?;
        shell_pairs.push((src_inner, dst_inner));
    }

    let mut v_map = BTreeMap::new();
    let mut e_map = BTreeMap::new();

    for (src_shell_id, dst_shell_id) in shell_pairs {
        let src_shell = src.shells.get(src_shell_id).ok_or_else(|| {
            IoError::InvalidInput(format!("missing source shell {src_shell_id:?}"))
        })?;
        for &src_face_id in &src_shell.faces {
            let src_face = src.faces.get(src_face_id).ok_or_else(|| {
                IoError::InvalidInput(format!("missing source face {src_face_id:?}"))
            })?;
            let outer_edges = map_loop_edges(
                src,
                src_face.outer_loop,
                dst,
                &mut v_map,
                &mut e_map,
                translation,
            )?;
            let mut inner_loops = Vec::with_capacity(src_face.inner_loops.len());
            for &inner_loop in &src_face.inner_loops {
                inner_loops.push(map_loop_edges(
                    src,
                    inner_loop,
                    dst,
                    &mut v_map,
                    &mut e_map,
                    translation,
                )?);
            }
            let surf = match translation {
                Some(delta) => translate_surface(&src_face.surface, delta)?,
                None => src_face.surface.clone(),
            };
            let _ = dst.add_face_with_loops(
                dst_shell_id,
                surf,
                src_face.sense,
                &outer_edges,
                &inner_loops,
            )?;
        }
    }

    Ok(dst_solid_id)
}

fn map_loop_edges(
    src: &BrepModel,
    loop_id: cadr::brep::LoopId,
    dst: &mut BrepModel,
    v_map: &mut BTreeMap<cadr::brep::VertexId, cadr::brep::VertexId>,
    e_map: &mut BTreeMap<cadr::brep::EdgeId, cadr::brep::EdgeId>,
    translation: Option<[f64; 3]>,
) -> Result<Vec<(cadr::brep::EdgeId, bool, Option<cadr::brep::Curve2d>)>, IoError> {
    let coedges = src.loop_coedges(loop_id)?;
    let mut mapped = Vec::with_capacity(coedges.len());
    for ce_id in coedges {
        let ce = src
            .coedges
            .get(ce_id)
            .ok_or_else(|| IoError::InvalidInput(format!("missing source coedge {ce_id:?}")))?;
        let dst_edge_id = if let Some(&existing) = e_map.get(&ce.edge) {
            existing
        } else {
            let src_edge = src.edges.get(ce.edge).ok_or_else(|| {
                IoError::InvalidInput(format!("missing source edge {:?}", ce.edge))
            })?;
            let dst_start = map_vertex(src, src_edge.start, dst, v_map, translation)?;
            let dst_end = map_vertex(src, src_edge.end, dst, v_map, translation)?;
            let curve = match translation {
                Some(delta) => translate_curve(&src_edge.curve, delta)?,
                None => src_edge.curve.clone(),
            };
            let new_e = dst.add_edge(dst_start, dst_end, curve, src_edge.t_range);
            e_map.insert(ce.edge, new_e);
            new_e
        };
        mapped.push((dst_edge_id, ce.sense, ce.pcurve.clone()));
    }
    Ok(mapped)
}

fn map_vertex(
    src: &BrepModel,
    v_id: cadr::brep::VertexId,
    dst: &mut BrepModel,
    v_map: &mut BTreeMap<cadr::brep::VertexId, cadr::brep::VertexId>,
    translation: Option<[f64; 3]>,
) -> Result<cadr::brep::VertexId, IoError> {
    if let Some(&existing) = v_map.get(&v_id) {
        return Ok(existing);
    }
    let src_v = src
        .vertices
        .get(v_id)
        .ok_or_else(|| IoError::InvalidInput(format!("missing source vertex {v_id:?}")))?;
    let pt = match translation {
        Some(delta) => translate_point(src_v.point, delta),
        None => src_v.point,
    };
    let new_v = dst.add_vertex(pt)?;
    v_map.insert(v_id, new_v);
    Ok(new_v)
}

fn unique_param_name(raw: &str, used: &mut BTreeSet<String>) -> String {
    let mut base = String::with_capacity(raw.len().max(1));
    for (idx, ch) in raw.trim().chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if idx == 0 && ch.is_ascii_digit() {
                base.push('_');
            }
            base.push(ch);
        } else {
            base.push('_');
        }
    }
    if base.is_empty() || !is_valid_param_name(&base) {
        base = format!("p_{base}");
    }
    if !is_valid_param_name(&base) {
        base = "param_value".to_string();
    }
    if used.insert(base.clone()) {
        return base;
    }
    let mut suffix = 2usize;
    loop {
        let cand = format!("{base}_{suffix}");
        if used.insert(cand.clone()) {
            return cand;
        }
        suffix += 1;
    }
}

fn quote_cst_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

const fn cst_kind_keyword(kind: &F3dFeatureKind) -> &'static str {
    match kind {
        F3dFeatureKind::Box => "box",
        F3dFeatureKind::Cylinder => "cylinder",
        F3dFeatureKind::Sphere => "sphere",
        F3dFeatureKind::Extrude => "extrude",
        F3dFeatureKind::Revolve => "revolve",
        F3dFeatureKind::Hole => "hole",
        F3dFeatureKind::Fillet => "fillet",
        F3dFeatureKind::Chamfer => "chamfer",
        F3dFeatureKind::Unknown(_) => "unknown",
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use calibr_model::CstDocument;
    use calibr_step::{StepExportConfig, export_solid_step};

    use super::*;
    use crate::threemf::write_zip_entries;

    #[test]
    fn f3d_and_f3z_import_extracts_parameters_timeline_cst_and_brep()
    -> Result<(), Box<dyn std::error::Error>> {
        let manifest_dat = "DesignName=MountingPlate\nUnits=mm\nVersion=1.0\n";
        let design_xml = r#"<?xml version="1.0" encoding="utf-8"?>
<Design name="MountingPlate" units="mm">
  <Parameters>
    <Parameter name="width" value="60" unit="mm"/>
    <Parameter name="depth" value="40" unit="mm"/>
    <Parameter name="height" value="15" unit="mm"/>
  </Parameters>
  <Timeline>
    <Feature name="BaseBlock" kind="Box" width="width" depth="depth" height="height"/>
    <Feature name="CenterHole" kind="Hole" diameter="10" depth="height" x="30" y="20" z="0"/>
  </Timeline>
</Design>
"#;

        let mut f3d_entries = BTreeMap::new();
        f3d_entries.insert("Manifest.dat".to_string(), manifest_dat.as_bytes().to_vec());
        f3d_entries.insert("Design.xml".to_string(), design_xml.as_bytes().to_vec());
        let f3d_bytes = write_zip_entries(&f3d_entries, true)?;

        let expected_vol = (60.0 * 40.0 - PI * 25.0) * 15.0;

        // 1. Direct .f3d import
        let doc = import_f3d_bytes(&f3d_bytes)?;
        assert_eq!(doc.design_name, "MountingPlate");
        assert!((doc.unit_mm_scale - 1.0).abs() < 1e-12);
        assert_eq!(doc.parameters.get("width"), Some(&60.0));
        assert_eq!(doc.parameters.get("depth"), Some(&40.0));
        assert_eq!(doc.parameters.get("height"), Some(&15.0));
        assert_eq!(doc.timeline.len(), 2);
        assert_eq!(doc.timeline[0].kind, F3dFeatureKind::Box);
        assert_eq!(doc.timeline[1].kind, F3dFeatureKind::Hole);
        assert!(doc.warnings.is_empty());

        let cst_text = doc.to_calibr_cst();
        let parsed_cst = CstDocument::parse(&cst_text)?;
        assert_eq!(parsed_cst.params().len(), 3);
        assert_eq!(parsed_cst.features().len(), 2);

        let (brep, solids) = f3d_to_brep(&doc, Some(&f3d_bytes))?;
        assert_eq!(solids.len(), 1);
        let report = brep.check_manifold_and_euler(solids[0])?;
        let rel_err = (report.volume - expected_vol).abs() / expected_vol;
        assert!(
            rel_err < 0.01,
            "expected .f3d volume {expected_vol:.3}, got {:.3} (rel_err = {rel_err:.6})",
            report.volume
        );

        // 2. Nested .f3z assembly archive wrapping the .f3d file
        let mut f3z_entries = BTreeMap::new();
        f3z_entries.insert(
            "Manifest.dat".to_string(),
            b"DesignName=PlateAssembly\nUnits=mm\n".to_vec(),
        );
        f3z_entries.insert("SubParts/MountingPlate.f3d".to_string(), f3d_bytes);
        let f3z_bytes = write_zip_entries(&f3z_entries, true)?;

        let f3z_doc = import_f3d_bytes(&f3z_bytes)?;
        assert_eq!(f3z_doc.design_name, "PlateAssembly");
        assert_eq!(f3z_doc.parameters.get("width"), Some(&60.0));
        assert_eq!(f3z_doc.parameters.get("depth"), Some(&40.0));
        assert_eq!(f3z_doc.parameters.get("height"), Some(&15.0));
        assert_eq!(f3z_doc.timeline.len(), 2);
        assert!(f3z_doc.warnings.is_empty());

        let f3z_cst = CstDocument::parse(&f3z_doc.to_calibr_cst())?;
        assert_eq!(f3z_cst.params().len(), 3);
        assert_eq!(f3z_cst.features().len(), 2);

        let (f3z_brep, f3z_solids) = f3d_to_brep(&f3z_doc, Some(&f3z_bytes))?;
        assert_eq!(f3z_solids.len(), 1);
        let f3z_report = f3z_brep.check_manifold_and_euler(f3z_solids[0])?;
        let f3z_rel_err = (f3z_report.volume - expected_vol).abs() / expected_vol;
        assert!(
            f3z_rel_err < 0.01,
            "expected .f3z volume {expected_vol:.3}, got {:.3} (rel_err = {f3z_rel_err:.6})",
            f3z_report.volume
        );

        Ok(())
    }

    #[test]
    fn f3d_import_uses_embedded_step_geometry_when_present()
    -> Result<(), Box<dyn std::error::Error>> {
        let (box_model, box_solid) = build_box_solid(25.0, 20.0, 10.0, [0.0, 0.0, 0.0], 1)?;
        let step_text = export_solid_step(&box_model, box_solid, &StepExportConfig::default())?;

        let mut entries = BTreeMap::new();
        entries.insert(
            "Manifest.dat".to_string(),
            b"DesignName=StepBlock\nUnits=mm\n".to_vec(),
        );
        entries.insert("Brep/body.step".to_string(), step_text.into_bytes());
        let f3d_bytes = write_zip_entries(&entries, true)?;

        let doc = import_f3d_bytes(&f3d_bytes)?;
        assert_eq!(doc.design_name, "StepBlock");
        assert_eq!(doc.embedded_step_files, vec!["Brep/body.step".to_string()]);

        let (brep, solids) = f3d_to_brep(&doc, Some(&f3d_bytes))?;
        assert_eq!(solids.len(), 1);
        let report = brep.check_manifold_and_euler(solids[0])?;
        let expected_vol = 25.0 * 20.0 * 10.0;
        let rel_err = (report.volume - expected_vol).abs() / expected_vol;
        assert!(
            rel_err < 0.01,
            "expected STEP volume {expected_vol:.3}, got {:.3}",
            report.volume
        );
        Ok(())
    }

    #[test]
    fn f3d_json_metadata_scales_units_and_respects_suppressed_features()
    -> Result<(), Box<dyn std::error::Error>> {
        let design_json = r#"{
            "design_name": "JsonCylinder",
            "units": "cm",
            "parameters": { "radius": 1.0, "height": 2.0 },
            "timeline": [
                { "name": "Pin", "kind": "Cylinder", "suppressed": false, "params": { "radius": 1.0, "height": 2.0 } },
                { "name": "DisabledHole", "kind": "Hole", "suppressed": true, "params": { "diameter": 0.5, "depth": 2.0 } }
            ]
        }"#;
        let mut entries = BTreeMap::new();
        entries.insert("Design.json".to_string(), design_json.as_bytes().to_vec());
        let f3d_bytes = write_zip_entries(&entries, true)?;

        let doc = import_f3d_bytes(&f3d_bytes)?;
        assert_eq!(doc.design_name, "JsonCylinder");
        assert!((doc.unit_mm_scale - 10.0).abs() < 1e-12);
        assert_eq!(doc.parameters.get("radius"), Some(&10.0));
        assert_eq!(doc.parameters.get("height"), Some(&20.0));
        assert_eq!(doc.timeline.len(), 2);
        assert!(doc.timeline[1].suppressed);

        let parsed_cst = CstDocument::parse(&doc.to_calibr_cst())?;
        assert_eq!(parsed_cst.features().len(), 2);
        assert!(parsed_cst.features()[1].suppressed);

        let (brep, solids) = f3d_to_brep(&doc, None)?;
        assert_eq!(solids.len(), 1);
        let report = brep.check_manifold_and_euler(solids[0])?;
        let expected_vol = PI * 100.0 * 20.0;
        let rel_err = (report.volume - expected_vol).abs() / expected_vol;
        assert!(
            rel_err < 0.01,
            "expected cylinder volume {expected_vol:.3}, got {:.3}",
            report.volume
        );
        Ok(())
    }
}
