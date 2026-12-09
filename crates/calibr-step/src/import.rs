//! ISO 10303-21 AP214/AP242 STEP B-Rep and assembly importer.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use cadr::brep::{BrepModel, Curve, Curve2d, EdgeId, FaceId, ShellId, SolidId, Surface, VertexId};
use cadr::nurbs::{NurbsCurve, NurbsCurve2d, NurbsSurface};

use crate::error::StepError;
use crate::heal::heal_imported_faces;
use crate::math::{cross3, norm3, scale3, sub3};
use crate::model::{
    StepAssemblyNode, StepBody, StepBodyKind, StepDocument, StepImportConfig, StepImportReport,
    StepLengthUnit, StepOpaqueMetadata, StepPlacement, StepPmiAnnotation, StepPmiKind, StepRgb,
};
use crate::nurbs_norm::{
    StepKnotSpec, StepNurbsCurveSpec, StepNurbsSurfaceSpec, normalize_step_nurbs_curve,
    normalize_step_nurbs_surface,
};
use crate::p21::{P21Entity, P21File, P21Value, parse_p21};

/// Imports an ISO 10303-21 STEP AP214/AP242 string into a [`StepDocument`].
///
/// Decodes units, placements, analytic/NURBS curves and surfaces, B-Rep topology, RGB colors,
/// and assembly hierarchies with cycle detection, then runs tolerant vendor healing according to
/// `cfg`. Open or partially-repaired vendor shells are preserved as [`StepBodyKind::OpenSurface`]
/// with diagnostic warnings instead of failing.
pub fn import_step(input: &str, cfg: &StepImportConfig) -> Result<StepDocument, StepError> {
    let p21 = parse_p21(input)?;
    let protocol = p21.header.detect_protocol();

    let mut ctx = Importer::new(&p21, cfg)?;
    ctx.decode_all()?;

    Ok(StepDocument {
        protocol,
        source_unit: ctx.source_unit,
        model: ctx.model,
        bodies: ctx.bodies,
        assembly: ctx.assembly,
        pmi_annotations: ctx.pmi_annotations,
        opaque_metadata: ctx.opaque_metadata,
        report: ctx.report,
    })
}

type BoundCoedge = (EdgeId, bool, Option<Curve2d>);
type DecodedBound = (bool, Vec<BoundCoedge>);

#[derive(Debug, Clone)]
struct DecodedCurve {
    curve: Curve,
    pcurves: Vec<(u64, Curve2d)>,
}

#[derive(Debug, Clone)]
struct DecodedEdge {
    edge_id: EdgeId,
    same_sense: bool,
    pcurves: Vec<(u64, Curve2d)>,
}

struct BodySpec {
    name: String,
    step_id: u64,
    is_solid: bool,
    outer_shell: Option<u64>,
    void_shells: Vec<u64>,
    extra_shells: Vec<u64>,
    loose_faces: Vec<u64>,
}

struct StyleMaps {
    item_colors: BTreeMap<u64, StepRgb>,
}

struct Importer<'a> {
    p21: &'a P21File,
    cfg: &'a StepImportConfig,
    source_unit: StepLengthUnit,
    unit_scale: f64,
    angle_scale: f64,
    model: BrepModel,
    visited: BTreeSet<u64>,
    point_cache: BTreeMap<u64, [f64; 3]>,
    dir_cache: BTreeMap<u64, [f64; 3]>,
    placement_cache: BTreeMap<u64, StepPlacement>,
    vertex_cache: BTreeMap<u64, VertexId>,
    curve_cache: BTreeMap<u64, DecodedCurve>,
    surface_cache: BTreeMap<u64, Surface>,
    edge_cache: BTreeMap<u64, DecodedEdge>,
    bodies: Vec<StepBody>,
    assembly: Vec<StepAssemblyNode>,
    pmi_annotations: Vec<StepPmiAnnotation>,
    opaque_metadata: Vec<StepOpaqueMetadata>,
    step_face_to_index: BTreeMap<u64, usize>,
    report: StepImportReport,
}

impl<'a> Importer<'a> {
    fn new(p21: &'a P21File, cfg: &'a StepImportConfig) -> Result<Self, StepError> {
        let mut importer = Self {
            p21,
            cfg,
            source_unit: StepLengthUnit::Millimetre,
            unit_scale: cfg.target_unit.from_mm_scale(),
            angle_scale: 1.0,
            model: BrepModel::new(),
            visited: BTreeSet::new(),
            point_cache: BTreeMap::new(),
            dir_cache: BTreeMap::new(),
            placement_cache: BTreeMap::new(),
            vertex_cache: BTreeMap::new(),
            curve_cache: BTreeMap::new(),
            surface_cache: BTreeMap::new(),
            edge_cache: BTreeMap::new(),
            bodies: Vec::new(),
            assembly: Vec::new(),
            pmi_annotations: Vec::new(),
            opaque_metadata: Vec::new(),
            step_face_to_index: BTreeMap::new(),
            report: StepImportReport {
                entity_count: p21.entities.len(),
                ..StepImportReport::default()
            },
        };
        importer.extract_units()?;
        Ok(importer)
    }

    fn entity(&self, id: u64) -> Result<&'a P21Entity, StepError> {
        self.p21
            .entities
            .get(&id)
            .ok_or_else(|| StepError::InvalidEntity {
                id,
                message: format!("dangling entity reference #{id}"),
            })
    }

    fn with_cycle_guard<T>(
        &mut self,
        id: u64,
        f: impl FnOnce(&mut Self) -> Result<T, StepError>,
    ) -> Result<T, StepError> {
        if !self.visited.insert(id) {
            return Err(StepError::CyclicReference(id));
        }
        let res = f(self);
        self.visited.remove(&id);
        res
    }

    fn extract_units(&mut self) -> Result<(), StepError> {
        let mut candidate_unit_ids: Vec<u64> = Vec::new();
        for ent in self.p21.entities.values() {
            if let Some(rec) = ent.find_record("GLOBAL_UNIT_ASSIGNED_CONTEXT")
                && let Some(list) = rec.args.first().and_then(P21Value::as_list)
            {
                for item in list {
                    if let Some(uid) = item.as_entity_ref() {
                        candidate_unit_ids.push(uid);
                    }
                }
            }
        }
        if candidate_unit_ids.is_empty() {
            let mut conv_ids = Vec::new();
            let mut si_ids = Vec::new();
            for (&id, ent) in &self.p21.entities {
                if ent.find_record("LENGTH_UNIT").is_some()
                    || ent.find_record("PLANE_ANGLE_UNIT").is_some()
                {
                    if ent.find_record("CONVERSION_BASED_UNIT").is_some() {
                        conv_ids.push(id);
                    } else {
                        si_ids.push(id);
                    }
                }
            }
            candidate_unit_ids.extend(conv_ids);
            candidate_unit_ids.extend(si_ids);
        }

        let mut found_length = false;
        let mut found_angle = false;
        for uid in candidate_unit_ids {
            let Ok(ent) = self.entity(uid) else {
                continue;
            };
            if !found_length && ent.find_record("LENGTH_UNIT").is_some() {
                let (to_mm, unit_kind) = self.decode_length_unit_to_mm(uid)?;
                self.source_unit = unit_kind;
                self.unit_scale = if unit_kind == self.cfg.target_unit
                    && (to_mm - unit_kind.scale_to_mm()).abs() <= 1e-12
                {
                    1.0
                } else {
                    to_mm * self.cfg.target_unit.from_mm_scale()
                };
                found_length = true;
            }
            if !found_angle && ent.find_record("PLANE_ANGLE_UNIT").is_some() {
                self.angle_scale = self.decode_angle_unit_to_rad(uid)?;
                found_angle = true;
            }
        }

        if !found_length {
            self.report.warnings.push(
                "no STEP LENGTH_UNIT found in representation context; assuming millimetres"
                    .to_string(),
            );
            self.source_unit = StepLengthUnit::Millimetre;
            self.unit_scale = StepLengthUnit::Millimetre.conversion_factor(self.cfg.target_unit);
        }
        Ok(())
    }

    fn decode_length_unit_to_mm(&mut self, id: u64) -> Result<(f64, StepLengthUnit), StepError> {
        self.with_cycle_guard(id, |this| {
            let ent = this.entity(id)?;
            if let Some(conv) = ent.find_record("CONVERSION_BASED_UNIT") {
                let name = conv
                    .args
                    .first()
                    .and_then(P21Value::as_string)
                    .unwrap_or("");
                let mwu_id = conv
                    .args
                    .get(1)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "CONVERSION_BASED_UNIT missing conversion_factor ref".to_string(),
                    })?;
                let (val, base_id) = this.decode_measure_with_unit(mwu_id)?;
                let (base_mm, _) = this.decode_length_unit_to_mm(base_id)?;
                let total_mm = val * base_mm;
                let kind = if name.eq_ignore_ascii_case("INCH") || (total_mm - 25.4).abs() <= 1e-6 {
                    StepLengthUnit::Inch
                } else if (total_mm - 1000.0).abs() <= 1e-6 {
                    StepLengthUnit::Metre
                } else {
                    StepLengthUnit::Millimetre
                };
                return Ok((total_mm, kind));
            }
            if let Some(si) = ent.find_record("SI_UNIT") {
                let prefix_mul = si
                    .args
                    .first()
                    .and_then(P21Value::as_enum)
                    .map_or(1.0, si_prefix_factor);
                let unit_name = si
                    .args
                    .get(1)
                    .and_then(P21Value::as_enum)
                    .unwrap_or("METRE");
                if unit_name != "METRE" {
                    return Err(StepError::Unsupported(format!(
                        "unsupported SI length unit '{unit_name}'"
                    )));
                }
                let to_mm = prefix_mul * 1000.0;
                let kind = if (to_mm - 1000.0).abs() <= 1e-9 {
                    StepLengthUnit::Metre
                } else {
                    StepLengthUnit::Millimetre
                };
                return Ok((to_mm, kind));
            }
            Err(StepError::InvalidEntity {
                id,
                message: "length unit is neither SI_UNIT nor CONVERSION_BASED_UNIT".to_string(),
            })
        })
    }

    fn decode_angle_unit_to_rad(&mut self, id: u64) -> Result<f64, StepError> {
        self.with_cycle_guard(id, |this| {
            let ent = this.entity(id)?;
            if let Some(conv) = ent.find_record("CONVERSION_BASED_UNIT") {
                let mwu_id = conv
                    .args
                    .get(1)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "angle CONVERSION_BASED_UNIT missing factor ref".to_string(),
                    })?;
                let (val, base_id) = this.decode_measure_with_unit(mwu_id)?;
                let base_rad = this.decode_angle_unit_to_rad(base_id)?;
                return Ok(val * base_rad);
            }
            if let Some(si) = ent.find_record("SI_UNIT") {
                let prefix_mul = si
                    .args
                    .first()
                    .and_then(P21Value::as_enum)
                    .map_or(1.0, si_prefix_factor);
                let unit_name = si
                    .args
                    .get(1)
                    .and_then(P21Value::as_enum)
                    .unwrap_or("RADIAN");
                return match unit_name {
                    "RADIAN" => Ok(prefix_mul),
                    "DEGREE" => Ok(prefix_mul * (PI / 180.0)),
                    other => Err(StepError::Unsupported(format!(
                        "unsupported plane angle unit '{other}'"
                    ))),
                };
            }
            Ok(1.0)
        })
    }

    fn decode_measure_with_unit(&self, id: u64) -> Result<(f64, u64), StepError> {
        let ent = self.entity(id)?;
        let rec = ent
            .find_record("LENGTH_MEASURE_WITH_UNIT")
            .or_else(|| ent.find_record("PLANE_ANGLE_MEASURE_WITH_UNIT"))
            .or_else(|| ent.find_record("MEASURE_WITH_UNIT"))
            .ok_or_else(|| StepError::InvalidEntity {
                id,
                message: "expected MEASURE_WITH_UNIT".to_string(),
            })?;
        let val = rec
            .args
            .first()
            .and_then(P21Value::as_real)
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or_else(|| StepError::InvalidEntity {
                id,
                message: "invalid conversion factor value in MEASURE_WITH_UNIT".to_string(),
            })?;
        let unit_id = rec
            .args
            .get(1)
            .and_then(P21Value::as_entity_ref)
            .ok_or_else(|| StepError::InvalidEntity {
                id,
                message: "missing unit_component ref in MEASURE_WITH_UNIT".to_string(),
            })?;
        Ok((val, unit_id))
    }

    fn decode_all(&mut self) -> Result<(), StepError> {
        let styles = self.collect_styles()?;
        let body_specs = self.collect_body_specs()?;

        let mut step_body_to_indices: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for spec in body_specs {
            let start_idx = self.bodies.len();
            self.import_single_body_spec(&spec, &styles)?;
            let end_idx = self.bodies.len();
            if end_idx > start_idx {
                let indices: Vec<usize> = (start_idx..end_idx).collect();
                step_body_to_indices.insert(spec.step_id, indices.clone());
                if let Some(outer_sh) = spec.outer_shell {
                    step_body_to_indices.insert(outer_sh, indices.clone());
                }
                for sh in spec.extra_shells {
                    step_body_to_indices.insert(sh, indices.clone());
                }
            }
        }

        self.decode_assemblies(&step_body_to_indices)?;
        self.decode_pmi_annotations();
        self.decode_opaque_metadata();
        Ok(())
    }

    fn collect_styles(&self) -> Result<StyleMaps, StepError> {
        let mut item_colors: BTreeMap<u64, StepRgb> = BTreeMap::new();
        for (&id, ent) in &self.p21.entities {
            let Some(styled) = ent.find_record("STYLED_ITEM") else {
                continue;
            };
            let Some(target_id) = styled.args.get(2).and_then(P21Value::as_entity_ref) else {
                continue;
            };
            let Some(style_list) = styled.args.get(1).and_then(P21Value::as_list) else {
                continue;
            };
            for st_val in style_list {
                if let Some(st_id) = st_val.as_entity_ref() {
                    let mut seen = BTreeSet::new();
                    seen.insert(id);
                    if let Some(rgb) = self.resolve_style_rgb(st_id, &mut seen)? {
                        item_colors.insert(target_id, rgb);
                        break;
                    }
                }
            }
        }
        Ok(StyleMaps { item_colors })
    }

    fn resolve_style_rgb(
        &self,
        id: u64,
        seen: &mut BTreeSet<u64>,
    ) -> Result<Option<StepRgb>, StepError> {
        if !seen.insert(id) {
            return Err(StepError::CyclicReference(id));
        }
        let Ok(ent) = self.entity(id) else {
            seen.remove(&id);
            return Ok(None);
        };
        let res = if let Some(rgb_rec) = ent.find_record("COLOUR_RGB") {
            let r = rgb_rec
                .args
                .get(1)
                .and_then(P21Value::as_real)
                .unwrap_or(0.0);
            let g = rgb_rec
                .args
                .get(2)
                .and_then(P21Value::as_real)
                .unwrap_or(0.0);
            let b = rgb_rec
                .args
                .get(3)
                .and_then(P21Value::as_real)
                .unwrap_or(0.0);
            if r.is_finite() && g.is_finite() && b.is_finite() {
                Ok(Some(StepRgb::new(r, g, b)))
            } else {
                Ok(None)
            }
        } else if let Some(pre) = ent.find_record("DRAUGHTING_PRE_DEFINED_COLOUR") {
            let name = pre.args.first().and_then(P21Value::as_string).unwrap_or("");
            Ok(predefined_color_rgb(name))
        } else {
            let mut next_ids = Vec::new();
            for rec in ent.records() {
                for arg in &rec.args {
                    collect_entity_refs(arg, &mut next_ids);
                }
            }
            let mut found = None;
            for next_id in next_ids {
                if let Some(rgb) = self.resolve_style_rgb(next_id, seen)? {
                    found = Some(rgb);
                    break;
                }
            }
            Ok(found)
        };
        seen.remove(&id);
        res
    }

    fn collect_body_specs(&self) -> Result<Vec<BodySpec>, StepError> {
        let rep_names = self.collect_product_names();
        let mut specs: Vec<BodySpec> = Vec::new();
        let mut owned_shells: BTreeSet<u64> = BTreeSet::new();

        for (&id, ent) in &self.p21.entities {
            if let Some(voids_rec) = ent.find_record("BREP_WITH_VOIDS") {
                let (name, outer_id, void_ids) =
                    if let Some(msb_rec) = ent.find_record("MANIFOLD_SOLID_BREP") {
                        let n = ent
                            .find_record("REPRESENTATION_ITEM")
                            .and_then(|r| r.args.first())
                            .and_then(P21Value::as_string)
                            .or_else(|| msb_rec.args.first().and_then(P21Value::as_string))
                            .unwrap_or("");
                        let outer = msb_rec
                            .args
                            .last()
                            .and_then(P21Value::as_entity_ref)
                            .ok_or_else(|| StepError::InvalidEntity {
                                id,
                                message: "complex BREP_WITH_VOIDS missing outer shell".to_string(),
                            })?;
                        let voids = extract_ref_list(voids_rec.args.last());
                        (n.to_string(), outer, voids)
                    } else {
                        let n = voids_rec
                            .args
                            .first()
                            .and_then(P21Value::as_string)
                            .unwrap_or("");
                        let outer = voids_rec
                            .args
                            .get(1)
                            .and_then(P21Value::as_entity_ref)
                            .ok_or_else(|| StepError::InvalidEntity {
                                id,
                                message: "BREP_WITH_VOIDS missing outer shell".to_string(),
                            })?;
                        let voids = extract_ref_list(voids_rec.args.get(2));
                        (n.to_string(), outer, voids)
                    };
                owned_shells.insert(outer_id);
                for &vid in &void_ids {
                    owned_shells.insert(vid);
                }
                let final_name = resolve_body_name(&name, id, &rep_names);
                specs.push(BodySpec {
                    name: final_name,
                    step_id: id,
                    is_solid: true,
                    outer_shell: Some(outer_id),
                    void_shells: void_ids,
                    extra_shells: Vec::new(),
                    loose_faces: Vec::new(),
                });
            } else if let Some(msb) = ent.find_record("MANIFOLD_SOLID_BREP") {
                let name = msb.args.first().and_then(P21Value::as_string).unwrap_or("");
                let shell_id = msb
                    .args
                    .get(1)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "MANIFOLD_SOLID_BREP missing outer shell ref".to_string(),
                    })?;
                owned_shells.insert(shell_id);
                specs.push(BodySpec {
                    name: resolve_body_name(name, id, &rep_names),
                    step_id: id,
                    is_solid: true,
                    outer_shell: Some(shell_id),
                    void_shells: Vec::new(),
                    extra_shells: Vec::new(),
                    loose_faces: Vec::new(),
                });
            } else if let Some(fb) = ent.find_record("FACETED_BREP") {
                let name = fb.args.first().and_then(P21Value::as_string).unwrap_or("");
                let shell_id = fb
                    .args
                    .get(1)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "FACETED_BREP missing outer shell ref".to_string(),
                    })?;
                owned_shells.insert(shell_id);
                specs.push(BodySpec {
                    name: resolve_body_name(name, id, &rep_names),
                    step_id: id,
                    is_solid: true,
                    outer_shell: Some(shell_id),
                    void_shells: Vec::new(),
                    extra_shells: Vec::new(),
                    loose_faces: Vec::new(),
                });
            } else if let Some(sbsm) = ent.find_record("SHELL_BASED_SURFACE_MODEL") {
                let name = sbsm
                    .args
                    .first()
                    .and_then(P21Value::as_string)
                    .unwrap_or("");
                let shells = extract_ref_list(sbsm.args.get(1));
                for &sh in &shells {
                    owned_shells.insert(sh);
                }
                specs.push(BodySpec {
                    name: resolve_body_name(name, id, &rep_names),
                    step_id: id,
                    is_solid: false,
                    outer_shell: None,
                    void_shells: Vec::new(),
                    extra_shells: shells,
                    loose_faces: Vec::new(),
                });
            }
        }

        // Collect any orphan CLOSED_SHELL or OPEN_SHELL not referenced by a solid/surface model.
        let mut owned_faces: BTreeSet<u64> = BTreeSet::new();
        for (&id, ent) in &self.p21.entities {
            if let Some(rec) = ent
                .find_record("CLOSED_SHELL")
                .or_else(|| ent.find_record("OPEN_SHELL"))
                .or_else(|| ent.find_record("ORIENTED_CLOSED_SHELL"))
            {
                let face_refs = if rec.name == "ORIENTED_CLOSED_SHELL" {
                    Vec::new()
                } else {
                    extract_ref_list(rec.args.get(1))
                };
                owned_faces.extend(face_refs);
                if !owned_shells.contains(&id) && rec.name != "ORIENTED_CLOSED_SHELL" {
                    let is_closed = rec.name == "CLOSED_SHELL";
                    let name = rec.args.first().and_then(P21Value::as_string).unwrap_or("");
                    specs.push(BodySpec {
                        name: resolve_body_name(name, id, &rep_names),
                        step_id: id,
                        is_solid: is_closed,
                        outer_shell: if is_closed { Some(id) } else { None },
                        void_shells: Vec::new(),
                        extra_shells: if is_closed { Vec::new() } else { vec![id] },
                        loose_faces: Vec::new(),
                    });
                }
            }
        }

        // Fallback for loose ADVANCED_FACE entities without any shell wrapper.
        let mut loose_faces = Vec::new();
        for (&id, ent) in &self.p21.entities {
            if ent.find_record("ADVANCED_FACE").is_some() && !owned_faces.contains(&id) {
                loose_faces.push(id);
            }
        }
        if !loose_faces.is_empty() {
            specs.push(BodySpec {
                name: "loose_faces".to_string(),
                step_id: loose_faces[0],
                is_solid: false,
                outer_shell: None,
                void_shells: Vec::new(),
                extra_shells: Vec::new(),
                loose_faces,
            });
        }

        Ok(specs)
    }

    fn resolve_product_definition_name(&self, ent: &P21Entity) -> Option<String> {
        let pd = ent.find_record("PRODUCT_DEFINITION")?;
        let pdf_id = pd.args.get(2).and_then(P21Value::as_entity_ref)?;
        let pdf_ent = self.entity(pdf_id).ok()?;
        let pdf = pdf_ent.find_record("PRODUCT_DEFINITION_FORMATION")?;
        let prod_id = pdf.args.get(2).and_then(P21Value::as_entity_ref)?;
        let prod_ent = self.entity(prod_id).ok()?;
        let prod = prod_ent.find_record("PRODUCT")?;
        let name = prod
            .args
            .get(1)
            .and_then(P21Value::as_string)
            .filter(|s| !s.is_empty())
            .or_else(|| prod.args.first().and_then(P21Value::as_string))
            .unwrap_or("");
        if name.is_empty() {
            None
        } else {
            Some(name.to_string())
        }
    }

    fn collect_product_names(&self) -> BTreeMap<u64, String> {
        let mut pd_to_name: BTreeMap<u64, String> = BTreeMap::new();
        for (&pd_id, ent) in &self.p21.entities {
            if let Some(name) = self.resolve_product_definition_name(ent) {
                pd_to_name.insert(pd_id, name);
            }
        }

        let mut item_to_name: BTreeMap<u64, String> = BTreeMap::new();
        for ent in self.p21.entities.values() {
            let Some(sdr) = ent.find_record("SHAPE_DEFINITION_REPRESENTATION") else {
                continue;
            };
            let Some(pds_id) = sdr.args.first().and_then(P21Value::as_entity_ref) else {
                continue;
            };
            let Some(rep_id) = sdr.args.get(1).and_then(P21Value::as_entity_ref) else {
                continue;
            };
            let Ok(pds_ent) = self.entity(pds_id) else {
                continue;
            };
            let Some(pds) = pds_ent.find_record("PRODUCT_DEFINITION_SHAPE") else {
                continue;
            };
            let Some(pd_id) = pds.args.get(2).and_then(P21Value::as_entity_ref) else {
                continue;
            };
            let Some(name) = pd_to_name.get(&pd_id) else {
                continue;
            };
            let Ok(rep_ent) = self.entity(rep_id) else {
                continue;
            };
            for rec in rep_ent.records() {
                if rec.name.contains("SHAPE_REPRESENTATION")
                    && let Some(items) = rec.args.get(1).and_then(P21Value::as_list)
                {
                    for item in items {
                        if let Some(item_id) = item.as_entity_ref() {
                            item_to_name.insert(item_id, name.clone());
                        }
                    }
                }
            }
        }
        item_to_name
    }

    fn import_single_body_spec(
        &mut self,
        spec: &BodySpec,
        styles: &StyleMaps,
    ) -> Result<(), StepError> {
        let body_color = styles
            .item_colors
            .get(&spec.step_id)
            .copied()
            .or_else(|| {
                spec.outer_shell
                    .and_then(|sh| styles.item_colors.get(&sh).copied())
            })
            .or_else(|| {
                spec.extra_shells
                    .iter()
                    .find_map(|sh| styles.item_colors.get(sh).copied())
            });

        let mut all_faces: Vec<FaceId> = Vec::new();
        let mut body_face_colors: BTreeMap<FaceId, StepRgb> = BTreeMap::new();
        let mut pre_solid: Option<SolidId> = None;
        let mut pre_shells: Vec<ShellId> = Vec::new();

        if spec.is_solid
            && let Some(outer_step_sh) = spec.outer_shell
        {
            let (solid_id, outer_brep_sh) = self.model.create_solid_shell();
            pre_solid = Some(solid_id);
            pre_shells.push(outer_brep_sh);
            let outer_step_faces = self.shell_face_refs(outer_step_sh)?;
            let decoded_outer = self.decode_faces_into_shell(
                outer_brep_sh,
                &outer_step_faces,
                styles,
                &mut body_face_colors,
            )?;
            all_faces.extend(decoded_outer);

            for &void_step_sh in &spec.void_shells {
                let void_brep_sh = self.model.add_void_shell(solid_id)?;
                pre_shells.push(void_brep_sh);
                let (void_step_faces, void_orient) =
                    self.shell_face_refs_with_orient(void_step_sh)?;
                let mut decoded_void = self.decode_faces_into_shell(
                    void_brep_sh,
                    &void_step_faces,
                    styles,
                    &mut body_face_colors,
                )?;
                if !void_orient {
                    for &fid in &decoded_void {
                        if let Some(f) = self.model.faces.get_mut(fid) {
                            f.sense = !f.sense;
                        }
                    }
                }
                all_faces.append(&mut decoded_void);
            }
        } else {
            let (tmp_solid, brep_sh) = self.model.create_solid_shell();
            self.model.solids.remove(tmp_solid);
            pre_shells.push(brep_sh);
            for &sh_id in &spec.extra_shells {
                let step_faces = self.shell_face_refs(sh_id)?;
                let decoded = self.decode_faces_into_shell(
                    brep_sh,
                    &step_faces,
                    styles,
                    &mut body_face_colors,
                )?;
                all_faces.extend(decoded);
            }
            if !spec.loose_faces.is_empty() {
                let decoded = self.decode_faces_into_shell(
                    brep_sh,
                    &spec.loose_faces,
                    styles,
                    &mut body_face_colors,
                )?;
                all_faces.extend(decoded);
            }
        }

        let heal = heal_imported_faces(&mut self.model, &all_faces, self.cfg)?;
        if let Some(ps) = pre_solid
            && !heal.solids.contains(&ps)
        {
            self.model.solids.remove(ps);
            for sh in pre_shells {
                self.model.shells.remove(sh);
            }
        } else if pre_solid.is_none() {
            for sh in pre_shells {
                if !heal.open_shells.contains(&sh) {
                    self.model.shells.remove(sh);
                }
            }
        }
        self.report.merged_vertices += heal.merged_vertices;
        self.report.merged_edges += heal.merged_edges;
        self.report.split_edges += heal.split_edges;
        self.report.flipped_faces += heal.flipped_faces;
        self.report.removed_slivers += heal.removed_slivers;
        self.report.repaired_pcurves += heal.repaired_pcurves;
        self.report.warnings.extend(heal.warnings);

        for solid_id in heal.solids {
            let fc = filter_face_colors_for_solid(&self.model, solid_id, &body_face_colors);
            self.report.closed_solids += 1;
            self.bodies.push(StepBody {
                name: spec.name.clone(),
                kind: StepBodyKind::ClosedSolid(solid_id),
                color: body_color,
                face_colors: fc,
                placement: StepPlacement::identity(),
            });
        }
        for shell_id in heal.open_shells {
            let fc = filter_face_colors_for_shell(&self.model, shell_id, &body_face_colors);
            self.report.open_surfaces += 1;
            self.bodies.push(StepBody {
                name: spec.name.clone(),
                kind: StepBodyKind::OpenSurface(shell_id),
                color: body_color,
                face_colors: fc,
                placement: StepPlacement::identity(),
            });
        }
        Ok(())
    }

    fn shell_face_refs(&mut self, id: u64) -> Result<Vec<u64>, StepError> {
        Ok(self.shell_face_refs_with_orient(id)?.0)
    }

    fn shell_face_refs_with_orient(&mut self, id: u64) -> Result<(Vec<u64>, bool), StepError> {
        self.with_cycle_guard(id, |this| {
            let ent = this.entity(id)?;
            if let Some(ocs) = ent.find_record("ORIENTED_CLOSED_SHELL") {
                let target_sh = ocs
                    .args
                    .get(2)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "ORIENTED_CLOSED_SHELL missing shell ref".to_string(),
                    })?;
                let orient = ocs.args.get(3).and_then(P21Value::as_bool).unwrap_or(true);
                let (faces, inner_orient) = this.shell_face_refs_with_orient(target_sh)?;
                return Ok((faces, orient == inner_orient));
            }
            let rec = ent
                .find_record("CLOSED_SHELL")
                .or_else(|| ent.find_record("OPEN_SHELL"))
                .ok_or_else(|| StepError::InvalidEntity {
                    id,
                    message: "expected CLOSED_SHELL or OPEN_SHELL".to_string(),
                })?;
            Ok((extract_ref_list(rec.args.get(1)), true))
        })
    }

    fn decode_faces_into_shell(
        &mut self,
        shell: ShellId,
        step_faces: &[u64],
        styles: &StyleMaps,
        body_face_colors: &mut BTreeMap<FaceId, StepRgb>,
    ) -> Result<Vec<FaceId>, StepError> {
        let mut out = Vec::with_capacity(step_faces.len());
        for &face_step_id in step_faces {
            if !self.step_face_to_index.contains_key(&face_step_id) {
                let next_idx = self.step_face_to_index.len();
                self.step_face_to_index.insert(face_step_id, next_idx);
            }
            let fid = self.decode_advanced_face(face_step_id, shell)?;
            if let Some(&rgb) = styles.item_colors.get(&face_step_id) {
                body_face_colors.insert(fid, rgb);
            }
            out.push(fid);
        }
        Ok(out)
    }

    fn decode_advanced_face(&mut self, id: u64, shell: ShellId) -> Result<FaceId, StepError> {
        let ent = self.entity(id)?;
        let rec = ent
            .find_record("ADVANCED_FACE")
            .or_else(|| ent.find_record("FACE_SURFACE"))
            .ok_or_else(|| StepError::InvalidEntity {
                id,
                message: "expected ADVANCED_FACE or FACE_SURFACE".to_string(),
            })?;
        let bound_ids = extract_ref_list(rec.args.get(1));
        if bound_ids.is_empty() {
            return Err(StepError::InvalidEntity {
                id,
                message: "ADVANCED_FACE has empty bounds list".to_string(),
            });
        }
        let surf_id = rec
            .args
            .get(2)
            .and_then(P21Value::as_entity_ref)
            .ok_or_else(|| StepError::InvalidEntity {
                id,
                message: "ADVANCED_FACE missing face_geometry surface ref".to_string(),
            })?;
        let same_sense = rec.args.get(3).and_then(P21Value::as_bool).unwrap_or(true);
        let surface = self.decode_surface(surf_id)?;

        let mut decoded_bounds: Vec<DecodedBound> = Vec::with_capacity(bound_ids.len());
        for bid in bound_ids {
            let (is_outer, coedges) = self.decode_face_bound(bid, surf_id)?;
            if !coedges.is_empty() {
                decoded_bounds.push((is_outer, coedges));
            }
        }
        if decoded_bounds.is_empty() {
            return Err(StepError::InvalidEntity {
                id,
                message: "ADVANCED_FACE has no non-empty edge loops".to_string(),
            });
        }

        let outer_pos = decoded_bounds
            .iter()
            .position(|(is_outer, _)| *is_outer)
            .unwrap_or_else(|| pick_largest_loop_index(&self.model, &decoded_bounds));

        let outer_edges = decoded_bounds.swap_remove(outer_pos).1;
        let inner_loops: Vec<Vec<BoundCoedge>> =
            decoded_bounds.into_iter().map(|(_, ces)| ces).collect();

        let fid = self.model.add_face_with_loops(
            shell,
            surface,
            same_sense,
            &outer_edges,
            &inner_loops,
        )?;
        Ok(fid)
    }

    fn decode_face_bound(&mut self, id: u64, surf_step_id: u64) -> Result<DecodedBound, StepError> {
        let ent = self.entity(id)?;
        let (is_outer, rec) = if let Some(r) = ent.find_record("FACE_OUTER_BOUND") {
            (true, r)
        } else if let Some(r) = ent.find_record("FACE_BOUND") {
            (false, r)
        } else {
            return Err(StepError::InvalidEntity {
                id,
                message: "expected FACE_OUTER_BOUND or FACE_BOUND".to_string(),
            });
        };

        let loop_id = rec
            .args
            .get(1)
            .and_then(P21Value::as_entity_ref)
            .ok_or_else(|| StepError::InvalidEntity {
                id,
                message: "face bound missing bound loop ref".to_string(),
            })?;
        let orientation = rec.args.get(2).and_then(P21Value::as_bool).unwrap_or(true);

        let mut coedges = self.decode_edge_loop(loop_id, surf_step_id)?;
        if !orientation {
            coedges.reverse();
            for (_, sense, _) in &mut coedges {
                *sense = !*sense;
            }
        }
        Ok((is_outer, coedges))
    }

    fn decode_edge_loop(
        &mut self,
        id: u64,
        surf_step_id: u64,
    ) -> Result<Vec<BoundCoedge>, StepError> {
        let ent = self.entity(id)?;
        if ent.find_record("VERTEX_LOOP").is_some() {
            return Ok(Vec::new());
        }
        let rec = ent
            .find_record("EDGE_LOOP")
            .ok_or_else(|| StepError::InvalidEntity {
                id,
                message: "expected EDGE_LOOP".to_string(),
            })?;
        let oe_ids = extract_ref_list(rec.args.get(1));
        let mut out = Vec::with_capacity(oe_ids.len());
        for oe_id in oe_ids {
            out.push(self.decode_oriented_edge(oe_id, surf_step_id)?);
        }
        Ok(out)
    }

    fn decode_oriented_edge(
        &mut self,
        id: u64,
        surf_step_id: u64,
    ) -> Result<BoundCoedge, StepError> {
        self.with_cycle_guard(id, |this| {
            let ent = this.entity(id)?;
            if let Some(oe) = ent.find_record("ORIENTED_EDGE") {
                let target_id = oe
                    .args
                    .get(3)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "ORIENTED_EDGE missing edge_element ref".to_string(),
                    })?;
                let orient = oe.args.get(4).and_then(P21Value::as_bool).unwrap_or(true);
                let target_ent = this.entity(target_id)?;
                if target_ent.find_record("ORIENTED_EDGE").is_some() {
                    let (eid, inner_sense, pc) =
                        this.decode_oriented_edge(target_id, surf_step_id)?;
                    return Ok((eid, inner_sense ^ !orient, pc));
                }
                let dec = this.decode_edge_curve(target_id)?;
                let sense = orient ^ !dec.same_sense;
                let pc = dec
                    .pcurves
                    .iter()
                    .find(|(sid, _)| *sid == surf_step_id)
                    .map(|(_, c2)| c2.clone());
                return Ok((dec.edge_id, sense, pc));
            }
            if ent.find_record("EDGE_CURVE").is_some() {
                let dec = this.decode_edge_curve(id)?;
                let pc = dec
                    .pcurves
                    .iter()
                    .find(|(sid, _)| *sid == surf_step_id)
                    .map(|(_, c2)| c2.clone());
                return Ok((dec.edge_id, dec.same_sense, pc));
            }
            Err(StepError::InvalidEntity {
                id,
                message: "expected ORIENTED_EDGE or EDGE_CURVE".to_string(),
            })
        })
    }

    fn decode_edge_curve(&mut self, id: u64) -> Result<DecodedEdge, StepError> {
        if let Some(cached) = self.edge_cache.get(&id) {
            return Ok(cached.clone());
        }
        self.with_cycle_guard(id, |this| {
            let ent = this.entity(id)?;
            let ec = ent
                .find_record("EDGE_CURVE")
                .ok_or_else(|| StepError::InvalidEntity {
                    id,
                    message: "expected EDGE_CURVE".to_string(),
                })?;
            let v1_id = ec
                .args
                .get(1)
                .and_then(P21Value::as_entity_ref)
                .ok_or_else(|| StepError::InvalidEntity {
                    id,
                    message: "EDGE_CURVE missing edge_start vertex ref".to_string(),
                })?;
            let v2_id = ec
                .args
                .get(2)
                .and_then(P21Value::as_entity_ref)
                .ok_or_else(|| StepError::InvalidEntity {
                    id,
                    message: "EDGE_CURVE missing edge_end vertex ref".to_string(),
                })?;
            let curve_id = ec
                .args
                .get(3)
                .and_then(P21Value::as_entity_ref)
                .ok_or_else(|| StepError::InvalidEntity {
                    id,
                    message: "EDGE_CURVE missing edge_geometry curve ref".to_string(),
                })?;
            let same_sense = ec.args.get(4).and_then(P21Value::as_bool).unwrap_or(true);

            let v1 = this.decode_vertex_point(v1_id)?;
            let v2 = this.decode_vertex_point(v2_id)?;
            let mut dec_curve = this.decode_curve(curve_id)?;

            let (edge_start, edge_end) = if same_sense { (v1, v2) } else { (v2, v1) };
            let t_range =
                this.compute_edge_t_range(id, edge_start, edge_end, &mut dec_curve.curve)?;
            let edge_id = this
                .model
                .add_edge(edge_start, edge_end, dec_curve.curve, t_range);
            let res = DecodedEdge {
                edge_id,
                same_sense,
                pcurves: dec_curve.pcurves,
            };
            this.edge_cache.insert(id, res.clone());
            Ok(res)
        })
    }

    fn compute_edge_t_range(
        &self,
        step_id: u64,
        start: VertexId,
        end: VertexId,
        curve: &mut Curve,
    ) -> Result<(f64, f64), StepError> {
        let p_s = self
            .model
            .vertices
            .get(start)
            .map(|v| v.point)
            .ok_or_else(|| StepError::InvalidEntity {
                id: step_id,
                message: "missing decoded start vertex".to_string(),
            })?;
        let p_e = self
            .model
            .vertices
            .get(end)
            .map(|v| v.point)
            .ok_or_else(|| StepError::InvalidEntity {
                id: step_id,
                message: "missing decoded end vertex".to_string(),
            })?;

        if start == end {
            return match curve {
                Curve::Circle { .. } | Curve::Ellipse { .. } => Ok((0.0, TAU)),
                Curve::Nurbs(nc) => Ok(nc.domain()),
                Curve::Line { .. } => Ok((0.0, 1e-12)),
            };
        }

        match curve {
            Curve::Line { .. } => {
                let (t0, _) = curve.project(p_s)?;
                let (t1, _) = curve.project(p_e)?;
                if t1 > t0 + 1e-12 {
                    Ok((t0, t1))
                } else {
                    let chord = sub3(p_e, p_s);
                    let len = norm3(chord);
                    if len > 1e-15 {
                        *curve = Curve::line(p_s, chord)?;
                        Ok((0.0, len))
                    } else {
                        Ok((0.0, 1e-12))
                    }
                }
            }
            Curve::Circle { .. } | Curve::Ellipse { .. } => {
                let (t0, _) = curve.project(p_s)?;
                let (mut t1, _) = curve.project(p_e)?;
                while t1 <= t0 + 1e-12 {
                    t1 += TAU;
                }
                Ok((t0, t1))
            }
            Curve::Nurbs(nc) => {
                let (d0, d1) = nc.domain();
                let p_d0 = nc.eval(d0)?;
                let p_d1 = nc.eval(d1)?;
                if norm3(sub3(p_d0, p_s)) <= 1e-7 && norm3(sub3(p_d1, p_e)) <= 1e-7 {
                    return Ok((d0, d1));
                }
                let (t0, _, _) = nc.project_point(p_s, 1e-12)?;
                let (t1, _, _) = nc.project_point(p_e, 1e-12)?;
                if t1 > t0 + 1e-12 {
                    Ok((t0, t1))
                } else if t0 > t1 + 1e-12 {
                    let rev = nc.reverse();
                    let (rt0, _, _) = rev.project_point(p_s, 1e-12)?;
                    let (rt1, _, _) = rev.project_point(p_e, 1e-12)?;
                    *nc = rev;
                    if rt1 > rt0 + 1e-12 {
                        Ok((rt0, rt1))
                    } else {
                        Ok(nc.domain())
                    }
                } else {
                    Ok((d0, d1))
                }
            }
        }
    }

    fn decode_vertex_point(&mut self, id: u64) -> Result<VertexId, StepError> {
        if let Some(&vid) = self.vertex_cache.get(&id) {
            return Ok(vid);
        }
        self.with_cycle_guard(id, |this| {
            let ent = this.entity(id)?;
            let vp = ent
                .find_record("VERTEX_POINT")
                .ok_or_else(|| StepError::InvalidEntity {
                    id,
                    message: "expected VERTEX_POINT".to_string(),
                })?;
            let pt_id = vp
                .args
                .get(1)
                .and_then(P21Value::as_entity_ref)
                .ok_or_else(|| StepError::InvalidEntity {
                    id,
                    message: "VERTEX_POINT missing cartesian_point ref".to_string(),
                })?;
            let pt = this.decode_cartesian_point(pt_id)?;
            let vid = this.model.add_vertex(pt)?;
            this.vertex_cache.insert(id, vid);
            Ok(vid)
        })
    }

    fn decode_cartesian_point(&mut self, id: u64) -> Result<[f64; 3], StepError> {
        if let Some(&pt) = self.point_cache.get(&id) {
            return Ok(pt);
        }
        let coords = self.decode_cartesian_point_raw(id)?;
        if coords.len() < 3 {
            return Err(StepError::InvalidEntity {
                id,
                message: format!("expected 3D CARTESIAN_POINT, got {} coords", coords.len()),
            });
        }
        let s = self.unit_scale;
        let pt = [coords[0] * s, coords[1] * s, coords[2] * s];
        if !pt[0].is_finite() || !pt[1].is_finite() || !pt[2].is_finite() {
            return Err(StepError::InvalidEntity {
                id,
                message: "scaled CARTESIAN_POINT is non-finite".to_string(),
            });
        }
        self.point_cache.insert(id, pt);
        Ok(pt)
    }

    fn decode_cartesian_point_raw(&mut self, id: u64) -> Result<Vec<f64>, StepError> {
        self.with_cycle_guard(id, |this| {
            let ent = this.entity(id)?;
            let cp =
                ent.find_record("CARTESIAN_POINT")
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "expected CARTESIAN_POINT".to_string(),
                    })?;
            let list = cp.args.get(1).and_then(P21Value::as_list).ok_or_else(|| {
                StepError::InvalidEntity {
                    id,
                    message: "CARTESIAN_POINT missing coordinate tuple".to_string(),
                }
            })?;
            let mut coords = Vec::with_capacity(list.len());
            for v in list {
                let r = v.as_real().filter(|x| x.is_finite()).ok_or_else(|| {
                    StepError::InvalidEntity {
                        id,
                        message: "CARTESIAN_POINT contains non-real or non-finite coordinate"
                            .to_string(),
                    }
                })?;
                coords.push(r);
            }
            if coords.len() < 2 {
                return Err(StepError::InvalidEntity {
                    id,
                    message: "CARTESIAN_POINT requires at least 2 coordinates".to_string(),
                });
            }
            Ok(coords)
        })
    }

    fn decode_direction(&mut self, id: u64) -> Result<[f64; 3], StepError> {
        if let Some(&d) = self.dir_cache.get(&id) {
            return Ok(d);
        }
        self.with_cycle_guard(id, |this| {
            let ent = this.entity(id)?;
            let rec = ent
                .find_record("DIRECTION")
                .ok_or_else(|| StepError::InvalidEntity {
                    id,
                    message: "expected DIRECTION".to_string(),
                })?;
            let list = rec.args.get(1).and_then(P21Value::as_list).ok_or_else(|| {
                StepError::InvalidEntity {
                    id,
                    message: "DIRECTION missing ratios list".to_string(),
                }
            })?;
            if list.len() < 3 {
                return Err(StepError::InvalidEntity {
                    id,
                    message: "expected 3D DIRECTION".to_string(),
                });
            }
            let x = list[0].as_real().unwrap_or(f64::NAN);
            let y = list[1].as_real().unwrap_or(f64::NAN);
            let z = list[2].as_real().unwrap_or(f64::NAN);
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err(StepError::InvalidEntity {
                    id,
                    message: "DIRECTION has non-finite components".to_string(),
                });
            }
            let len = (x * x + y * y + z * z).sqrt();
            if len <= 1e-15 {
                return Err(StepError::InvalidEntity {
                    id,
                    message: "DIRECTION has zero length".to_string(),
                });
            }
            let unit = [x / len, y / len, z / len];
            this.dir_cache.insert(id, unit);
            Ok(unit)
        })
    }

    fn decode_vector(&mut self, id: u64) -> Result<([f64; 3], f64), StepError> {
        self.with_cycle_guard(id, |this| {
            let ent = this.entity(id)?;
            let vec_rec = ent
                .find_record("VECTOR")
                .ok_or_else(|| StepError::InvalidEntity {
                    id,
                    message: "expected VECTOR".to_string(),
                })?;
            let dir_id = vec_rec
                .args
                .get(1)
                .and_then(P21Value::as_entity_ref)
                .ok_or_else(|| StepError::InvalidEntity {
                    id,
                    message: "VECTOR missing orientation direction ref".to_string(),
                })?;
            let mag = vec_rec
                .args
                .get(2)
                .and_then(P21Value::as_real)
                .filter(|v| v.is_finite() && *v != 0.0)
                .ok_or_else(|| StepError::InvalidEntity {
                    id,
                    message: "VECTOR has invalid or zero magnitude".to_string(),
                })?;
            let dir = this.decode_direction(dir_id)?;
            Ok((dir, mag * this.unit_scale))
        })
    }

    fn decode_axis2_placement(&mut self, id: u64) -> Result<StepPlacement, StepError> {
        if let Some(&pl) = self.placement_cache.get(&id) {
            return Ok(pl);
        }
        self.with_cycle_guard(id, |this| {
            let ent = this.entity(id)?;
            let ax = ent
                .find_record("AXIS2_PLACEMENT_3D")
                .or_else(|| ent.find_record("AXIS2_PLACEMENT_2D"))
                .ok_or_else(|| StepError::InvalidEntity {
                    id,
                    message: "expected AXIS2_PLACEMENT_3D".to_string(),
                })?;
            let loc_id = ax
                .args
                .get(1)
                .and_then(P21Value::as_entity_ref)
                .ok_or_else(|| StepError::InvalidEntity {
                    id,
                    message: "AXIS2_PLACEMENT_3D missing location ref".to_string(),
                })?;
            let origin = this.decode_cartesian_point(loc_id)?;
            let z_axis = match ax.args.get(2).and_then(P21Value::as_entity_ref) {
                Some(zid) => this.decode_direction(zid)?,
                None => [0.0, 0.0, 1.0],
            };
            let x_axis = match ax.args.get(3).and_then(P21Value::as_entity_ref) {
                Some(xid) => {
                    let raw_x = this.decode_direction(xid)?;
                    if norm3(cross3(z_axis, raw_x)) <= 1e-10 {
                        this.report.warnings.push(format!(
                            "entity #{id} AXIS2_PLACEMENT_3D has collinear axis and ref_direction; synthesized orthogonal X axis"
                        ));
                        default_ortho_x(z_axis)
                    } else {
                        raw_x
                    }
                }
                None => default_ortho_x(z_axis),
            };
            let pl = StepPlacement::from_axis2(origin, z_axis, x_axis);
            this.placement_cache.insert(id, pl);
            Ok(pl)
        })
    }

    fn decode_curve(&mut self, id: u64) -> Result<DecodedCurve, StepError> {
        if let Some(cached) = self.curve_cache.get(&id) {
            return Ok(cached.clone());
        }
        self.with_cycle_guard(id, |this| {
            let ent = this.entity(id)?;
            let res = if let Some(sc) = ent
                .find_record("SURFACE_CURVE")
                .or_else(|| ent.find_record("SEAM_CURVE"))
                .or_else(|| ent.find_record("INTERSECTION_CURVE"))
            {
                let (c3_val, assoc_val) = if sc.args.len() >= 3 {
                    (sc.args.get(1), sc.args.get(2))
                } else {
                    (sc.args.first(), sc.args.get(1))
                };
                let c3_id = c3_val.and_then(P21Value::as_entity_ref).ok_or_else(|| {
                    StepError::InvalidEntity {
                        id,
                        message: "SURFACE_CURVE missing curve_3d ref".to_string(),
                    }
                })?;
                let mut inner = this.decode_curve(c3_id)?;
                for assoc_id in extract_ref_list(assoc_val) {
                    if let Some(pc) = this.try_decode_pcurve(assoc_id)? {
                        inner.pcurves.push(pc);
                    }
                }
                inner
            } else if let Some(tc) = ent.find_record("TRIMMED_CURVE") {
                let basis_id = tc
                    .args
                    .get(1)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "TRIMMED_CURVE missing basis_curve ref".to_string(),
                    })?;
                this.decode_curve(basis_id)?
            } else if let Some(line) = ent.find_record("LINE") {
                let pnt_id = line
                    .args
                    .get(1)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "LINE missing pnt ref".to_string(),
                    })?;
                let vec_id = line
                    .args
                    .get(2)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "LINE missing dir vector ref".to_string(),
                    })?;
                let p = this.decode_cartesian_point(pnt_id)?;
                let (dir, mag) = this.decode_vector(vec_id)?;
                let signed_dir = if mag < 0.0 {
                    [-dir[0], -dir[1], -dir[2]]
                } else {
                    dir
                };
                DecodedCurve {
                    curve: Curve::line(p, signed_dir)?,
                    pcurves: Vec::new(),
                }
            } else if let Some(cir) = ent.find_record("CIRCLE") {
                let ax_id = cir
                    .args
                    .get(1)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "CIRCLE missing position ref".to_string(),
                    })?;
                let radius = cir
                    .args
                    .get(2)
                    .and_then(P21Value::as_real)
                    .filter(|r| r.is_finite() && *r > 0.0)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "CIRCLE missing positive finite radius".to_string(),
                    })?;
                let pl = this.decode_axis2_placement(ax_id)?;
                let (origin, z_axis, x_axis) = pl.to_axis2();
                DecodedCurve {
                    curve: Curve::circle(origin, z_axis, Some(x_axis), radius * this.unit_scale)?,
                    pcurves: Vec::new(),
                }
            } else if let Some(ell) = ent.find_record("ELLIPSE") {
                let ax_id = ell
                    .args
                    .get(1)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "ELLIPSE missing position ref".to_string(),
                    })?;
                let r1 = ell
                    .args
                    .get(2)
                    .and_then(P21Value::as_real)
                    .filter(|r| r.is_finite() && *r > 0.0)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "ELLIPSE missing positive semi_axis_1".to_string(),
                    })?;
                let r2 = ell
                    .args
                    .get(3)
                    .and_then(P21Value::as_real)
                    .filter(|r| r.is_finite() && *r > 0.0)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "ELLIPSE missing positive semi_axis_2".to_string(),
                    })?;
                let pl = this.decode_axis2_placement(ax_id)?;
                let (origin, z_axis, x_axis) = pl.to_axis2();
                DecodedCurve {
                    curve: Curve::ellipse(
                        origin,
                        z_axis,
                        x_axis,
                        r1 * this.unit_scale,
                        r2 * this.unit_scale,
                    )?,
                    pcurves: Vec::new(),
                }
            } else if ent.find_record("B_SPLINE_CURVE").is_some()
                || ent.find_record("B_SPLINE_CURVE_WITH_KNOTS").is_some()
            {
                let nc = this.decode_bspline_curve(id, ent)?;
                DecodedCurve {
                    curve: Curve::Nurbs(nc),
                    pcurves: Vec::new(),
                }
            } else if let Some(poly) = ent.find_record("POLYLINE") {
                let pt_refs = extract_ref_list(poly.args.get(1));
                let mut pts = Vec::with_capacity(pt_refs.len());
                for pid in pt_refs {
                    pts.push(this.decode_cartesian_point(pid)?);
                }
                let curve = if pts.len() == 2 {
                    Curve::line(pts[0], sub3(pts[1], pts[0]))?
                } else if pts.len() >= 3 {
                    let n = pts.len();
                    let knots: Vec<f64> = std::iter::once(0.0)
                        .chain((0..n).map(|i| i as f64))
                        .chain(std::iter::once((n - 1) as f64))
                        .collect();
                    let weights = vec![1.0; n];
                    Curve::Nurbs(cadr::nurbs::NurbsCurve::from_cartesian_weights(
                        1, knots, &pts, &weights,
                    )?)
                } else {
                    return Err(StepError::InvalidEntity {
                        id,
                        message: "POLYLINE requires at least 2 points".to_string(),
                    });
                };
                DecodedCurve {
                    curve,
                    pcurves: Vec::new(),
                }
            } else {
                let kind = ent.records().first().map_or("EMPTY", |r| r.name.as_str());
                return Err(StepError::Unsupported(format!(
                    "unsupported STEP curve #{id} ({kind})"
                )));
            };
            this.curve_cache.insert(id, res.clone());
            Ok(res)
        })
    }

    fn decode_bspline_curve(
        &mut self,
        id: u64,
        ent: &P21Entity,
    ) -> Result<cadr::nurbs::NurbsCurve, StepError> {
        let (deg, pt_refs, mults, knots, knot_spec) =
            if let Some(base) = ent.find_record("B_SPLINE_CURVE") {
                // Complex entity: B_SPLINE_CURVE has 5 args (or 6 if vendor included leading name).
                let off = usize::from(
                    base.args.len() >= 6
                        && matches!(
                            base.args.first(),
                            Some(P21Value::String(_) | P21Value::Omitted)
                        ),
                );
                let deg = base
                    .args
                    .get(off)
                    .and_then(P21Value::as_integer)
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "B_SPLINE_CURVE missing valid degree".to_string(),
                    })?;
                let pts = extract_ref_list(base.args.get(off + 1));

                let (mults, knots, spec) =
                    if let Some(wk) = ent.find_record("B_SPLINE_CURVE_WITH_KNOTS") {
                        let wk_off = if wk.args.len() >= 9 { 6 } else { 0 };
                        let m = extract_usize_list(wk.args.get(wk_off))?;
                        let k = extract_real_list(wk.args.get(wk_off + 1))?;
                        let sp = wk
                            .args
                            .get(wk_off + 2)
                            .and_then(P21Value::as_enum)
                            .map_or(StepKnotSpec::Unspecified, StepKnotSpec::from_step_enum);
                        (m, k, sp)
                    } else {
                        (Vec::new(), Vec::new(), infer_implicit_knot_spec(ent, false))
                    };
                (deg, pts, mults, knots, spec)
            } else if let Some(wk) = ent.find_record("B_SPLINE_CURVE_WITH_KNOTS") {
                let deg = wk
                    .args
                    .get(1)
                    .and_then(P21Value::as_integer)
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "B_SPLINE_CURVE_WITH_KNOTS missing valid degree".to_string(),
                    })?;
                let pts = extract_ref_list(wk.args.get(2));
                let mults = extract_usize_list(wk.args.get(6))?;
                let knots = extract_real_list(wk.args.get(7))?;
                let spec = wk
                    .args
                    .get(8)
                    .and_then(P21Value::as_enum)
                    .map_or(StepKnotSpec::Unspecified, StepKnotSpec::from_step_enum);
                (deg, pts, mults, knots, spec)
            } else {
                return Err(StepError::InvalidEntity {
                    id,
                    message: "missing B_SPLINE_CURVE record".to_string(),
                });
            };

        let mut points = Vec::with_capacity(pt_refs.len());
        for pid in pt_refs {
            points.push(self.decode_cartesian_point(pid)?);
        }

        let weights = if let Some(rat) = ent.find_record("RATIONAL_B_SPLINE_CURVE") {
            Some(extract_real_list(rat.args.first())?)
        } else {
            None
        };

        normalize_step_nurbs_curve(&StepNurbsCurveSpec {
            degree: deg,
            points: &points,
            weights: weights.as_deref(),
            knot_multiplicities: &mults,
            knots: &knots,
            knot_spec,
        })
    }

    fn try_decode_pcurve(&mut self, id: u64) -> Result<Option<(u64, Curve2d)>, StepError> {
        self.with_cycle_guard(id, |this| {
            let ent = this.entity(id)?;
            let Some(pc_rec) = ent.find_record("PCURVE") else {
                return Ok(None);
            };
            let Some(surf_id) = pc_rec.args.get(1).and_then(P21Value::as_entity_ref) else {
                return Ok(None);
            };
            let Some(rep_id) = pc_rec.args.get(2).and_then(P21Value::as_entity_ref) else {
                return Ok(None);
            };
            let Ok(rep_ent) = this.entity(rep_id) else {
                return Ok(None);
            };
            let Some(def_rep) = rep_ent.find_record("DEFINITIONAL_REPRESENTATION") else {
                return Ok(None);
            };
            let Some(c2_id) = extract_ref_list(def_rep.args.get(1)).into_iter().next() else {
                return Ok(None);
            };
            if let Some(c2) = this.decode_pcurve_2d(c2_id)? {
                return Ok(Some((surf_id, c2)));
            }
            Ok(None)
        })
    }

    fn decode_pcurve_2d(&mut self, id: u64) -> Result<Option<Curve2d>, StepError> {
        self.with_cycle_guard(id, |this| {
            let Ok(c2_ent) = this.entity(id) else {
                return Ok(None);
            };

            if let Some(tc) = c2_ent.find_record("TRIMMED_CURVE")
                && let Some(basis_id) = tc.args.get(1).and_then(P21Value::as_entity_ref)
            {
                return this.decode_pcurve_2d(basis_id);
            }

            if let Some(line) = c2_ent.find_record("LINE") {
                let (Some(p_id), Some(v_id)) = (
                    line.args.get(1).and_then(P21Value::as_entity_ref),
                    line.args.get(2).and_then(P21Value::as_entity_ref),
                ) else {
                    return Ok(None);
                };
                let p = this.decode_cartesian_point_raw(p_id)?;
                let v_ent = this.entity(v_id)?;
                let Some(vec_rec) = v_ent.find_record("VECTOR") else {
                    return Ok(None);
                };
                let Some(d_id) = vec_rec.args.get(1).and_then(P21Value::as_entity_ref) else {
                    return Ok(None);
                };
                let Some(mag) = vec_rec.args.get(2).and_then(P21Value::as_real) else {
                    return Ok(None);
                };
                let d_ent = this.entity(d_id)?;
                let Some(dir_rec) = d_ent.find_record("DIRECTION") else {
                    return Ok(None);
                };
                let Some(ratios) = dir_rec.args.get(1).and_then(P21Value::as_list) else {
                    return Ok(None);
                };
                if ratios.len() < 2 {
                    return Ok(None);
                }
                let (Some(dx), Some(dy)) = (ratios[0].as_real(), ratios[1].as_real()) else {
                    return Ok(None);
                };
                if let Ok(c2) = Curve2d::line([p[0], p[1]], [dx * mag, dy * mag]) {
                    return Ok(Some(c2));
                }
            } else if let Some(cir) = c2_ent.find_record("CIRCLE") {
                let Some(ax_id) = cir.args.get(1).and_then(P21Value::as_entity_ref) else {
                    return Ok(None);
                };
                let Some(radius) = cir
                    .args
                    .get(2)
                    .and_then(P21Value::as_real)
                    .filter(|r| r.is_finite() && *r > 0.0)
                else {
                    return Ok(None);
                };
                let Ok(ax_ent) = this.entity(ax_id) else {
                    return Ok(None);
                };
                let Some(ax_rec) = ax_ent
                    .find_record("AXIS2_PLACEMENT_2D")
                    .or_else(|| ax_ent.find_record("AXIS2_PLACEMENT_3D"))
                else {
                    return Ok(None);
                };
                let Some(loc_id) = ax_rec.args.get(1).and_then(P21Value::as_entity_ref) else {
                    return Ok(None);
                };
                let p = this.decode_cartesian_point_raw(loc_id)?;
                if let Ok(c2) = Curve2d::circle([p[0], p[1]], radius) {
                    return Ok(Some(c2));
                }
            } else if (c2_ent.find_record("B_SPLINE_CURVE").is_some()
                || c2_ent.find_record("B_SPLINE_CURVE_WITH_KNOTS").is_some())
                && let Ok(nc2) = this.decode_bspline_curve_2d(id, c2_ent)
            {
                return Ok(Some(Curve2d::Nurbs(nc2)));
            }
            Ok(None)
        })
    }

    fn decode_bspline_curve_2d(
        &mut self,
        id: u64,
        ent: &P21Entity,
    ) -> Result<NurbsCurve2d, StepError> {
        let (deg, pt_refs, mults, knots, knot_spec) =
            if let Some(base) = ent.find_record("B_SPLINE_CURVE") {
                let off = usize::from(
                    base.args.len() >= 6
                        && matches!(
                            base.args.first(),
                            Some(P21Value::String(_) | P21Value::Omitted)
                        ),
                );
                let deg = base
                    .args
                    .get(off)
                    .and_then(P21Value::as_integer)
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "2D B_SPLINE_CURVE missing valid degree".to_string(),
                    })?;
                let pts = extract_ref_list(base.args.get(off + 1));

                let (mults, knots, spec) =
                    if let Some(wk) = ent.find_record("B_SPLINE_CURVE_WITH_KNOTS") {
                        let wk_off = if wk.args.len() >= 9 { 6 } else { 0 };
                        let m = extract_usize_list(wk.args.get(wk_off))?;
                        let k = extract_real_list(wk.args.get(wk_off + 1))?;
                        let sp = wk
                            .args
                            .get(wk_off + 2)
                            .and_then(P21Value::as_enum)
                            .map_or(StepKnotSpec::Unspecified, StepKnotSpec::from_step_enum);
                        (m, k, sp)
                    } else {
                        (Vec::new(), Vec::new(), infer_implicit_knot_spec(ent, false))
                    };
                (deg, pts, mults, knots, spec)
            } else if let Some(wk) = ent.find_record("B_SPLINE_CURVE_WITH_KNOTS") {
                let deg = wk
                    .args
                    .get(1)
                    .and_then(P21Value::as_integer)
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "2D B_SPLINE_CURVE_WITH_KNOTS missing valid degree".to_string(),
                    })?;
                let pts = extract_ref_list(wk.args.get(2));
                let mults = extract_usize_list(wk.args.get(6))?;
                let knots = extract_real_list(wk.args.get(7))?;
                let spec = wk
                    .args
                    .get(8)
                    .and_then(P21Value::as_enum)
                    .map_or(StepKnotSpec::Unspecified, StepKnotSpec::from_step_enum);
                (deg, pts, mults, knots, spec)
            } else {
                return Err(StepError::InvalidEntity {
                    id,
                    message: "missing 2D B_SPLINE_CURVE record".to_string(),
                });
            };

        let mut points_3d = Vec::with_capacity(pt_refs.len());
        for pid in pt_refs {
            let coords = self.decode_cartesian_point_raw(pid)?;
            points_3d.push([coords[0], coords[1], 0.0]);
        }

        let weights = if let Some(rat) = ent.find_record("RATIONAL_B_SPLINE_CURVE") {
            Some(extract_real_list(rat.args.first())?)
        } else {
            None
        };

        let nc3 = normalize_step_nurbs_curve(&StepNurbsCurveSpec {
            degree: deg,
            points: &points_3d,
            weights: weights.as_deref(),
            knot_multiplicities: &mults,
            knots: &knots,
            knot_spec,
        })?;
        let ctrl_2d: Vec<[f64; 3]> = nc3
            .control_points()
            .iter()
            .map(|&[wx, wy, _, w]| [wx, wy, w])
            .collect();
        Ok(NurbsCurve2d::new(
            nc3.degree(),
            nc3.knots().to_vec(),
            ctrl_2d,
        )?)
    }

    fn decode_axis1_placement(&mut self, id: u64) -> Result<([f64; 3], [f64; 3]), StepError> {
        self.with_cycle_guard(id, |this| {
            let ent = this.entity(id)?;
            if let Some(ax1) = ent.find_record("AXIS1_PLACEMENT") {
                let loc_id = ax1
                    .args
                    .get(1)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "AXIS1_PLACEMENT missing location ref".to_string(),
                    })?;
                let origin = this.decode_cartesian_point(loc_id)?;
                let axis = match ax1.args.get(2).and_then(P21Value::as_entity_ref) {
                    Some(dir_id) => this.decode_direction(dir_id)?,
                    None => [0.0, 0.0, 1.0],
                };
                return Ok((origin, axis));
            }
            if ent.find_record("AXIS2_PLACEMENT_3D").is_some() {
                let pl = this.decode_axis2_placement(id)?;
                let (origin, z_axis, _) = pl.to_axis2();
                return Ok((origin, z_axis));
            }
            Err(StepError::InvalidEntity {
                id,
                message: "expected AXIS1_PLACEMENT".to_string(),
            })
        })
    }

    fn decode_surface(&mut self, id: u64) -> Result<Surface, StepError> {
        if let Some(cached) = self.surface_cache.get(&id) {
            return Ok(cached.clone());
        }
        self.with_cycle_guard(id, |this| {
            let ent = this.entity(id)?;
            let surf = if let Some(pl_rec) = ent.find_record("PLANE") {
                let ax_id = pl_rec
                    .args
                    .get(1)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "PLANE missing position ref".to_string(),
                    })?;
                let pl = this.decode_axis2_placement(ax_id)?;
                let (origin, z_axis, x_axis) = pl.to_axis2();
                Surface::plane_with_u(origin, z_axis, x_axis)?
            } else if let Some(cyl) = ent.find_record("CYLINDRICAL_SURFACE") {
                let ax_id = cyl
                    .args
                    .get(1)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "CYLINDRICAL_SURFACE missing position ref".to_string(),
                    })?;
                let radius = cyl
                    .args
                    .get(2)
                    .and_then(P21Value::as_real)
                    .filter(|r| r.is_finite() && *r > 0.0)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "CYLINDRICAL_SURFACE missing positive radius".to_string(),
                    })?;
                let pl = this.decode_axis2_placement(ax_id)?;
                let (origin, z_axis, x_axis) = pl.to_axis2();
                Surface::cylinder(origin, z_axis, Some(x_axis), radius * this.unit_scale)?
            } else if let Some(cone) = ent.find_record("CONICAL_SURFACE") {
                let ax_id = cone
                    .args
                    .get(1)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "CONICAL_SURFACE missing position ref".to_string(),
                    })?;
                let radius = cone
                    .args
                    .get(2)
                    .and_then(P21Value::as_real)
                    .filter(|r| r.is_finite() && *r >= 0.0)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "CONICAL_SURFACE has negative or non-finite radius".to_string(),
                    })?;
                let semi_raw = cone
                    .args
                    .get(3)
                    .and_then(P21Value::as_real)
                    .filter(|a| a.is_finite())
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "CONICAL_SURFACE missing semi_angle".to_string(),
                    })?;
                let pl = this.decode_axis2_placement(ax_id)?;
                let (origin, z_axis, x_axis) = pl.to_axis2();
                let r_scaled = radius * this.unit_scale;
                let semi = semi_raw * this.angle_scale;
                if semi.abs() <= 1e-12 || semi.abs() >= FRAC_PI_2 - 1e-12 {
                    return Err(StepError::InvalidEntity {
                        id,
                        message: format!("CONICAL_SURFACE semi_angle {semi} out of (0, pi/2)"),
                    });
                }
                let pos_semi = semi.abs();
                let offset = if r_scaled == 0.0 {
                    0.0
                } else {
                    r_scaled / pos_semi.tan()
                };
                let (apex, cone_axis) = if semi > 0.0 {
                    (
                        [
                            origin[0] - z_axis[0] * offset,
                            origin[1] - z_axis[1] * offset,
                            origin[2] - z_axis[2] * offset,
                        ],
                        z_axis,
                    )
                } else {
                    (
                        [
                            origin[0] + z_axis[0] * offset,
                            origin[1] + z_axis[1] * offset,
                            origin[2] + z_axis[2] * offset,
                        ],
                        [-z_axis[0], -z_axis[1], -z_axis[2]],
                    )
                };
                Surface::cone(apex, cone_axis, Some(x_axis), pos_semi)?
            } else if let Some(sph) = ent.find_record("SPHERICAL_SURFACE") {
                let ax_id = sph
                    .args
                    .get(1)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "SPHERICAL_SURFACE missing position ref".to_string(),
                    })?;
                let radius = sph
                    .args
                    .get(2)
                    .and_then(P21Value::as_real)
                    .filter(|r| r.is_finite() && *r > 0.0)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "SPHERICAL_SURFACE missing positive radius".to_string(),
                    })?;
                let pl = this.decode_axis2_placement(ax_id)?;
                let (origin, z_axis, x_axis) = pl.to_axis2();
                Surface::sphere(origin, z_axis, Some(x_axis), radius * this.unit_scale)?
            } else if let Some(tor) = ent.find_record("TOROIDAL_SURFACE") {
                let ax_id = tor
                    .args
                    .get(1)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "TOROIDAL_SURFACE missing position ref".to_string(),
                    })?;
                let major = tor
                    .args
                    .get(2)
                    .and_then(P21Value::as_real)
                    .filter(|r| r.is_finite() && *r > 0.0)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "TOROIDAL_SURFACE missing positive major_radius".to_string(),
                    })?;
                let minor = tor
                    .args
                    .get(3)
                    .and_then(P21Value::as_real)
                    .filter(|r| r.is_finite() && *r > 0.0)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "TOROIDAL_SURFACE missing positive minor_radius".to_string(),
                    })?;
                let pl = this.decode_axis2_placement(ax_id)?;
                let (origin, z_axis, x_axis) = pl.to_axis2();
                Surface::torus(
                    origin,
                    z_axis,
                    Some(x_axis),
                    major * this.unit_scale,
                    minor * this.unit_scale,
                )?
            } else if ent.find_record("B_SPLINE_SURFACE").is_some()
                || ent.find_record("B_SPLINE_SURFACE_WITH_KNOTS").is_some()
            {
                let ns = this.decode_bspline_surface(id, ent)?;
                Surface::Nurbs(ns)
            } else if let Some(ext) = ent.find_record("SURFACE_OF_LINEAR_EXTRUSION") {
                let curve_id = ext
                    .args
                    .get(1)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "SURFACE_OF_LINEAR_EXTRUSION missing swept_curve ref".to_string(),
                    })?;
                let vec_id = ext
                    .args
                    .get(2)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "SURFACE_OF_LINEAR_EXTRUSION missing extrusion_axis ref"
                            .to_string(),
                    })?;
                let dec_curve = this.decode_curve(curve_id)?;
                let (ext_dir, ext_mag) = this.decode_vector(vec_id)?;
                let profile_nc = curve_to_nurbs(&dec_curve.curve, 1.0 * this.unit_scale)?;
                let ns = NurbsSurface::extrude_curve(&profile_nc, ext_dir, ext_mag)?;
                Surface::Nurbs(ns)
            } else if let Some(rev) = ent.find_record("SURFACE_OF_REVOLUTION") {
                let curve_id = rev
                    .args
                    .get(1)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "SURFACE_OF_REVOLUTION missing swept_curve ref".to_string(),
                    })?;
                let ax_id = rev
                    .args
                    .get(2)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "SURFACE_OF_REVOLUTION missing axis_position ref".to_string(),
                    })?;
                let dec_curve = this.decode_curve(curve_id)?;
                let (axis_origin, axis_dir) = this.decode_axis1_placement(ax_id)?;
                let profile_nc = curve_to_nurbs(&dec_curve.curve, 1.0 * this.unit_scale)?;
                let ns = NurbsSurface::revolve_curve(&profile_nc, axis_origin, axis_dir, TAU)?;
                Surface::Nurbs(ns)
            } else if let Some(off) = ent.find_record("OFFSET_SURFACE") {
                let basis_id = off
                    .args
                    .get(1)
                    .and_then(P21Value::as_entity_ref)
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "OFFSET_SURFACE missing basis_surface ref".to_string(),
                    })?;
                let dist = off
                    .args
                    .get(2)
                    .and_then(P21Value::as_real)
                    .filter(|d| d.is_finite())
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "OFFSET_SURFACE missing finite distance".to_string(),
                    })?;
                let basis = this.decode_surface(basis_id)?;
                basis.offset(dist * this.unit_scale)?
            } else {
                let kind = ent.records().first().map_or("EMPTY", |r| r.name.as_str());
                return Err(StepError::Unsupported(format!(
                    "unsupported STEP surface #{id} ({kind})"
                )));
            };
            this.surface_cache.insert(id, surf.clone());
            Ok(surf)
        })
    }

    fn decode_bspline_surface(
        &mut self,
        id: u64,
        ent: &P21Entity,
    ) -> Result<cadr::nurbs::NurbsSurface, StepError> {
        let (deg_u, deg_v, grid_refs, u_mults, v_mults, u_knots, v_knots, knot_spec) =
            if let Some(base) = ent.find_record("B_SPLINE_SURFACE") {
                let off = usize::from(
                    base.args.len() >= 8
                        && matches!(
                            base.args.first(),
                            Some(P21Value::String(_) | P21Value::Omitted)
                        ),
                );
                let du = base
                    .args
                    .get(off)
                    .and_then(P21Value::as_integer)
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "B_SPLINE_SURFACE missing u_degree".to_string(),
                    })?;
                let dv = base
                    .args
                    .get(off + 1)
                    .and_then(P21Value::as_integer)
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "B_SPLINE_SURFACE missing v_degree".to_string(),
                    })?;
                let grid = extract_2d_ref_list(base.args.get(off + 2))?;

                let (um, vm, uk, vk, sp) =
                    if let Some(wk) = ent.find_record("B_SPLINE_SURFACE_WITH_KNOTS") {
                        let wk_off = if wk.args.len() >= 13 { 8 } else { 0 };
                        let um = extract_usize_list(wk.args.get(wk_off))?;
                        let vm = extract_usize_list(wk.args.get(wk_off + 1))?;
                        let uk = extract_real_list(wk.args.get(wk_off + 2))?;
                        let vk = extract_real_list(wk.args.get(wk_off + 3))?;
                        let sp = wk
                            .args
                            .get(wk_off + 4)
                            .and_then(P21Value::as_enum)
                            .map_or(StepKnotSpec::Unspecified, StepKnotSpec::from_step_enum);
                        (um, vm, uk, vk, sp)
                    } else {
                        (
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            infer_implicit_knot_spec(ent, true),
                        )
                    };
                (du, dv, grid, um, vm, uk, vk, sp)
            } else if let Some(wk) = ent.find_record("B_SPLINE_SURFACE_WITH_KNOTS") {
                let du = wk
                    .args
                    .get(1)
                    .and_then(P21Value::as_integer)
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "B_SPLINE_SURFACE_WITH_KNOTS missing u_degree".to_string(),
                    })?;
                let dv = wk
                    .args
                    .get(2)
                    .and_then(P21Value::as_integer)
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| StepError::InvalidEntity {
                        id,
                        message: "B_SPLINE_SURFACE_WITH_KNOTS missing v_degree".to_string(),
                    })?;
                let grid = extract_2d_ref_list(wk.args.get(3))?;
                let um = extract_usize_list(wk.args.get(8))?;
                let vm = extract_usize_list(wk.args.get(9))?;
                let uk = extract_real_list(wk.args.get(10))?;
                let vk = extract_real_list(wk.args.get(11))?;
                let sp = wk
                    .args
                    .get(12)
                    .and_then(P21Value::as_enum)
                    .map_or(StepKnotSpec::Unspecified, StepKnotSpec::from_step_enum);
                (du, dv, grid, um, vm, uk, vk, sp)
            } else {
                return Err(StepError::InvalidEntity {
                    id,
                    message: "missing B_SPLINE_SURFACE record".to_string(),
                });
            };

        let num_u = grid_refs.len();
        let num_v = grid_refs.first().map_or(0, Vec::len);
        if num_u == 0 || num_v == 0 || grid_refs.iter().any(|row| row.len() != num_v) {
            return Err(StepError::InvalidEntity {
                id,
                message: "B_SPLINE_SURFACE control point grid is empty or ragged".to_string(),
            });
        }
        let mut points = Vec::with_capacity(num_u * num_v);
        for row in grid_refs {
            for pid in row {
                points.push(self.decode_cartesian_point(pid)?);
            }
        }

        let weights = if let Some(rat) = ent.find_record("RATIONAL_B_SPLINE_SURFACE") {
            let w_rows = extract_2d_real_list(rat.args.first())?;
            if w_rows.len() != num_u || w_rows.iter().any(|r| r.len() != num_v) {
                return Err(StepError::InvalidEntity {
                    id,
                    message: "RATIONAL_B_SPLINE_SURFACE weights grid shape mismatch".to_string(),
                });
            }
            Some(w_rows.into_iter().flatten().collect::<Vec<f64>>())
        } else {
            None
        };

        normalize_step_nurbs_surface(&StepNurbsSurfaceSpec {
            degree_u: deg_u,
            degree_v: deg_v,
            num_u,
            num_v,
            points: &points,
            weights: weights.as_deref(),
            u_multiplicities: &u_mults,
            u_knots: &u_knots,
            v_multiplicities: &v_mults,
            v_knots: &v_knots,
            knot_spec,
        })
    }

    fn decode_assemblies(
        &mut self,
        step_body_to_indices: &BTreeMap<u64, Vec<usize>>,
    ) -> Result<(), StepError> {
        let mut pd_to_reps: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        let mut rep_to_pd: BTreeMap<u64, u64> = BTreeMap::new();
        let mut pds_to_def: BTreeMap<u64, u64> = BTreeMap::new();
        let mut pd_to_name: BTreeMap<u64, String> = BTreeMap::new();

        for (&id, ent) in &self.p21.entities {
            if let Some(pds) = ent.find_record("PRODUCT_DEFINITION_SHAPE")
                && let Some(def_id) = pds.args.get(2).and_then(P21Value::as_entity_ref)
            {
                pds_to_def.insert(id, def_id);
            }
            if ent.find_record("PRODUCT_DEFINITION").is_some() {
                let name = self
                    .resolve_product_definition_name(ent)
                    .unwrap_or_else(|| "part".to_string());
                pd_to_name.insert(id, name);
            }
        }

        for ent in self.p21.entities.values() {
            let Some(sdr) = ent.find_record("SHAPE_DEFINITION_REPRESENTATION") else {
                continue;
            };
            let Some(pds_id) = sdr.args.first().and_then(P21Value::as_entity_ref) else {
                continue;
            };
            let Some(rep_id) = sdr.args.get(1).and_then(P21Value::as_entity_ref) else {
                continue;
            };
            if let Some(&pd_id) = pds_to_def.get(&pds_id) {
                pd_to_reps.entry(pd_id).or_default().push(rep_id);
                rep_to_pd.insert(rep_id, pd_id);
            }
        }

        // Map rep_id -> body_index via items inside SHAPE_REPRESENTATION.
        let mut rep_to_bodies: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for (&rep_id, ent) in &self.p21.entities {
            for rec in ent.records() {
                if rec.name.contains("SHAPE_REPRESENTATION")
                    && let Some(items) = rec.args.get(1).and_then(P21Value::as_list)
                {
                    let mut list = Vec::new();
                    for item in items {
                        if let Some(item_id) = item.as_entity_ref()
                            && let Some(idxs) = step_body_to_indices.get(&item_id)
                        {
                            list.extend_from_slice(idxs);
                        }
                    }
                    if !list.is_empty() {
                        rep_to_bodies.insert(rep_id, list);
                    }
                }
            }
        }

        // Map NAUO id -> (parent_pd, child_pd, name).
        let mut nauos: BTreeMap<u64, (u64, u64, String)> = BTreeMap::new();
        for (&id, ent) in &self.p21.entities {
            let Some(nauo) = ent.find_record("NEXT_ASSEMBLY_USAGE_OCCURRENCE") else {
                continue;
            };
            let parent_pd = nauo
                .args
                .get(3)
                .and_then(P21Value::as_entity_ref)
                .ok_or_else(|| StepError::InvalidEntity {
                    id,
                    message: "NEXT_ASSEMBLY_USAGE_OCCURRENCE missing relating_product_definition"
                        .to_string(),
                })?;
            let child_pd = nauo
                .args
                .get(4)
                .and_then(P21Value::as_entity_ref)
                .ok_or_else(|| StepError::InvalidEntity {
                    id,
                    message: "NEXT_ASSEMBLY_USAGE_OCCURRENCE missing related_product_definition"
                        .to_string(),
                })?;
            let name = nauo
                .args
                .get(1)
                .and_then(P21Value::as_string)
                .filter(|s| !s.is_empty())
                .or_else(|| pd_to_name.get(&child_pd).map(String::as_str))
                .unwrap_or("instance")
                .to_string();
            nauos.insert(id, (parent_pd, child_pd, name));
        }

        // Map NAUO id -> StepPlacement via CONTEXT_DEPENDENT_SHAPE_REPRESENTATION.
        let mut nauo_placements: BTreeMap<u64, StepPlacement> = BTreeMap::new();
        for ent in self.p21.entities.values() {
            let Some(cdsr) = ent.find_record("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION") else {
                continue;
            };
            let Some(rel_id) = cdsr.args.first().and_then(P21Value::as_entity_ref) else {
                continue;
            };
            let Some(pds_id) = cdsr.args.get(1).and_then(P21Value::as_entity_ref) else {
                continue;
            };
            let Some(&nauo_id) = pds_to_def.get(&pds_id) else {
                continue;
            };
            let Some(&(parent_pd, child_pd, _)) = nauos.get(&nauo_id) else {
                continue;
            };

            let rel_ent = self.entity(rel_id)?;
            let Some(rrwt) = rel_ent.find_record("REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION")
            else {
                continue;
            };
            let rr = rel_ent.find_record("REPRESENTATION_RELATIONSHIP");
            let (rep1_id, rep2_id, xform_id) = if let Some(rr_rec) = rr {
                let r1 = rr_rec.args.get(2).and_then(P21Value::as_entity_ref);
                let r2 = rr_rec.args.get(3).and_then(P21Value::as_entity_ref);
                let xf = rrwt.args.first().and_then(P21Value::as_entity_ref);
                (r1, r2, xf)
            } else {
                let r1 = rrwt.args.get(2).and_then(P21Value::as_entity_ref);
                let r2 = rrwt.args.get(3).and_then(P21Value::as_entity_ref);
                let xf = rrwt.args.get(4).and_then(P21Value::as_entity_ref);
                (r1, r2, xf)
            };

            let Some(xf_id) = xform_id else {
                continue;
            };
            let xf_ent = self.entity(xf_id)?;
            let Some(idt) = xf_ent.find_record("ITEM_DEFINED_TRANSFORMATION") else {
                continue;
            };
            let ax1_id = idt
                .args
                .get(2)
                .and_then(P21Value::as_entity_ref)
                .ok_or_else(|| StepError::InvalidEntity {
                    id: xf_id,
                    message: "ITEM_DEFINED_TRANSFORMATION missing transform_item_1".to_string(),
                })?;
            let ax2_id = idt
                .args
                .get(3)
                .and_then(P21Value::as_entity_ref)
                .ok_or_else(|| StepError::InvalidEntity {
                    id: xf_id,
                    message: "ITEM_DEFINED_TRANSFORMATION missing transform_item_2".to_string(),
                })?;
            let t1 = self.decode_axis2_placement(ax1_id)?;
            let t2 = self.decode_axis2_placement(ax2_id)?;

            // Determine parent/child ordering of rep_1 and rep_2.
            let rep1_is_parent = rep1_id.is_some_and(|r| rep_to_pd.get(&r) == Some(&parent_pd))
                && rep2_id.is_some_and(|r| rep_to_pd.get(&r) == Some(&child_pd));
            let placement = if rep1_is_parent {
                t1.compose(&t2.inverse_rigid())
            } else {
                t2.compose(&t1.inverse_rigid())
            };
            nauo_placements.insert(nauo_id, placement);
        }

        if !nauos.is_empty() {
            let mut children_of: BTreeMap<u64, Vec<(u64, u64, String, StepPlacement)>> =
                BTreeMap::new();
            let mut all_parents: BTreeSet<u64> = BTreeSet::new();
            let mut all_children: BTreeSet<u64> = BTreeSet::new();

            for (&nauo_id, &(parent_pd, child_pd, ref name)) in &nauos {
                all_parents.insert(parent_pd);
                all_children.insert(child_pd);
                let pl = nauo_placements
                    .get(&nauo_id)
                    .copied()
                    .unwrap_or_else(StepPlacement::identity);
                children_of.entry(parent_pd).or_default().push((
                    nauo_id,
                    child_pd,
                    name.clone(),
                    pl,
                ));
            }

            let roots: Vec<u64> = all_parents.difference(&all_children).copied().collect();
            if roots.is_empty()
                && let Some(&cyc) = all_parents.iter().next()
            {
                return Err(StepError::CyclicReference(cyc));
            }

            let lookup = AssemblyLookup {
                children_of: &children_of,
                pd_to_reps: &pd_to_reps,
                rep_to_bodies: &rep_to_bodies,
            };
            let mut state = AssemblyWalkState {
                active_pds: BTreeSet::new(),
                body_occurrences: BTreeMap::new(),
            };
            let mut assembly_roots = Vec::with_capacity(roots.len());
            for root_pd in roots {
                let root_name = pd_to_name
                    .get(&root_pd)
                    .cloned()
                    .unwrap_or_else(|| "assembly".to_string());
                let node = build_assembly_subtree(
                    root_pd,
                    root_name,
                    StepPlacement::identity(),
                    StepPlacement::identity(),
                    &lookup,
                    &mut state,
                )?;
                assembly_roots.push(node);
            }
            self.assembly = assembly_roots;

            assign_unique_body_placements(&mut self.bodies, state.body_occurrences);
            return Ok(());
        }

        // Check MAPPED_ITEM placements inside SHAPE_REPRESENTATION if no NAUO tree was found.
        let mut mapped_nodes: Vec<StepAssemblyNode> = Vec::new();
        let mut mapped_occurrences: BTreeMap<usize, Vec<StepPlacement>> = BTreeMap::new();
        for ent in self.p21.entities.values() {
            let Some(mi) = ent.find_record("MAPPED_ITEM") else {
                continue;
            };
            let Some(src_id) = mi.args.get(1).and_then(P21Value::as_entity_ref) else {
                continue;
            };
            let Some(tgt_ax_id) = mi.args.get(2).and_then(P21Value::as_entity_ref) else {
                continue;
            };
            let Ok(src_ent) = self.entity(src_id) else {
                continue;
            };
            let Some(rmap) = src_ent.find_record("REPRESENTATION_MAP") else {
                continue;
            };
            let Some(orig_ax_id) = rmap.args.first().and_then(P21Value::as_entity_ref) else {
                continue;
            };
            let Some(mapped_rep_id) = rmap.args.get(1).and_then(P21Value::as_entity_ref) else {
                continue;
            };
            let Some(body_idxs) = rep_to_bodies.get(&mapped_rep_id) else {
                continue;
            };
            let Some(&b_idx) = body_idxs.first() else {
                continue;
            };
            let t_orig = self.decode_axis2_placement(orig_ax_id)?;
            let t_tgt = self.decode_axis2_placement(tgt_ax_id)?;
            let placement = t_tgt.compose(&t_orig.inverse_rigid());
            let name = mi
                .args
                .first()
                .and_then(P21Value::as_string)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| self.bodies.get(b_idx).map_or("part", |b| b.name.as_str()))
                .to_string();
            mapped_occurrences.entry(b_idx).or_default().push(placement);
            mapped_nodes.push(StepAssemblyNode {
                name,
                body_index: Some(b_idx),
                placement,
                children: Vec::new(),
            });
        }
        if !mapped_nodes.is_empty() {
            assign_unique_body_placements(&mut self.bodies, mapped_occurrences);
            self.assembly = mapped_nodes;
            return Ok(());
        }

        // Fallback: create flat assembly nodes per body.
        self.assembly = self
            .bodies
            .iter()
            .enumerate()
            .map(|(idx, b)| StepAssemblyNode {
                name: b.name.clone(),
                body_index: Some(idx),
                placement: b.placement,
                children: Vec::new(),
            })
            .collect();
        Ok(())
    }

    fn decode_pmi_annotations(&mut self) {
        // Pre-index GEOMETRIC_ITEM_SPECIFIC_USAGE (identified_item -> zero-based face indices).
        let mut item_face_indices: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for ent in self.p21.entities.values() {
            let Some(gisu) = ent.find_record("GEOMETRIC_ITEM_SPECIFIC_USAGE") else {
                continue;
            };
            let Some(ident_id) = gisu.args.get(2).and_then(P21Value::as_entity_ref) else {
                continue;
            };
            let Some(face_step_id) = gisu.args.get(4).and_then(P21Value::as_entity_ref) else {
                continue;
            };
            if let Some(&face_idx) = self.step_face_to_index.get(&face_step_id) {
                let list = item_face_indices.entry(ident_id).or_default();
                if !list.contains(&face_idx) {
                    list.push(face_idx);
                }
            }
        }

        // Pre-index DIMENSIONAL_CHARACTERISTIC_REPRESENTATION -> numeric length value.
        let mut dim_values: BTreeMap<u64, f64> = BTreeMap::new();
        for ent in self.p21.entities.values() {
            let Some(dcr) = ent.find_record("DIMENSIONAL_CHARACTERISTIC_REPRESENTATION") else {
                continue;
            };
            let Some(dim_id) = dcr.args.first().and_then(P21Value::as_entity_ref) else {
                continue;
            };
            let Some(rep_id) = dcr.args.get(1).and_then(P21Value::as_entity_ref) else {
                continue;
            };
            if let Some(val) = self.extract_dimension_rep_value(rep_id) {
                dim_values.insert(dim_id, val);
            }
        }

        // Pre-index datum labels by entity id for GEOMETRIC_TOLERANCE_WITH_DATUM_REFERENCE lookup.
        let mut datum_labels: BTreeMap<u64, String> = BTreeMap::new();
        for (&id, ent) in &self.p21.entities {
            if let Some(df) = ent.find_record("DATUM_FEATURE") {
                let lbl = df
                    .args
                    .first()
                    .and_then(P21Value::as_string)
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if !lbl.is_empty() {
                    datum_labels.insert(id, lbl);
                }
            } else if let Some(d) = ent.find_record("DATUM") {
                let lbl = d
                    .args
                    .get(4)
                    .and_then(P21Value::as_string)
                    .filter(|s| !s.is_empty())
                    .or_else(|| d.args.first().and_then(P21Value::as_string))
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if !lbl.is_empty() {
                    datum_labels.insert(id, lbl);
                }
            }
        }

        for (&id, ent) in &self.p21.entities {
            if let Some(gt_rec) = find_geometric_tolerance_record(ent) {
                let entity_type = geometric_tolerance_type_name(ent, gt_rec);
                let name = gt_rec
                    .args
                    .first()
                    .and_then(P21Value::as_string)
                    .unwrap_or("")
                    .to_string();
                let description = gt_rec
                    .args
                    .get(1)
                    .and_then(P21Value::as_string)
                    .unwrap_or("")
                    .to_string();
                let value = gt_rec
                    .args
                    .get(2)
                    .and_then(|v| self.extract_length_measure_value(v));
                let mut datum_refs = Vec::new();
                if let Some(dwdr) = ent.find_record("GEOMETRIC_TOLERANCE_WITH_DATUM_REFERENCE") {
                    for dref_id in extract_ref_list(dwdr.args.first()) {
                        let mut seen = BTreeSet::new();
                        self.collect_datum_labels(
                            dref_id,
                            &datum_labels,
                            &mut seen,
                            &mut datum_refs,
                        );
                    }
                }
                let sa_id = gt_rec.args.get(3).and_then(P21Value::as_entity_ref);
                let face_indices = sa_id
                    .and_then(|sid| item_face_indices.get(&sid))
                    .cloned()
                    .unwrap_or_default();
                let modifier = ent
                    .find_record("MODIFIED_GEOMETRIC_TOLERANCE")
                    .and_then(|m| m.args.first())
                    .and_then(P21Value::as_enum)
                    .map(|kw| match kw {
                        "MAXIMUM_MATERIAL_REQUIREMENT" => "MMC".to_string(),
                        "LEAST_MATERIAL_REQUIREMENT" => "LMC".to_string(),
                        "REGARDLESS_OF_FEATURE_SIZE" => "RFS".to_string(),
                        other => other.to_string(),
                    });
                self.pmi_annotations.push(StepPmiAnnotation {
                    kind: StepPmiKind::GeometricTolerance,
                    entity_type,
                    name,
                    description,
                    value,
                    datum_refs,
                    face_indices,
                    modifier,
                });
            } else if let Some(df) = ent.find_record("DATUM_FEATURE") {
                let name = df
                    .args
                    .first()
                    .and_then(P21Value::as_string)
                    .unwrap_or("")
                    .to_string();
                let description = df
                    .args
                    .get(1)
                    .and_then(P21Value::as_string)
                    .unwrap_or("")
                    .to_string();
                let face_indices = item_face_indices.get(&id).cloned().unwrap_or_default();
                self.pmi_annotations.push(StepPmiAnnotation {
                    kind: StepPmiKind::DatumFeature,
                    entity_type: "DATUM_FEATURE".to_string(),
                    name,
                    description,
                    value: None,
                    datum_refs: Vec::new(),
                    face_indices,
                    modifier: None,
                });
            } else if let Some(ds) = ent
                .find_record("DIMENSIONAL_SIZE")
                .or_else(|| ent.find_record("DIMENSIONAL_LOCATION"))
            {
                let entity_type = ds.name.clone();
                let name = ds
                    .args
                    .get(1)
                    .and_then(P21Value::as_string)
                    .filter(|s| !s.is_empty())
                    .or_else(|| ds.args.first().and_then(P21Value::as_string))
                    .unwrap_or("")
                    .to_string();
                let sa_id = ds.args.first().and_then(P21Value::as_entity_ref);
                let description = sa_id
                    .and_then(|sa| self.entity(sa).ok())
                    .and_then(|sa_ent| sa_ent.find_record("SHAPE_ASPECT"))
                    .and_then(|sa| sa.args.get(1))
                    .and_then(P21Value::as_string)
                    .unwrap_or("")
                    .to_string();
                let value = dim_values.get(&id).copied().or_else(|| {
                    ds.args
                        .get(2)
                        .and_then(|v| self.extract_length_measure_value(v))
                });
                let face_indices = sa_id
                    .and_then(|sid| item_face_indices.get(&sid))
                    .cloned()
                    .unwrap_or_default();
                self.pmi_annotations.push(StepPmiAnnotation {
                    kind: StepPmiKind::DimensionalSize,
                    entity_type,
                    name,
                    description,
                    value,
                    datum_refs: Vec::new(),
                    face_indices,
                    modifier: None,
                });
            } else if let Some(dc) = ent.find_record("DRAUGHTING_CALLOUT") {
                let name = dc
                    .args
                    .first()
                    .and_then(P21Value::as_string)
                    .unwrap_or("")
                    .to_string();
                let mut texts = Vec::new();
                for item_id in extract_ref_list(dc.args.get(1)) {
                    let mut seen = BTreeSet::new();
                    self.collect_callout_texts(item_id, &mut seen, &mut texts);
                }
                let description = texts.join(" ");
                self.pmi_annotations.push(StepPmiAnnotation {
                    kind: StepPmiKind::DraughtingCallout,
                    entity_type: "DRAUGHTING_CALLOUT".to_string(),
                    name,
                    description,
                    value: None,
                    datum_refs: Vec::new(),
                    face_indices: Vec::new(),
                    modifier: None,
                });
            }
        }
    }

    fn decode_opaque_metadata(&mut self) {
        for comment in &self.p21.comments {
            if let Some(rest) = comment.strip_prefix("calibr-meta:")
                && let Some((kind, content)) = rest.split_once(':')
            {
                self.opaque_metadata.push(StepOpaqueMetadata {
                    kind: kind.to_string(),
                    content: content.to_string(),
                });
            } else {
                self.opaque_metadata.push(StepOpaqueMetadata {
                    kind: "comment".to_string(),
                    content: comment.clone(),
                });
            }
        }
        for extra in &self.p21.header.extra_records {
            self.opaque_metadata.push(StepOpaqueMetadata {
                kind: "header_record".to_string(),
                content: crate::p21::format_p21_record(extra),
            });
        }
    }

    fn extract_length_measure_value(&self, val: &P21Value) -> Option<f64> {
        if let Some(r) = val.as_real().filter(|v| v.is_finite()) {
            return Some(r * self.unit_scale);
        }
        let id = val.as_entity_ref()?;
        let ent = self.entity(id).ok()?;
        let rec = ent
            .find_record("LENGTH_MEASURE_WITH_UNIT")
            .or_else(|| ent.find_record("MEASURE_WITH_UNIT"))
            .or_else(|| ent.find_record("MEASURE_REPRESENTATION_ITEM"))?;
        let raw = rec
            .args
            .iter()
            .find_map(|a| a.as_real().filter(|v| v.is_finite()))?;
        Some(raw * self.unit_scale)
    }

    fn extract_dimension_rep_value(&self, rep_id: u64) -> Option<f64> {
        let rep_ent = self.entity(rep_id).ok()?;
        for rec in rep_ent.records() {
            if rec.name.contains("REPRESENTATION")
                && let Some(items) = rec.args.get(1).and_then(P21Value::as_list)
            {
                for item in items {
                    if let Some(v) = self.extract_length_measure_value(item) {
                        return Some(v);
                    }
                }
            }
        }
        None
    }

    fn collect_datum_labels(
        &self,
        id: u64,
        datum_labels: &BTreeMap<u64, String>,
        seen: &mut BTreeSet<u64>,
        out: &mut Vec<String>,
    ) {
        if !seen.insert(id) {
            return;
        }
        if let Some(lbl) = datum_labels.get(&id) {
            if !out.contains(lbl) {
                out.push(lbl.clone());
            }
            return;
        }
        let Ok(ent) = self.entity(id) else {
            return;
        };
        let mut refs = Vec::new();
        for rec in ent.records() {
            for arg in &rec.args {
                collect_entity_refs(arg, &mut refs);
            }
        }
        for r in refs {
            self.collect_datum_labels(r, datum_labels, seen, out);
        }
    }

    fn collect_callout_texts(&self, id: u64, seen: &mut BTreeSet<u64>, out: &mut Vec<String>) {
        if !seen.insert(id) {
            return;
        }
        let Ok(ent) = self.entity(id) else {
            return;
        };
        if let Some(tl) = ent
            .find_record("TEXT_LITERAL")
            .or_else(|| ent.find_record("TEXT_LITERAL_WITH_EXTENT"))
            .or_else(|| ent.find_record("TEXT_LITERAL_WITH_ASSOCIATED_CURVES"))
        {
            if let Some(txt) = tl.args.get(1).and_then(P21Value::as_string)
                && !txt.is_empty()
            {
                out.push(txt.to_string());
            }
            return;
        }
        if let Some(at) = ent.find_record("ANNOTATION_TEXT")
            && let Some(txt) = at
                .args
                .get(1)
                .and_then(P21Value::as_string)
                .or_else(|| at.args.first().and_then(P21Value::as_string))
            && !txt.is_empty()
        {
            out.push(txt.to_string());
            return;
        }
        let mut refs = Vec::new();
        for rec in ent.records() {
            for arg in &rec.args {
                collect_entity_refs(arg, &mut refs);
            }
        }
        for r in refs {
            self.collect_callout_texts(r, seen, out);
        }
    }
}

struct AssemblyLookup<'a> {
    children_of: &'a BTreeMap<u64, Vec<(u64, u64, String, StepPlacement)>>,
    pd_to_reps: &'a BTreeMap<u64, Vec<u64>>,
    rep_to_bodies: &'a BTreeMap<u64, Vec<usize>>,
}

struct AssemblyWalkState {
    active_pds: BTreeSet<u64>,
    body_occurrences: BTreeMap<usize, Vec<StepPlacement>>,
}

fn build_assembly_subtree(
    pd_id: u64,
    node_name: String,
    local_placement: StepPlacement,
    world_placement: StepPlacement,
    lookup: &AssemblyLookup<'_>,
    state: &mut AssemblyWalkState,
) -> Result<StepAssemblyNode, StepError> {
    if !state.active_pds.insert(pd_id) {
        return Err(StepError::CyclicReference(pd_id));
    }

    let mut children = Vec::new();
    if let Some(edges) = lookup.children_of.get(&pd_id) {
        for &(_, child_pd, ref child_name, child_local) in edges {
            let child_world = world_placement.compose(&child_local);
            let child_node = build_assembly_subtree(
                child_pd,
                child_name.clone(),
                child_local,
                child_world,
                lookup,
                state,
            )?;
            children.push(child_node);
        }
    }

    let mut body_index = None;
    if children.is_empty()
        && let Some(rep_ids) = lookup.pd_to_reps.get(&pd_id)
    {
        for rep_id in rep_ids {
            if let Some(b_idxs) = lookup.rep_to_bodies.get(rep_id)
                && let Some(&first_idx) = b_idxs.first()
            {
                body_index = Some(first_idx);
                state
                    .body_occurrences
                    .entry(first_idx)
                    .or_default()
                    .push(world_placement);
                break;
            }
        }
    }

    state.active_pds.remove(&pd_id);
    Ok(StepAssemblyNode {
        name: node_name,
        body_index,
        placement: local_placement,
        children,
    })
}

fn assign_unique_body_placements(
    bodies: &mut [StepBody],
    occurrences: BTreeMap<usize, Vec<StepPlacement>>,
) {
    for (body_idx, pls) in occurrences {
        if pls.len() == 1
            && let Some(body) = bodies.get_mut(body_idx)
        {
            body.placement = pls[0];
        }
    }
}

fn infer_implicit_knot_spec(ent: &P21Entity, is_surface: bool) -> StepKnotSpec {
    let (bezier, quasi, uniform) = if is_surface {
        ("BEZIER_SURFACE", "QUASI_UNIFORM_SURFACE", "UNIFORM_SURFACE")
    } else {
        ("BEZIER_CURVE", "QUASI_UNIFORM_CURVE", "UNIFORM_CURVE")
    };
    if ent.find_record(bezier).is_some() {
        StepKnotSpec::PiecewiseBezier
    } else if ent.find_record(quasi).is_some() {
        StepKnotSpec::QuasiUniform
    } else if ent.find_record(uniform).is_some() {
        StepKnotSpec::Uniform
    } else {
        StepKnotSpec::Unspecified
    }
}

fn collect_shell_face_colors(
    model: &BrepModel,
    shell_id: ShellId,
    all_colors: &BTreeMap<FaceId, StepRgb>,
    out: &mut BTreeMap<FaceId, StepRgb>,
) {
    if let Some(sh) = model.shells.get(shell_id) {
        for &fid in &sh.faces {
            if let Some(&rgb) = all_colors.get(&fid) {
                out.insert(fid, rgb);
            }
        }
    }
}

fn filter_face_colors_for_solid(
    model: &BrepModel,
    solid_id: SolidId,
    all_colors: &BTreeMap<FaceId, StepRgb>,
) -> BTreeMap<FaceId, StepRgb> {
    let mut out = BTreeMap::new();
    let Some(sol) = model.solids.get(solid_id) else {
        return out;
    };
    for sh_id in std::iter::once(sol.outer_shell).chain(sol.inner_shells.iter().copied()) {
        collect_shell_face_colors(model, sh_id, all_colors, &mut out);
    }
    out
}

fn filter_face_colors_for_shell(
    model: &BrepModel,
    shell_id: ShellId,
    all_colors: &BTreeMap<FaceId, StepRgb>,
) -> BTreeMap<FaceId, StepRgb> {
    let mut out = BTreeMap::new();
    collect_shell_face_colors(model, shell_id, all_colors, &mut out);
    out
}

fn pick_largest_loop_index(model: &BrepModel, bounds: &[DecodedBound]) -> usize {
    let mut best_idx = 0usize;
    let mut best_diag = -1.0_f64;
    for (idx, (_, ces)) in bounds.iter().enumerate() {
        let mut min_p = [f64::INFINITY; 3];
        let mut max_p = [f64::NEG_INFINITY; 3];
        for &(eid, _, _) in ces {
            if let Some(e) = model.edges.get(eid) {
                for vid in [e.start, e.end] {
                    if let Some(v) = model.vertices.get(vid) {
                        min_p = [
                            min_p[0].min(v.point[0]),
                            min_p[1].min(v.point[1]),
                            min_p[2].min(v.point[2]),
                        ];
                        max_p = [
                            max_p[0].max(v.point[0]),
                            max_p[1].max(v.point[1]),
                            max_p[2].max(v.point[2]),
                        ];
                    }
                }
            }
        }
        let diag = if min_p[0].is_finite() {
            norm3(sub3(max_p, min_p))
        } else {
            0.0
        };
        if diag > best_diag {
            best_diag = diag;
            best_idx = idx;
        }
    }
    best_idx
}

fn resolve_body_name(raw: &str, id: u64, rep_names: &BTreeMap<u64, String>) -> String {
    if !raw.is_empty() {
        raw.to_string()
    } else if let Some(n) = rep_names.get(&id) {
        n.clone()
    } else {
        format!("body_{id}")
    }
}

fn collect_entity_refs(val: &P21Value, out: &mut Vec<u64>) {
    match val {
        P21Value::EntityRef(id) => out.push(*id),
        P21Value::List(items) | P21Value::Typed { args: items, .. } => {
            for item in items {
                collect_entity_refs(item, out);
            }
        }
        _ => {}
    }
}

fn extract_ref_list(val: Option<&P21Value>) -> Vec<u64> {
    let Some(P21Value::List(items)) = val else {
        return Vec::new();
    };
    items.iter().filter_map(P21Value::as_entity_ref).collect()
}

fn extract_2d_ref_list(val: Option<&P21Value>) -> Result<Vec<Vec<u64>>, StepError> {
    let Some(P21Value::List(rows)) = val else {
        return Err(StepError::InvalidEntity {
            id: 0,
            message: "expected 2D list of entity references".to_string(),
        });
    };
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let P21Value::List(cols) = row else {
            return Err(StepError::InvalidEntity {
                id: 0,
                message: "expected nested list in 2D entity reference grid".to_string(),
            });
        };
        let mut r = Vec::with_capacity(cols.len());
        for c in cols {
            let pid = c.as_entity_ref().ok_or_else(|| StepError::InvalidEntity {
                id: 0,
                message: "expected #id inside 2D control point grid".to_string(),
            })?;
            r.push(pid);
        }
        out.push(r);
    }
    Ok(out)
}

fn extract_usize_list(val: Option<&P21Value>) -> Result<Vec<usize>, StepError> {
    let Some(P21Value::List(items)) = val else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let v = item
            .as_integer()
            .and_then(|i| usize::try_from(i).ok())
            .ok_or_else(|| StepError::InvalidEntity {
                id: 0,
                message: "expected non-negative integer in knot multiplicity list".to_string(),
            })?;
        out.push(v);
    }
    Ok(out)
}

fn extract_real_list(val: Option<&P21Value>) -> Result<Vec<f64>, StepError> {
    let Some(P21Value::List(items)) = val else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let v =
            item.as_real()
                .filter(|r| r.is_finite())
                .ok_or_else(|| StepError::InvalidEntity {
                    id: 0,
                    message: "expected finite real value in B-spline list".to_string(),
                })?;
        out.push(v);
    }
    Ok(out)
}

fn extract_2d_real_list(val: Option<&P21Value>) -> Result<Vec<Vec<f64>>, StepError> {
    let Some(P21Value::List(rows)) = val else {
        return Err(StepError::InvalidEntity {
            id: 0,
            message: "expected 2D list of real weights".to_string(),
        });
    };
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        out.push(extract_real_list(Some(row))?);
    }
    Ok(out)
}

fn predefined_color_rgb(name: &str) -> Option<StepRgb> {
    match name.to_ascii_lowercase().as_str() {
        "red" => Some(StepRgb::new(1.0, 0.0, 0.0)),
        "green" => Some(StepRgb::new(0.0, 1.0, 0.0)),
        "blue" => Some(StepRgb::new(0.0, 0.0, 1.0)),
        "yellow" => Some(StepRgb::new(1.0, 1.0, 0.0)),
        "magenta" => Some(StepRgb::new(1.0, 0.0, 1.0)),
        "cyan" => Some(StepRgb::new(0.0, 1.0, 1.0)),
        "white" => Some(StepRgb::new(1.0, 1.0, 1.0)),
        "black" => Some(StepRgb::new(0.0, 0.0, 0.0)),
        _ => None,
    }
}

fn si_prefix_factor(prefix: &str) -> f64 {
    match prefix {
        "EXA" => 1e18,
        "PETA" => 1e15,
        "TERA" => 1e12,
        "GIGA" => 1e9,
        "MEGA" => 1e6,
        "KILO" => 1e3,
        "HECTO" => 1e2,
        "DECA" => 1e1,
        "DECI" => 1e-1,
        "CENTI" => 1e-2,
        "MILLI" => 1e-3,
        "MICRO" => 1e-6,
        "NANO" => 1e-9,
        "PICO" => 1e-12,
        "FEMTO" => 1e-15,
        "ATTO" => 1e-18,
        _ => 1.0,
    }
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn curve_to_nurbs(curve: &Curve, default_line_len: f64) -> Result<NurbsCurve, StepError> {
    match curve {
        Curve::Nurbs(nc) => Ok(nc.clone()),
        Curve::Line { origin, dir } => {
            let p1 = add3(*origin, scale3(*dir, default_line_len));
            Ok(NurbsCurve::from_cartesian_weights(
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                &[*origin, p1],
                &[1.0, 1.0],
            )?)
        }
        Curve::Circle {
            center,
            axis,
            ref_dir,
            radius,
        } => {
            let y_axis = cross3(*axis, *ref_dir);
            Ok(NurbsCurve::circle_arc(
                *center, *ref_dir, y_axis, *radius, 0.0, TAU,
            )?)
        }
        Curve::Ellipse {
            center,
            axis,
            major_dir,
            major_radius,
            minor_radius,
        } => {
            let minor_dir = cross3(*axis, *major_dir);
            let unit_circle = NurbsCurve::circle_arc(
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                1.0,
                0.0,
                TAU,
            )?;
            let mut ctrl_pts = Vec::with_capacity(unit_circle.num_control_points());
            for &[wx, wy, _, w] in unit_circle.control_points() {
                let x = wx / w;
                let y = wy / w;
                let pt = add3(
                    *center,
                    add3(
                        scale3(*major_dir, *major_radius * x),
                        scale3(minor_dir, *minor_radius * y),
                    ),
                );
                ctrl_pts.push([pt[0] * w, pt[1] * w, pt[2] * w, w]);
            }
            Ok(NurbsCurve::new(
                unit_circle.degree(),
                unit_circle.knots().to_vec(),
                ctrl_pts,
            )?)
        }
    }
}

fn find_geometric_tolerance_record(ent: &P21Entity) -> Option<&crate::p21::P21Record> {
    if let Some(rec) = ent.find_record("GEOMETRIC_TOLERANCE") {
        return Some(rec);
    }
    ent.records().iter().find(|r| {
        matches!(
            r.name.as_str(),
            "FLATNESS_TOLERANCE"
                | "STRAIGHTNESS_TOLERANCE"
                | "ROUNDNESS_TOLERANCE"
                | "CYLINDRICITY_TOLERANCE"
                | "LINE_PROFILE_TOLERANCE"
                | "SURFACE_PROFILE_TOLERANCE"
                | "PARALLELISM_TOLERANCE"
                | "PERPENDICULARITY_TOLERANCE"
                | "ANGULARITY_TOLERANCE"
                | "POSITION_TOLERANCE"
                | "CONCENTRICITY_TOLERANCE"
                | "COAXIALITY_TOLERANCE"
                | "SYMMETRY_TOLERANCE"
                | "CIRCULAR_RUNOUT_TOLERANCE"
                | "TOTAL_RUNOUT_TOLERANCE"
        )
    })
}

fn geometric_tolerance_type_name(ent: &P21Entity, fallback: &crate::p21::P21Record) -> String {
    for rec in ent.records() {
        if rec.name.ends_with("_TOLERANCE")
            && rec.name != "GEOMETRIC_TOLERANCE"
            && rec.name != "MODIFIED_GEOMETRIC_TOLERANCE"
            && rec.name != "UNEQUALLY_DISPOSED_GEOMETRIC_TOLERANCE"
        {
            return rec.name.clone();
        }
    }
    fallback.name.clone()
}

fn default_ortho_x(z: [f64; 3]) -> [f64; 3] {
    let seed = if z[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let x = cross3(seed, z);
    let len = norm3(x);
    if len > 1e-15 {
        [x[0] / len, x[1] / len, x[2] / len]
    } else {
        [1.0, 0.0, 0.0]
    }
}
