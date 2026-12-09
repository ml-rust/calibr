//! Deterministic AP214/AP242 ISO 10303-21 Part-21 STEP exporter.

use std::collections::BTreeMap;

use cadr::brep::{BrepModel, Curve, EdgeId, FaceId, LoopId, ShellId, SolidId, Surface, VertexId};
use cadr::nurbs::{NurbsCurve, NurbsSurface};

use crate::error::StepError;
use crate::model::{
    StepAssemblyNode, StepBody, StepBodyKind, StepExportConfig, StepLengthUnit, StepOpaqueMetadata,
    StepPlacement, StepPmiAnnotation, StepPmiKind, StepProtocol, StepRgb,
};
use crate::nurbs_norm::{compress_knots_to_step, slice_nurbs_curve_to_range};
use crate::p21::{P21Entity, P21File, P21Header, P21Record, P21Value, parse_p21_record, write_p21};

type EmittedBody = (u64, bool, BTreeMap<FaceId, u64>, Vec<u64>);

/// Exports a single closed `solid` from `model` as an ISO 10303-21 STEP AP214/AP242 string.
pub fn export_solid_step(
    model: &BrepModel,
    solid: SolidId,
    cfg: &StepExportConfig,
) -> Result<String, StepError> {
    if !model.solids.contains(solid) {
        return Err(StepError::Export(format!(
            "solid {solid:?} does not exist in BrepModel"
        )));
    }
    let body = StepBody {
        name: cfg.name.clone(),
        kind: StepBodyKind::ClosedSolid(solid),
        color: None,
        face_colors: BTreeMap::new(),
        placement: StepPlacement::identity(),
    };
    export_step(model, &[body], cfg)
}

/// Exports one or more [`StepBody`] items from `model` as a deterministic STEP AP214/AP242 string.
pub fn export_step(
    model: &BrepModel,
    bodies: &[StepBody],
    cfg: &StepExportConfig,
) -> Result<String, StepError> {
    if bodies.is_empty() {
        return Err(StepError::Export(
            "cannot export STEP with zero bodies".to_string(),
        ));
    }

    let mut exp = Exporter::new(model, cfg);
    let (prod_ctx_id, pd_ctx_id, geom_ctx_id, len_unit_id) = exp.emit_header_contexts();

    let needs_assembly = bodies.len() > 1 || bodies.iter().any(|b| !b.placement.is_identity(1e-12));
    let mut styled_items: Vec<u64> = Vec::new();
    let mut child_entries: Vec<(u64, u64, &StepBody, bool, Vec<u64>)> =
        Vec::with_capacity(bodies.len());

    for body in bodies {
        let (shape_item_id, is_solid, face_step_map, body_faces) = exp.emit_body(body)?;
        if let Some(rgb) = body.color {
            let si = exp.emit_styled_item(shape_item_id, rgb);
            styled_items.push(si);
        }
        for (&fid, &rgb) in &body.face_colors {
            if let Some(&face_step_id) = face_step_map.get(&fid) {
                let si = exp.emit_styled_item(face_step_id, rgb);
                styled_items.push(si);
            }
        }
        child_entries.push((shape_item_id, geom_ctx_id, body, is_solid, body_faces));
    }

    if !styled_items.is_empty() {
        let styled_vals: Vec<P21Value> =
            styled_items.into_iter().map(P21Value::EntityRef).collect();
        exp.push_simple(
            "MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION",
            vec![
                P21Value::String(String::new()),
                P21Value::List(styled_vals),
                P21Value::EntityRef(geom_ctx_id),
            ],
        );
    }

    let mut ordered_faces: Vec<(u64, u64)> = Vec::new();
    let pmi_pds_id = if !needs_assembly {
        let Some((shape_id, ctx_id, body, is_solid, body_faces)) = child_entries.into_iter().next()
        else {
            return Err(StepError::Export("missing exported body entry".to_string()));
        };
        let (_, body_pds_id, body_rep_id) = exp.emit_body_shape_representation(
            body,
            shape_id,
            ctx_id,
            prod_ctx_id,
            pd_ctx_id,
            is_solid,
        )?;
        ordered_faces.extend(body_faces.into_iter().map(|fid| (fid, body_rep_id)));
        body_pds_id
    } else {
        let root_pd = exp.emit_product_chain(&cfg.name, prod_ctx_id, pd_ctx_id);
        let root_pds = exp.push_simple(
            "PRODUCT_DEFINITION_SHAPE",
            vec![
                P21Value::String(String::new()),
                P21Value::Omitted,
                P21Value::EntityRef(root_pd),
            ],
        );
        let root_origin = exp.emit_axis2([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?;
        let mut root_items = vec![P21Value::EntityRef(root_origin)];

        let mut placed_records: Vec<(u64, u64, &StepBody, u64)> =
            Vec::with_capacity(child_entries.len());
        for (shape_id, ctx_id, body, is_solid, body_faces) in child_entries {
            let (child_pd, _, child_rep) = exp.emit_body_shape_representation(
                body,
                shape_id,
                ctx_id,
                prod_ctx_id,
                pd_ctx_id,
                is_solid,
            )?;
            ordered_faces.extend(body_faces.into_iter().map(|fid| (fid, child_rep)));

            let (p_origin, p_z, p_x) = body.placement.to_axis2();
            let s_origin = [
                p_origin[0] * exp.unit_scale,
                p_origin[1] * exp.unit_scale,
                p_origin[2] * exp.unit_scale,
            ];
            let placed_ax = exp.emit_axis2(s_origin, p_z, p_x)?;
            root_items.push(P21Value::EntityRef(placed_ax));
            placed_records.push((child_pd, child_rep, body, placed_ax));
        }

        let root_rep = exp.push_simple(
            "SHAPE_REPRESENTATION",
            vec![
                P21Value::String(cfg.name.clone()),
                P21Value::List(root_items),
                P21Value::EntityRef(geom_ctx_id),
            ],
        );
        exp.push_simple(
            "SHAPE_DEFINITION_REPRESENTATION",
            vec![P21Value::EntityRef(root_pds), P21Value::EntityRef(root_rep)],
        );

        for (idx, (child_pd, child_rep, body, placed_ax)) in placed_records.into_iter().enumerate()
        {
            let child_origin = exp.emit_axis2([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?;
            let nauo_id = exp.push_simple(
                "NEXT_ASSEMBLY_USAGE_OCCURRENCE",
                vec![
                    P21Value::String(format!("NAUO_{}", idx + 1)),
                    P21Value::String(body.name.clone()),
                    P21Value::String(String::new()),
                    P21Value::EntityRef(root_pd),
                    P21Value::EntityRef(child_pd),
                    P21Value::Omitted,
                ],
            );
            let nauo_pds = exp.push_simple(
                "PRODUCT_DEFINITION_SHAPE",
                vec![
                    P21Value::String(String::new()),
                    P21Value::Omitted,
                    P21Value::EntityRef(nauo_id),
                ],
            );
            let idt_id = exp.push_simple(
                "ITEM_DEFINED_TRANSFORMATION",
                vec![
                    P21Value::String(String::new()),
                    P21Value::String(String::new()),
                    P21Value::EntityRef(child_origin),
                    P21Value::EntityRef(placed_ax),
                ],
            );
            let rep_rel_id = exp.push_complex(vec![
                P21Record {
                    name: "REPRESENTATION_RELATIONSHIP".to_string(),
                    args: vec![
                        P21Value::String(String::new()),
                        P21Value::String(String::new()),
                        P21Value::EntityRef(child_rep),
                        P21Value::EntityRef(root_rep),
                    ],
                },
                P21Record {
                    name: "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION".to_string(),
                    args: vec![P21Value::EntityRef(idt_id)],
                },
                P21Record {
                    name: "SHAPE_REPRESENTATION_RELATIONSHIP".to_string(),
                    args: Vec::new(),
                },
            ]);
            exp.push_simple(
                "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION",
                vec![
                    P21Value::EntityRef(rep_rel_id),
                    P21Value::EntityRef(nauo_pds),
                ],
            );
        }
        root_pds
    };

    if cfg.protocol == StepProtocol::Ap242 && !cfg.pmi_annotations.is_empty() {
        exp.emit_pmi_annotations(
            &cfg.pmi_annotations,
            pmi_pds_id,
            len_unit_id,
            geom_ctx_id,
            &ordered_faces,
        )?;
    }

    Ok(write_p21(&exp.file))
}

/// Exports a multi-level nested STEP assembly hierarchy (`NEXT_ASSEMBLY_USAGE_OCCURRENCE` tree)
/// referencing `bodies` from `model` as a deterministic STEP AP214/AP242 string.
pub fn export_step_assembly(
    model: &BrepModel,
    bodies: &[StepBody],
    assembly: &[StepAssemblyNode],
    cfg: &StepExportConfig,
) -> Result<String, StepError> {
    if bodies.is_empty() {
        return Err(StepError::Export(
            "cannot export STEP with zero bodies".to_string(),
        ));
    }
    if assembly.is_empty() {
        return export_step(model, bodies, cfg);
    }

    let mut exp = Exporter::new(model, cfg);
    let (prod_ctx_id, pd_ctx_id, geom_ctx_id, len_unit_id) = exp.emit_header_contexts();

    let mut styled_items: Vec<u64> = Vec::new();
    let mut body_reps: Vec<(u64, u64, u64)> = Vec::with_capacity(bodies.len());
    let mut ordered_faces: Vec<(u64, u64)> = Vec::new();

    for body in bodies {
        let (shape_item_id, is_solid, face_step_map, body_faces) = exp.emit_body(body)?;
        if let Some(rgb) = body.color {
            let si = exp.emit_styled_item(shape_item_id, rgb);
            styled_items.push(si);
        }
        for (&fid, &rgb) in &body.face_colors {
            if let Some(&face_step_id) = face_step_map.get(&fid) {
                let si = exp.emit_styled_item(face_step_id, rgb);
                styled_items.push(si);
            }
        }
        let rep = exp.emit_body_shape_representation(
            body,
            shape_item_id,
            geom_ctx_id,
            prod_ctx_id,
            pd_ctx_id,
            is_solid,
        )?;
        ordered_faces.extend(body_faces.into_iter().map(|fid| (fid, rep.2)));
        body_reps.push(rep);
    }

    if !styled_items.is_empty() {
        let styled_vals: Vec<P21Value> =
            styled_items.into_iter().map(P21Value::EntityRef).collect();
        exp.push_simple(
            "MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION",
            vec![
                P21Value::String(String::new()),
                P21Value::List(styled_vals),
                P21Value::EntityRef(geom_ctx_id),
            ],
        );
    }

    let mut nauo_counter = 0usize;
    let (_, root_pds, _) = if assembly.len() == 1 {
        exp.emit_assembly_node(
            &assembly[0],
            &body_reps,
            prod_ctx_id,
            pd_ctx_id,
            geom_ctx_id,
            &mut nauo_counter,
        )?
    } else {
        let synthetic_root = StepAssemblyNode {
            name: cfg.name.clone(),
            body_index: None,
            placement: StepPlacement::identity(),
            children: assembly.to_vec(),
        };
        exp.emit_assembly_node(
            &synthetic_root,
            &body_reps,
            prod_ctx_id,
            pd_ctx_id,
            geom_ctx_id,
            &mut nauo_counter,
        )?
    };

    if cfg.protocol == StepProtocol::Ap242 && !cfg.pmi_annotations.is_empty() {
        exp.emit_pmi_annotations(
            &cfg.pmi_annotations,
            root_pds,
            len_unit_id,
            geom_ctx_id,
            &ordered_faces,
        )?;
    }

    Ok(write_p21(&exp.file))
}

struct Exporter<'a> {
    model: &'a BrepModel,
    cfg: &'a StepExportConfig,
    unit_scale: f64,
    next_id: u64,
    file: P21File,
    point_cache: BTreeMap<[u64; 3], u64>,
    dir_cache: BTreeMap<[u64; 3], u64>,
    vertex_cache: BTreeMap<VertexId, u64>,
    edge_cache: BTreeMap<EdgeId, u64>,
}

impl<'a> Exporter<'a> {
    fn new(model: &'a BrepModel, cfg: &'a StepExportConfig) -> Self {
        let (schema, desc) = match cfg.protocol {
            StepProtocol::Ap214 => ("AUTOMOTIVE_DESIGN", "STEP AP214"),
            StepProtocol::Ap242 => (
                "AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF_1_1_0",
                "STEP AP242",
            ),
        };
        let mut extra_records = Vec::new();
        let mut comments = Vec::new();
        for StepOpaqueMetadata { kind, content } in &cfg.opaque_metadata {
            if kind == "comment" {
                let trimmed = content.trim();
                if !trimmed.is_empty() {
                    comments.push(trimmed.to_string());
                }
            } else if kind == "header_record" {
                if let Ok(rec) = parse_p21_record(content.trim())
                    && !matches!(
                        rec.name.as_str(),
                        "FILE_DESCRIPTION" | "FILE_NAME" | "FILE_SCHEMA"
                    )
                {
                    extra_records.push(rec);
                } else {
                    comments.push(format!("calibr-meta:header_record:{content}"));
                }
            } else if !kind.is_empty() || !content.is_empty() {
                comments.push(format!("calibr-meta:{kind}:{content}"));
            }
        }

        let header = P21Header {
            descriptions: vec![desc.to_string()],
            implementation_level: "2;1".to_string(),
            name: cfg.name.clone(),
            time_stamp: "2026-01-01T00:00:00".to_string(),
            authors: vec![cfg.author.clone()],
            organizations: vec![cfg.organization.clone()],
            preprocessor_version: "Calibr STEP".to_string(),
            originating_system: "Calibr".to_string(),
            authorization: String::new(),
            schemas: vec![schema.to_string()],
            extra_records,
        };
        Self {
            model,
            cfg,
            unit_scale: cfg.unit.from_mm_scale(),
            next_id: 1,
            file: P21File {
                header,
                entities: BTreeMap::new(),
                comments,
            },
            point_cache: BTreeMap::new(),
            dir_cache: BTreeMap::new(),
            vertex_cache: BTreeMap::new(),
            edge_cache: BTreeMap::new(),
        }
    }

    fn push_simple(&mut self, name: &str, args: Vec<P21Value>) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.file.entities.insert(
            id,
            P21Entity::Simple(P21Record {
                name: name.to_string(),
                args,
            }),
        );
        id
    }

    fn push_complex(&mut self, recs: Vec<P21Record>) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.file.entities.insert(id, P21Entity::Complex(recs));
        id
    }

    fn emit_header_contexts(&mut self) -> (u64, u64, u64, u64) {
        let (app_desc, apd_schema, apd_year) = match self.cfg.protocol {
            StepProtocol::Ap214 => ("automotive design", "automotive_design", 2001_i64),
            StepProtocol::Ap242 => (
                "managed model based 3d engineering",
                "ap242_managed_model_based_3d_engineering_mim_lf",
                2013_i64,
            ),
        };
        let app_ctx_id = self.push_simple(
            "APPLICATION_CONTEXT",
            vec![P21Value::String(app_desc.to_string())],
        );
        self.push_simple(
            "APPLICATION_PROTOCOL_DEFINITION",
            vec![
                P21Value::String("international standard".to_string()),
                P21Value::String(apd_schema.to_string()),
                P21Value::Integer(apd_year),
                P21Value::EntityRef(app_ctx_id),
            ],
        );
        let prod_ctx_id = self.push_simple(
            "PRODUCT_CONTEXT",
            vec![
                P21Value::String(String::new()),
                P21Value::EntityRef(app_ctx_id),
                P21Value::String("mechanical".to_string()),
            ],
        );
        let pd_ctx_id = self.push_simple(
            "PRODUCT_DEFINITION_CONTEXT",
            vec![
                P21Value::String("part definition".to_string()),
                P21Value::EntityRef(app_ctx_id),
                P21Value::String("design".to_string()),
            ],
        );

        let len_unit_id = match self.cfg.unit {
            StepLengthUnit::Millimetre => self.emit_si_length_unit(Some("MILLI")),
            StepLengthUnit::Metre => self.emit_si_length_unit(None),
            StepLengthUnit::Inch => {
                let mm_id = self.emit_si_length_unit(Some("MILLI"));
                let dim_id = self.push_simple(
                    "DIMENSIONAL_EXPONENTS",
                    vec![
                        P21Value::Real(1.0),
                        P21Value::Real(0.0),
                        P21Value::Real(0.0),
                        P21Value::Real(0.0),
                        P21Value::Real(0.0),
                        P21Value::Real(0.0),
                        P21Value::Real(0.0),
                    ],
                );
                let mwu_id = self.push_simple(
                    "LENGTH_MEASURE_WITH_UNIT",
                    vec![
                        P21Value::Typed {
                            name: "LENGTH_MEASURE".to_string(),
                            args: vec![P21Value::Real(25.4)],
                        },
                        P21Value::EntityRef(mm_id),
                    ],
                );
                self.push_complex(vec![
                    P21Record {
                        name: "CONVERSION_BASED_UNIT".to_string(),
                        args: vec![
                            P21Value::String("INCH".to_string()),
                            P21Value::EntityRef(mwu_id),
                        ],
                    },
                    P21Record {
                        name: "LENGTH_UNIT".to_string(),
                        args: Vec::new(),
                    },
                    P21Record {
                        name: "NAMED_UNIT".to_string(),
                        args: vec![P21Value::EntityRef(dim_id)],
                    },
                ])
            }
        };

        let ang_unit_id = self.push_complex(vec![
            P21Record {
                name: "NAMED_UNIT".to_string(),
                args: vec![P21Value::Derived],
            },
            P21Record {
                name: "PLANE_ANGLE_UNIT".to_string(),
                args: Vec::new(),
            },
            P21Record {
                name: "SI_UNIT".to_string(),
                args: vec![P21Value::Omitted, P21Value::Enum("RADIAN".to_string())],
            },
        ]);
        let sang_unit_id = self.push_complex(vec![
            P21Record {
                name: "NAMED_UNIT".to_string(),
                args: vec![P21Value::Derived],
            },
            P21Record {
                name: "SOLID_ANGLE_UNIT".to_string(),
                args: Vec::new(),
            },
            P21Record {
                name: "SI_UNIT".to_string(),
                args: vec![P21Value::Omitted, P21Value::Enum("STERADIAN".to_string())],
            },
        ]);
        let unc_id = self.push_simple(
            "UNCERTAINTY_MEASURE_WITH_UNIT",
            vec![
                P21Value::Typed {
                    name: "LENGTH_MEASURE".to_string(),
                    args: vec![P21Value::Real(1e-7 * self.unit_scale)],
                },
                P21Value::EntityRef(len_unit_id),
                P21Value::String("distance_accuracy_value".to_string()),
                P21Value::String("confusion accuracy".to_string()),
            ],
        );
        let geom_ctx_id = self.push_complex(vec![
            P21Record {
                name: "GEOMETRIC_REPRESENTATION_CONTEXT".to_string(),
                args: vec![P21Value::Integer(3)],
            },
            P21Record {
                name: "GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT".to_string(),
                args: vec![P21Value::List(vec![P21Value::EntityRef(unc_id)])],
            },
            P21Record {
                name: "GLOBAL_UNIT_ASSIGNED_CONTEXT".to_string(),
                args: vec![P21Value::List(vec![
                    P21Value::EntityRef(len_unit_id),
                    P21Value::EntityRef(ang_unit_id),
                    P21Value::EntityRef(sang_unit_id),
                ])],
            },
            P21Record {
                name: "REPRESENTATION_CONTEXT".to_string(),
                args: vec![
                    P21Value::String(String::new()),
                    P21Value::String("3D".to_string()),
                ],
            },
        ]);
        (prod_ctx_id, pd_ctx_id, geom_ctx_id, len_unit_id)
    }

    fn emit_si_length_unit(&mut self, prefix: Option<&str>) -> u64 {
        let prefix_val = match prefix {
            Some(p) => P21Value::Enum(p.to_string()),
            None => P21Value::Omitted,
        };
        self.push_complex(vec![
            P21Record {
                name: "LENGTH_UNIT".to_string(),
                args: Vec::new(),
            },
            P21Record {
                name: "NAMED_UNIT".to_string(),
                args: vec![P21Value::Derived],
            },
            P21Record {
                name: "SI_UNIT".to_string(),
                args: vec![prefix_val, P21Value::Enum("METRE".to_string())],
            },
        ])
    }

    fn emit_assembly_node(
        &mut self,
        node: &StepAssemblyNode,
        body_reps: &[(u64, u64, u64)],
        prod_ctx_id: u64,
        pd_ctx_id: u64,
        geom_ctx_id: u64,
        nauo_counter: &mut usize,
    ) -> Result<(u64, u64, u64), StepError> {
        if node.children.is_empty() {
            let body_idx = node.body_index.ok_or_else(|| {
                StepError::Export(format!(
                    "leaf assembly node '{}' has neither children nor body_index",
                    node.name
                ))
            })?;
            let &rep = body_reps.get(body_idx).ok_or_else(|| {
                StepError::Export(format!(
                    "assembly node '{}' references out-of-range body_index {body_idx}",
                    node.name
                ))
            })?;
            return Ok(rep);
        }

        let sub_pd = self.emit_product_chain(&node.name, prod_ctx_id, pd_ctx_id);
        let sub_pds = self.push_simple(
            "PRODUCT_DEFINITION_SHAPE",
            vec![
                P21Value::String(String::new()),
                P21Value::Omitted,
                P21Value::EntityRef(sub_pd),
            ],
        );
        let sub_origin = self.emit_axis2([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?;
        let mut sub_items = vec![P21Value::EntityRef(sub_origin)];
        let mut child_records: Vec<(u64, u64, &str, u64)> = Vec::with_capacity(node.children.len());

        for child in &node.children {
            let (child_pd, _, child_rep) = self.emit_assembly_node(
                child,
                body_reps,
                prod_ctx_id,
                pd_ctx_id,
                geom_ctx_id,
                nauo_counter,
            )?;
            let (p_origin, p_z, p_x) = child.placement.to_axis2();
            let s_origin = [
                p_origin[0] * self.unit_scale,
                p_origin[1] * self.unit_scale,
                p_origin[2] * self.unit_scale,
            ];
            let placed_ax = self.emit_axis2(s_origin, p_z, p_x)?;
            sub_items.push(P21Value::EntityRef(placed_ax));
            child_records.push((child_pd, child_rep, child.name.as_str(), placed_ax));
        }

        let sub_rep = self.push_simple(
            "SHAPE_REPRESENTATION",
            vec![
                P21Value::String(node.name.clone()),
                P21Value::List(sub_items),
                P21Value::EntityRef(geom_ctx_id),
            ],
        );
        self.push_simple(
            "SHAPE_DEFINITION_REPRESENTATION",
            vec![P21Value::EntityRef(sub_pds), P21Value::EntityRef(sub_rep)],
        );

        for (child_pd, child_rep, child_name, placed_ax) in child_records {
            *nauo_counter += 1;
            let child_origin =
                self.emit_axis2([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?;
            let nauo_id = self.push_simple(
                "NEXT_ASSEMBLY_USAGE_OCCURRENCE",
                vec![
                    P21Value::String(format!("NAUO_{}", *nauo_counter)),
                    P21Value::String(child_name.to_string()),
                    P21Value::String(String::new()),
                    P21Value::EntityRef(sub_pd),
                    P21Value::EntityRef(child_pd),
                    P21Value::Omitted,
                ],
            );
            let nauo_pds = self.push_simple(
                "PRODUCT_DEFINITION_SHAPE",
                vec![
                    P21Value::String(String::new()),
                    P21Value::Omitted,
                    P21Value::EntityRef(nauo_id),
                ],
            );
            let idt_id = self.push_simple(
                "ITEM_DEFINED_TRANSFORMATION",
                vec![
                    P21Value::String(String::new()),
                    P21Value::String(String::new()),
                    P21Value::EntityRef(child_origin),
                    P21Value::EntityRef(placed_ax),
                ],
            );
            let rep_rel_id = self.push_complex(vec![
                P21Record {
                    name: "REPRESENTATION_RELATIONSHIP".to_string(),
                    args: vec![
                        P21Value::String(String::new()),
                        P21Value::String(String::new()),
                        P21Value::EntityRef(child_rep),
                        P21Value::EntityRef(sub_rep),
                    ],
                },
                P21Record {
                    name: "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION".to_string(),
                    args: vec![P21Value::EntityRef(idt_id)],
                },
                P21Record {
                    name: "SHAPE_REPRESENTATION_RELATIONSHIP".to_string(),
                    args: Vec::new(),
                },
            ]);
            self.push_simple(
                "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION",
                vec![
                    P21Value::EntityRef(rep_rel_id),
                    P21Value::EntityRef(nauo_pds),
                ],
            );
        }

        Ok((sub_pd, sub_pds, sub_rep))
    }

    fn emit_body_shape_representation(
        &mut self,
        body: &StepBody,
        shape_id: u64,
        ctx_id: u64,
        prod_ctx_id: u64,
        pd_ctx_id: u64,
        is_solid: bool,
    ) -> Result<(u64, u64, u64), StepError> {
        let pd_id = self.emit_product_chain(&body.name, prod_ctx_id, pd_ctx_id);
        let pds_id = self.push_simple(
            "PRODUCT_DEFINITION_SHAPE",
            vec![
                P21Value::String(String::new()),
                P21Value::Omitted,
                P21Value::EntityRef(pd_id),
            ],
        );
        let rep_name = if is_solid {
            "ADVANCED_BREP_SHAPE_REPRESENTATION"
        } else {
            "MANIFOLD_SURFACE_SHAPE_REPRESENTATION"
        };
        let origin_ax = self.emit_axis2([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?;
        let rep_id = self.push_simple(
            rep_name,
            vec![
                P21Value::String(body.name.clone()),
                P21Value::List(vec![
                    P21Value::EntityRef(shape_id),
                    P21Value::EntityRef(origin_ax),
                ]),
                P21Value::EntityRef(ctx_id),
            ],
        );
        self.push_simple(
            "SHAPE_DEFINITION_REPRESENTATION",
            vec![P21Value::EntityRef(pds_id), P21Value::EntityRef(rep_id)],
        );
        Ok((pd_id, pds_id, rep_id))
    }

    fn emit_pmi_face_anchors(
        &mut self,
        tag_prefix: &str,
        desc: &str,
        identified_item_id: u64,
        face_indices: &[usize],
        ordered_faces: &[(u64, u64)],
    ) -> Result<(), StepError> {
        for &face_idx in face_indices {
            let &(face_step_id, rep_id) = ordered_faces.get(face_idx).ok_or_else(|| {
                StepError::Export(format!(
                    "PMI annotation '{tag_prefix}' references face index {face_idx}, but {} exported faces exist",
                    ordered_faces.len()
                ))
            })?;
            self.push_simple(
                "GEOMETRIC_ITEM_SPECIFIC_USAGE",
                vec![
                    P21Value::String(format!("{tag_prefix}_FACE_{face_idx}")),
                    P21Value::String(desc.to_string()),
                    P21Value::EntityRef(identified_item_id),
                    P21Value::EntityRef(rep_id),
                    P21Value::EntityRef(face_step_id),
                ],
            );
        }
        Ok(())
    }

    fn emit_pmi_annotations(
        &mut self,
        annotations: &[StepPmiAnnotation],
        pds_id: u64,
        len_unit_id: u64,
        geom_ctx_id: u64,
        ordered_faces: &[(u64, u64)],
    ) -> Result<(), StepError> {
        let mut datum_entity_map: BTreeMap<String, u64> = BTreeMap::new();
        for ann in annotations {
            if ann.kind == StepPmiKind::DatumFeature {
                let df_id = self.push_simple(
                    "DATUM_FEATURE",
                    vec![
                        P21Value::String(ann.name.clone()),
                        P21Value::String(ann.description.clone()),
                        P21Value::EntityRef(pds_id),
                        P21Value::Enum("T".to_string()),
                    ],
                );
                let tag = if ann.name.trim().is_empty() {
                    "DATUM".to_string()
                } else {
                    format!("DATUM_{}", ann.name.trim())
                };
                self.emit_pmi_face_anchors(
                    &tag,
                    &ann.description,
                    df_id,
                    &ann.face_indices,
                    ordered_faces,
                )?;
                if !ann.name.is_empty() {
                    datum_entity_map.entry(ann.name.clone()).or_insert(df_id);
                }
            }
        }

        for ann in annotations {
            match ann.kind {
                StepPmiKind::DatumFeature => {}
                StepPmiKind::GeometricTolerance => {
                    let mod_enum = pmi_modifier_to_step_enum(ann.modifier.as_deref())?;
                    let mag_val = if let Some(v) = ann.value {
                        if !v.is_finite() {
                            return Err(StepError::Export(format!(
                                "PMI tolerance '{}' has non-finite value",
                                ann.name
                            )));
                        }
                        let mwu_id = self.push_simple(
                            "LENGTH_MEASURE_WITH_UNIT",
                            vec![
                                P21Value::Typed {
                                    name: "LENGTH_MEASURE".to_string(),
                                    args: vec![P21Value::Real(v * self.unit_scale)],
                                },
                                P21Value::EntityRef(len_unit_id),
                            ],
                        );
                        P21Value::EntityRef(mwu_id)
                    } else {
                        P21Value::Omitted
                    };
                    let sa_id = self.push_simple(
                        "SHAPE_ASPECT",
                        vec![
                            P21Value::String(ann.name.clone()),
                            P21Value::String(ann.description.clone()),
                            P21Value::EntityRef(pds_id),
                            P21Value::Enum("T".to_string()),
                        ],
                    );
                    let tag = if ann.name.trim().is_empty() {
                        "TOL".to_string()
                    } else {
                        ann.name.trim().to_string()
                    };
                    self.emit_pmi_face_anchors(
                        &tag,
                        &ann.description,
                        sa_id,
                        &ann.face_indices,
                        ordered_faces,
                    )?;
                    let entity_name = if ann.entity_type.is_empty() {
                        "GEOMETRIC_TOLERANCE"
                    } else {
                        ann.entity_type.as_str()
                    };
                    if ann.datum_refs.is_empty() && mod_enum.is_none() {
                        self.push_simple(
                            entity_name,
                            vec![
                                P21Value::String(ann.name.clone()),
                                P21Value::String(ann.description.clone()),
                                mag_val,
                                P21Value::EntityRef(sa_id),
                            ],
                        );
                    } else {
                        let mut recs = vec![P21Record {
                            name: "GEOMETRIC_TOLERANCE".to_string(),
                            args: vec![
                                P21Value::String(ann.name.clone()),
                                P21Value::String(ann.description.clone()),
                                mag_val,
                                P21Value::EntityRef(sa_id),
                            ],
                        }];
                        if entity_name != "GEOMETRIC_TOLERANCE" {
                            recs.push(P21Record {
                                name: entity_name.to_string(),
                                args: Vec::new(),
                            });
                        }
                        if !ann.datum_refs.is_empty() {
                            let mut dref_ids = Vec::with_capacity(ann.datum_refs.len());
                            for dlabel in &ann.datum_refs {
                                let d_id = if let Some(&existing) = datum_entity_map.get(dlabel) {
                                    existing
                                } else {
                                    let created = self.push_simple(
                                        "DATUM",
                                        vec![
                                            P21Value::String(dlabel.clone()),
                                            P21Value::String(String::new()),
                                            P21Value::EntityRef(pds_id),
                                            P21Value::Enum("T".to_string()),
                                            P21Value::String(dlabel.clone()),
                                        ],
                                    );
                                    datum_entity_map.insert(dlabel.clone(), created);
                                    created
                                };
                                dref_ids.push(P21Value::EntityRef(d_id));
                            }
                            recs.push(P21Record {
                                name: "GEOMETRIC_TOLERANCE_WITH_DATUM_REFERENCE".to_string(),
                                args: vec![P21Value::List(dref_ids)],
                            });
                        }
                        if let Some(mod_kw) = mod_enum {
                            recs.push(P21Record {
                                name: "MODIFIED_GEOMETRIC_TOLERANCE".to_string(),
                                args: vec![P21Value::Enum(mod_kw.to_string())],
                            });
                        }
                        self.push_complex(recs);
                    }
                }
                StepPmiKind::DimensionalSize => {
                    let sa_id = self.push_simple(
                        "SHAPE_ASPECT",
                        vec![
                            P21Value::String(ann.name.clone()),
                            P21Value::String(ann.description.clone()),
                            P21Value::EntityRef(pds_id),
                            P21Value::Enum("T".to_string()),
                        ],
                    );
                    let tag = if ann.name.trim().is_empty() {
                        "DIM".to_string()
                    } else {
                        ann.name.trim().to_string()
                    };
                    self.emit_pmi_face_anchors(
                        &tag,
                        &ann.description,
                        sa_id,
                        &ann.face_indices,
                        ordered_faces,
                    )?;
                    let dim_type = if ann.entity_type == "DIMENSIONAL_LOCATION" {
                        "DIMENSIONAL_LOCATION"
                    } else {
                        "DIMENSIONAL_SIZE"
                    };
                    let ds_id = self.push_simple(
                        dim_type,
                        vec![
                            P21Value::EntityRef(sa_id),
                            P21Value::String(ann.name.clone()),
                        ],
                    );
                    if let Some(v) = ann.value {
                        if !v.is_finite() {
                            return Err(StepError::Export(format!(
                                "PMI dimension '{}' has non-finite value",
                                ann.name
                            )));
                        }
                        let mwu_id = self.push_simple(
                            "LENGTH_MEASURE_WITH_UNIT",
                            vec![
                                P21Value::Typed {
                                    name: "LENGTH_MEASURE".to_string(),
                                    args: vec![P21Value::Real(v * self.unit_scale)],
                                },
                                P21Value::EntityRef(len_unit_id),
                            ],
                        );
                        let sdr_id = self.push_simple(
                            "SHAPE_DIMENSION_REPRESENTATION",
                            vec![
                                P21Value::String(ann.name.clone()),
                                P21Value::List(vec![P21Value::EntityRef(mwu_id)]),
                                P21Value::EntityRef(geom_ctx_id),
                            ],
                        );
                        self.push_simple(
                            "DIMENSIONAL_CHARACTERISTIC_REPRESENTATION",
                            vec![P21Value::EntityRef(ds_id), P21Value::EntityRef(sdr_id)],
                        );
                    }
                }
                StepPmiKind::DraughtingCallout => {
                    let origin_ax =
                        self.emit_axis2([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?;
                    let txt_id = self.push_simple(
                        "TEXT_LITERAL",
                        vec![
                            P21Value::String(ann.name.clone()),
                            P21Value::String(ann.description.clone()),
                            P21Value::EntityRef(origin_ax),
                            P21Value::String("center".to_string()),
                            P21Value::Enum("RIGHT".to_string()),
                            P21Value::Omitted,
                        ],
                    );
                    self.push_simple(
                        "DRAUGHTING_CALLOUT",
                        vec![
                            P21Value::String(ann.name.clone()),
                            P21Value::List(vec![P21Value::EntityRef(txt_id)]),
                        ],
                    );
                }
            }
        }
        Ok(())
    }

    fn emit_product_chain(&mut self, name: &str, prod_ctx: u64, pd_ctx: u64) -> u64 {
        let prod_id = self.push_simple(
            "PRODUCT",
            vec![
                P21Value::String(name.to_string()),
                P21Value::String(name.to_string()),
                P21Value::String(String::new()),
                P21Value::List(vec![P21Value::EntityRef(prod_ctx)]),
            ],
        );
        let pdf_id = self.push_simple(
            "PRODUCT_DEFINITION_FORMATION",
            vec![
                P21Value::String("1".to_string()),
                P21Value::String(String::new()),
                P21Value::EntityRef(prod_id),
            ],
        );
        self.push_simple(
            "PRODUCT_DEFINITION",
            vec![
                P21Value::String("design".to_string()),
                P21Value::String(String::new()),
                P21Value::EntityRef(pdf_id),
                P21Value::EntityRef(pd_ctx),
            ],
        )
    }

    fn emit_styled_item(&mut self, target_step_id: u64, rgb: StepRgb) -> u64 {
        let col_id = self.push_simple(
            "COLOUR_RGB",
            vec![
                P21Value::String(String::new()),
                P21Value::Real(rgb.r),
                P21Value::Real(rgb.g),
                P21Value::Real(rgb.b),
            ],
        );
        let fasc_id = self.push_simple(
            "FILL_AREA_STYLE_COLOUR",
            vec![P21Value::String(String::new()), P21Value::EntityRef(col_id)],
        );
        let fas_id = self.push_simple(
            "FILL_AREA_STYLE",
            vec![
                P21Value::String(String::new()),
                P21Value::List(vec![P21Value::EntityRef(fasc_id)]),
            ],
        );
        let ssfa_id =
            self.push_simple("SURFACE_STYLE_FILL_AREA", vec![P21Value::EntityRef(fas_id)]);
        let sss_id = self.push_simple(
            "SURFACE_SIDE_STYLE",
            vec![
                P21Value::String(String::new()),
                P21Value::List(vec![P21Value::EntityRef(ssfa_id)]),
            ],
        );
        let ssu_id = self.push_simple(
            "SURFACE_STYLE_USAGE",
            vec![
                P21Value::Enum("BOTH".to_string()),
                P21Value::EntityRef(sss_id),
            ],
        );
        let psa_id = self.push_simple(
            "PRESENTATION_STYLE_ASSIGNMENT",
            vec![P21Value::List(vec![P21Value::EntityRef(ssu_id)])],
        );
        self.push_simple(
            "STYLED_ITEM",
            vec![
                P21Value::String(String::new()),
                P21Value::List(vec![P21Value::EntityRef(psa_id)]),
                P21Value::EntityRef(target_step_id),
            ],
        )
    }

    fn emit_body(&mut self, body: &StepBody) -> Result<EmittedBody, StepError> {
        let mut face_step_map = BTreeMap::new();
        let mut ordered_faces = Vec::new();
        match body.kind {
            StepBodyKind::ClosedSolid(solid_id) => {
                let solid = self
                    .model
                    .solids
                    .get(solid_id)
                    .ok_or_else(|| StepError::Export(format!("missing solid {solid_id:?}")))?;
                let outer_sh_step = self.emit_shell(
                    solid.outer_shell,
                    "CLOSED_SHELL",
                    &mut face_step_map,
                    &mut ordered_faces,
                )?;
                if solid.inner_shells.is_empty() {
                    let msb = self.push_simple(
                        "MANIFOLD_SOLID_BREP",
                        vec![
                            P21Value::String(body.name.clone()),
                            P21Value::EntityRef(outer_sh_step),
                        ],
                    );
                    Ok((msb, true, face_step_map, ordered_faces))
                } else {
                    let mut void_ids = Vec::with_capacity(solid.inner_shells.len());
                    for &void_sh in &solid.inner_shells {
                        let sh_step = self.emit_shell(
                            void_sh,
                            "CLOSED_SHELL",
                            &mut face_step_map,
                            &mut ordered_faces,
                        )?;
                        let ocs = self.push_simple(
                            "ORIENTED_CLOSED_SHELL",
                            vec![
                                P21Value::String(String::new()),
                                P21Value::Derived,
                                P21Value::EntityRef(sh_step),
                                P21Value::Enum("T".to_string()),
                            ],
                        );
                        void_ids.push(P21Value::EntityRef(ocs));
                    }
                    let bwv = self.push_simple(
                        "BREP_WITH_VOIDS",
                        vec![
                            P21Value::String(body.name.clone()),
                            P21Value::EntityRef(outer_sh_step),
                            P21Value::List(void_ids),
                        ],
                    );
                    Ok((bwv, true, face_step_map, ordered_faces))
                }
            }
            StepBodyKind::OpenSurface(shell_id) => {
                let open_sh_step = self.emit_shell(
                    shell_id,
                    "OPEN_SHELL",
                    &mut face_step_map,
                    &mut ordered_faces,
                )?;
                let sbsm = self.push_simple(
                    "SHELL_BASED_SURFACE_MODEL",
                    vec![
                        P21Value::String(body.name.clone()),
                        P21Value::List(vec![P21Value::EntityRef(open_sh_step)]),
                    ],
                );
                Ok((sbsm, false, face_step_map, ordered_faces))
            }
        }
    }

    fn emit_shell(
        &mut self,
        shell_id: ShellId,
        kind: &str,
        face_step_map: &mut BTreeMap<FaceId, u64>,
        ordered_faces: &mut Vec<u64>,
    ) -> Result<u64, StepError> {
        let shell = self
            .model
            .shells
            .get(shell_id)
            .ok_or_else(|| StepError::Export(format!("missing shell {shell_id:?}")))?;
        let mut face_refs = Vec::with_capacity(shell.faces.len());
        for &fid in &shell.faces {
            let f_step = self.emit_face(fid)?;
            face_step_map.insert(fid, f_step);
            ordered_faces.push(f_step);
            face_refs.push(P21Value::EntityRef(f_step));
        }
        Ok(self.push_simple(
            kind,
            vec![P21Value::String(String::new()), P21Value::List(face_refs)],
        ))
    }

    fn emit_face(&mut self, fid: FaceId) -> Result<u64, StepError> {
        let face = self
            .model
            .faces
            .get(fid)
            .ok_or_else(|| StepError::Export(format!("missing face {fid:?}")))?;
        let mut bound_refs = Vec::with_capacity(1 + face.inner_loops.len());
        let outer_b = self.emit_face_bound(face.outer_loop, true)?;
        bound_refs.push(P21Value::EntityRef(outer_b));
        for &in_lid in &face.inner_loops {
            let in_b = self.emit_face_bound(in_lid, false)?;
            bound_refs.push(P21Value::EntityRef(in_b));
        }
        let surf_id = self.emit_surface(fid, &face.surface)?;
        let sense_enum = if face.sense { "T" } else { "F" };
        Ok(self.push_simple(
            "ADVANCED_FACE",
            vec![
                P21Value::String(String::new()),
                P21Value::List(bound_refs),
                P21Value::EntityRef(surf_id),
                P21Value::Enum(sense_enum.to_string()),
            ],
        ))
    }

    fn emit_face_bound(&mut self, lid: LoopId, is_outer: bool) -> Result<u64, StepError> {
        let ces = self.model.loop_coedges(lid)?;
        let mut oe_refs = Vec::with_capacity(ces.len());
        for ce_id in ces {
            let ce = self
                .model
                .coedges
                .get(ce_id)
                .ok_or_else(|| StepError::Export(format!("missing coedge {ce_id:?}")))?;
            let ec_id = self.emit_edge(ce.edge)?;
            let orient_enum = if ce.sense { "T" } else { "F" };
            let oe_id = self.push_simple(
                "ORIENTED_EDGE",
                vec![
                    P21Value::String(String::new()),
                    P21Value::Derived,
                    P21Value::Derived,
                    P21Value::EntityRef(ec_id),
                    P21Value::Enum(orient_enum.to_string()),
                ],
            );
            oe_refs.push(P21Value::EntityRef(oe_id));
        }
        let el_id = self.push_simple(
            "EDGE_LOOP",
            vec![P21Value::String(String::new()), P21Value::List(oe_refs)],
        );
        let bound_kind = if is_outer {
            "FACE_OUTER_BOUND"
        } else {
            "FACE_BOUND"
        };
        Ok(self.push_simple(
            bound_kind,
            vec![
                P21Value::String(String::new()),
                P21Value::EntityRef(el_id),
                P21Value::Enum("T".to_string()),
            ],
        ))
    }

    fn emit_edge(&mut self, eid: EdgeId) -> Result<u64, StepError> {
        if let Some(&step_id) = self.edge_cache.get(&eid) {
            return Ok(step_id);
        }
        let edge = self
            .model
            .edges
            .get(eid)
            .ok_or_else(|| StepError::Export(format!("missing edge {eid:?}")))?;
        let v_start = self.emit_vertex(edge.start)?;
        let v_end = self.emit_vertex(edge.end)?;
        let curve_id = self.emit_curve(&edge.curve, edge.t_range)?;
        let ec_id = self.push_simple(
            "EDGE_CURVE",
            vec![
                P21Value::String(String::new()),
                P21Value::EntityRef(v_start),
                P21Value::EntityRef(v_end),
                P21Value::EntityRef(curve_id),
                P21Value::Enum("T".to_string()),
            ],
        );
        self.edge_cache.insert(eid, ec_id);
        Ok(ec_id)
    }

    fn emit_vertex(&mut self, vid: VertexId) -> Result<u64, StepError> {
        if let Some(&step_id) = self.vertex_cache.get(&vid) {
            return Ok(step_id);
        }
        let v = self
            .model
            .vertices
            .get(vid)
            .ok_or_else(|| StepError::Export(format!("missing vertex {vid:?}")))?;
        let scaled = [
            v.point[0] * self.unit_scale,
            v.point[1] * self.unit_scale,
            v.point[2] * self.unit_scale,
        ];
        let pt_id = self.emit_point(scaled)?;
        let vp_id = self.push_simple(
            "VERTEX_POINT",
            vec![P21Value::String(String::new()), P21Value::EntityRef(pt_id)],
        );
        self.vertex_cache.insert(vid, vp_id);
        Ok(vp_id)
    }

    fn emit_point(&mut self, p: [f64; 3]) -> Result<u64, StepError> {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(StepError::Export(
                "cannot export non-finite point coordinates".to_string(),
            ));
        }
        let c = [canon(p[0]), canon(p[1]), canon(p[2])];
        let key = [c[0].to_bits(), c[1].to_bits(), c[2].to_bits()];
        if let Some(&id) = self.point_cache.get(&key) {
            return Ok(id);
        }
        let id = self.push_simple(
            "CARTESIAN_POINT",
            vec![
                P21Value::String(String::new()),
                P21Value::List(vec![
                    P21Value::Real(c[0]),
                    P21Value::Real(c[1]),
                    P21Value::Real(c[2]),
                ]),
            ],
        );
        self.point_cache.insert(key, id);
        Ok(id)
    }

    fn emit_dir(&mut self, d: [f64; 3]) -> Result<u64, StepError> {
        if !d[0].is_finite() || !d[1].is_finite() || !d[2].is_finite() {
            return Err(StepError::Export(
                "cannot export non-finite direction vector".to_string(),
            ));
        }
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if len <= 1e-15 {
            return Err(StepError::Export(
                "cannot export zero-length direction vector".to_string(),
            ));
        }
        let c = [canon(d[0] / len), canon(d[1] / len), canon(d[2] / len)];
        let key = [c[0].to_bits(), c[1].to_bits(), c[2].to_bits()];
        if let Some(&id) = self.dir_cache.get(&key) {
            return Ok(id);
        }
        let id = self.push_simple(
            "DIRECTION",
            vec![
                P21Value::String(String::new()),
                P21Value::List(vec![
                    P21Value::Real(c[0]),
                    P21Value::Real(c[1]),
                    P21Value::Real(c[2]),
                ]),
            ],
        );
        self.dir_cache.insert(key, id);
        Ok(id)
    }

    fn emit_axis2(
        &mut self,
        origin_scaled: [f64; 3],
        z_axis: [f64; 3],
        x_axis: [f64; 3],
    ) -> Result<u64, StepError> {
        let loc_id = self.emit_point(origin_scaled)?;
        let z_id = self.emit_dir(z_axis)?;
        let x_id = self.emit_dir(x_axis)?;
        Ok(self.push_simple(
            "AXIS2_PLACEMENT_3D",
            vec![
                P21Value::String(String::new()),
                P21Value::EntityRef(loc_id),
                P21Value::EntityRef(z_id),
                P21Value::EntityRef(x_id),
            ],
        ))
    }

    fn emit_curve(&mut self, curve: &Curve, t_range: (f64, f64)) -> Result<u64, StepError> {
        let s = self.unit_scale;
        match curve {
            Curve::Line { origin, dir } => {
                let p_id = self.emit_point([origin[0] * s, origin[1] * s, origin[2] * s])?;
                let d_id = self.emit_dir(*dir)?;
                let v_id = self.push_simple(
                    "VECTOR",
                    vec![
                        P21Value::String(String::new()),
                        P21Value::EntityRef(d_id),
                        P21Value::Real(1.0),
                    ],
                );
                Ok(self.push_simple(
                    "LINE",
                    vec![
                        P21Value::String(String::new()),
                        P21Value::EntityRef(p_id),
                        P21Value::EntityRef(v_id),
                    ],
                ))
            }
            Curve::Circle {
                center,
                axis,
                ref_dir,
                radius,
            } => {
                let ax_id = self.emit_axis2(
                    [center[0] * s, center[1] * s, center[2] * s],
                    *axis,
                    *ref_dir,
                )?;
                Ok(self.push_simple(
                    "CIRCLE",
                    vec![
                        P21Value::String(String::new()),
                        P21Value::EntityRef(ax_id),
                        P21Value::Real(*radius * s),
                    ],
                ))
            }
            Curve::Ellipse {
                center,
                axis,
                major_dir,
                major_radius,
                minor_radius,
            } => {
                let ax_id = self.emit_axis2(
                    [center[0] * s, center[1] * s, center[2] * s],
                    *axis,
                    *major_dir,
                )?;
                Ok(self.push_simple(
                    "ELLIPSE",
                    vec![
                        P21Value::String(String::new()),
                        P21Value::EntityRef(ax_id),
                        P21Value::Real(*major_radius * s),
                        P21Value::Real(*minor_radius * s),
                    ],
                ))
            }
            Curve::Nurbs(nc) => {
                let sliced = slice_nurbs_curve_to_range(nc, t_range)?;
                self.emit_nurbs_curve(&sliced)
            }
        }
    }

    fn emit_nurbs_curve(&mut self, nc: &NurbsCurve) -> Result<u64, StepError> {
        let s = self.unit_scale;
        let mut pt_refs = Vec::with_capacity(nc.num_control_points());
        let mut weights = Vec::with_capacity(nc.num_control_points());
        let mut is_rational = false;
        for &[wx, wy, wz, w] in nc.control_points() {
            if !w.is_finite() || w <= 0.0 {
                return Err(StepError::Export(
                    "NURBS curve has non-positive weight".to_string(),
                ));
            }
            if (w - 1.0).abs() > 1e-12 {
                is_rational = true;
            }
            let pid = self.emit_point([(wx / w) * s, (wy / w) * s, (wz / w) * s])?;
            pt_refs.push(P21Value::EntityRef(pid));
            weights.push(P21Value::Real(w));
        }

        let (mult_vals, knot_vals) = encode_step_knots(nc.knots());
        let deg = nc.degree() as i64;

        if !is_rational {
            Ok(self.push_simple(
                "B_SPLINE_CURVE_WITH_KNOTS",
                vec![
                    P21Value::String(String::new()),
                    P21Value::Integer(deg),
                    P21Value::List(pt_refs),
                    P21Value::Enum("UNSPECIFIED".to_string()),
                    P21Value::Enum("F".to_string()),
                    P21Value::Enum("F".to_string()),
                    P21Value::List(mult_vals),
                    P21Value::List(knot_vals),
                    P21Value::Enum("UNSPECIFIED".to_string()),
                ],
            ))
        } else {
            Ok(self.push_complex(vec![
                P21Record {
                    name: "BOUNDED_CURVE".to_string(),
                    args: Vec::new(),
                },
                P21Record {
                    name: "B_SPLINE_CURVE".to_string(),
                    args: vec![
                        P21Value::Integer(deg),
                        P21Value::List(pt_refs),
                        P21Value::Enum("UNSPECIFIED".to_string()),
                        P21Value::Enum("F".to_string()),
                        P21Value::Enum("F".to_string()),
                    ],
                },
                P21Record {
                    name: "B_SPLINE_CURVE_WITH_KNOTS".to_string(),
                    args: vec![
                        P21Value::List(mult_vals),
                        P21Value::List(knot_vals),
                        P21Value::Enum("UNSPECIFIED".to_string()),
                    ],
                },
                P21Record {
                    name: "CURVE".to_string(),
                    args: Vec::new(),
                },
                P21Record {
                    name: "GEOMETRIC_REPRESENTATION_ITEM".to_string(),
                    args: Vec::new(),
                },
                P21Record {
                    name: "RATIONAL_B_SPLINE_CURVE".to_string(),
                    args: vec![P21Value::List(weights)],
                },
                P21Record {
                    name: "REPRESENTATION_ITEM".to_string(),
                    args: vec![P21Value::String(String::new())],
                },
            ]))
        }
    }

    fn emit_surface(&mut self, fid: FaceId, surf: &Surface) -> Result<u64, StepError> {
        let s = self.unit_scale;
        match surf {
            Surface::Plane {
                origin,
                normal,
                u_axis,
                ..
            } => {
                let ax_id = self.emit_axis2(
                    [origin[0] * s, origin[1] * s, origin[2] * s],
                    *normal,
                    *u_axis,
                )?;
                Ok(self.push_simple(
                    "PLANE",
                    vec![P21Value::String(String::new()), P21Value::EntityRef(ax_id)],
                ))
            }
            Surface::Cylinder {
                origin,
                axis,
                ref_dir,
                radius,
            } => {
                let ax_id = self.emit_axis2(
                    [origin[0] * s, origin[1] * s, origin[2] * s],
                    *axis,
                    *ref_dir,
                )?;
                Ok(self.push_simple(
                    "CYLINDRICAL_SURFACE",
                    vec![
                        P21Value::String(String::new()),
                        P21Value::EntityRef(ax_id),
                        P21Value::Real(*radius * s),
                    ],
                ))
            }
            Surface::Cone {
                apex,
                axis,
                ref_dir,
                half_angle,
            } => {
                let v_ref = self.estimate_cone_v_ref(fid, surf);
                let base_r = v_ref * half_angle.sin();
                let axial = v_ref * half_angle.cos();
                let base_origin = [
                    (apex[0] + axis[0] * axial) * s,
                    (apex[1] + axis[1] * axial) * s,
                    (apex[2] + axis[2] * axial) * s,
                ];
                let ax_id = self.emit_axis2(base_origin, *axis, *ref_dir)?;
                Ok(self.push_simple(
                    "CONICAL_SURFACE",
                    vec![
                        P21Value::String(String::new()),
                        P21Value::EntityRef(ax_id),
                        P21Value::Real(base_r * s),
                        P21Value::Real(*half_angle),
                    ],
                ))
            }
            Surface::Sphere {
                center,
                axis,
                ref_dir,
                radius,
            } => {
                let ax_id = self.emit_axis2(
                    [center[0] * s, center[1] * s, center[2] * s],
                    *axis,
                    *ref_dir,
                )?;
                Ok(self.push_simple(
                    "SPHERICAL_SURFACE",
                    vec![
                        P21Value::String(String::new()),
                        P21Value::EntityRef(ax_id),
                        P21Value::Real(*radius * s),
                    ],
                ))
            }
            Surface::Torus {
                center,
                axis,
                ref_dir,
                major_radius,
                minor_radius,
            } => {
                let ax_id = self.emit_axis2(
                    [center[0] * s, center[1] * s, center[2] * s],
                    *axis,
                    *ref_dir,
                )?;
                Ok(self.push_simple(
                    "TOROIDAL_SURFACE",
                    vec![
                        P21Value::String(String::new()),
                        P21Value::EntityRef(ax_id),
                        P21Value::Real(*major_radius * s),
                        P21Value::Real(*minor_radius * s),
                    ],
                ))
            }
            Surface::Nurbs(ns) => self.emit_nurbs_surface(ns),
        }
    }

    fn estimate_cone_v_ref(&self, fid: FaceId, surf: &Surface) -> f64 {
        let mut max_v = 0.0_f64;
        if let Some(face) = self.model.faces.get(fid)
            && let Ok(ces) = self.model.loop_coedges(face.outer_loop)
        {
            for ce_id in ces {
                if let Some(ce) = self.model.coedges.get(ce_id)
                    && let Some(e) = self.model.edges.get(ce.edge)
                {
                    for vid in [e.start, e.end] {
                        if let Some(vtx) = self.model.vertices.get(vid)
                            && let Ok((_, v)) = surf.uv_project(vtx.point)
                        {
                            max_v = max_v.max(v);
                        }
                    }
                }
            }
        }
        if max_v.is_finite() && max_v > 1e-6 {
            max_v
        } else {
            1.0
        }
    }

    fn emit_nurbs_surface(&mut self, ns: &NurbsSurface) -> Result<u64, StepError> {
        let s = self.unit_scale;
        let num_u = ns.num_u();
        let num_v = ns.num_v();
        let mut grid_vals = Vec::with_capacity(num_u);
        let mut weight_rows = Vec::with_capacity(num_u);
        let mut is_rational = false;

        for row in ns.control_points().chunks_exact(num_v) {
            let mut r_pts = Vec::with_capacity(num_v);
            let mut r_wts = Vec::with_capacity(num_v);
            for &[wx, wy, wz, w] in row {
                if !w.is_finite() || w <= 0.0 {
                    return Err(StepError::Export(
                        "NURBS surface has non-positive weight".to_string(),
                    ));
                }
                if (w - 1.0).abs() > 1e-12 {
                    is_rational = true;
                }
                let pid = self.emit_point([(wx / w) * s, (wy / w) * s, (wz / w) * s])?;
                r_pts.push(P21Value::EntityRef(pid));
                r_wts.push(P21Value::Real(w));
            }
            grid_vals.push(P21Value::List(r_pts));
            weight_rows.push(P21Value::List(r_wts));
        }

        let (um_vals, uk_vals) = encode_step_knots(ns.knots_u());
        let (vm_vals, vk_vals) = encode_step_knots(ns.knots_v());
        let du = ns.degree_u() as i64;
        let dv = ns.degree_v() as i64;

        if !is_rational {
            Ok(self.push_simple(
                "B_SPLINE_SURFACE_WITH_KNOTS",
                vec![
                    P21Value::String(String::new()),
                    P21Value::Integer(du),
                    P21Value::Integer(dv),
                    P21Value::List(grid_vals),
                    P21Value::Enum("UNSPECIFIED".to_string()),
                    P21Value::Enum("F".to_string()),
                    P21Value::Enum("F".to_string()),
                    P21Value::Enum("F".to_string()),
                    P21Value::List(um_vals),
                    P21Value::List(vm_vals),
                    P21Value::List(uk_vals),
                    P21Value::List(vk_vals),
                    P21Value::Enum("UNSPECIFIED".to_string()),
                ],
            ))
        } else {
            Ok(self.push_complex(vec![
                P21Record {
                    name: "BOUNDED_SURFACE".to_string(),
                    args: Vec::new(),
                },
                P21Record {
                    name: "B_SPLINE_SURFACE".to_string(),
                    args: vec![
                        P21Value::Integer(du),
                        P21Value::Integer(dv),
                        P21Value::List(grid_vals),
                        P21Value::Enum("UNSPECIFIED".to_string()),
                        P21Value::Enum("F".to_string()),
                        P21Value::Enum("F".to_string()),
                        P21Value::Enum("F".to_string()),
                    ],
                },
                P21Record {
                    name: "B_SPLINE_SURFACE_WITH_KNOTS".to_string(),
                    args: vec![
                        P21Value::List(um_vals),
                        P21Value::List(vm_vals),
                        P21Value::List(uk_vals),
                        P21Value::List(vk_vals),
                        P21Value::Enum("UNSPECIFIED".to_string()),
                    ],
                },
                P21Record {
                    name: "GEOMETRIC_REPRESENTATION_ITEM".to_string(),
                    args: Vec::new(),
                },
                P21Record {
                    name: "RATIONAL_B_SPLINE_SURFACE".to_string(),
                    args: vec![P21Value::List(weight_rows)],
                },
                P21Record {
                    name: "REPRESENTATION_ITEM".to_string(),
                    args: vec![P21Value::String(String::new())],
                },
                P21Record {
                    name: "SURFACE".to_string(),
                    args: Vec::new(),
                },
            ]))
        }
    }
}

fn pmi_modifier_to_step_enum(modifier: Option<&str>) -> Result<Option<&'static str>, StepError> {
    let Some(raw) = modifier else {
        return Ok(None);
    };
    let norm = raw.trim().to_ascii_uppercase();
    if norm.is_empty() {
        return Ok(None);
    }
    match norm.as_str() {
        "MMC" | "MAXIMUM_MATERIAL_REQUIREMENT" => Ok(Some("MAXIMUM_MATERIAL_REQUIREMENT")),
        "LMC" | "LEAST_MATERIAL_REQUIREMENT" => Ok(Some("LEAST_MATERIAL_REQUIREMENT")),
        "RFS" | "REGARDLESS_OF_FEATURE_SIZE" => Ok(Some("REGARDLESS_OF_FEATURE_SIZE")),
        other => Err(StepError::Export(format!(
            "unsupported PMI material condition modifier '{other}' (expected MMC, LMC, or RFS)"
        ))),
    }
}

fn encode_step_knots(knots: &[f64]) -> (Vec<P21Value>, Vec<P21Value>) {
    let (mults, unique) = compress_knots_to_step(knots);
    let mult_vals = mults
        .into_iter()
        .map(|m| P21Value::Integer(m as i64))
        .collect();
    let knot_vals = unique.into_iter().map(P21Value::Real).collect();
    (mult_vals, knot_vals)
}

#[inline]
fn canon(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

#[cfg(test)]
mod tests {
    use cadr::brep::{
        BrepModel, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, extrude_profile,
    };

    use super::*;
    use crate::import::import_step;
    use crate::model::StepImportConfig;

    #[test]
    fn nested_three_level_assembly_step_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
        let mut model = BrepModel::new();
        let prof_a = Profile2d::xy(
            ProfileLoop2d::polygon(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])?,
            vec![],
        )?;
        let (solid_a, _) = extrude_profile(
            &mut model,
            &prof_a,
            ExtrudeConfig::new(5.0, false, OriginFeature::new(1, 0)),
        )?;
        let prof_b = Profile2d::xy(
            ProfileLoop2d::polygon(&[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]])?,
            vec![],
        )?;
        let (solid_b, _) = extrude_profile(
            &mut model,
            &prof_b,
            ExtrudeConfig::new(8.0, false, OriginFeature::new(2, 0)),
        )?;

        let bodies = vec![
            StepBody {
                name: "BaseBlock".to_string(),
                kind: StepBodyKind::ClosedSolid(solid_a),
                color: None,
                face_colors: BTreeMap::new(),
                placement: StepPlacement::identity(),
            },
            StepBody {
                name: "PinPart".to_string(),
                kind: StepBodyKind::ClosedSolid(solid_b),
                color: None,
                face_colors: BTreeMap::new(),
                placement: StepPlacement::identity(),
            },
        ];

        let p_sub_a =
            StepPlacement::from_axis2([100.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let p_sub_sub =
            StepPlacement::from_axis2([10.0, 20.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let p_leaf1 = StepPlacement::from_axis2([5.0, 0.0, 10.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let p_leaf2 = StepPlacement::from_axis2([0.0, 15.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);

        let tree = vec![StepAssemblyNode {
            name: "RootAssembly".to_string(),
            body_index: None,
            placement: StepPlacement::identity(),
            children: vec![StepAssemblyNode {
                name: "Level2SubAssembly".to_string(),
                body_index: None,
                placement: p_sub_a,
                children: vec![StepAssemblyNode {
                    name: "Level3SubSubAssembly".to_string(),
                    body_index: None,
                    placement: p_sub_sub,
                    children: vec![
                        StepAssemblyNode {
                            name: "LeafBlock".to_string(),
                            body_index: Some(0),
                            placement: p_leaf1,
                            children: Vec::new(),
                        },
                        StepAssemblyNode {
                            name: "LeafPin".to_string(),
                            body_index: Some(1),
                            placement: p_leaf2,
                            children: Vec::new(),
                        },
                    ],
                }],
            }],
        }];

        let cfg = StepExportConfig {
            name: "RootAssembly".to_string(),
            ..StepExportConfig::default()
        };
        let step_text = export_step_assembly(&model, &bodies, &tree, &cfg)?;
        assert_eq!(
            step_text.matches("NEXT_ASSEMBLY_USAGE_OCCURRENCE").count(),
            4
        );

        let imported = import_step(&step_text, &StepImportConfig::default())?;
        assert_eq!(imported.bodies.len(), 2);
        assert_eq!(imported.assembly.len(), 1);

        let root = &imported.assembly[0];
        assert_eq!(root.name, "RootAssembly");
        assert_eq!(root.body_index, None);
        assert_eq!(root.children.len(), 1);

        let lvl2 = &root.children[0];
        assert_eq!(lvl2.name, "Level2SubAssembly");
        assert_eq!(lvl2.body_index, None);
        assert!((lvl2.placement.matrix[0][3] - 100.0).abs() < 1e-6);
        assert_eq!(lvl2.children.len(), 1);

        let lvl3 = &lvl2.children[0];
        assert_eq!(lvl3.name, "Level3SubSubAssembly");
        assert_eq!(lvl3.body_index, None);
        assert!((lvl3.placement.matrix[0][3] - 10.0).abs() < 1e-6);
        assert!((lvl3.placement.matrix[1][3] - 20.0).abs() < 1e-6);
        assert_eq!(lvl3.children.len(), 2);

        let leaf1 = &lvl3.children[0];
        assert_eq!(leaf1.name, "LeafBlock");
        assert!(leaf1.body_index.is_some());
        assert!((leaf1.placement.matrix[0][3] - 5.0).abs() < 1e-6);
        assert!((leaf1.placement.matrix[2][3] - 10.0).abs() < 1e-6);

        let leaf2 = &lvl3.children[1];
        assert_eq!(leaf2.name, "LeafPin");
        assert!(leaf2.body_index.is_some());
        assert!((leaf2.placement.matrix[1][3] - 15.0).abs() < 1e-6);

        // Verify composed world placement propagated to each unique body.
        let b0_idx = leaf1.body_index.ok_or("missing leaf1 body index")?;
        let b1_idx = leaf2.body_index.ok_or("missing leaf2 body index")?;
        let b0_world = imported.bodies[b0_idx].placement;
        let b1_world = imported.bodies[b1_idx].placement;
        assert!((b0_world.matrix[0][3] - 115.0).abs() < 1e-6);
        assert!((b0_world.matrix[1][3] - 20.0).abs() < 1e-6);
        assert!((b0_world.matrix[2][3] - 10.0).abs() < 1e-6);
        assert!((b1_world.matrix[0][3] - 110.0).abs() < 1e-6);
        assert!((b1_world.matrix[1][3] - 35.0).abs() < 1e-6);
        Ok(())
    }
}
