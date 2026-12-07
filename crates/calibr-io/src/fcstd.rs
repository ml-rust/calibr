//! Pure-Rust `.FCStd` ZIP / `Document.xml` parametric importer, CST exporter, and B-Rep builder.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;

use cadr::brep::{
    BooleanOp, BrepModel, Curve, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d,
    ProfileSegment2d, RevolveConfig, SolidId, Surface, boolean_solids, extrude_profile, make_cone,
    make_sphere, make_torus, revolve_profile,
};
use cadr::nurbs::{NurbsCurve, NurbsSurface};
use calibr_model::is_valid_param_name;
use serde::{Deserialize, Serialize};

use crate::error::IoError;
use crate::math::{canon_f64, fmt_f64};
use crate::threemf::{XmlNode, parse_xml_root, read_zip_entries};

const PLACEMENT_EPS: f64 = 1e-12;

/// Rigid local-to-world placement extracted from an `.FCStd` `PropertyPlacement` element.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FcstdPlacement {
    /// Translation vector `[x, y, z]` in millimetres.
    pub position: [f64; 3],
    /// Unit rotation quaternion `[qx, qy, qz, qw]`.
    pub quaternion: [f64; 4],
}

impl Default for FcstdPlacement {
    #[inline]
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            quaternion: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

impl FcstdPlacement {
    /// Returns `true` when this placement is indistinguishable from the identity rigid transform.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        let p = self.position;
        let q = self.normalized_quaternion();
        p[0].abs() <= PLACEMENT_EPS
            && p[1].abs() <= PLACEMENT_EPS
            && p[2].abs() <= PLACEMENT_EPS
            && q[0].abs() <= PLACEMENT_EPS
            && q[1].abs() <= PLACEMENT_EPS
            && q[2].abs() <= PLACEMENT_EPS
            && (q[3].abs() - 1.0).abs() <= PLACEMENT_EPS
    }

    /// Normalizes the quaternion, falling back to `[0, 0, 0, 1]` on degenerate inputs.
    #[must_use]
    pub fn normalized_quaternion(&self) -> [f64; 4] {
        let [x, y, z, w] = self.quaternion;
        if !x.is_finite() || !y.is_finite() || !z.is_finite() || !w.is_finite() {
            return [0.0, 0.0, 0.0, 1.0];
        }
        let n = (x * x + y * y + z * z + w * w).sqrt();
        if !n.is_finite() || n <= PLACEMENT_EPS {
            [0.0, 0.0, 0.0, 1.0]
        } else {
            [x / n, y / n, z / n, w / n]
        }
    }

    /// Computes the orthonormal local frame columns `(x_axis, y_axis, z_axis)`.
    #[must_use]
    pub fn axes(&self) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let [x, y, z, w] = self.normalized_quaternion();
        let xx = x * x;
        let yy = y * y;
        let zz = z * z;
        let xy = x * y;
        let xz = x * z;
        let yz = y * z;
        let wx = w * x;
        let wy = w * y;
        let wz = w * z;

        let x_axis = [
            canon_f64(1.0 - 2.0 * (yy + zz)),
            canon_f64(2.0 * (xy + wz)),
            canon_f64(2.0 * (xz - wy)),
        ];
        let y_axis = [
            canon_f64(2.0 * (xy - wz)),
            canon_f64(1.0 - 2.0 * (xx + zz)),
            canon_f64(2.0 * (yz + wx)),
        ];
        let z_axis = [
            canon_f64(2.0 * (xz + wy)),
            canon_f64(2.0 * (yz - wx)),
            canon_f64(1.0 - 2.0 * (xx + yy)),
        ];
        (x_axis, y_axis, z_axis)
    }

    /// Rotates a direction vector by this placement's orientation without translation.
    #[must_use]
    pub fn transform_dir(&self, v: [f64; 3]) -> [f64; 3] {
        let (ax, ay, az) = self.axes();
        [
            canon_f64(ax[0] * v[0] + ay[0] * v[1] + az[0] * v[2]),
            canon_f64(ax[1] * v[0] + ay[1] * v[1] + az[1] * v[2]),
            canon_f64(ax[2] * v[0] + ay[2] * v[1] + az[2] * v[2]),
        ]
    }

    /// Transforms a 3D point from local coordinates into world coordinates.
    #[must_use]
    pub fn transform_point(&self, p: [f64; 3]) -> [f64; 3] {
        let r = self.transform_dir(p);
        [
            canon_f64(r[0] + self.position[0]),
            canon_f64(r[1] + self.position[1]),
            canon_f64(r[2] + self.position[2]),
        ]
    }
}

/// Parametric feature or primitive payload extracted from `.FCStd` `Document.xml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FcstdObjectKind {
    /// Axis-aligned rectangular box (`Part::Box`).
    Box {
        /// X extent in millimetres.
        length: f64,
        /// Y extent in millimetres.
        width: f64,
        /// Z extent in millimetres.
        height: f64,
    },
    /// Right circular cylinder (`Part::Cylinder`).
    Cylinder {
        /// Cylinder radius in millimetres.
        radius: f64,
        /// Cylinder height in millimetres.
        height: f64,
    },
    /// Sphere (`Part::Sphere`).
    Sphere {
        /// Sphere radius in millimetres.
        radius: f64,
    },
    /// Right circular cone or frustum (`Part::Cone`).
    Cone {
        /// Bottom radius at `z = 0` in millimetres.
        radius1: f64,
        /// Top radius at `z = height` in millimetres (`0.0` for a pointed cone).
        radius2: f64,
        /// Cone height in millimetres.
        height: f64,
    },
    /// Torus (`Part::Torus`).
    Torus {
        /// Major centerline radius in millimetres.
        major_radius: f64,
        /// Minor tube radius in millimetres.
        minor_radius: f64,
    },
    /// Boolean difference (`Part::Cut`).
    Cut {
        /// Base object name.
        base: String,
        /// Tool object name subtracted from `base`.
        tool: String,
    },
    /// Boolean union (`Part::Fuse` / `Part::MultiFuse`).
    Fuse {
        /// Ordered object names combined by union.
        shapes: Vec<String>,
    },
    /// Boolean intersection (`Part::Common` / `Part::MultiCommon`).
    Common {
        /// Ordered object names combined by intersection.
        shapes: Vec<String>,
    },
    /// Extruded pad (`PartDesign::Pad`).
    Pad {
        /// Optional profile or base object name.
        profile: Option<String>,
        /// Extrusion depth in millimetres.
        length: f64,
    },
    /// Subtractive pocket (`PartDesign::Pocket`).
    Pocket {
        /// Optional profile or base object name.
        profile: Option<String>,
        /// Pocket depth in millimetres.
        length: f64,
    },
    /// Edge fillet (`PartDesign::Fillet`).
    Fillet {
        /// Optional base object name.
        base: Option<String>,
        /// Fillet radius in millimetres.
        radius: f64,
    },
    /// Edge chamfer (`PartDesign::Chamfer`).
    Chamfer {
        /// Optional base object name.
        base: Option<String>,
        /// Chamfer size in millimetres.
        size: f64,
    },
    /// 2D parametric sketch (`Sketcher::SketchObject`).
    Sketch {
        /// Optional support plane or face reference.
        support: Option<String>,
    },
}

/// Parametric object entry extracted from `.FCStd` `Document.xml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FcstdObject {
    /// Internal document object identifier (`name` attribute).
    pub name: String,
    /// Display label (`Label` property, defaulting to `name`).
    pub label: String,
    /// Raw document type tag (for example `"Part::Box"`).
    pub type_name: String,
    /// Local-to-world placement.
    pub placement: FcstdPlacement,
    /// Parsed parametric geometry or feature payload.
    pub kind: FcstdObjectKind,
}

/// Parsed `.FCStd` parametric document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FcstdDocument {
    /// Extracted parametric objects in document order.
    pub objects: Vec<FcstdObject>,
    /// Named numeric parameters from `App::VarSet` and `Spreadsheet::Sheet`.
    pub parameters: BTreeMap<String, f64>,
    /// Non-fatal import diagnostics.
    pub warnings: Vec<String>,
}

impl FcstdDocument {
    /// Emits a deterministic, valid `.calibr` CST document representing parameters and features.
    #[must_use]
    pub fn to_calibr_cst(&self) -> String {
        let mut out = String::with_capacity(512 + self.objects.len() * 160);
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

        out.push_str("\nbody 1 \"Imported\"\n");

        let mut name_to_id: BTreeMap<&str, u64> = BTreeMap::new();
        for (idx, obj) in self.objects.iter().enumerate() {
            name_to_id.insert(obj.name.as_str(), (idx as u64) + 1);
        }

        if !self.objects.is_empty() {
            out.push('\n');
        }

        for (idx, obj) in self.objects.iter().enumerate() {
            let feat_id = (idx as u64) + 1;
            let kind_kw = cst_kind_keyword(&obj.kind);
            let deps = collect_object_deps(&obj.kind, &name_to_id);
            let mut kvs: BTreeMap<String, String> = BTreeMap::new();
            kvs.insert("source_name".to_string(), quote_cst_string(&obj.name));

            match &obj.kind {
                FcstdObjectKind::Box {
                    length,
                    width,
                    height,
                } => {
                    kvs.insert("length".to_string(), format!("{} mm", fmt_f64(*length)));
                    kvs.insert("width".to_string(), format!("{} mm", fmt_f64(*width)));
                    kvs.insert("height".to_string(), format!("{} mm", fmt_f64(*height)));
                }
                FcstdObjectKind::Cylinder { radius, height } => {
                    kvs.insert("radius".to_string(), format!("{} mm", fmt_f64(*radius)));
                    kvs.insert("height".to_string(), format!("{} mm", fmt_f64(*height)));
                }
                FcstdObjectKind::Sphere { radius } => {
                    kvs.insert("radius".to_string(), format!("{} mm", fmt_f64(*radius)));
                }
                FcstdObjectKind::Cone {
                    radius1,
                    radius2,
                    height,
                } => {
                    kvs.insert("radius1".to_string(), format!("{} mm", fmt_f64(*radius1)));
                    kvs.insert("radius2".to_string(), format!("{} mm", fmt_f64(*radius2)));
                    kvs.insert("height".to_string(), format!("{} mm", fmt_f64(*height)));
                }
                FcstdObjectKind::Torus {
                    major_radius,
                    minor_radius,
                } => {
                    kvs.insert(
                        "major_radius".to_string(),
                        format!("{} mm", fmt_f64(*major_radius)),
                    );
                    kvs.insert(
                        "minor_radius".to_string(),
                        format!("{} mm", fmt_f64(*minor_radius)),
                    );
                }
                FcstdObjectKind::Cut { base, tool } => {
                    kvs.insert("base".to_string(), quote_cst_string(base));
                    kvs.insert("tool".to_string(), quote_cst_string(tool));
                }
                FcstdObjectKind::Fuse { shapes } | FcstdObjectKind::Common { shapes } => {
                    kvs.insert("shapes".to_string(), quote_cst_string(&shapes.join(",")));
                }
                FcstdObjectKind::Pad { profile, length }
                | FcstdObjectKind::Pocket { profile, length } => {
                    kvs.insert("depth".to_string(), format!("{} mm", fmt_f64(*length)));
                    if let Some(p) = profile {
                        kvs.insert("profile".to_string(), quote_cst_string(p));
                    }
                }
                FcstdObjectKind::Fillet { base, radius } => {
                    kvs.insert("radius".to_string(), format!("{} mm", fmt_f64(*radius)));
                    if let Some(b) = base {
                        kvs.insert("base".to_string(), quote_cst_string(b));
                    }
                }
                FcstdObjectKind::Chamfer { base, size } => {
                    kvs.insert("size".to_string(), format!("{} mm", fmt_f64(*size)));
                    if let Some(b) = base {
                        kvs.insert("base".to_string(), quote_cst_string(b));
                    }
                }
                FcstdObjectKind::Sketch { support } => {
                    if let Some(s) = support {
                        kvs.insert("support".to_string(), quote_cst_string(s));
                    }
                }
            }

            if !obj.placement.is_identity() {
                let p = obj.placement.position;
                let q = obj.placement.normalized_quaternion();
                kvs.insert(
                    "position".to_string(),
                    format!("[{}, {}, {}]", fmt_f64(p[0]), fmt_f64(p[1]), fmt_f64(p[2])),
                );
                kvs.insert(
                    "quaternion".to_string(),
                    format!(
                        "[{}, {}, {}, {}]",
                        fmt_f64(q[0]),
                        fmt_f64(q[1]),
                        fmt_f64(q[2]),
                        fmt_f64(q[3])
                    ),
                );
            }

            out.push_str(&format!(
                "feature {feat_id} {kind_kw} {} body=1",
                quote_cst_string(&obj.label)
            ));
            if !deps.is_empty() {
                let dep_csv = deps
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                out.push_str(&format!(" deps={dep_csv}"));
            }
            out.push_str(" {\n");
            for (k, v) in &kvs {
                out.push_str(&format!("    {k} = {v}\n"));
            }
            out.push_str("}\n");
        }

        out
    }
}

/// Imports an `.FCStd` ZIP archive from raw bytes and parses `Document.xml`.
pub fn import_fcstd_bytes(bytes: &[u8]) -> Result<FcstdDocument, IoError> {
    let entries = read_zip_entries(bytes).map_err(remap_fcstd_error)?;
    let doc_bytes = entries
        .get("Document.xml")
        .or_else(|| {
            entries.iter().find_map(|(k, v)| {
                let lower = k.to_ascii_lowercase();
                if lower == "document.xml" || lower.ends_with("/document.xml") {
                    Some(v)
                } else {
                    None
                }
            })
        })
        .ok_or_else(|| IoError::Parse {
            format: "FCStd".to_string(),
            message: "missing Document.xml entry in .FCStd archive".to_string(),
        })?;

    let xml_str = std::str::from_utf8(doc_bytes).map_err(|e| IoError::Parse {
        format: "FCStd".to_string(),
        message: format!("Document.xml is not valid UTF-8: {e}"),
    })?;
    let root = parse_xml_root(xml_str).map_err(remap_fcstd_error)?;
    if root.name != "Document" {
        return Err(IoError::Parse {
            format: "FCStd".to_string(),
            message: format!("expected <Document> root element, found <{}>", root.name),
        });
    }

    let mut declared_objects: Vec<(String, String)> = Vec::new();
    let mut object_data_map: BTreeMap<String, &XmlNode> = BTreeMap::new();

    for child in &root.children {
        if child.name == "Objects" {
            for obj_node in &child.children {
                if obj_node.name == "Object"
                    && let (Some(name), Some(type_name)) =
                        (obj_node.attrs.get("name"), obj_node.attrs.get("type"))
                {
                    declared_objects.push((name.clone(), type_name.clone()));
                }
            }
        } else if child.name == "ObjectData" {
            for obj_node in &child.children {
                if obj_node.name == "Object"
                    && let Some(name) = obj_node.attrs.get("name")
                {
                    object_data_map.insert(name.clone(), obj_node);
                }
            }
        }
    }

    let mut parameters = BTreeMap::new();
    let mut objects = Vec::new();
    let mut warnings = Vec::new();

    for (name, type_name) in declared_objects {
        let props = object_data_map
            .get(&name)
            .map(|node| collect_properties(node))
            .unwrap_or_default();

        if type_name == "App::VarSet" {
            extract_varset_params(&props, &mut parameters);
            continue;
        }
        if type_name == "Spreadsheet::Sheet" {
            extract_spreadsheet_params(&props, &mut parameters);
            continue;
        }

        let label = prop_string(&props, "Label")
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| name.clone());
        let placement = prop_placement(&props);

        let kind = match type_name.as_str() {
            "Part::Box" => FcstdObjectKind::Box {
                length: prop_f64_or_warn(&props, "Length", 10.0, &name, &mut warnings),
                width: prop_f64_or_warn(&props, "Width", 10.0, &name, &mut warnings),
                height: prop_f64_or_warn(&props, "Height", 10.0, &name, &mut warnings),
            },
            "Part::Cylinder" => FcstdObjectKind::Cylinder {
                radius: prop_f64_or_warn(&props, "Radius", 2.0, &name, &mut warnings),
                height: prop_f64_or_warn(&props, "Height", 10.0, &name, &mut warnings),
            },
            "Part::Sphere" => FcstdObjectKind::Sphere {
                radius: prop_f64_or_warn(&props, "Radius", 5.0, &name, &mut warnings),
            },
            "Part::Cone" => FcstdObjectKind::Cone {
                radius1: prop_f64_or_warn(&props, "Radius1", 2.0, &name, &mut warnings),
                radius2: prop_f64(&props, "Radius2").unwrap_or(0.0),
                height: prop_f64_or_warn(&props, "Height", 10.0, &name, &mut warnings),
            },
            "Part::Torus" => FcstdObjectKind::Torus {
                major_radius: prop_f64_or_warn(&props, "Radius1", 10.0, &name, &mut warnings),
                minor_radius: prop_f64_or_warn(&props, "Radius2", 2.0, &name, &mut warnings),
            },
            "Part::Cut" => {
                let base = prop_link(&props, "Base").unwrap_or_default();
                let tool = prop_link(&props, "Tool").unwrap_or_default();
                if base.is_empty() || tool.is_empty() {
                    warnings.push(format!(
                        "Part::Cut '{name}' is missing Base or Tool link reference"
                    ));
                }
                FcstdObjectKind::Cut { base, tool }
            }
            "Part::Fuse" | "Part::MultiFuse" => {
                let shapes = collect_boolean_shapes(&props);
                if shapes.len() < 2 {
                    warnings.push(format!(
                        "{type_name} '{name}' has fewer than 2 operand references"
                    ));
                }
                FcstdObjectKind::Fuse { shapes }
            }
            "Part::Common" | "Part::MultiCommon" => {
                let shapes = collect_boolean_shapes(&props);
                if shapes.len() < 2 {
                    warnings.push(format!(
                        "{type_name} '{name}' has fewer than 2 operand references"
                    ));
                }
                FcstdObjectKind::Common { shapes }
            }
            "PartDesign::Pad" => FcstdObjectKind::Pad {
                profile: prop_link(&props, "Profile").or_else(|| prop_link(&props, "Base")),
                length: prop_f64_or_warn(&props, "Length", 10.0, &name, &mut warnings),
            },
            "PartDesign::Pocket" => FcstdObjectKind::Pocket {
                profile: prop_link(&props, "Profile").or_else(|| prop_link(&props, "Base")),
                length: prop_f64_or_warn(&props, "Length", 5.0, &name, &mut warnings),
            },
            "PartDesign::Fillet" => FcstdObjectKind::Fillet {
                base: prop_link(&props, "Base"),
                radius: prop_f64_or_warn(&props, "Radius", 1.0, &name, &mut warnings),
            },
            "PartDesign::Chamfer" => FcstdObjectKind::Chamfer {
                base: prop_link(&props, "Base"),
                size: prop_f64_or_warn(&props, "Size", 1.0, &name, &mut warnings),
            },
            "Sketcher::SketchObject" => FcstdObjectKind::Sketch {
                support: prop_link(&props, "Support")
                    .or_else(|| prop_link(&props, "AttachmentSupport")),
            },
            other => {
                warnings.push(format!(
                    "skipped unsupported .FCStd object '{name}' of type '{other}'"
                ));
                continue;
            }
        };

        objects.push(FcstdObject {
            name,
            label,
            type_name,
            placement,
            kind,
        });
    }

    Ok(FcstdDocument {
        objects,
        parameters,
        warnings,
    })
}

/// Builds closed B-Rep solids from the primitive and Boolean objects in `doc`.
///
/// Primitives consumed as operands of a `Part::Cut`, `Part::Fuse`, or `Part::Common`
/// operation are omitted from the returned top-level solid list; only final unconsumed
/// solids are copied into the returned [`BrepModel`].
pub fn fcstd_to_brep(doc: &FcstdDocument) -> Result<(BrepModel, Vec<SolidId>), IoError> {
    let mut built: BTreeMap<String, (BrepModel, SolidId)> = BTreeMap::new();
    let mut obj_by_name: BTreeMap<&str, &FcstdObject> = BTreeMap::new();
    for obj in &doc.objects {
        obj_by_name.insert(obj.name.as_str(), obj);
    }
    let mut build_order: Vec<String> = Vec::new();
    let mut consumed: BTreeSet<String> = BTreeSet::new();

    for (idx, obj) in doc.objects.iter().enumerate() {
        let feat_id = (idx as u64) + 1;
        let built_pair: Option<(BrepModel, SolidId)> = match &obj.kind {
            FcstdObjectKind::Box {
                length,
                width,
                height,
            } => Some(build_box_solid(
                *length,
                *width,
                *height,
                obj.placement,
                feat_id,
            )?),
            FcstdObjectKind::Cylinder { radius, height } => Some(build_cylinder_solid(
                *radius,
                *height,
                obj.placement,
                feat_id,
            )?),
            FcstdObjectKind::Sphere { radius } => Some(build_sphere_solid(*radius, obj.placement)?),
            FcstdObjectKind::Cone {
                radius1,
                radius2,
                height,
            } => Some(build_cone_solid(
                *radius1,
                *radius2,
                *height,
                obj.placement,
                feat_id,
            )?),
            FcstdObjectKind::Torus {
                major_radius,
                minor_radius,
            } => Some(build_torus_solid(
                *major_radius,
                *minor_radius,
                obj.placement,
            )?),
            FcstdObjectKind::Cut { base, tool } => {
                let (base_model, base_solid) = built.get(base).ok_or_else(|| {
                    IoError::InvalidInput(format!(
                        "Part::Cut '{}' references unknown Base solid '{base}'",
                        obj.name
                    ))
                })?;
                let (tool_model, tool_solid) = built.get(tool).ok_or_else(|| {
                    IoError::InvalidInput(format!(
                        "Part::Cut '{}' references unknown Tool solid '{tool}'",
                        obj.name
                    ))
                })?;
                let (res_model, _hist) = match boolean_solids(
                    base_model,
                    *base_solid,
                    tool_model,
                    *tool_solid,
                    BooleanOp::Difference,
                ) {
                    Ok(ok) => ok,
                    Err(first_err) => {
                        if let Some((ext_model, ext_solid)) = try_overhang_coplanar_cylinder(
                            base_model,
                            obj_by_name.get(tool.as_str()).copied(),
                            feat_id,
                        )? {
                            boolean_solids(
                                base_model,
                                *base_solid,
                                &ext_model,
                                ext_solid,
                                BooleanOp::Difference,
                            )?
                        } else {
                            return Err(first_err.into());
                        }
                    }
                };
                let res_solid = first_solid(&res_model, &obj.name)?;
                consumed.insert(base.clone());
                consumed.insert(tool.clone());
                Some(maybe_transform_model(res_model, res_solid, obj.placement)?)
            }
            FcstdObjectKind::Fuse { shapes } => {
                let pair = run_multi_boolean(&obj.name, shapes, BooleanOp::Union, &built)?;
                for s in shapes {
                    consumed.insert(s.clone());
                }
                Some(maybe_transform_model(pair.0, pair.1, obj.placement)?)
            }
            FcstdObjectKind::Common { shapes } => {
                let pair = run_multi_boolean(&obj.name, shapes, BooleanOp::Intersection, &built)?;
                for s in shapes {
                    consumed.insert(s.clone());
                }
                Some(maybe_transform_model(pair.0, pair.1, obj.placement)?)
            }
            FcstdObjectKind::Pad { .. }
            | FcstdObjectKind::Pocket { .. }
            | FcstdObjectKind::Fillet { .. }
            | FcstdObjectKind::Chamfer { .. }
            | FcstdObjectKind::Sketch { .. } => None,
        };

        if let Some(pair) = built_pair {
            built.insert(obj.name.clone(), pair);
            build_order.push(obj.name.clone());
        }
    }

    let mut combined = BrepModel::new();
    let mut top_solids = Vec::new();
    for name in &build_order {
        if consumed.contains(name) {
            continue;
        }
        if let Some((src_model, src_solid)) = built.get(name) {
            let new_solid = copy_solid_into(src_model, *src_solid, &mut combined, None)?;
            combined.check_manifold_and_euler(new_solid)?;
            top_solids.push(new_solid);
        }
    }

    Ok((combined, top_solids))
}

fn remap_fcstd_error(err: IoError) -> IoError {
    match err {
        IoError::Parse { message, .. } => IoError::Parse {
            format: "FCStd".to_string(),
            message,
        },
        other => other,
    }
}

fn collect_properties(obj_node: &XmlNode) -> BTreeMap<String, &XmlNode> {
    let mut map = BTreeMap::new();
    for child in &obj_node.children {
        if child.name == "Properties" {
            for prop in &child.children {
                if prop.name == "Property"
                    && let Some(name) = prop.attrs.get("name")
                {
                    map.insert(name.clone(), prop);
                }
            }
        }
    }
    map
}

fn extract_varset_params(props: &BTreeMap<String, &XmlNode>, out: &mut BTreeMap<String, f64>) {
    for (name, prop_node) in props {
        if matches!(name.as_str(), "Label" | "ExpressionEngine" | "Visibility") {
            continue;
        }
        if let Some(val) = read_numeric_property(prop_node) {
            out.insert(name.clone(), val);
        }
    }
}

fn extract_spreadsheet_params(props: &BTreeMap<String, &XmlNode>, out: &mut BTreeMap<String, f64>) {
    let Some(cells_prop) = props.get("cells") else {
        return;
    };
    for child in &cells_prop.children {
        if child.name != "Cells" {
            continue;
        }
        for cell in &child.children {
            if cell.name != "Cell" {
                continue;
            }
            let Some(raw_content) = cell.attrs.get("content") else {
                continue;
            };
            let trimmed = raw_content.trim().trim_start_matches('=').trim();
            let Ok(val) = trimmed.parse::<f64>() else {
                continue;
            };
            if !val.is_finite() {
                continue;
            }
            let key = cell
                .attrs
                .get("alias")
                .filter(|s| !s.trim().is_empty())
                .or_else(|| cell.attrs.get("address"))
                .cloned();
            if let Some(k) = key {
                out.insert(k, canon_f64(val));
            }
        }
    }
}

fn read_numeric_property(prop_node: &XmlNode) -> Option<f64> {
    for child in &prop_node.children {
        if matches!(child.name.as_str(), "Float" | "Integer" | "Quantity")
            && let Some(raw) = child.attrs.get("value")
            && let Ok(v) = raw.trim().parse::<f64>()
            && v.is_finite()
        {
            return Some(canon_f64(v));
        }
    }
    None
}

fn prop_f64(props: &BTreeMap<String, &XmlNode>, key: &str) -> Option<f64> {
    props.get(key).and_then(|node| read_numeric_property(node))
}

fn prop_f64_or_warn(
    props: &BTreeMap<String, &XmlNode>,
    key: &str,
    default_val: f64,
    obj_name: &str,
    warnings: &mut Vec<String>,
) -> f64 {
    match prop_f64(props, key) {
        Some(v) => v,
        None => {
            warnings.push(format!(
                "object '{obj_name}' missing numeric property '{key}', defaulting to {default_val}"
            ));
            default_val
        }
    }
}

fn prop_string(props: &BTreeMap<String, &XmlNode>, key: &str) -> Option<String> {
    let prop_node = props.get(key)?;
    for child in &prop_node.children {
        if child.name == "String"
            && let Some(val) = child.attrs.get("value")
        {
            return Some(val.clone());
        }
    }
    None
}

fn prop_link(props: &BTreeMap<String, &XmlNode>, key: &str) -> Option<String> {
    let prop_node = props.get(key)?;
    for child in &prop_node.children {
        if matches!(child.name.as_str(), "Link" | "LinkSub")
            && let Some(val) = child.attrs.get("value")
            && !val.trim().is_empty()
        {
            return Some(val.trim().to_string());
        }
    }
    None
}

fn collect_boolean_shapes(props: &BTreeMap<String, &XmlNode>) -> Vec<String> {
    let mut shapes = Vec::new();
    if let Some(shapes_prop) = props.get("Shapes") {
        for child in &shapes_prop.children {
            if child.name == "LinkList" {
                for link in &child.children {
                    if link.name == "Link"
                        && let Some(val) = link.attrs.get("value")
                        && !val.trim().is_empty()
                    {
                        shapes.push(val.trim().to_string());
                    }
                }
            }
        }
    }
    if shapes.is_empty() {
        if let Some(base) = prop_link(props, "Base") {
            shapes.push(base);
        }
        if let Some(tool) = prop_link(props, "Tool") {
            shapes.push(tool);
        }
    }
    shapes
}

fn prop_placement(props: &BTreeMap<String, &XmlNode>) -> FcstdPlacement {
    let Some(prop_node) = props.get("Placement") else {
        return FcstdPlacement::default();
    };
    for child in &prop_node.children {
        if child.name == "PropertyPlacement" {
            let px = parse_attr_f64(child, "Px").unwrap_or(0.0);
            let py = parse_attr_f64(child, "Py").unwrap_or(0.0);
            let pz = parse_attr_f64(child, "Pz").unwrap_or(0.0);
            let q0 = parse_attr_f64(child, "Q0").unwrap_or(0.0);
            let q1 = parse_attr_f64(child, "Q1").unwrap_or(0.0);
            let q2 = parse_attr_f64(child, "Q2").unwrap_or(0.0);
            let q3 = parse_attr_f64(child, "Q3").unwrap_or(1.0);
            return FcstdPlacement {
                position: [canon_f64(px), canon_f64(py), canon_f64(pz)],
                quaternion: [canon_f64(q0), canon_f64(q1), canon_f64(q2), canon_f64(q3)],
            };
        }
    }
    FcstdPlacement::default()
}

fn parse_attr_f64(node: &XmlNode, attr: &str) -> Option<f64> {
    node.attrs
        .get(attr)
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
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

const fn cst_kind_keyword(kind: &FcstdObjectKind) -> &'static str {
    match kind {
        FcstdObjectKind::Box { .. } => "box",
        FcstdObjectKind::Cylinder { .. } => "cylinder",
        FcstdObjectKind::Sphere { .. } => "sphere",
        FcstdObjectKind::Cone { .. } => "cone",
        FcstdObjectKind::Torus { .. } => "torus",
        FcstdObjectKind::Cut { .. } => "cut",
        FcstdObjectKind::Fuse { .. } => "fuse",
        FcstdObjectKind::Common { .. } => "common",
        FcstdObjectKind::Pad { .. } => "extrude",
        FcstdObjectKind::Pocket { .. } => "pocket",
        FcstdObjectKind::Fillet { .. } => "fillet",
        FcstdObjectKind::Chamfer { .. } => "chamfer",
        FcstdObjectKind::Sketch { .. } => "sketch",
    }
}

fn collect_object_deps(kind: &FcstdObjectKind, name_to_id: &BTreeMap<&str, u64>) -> Vec<u64> {
    let mut deps = Vec::new();
    let mut push_dep = |name: &str| {
        if let Some(&id) = name_to_id.get(name)
            && !deps.contains(&id)
        {
            deps.push(id);
        }
    };
    match kind {
        FcstdObjectKind::Cut { base, tool } => {
            push_dep(base);
            push_dep(tool);
        }
        FcstdObjectKind::Fuse { shapes } | FcstdObjectKind::Common { shapes } => {
            for s in shapes {
                push_dep(s);
            }
        }
        FcstdObjectKind::Pad {
            profile: Some(p), ..
        }
        | FcstdObjectKind::Pocket {
            profile: Some(p), ..
        } => push_dep(p),
        FcstdObjectKind::Fillet { base: Some(b), .. }
        | FcstdObjectKind::Chamfer { base: Some(b), .. } => push_dep(b),
        _ => {}
    }
    deps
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
    length: f64,
    width: f64,
    height: f64,
    placement: FcstdPlacement,
    feat_id: u64,
) -> Result<(BrepModel, SolidId), IoError> {
    let l = check_positive(length, "Part::Box Length")?;
    let w = check_positive(width, "Part::Box Width")?;
    let h = check_positive(height, "Part::Box Height")?;
    let (x_axis, y_axis, _) = placement.axes();
    let outer = ProfileLoop2d::from_segments(vec![
        ProfileSegment2d::Line {
            start: [0.0, 0.0],
            end: [l, 0.0],
        },
        ProfileSegment2d::Line {
            start: [l, 0.0],
            end: [l, w],
        },
        ProfileSegment2d::Line {
            start: [l, w],
            end: [0.0, w],
        },
        ProfileSegment2d::Line {
            start: [0.0, w],
            end: [0.0, 0.0],
        },
    ])?;
    let profile = Profile2d::new(placement.position, x_axis, y_axis, outer, Vec::new())?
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
    placement: FcstdPlacement,
    feat_id: u64,
) -> Result<(BrepModel, SolidId), IoError> {
    let r = check_positive(radius, "Part::Cylinder Radius")?;
    let h = check_positive(height, "Part::Cylinder Height")?;
    let (x_axis, y_axis, _) = placement.axes();
    let outer = ProfileLoop2d::from_segments(vec![ProfileSegment2d::Circle {
        center: [0.0, 0.0],
        radius: r,
        ccw: true,
    }])?;
    let profile = Profile2d::new(placement.position, x_axis, y_axis, outer, Vec::new())?
        .validate_and_normalize()?;
    let mut model = BrepModel::new();
    let (solid, _hist) = extrude_profile(
        &mut model,
        &profile,
        ExtrudeConfig::new(h, false, OriginFeature::new(feat_id, 0)),
    )?;
    Ok((model, solid))
}

fn build_sphere_solid(
    radius: f64,
    placement: FcstdPlacement,
) -> Result<(BrepModel, SolidId), IoError> {
    let r = check_positive(radius, "Part::Sphere Radius")?;
    let (model, solid) = make_sphere(r)?;
    maybe_transform_model(model, solid, placement)
}

fn build_cone_solid(
    radius1: f64,
    radius2: f64,
    height: f64,
    placement: FcstdPlacement,
    feat_id: u64,
) -> Result<(BrepModel, SolidId), IoError> {
    let h = check_positive(height, "Part::Cone Height")?;
    if !radius1.is_finite() || !radius2.is_finite() || radius1 < 0.0 || radius2 < 0.0 {
        return Err(IoError::InvalidInput(format!(
            "Part::Cone radii must be finite and non-negative, got ({radius1}, {radius2})"
        )));
    }
    if radius2 <= 1e-9 {
        let r1 = check_positive(radius1, "Part::Cone Radius1")?;
        let (model, solid) = make_cone(r1, h)?;
        return maybe_transform_model(model, solid, placement);
    }
    if (radius1 - radius2).abs() <= 1e-9 {
        return build_cylinder_solid(radius1, h, placement, feat_id);
    }
    let outer = ProfileLoop2d::polygon(&[[0.0, 0.0], [radius1, 0.0], [radius2, h], [0.0, h]])?;
    let profile = Profile2d::new(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        outer,
        Vec::new(),
    )?
    .validate_and_normalize()?;
    let mut model = BrepModel::new();
    let (solid, _hist) = revolve_profile(
        &mut model,
        &profile,
        RevolveConfig::new(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            TAU,
            OriginFeature::new(feat_id, 0),
        ),
    )?;
    maybe_transform_model(model, solid, placement)
}

fn build_torus_solid(
    major_radius: f64,
    minor_radius: f64,
    placement: FcstdPlacement,
) -> Result<(BrepModel, SolidId), IoError> {
    let r_maj = check_positive(major_radius, "Part::Torus Radius1")?;
    let r_min = check_positive(minor_radius, "Part::Torus Radius2")?;
    let (model, solid) = make_torus(r_maj, r_min)?;
    maybe_transform_model(model, solid, placement)
}

fn run_multi_boolean(
    obj_name: &str,
    shapes: &[String],
    op: BooleanOp,
    built: &BTreeMap<String, (BrepModel, SolidId)>,
) -> Result<(BrepModel, SolidId), IoError> {
    if shapes.len() < 2 {
        return Err(IoError::InvalidInput(format!(
            "Boolean '{obj_name}' requires at least 2 operand shapes, got {}",
            shapes.len()
        )));
    }
    let first_name = &shapes[0];
    let (first_model, first_solid_id) = built.get(first_name).ok_or_else(|| {
        IoError::InvalidInput(format!(
            "Boolean '{obj_name}' references unknown operand '{first_name}'"
        ))
    })?;
    let mut acc_model = BrepModel::new();
    let mut acc_solid = copy_solid_into(first_model, *first_solid_id, &mut acc_model, None)?;

    for next_name in &shapes[1..] {
        let (rhs_model, rhs_solid) = built.get(next_name).ok_or_else(|| {
            IoError::InvalidInput(format!(
                "Boolean '{obj_name}' references unknown operand '{next_name}'"
            ))
        })?;
        let (res_model, _hist) = boolean_solids(&acc_model, acc_solid, rhs_model, *rhs_solid, op)?;
        let res_solid = first_solid(&res_model, obj_name)?;
        acc_model = res_model;
        acc_solid = res_solid;
    }
    Ok((acc_model, acc_solid))
}

fn try_overhang_coplanar_cylinder(
    base_model: &BrepModel,
    tool_obj: Option<&FcstdObject>,
    feat_id: u64,
) -> Result<Option<(BrepModel, SolidId)>, IoError> {
    let Some(tool) = tool_obj else {
        return Ok(None);
    };
    let FcstdObjectKind::Cylinder { radius, height } = tool.kind else {
        return Ok(None);
    };
    let p0 = tool.placement.position;
    let (_, _, axis) = tool.placement.axes();
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    for (_, v) in base_model.vertices.iter() {
        let rel = [v.point[0] - p0[0], v.point[1] - p0[1], v.point[2] - p0[2]];
        let t = rel[0] * axis[0] + rel[1] * axis[1] + rel[2] * axis[2];
        if t < t_min {
            t_min = t;
        }
        if t > t_max {
            t_max = t;
        }
    }
    if !t_min.is_finite() || !t_max.is_finite() {
        return Ok(None);
    }
    let overhang = (height * 1e-3).clamp(1e-3, 1.0);
    let ext_start = if (0.0 - t_min).abs() <= 1e-5 {
        overhang
    } else {
        0.0
    };
    let ext_end = if (height - t_max).abs() <= 1e-5 {
        overhang
    } else {
        0.0
    };
    if ext_start == 0.0 && ext_end == 0.0 {
        return Ok(None);
    }
    let shifted = FcstdPlacement {
        position: [
            p0[0] - ext_start * axis[0],
            p0[1] - ext_start * axis[1],
            p0[2] - ext_start * axis[2],
        ],
        quaternion: tool.placement.quaternion,
    };
    let pair = build_cylinder_solid(radius, height + ext_start + ext_end, shifted, feat_id)?;
    Ok(Some(pair))
}

fn first_solid(model: &BrepModel, label: &str) -> Result<SolidId, IoError> {
    model.solids.iter().next().map(|(id, _)| id).ok_or_else(|| {
        IoError::InvalidInput(format!(
            "Boolean operation '{label}' produced an empty solid"
        ))
    })
}

fn maybe_transform_model(
    model: BrepModel,
    solid: SolidId,
    placement: FcstdPlacement,
) -> Result<(BrepModel, SolidId), IoError> {
    if placement.is_identity() {
        return Ok((model, solid));
    }
    let mut dst = BrepModel::new();
    let new_solid = copy_solid_into(&model, solid, &mut dst, Some(placement))?;
    Ok((dst, new_solid))
}

fn transform_curve(curve: &Curve, placement: FcstdPlacement) -> Result<Curve, IoError> {
    match curve {
        Curve::Line { origin, dir } => Ok(Curve::line(
            placement.transform_point(*origin),
            placement.transform_dir(*dir),
        )?),
        Curve::Circle {
            center,
            axis,
            ref_dir,
            radius,
        } => Ok(Curve::circle(
            placement.transform_point(*center),
            placement.transform_dir(*axis),
            Some(placement.transform_dir(*ref_dir)),
            *radius,
        )?),
        Curve::Ellipse {
            center,
            axis,
            major_dir,
            major_radius,
            minor_radius,
        } => Ok(Curve::ellipse(
            placement.transform_point(*center),
            placement.transform_dir(*axis),
            placement.transform_dir(*major_dir),
            *major_radius,
            *minor_radius,
        )?),
        Curve::Nurbs(nc) => {
            let mut pts = Vec::with_capacity(nc.control_points().len());
            for &[wx, wy, wz, w] in nc.control_points() {
                let p = placement.transform_point([wx / w, wy / w, wz / w]);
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

fn transform_surface(surface: &Surface, placement: FcstdPlacement) -> Result<Surface, IoError> {
    match surface {
        Surface::Plane {
            origin,
            normal,
            u_axis,
            ..
        } => Ok(Surface::plane_with_u(
            placement.transform_point(*origin),
            placement.transform_dir(*normal),
            placement.transform_dir(*u_axis),
        )?),
        Surface::Cylinder {
            origin,
            axis,
            ref_dir,
            radius,
        } => Ok(Surface::cylinder(
            placement.transform_point(*origin),
            placement.transform_dir(*axis),
            Some(placement.transform_dir(*ref_dir)),
            *radius,
        )?),
        Surface::Cone {
            apex,
            axis,
            ref_dir,
            half_angle,
        } => Ok(Surface::cone(
            placement.transform_point(*apex),
            placement.transform_dir(*axis),
            Some(placement.transform_dir(*ref_dir)),
            *half_angle,
        )?),
        Surface::Sphere {
            center,
            axis,
            ref_dir,
            radius,
        } => Ok(Surface::sphere(
            placement.transform_point(*center),
            placement.transform_dir(*axis),
            Some(placement.transform_dir(*ref_dir)),
            *radius,
        )?),
        Surface::Torus {
            center,
            axis,
            ref_dir,
            major_radius,
            minor_radius,
        } => Ok(Surface::torus(
            placement.transform_point(*center),
            placement.transform_dir(*axis),
            Some(placement.transform_dir(*ref_dir)),
            *major_radius,
            *minor_radius,
        )?),
        Surface::Nurbs(ns) => {
            let mut pts = Vec::with_capacity(ns.control_points().len());
            for &[wx, wy, wz, w] in ns.control_points() {
                let p = placement.transform_point([wx / w, wy / w, wz / w]);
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
    placement: Option<FcstdPlacement>,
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
                placement,
            )?;
            let mut inner_loops = Vec::with_capacity(src_face.inner_loops.len());
            for &inner_loop in &src_face.inner_loops {
                inner_loops.push(map_loop_edges(
                    src, inner_loop, dst, &mut v_map, &mut e_map, placement,
                )?);
            }
            let surf = match placement {
                Some(pl) => transform_surface(&src_face.surface, pl)?,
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
    placement: Option<FcstdPlacement>,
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
            let dst_start = map_vertex(src, src_edge.start, dst, v_map, placement)?;
            let dst_end = map_vertex(src, src_edge.end, dst, v_map, placement)?;
            let curve = match placement {
                Some(pl) => transform_curve(&src_edge.curve, pl)?,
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
    placement: Option<FcstdPlacement>,
) -> Result<cadr::brep::VertexId, IoError> {
    if let Some(&existing) = v_map.get(&v_id) {
        return Ok(existing);
    }
    let src_v = src
        .vertices
        .get(v_id)
        .ok_or_else(|| IoError::InvalidInput(format!("missing source vertex {v_id:?}")))?;
    let pt = match placement {
        Some(pl) => pl.transform_point(src_v.point),
        None => src_v.point,
    };
    let new_v = dst.add_vertex(pt)?;
    v_map.insert(v_id, new_v);
    Ok(new_v)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use calibr_model::CstDocument;

    use super::*;
    use crate::threemf::write_zip_entries;

    #[test]
    fn fcstd_import_parses_varset_box_cylinder_cut_and_builds_brep_and_cst()
    -> Result<(), Box<dyn std::error::Error>> {
        let document_xml = r#"<?xml version="1.0" encoding="utf-8"?>
<Document SchemaVersion="4" ProgramVersion="1.0.0" FileVersion="1">
  <Objects Count="4">
    <Object type="App::VarSet" name="VarSet" id="1"/>
    <Object type="Part::Box" name="Box" id="2"/>
    <Object type="Part::Cylinder" name="Cylinder" id="3"/>
    <Object type="Part::Cut" name="Cut" id="4"/>
  </Objects>
  <ObjectData Count="4">
    <Object name="VarSet">
      <Properties Count="3">
        <Property name="PlateLength" type="App::PropertyLength">
          <Float value="40.0"/>
        </Property>
        <Property name="PlateWidth" type="App::PropertyLength">
          <Float value="30.0"/>
        </Property>
        <Property name="HoleRadius" type="App::PropertyLength">
          <Float value="5.0"/>
        </Property>
      </Properties>
    </Object>
    <Object name="Box">
      <Properties Count="5">
        <Property name="Label" type="App::PropertyString">
          <String value="BasePlate"/>
        </Property>
        <Property name="Length" type="App::PropertyLength">
          <Float value="40.0"/>
        </Property>
        <Property name="Width" type="App::PropertyLength">
          <Float value="30.0"/>
        </Property>
        <Property name="Height" type="App::PropertyLength">
          <Float value="10.0"/>
        </Property>
        <Property name="Placement" type="App::PropertyPlacement">
          <PropertyPlacement Px="0" Py="0" Pz="0" Q0="0" Q1="0" Q2="0" Q3="1"/>
        </Property>
      </Properties>
    </Object>
    <Object name="Cylinder">
      <Properties Count="4">
        <Property name="Label" type="App::PropertyString">
          <String value="CenterHole"/>
        </Property>
        <Property name="Radius" type="App::PropertyLength">
          <Float value="5.0"/>
        </Property>
        <Property name="Height" type="App::PropertyLength">
          <Float value="10.0"/>
        </Property>
        <Property name="Placement" type="App::PropertyPlacement">
          <PropertyPlacement Px="20" Py="15" Pz="0" Q0="0" Q1="0" Q2="0" Q3="1"/>
        </Property>
      </Properties>
    </Object>
    <Object name="Cut">
      <Properties Count="3">
        <Property name="Label" type="App::PropertyString">
          <String value="DrilledPlate"/>
        </Property>
        <Property name="Base" type="App::PropertyLink">
          <Link value="Box"/>
        </Property>
        <Property name="Tool" type="App::PropertyLink">
          <Link value="Cylinder"/>
        </Property>
      </Properties>
    </Object>
  </ObjectData>
</Document>
"#;

        let mut entries = BTreeMap::new();
        entries.insert("Document.xml".to_string(), document_xml.as_bytes().to_vec());
        let zip_bytes = write_zip_entries(&entries, true)?;

        let doc = import_fcstd_bytes(&zip_bytes)?;
        assert_eq!(doc.parameters.get("PlateLength"), Some(&40.0));
        assert_eq!(doc.parameters.get("PlateWidth"), Some(&30.0));
        assert_eq!(doc.parameters.get("HoleRadius"), Some(&5.0));
        assert_eq!(doc.objects.len(), 3);
        assert!(doc.warnings.is_empty());

        let cst_text = doc.to_calibr_cst();
        let parsed_cst = CstDocument::parse(&cst_text)?;
        assert_eq!(parsed_cst.params().len(), 3);
        assert_eq!(parsed_cst.features().len(), 3);

        let (brep, solids) = fcstd_to_brep(&doc)?;
        assert_eq!(solids.len(), 1);
        let report = brep.check_manifold_and_euler(solids[0])?;
        let expected_vol = (40.0 * 30.0 - PI * 25.0) * 10.0;
        let rel_err = (report.volume - expected_vol).abs() / expected_vol;
        assert!(
            rel_err < 0.01,
            "expected volume {expected_vol:.3}, got {:.3} (rel_err = {rel_err:.6})",
            report.volume
        );
        Ok(())
    }
}
