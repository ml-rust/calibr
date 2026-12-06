//! Local/BYOK Model Context Protocol (MCP) JSON-RPC 2.0 tool server for parametric CAD inspection,
//! dry-run CST patch diffing, lifecycle-checked commits, mass computation, and IDF 3.0 ECAD import.

use std::collections::BTreeMap;

use calibr_features::{EvaluatorConfig, evaluate_document};
use calibr_model::{
    BodyId, ConfigId, Configuration, ContentHash, CstDocument, CstPatch, Dimension, FamilyTable,
    Unit, parse_unit, to_unit,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::diff::{ModelDiff, extract_document_sketches, preview_patch_diff};
use crate::error::AiError;
use crate::idf::{idf_to_cst_document, parse_idf_emn, parse_idf_emp};

const KG_MM3_TO_KG_M3: f64 = 1e9;

/// Metadata describing an exposed MCP tool and its JSON Schema parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpToolSpec {
    /// Registered tool identifier.
    pub name: String,
    /// Human-readable description of the tool's behavior.
    pub description: String,
    /// JSON Schema describing expected `arguments`.
    #[serde(rename = "inputSchema")]
    pub input_schema: Value,
}

/// Serializable mass properties summary for a single solid body or combined assembly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MassPropertiesDto {
    /// Enclosed solid volume in cubic millimeters.
    pub volume_mm3: f64,
    /// Total boundary surface area in square millimeters.
    pub surface_area_mm2: f64,
    /// Solid mass in kilograms.
    pub mass_kg: f64,
    /// Uniform material density in kilograms per cubic meter.
    pub density_kg_m3: f64,
    /// Center of mass `[x, y, z]` in millimeters.
    pub centroid_mm: [f64; 3],
    /// Axis-aligned bounding box `([min_x, min_y, min_z], [max_x, max_y, max_z])` in millimeters.
    pub bounding_box_mm: ([f64; 3], [f64; 3]),
    /// Principal moments of inertia `[I1, I2, I3]` in `kg*mm^2`.
    pub principal_moments_kg_mm2: [f64; 3],
}

macro_rules! mass_dto {
    ($mp:expr) => {{
        let mp = $mp;
        MassPropertiesDto {
            volume_mm3: mp.volume,
            surface_area_mm2: mp.surface_area,
            mass_kg: mp.mass,
            density_kg_m3: mp.density * KG_MM3_TO_KG_M3,
            centroid_mm: mp.centroid,
            bounding_box_mm: mp.bounding_box,
            principal_moments_kg_mm2: mp.principal_moments,
        }
    }};
}

/// Per-body mass properties entry emitted by `compute_mass`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyMassReport {
    /// Body identifier.
    pub id: BodyId,
    /// Body name.
    pub name: String,
    /// Evaluated solid mass properties.
    pub mass: MassPropertiesDto,
}

/// Complete mass evaluation payload emitted by `compute_mass`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComputeMassReport {
    /// Canonical BLAKE3 hash of the evaluated document.
    pub doc_hash: ContentHash,
    /// Active configuration identifier used during evaluation.
    pub active_config: Option<ConfigId>,
    /// Per-body mass properties ordered by [`BodyId`].
    pub bodies: Vec<BodyMassReport>,
    /// Combined mass properties across all active bodies (`None` if empty).
    pub combined_mass: Option<MassPropertiesDto>,
}

/// Result returned by `apply_patch` containing the inverse undo patch and 3D diff.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApplyPatchResponse {
    /// Exact inverse patch restoring the prior CST state.
    pub inverse_patch: CstPatch,
    /// Exact semantic and 3D B-Rep diff produced by applying the patch.
    pub diff: ModelDiff,
}

/// Single resolved parameter entry returned by `resolve_parameters`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedParamDto {
    /// Parameter name.
    pub name: String,
    /// Raw CST expression string.
    pub expr: String,
    /// Evaluated magnitude expressed in `unit`.
    pub value: f64,
    /// Display unit string for `value`.
    pub unit: String,
    /// Canonical SI magnitude (`m`, `rad`, `kg`).
    pub si_value: f64,
    /// Exact dimension string.
    pub dimension: String,
}

/// Local/BYOK MCP JSON-RPC 2.0 server operating over an active parametric [`CstDocument`].
#[derive(Debug, Clone)]
pub struct McpServer {
    doc: CstDocument,
    config: EvaluatorConfig,
    tools: BTreeMap<String, McpToolSpec>,
}

impl McpServer {
    /// Creates an [`McpServer`] wrapping `doc` and evaluation configuration `config`.
    pub fn new(doc: CstDocument, config: EvaluatorConfig) -> Self {
        Self {
            doc,
            config,
            tools: default_tool_registry(),
        }
    }

    /// Creates an [`McpServer`] wrapping `doc` with [`EvaluatorConfig::default()`].
    pub fn with_default_config(doc: CstDocument) -> Self {
        Self::new(doc, EvaluatorConfig::default())
    }

    /// Returns a shared reference to the active [`CstDocument`].
    pub fn document(&self) -> &CstDocument {
        &self.doc
    }

    /// Returns a mutable reference to the active [`CstDocument`].
    pub fn document_mut(&mut self) -> &mut CstDocument {
        &mut self.doc
    }

    /// Returns the active [`EvaluatorConfig`].
    pub fn evaluator_config(&self) -> &EvaluatorConfig {
        &self.config
    }

    /// Replaces the active [`EvaluatorConfig`].
    pub fn set_evaluator_config(&mut self, config: EvaluatorConfig) {
        self.config = config;
    }

    /// Lists all registered MCP tools in deterministic sorted name order.
    pub fn list_tools(&self) -> Vec<McpToolSpec> {
        self.tools.values().cloned().collect()
    }

    /// Dispatches a raw JSON-RPC 2.0 request string (`initialize`, `tools/list`, `tools/call`)
    /// and returns a serialized JSON-RPC 2.0 response string.
    pub fn handle_json_rpc(&mut self, request_json: &str) -> String {
        let req: Value = match serde_json::from_str(request_json) {
            Ok(v) => v,
            Err(err) => {
                return encode_json_response(&jsonrpc_error(
                    Value::Null,
                    -32700,
                    &format!("parse error: {err}"),
                ));
            }
        };

        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let Some(obj) = req.as_object() else {
            return encode_json_response(&jsonrpc_error(
                id,
                -32600,
                "invalid request: expected JSON object",
            ));
        };

        if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            return encode_json_response(&jsonrpc_error(
                id,
                -32600,
                "invalid request: `jsonrpc` must equal \"2.0\"",
            ));
        }

        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            return encode_json_response(&jsonrpc_error(
                id,
                -32600,
                "invalid request: missing string `method`",
            ));
        };

        let params = obj.get("params").cloned().unwrap_or(Value::Null);
        let resp = match method {
            "initialize" => jsonrpc_result(
                id,
                json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": {
                        "tools": {
                            "listChanged": false
                        }
                    },
                    "serverInfo": {
                        "name": "calibr-mcp",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
            ),
            "notifications/initialized" => jsonrpc_result(id, Value::Null),
            "tools/list" => jsonrpc_result(
                id,
                json!({
                    "tools": self.list_tools()
                }),
            ),
            "tools/call" => self.handle_tools_call(id, params),
            other => jsonrpc_error(id, -32601, &format!("method not found: {other}")),
        };

        encode_json_response(&resp)
    }

    /// Executes registered MCP tool `name` with JSON `arguments`, returning structured JSON output.
    pub fn call_tool(&mut self, name: &str, arguments: Value) -> Result<Value, AiError> {
        if !self.tools.contains_key(name) {
            return Err(AiError::UnknownTool(name.to_string()));
        }
        let args = if arguments.is_null() {
            json!({})
        } else {
            arguments
        };

        match name {
            "inspect_document" => self.tool_inspect_document(),
            "resolve_parameters" => self.tool_resolve_parameters(args),
            "compute_mass" => self.tool_compute_mass(args),
            "dry_run_patch" => self.tool_dry_run_patch(args),
            "apply_patch" => self.tool_apply_patch(args),
            "import_idf_board" => self.tool_import_idf_board(args),
            _ => Err(AiError::UnknownTool(name.to_string())),
        }
    }

    fn handle_tools_call(&mut self, id: Value, params: Value) -> Value {
        let Some(obj) = params.as_object() else {
            return jsonrpc_error(id, -32602, "invalid params: expected object for tools/call");
        };
        let Some(name) = obj.get("name").and_then(Value::as_str) else {
            return jsonrpc_error(id, -32602, "invalid params: missing string `name`");
        };
        let arguments = obj.get("arguments").cloned().unwrap_or_else(|| json!({}));

        match self.call_tool(name, arguments) {
            Ok(payload) => {
                let text = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string());
                jsonrpc_result(
                    id,
                    json!({
                        "content": [
                            {
                                "type": "text",
                                "text": text
                            }
                        ],
                        "structuredContent": payload,
                        "isError": false
                    }),
                )
            }
            Err(err) => {
                let code = match err {
                    AiError::UnknownTool(_) | AiError::InvalidInput(_) => -32602,
                    AiError::JsonRpc(_) => -32600,
                    _ => -32000,
                };
                jsonrpc_error(id, code, &err.to_string())
            }
        }
    }

    fn tool_inspect_document(&self) -> Result<Value, AiError> {
        let header = self.doc.header();
        let params: Vec<Value> = self
            .doc
            .params()
            .into_iter()
            .map(|p| {
                json!({
                    "name": p.name,
                    "expr": p.expr,
                })
            })
            .collect();
        let bodies: Vec<Value> = self
            .doc
            .bodies()
            .into_iter()
            .map(|b| {
                json!({
                    "id": b.id,
                    "name": b.name,
                })
            })
            .collect();
        let features: Vec<Value> = self
            .doc
            .features()
            .into_iter()
            .map(|f| {
                json!({
                    "id": f.id,
                    "kind": f.kind,
                    "name": f.name,
                    "suppressed": f.suppressed,
                    "body": f.body,
                    "deps": f.deps,
                    "params": f.params,
                })
            })
            .collect();
        let configs: Vec<Configuration> = self
            .doc
            .configs()
            .into_iter()
            .map(Configuration::from)
            .collect();

        Ok(json!({
            "header": header,
            "lifecycle": header.lifecycle,
            "content_hash": self.doc.content_hash().to_hex(),
            "params": params,
            "bodies": bodies,
            "features": features,
            "configs": configs,
        }))
    }

    fn tool_resolve_parameters(&self, args: Value) -> Result<Value, AiError> {
        #[derive(Deserialize)]
        struct ResolveArgs {
            #[serde(default)]
            config_id: Option<ConfigId>,
            #[serde(default)]
            unit: Option<String>,
            #[serde(default)]
            units: Option<String>,
            #[serde(default)]
            length_unit: Option<String>,
            #[serde(default)]
            angle_unit: Option<String>,
            #[serde(default)]
            mass_unit: Option<String>,
        }

        let parsed: ResolveArgs = serde_json::from_value(args)
            .map_err(|err| AiError::InvalidInput(format!("resolve_parameters: {err}")))?;

        let header_unit = self.doc.header().units;
        let mut length_unit = if header_unit.dimension() == Dimension::LENGTH {
            header_unit
        } else {
            Unit::Mm
        };
        let mut angle_unit = if header_unit.dimension() == Dimension::ANGLE {
            header_unit
        } else {
            Unit::Deg
        };
        let mut mass_unit = if header_unit.dimension() == Dimension::MASS {
            header_unit
        } else {
            Unit::Kg
        };

        if let Some(u_str) = parsed.unit.or(parsed.units) {
            let u = parse_unit(&u_str)?;
            match u.dimension() {
                d if d == Dimension::LENGTH => length_unit = u,
                d if d == Dimension::ANGLE => angle_unit = u,
                d if d == Dimension::MASS => mass_unit = u,
                _ => {
                    return Err(AiError::InvalidInput(format!(
                        "unsupported display unit `{u}` for parameter resolution"
                    )));
                }
            }
        }
        if let Some(lu) = parsed.length_unit {
            let u = parse_unit(&lu)?;
            if u.dimension() != Dimension::LENGTH {
                return Err(AiError::InvalidInput(format!(
                    "`length_unit` must be a length unit, got `{lu}`"
                )));
            }
            length_unit = u;
        }
        if let Some(au) = parsed.angle_unit {
            let u = parse_unit(&au)?;
            if u.dimension() != Dimension::ANGLE {
                return Err(AiError::InvalidInput(format!(
                    "`angle_unit` must be an angle unit, got `{au}`"
                )));
            }
            angle_unit = u;
        }
        if let Some(mu) = parsed.mass_unit {
            let u = parse_unit(&mu)?;
            if u.dimension() != Dimension::MASS {
                return Err(AiError::InvalidInput(format!(
                    "`mass_unit` must be a mass unit, got `{mu}`"
                )));
            }
            mass_unit = u;
        }

        let table = FamilyTable::from_document(&self.doc)?;
        let resolved = table.resolve(&self.doc, parsed.config_id)?;
        let mut parameters = Vec::with_capacity(resolved.parameters.eval_order().len());

        for name in resolved.parameters.eval_order() {
            let Some(qty) = resolved.parameters.get(name) else {
                continue;
            };
            let raw_expr = resolved
                .parameters
                .raw_exprs()
                .get(name)
                .cloned()
                .unwrap_or_default();

            let (value, unit_str) = if qty.dim == Dimension::LENGTH {
                (to_unit(qty, length_unit)?, length_unit.as_str().to_string())
            } else if qty.dim == Dimension::ANGLE {
                (to_unit(qty, angle_unit)?, angle_unit.as_str().to_string())
            } else if qty.dim == Dimension::MASS {
                (to_unit(qty, mass_unit)?, mass_unit.as_str().to_string())
            } else if qty.dim == Dimension::DIMENSIONLESS {
                (qty.value, Unit::Dimensionless.as_str().to_string())
            } else if qty.dim.angle == 0 && qty.dim.mass == 0 {
                let scale = length_unit.si_scale().powi(i32::from(qty.dim.length));
                (
                    qty.value / scale,
                    format!("{}^{}", length_unit.as_str(), qty.dim.length),
                )
            } else {
                (qty.value, qty.dim.to_string())
            };

            parameters.push(ResolvedParamDto {
                name: name.clone(),
                expr: raw_expr,
                value,
                unit: unit_str,
                si_value: qty.value,
                dimension: qty.dim.to_string(),
            });
        }

        Ok(json!({
            "active_config": resolved.active_config,
            "parameters": parameters,
        }))
    }

    fn tool_compute_mass(&self, args: Value) -> Result<Value, AiError> {
        #[derive(Deserialize)]
        struct MassArgs {
            #[serde(default)]
            config_id: Option<ConfigId>,
            #[serde(default)]
            density_kg_m3: Option<f64>,
        }

        let parsed: MassArgs = serde_json::from_value(args)
            .map_err(|err| AiError::InvalidInput(format!("compute_mass: {err}")))?;

        let mut cfg = self.config;
        if let Some(density) = parsed.density_kg_m3 {
            cfg.density_kg_m3 = density;
        }

        let sketches = extract_document_sketches(&self.doc, parsed.config_id)?;
        let eval = evaluate_document(&self.doc, parsed.config_id, &sketches, &cfg)?;

        let bodies = eval
            .bodies
            .iter()
            .map(|(&id, b)| BodyMassReport {
                id,
                name: b.name.clone(),
                mass: mass_dto!(&b.mass),
            })
            .collect();

        let combined_mass = eval.combined_mass.as_ref().map(|m| mass_dto!(m));

        let report = ComputeMassReport {
            doc_hash: eval.doc_hash,
            active_config: eval.active_config,
            bodies,
            combined_mass,
        };
        serde_json::to_value(report)
            .map_err(|err| AiError::InvalidInput(format!("serialize mass report: {err}")))
    }

    fn tool_dry_run_patch(&self, args: Value) -> Result<Value, AiError> {
        let (patch, config_id) = parse_patch_args(args, "dry_run_patch")?;
        let diff = preview_patch_diff(&self.doc, &patch, config_id, &self.config)?;
        serde_json::to_value(diff)
            .map_err(|err| AiError::InvalidInput(format!("serialize model diff: {err}")))
    }

    fn tool_apply_patch(&mut self, args: Value) -> Result<Value, AiError> {
        let (patch, config_id) = parse_patch_args(args, "apply_patch")?;
        let diff = preview_patch_diff(&self.doc, &patch, config_id, &self.config)?;
        let inverse_patch = self.doc.apply_patch(&patch)?;
        let response = ApplyPatchResponse {
            inverse_patch,
            diff,
        };
        serde_json::to_value(response)
            .map_err(|err| AiError::InvalidInput(format!("serialize apply_patch response: {err}")))
    }

    fn tool_import_idf_board(&mut self, args: Value) -> Result<Value, AiError> {
        #[derive(Deserialize)]
        struct ImportIdfArgs {
            emn: String,
            #[serde(default)]
            emp: Option<String>,
            #[serde(default = "default_true")]
            set_active: bool,
        }

        const fn default_true() -> bool {
            true
        }

        let parsed: ImportIdfArgs = serde_json::from_value(args)
            .map_err(|err| AiError::InvalidInput(format!("import_idf_board: {err}")))?;
        let board = parse_idf_emn(&parsed.emn)?;
        let lib = match parsed.emp {
            Some(emp_src) if !emp_src.trim().is_empty() => parse_idf_emp(&emp_src)?,
            _ => BTreeMap::new(),
        };
        let doc = idf_to_cst_document(&board, &lib)?;
        if parsed.set_active {
            self.doc = doc.clone();
        }

        Ok(json!({
            "board_name": board.board_name,
            "content_hash": doc.content_hash().to_hex(),
            "body_count": doc.bodies().len(),
            "feature_count": doc.features().len(),
            "cst_text": doc.to_text(),
            "board": board,
            "document": doc,
        }))
    }
}

fn parse_patch_args(args: Value, tool_name: &str) -> Result<(CstPatch, Option<ConfigId>), AiError> {
    #[derive(Deserialize)]
    struct WrappedPatchArgs {
        patch: CstPatch,
        #[serde(default)]
        config_id: Option<ConfigId>,
    }

    if args.get("patch").is_some() {
        let parsed: WrappedPatchArgs = serde_json::from_value(args)
            .map_err(|err| AiError::InvalidInput(format!("{tool_name}: {err}")))?;
        Ok((parsed.patch, parsed.config_id))
    } else {
        let patch: CstPatch = serde_json::from_value(args)
            .map_err(|err| AiError::InvalidInput(format!("{tool_name}: {err}")))?;
        Ok((patch, None))
    }
}

fn default_tool_registry() -> BTreeMap<String, McpToolSpec> {
    let specs = [
        McpToolSpec {
            name: "inspect_document".to_string(),
            description: "Inspect active CST document header, lifecycle, parameters, bodies, features, and configurations.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        },
        McpToolSpec {
            name: "resolve_parameters".to_string(),
            description: "Resolve FamilyTable parametric expressions in requested physical units.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "config_id": { "type": ["integer", "null"] },
                    "unit": { "type": "string" },
                    "length_unit": { "type": "string" },
                    "angle_unit": { "type": "string" },
                    "mass_unit": { "type": "string" }
                }
            }),
        },
        McpToolSpec {
            name: "compute_mass".to_string(),
            description: "Evaluate active 3D B-Rep bodies and return per-body and combined mass properties.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "config_id": { "type": ["integer", "null"] },
                    "density_kg_m3": { "type": "number" }
                }
            }),
        },
        McpToolSpec {
            name: "dry_run_patch".to_string(),
            description: "Stage and evaluate a CstPatch on a clone without mutating the active document, returning exact 3D ModelDiff.".to_string(),
            input_schema: json!({
                "type": "object",
                "required": ["patch"],
                "properties": {
                    "patch": { "type": "object" },
                    "config_id": { "type": ["integer", "null"] }
                }
            }),
        },
        McpToolSpec {
            name: "apply_patch".to_string(),
            description: "Validate, evaluate, and commit a CstPatch to the active document respecting lifecycle editability, returning inverse CstPatch and ModelDiff.".to_string(),
            input_schema: json!({
                "type": "object",
                "required": ["patch"],
                "properties": {
                    "patch": { "type": "object" },
                    "config_id": { "type": ["integer", "null"] }
                }
            }),
        },
        McpToolSpec {
            name: "import_idf_board".to_string(),
            description: "Parse IDF 3.0 .emn board and optional .emp footprint library into a live multi-body parametric CstDocument.".to_string(),
            input_schema: json!({
                "type": "object",
                "required": ["emn"],
                "properties": {
                    "emn": { "type": "string" },
                    "emp": { "type": ["string", "null"] },
                    "set_active": { "type": "boolean" }
                }
            }),
        },
    ];

    specs
        .into_iter()
        .map(|spec| (spec.name.clone(), spec))
        .collect()
}

fn jsonrpc_result(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn jsonrpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

fn encode_json_response(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_else(|err| {
        let msg = err.to_string().replace('"', "\\\"");
        format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{{\"code\":-32603,\"message\":\"serialization error: {msg}\"}}}}"
        )
    })
}

#[cfg(test)]
mod tests {
    use calibr_model::Unit;

    use super::*;

    #[test]
    fn mcp_unknown_tool_returns_error() -> Result<(), Box<dyn std::error::Error>> {
        let doc = CstDocument::new(Unit::Mm);
        let mut server = McpServer::with_default_config(doc);
        let err = server.call_tool("nonexistent", json!({}));
        assert!(matches!(err, Err(AiError::UnknownTool(ref name)) if name == "nonexistent"));
        assert_eq!(server.list_tools().len(), 6);
        Ok(())
    }

    #[test]
    fn mcp_compute_mass_and_dry_run_evaluate_sketch_backed_part()
    -> Result<(), Box<dyn std::error::Error>> {
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "param w = 20 mm\n",
            "param h = 10 mm\n",
            "param t = 5 mm\n",
            "body 1 \"Plate\"\n",
            "feature 1 sketch \"BaseSketch\" {\n",
            "    width = w\n",
            "    height = h\n",
            "}\n",
            "feature 2 extrude \"Pad\" body=1 deps=1 {\n",
            "    sketch = \"BaseSketch\"\n",
            "    distance = t\n",
            "}\n",
        );
        let doc = CstDocument::parse(src)?;
        let mut server = McpServer::with_default_config(doc);

        let mass_val = server.call_tool("compute_mass", json!({}))?;
        let report: ComputeMassReport = serde_json::from_value(mass_val)?;
        assert_eq!(report.bodies.len(), 1);
        assert!(
            (report.bodies[0].mass.volume_mm3 - 1000.0).abs() < 1e-4,
            "expected 1000 mm^3, got {}",
            report.bodies[0].mass.volume_mm3
        );

        let patch = CstPatch::single(calibr_model::PatchOp::UpsertParam {
            name: "t".to_string(),
            expr: "8 mm".to_string(),
        });
        let diff_val = server.call_tool("dry_run_patch", json!({ "patch": patch }))?;
        let diff: ModelDiff = serde_json::from_value(diff_val)?;
        assert!(
            (diff.summary.volume_delta_mm3 - 600.0).abs() < 1e-4,
            "expected +600 mm^3, got {}",
            diff.summary.volume_delta_mm3
        );
        Ok(())
    }
}
