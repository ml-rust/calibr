//! glTF 2.0 binary (`.glb`) scene and PBR mesh import and export.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::IoError;
use crate::math::{
    canon_f32, canon_f64, compute_smooth_vertex_normals, cross3, dot3, normalize_or_default,
};
use crate::model::{ForeignMetadata, IoColorRgba, IoMesh, PbrMaterial};

const GLB_MAGIC: [u8; 4] = *b"glTF";
const GLB_VERSION: u32 = 2;
const CHUNK_TYPE_JSON: u32 = 0x4E4F_534A;
const CHUNK_TYPE_BIN: u32 = 0x004E_4942;

const COMPONENT_UNSIGNED_BYTE: u32 = 5121;
const COMPONENT_UNSIGNED_SHORT: u32 = 5123;
const COMPONENT_UNSIGNED_INT: u32 = 5125;
const COMPONENT_FLOAT: u32 = 5126;

const TARGET_ARRAY_BUFFER: u32 = 34962;
const TARGET_ELEMENT_ARRAY_BUFFER: u32 = 34963;
const MODE_TRIANGLES: u32 = 4;

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GltfRoot {
    asset: GltfAsset,
    #[serde(skip_serializing_if = "Option::is_none")]
    scene: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    scenes: Vec<GltfScene>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    nodes: Vec<GltfNode>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    meshes: Vec<GltfMesh>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    materials: Vec<GltfMaterial>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    accessors: Vec<GltfAccessor>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    buffer_views: Vec<GltfBufferView>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    buffers: Vec<GltfBuffer>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    extras: Option<serde_json::Value>,
}

#[derive(Debug, Serialize, Deserialize)]
#[allow(dead_code)]
struct GltfAsset {
    version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    generator: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct GltfScene {
    #[serde(default)]
    nodes: Vec<usize>,
}

#[derive(Debug, Serialize, Deserialize)]
struct GltfNode {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mesh: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    children: Vec<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    matrix: Option<[f64; 16]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    translation: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rotation: Option<[f64; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    scale: Option<[f64; 3]>,
}

#[derive(Debug, Serialize, Deserialize)]
struct GltfMesh {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    primitives: Vec<GltfPrimitive>,
}

#[derive(Debug, Serialize, Deserialize)]
struct GltfPrimitive {
    attributes: BTreeMap<String, usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    indices: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    material: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mode: Option<u32>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code)]
struct GltfMaterial {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pbr_metallic_roughness: Option<GltfPbrMetallicRoughness>,
    #[serde(skip_serializing_if = "Option::is_none")]
    emissive_factor: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    double_sided: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    alpha_mode: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code)]
struct GltfPbrMetallicRoughness {
    #[serde(skip_serializing_if = "Option::is_none")]
    base_color_factor: Option<[f32; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    metallic_factor: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    roughness_factor: Option<f32>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code)]
struct GltfAccessor {
    #[serde(skip_serializing_if = "Option::is_none")]
    buffer_view: Option<usize>,
    #[serde(default)]
    byte_offset: usize,
    component_type: u32,
    count: usize,
    #[serde(rename = "type")]
    accessor_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    min: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max: Option<Vec<f64>>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code)]
struct GltfBufferView {
    buffer: usize,
    #[serde(default)]
    byte_offset: usize,
    byte_length: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    byte_stride: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    target: Option<u32>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GltfBuffer {
    byte_length: usize,
}

/// Node inside a hierarchical glTF 2.0 scene graph for multi-body assembly export.
#[derive(Debug, Clone, PartialEq)]
pub struct GltfSceneNode {
    /// Human-readable node name.
    pub name: String,
    /// Optional mesh geometry attached to this node.
    pub mesh: Option<IoMesh>,
    /// Optional local translation `[x, y, z]`.
    pub translation: Option<[f64; 3]>,
    /// Optional local unit quaternion rotation `[x, y, z, w]`.
    pub rotation: Option<[f64; 4]>,
    /// Optional local scale `[sx, sy, sz]`.
    pub scale: Option<[f64; 3]>,
    /// Nested child nodes transformed relative to this node.
    pub children: Vec<GltfSceneNode>,
}

struct GlbBuilder {
    bin_buf: Vec<u8>,
    buffer_views: Vec<GltfBufferView>,
    accessors: Vec<GltfAccessor>,
    materials: Vec<GltfMaterial>,
    meshes: Vec<GltfMesh>,
    nodes: Vec<GltfNode>,
    root_extras: Option<serde_json::Value>,
}

impl GlbBuilder {
    fn new() -> Self {
        Self {
            bin_buf: Vec::new(),
            buffer_views: Vec::new(),
            accessors: Vec::new(),
            materials: Vec::new(),
            meshes: Vec::new(),
            nodes: Vec::new(),
            root_extras: None,
        }
    }

    #[inline]
    fn align_bin_4(&mut self) {
        while !self.bin_buf.len().is_multiple_of(4) {
            self.bin_buf.push(0x00);
        }
    }

    fn append_mesh(&mut self, mesh: &IoMesh) -> Result<usize, IoError> {
        mesh.validate()?;
        if mesh.positions.is_empty() || mesh.triangles.is_empty() {
            return Err(IoError::InvalidInput(format!(
                "GLB mesh '{}' must contain at least one position and one triangle",
                mesh.name
            )));
        }
        if self.root_extras.is_none() {
            self.root_extras = extract_gltf_extras(mesh)?;
        }

        // POSITION bufferView + accessor (4-byte aligned, with min/max bounds).
        self.align_bin_4();
        let pos_offset = self.bin_buf.len();
        let mut min_f32 = [f32::INFINITY; 3];
        let mut max_f32 = [f32::NEG_INFINITY; 3];
        for &p in &mesh.positions {
            let pf = [
                canon_f32(p[0] as f32),
                canon_f32(p[1] as f32),
                canon_f32(p[2] as f32),
            ];
            if !pf[0].is_finite() || !pf[1].is_finite() || !pf[2].is_finite() {
                return Err(IoError::InvalidInput(format!(
                    "GLB mesh '{}' position overflows f32",
                    mesh.name
                )));
            }
            for k in 0..3 {
                min_f32[k] = min_f32[k].min(pf[k]);
                max_f32[k] = max_f32[k].max(pf[k]);
                self.bin_buf.extend_from_slice(&pf[k].to_le_bytes());
            }
        }
        let pos_len = self.bin_buf.len() - pos_offset;
        let pos_bv = self.buffer_views.len();
        self.buffer_views.push(GltfBufferView {
            buffer: 0,
            byte_offset: pos_offset,
            byte_length: pos_len,
            byte_stride: None,
            target: Some(TARGET_ARRAY_BUFFER),
        });
        let pos_acc = self.accessors.len();
        self.accessors.push(GltfAccessor {
            buffer_view: Some(pos_bv),
            byte_offset: 0,
            component_type: COMPONENT_FLOAT,
            count: mesh.positions.len(),
            accessor_type: "VEC3".to_string(),
            min: Some(vec![
                canon_f64(min_f32[0] as f64),
                canon_f64(min_f32[1] as f64),
                canon_f64(min_f32[2] as f64),
            ]),
            max: Some(vec![
                canon_f64(max_f32[0] as f64),
                canon_f64(max_f32[1] as f64),
                canon_f64(max_f32[2] as f64),
            ]),
        });

        // NORMAL bufferView + accessor.
        self.align_bin_4();
        let computed_normals;
        let normals: &[[f64; 3]] = match &mesh.normals {
            Some(n) => n,
            None => {
                computed_normals = compute_smooth_vertex_normals(&mesh.positions, &mesh.triangles);
                &computed_normals
            }
        };
        let nrm_offset = self.bin_buf.len();
        let mut nrm_min = [f32::INFINITY; 3];
        let mut nrm_max = [f32::NEG_INFINITY; 3];
        for &n in normals {
            let unit = normalize_or_default(n, [0.0, 0.0, 1.0]);
            for (k, coord) in unit.into_iter().enumerate() {
                let nf = canon_f32(coord as f32);
                nrm_min[k] = nrm_min[k].min(nf);
                nrm_max[k] = nrm_max[k].max(nf);
                self.bin_buf.extend_from_slice(&nf.to_le_bytes());
            }
        }
        let nrm_len = self.bin_buf.len() - nrm_offset;
        let nrm_bv = self.buffer_views.len();
        self.buffer_views.push(GltfBufferView {
            buffer: 0,
            byte_offset: nrm_offset,
            byte_length: nrm_len,
            byte_stride: None,
            target: Some(TARGET_ARRAY_BUFFER),
        });
        let nrm_acc = self.accessors.len();
        self.accessors.push(GltfAccessor {
            buffer_view: Some(nrm_bv),
            byte_offset: 0,
            component_type: COMPONENT_FLOAT,
            count: normals.len(),
            accessor_type: "VEC3".to_string(),
            min: Some(vec![
                canon_f64(nrm_min[0] as f64),
                canon_f64(nrm_min[1] as f64),
                canon_f64(nrm_min[2] as f64),
            ]),
            max: Some(vec![
                canon_f64(nrm_max[0] as f64),
                canon_f64(nrm_max[1] as f64),
                canon_f64(nrm_max[2] as f64),
            ]),
        });

        // Optional TEXCOORD_0 bufferView + accessor.
        let uv_acc = if !mesh.uvs.is_empty() {
            self.align_bin_4();
            let uv_offset = self.bin_buf.len();
            let mut uv_min = [f32::INFINITY; 2];
            let mut uv_max = [f32::NEG_INFINITY; 2];
            for &uv in &mesh.uvs {
                let uf = [canon_f32(uv[0]), canon_f32(uv[1])];
                for k in 0..2 {
                    uv_min[k] = uv_min[k].min(uf[k]);
                    uv_max[k] = uv_max[k].max(uf[k]);
                    self.bin_buf.extend_from_slice(&uf[k].to_le_bytes());
                }
            }
            let uv_len = self.bin_buf.len() - uv_offset;
            let uv_bv = self.buffer_views.len();
            self.buffer_views.push(GltfBufferView {
                buffer: 0,
                byte_offset: uv_offset,
                byte_length: uv_len,
                byte_stride: None,
                target: Some(TARGET_ARRAY_BUFFER),
            });
            let acc_i = self.accessors.len();
            self.accessors.push(GltfAccessor {
                buffer_view: Some(uv_bv),
                byte_offset: 0,
                component_type: COMPONENT_FLOAT,
                count: mesh.uvs.len(),
                accessor_type: "VEC2".to_string(),
                min: Some(vec![
                    canon_f64(uv_min[0] as f64),
                    canon_f64(uv_min[1] as f64),
                ]),
                max: Some(vec![
                    canon_f64(uv_max[0] as f64),
                    canon_f64(uv_max[1] as f64),
                ]),
            });
            Some(acc_i)
        } else {
            None
        };

        // UNSIGNED_INT triangle index bufferView + accessor.
        self.align_bin_4();
        let idx_offset = self.bin_buf.len();
        let mut idx_min = u32::MAX;
        let mut idx_max = 0u32;
        for &[a, b, c] in &mesh.triangles {
            for vi in [a, b, c] {
                let u = u32::try_from(vi).map_err(|_| {
                    IoError::InvalidInput("GLB vertex index exceeds u32::MAX".to_string())
                })?;
                idx_min = idx_min.min(u);
                idx_max = idx_max.max(u);
                self.bin_buf.extend_from_slice(&u.to_le_bytes());
            }
        }
        let idx_len = self.bin_buf.len() - idx_offset;
        let idx_bv = self.buffer_views.len();
        self.buffer_views.push(GltfBufferView {
            buffer: 0,
            byte_offset: idx_offset,
            byte_length: idx_len,
            byte_stride: None,
            target: Some(TARGET_ELEMENT_ARRAY_BUFFER),
        });
        let idx_acc = self.accessors.len();
        self.accessors.push(GltfAccessor {
            buffer_view: Some(idx_bv),
            byte_offset: 0,
            component_type: COMPONENT_UNSIGNED_INT,
            count: mesh.triangles.len() * 3,
            accessor_type: "SCALAR".to_string(),
            min: Some(vec![f64::from(idx_min)]),
            max: Some(vec![f64::from(idx_max)]),
        });

        let material_idx = if let Some(mat) = &mesh.material {
            let mat_i = self.materials.len();
            let alpha_mode = if mat.base_color_factor[3] < 1.0 - 1e-6 {
                Some("BLEND".to_string())
            } else {
                None
            };
            let emissive = if mat.emissive_factor.iter().any(|&e| e > 0.0) {
                Some([
                    canon_f32(mat.emissive_factor[0]),
                    canon_f32(mat.emissive_factor[1]),
                    canon_f32(mat.emissive_factor[2]),
                ])
            } else {
                None
            };
            self.materials.push(GltfMaterial {
                name: Some(mat.name.clone()),
                pbr_metallic_roughness: Some(GltfPbrMetallicRoughness {
                    base_color_factor: Some([
                        canon_f32(mat.base_color_factor[0]),
                        canon_f32(mat.base_color_factor[1]),
                        canon_f32(mat.base_color_factor[2]),
                        canon_f32(mat.base_color_factor[3]),
                    ]),
                    metallic_factor: Some(canon_f32(mat.metallic_factor)),
                    roughness_factor: Some(canon_f32(mat.roughness_factor)),
                }),
                emissive_factor: emissive,
                double_sided: if mat.double_sided { Some(true) } else { None },
                alpha_mode,
            });
            Some(mat_i)
        } else {
            mesh.color.map(|c| {
                let mat_i = self.materials.len();
                let alpha_mode = if c.a < 1.0 - 1e-6 {
                    Some("BLEND".to_string())
                } else {
                    None
                };
                self.materials.push(GltfMaterial {
                    name: Some(format!("{}_material", mesh.name)),
                    pbr_metallic_roughness: Some(GltfPbrMetallicRoughness {
                        base_color_factor: Some([c.r, c.g, c.b, c.a]),
                        metallic_factor: Some(0.0),
                        roughness_factor: Some(0.6),
                    }),
                    emissive_factor: None,
                    double_sided: None,
                    alpha_mode,
                });
                mat_i
            })
        };

        let mut attributes = BTreeMap::new();
        attributes.insert("NORMAL".to_string(), nrm_acc);
        attributes.insert("POSITION".to_string(), pos_acc);
        if let Some(u_acc) = uv_acc {
            attributes.insert("TEXCOORD_0".to_string(), u_acc);
        }

        let mesh_idx = self.meshes.len();
        self.meshes.push(GltfMesh {
            name: Some(mesh.name.clone()),
            primitives: vec![GltfPrimitive {
                attributes,
                indices: Some(idx_acc),
                material: material_idx,
                mode: Some(MODE_TRIANGLES),
            }],
        });
        Ok(mesh_idx)
    }

    fn append_scene_node(&mut self, node: &GltfSceneNode) -> Result<usize, IoError> {
        if let Some(t) = node.translation
            && t.iter().any(|v| !v.is_finite())
        {
            return Err(IoError::InvalidInput(format!(
                "GLB node '{}' translation contains non-finite value",
                node.name
            )));
        }
        if let Some(r) = node.rotation
            && r.iter().any(|v| !v.is_finite())
        {
            return Err(IoError::InvalidInput(format!(
                "GLB node '{}' rotation contains non-finite value",
                node.name
            )));
        }
        if let Some(s) = node.scale
            && s.iter().any(|v| !v.is_finite())
        {
            return Err(IoError::InvalidInput(format!(
                "GLB node '{}' scale contains non-finite value",
                node.name
            )));
        }

        let mesh_idx = match &node.mesh {
            Some(m) => Some(self.append_mesh(m)?),
            None => None,
        };

        // Reserve parent slot before recursing so root indices stay deterministic.
        let node_idx = self.nodes.len();
        self.nodes.push(GltfNode {
            name: Some(node.name.clone()),
            mesh: mesh_idx,
            children: Vec::new(),
            matrix: None,
            translation: node.translation,
            rotation: node.rotation,
            scale: node.scale,
        });

        let mut child_indices = Vec::with_capacity(node.children.len());
        for child in &node.children {
            child_indices.push(self.append_scene_node(child)?);
        }
        if let Some(slot) = self.nodes.get_mut(node_idx) {
            slot.children = child_indices;
        }
        Ok(node_idx)
    }

    fn finish(mut self, scene_nodes: Vec<usize>) -> Result<Vec<u8>, IoError> {
        self.align_bin_4();

        let root = GltfRoot {
            asset: GltfAsset {
                version: "2.0".to_string(),
                generator: Some("calibr-io".to_string()),
            },
            scene: Some(0),
            scenes: vec![GltfScene { nodes: scene_nodes }],
            nodes: self.nodes,
            meshes: self.meshes,
            materials: self.materials,
            accessors: self.accessors,
            buffer_views: self.buffer_views,
            buffers: vec![GltfBuffer {
                byte_length: self.bin_buf.len(),
            }],
            extras: self.root_extras,
        };

        let mut json_buf = serde_json::to_vec(&root)?;
        while !json_buf.len().is_multiple_of(4) {
            json_buf.push(b' ');
        }

        let json_chunk_len = u32::try_from(json_buf.len())
            .map_err(|_| IoError::InvalidInput("GLB JSON chunk exceeds u32::MAX".to_string()))?;
        let bin_chunk_len = u32::try_from(self.bin_buf.len())
            .map_err(|_| IoError::InvalidInput("GLB BIN chunk exceeds u32::MAX".to_string()))?;
        let total_len = 12usize
            .checked_add(8 + json_buf.len())
            .and_then(|n| n.checked_add(8 + self.bin_buf.len()))
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| {
                IoError::InvalidInput("GLB total byte size exceeds u32::MAX".to_string())
            })?;

        let mut glb = Vec::with_capacity(total_len as usize);
        glb.extend_from_slice(&GLB_MAGIC);
        glb.extend_from_slice(&GLB_VERSION.to_le_bytes());
        glb.extend_from_slice(&total_len.to_le_bytes());

        glb.extend_from_slice(&json_chunk_len.to_le_bytes());
        glb.extend_from_slice(&CHUNK_TYPE_JSON.to_le_bytes());
        glb.extend_from_slice(&json_buf);

        glb.extend_from_slice(&bin_chunk_len.to_le_bytes());
        glb.extend_from_slice(&CHUNK_TYPE_BIN.to_le_bytes());
        glb.extend_from_slice(&self.bin_buf);

        Ok(glb)
    }
}

/// Exports `meshes` as a glTF 2.0 binary (`.glb`) payload with `POSITION`, `NORMAL`,
/// optional `TEXCOORD_0`, `UNSIGNED_INT` indices, and PBR `pbrMetallicRoughness` materials.
pub fn export_glb(meshes: &[IoMesh]) -> Result<Vec<u8>, IoError> {
    if meshes.is_empty() {
        return Err(IoError::InvalidInput(
            "cannot export GLB with zero meshes".to_string(),
        ));
    }

    let mut builder = GlbBuilder::new();
    let mut scene_nodes = Vec::with_capacity(meshes.len());
    for mesh in meshes {
        let mesh_idx = builder.append_mesh(mesh)?;
        let node_idx = builder.nodes.len();
        builder.nodes.push(GltfNode {
            name: Some(mesh.name.clone()),
            mesh: Some(mesh_idx),
            children: Vec::new(),
            matrix: None,
            translation: None,
            rotation: None,
            scale: None,
        });
        scene_nodes.push(node_idx);
    }
    builder.finish(scene_nodes)
}

/// Exports a multi-node hierarchical scene graph as a glTF 2.0 binary (`.glb`) payload
/// with per-body `PbrMaterial`, `TEXCOORD_0`, and TRS node transforms.
pub fn export_glb_scene(roots: &[GltfSceneNode]) -> Result<Vec<u8>, IoError> {
    if roots.is_empty() {
        return Err(IoError::InvalidInput(
            "cannot export GLB scene with zero root nodes".to_string(),
        ));
    }

    let mut builder = GlbBuilder::new();
    let mut scene_nodes = Vec::with_capacity(roots.len());
    for root in roots {
        scene_nodes.push(builder.append_scene_node(root)?);
    }
    builder.finish(scene_nodes)
}

/// Imports a glTF 2.0 binary (`.glb`) payload, validating header/chunk bounds and applying node transforms.
pub fn import_glb(bytes: &[u8]) -> Result<Vec<IoMesh>, IoError> {
    if bytes.len() < 12 {
        return Err(IoError::Parse {
            format: "GLB".to_string(),
            message: "truncated GLB header (< 12 bytes)".to_string(),
        });
    }
    if bytes[0..4] != GLB_MAGIC {
        return Err(IoError::Parse {
            format: "GLB".to_string(),
            message: "invalid GLB magic bytes (expected 'glTF')".to_string(),
        });
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != GLB_VERSION {
        return Err(IoError::Parse {
            format: "GLB".to_string(),
            message: format!("unsupported glTF version {version} (expected 2)"),
        });
    }
    let declared_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if declared_len < 12 || declared_len != bytes.len() {
        return Err(IoError::Parse {
            format: "GLB".to_string(),
            message: format!(
                "GLB declared length ({declared_len}) does not match byte length ({})",
                bytes.len()
            ),
        });
    }

    let mut offset = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    let mut bin_slice: &[u8] = &[];
    let mut seen_bin = false;

    while offset < declared_len {
        let hdr_end = offset.checked_add(8).ok_or_else(|| IoError::Parse {
            format: "GLB".to_string(),
            message: "chunk header offset overflow".to_string(),
        })?;
        let hdr = bytes.get(offset..hdr_end).ok_or_else(|| IoError::Parse {
            format: "GLB".to_string(),
            message: "truncated GLB chunk header".to_string(),
        })?;
        let chunk_len = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
        let chunk_type = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        if !chunk_len.is_multiple_of(4) {
            return Err(IoError::Parse {
                format: "GLB".to_string(),
                message: format!("GLB chunk length {chunk_len} is not 4-byte aligned"),
            });
        }
        let data_end = hdr_end
            .checked_add(chunk_len)
            .ok_or_else(|| IoError::Parse {
                format: "GLB".to_string(),
                message: "chunk payload length overflow".to_string(),
            })?;
        let payload = bytes.get(hdr_end..data_end).ok_or_else(|| IoError::Parse {
            format: "GLB".to_string(),
            message: "truncated GLB chunk payload".to_string(),
        })?;

        if json_slice.is_none() {
            if chunk_type != CHUNK_TYPE_JSON {
                return Err(IoError::Parse {
                    format: "GLB".to_string(),
                    message: "first GLB chunk must be JSON".to_string(),
                });
            }
            json_slice = Some(payload);
        } else if chunk_type == CHUNK_TYPE_BIN {
            if seen_bin {
                return Err(IoError::Parse {
                    format: "GLB".to_string(),
                    message: "duplicate BIN chunk in GLB".to_string(),
                });
            }
            seen_bin = true;
            bin_slice = payload;
        } else if chunk_type == CHUNK_TYPE_JSON {
            return Err(IoError::Parse {
                format: "GLB".to_string(),
                message: "duplicate JSON chunk in GLB".to_string(),
            });
        }
        offset = data_end;
    }

    let json_bytes = json_slice.ok_or_else(|| IoError::Parse {
        format: "GLB".to_string(),
        message: "missing JSON chunk in GLB".to_string(),
    })?;
    let root: GltfRoot = serde_json::from_slice(json_bytes)?;
    if !root.asset.version.starts_with('2') {
        return Err(IoError::Parse {
            format: "GLB".to_string(),
            message: format!("unsupported glTF asset version '{}'", root.asset.version),
        });
    }

    if let Some(buf) = root.buffers.first()
        && buf.byte_length > bin_slice.len()
    {
        return Err(IoError::Parse {
            format: "GLB".to_string(),
            message: format!(
                "GLB buffer byteLength ({}) exceeds BIN chunk length ({})",
                buf.byte_length,
                bin_slice.len()
            ),
        });
    }

    let instances = collect_node_instances(&root)?;
    let mut out = Vec::new();
    for (fallback_idx, instance) in instances.into_iter().enumerate() {
        let gltf_mesh = root
            .meshes
            .get(instance.mesh_idx)
            .ok_or_else(|| IoError::Parse {
                format: "GLB".to_string(),
                message: format!("node references missing mesh {}", instance.mesh_idx),
            })?;
        let base_name = instance
            .name
            .or_else(|| gltf_mesh.name.clone())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| format!("mesh_{}", fallback_idx + 1));
        let mesh = decode_gltf_mesh(&root, bin_slice, gltf_mesh, &instance.world_mat, base_name)?;
        out.push(mesh);
    }

    Ok(out)
}

struct ResolvedMeshNode {
    name: Option<String>,
    mesh_idx: usize,
    world_mat: [f64; 16],
}

fn collect_node_instances(root: &GltfRoot) -> Result<Vec<ResolvedMeshNode>, IoError> {
    let mut out = Vec::new();
    if root.nodes.is_empty() {
        for (idx, m) in root.meshes.iter().enumerate() {
            out.push(ResolvedMeshNode {
                name: m.name.clone(),
                mesh_idx: idx,
                world_mat: identity_col_major(),
            });
        }
        return Ok(out);
    }

    let root_nodes: Vec<usize> = if let Some(scene_idx) = root.scene {
        let scene = root.scenes.get(scene_idx).ok_or_else(|| IoError::Parse {
            format: "GLB".to_string(),
            message: format!("default scene index {scene_idx} out of bounds"),
        })?;
        scene.nodes.clone()
    } else if let Some(scene) = root.scenes.first() {
        scene.nodes.clone()
    } else {
        let mut is_child = vec![false; root.nodes.len()];
        for node in &root.nodes {
            for &ch in &node.children {
                if let Some(slot) = is_child.get_mut(ch) {
                    *slot = true;
                }
            }
        }
        (0..root.nodes.len())
            .filter(|&i| !is_child.get(i).copied().unwrap_or(false))
            .collect()
    };

    let mut stack = BTreeSet::new();
    for root_idx in root_nodes {
        traverse_node(root, root_idx, &identity_col_major(), &mut stack, &mut out)?;
    }
    Ok(out)
}

fn traverse_node(
    root: &GltfRoot,
    node_idx: usize,
    parent_mat: &[f64; 16],
    active_stack: &mut BTreeSet<usize>,
    out: &mut Vec<ResolvedMeshNode>,
) -> Result<(), IoError> {
    if !active_stack.insert(node_idx) {
        return Err(IoError::Parse {
            format: "GLB".to_string(),
            message: format!("cyclic glTF node hierarchy at node {node_idx}"),
        });
    }
    let node = root.nodes.get(node_idx).ok_or_else(|| IoError::Parse {
        format: "GLB".to_string(),
        message: format!("node index {node_idx} out of bounds"),
    })?;
    let local_mat = node_local_matrix(node)?;
    let world_mat = mul_col_major(parent_mat, &local_mat);

    if let Some(mesh_idx) = node.mesh {
        out.push(ResolvedMeshNode {
            name: node.name.clone(),
            mesh_idx,
            world_mat,
        });
    }
    for &child_idx in &node.children {
        traverse_node(root, child_idx, &world_mat, active_stack, out)?;
    }
    active_stack.remove(&node_idx);
    Ok(())
}

fn decode_gltf_mesh(
    root: &GltfRoot,
    bin: &[u8],
    gltf_mesh: &GltfMesh,
    world_mat: &[f64; 16],
    name: String,
) -> Result<IoMesh, IoError> {
    if gltf_mesh.primitives.is_empty() {
        return Err(IoError::Parse {
            format: "GLB".to_string(),
            message: format!("glTF mesh '{name}' has no primitives"),
        });
    }

    let det = linear_det3(world_mat);
    let flip_winding = det < 0.0;
    let normal_mat = cofactor_3x3(world_mat);

    let mut positions: Vec<[f64; 3]> = Vec::new();
    let mut normals_acc: Vec<[f64; 3]> = Vec::new();
    let mut uvs_acc: Vec<[f32; 2]> = Vec::new();
    let mut all_have_normals = true;
    let mut any_has_normals = false;
    let mut any_has_uvs = false;
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    let mut color: Option<IoColorRgba> = None;
    let mut material: Option<PbrMaterial> = None;

    for prim in &gltf_mesh.primitives {
        if let Some(mode) = prim.mode
            && mode != MODE_TRIANGLES
        {
            return Err(IoError::Parse {
                format: "GLB".to_string(),
                message: format!("unsupported glTF primitive mode {mode} (only TRIANGLES=4)"),
            });
        }

        let pos_acc_idx = prim
            .attributes
            .get("POSITION")
            .ok_or_else(|| IoError::Parse {
                format: "GLB".to_string(),
                message: format!("glTF mesh '{name}' primitive missing POSITION attribute"),
            })?;
        let raw_pos = decode_vec3_f32_accessor(root, bin, *pos_acc_idx, "POSITION")?;
        let base_v = positions.len();
        for p in &raw_pos {
            positions.push(transform_point(world_mat, *p));
        }

        if let Some(&nrm_acc_idx) = prim.attributes.get("NORMAL") {
            any_has_normals = true;
            let raw_nrm = decode_vec3_f32_accessor(root, bin, nrm_acc_idx, "NORMAL")?;
            if raw_nrm.len() != raw_pos.len() {
                return Err(IoError::Parse {
                    format: "GLB".to_string(),
                    message: "NORMAL accessor length does not match POSITION length".to_string(),
                });
            }
            for n in raw_nrm {
                normals_acc.push(transform_normal(&normal_mat, n));
            }
        } else {
            all_have_normals = false;
            normals_acc.extend(std::iter::repeat_n([0.0, 0.0, 1.0], raw_pos.len()));
        }

        if let Some(&uv_acc_idx) = prim.attributes.get("TEXCOORD_0") {
            any_has_uvs = true;
            let raw_uv = decode_vec2_f32_accessor(root, bin, uv_acc_idx, "TEXCOORD_0")?;
            if raw_uv.len() != raw_pos.len() {
                return Err(IoError::Parse {
                    format: "GLB".to_string(),
                    message: "TEXCOORD_0 accessor length does not match POSITION length"
                        .to_string(),
                });
            }
            uvs_acc.extend(raw_uv);
        } else {
            uvs_acc.extend(std::iter::repeat_n([0.0_f32, 0.0_f32], raw_pos.len()));
        }

        let raw_indices: Vec<usize> = match prim.indices {
            Some(idx_acc) => decode_index_accessor(root, bin, idx_acc)?,
            None => (0..raw_pos.len()).collect(),
        };
        if !raw_indices.len().is_multiple_of(3) {
            return Err(IoError::Parse {
                format: "GLB".to_string(),
                message: format!(
                    "triangle index count {} is not divisible by 3",
                    raw_indices.len()
                ),
            });
        }
        for &[a, b, c] in raw_indices.as_chunks::<3>().0 {
            if a >= raw_pos.len() || b >= raw_pos.len() || c >= raw_pos.len() {
                return Err(IoError::Parse {
                    format: "GLB".to_string(),
                    message: "glTF primitive triangle index out of bounds".to_string(),
                });
            }
            let (ib, ic) = if flip_winding { (c, b) } else { (b, c) };
            triangles.push([base_v + a, base_v + ib, base_v + ic]);
        }

        if material.is_none()
            && let Some(mat_idx) = prim.material
        {
            let mat = root.materials.get(mat_idx).ok_or_else(|| IoError::Parse {
                format: "GLB".to_string(),
                message: format!("material index {mat_idx} out of bounds"),
            })?;
            let pbr = mat.pbr_metallic_roughness.as_ref();
            let base = pbr
                .and_then(|p| p.base_color_factor)
                .unwrap_or([1.0, 1.0, 1.0, 1.0]);
            let metallic = pbr.and_then(|p| p.metallic_factor).unwrap_or(1.0);
            let roughness = pbr.and_then(|p| p.roughness_factor).unwrap_or(1.0);
            let emissive = mat.emissive_factor.unwrap_or([0.0, 0.0, 0.0]);
            let double_sided = mat.double_sided.unwrap_or(false);
            let mat_name = mat
                .name
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| format!("material_{mat_idx}"));
            color = Some(IoColorRgba::new(base[0], base[1], base[2], base[3]));
            material = Some(PbrMaterial {
                name: mat_name,
                base_color_factor: [
                    base[0].clamp(0.0, 1.0),
                    base[1].clamp(0.0, 1.0),
                    base[2].clamp(0.0, 1.0),
                    base[3].clamp(0.0, 1.0),
                ],
                metallic_factor: metallic.clamp(0.0, 1.0),
                roughness_factor: roughness.clamp(0.0, 1.0),
                emissive_factor: [
                    emissive[0].max(0.0),
                    emissive[1].max(0.0),
                    emissive[2].max(0.0),
                ],
                double_sided,
            });
        }
    }

    let normals = if any_has_normals && all_have_normals {
        Some(normals_acc)
    } else if any_has_normals {
        Some(compute_smooth_vertex_normals(&positions, &triangles))
    } else {
        None
    };

    let uvs = if any_has_uvs { uvs_acc } else { Vec::new() };
    let foreign_metadata = match &root.extras {
        Some(extras_val) => {
            let mut entries = BTreeMap::new();
            entries.insert("extras".to_string(), serde_json::to_string(extras_val)?);
            Some(ForeignMetadata {
                format: "gltf".to_string(),
                entries,
            })
        }
        None => None,
    };

    let mesh = IoMesh {
        name,
        positions,
        normals,
        triangles,
        triangle_faces: Vec::new(),
        color,
        uvs,
        material,
        foreign_metadata,
    };
    mesh.validate()?;
    Ok(mesh)
}

fn extract_gltf_extras(mesh: &IoMesh) -> Result<Option<serde_json::Value>, IoError> {
    let Some(meta) = &mesh.foreign_metadata else {
        return Ok(None);
    };
    if !meta.format.eq_ignore_ascii_case("gltf") {
        return Ok(None);
    }
    let Some(raw_extras) = meta.entries.get("extras") else {
        return Ok(None);
    };
    let parsed: serde_json::Value = serde_json::from_str(raw_extras)?;
    Ok(Some(parsed))
}

struct AccessorSlice<'a> {
    data: &'a [u8],
    count: usize,
    stride: usize,
    comp_type: u32,
    acc_type: &'a str,
}

fn resolve_accessor_bytes<'a>(
    root: &'a GltfRoot,
    bin: &'a [u8],
    acc_idx: usize,
    elem_bytes: usize,
) -> Result<AccessorSlice<'a>, IoError> {
    let acc = root.accessors.get(acc_idx).ok_or_else(|| IoError::Parse {
        format: "GLB".to_string(),
        message: format!("accessor index {acc_idx} out of bounds"),
    })?;
    let bv_idx = acc.buffer_view.ok_or_else(|| IoError::Parse {
        format: "GLB".to_string(),
        message: format!("accessor {acc_idx} missing bufferView (sparse accessors unsupported)"),
    })?;
    let bv = root
        .buffer_views
        .get(bv_idx)
        .ok_or_else(|| IoError::Parse {
            format: "GLB".to_string(),
            message: format!("bufferView index {bv_idx} out of bounds"),
        })?;
    if bv.buffer != 0 {
        return Err(IoError::Parse {
            format: "GLB".to_string(),
            message: format!(
                "bufferView {bv_idx} references non-zero buffer {}",
                bv.buffer
            ),
        });
    }
    let bv_end = bv
        .byte_offset
        .checked_add(bv.byte_length)
        .ok_or_else(|| IoError::Parse {
            format: "GLB".to_string(),
            message: "bufferView range overflow".to_string(),
        })?;
    let bv_slice = bin
        .get(bv.byte_offset..bv_end)
        .ok_or_else(|| IoError::Parse {
            format: "GLB".to_string(),
            message: format!("bufferView {bv_idx} exceeds BIN chunk bounds"),
        })?;
    let stride = bv.byte_stride.unwrap_or(elem_bytes);
    if stride < elem_bytes {
        return Err(IoError::Parse {
            format: "GLB".to_string(),
            message: format!("bufferView {bv_idx} stride {stride} < element size {elem_bytes}"),
        });
    }
    let acc_slice = bv_slice
        .get(acc.byte_offset..)
        .ok_or_else(|| IoError::Parse {
            format: "GLB".to_string(),
            message: format!("accessor {acc_idx} byteOffset exceeds bufferView length"),
        })?;
    if acc.count > 0 {
        let last_off = (acc.count - 1)
            .checked_mul(stride)
            .and_then(|o| o.checked_add(elem_bytes))
            .ok_or_else(|| IoError::Parse {
                format: "GLB".to_string(),
                message: "accessor byte range overflow".to_string(),
            })?;
        if last_off > acc_slice.len() {
            return Err(IoError::Parse {
                format: "GLB".to_string(),
                message: format!("accessor {acc_idx} elements exceed bufferView bounds"),
            });
        }
    }
    Ok(AccessorSlice {
        data: acc_slice,
        count: acc.count,
        stride,
        comp_type: acc.component_type,
        acc_type: acc.accessor_type.as_str(),
    })
}

fn decode_vec2_f32_accessor(
    root: &GltfRoot,
    bin: &[u8],
    acc_idx: usize,
    attr_name: &str,
) -> Result<Vec<[f32; 2]>, IoError> {
    let slice = resolve_accessor_bytes(root, bin, acc_idx, 8)?;
    if slice.acc_type != "VEC2" || slice.comp_type != COMPONENT_FLOAT {
        return Err(IoError::Parse {
            format: "GLB".to_string(),
            message: format!(
                "{attr_name} requires VEC2 FLOAT(5126), got {} ({})",
                slice.acc_type, slice.comp_type
            ),
        });
    }
    let mut out = Vec::with_capacity(slice.count);
    for i in 0..slice.count {
        let off = i * slice.stride;
        let s = slice.data.get(off..off + 8).ok_or_else(|| IoError::Parse {
            format: "GLB".to_string(),
            message: format!("{attr_name} slice out of bounds"),
        })?;
        let u = f32::from_le_bytes([s[0], s[1], s[2], s[3]]);
        let v = f32::from_le_bytes([s[4], s[5], s[6], s[7]]);
        if !u.is_finite() || !v.is_finite() {
            return Err(IoError::Parse {
                format: "GLB".to_string(),
                message: format!("non-finite float in {attr_name} accessor"),
            });
        }
        out.push([canon_f32(u), canon_f32(v)]);
    }
    Ok(out)
}

fn decode_vec3_f32_accessor(
    root: &GltfRoot,
    bin: &[u8],
    acc_idx: usize,
    attr_name: &str,
) -> Result<Vec<[f64; 3]>, IoError> {
    let slice = resolve_accessor_bytes(root, bin, acc_idx, 12)?;
    if slice.acc_type != "VEC3" || slice.comp_type != COMPONENT_FLOAT {
        return Err(IoError::Parse {
            format: "GLB".to_string(),
            message: format!(
                "{attr_name} requires VEC3 FLOAT(5126), got {} ({})",
                slice.acc_type, slice.comp_type
            ),
        });
    }
    let mut out = Vec::with_capacity(slice.count);
    for i in 0..slice.count {
        let off = i * slice.stride;
        let s = slice
            .data
            .get(off..off + 12)
            .ok_or_else(|| IoError::Parse {
                format: "GLB".to_string(),
                message: format!("{attr_name} slice out of bounds"),
            })?;
        let x = f32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64;
        let y = f32::from_le_bytes([s[4], s[5], s[6], s[7]]) as f64;
        let z = f32::from_le_bytes([s[8], s[9], s[10], s[11]]) as f64;
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return Err(IoError::Parse {
                format: "GLB".to_string(),
                message: format!("non-finite float in {attr_name} accessor"),
            });
        }
        out.push([canon_f64(x), canon_f64(y), canon_f64(z)]);
    }
    Ok(out)
}

fn decode_index_accessor(
    root: &GltfRoot,
    bin: &[u8],
    acc_idx: usize,
) -> Result<Vec<usize>, IoError> {
    let acc = root.accessors.get(acc_idx).ok_or_else(|| IoError::Parse {
        format: "GLB".to_string(),
        message: format!("index accessor {acc_idx} out of bounds"),
    })?;
    let elem_bytes = match acc.component_type {
        COMPONENT_UNSIGNED_BYTE => 1usize,
        COMPONENT_UNSIGNED_SHORT => 2usize,
        COMPONENT_UNSIGNED_INT => 4usize,
        _ => {
            return Err(IoError::Parse {
                format: "GLB".to_string(),
                message: format!("unsupported index componentType {}", acc.component_type),
            });
        }
    };
    let slice = resolve_accessor_bytes(root, bin, acc_idx, elem_bytes)?;
    if slice.acc_type != "SCALAR" {
        return Err(IoError::Parse {
            format: "GLB".to_string(),
            message: format!("index accessor requires SCALAR, got {}", slice.acc_type),
        });
    }

    let mut out = Vec::with_capacity(slice.count);
    for i in 0..slice.count {
        let off = i * slice.stride;
        let idx = match slice.comp_type {
            COMPONENT_UNSIGNED_BYTE => {
                let b = *slice.data.get(off).ok_or_else(|| IoError::Parse {
                    format: "GLB".to_string(),
                    message: "u8 index out of bounds".to_string(),
                })?;
                b as usize
            }
            COMPONENT_UNSIGNED_SHORT => {
                let s = slice.data.get(off..off + 2).ok_or_else(|| IoError::Parse {
                    format: "GLB".to_string(),
                    message: "u16 index out of bounds".to_string(),
                })?;
                u16::from_le_bytes([s[0], s[1]]) as usize
            }
            COMPONENT_UNSIGNED_INT => {
                let s = slice.data.get(off..off + 4).ok_or_else(|| IoError::Parse {
                    format: "GLB".to_string(),
                    message: "u32 index out of bounds".to_string(),
                })?;
                u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize
            }
            _ => {
                return Err(IoError::Parse {
                    format: "GLB".to_string(),
                    message: format!("unsupported index componentType {}", slice.comp_type),
                });
            }
        };
        out.push(idx);
    }
    Ok(out)
}

#[inline]
const fn identity_col_major() -> [f64; 16] {
    [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

fn node_local_matrix(node: &GltfNode) -> Result<[f64; 16], IoError> {
    if let Some(m) = node.matrix {
        if m.iter().any(|v| !v.is_finite()) {
            return Err(IoError::Parse {
                format: "GLB".to_string(),
                message: "non-finite glTF node matrix".to_string(),
            });
        }
        return Ok(m);
    }
    let t = node.translation.unwrap_or([0.0, 0.0, 0.0]);
    let q = node.rotation.unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let s = node.scale.unwrap_or([1.0, 1.0, 1.0]);
    if t.iter()
        .chain(q.iter())
        .chain(s.iter())
        .any(|v| !v.is_finite())
    {
        return Err(IoError::Parse {
            format: "GLB".to_string(),
            message: "non-finite glTF node TRS values".to_string(),
        });
    }
    let q_len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let [qx, qy, qz, qw] = if q_len > 1e-15 {
        [q[0] / q_len, q[1] / q_len, q[2] / q_len, q[3] / q_len]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    };

    let xx = qx * qx;
    let yy = qy * qy;
    let zz = qz * qz;
    let xy = qx * qy;
    let xz = qx * qz;
    let yz = qy * qz;
    let wx = qw * qx;
    let wy = qw * qy;
    let wz = qw * qz;

    let r00 = 1.0 - 2.0 * (yy + zz);
    let r01 = 2.0 * (xy - wz);
    let r02 = 2.0 * (xz + wy);
    let r10 = 2.0 * (xy + wz);
    let r11 = 1.0 - 2.0 * (xx + zz);
    let r12 = 2.0 * (yz - wx);
    let r20 = 2.0 * (xz - wy);
    let r21 = 2.0 * (yz + wx);
    let r22 = 1.0 - 2.0 * (xx + yy);

    Ok([
        r00 * s[0],
        r10 * s[0],
        r20 * s[0],
        0.0,
        r01 * s[1],
        r11 * s[1],
        r21 * s[1],
        0.0,
        r02 * s[2],
        r12 * s[2],
        r22 * s[2],
        0.0,
        t[0],
        t[1],
        t[2],
        1.0,
    ])
}

fn mul_col_major(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let mut out = [0.0_f64; 16];
    for col in 0..4 {
        for row in 0..4 {
            out[col * 4 + row] = a[row] * b[col * 4]
                + a[4 + row] * b[col * 4 + 1]
                + a[8 + row] * b[col * 4 + 2]
                + a[12 + row] * b[col * 4 + 3];
        }
    }
    out
}

fn transform_point(m: &[f64; 16], p: [f64; 3]) -> [f64; 3] {
    [
        canon_f64(m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]),
        canon_f64(m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]),
        canon_f64(m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]),
    ]
}

fn linear_det3(m: &[f64; 16]) -> f64 {
    let c0 = [m[0], m[1], m[2]];
    let c1 = [m[4], m[5], m[6]];
    let c2 = [m[8], m[9], m[10]];
    dot3(c0, cross3(c1, c2))
}

fn cofactor_3x3(m: &[f64; 16]) -> [[f64; 3]; 3] {
    // Row vectors of upper-left 3x3 from column-major m:
    let a00 = m[0];
    let a01 = m[4];
    let a02 = m[8];
    let a10 = m[1];
    let a11 = m[5];
    let a12 = m[9];
    let a20 = m[2];
    let a21 = m[6];
    let a22 = m[10];
    let det = linear_det3(m);
    let sign = if det < 0.0 { -1.0 } else { 1.0 };
    [
        [
            sign * (a11 * a22 - a12 * a21),
            sign * (a12 * a20 - a10 * a22),
            sign * (a10 * a21 - a11 * a20),
        ],
        [
            sign * (a02 * a21 - a01 * a22),
            sign * (a00 * a22 - a02 * a20),
            sign * (a01 * a20 - a00 * a21),
        ],
        [
            sign * (a01 * a12 - a02 * a11),
            sign * (a02 * a10 - a00 * a12),
            sign * (a00 * a11 - a01 * a10),
        ],
    ]
}

fn transform_normal(cof: &[[f64; 3]; 3], n: [f64; 3]) -> [f64; 3] {
    let raw = [
        cof[0][0] * n[0] + cof[0][1] * n[1] + cof[0][2] * n[2],
        cof[1][0] * n[0] + cof[1][1] * n[1] + cof[1][2] * n[2],
        cof[2][0] * n[0] + cof[2][1] * n[1] + cof[2][2] * n[2],
    ];
    normalize_or_default(raw, [0.0, 0.0, 1.0])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_quad_mesh(name: &str, mat: PbrMaterial) -> IoMesh {
        IoMesh {
            name: name.to_string(),
            positions: vec![
                [0.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [10.0, 10.0, 0.0],
                [0.0, 10.0, 0.0],
            ],
            normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
            triangles: vec![[0, 1, 2], [0, 2, 3]],
            triangle_faces: Vec::new(),
            color: None,
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            material: Some(mat),
            foreign_metadata: None,
        }
    }

    #[test]
    fn glb_pbr_texcoord_and_schema_roundtrip() -> Result<(), IoError> {
        let mat = PbrMaterial {
            name: "anodized_teal".to_string(),
            base_color_factor: [0.12, 0.56, 0.72, 1.0],
            metallic_factor: 0.82,
            roughness_factor: 0.28,
            emissive_factor: [0.01, 0.02, 0.03],
            double_sided: true,
        };
        let mesh = unit_quad_mesh("plate", mat.clone());
        let glb = export_glb(std::slice::from_ref(&mesh))?;

        // Validate 4-byte aligned GLB header and JSON/BIN chunk framing.
        assert!(glb.len() >= 28);
        assert_eq!(&glb[0..4], b"glTF");
        let version = u32::from_le_bytes([glb[4], glb[5], glb[6], glb[7]]);
        let total_len = u32::from_le_bytes([glb[8], glb[9], glb[10], glb[11]]) as usize;
        assert_eq!(version, 2);
        assert_eq!(total_len, glb.len());
        assert_eq!(total_len % 4, 0);

        let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
        let json_type = u32::from_le_bytes([glb[16], glb[17], glb[18], glb[19]]);
        assert_eq!(json_type, CHUNK_TYPE_JSON);
        assert_eq!(json_len % 4, 0);

        let bin_hdr_off = 20 + json_len;
        let bin_len = u32::from_le_bytes([
            glb[bin_hdr_off],
            glb[bin_hdr_off + 1],
            glb[bin_hdr_off + 2],
            glb[bin_hdr_off + 3],
        ]) as usize;
        let bin_type = u32::from_le_bytes([
            glb[bin_hdr_off + 4],
            glb[bin_hdr_off + 5],
            glb[bin_hdr_off + 6],
            glb[bin_hdr_off + 7],
        ]);
        assert_eq!(bin_type, CHUNK_TYPE_BIN);
        assert_eq!(bin_len % 4, 0);
        assert_eq!(bin_hdr_off + 8 + bin_len, glb.len());

        // Validate glTF 2.0 JSON schema fields.
        let json_val: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len])?;
        assert_eq!(json_val["asset"]["version"], "2.0");
        assert!(json_val["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"].is_u64());
        assert!(json_val["accessors"][0]["min"].is_array());
        assert!(json_val["accessors"][0]["max"].is_array());
        assert!(json_val["materials"][0]["pbrMetallicRoughness"].is_object());
        for bv in json_val["bufferViews"].as_array().into_iter().flatten() {
            let off = bv["byteOffset"].as_u64().unwrap_or(0);
            assert_eq!(off % 4, 0, "bufferView byteOffset must be 4-byte aligned");
        }

        // Round-trip through import_glb and verify UVs, PBR material, and zero NaNs.
        let imported = import_glb(&glb)?;
        assert_eq!(imported.len(), 1);
        let rt = &imported[0];
        assert_eq!(rt.uvs.len(), mesh.uvs.len());
        for (a, b) in rt.uvs.iter().zip(mesh.uvs.iter()) {
            assert!((a[0] - b[0]).abs() < 1e-5 && (a[1] - b[1]).abs() < 1e-5);
        }
        let rt_mat = rt.material.as_ref().ok_or_else(|| {
            IoError::InvalidInput("expected PbrMaterial on round-trip mesh".to_string())
        })?;
        assert_eq!(rt_mat.name, mat.name);
        for k in 0..4 {
            assert!((rt_mat.base_color_factor[k] - mat.base_color_factor[k]).abs() < 1e-5);
        }
        assert!((rt_mat.metallic_factor - mat.metallic_factor).abs() < 1e-5);
        assert!((rt_mat.roughness_factor - mat.roughness_factor).abs() < 1e-5);
        for k in 0..3 {
            assert!((rt_mat.emissive_factor[k] - mat.emissive_factor[k]).abs() < 1e-5);
        }
        assert_eq!(rt_mat.double_sided, mat.double_sided);
        for p in &rt.positions {
            assert!(p[0].is_finite() && p[1].is_finite() && p[2].is_finite());
        }
        Ok(())
    }

    #[test]
    fn glb_scene_multi_node_hierarchy_preserves_materials_and_transforms() -> Result<(), IoError> {
        let steel = PbrMaterial {
            name: "steel".to_string(),
            base_color_factor: [0.55, 0.58, 0.62, 1.0],
            metallic_factor: 0.90,
            roughness_factor: 0.35,
            emissive_factor: [0.0, 0.0, 0.0],
            double_sided: false,
        };
        let brass = PbrMaterial {
            name: "brass".to_string(),
            base_color_factor: [0.85, 0.68, 0.30, 1.0],
            metallic_factor: 0.92,
            roughness_factor: 0.25,
            emissive_factor: [0.0, 0.0, 0.0],
            double_sided: false,
        };

        let root = GltfSceneNode {
            name: "assembly_root".to_string(),
            mesh: None,
            translation: Some([100.0, 0.0, 0.0]),
            rotation: None,
            scale: None,
            children: vec![
                GltfSceneNode {
                    name: "base_plate".to_string(),
                    mesh: Some(unit_quad_mesh("base_plate", steel)),
                    translation: Some([0.0, 0.0, 0.0]),
                    rotation: None,
                    scale: None,
                    children: Vec::new(),
                },
                GltfSceneNode {
                    name: "brass_cap".to_string(),
                    mesh: Some(unit_quad_mesh("brass_cap", brass)),
                    translation: Some([0.0, 20.0, 5.0]),
                    rotation: None,
                    scale: None,
                    children: Vec::new(),
                },
            ],
        };

        let glb = export_glb_scene(&[root])?;
        let imported = import_glb(&glb)?;
        assert_eq!(imported.len(), 2);
        assert_eq!(imported[0].name, "base_plate");
        assert_eq!(imported[1].name, "brass_cap");
        // Verify parent + child translations composed accurately.
        assert!((imported[0].positions[0][0] - 100.0).abs() < 1e-4);
        assert!((imported[1].positions[0][0] - 100.0).abs() < 1e-4);
        assert!((imported[1].positions[0][1] - 20.0).abs() < 1e-4);
        assert!((imported[1].positions[0][2] - 5.0).abs() < 1e-4);
        let m0 = imported[0]
            .material
            .as_ref()
            .ok_or_else(|| IoError::InvalidInput("missing steel material".to_string()))?;
        let m1 = imported[1]
            .material
            .as_ref()
            .ok_or_else(|| IoError::InvalidInput("missing brass material".to_string()))?;
        assert_eq!(m0.name, "steel");
        assert_eq!(m1.name, "brass");
        assert!((m1.base_color_factor[0] - 0.85).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn glb_root_extras_foreign_metadata_roundtrip() -> Result<(), IoError> {
        let mut entries = BTreeMap::new();
        let extras_json = r#"{"author":"Klammer Ø12","revision":4,"tags":["ap242","calibr"]}"#;
        entries.insert("extras".to_string(), extras_json.to_string());

        let mut mesh = unit_quad_mesh("bracket_plate", PbrMaterial::default());
        mesh.foreign_metadata = Some(ForeignMetadata {
            format: "gltf".to_string(),
            entries,
        });

        let glb = export_glb(std::slice::from_ref(&mesh))?;
        let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
        let json_val: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len])?;
        assert_eq!(json_val["extras"]["author"], "Klammer Ø12");
        assert_eq!(json_val["extras"]["revision"], 4);

        let imported = import_glb(&glb)?;
        assert_eq!(imported.len(), 1);
        let imported_meta = imported[0].foreign_metadata.as_ref().ok_or_else(|| {
            IoError::InvalidInput("expected ForeignMetadata after GLB import".to_string())
        })?;
        assert_eq!(imported_meta.format, "gltf");
        let imported_raw = imported_meta.entries.get("extras").ok_or_else(|| {
            IoError::InvalidInput("expected extras entry in ForeignMetadata".to_string())
        })?;
        let imported_val: serde_json::Value = serde_json::from_str(imported_raw)?;
        let expected_val: serde_json::Value = serde_json::from_str(extras_json)?;
        assert_eq!(imported_val, expected_val);

        // Re-export the imported mesh and confirm root extras survives untouched.
        let glb_second = export_glb(&imported)?;
        let json_len_second = u32::from_le_bytes([
            glb_second[12],
            glb_second[13],
            glb_second[14],
            glb_second[15],
        ]) as usize;
        let json_val_second: serde_json::Value =
            serde_json::from_slice(&glb_second[20..20 + json_len_second])?;
        assert_eq!(json_val_second["extras"], expected_val);

        let reimported = import_glb(&glb_second)?;
        assert_eq!(reimported.len(), 1);
        assert_eq!(reimported[0].foreign_metadata, imported[0].foreign_metadata);
        Ok(())
    }
}
