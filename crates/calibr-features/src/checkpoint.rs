//! Content-addressed checkpoint serialization for incremental feature-tree regeneration.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{
    BrepModel, Curve, Curve2d, EdgeEvolution, EdgeId, EvolutionHistory, EvolutionKind,
    FaceEvolution, FaceId, GenArena, Surface, TopoTag, Vertex, VertexEvolution, VertexId,
};
use cadr::nurbs::{NurbsCurve, NurbsCurve2d, NurbsSurface};
use cadr::predicates::{ExactPlane, ExactRational};
use calibr_model::{
    BodyId, ContentHash, EdgeSignatureDto, ExactRationalDto, FaceSignatureDto, FeatureId,
    PersistentRefDto, TopoTagDto, VertexSignatureDto,
};
use calibr_sketch::Sketch2d;
use serde::{Deserialize, Serialize};

use crate::error::FeatureError;
use crate::evaluator::{
    DatumAxis, DatumPlane, DatumPoint, EvalOutput, TappedHoleMetadata, UpdatedBody,
};
use crate::kernel::KernelSolid;
use crate::sheet_metal::{ChainedSheetMetalPart, ContourFlangeSpec, SheetMetalModel};
use crate::spec::{BodyRole, FeatureOp, ProfileSource};

/// Computes a deterministic BLAKE3 hash over a resolved [`FeatureOp`] and any referenced sketch.
pub(crate) fn hash_feature_op(
    op: &FeatureOp,
    sketch_registry: &BTreeMap<String, ProfileSource>,
    sketches: &BTreeMap<String, Sketch2d>,
) -> Result<ContentHash, FeatureError> {
    let op_bytes = serde_json::to_vec(op).map_err(|err| {
        FeatureError::InvalidParameter(format!("failed to serialize feature op for hash: {err}"))
    })?;
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"calibr:feature-op:v1");
    hasher.update(&(op_bytes.len() as u64).to_le_bytes());
    hasher.update(&op_bytes);

    let mut referenced_sketches = BTreeSet::new();
    match op {
        FeatureOp::Sketch(sk) => {
            referenced_sketches.insert(sk.name.clone());
        }
        FeatureOp::Extrude(ex) => {
            if let ProfileSource::Sketch { name, .. } = &ex.profile {
                referenced_sketches.insert(name.clone());
            }
        }
        FeatureOp::Revolve(rev) => {
            if let ProfileSource::Sketch { name, .. } = &rev.profile {
                referenced_sketches.insert(name.clone());
            }
        }
        FeatureOp::NurbsSweep(sw) => {
            if let Some(name) = &sw.profile_sketch {
                referenced_sketches.insert(name.clone());
            }
            for name in &sw.path_sketches {
                referenced_sketches.insert(name.clone());
            }
        }
        FeatureOp::NurbsLoft(lf) => {
            for name in &lf.section_sketches {
                referenced_sketches.insert(name.clone());
            }
        }
        FeatureOp::LoftSurface(ls) => {
            for name in &ls.section_sketches {
                referenced_sketches.insert(name.clone());
            }
            for name in &ls.guide_sketches {
                referenced_sketches.insert(name.clone());
            }
        }
        FeatureOp::SweepSurface(ss) => {
            if let Some(name) = &ss.profile_sketch {
                referenced_sketches.insert(name.clone());
            }
            if let Some(name) = &ss.rail_sketch {
                referenced_sketches.insert(name.clone());
            }
            if let Some(name) = &ss.rail2_sketch {
                referenced_sketches.insert(name.clone());
            }
        }
        FeatureOp::BoundarySurface(bs) => {
            for name in &bs.boundary_sketches {
                referenced_sketches.insert(name.clone());
            }
        }
        FeatureOp::SheetContourFlange(sc) => {
            if let Some(name) = &sc.profile_sketch {
                referenced_sketches.insert(name.clone());
            }
        }
        _ => {}
    }

    for sk_name in referenced_sketches {
        hasher.update(&(sk_name.len() as u64).to_le_bytes());
        hasher.update(sk_name.as_bytes());
        if let Some(inline_src) = sketch_registry.get(&sk_name) {
            let inline_bytes = serde_json::to_vec(inline_src).map_err(|err| {
                FeatureError::InvalidParameter(format!(
                    "failed to serialize inline profile for hash: {err}"
                ))
            })?;
            hasher.update(&[1]);
            hasher.update(&(inline_bytes.len() as u64).to_le_bytes());
            hasher.update(&inline_bytes);
        } else {
            hasher.update(&[0]);
        }
        if let Some(sk) = sketches.get(&sk_name) {
            let sk_bytes = serde_json::to_vec(sk).map_err(|err| {
                FeatureError::InvalidParameter(format!(
                    "failed to serialize sketch `{sk_name}` for hash: {err}"
                ))
            })?;
            hasher.update(&[1]);
            hasher.update(&(sk_bytes.len() as u64).to_le_bytes());
            hasher.update(&sk_bytes);
        } else {
            hasher.update(&[0]);
        }
    }

    Ok(ContentHash(*hasher.finalize().as_bytes()))
}

/// Encodes an [`EvalOutput`] into a deterministic byte payload for `ModelStore`.
pub(crate) fn encode_eval_output(output: &EvalOutput) -> Result<Vec<u8>, FeatureError> {
    let mut updated_bodies = Vec::with_capacity(output.updated_bodies.len());
    for body in &output.updated_bodies {
        let (solid_dto, id_maps) = encode_kernel_solid(&body.solid)?;
        let history = body
            .history
            .iter()
            .map(|h| encode_history(h, &id_maps))
            .collect();
        updated_bodies.push(CachedUpdatedBody {
            id: body.id,
            name: body.name.clone(),
            role: body.role,
            solid: solid_dto,
            history,
        });
    }

    let empty_maps = SolidIdMaps::default();
    let emitted_histories = output
        .emitted_histories
        .iter()
        .map(|h| encode_history(h, &empty_maps))
        .collect();

    let dto = CachedEvalOutput {
        feature_id: output.feature_id,
        updated_bodies,
        removed_bodies: output.removed_bodies.clone(),
        emitted_histories,
        emitted_datum_plane: output.emitted_datum_plane.clone(),
        emitted_datum_axis: output.emitted_datum_axis.clone(),
        emitted_datum_point: output.emitted_datum_point.clone(),
        updated_sheet_model: output.updated_sheet_model.clone(),
        updated_chained_sheet: output.updated_chained_sheet.clone(),
        updated_contour_sheet: output.updated_contour_sheet.clone(),
        emitted_tapped_hole: output.emitted_tapped_hole.clone(),
    };

    serde_json::to_vec(&dto).map_err(|err| {
        FeatureError::InvalidParameter(format!("failed to encode checkpoint payload: {err}"))
    })
}

/// Decodes a previously cached [`EvalOutput`] from `ModelStore` payload bytes.
pub(crate) fn decode_eval_output(bytes: &[u8]) -> Result<EvalOutput, FeatureError> {
    let dto: CachedEvalOutput = serde_json::from_slice(bytes).map_err(|err| {
        FeatureError::InvalidParameter(format!("failed to decode checkpoint payload: {err}"))
    })?;

    let mut updated_bodies = Vec::with_capacity(dto.updated_bodies.len());
    for body in dto.updated_bodies {
        let (solid, remap) = decode_kernel_solid(&body.solid)?;
        let mut history = Vec::with_capacity(body.history.len());
        for h_dto in &body.history {
            history.push(decode_history(h_dto, &remap)?);
        }
        updated_bodies.push(UpdatedBody {
            id: body.id,
            name: body.name,
            role: body.role,
            solid,
            history,
        });
    }

    let empty_remap = DecodedIdRemap::default();
    let mut emitted_histories = Vec::with_capacity(dto.emitted_histories.len());
    for h_dto in &dto.emitted_histories {
        emitted_histories.push(decode_history(h_dto, &empty_remap)?);
    }

    Ok(EvalOutput {
        feature_id: dto.feature_id,
        updated_bodies,
        removed_bodies: dto.removed_bodies,
        emitted_histories,
        emitted_datum_plane: dto.emitted_datum_plane,
        emitted_datum_axis: dto.emitted_datum_axis,
        emitted_datum_point: dto.emitted_datum_point,
        updated_sheet_model: dto.updated_sheet_model,
        updated_chained_sheet: dto.updated_chained_sheet,
        updated_contour_sheet: dto.updated_contour_sheet,
        emitted_tapped_hole: dto.emitted_tapped_hole,
    })
}

#[derive(Debug, Default)]
struct SolidIdMaps {
    verts: BTreeMap<(u32, u32), usize>,
    edges: BTreeMap<(u32, u32), usize>,
    faces: BTreeMap<(u32, u32), usize>,
}

#[derive(Debug, Default)]
struct DecodedIdRemap {
    verts: Vec<VertexId>,
    edges: Vec<EdgeId>,
    faces: Vec<FaceId>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedEvalOutput {
    feature_id: FeatureId,
    updated_bodies: Vec<CachedUpdatedBody>,
    removed_bodies: Vec<BodyId>,
    emitted_histories: Vec<CachedHistory>,
    emitted_datum_plane: Option<DatumPlane>,
    emitted_datum_axis: Option<DatumAxis>,
    emitted_datum_point: Option<DatumPoint>,
    updated_sheet_model: Option<(BodyId, SheetMetalModel)>,
    #[serde(default)]
    updated_chained_sheet: Option<(BodyId, ChainedSheetMetalPart)>,
    #[serde(default)]
    updated_contour_sheet: Option<(BodyId, ContourFlangeSpec)>,
    #[serde(default)]
    emitted_tapped_hole: Option<(BodyId, TappedHoleMetadata)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedUpdatedBody {
    id: BodyId,
    name: Option<String>,
    #[serde(default)]
    role: Option<BodyRole>,
    solid: CachedSolid,
    history: Vec<CachedHistory>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedSolid {
    vertices: Vec<CachedVertex>,
    edges: Vec<CachedEdge>,
    void_shell_count: usize,
    faces: Vec<CachedFace>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedVertex {
    point: [f64; 3],
    exact: Option<[ExactRationalDto; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedEdge {
    start: usize,
    end: usize,
    curve: CachedCurve,
    t_range: (f64, f64),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum CachedCurve {
    Line {
        origin: [f64; 3],
        dir: [f64; 3],
    },
    Circle {
        center: [f64; 3],
        axis: [f64; 3],
        ref_dir: [f64; 3],
        radius: f64,
    },
    Ellipse {
        center: [f64; 3],
        axis: [f64; 3],
        major_dir: [f64; 3],
        major_radius: f64,
        minor_radius: f64,
    },
    Nurbs {
        degree: usize,
        knots: Vec<f64>,
        control_points: Vec<[f64; 4]>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum CachedCurve2d {
    Line {
        origin: [f64; 2],
        dir: [f64; 2],
    },
    Circle {
        center: [f64; 2],
        radius: f64,
    },
    Nurbs {
        degree: usize,
        knots: Vec<f64>,
        control_points: Vec<[f64; 3]>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum CachedSurface {
    Plane {
        origin: [f64; 3],
        normal: [f64; 3],
        u_axis: [f64; 3],
        v_axis: [f64; 3],
    },
    Cylinder {
        origin: [f64; 3],
        axis: [f64; 3],
        ref_dir: [f64; 3],
        radius: f64,
    },
    Cone {
        apex: [f64; 3],
        axis: [f64; 3],
        ref_dir: [f64; 3],
        half_angle: f64,
    },
    Sphere {
        center: [f64; 3],
        axis: [f64; 3],
        ref_dir: [f64; 3],
        radius: f64,
    },
    Torus {
        center: [f64; 3],
        axis: [f64; 3],
        ref_dir: [f64; 3],
        major_radius: f64,
        minor_radius: f64,
    },
    Nurbs {
        degree_u: usize,
        degree_v: usize,
        knots_u: Vec<f64>,
        knots_v: Vec<f64>,
        control_points: Vec<[f64; 4]>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedExactPlane {
    normal: [ExactRationalDto; 3],
    d: ExactRationalDto,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedCoEdge {
    edge: usize,
    sense: bool,
    pcurve: Option<CachedCurve2d>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedFace {
    void_shell_idx: Option<usize>,
    surface: CachedSurface,
    exact_plane: Option<CachedExactPlane>,
    outer_loop: Vec<CachedCoEdge>,
    inner_loops: Vec<Vec<CachedCoEdge>>,
    sense: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
enum CachedEntityRef {
    Live(usize),
    Raw { index: u32, generation: u32 },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
enum CachedEvolutionKind {
    Modified,
    Generated,
    Deleted,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedFaceEvolution {
    source: TopoTagDto,
    kind: CachedEvolutionKind,
    results: Vec<CachedEntityRef>,
    signature: Option<FaceSignatureDto>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedEdgeEvolution {
    source: TopoTagDto,
    kind: CachedEvolutionKind,
    results: Vec<CachedEntityRef>,
    signature: Option<EdgeSignatureDto>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedVertexEvolution {
    source: TopoTagDto,
    kind: CachedEvolutionKind,
    results: Vec<CachedEntityRef>,
    signature: Option<VertexSignatureDto>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedHistory {
    faces: Vec<CachedFaceEvolution>,
    edges: Vec<CachedEdgeEvolution>,
    vertices: Vec<CachedVertexEvolution>,
    face_source_refs: Vec<(TopoTagDto, PersistentRefDto)>,
    face_result_refs: Vec<(CachedEntityRef, PersistentRefDto)>,
    face_merges: Vec<(CachedEntityRef, Vec<TopoTagDto>)>,
    face_signatures: Vec<(CachedEntityRef, FaceSignatureDto)>,
    face_adjacencies: Vec<(CachedEntityRef, Vec<PersistentRefDto>)>,
    edge_source_refs: Vec<(TopoTagDto, PersistentRefDto)>,
    edge_result_refs: Vec<(CachedEntityRef, PersistentRefDto)>,
    edge_merges: Vec<(CachedEntityRef, Vec<TopoTagDto>)>,
    edge_signatures: Vec<(CachedEntityRef, EdgeSignatureDto)>,
    edge_adjacencies: Vec<(CachedEntityRef, Vec<PersistentRefDto>)>,
    vertex_source_refs: Vec<(TopoTagDto, PersistentRefDto)>,
    vertex_result_refs: Vec<(CachedEntityRef, PersistentRefDto)>,
    vertex_merges: Vec<(CachedEntityRef, Vec<TopoTagDto>)>,
    vertex_signatures: Vec<(CachedEntityRef, VertexSignatureDto)>,
    vertex_adjacencies: Vec<(CachedEntityRef, Vec<PersistentRefDto>)>,
}

fn encode_kernel_solid(solid: &KernelSolid) -> Result<(CachedSolid, SolidIdMaps), FeatureError> {
    let mut maps = SolidIdMaps::default();

    let vert_ids = solid.vertex_ids();
    let mut vertices = Vec::with_capacity(vert_ids.len());
    for vid in vert_ids {
        let v = solid.model.vertices.get(vid).ok_or_else(|| {
            FeatureError::InvalidParameter(format!("missing vertex {vid:?} during checkpoint"))
        })?;
        let dense = vertices.len();
        maps.verts.insert((vid.index(), vid.generation()), dense);
        vertices.push(CachedVertex {
            point: v.point,
            exact: v.exact.as_ref().map(|ex| {
                [
                    ExactRationalDto::from(&ex[0]),
                    ExactRationalDto::from(&ex[1]),
                    ExactRationalDto::from(&ex[2]),
                ]
            }),
        });
    }

    let edge_ids = solid.edge_ids();
    let mut edges = Vec::with_capacity(edge_ids.len());
    for eid in edge_ids {
        let e = solid.model.edges.get(eid).ok_or_else(|| {
            FeatureError::InvalidParameter(format!("missing edge {eid:?} during checkpoint"))
        })?;
        let start = *maps
            .verts
            .get(&(e.start.index(), e.start.generation()))
            .ok_or_else(|| {
                FeatureError::InvalidParameter("edge start vertex missing from solid".to_string())
            })?;
        let end = *maps
            .verts
            .get(&(e.end.index(), e.end.generation()))
            .ok_or_else(|| {
                FeatureError::InvalidParameter("edge end vertex missing from solid".to_string())
            })?;
        let dense = edges.len();
        maps.edges.insert((eid.index(), eid.generation()), dense);
        edges.push(CachedEdge {
            start,
            end,
            curve: encode_curve(&e.curve),
            t_range: e.t_range,
        });
    }

    let solid_rec = solid.model.solids.get(solid.solid).ok_or_else(|| {
        FeatureError::InvalidParameter(format!("missing solid {:?} during checkpoint", solid.solid))
    })?;
    let mut shell_list = Vec::with_capacity(1 + solid_rec.inner_shells.len());
    shell_list.push((None, solid_rec.outer_shell));
    for (idx, &sh_id) in solid_rec.inner_shells.iter().enumerate() {
        shell_list.push((Some(idx), sh_id));
    }

    let mut faces = Vec::new();
    for (void_idx, sh_id) in shell_list {
        let shell = solid.model.shells.get(sh_id).ok_or_else(|| {
            FeatureError::InvalidParameter(format!("missing shell {sh_id:?} during checkpoint"))
        })?;
        for &fid in &shell.faces {
            let face = solid.model.faces.get(fid).ok_or_else(|| {
                FeatureError::InvalidParameter(format!("missing face {fid:?} during checkpoint"))
            })?;
            let outer_loop = encode_loop(&solid.model, face.outer_loop, &maps)?;
            let mut inner_loops = Vec::with_capacity(face.inner_loops.len());
            for &lid in &face.inner_loops {
                inner_loops.push(encode_loop(&solid.model, lid, &maps)?);
            }
            let dense = faces.len();
            maps.faces.insert((fid.index(), fid.generation()), dense);
            faces.push(CachedFace {
                void_shell_idx: void_idx,
                surface: encode_surface(&face.surface),
                exact_plane: face.exact_plane.as_ref().map(|ep| CachedExactPlane {
                    normal: [
                        ExactRationalDto::from(&ep.normal[0]),
                        ExactRationalDto::from(&ep.normal[1]),
                        ExactRationalDto::from(&ep.normal[2]),
                    ],
                    d: ExactRationalDto::from(&ep.d),
                }),
                outer_loop,
                inner_loops,
                sense: face.sense,
            });
        }
    }

    Ok((
        CachedSolid {
            vertices,
            edges,
            void_shell_count: solid_rec.inner_shells.len(),
            faces,
        },
        maps,
    ))
}

fn decode_kernel_solid(dto: &CachedSolid) -> Result<(KernelSolid, DecodedIdRemap), FeatureError> {
    let mut model = BrepModel::new();
    let (solid_id, outer_shell) = model.create_solid_shell();
    let mut void_shells = Vec::with_capacity(dto.void_shell_count);
    for _ in 0..dto.void_shell_count {
        void_shells.push(model.add_void_shell(solid_id)?);
    }

    let mut remap = DecodedIdRemap {
        verts: Vec::with_capacity(dto.vertices.len()),
        edges: Vec::with_capacity(dto.edges.len()),
        faces: Vec::with_capacity(dto.faces.len()),
    };

    for v in &dto.vertices {
        let exact = match &v.exact {
            Some(ex) => Some([
                ExactRational::try_from(&ex[0])?,
                ExactRational::try_from(&ex[1])?,
                ExactRational::try_from(&ex[2])?,
            ]),
            None => None,
        };
        let vid = model.vertices.insert(Vertex {
            point: v.point,
            exact,
        });
        remap.verts.push(vid);
    }

    for e in &dto.edges {
        let vs = *remap
            .verts
            .get(e.start)
            .ok_or_else(|| FeatureError::InvalidParameter("invalid edge start index".into()))?;
        let ve = *remap
            .verts
            .get(e.end)
            .ok_or_else(|| FeatureError::InvalidParameter("invalid edge end index".into()))?;
        let curve = decode_curve(&e.curve)?;
        let eid = model.add_edge(vs, ve, curve, e.t_range);
        remap.edges.push(eid);
    }

    for f in &dto.faces {
        let shell_id = match f.void_shell_idx {
            None => outer_shell,
            Some(idx) => *void_shells
                .get(idx)
                .ok_or_else(|| FeatureError::InvalidParameter("invalid void shell index".into()))?,
        };
        let surface = decode_surface(&f.surface)?;
        let mut outer = Vec::with_capacity(f.outer_loop.len());
        for ce in &f.outer_loop {
            let eid = *remap.edges.get(ce.edge).ok_or_else(|| {
                FeatureError::InvalidParameter("invalid coedge edge index".into())
            })?;
            let pc = match &ce.pcurve {
                Some(c) => Some(decode_curve2d(c)?),
                None => None,
            };
            outer.push((eid, ce.sense, pc));
        }
        let mut inners = Vec::with_capacity(f.inner_loops.len());
        for lp in &f.inner_loops {
            let mut inner_ces = Vec::with_capacity(lp.len());
            for ce in lp {
                let eid = *remap.edges.get(ce.edge).ok_or_else(|| {
                    FeatureError::InvalidParameter("invalid inner coedge edge index".into())
                })?;
                let pc = match &ce.pcurve {
                    Some(c) => Some(decode_curve2d(c)?),
                    None => None,
                };
                inner_ces.push((eid, ce.sense, pc));
            }
            inners.push(inner_ces);
        }
        let fid = model.add_face_with_loops(shell_id, surface, f.sense, &outer, &inners)?;
        if let Some(ep) = &f.exact_plane
            && let Some(face_mut) = model.faces.get_mut(fid)
        {
            face_mut.exact_plane = Some(ExactPlane {
                normal: [
                    ExactRational::try_from(&ep.normal[0])?,
                    ExactRational::try_from(&ep.normal[1])?,
                    ExactRational::try_from(&ep.normal[2])?,
                ],
                d: ExactRational::try_from(&ep.d)?,
            });
        }
        remap.faces.push(fid);
    }

    let ks = KernelSolid::new(model, solid_id)?;
    Ok((ks, remap))
}

fn encode_loop(
    model: &BrepModel,
    loop_id: cadr::brep::LoopId,
    maps: &SolidIdMaps,
) -> Result<Vec<CachedCoEdge>, FeatureError> {
    let ces = model.loop_coedges(loop_id)?;
    let mut out = Vec::with_capacity(ces.len());
    for ce_id in ces {
        let ce = model.coedges.get(ce_id).ok_or_else(|| {
            FeatureError::InvalidParameter(format!("missing coedge {ce_id:?} during checkpoint"))
        })?;
        let edge = *maps
            .edges
            .get(&(ce.edge.index(), ce.edge.generation()))
            .ok_or_else(|| {
                FeatureError::InvalidParameter("coedge edge missing from solid".to_string())
            })?;
        out.push(CachedCoEdge {
            edge,
            sense: ce.sense,
            pcurve: ce.pcurve.as_ref().map(encode_curve2d),
        });
    }
    Ok(out)
}

fn encode_curve(curve: &Curve) -> CachedCurve {
    match curve {
        Curve::Line { origin, dir } => CachedCurve::Line {
            origin: *origin,
            dir: *dir,
        },
        Curve::Circle {
            center,
            axis,
            ref_dir,
            radius,
        } => CachedCurve::Circle {
            center: *center,
            axis: *axis,
            ref_dir: *ref_dir,
            radius: *radius,
        },
        Curve::Ellipse {
            center,
            axis,
            major_dir,
            major_radius,
            minor_radius,
        } => CachedCurve::Ellipse {
            center: *center,
            axis: *axis,
            major_dir: *major_dir,
            major_radius: *major_radius,
            minor_radius: *minor_radius,
        },
        Curve::Nurbs(nc) => CachedCurve::Nurbs {
            degree: nc.degree(),
            knots: nc.knots().to_vec(),
            control_points: nc.control_points().to_vec(),
        },
    }
}

fn decode_curve(dto: &CachedCurve) -> Result<Curve, FeatureError> {
    match dto {
        CachedCurve::Line { origin, dir } => Ok(Curve::Line {
            origin: *origin,
            dir: *dir,
        }),
        CachedCurve::Circle {
            center,
            axis,
            ref_dir,
            radius,
        } => Ok(Curve::Circle {
            center: *center,
            axis: *axis,
            ref_dir: *ref_dir,
            radius: *radius,
        }),
        CachedCurve::Ellipse {
            center,
            axis,
            major_dir,
            major_radius,
            minor_radius,
        } => Ok(Curve::Ellipse {
            center: *center,
            axis: *axis,
            major_dir: *major_dir,
            major_radius: *major_radius,
            minor_radius: *minor_radius,
        }),
        CachedCurve::Nurbs {
            degree,
            knots,
            control_points,
        } => {
            let nc = NurbsCurve::new(*degree, knots.clone(), control_points.clone())
                .map_err(|e| FeatureError::InvalidParameter(e.to_string()))?;
            Ok(Curve::Nurbs(nc))
        }
    }
}

fn encode_curve2d(curve: &Curve2d) -> CachedCurve2d {
    match curve {
        Curve2d::Line { origin, dir } => CachedCurve2d::Line {
            origin: *origin,
            dir: *dir,
        },
        Curve2d::Circle { center, radius } => CachedCurve2d::Circle {
            center: *center,
            radius: *radius,
        },
        Curve2d::Nurbs(nc) => CachedCurve2d::Nurbs {
            degree: nc.degree(),
            knots: nc.knots().to_vec(),
            control_points: nc.control_points().to_vec(),
        },
    }
}

fn decode_curve2d(dto: &CachedCurve2d) -> Result<Curve2d, FeatureError> {
    match dto {
        CachedCurve2d::Line { origin, dir } => Ok(Curve2d::Line {
            origin: *origin,
            dir: *dir,
        }),
        CachedCurve2d::Circle { center, radius } => Ok(Curve2d::Circle {
            center: *center,
            radius: *radius,
        }),
        CachedCurve2d::Nurbs {
            degree,
            knots,
            control_points,
        } => {
            let nc = NurbsCurve2d::new(*degree, knots.clone(), control_points.clone())
                .map_err(|e| FeatureError::InvalidParameter(e.to_string()))?;
            Ok(Curve2d::Nurbs(nc))
        }
    }
}

fn encode_surface(surface: &Surface) -> CachedSurface {
    match surface {
        Surface::Plane {
            origin,
            normal,
            u_axis,
            v_axis,
        } => CachedSurface::Plane {
            origin: *origin,
            normal: *normal,
            u_axis: *u_axis,
            v_axis: *v_axis,
        },
        Surface::Cylinder {
            origin,
            axis,
            ref_dir,
            radius,
        } => CachedSurface::Cylinder {
            origin: *origin,
            axis: *axis,
            ref_dir: *ref_dir,
            radius: *radius,
        },
        Surface::Cone {
            apex,
            axis,
            ref_dir,
            half_angle,
        } => CachedSurface::Cone {
            apex: *apex,
            axis: *axis,
            ref_dir: *ref_dir,
            half_angle: *half_angle,
        },
        Surface::Sphere {
            center,
            axis,
            ref_dir,
            radius,
        } => CachedSurface::Sphere {
            center: *center,
            axis: *axis,
            ref_dir: *ref_dir,
            radius: *radius,
        },
        Surface::Torus {
            center,
            axis,
            ref_dir,
            major_radius,
            minor_radius,
        } => CachedSurface::Torus {
            center: *center,
            axis: *axis,
            ref_dir: *ref_dir,
            major_radius: *major_radius,
            minor_radius: *minor_radius,
        },
        Surface::Nurbs(ns) => CachedSurface::Nurbs {
            degree_u: ns.degree_u(),
            degree_v: ns.degree_v(),
            knots_u: ns.knots_u().to_vec(),
            knots_v: ns.knots_v().to_vec(),
            control_points: ns.control_points().to_vec(),
        },
    }
}

fn decode_surface(dto: &CachedSurface) -> Result<Surface, FeatureError> {
    match dto {
        CachedSurface::Plane {
            origin,
            normal,
            u_axis,
            v_axis,
        } => Ok(Surface::Plane {
            origin: *origin,
            normal: *normal,
            u_axis: *u_axis,
            v_axis: *v_axis,
        }),
        CachedSurface::Cylinder {
            origin,
            axis,
            ref_dir,
            radius,
        } => Ok(Surface::Cylinder {
            origin: *origin,
            axis: *axis,
            ref_dir: *ref_dir,
            radius: *radius,
        }),
        CachedSurface::Cone {
            apex,
            axis,
            ref_dir,
            half_angle,
        } => Ok(Surface::Cone {
            apex: *apex,
            axis: *axis,
            ref_dir: *ref_dir,
            half_angle: *half_angle,
        }),
        CachedSurface::Sphere {
            center,
            axis,
            ref_dir,
            radius,
        } => Ok(Surface::Sphere {
            center: *center,
            axis: *axis,
            ref_dir: *ref_dir,
            radius: *radius,
        }),
        CachedSurface::Torus {
            center,
            axis,
            ref_dir,
            major_radius,
            minor_radius,
        } => Ok(Surface::Torus {
            center: *center,
            axis: *axis,
            ref_dir: *ref_dir,
            major_radius: *major_radius,
            minor_radius: *minor_radius,
        }),
        CachedSurface::Nurbs {
            degree_u,
            degree_v,
            knots_u,
            knots_v,
            control_points,
        } => {
            let num_u = knots_u
                .len()
                .checked_sub(*degree_u + 1)
                .ok_or_else(|| FeatureError::InvalidParameter("invalid NURBS knots_u".into()))?;
            let num_v = knots_v
                .len()
                .checked_sub(*degree_v + 1)
                .ok_or_else(|| FeatureError::InvalidParameter("invalid NURBS knots_v".into()))?;
            let ns = NurbsSurface::new(
                *degree_u,
                *degree_v,
                knots_u.clone(),
                knots_v.clone(),
                num_u,
                num_v,
                control_points.clone(),
            )
            .map_err(|e| FeatureError::InvalidParameter(e.to_string()))?;
            Ok(Surface::Nurbs(ns))
        }
    }
}

fn map_entity_ref(
    index: u32,
    generation: u32,
    map: &BTreeMap<(u32, u32), usize>,
) -> CachedEntityRef {
    match map.get(&(index, generation)) {
        Some(&dense) => CachedEntityRef::Live(dense),
        None => CachedEntityRef::Raw { index, generation },
    }
}

fn synth_vertex_id(index: u32, generation: u32) -> VertexId {
    let mut arena: GenArena<Vertex> = GenArena::new();
    let mut id = arena.insert(Vertex {
        point: [0.0; 3],
        exact: None,
    });
    for _ in 0..index {
        id = arena.insert(Vertex {
            point: [0.0; 3],
            exact: None,
        });
    }
    for _ in 0..generation {
        let _ = arena.remove(id);
        id = arena.insert(Vertex {
            point: [0.0; 3],
            exact: None,
        });
    }
    id
}

fn synth_edge_id(index: u32, generation: u32) -> EdgeId {
    let v0 = synth_vertex_id(0, 0);
    let make_edge = || cadr::brep::Edge {
        start: v0,
        end: v0,
        curve: Curve::Line {
            origin: [0.0; 3],
            dir: [1.0, 0.0, 0.0],
        },
        t_range: (0.0, 1.0),
        radial_head: None,
    };
    let mut arena: GenArena<cadr::brep::Edge> = GenArena::new();
    let mut id = arena.insert(make_edge());
    for _ in 0..index {
        id = arena.insert(make_edge());
    }
    for _ in 0..generation {
        let _ = arena.remove(id);
        id = arena.insert(make_edge());
    }
    id
}

fn synth_face_id(index: u32, generation: u32) -> Result<FaceId, FeatureError> {
    let mut model = BrepModel::new();
    let (_solid, shell) = model.create_solid_shell();
    let v0 = model.add_vertex([0.0, 0.0, 0.0])?;
    let v1 = model.add_vertex([1.0, 0.0, 0.0])?;
    let v2 = model.add_vertex([0.0, 1.0, 0.0])?;
    let e0 = model.add_edge(
        v0,
        v1,
        Curve::line([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])?,
        (0.0, 1.0),
    );
    let e1 = model.add_edge(
        v1,
        v2,
        Curve::line([1.0, 0.0, 0.0], [-1.0, 1.0, 0.0])?,
        (0.0, 1.0),
    );
    let e2 = model.add_edge(
        v2,
        v0,
        Curve::line([0.0, 1.0, 0.0], [0.0, -1.0, 0.0])?,
        (0.0, 1.0),
    );
    let surf = Surface::plane([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])?;
    let mut id = model.add_face_with_loops(
        shell,
        surf.clone(),
        true,
        &[(e0, true, None), (e1, true, None), (e2, true, None)],
        &[],
    )?;
    for _ in 0..index {
        id = model.add_face_with_loops(
            shell,
            surf.clone(),
            true,
            &[(e0, true, None), (e1, true, None), (e2, true, None)],
            &[],
        )?;
    }
    for _ in 0..generation {
        let _ = model.faces.remove(id);
        id = model.add_face_with_loops(
            shell,
            surf.clone(),
            true,
            &[(e0, true, None), (e1, true, None), (e2, true, None)],
            &[],
        )?;
    }
    Ok(id)
}

fn resolve_cached_face(r: CachedEntityRef, remap: &DecodedIdRemap) -> Result<FaceId, FeatureError> {
    match r {
        CachedEntityRef::Live(idx) => remap
            .faces
            .get(idx)
            .copied()
            .ok_or_else(|| FeatureError::InvalidParameter("invalid cached face index".into())),
        CachedEntityRef::Raw { index, generation } => synth_face_id(index, generation),
    }
}

fn resolve_cached_edge(r: CachedEntityRef, remap: &DecodedIdRemap) -> Result<EdgeId, FeatureError> {
    match r {
        CachedEntityRef::Live(idx) => remap
            .edges
            .get(idx)
            .copied()
            .ok_or_else(|| FeatureError::InvalidParameter("invalid cached edge index".into())),
        CachedEntityRef::Raw { index, generation } => Ok(synth_edge_id(index, generation)),
    }
}

fn resolve_cached_vertex(
    r: CachedEntityRef,
    remap: &DecodedIdRemap,
) -> Result<VertexId, FeatureError> {
    match r {
        CachedEntityRef::Live(idx) => remap
            .verts
            .get(idx)
            .copied()
            .ok_or_else(|| FeatureError::InvalidParameter("invalid cached vertex index".into())),
        CachedEntityRef::Raw { index, generation } => Ok(synth_vertex_id(index, generation)),
    }
}

fn encode_ev_kind(kind: EvolutionKind) -> CachedEvolutionKind {
    match kind {
        EvolutionKind::Modified => CachedEvolutionKind::Modified,
        EvolutionKind::Generated => CachedEvolutionKind::Generated,
        EvolutionKind::Deleted => CachedEvolutionKind::Deleted,
    }
}

fn decode_ev_kind(kind: CachedEvolutionKind) -> EvolutionKind {
    match kind {
        CachedEvolutionKind::Modified => EvolutionKind::Modified,
        CachedEvolutionKind::Generated => EvolutionKind::Generated,
        CachedEvolutionKind::Deleted => EvolutionKind::Deleted,
    }
}

fn encode_history(hist: &EvolutionHistory, maps: &SolidIdMaps) -> CachedHistory {
    let mut face_source_refs = Vec::new();
    let mut face_result_refs = Vec::new();
    let mut face_merges = Vec::new();
    let mut face_signatures = Vec::new();
    let mut face_adjacencies = Vec::new();
    let mut seen_face_sources = BTreeSet::new();
    let mut seen_face_results = BTreeSet::new();

    let faces: Vec<CachedFaceEvolution> = hist
        .faces
        .iter()
        .map(|ev| {
            if seen_face_sources.insert(ev.source)
                && let Some(pref) = hist.face_source_ref(ev.source)
            {
                face_source_refs.push((TopoTagDto::from(ev.source), PersistentRefDto::from(pref)));
            }
            let results: Vec<CachedEntityRef> = ev
                .results
                .iter()
                .map(|&fid| {
                    let cref = map_entity_ref(fid.index(), fid.generation(), &maps.faces);
                    if seen_face_results.insert(fid) {
                        if let Some(pref) = hist.face_result_ref(fid) {
                            face_result_refs.push((cref, PersistentRefDto::from(pref)));
                        }
                        if let Some(merges) = hist.face_merges(fid) {
                            face_merges.push((
                                cref,
                                merges.iter().copied().map(TopoTagDto::from).collect(),
                            ));
                        }
                        if let Some(sig) = hist.face_signature(fid) {
                            face_signatures.push((cref, FaceSignatureDto::from(sig)));
                        }
                        if let Some(adj) = hist.face_adjacency(fid) {
                            face_adjacencies.push((
                                cref,
                                adj.iter().copied().map(PersistentRefDto::from).collect(),
                            ));
                        }
                    }
                    cref
                })
                .collect();
            CachedFaceEvolution {
                source: TopoTagDto::from(ev.source),
                kind: encode_ev_kind(ev.kind),
                results,
                signature: ev.signature.as_ref().map(FaceSignatureDto::from),
            }
        })
        .collect();

    let mut edge_source_refs = Vec::new();
    let mut edge_result_refs = Vec::new();
    let mut edge_merges = Vec::new();
    let mut edge_signatures = Vec::new();
    let mut edge_adjacencies = Vec::new();
    let mut seen_edge_sources = BTreeSet::new();
    let mut seen_edge_results = BTreeSet::new();

    let edges: Vec<CachedEdgeEvolution> = hist
        .edges
        .iter()
        .map(|ev| {
            if seen_edge_sources.insert(ev.source)
                && let Some(pref) = hist.edge_source_ref(ev.source)
            {
                edge_source_refs.push((TopoTagDto::from(ev.source), PersistentRefDto::from(pref)));
            }
            let results: Vec<CachedEntityRef> = ev
                .results
                .iter()
                .map(|&eid| {
                    let cref = map_entity_ref(eid.index(), eid.generation(), &maps.edges);
                    if seen_edge_results.insert(eid) {
                        if let Some(pref) = hist.edge_result_ref(eid) {
                            edge_result_refs.push((cref, PersistentRefDto::from(pref)));
                        }
                        if let Some(merges) = hist.edge_merges(eid) {
                            edge_merges.push((
                                cref,
                                merges.iter().copied().map(TopoTagDto::from).collect(),
                            ));
                        }
                        if let Some(sig) = hist.edge_signature(eid) {
                            edge_signatures.push((cref, EdgeSignatureDto::from(sig)));
                        }
                        if let Some(adj) = hist.edge_adjacency(eid) {
                            edge_adjacencies.push((
                                cref,
                                adj.iter().copied().map(PersistentRefDto::from).collect(),
                            ));
                        }
                    }
                    cref
                })
                .collect();
            CachedEdgeEvolution {
                source: TopoTagDto::from(ev.source),
                kind: encode_ev_kind(ev.kind),
                results,
                signature: ev.signature.as_ref().map(EdgeSignatureDto::from),
            }
        })
        .collect();

    let mut vertex_source_refs = Vec::new();
    let mut vertex_result_refs = Vec::new();
    let mut vertex_merges = Vec::new();
    let mut vertex_signatures = Vec::new();
    let mut vertex_adjacencies = Vec::new();
    let mut seen_vert_sources = BTreeSet::new();
    let mut seen_vert_results = BTreeSet::new();

    let vertices: Vec<CachedVertexEvolution> = hist
        .vertices
        .iter()
        .map(|ev| {
            if seen_vert_sources.insert(ev.source)
                && let Some(pref) = hist.vertex_source_ref(ev.source)
            {
                vertex_source_refs
                    .push((TopoTagDto::from(ev.source), PersistentRefDto::from(pref)));
            }
            let results: Vec<CachedEntityRef> = ev
                .results
                .iter()
                .map(|&vid| {
                    let cref = map_entity_ref(vid.index(), vid.generation(), &maps.verts);
                    if seen_vert_results.insert(vid) {
                        if let Some(pref) = hist.vertex_result_ref(vid) {
                            vertex_result_refs.push((cref, PersistentRefDto::from(pref)));
                        }
                        if let Some(merges) = hist.vertex_merges(vid) {
                            vertex_merges.push((
                                cref,
                                merges.iter().copied().map(TopoTagDto::from).collect(),
                            ));
                        }
                        if let Some(sig) = hist.vertex_signature(vid) {
                            vertex_signatures.push((cref, VertexSignatureDto::from(sig)));
                        }
                        if let Some(adj) = hist.vertex_adjacency(vid) {
                            vertex_adjacencies.push((
                                cref,
                                adj.iter().copied().map(PersistentRefDto::from).collect(),
                            ));
                        }
                    }
                    cref
                })
                .collect();
            CachedVertexEvolution {
                source: TopoTagDto::from(ev.source),
                kind: encode_ev_kind(ev.kind),
                results,
                signature: ev.signature.as_ref().map(VertexSignatureDto::from),
            }
        })
        .collect();

    CachedHistory {
        faces,
        edges,
        vertices,
        face_source_refs,
        face_result_refs,
        face_merges,
        face_signatures,
        face_adjacencies,
        edge_source_refs,
        edge_result_refs,
        edge_merges,
        edge_signatures,
        edge_adjacencies,
        vertex_source_refs,
        vertex_result_refs,
        vertex_merges,
        vertex_signatures,
        vertex_adjacencies,
    }
}

fn decode_history(
    dto: &CachedHistory,
    remap: &DecodedIdRemap,
) -> Result<EvolutionHistory, FeatureError> {
    let mut hist = EvolutionHistory::new();

    for ev in &dto.faces {
        let mut results = Vec::with_capacity(ev.results.len());
        for &r in &ev.results {
            results.push(resolve_cached_face(r, remap)?);
        }
        let signature = ev.signature.as_ref().map(Into::into);
        hist.push_face(FaceEvolution {
            source: TopoTag::from(ev.source),
            kind: decode_ev_kind(ev.kind),
            results,
            signature,
        });
    }
    for (src, pref) in &dto.face_source_refs {
        hist.record_face_source_ref(TopoTag::from(*src), (*pref).into());
    }
    for (r, pref) in &dto.face_result_refs {
        hist.record_face_result_ref(resolve_cached_face(*r, remap)?, (*pref).into());
    }
    for (r, srcs) in &dto.face_merges {
        hist.record_face_merge(
            resolve_cached_face(*r, remap)?,
            srcs.iter().copied().map(TopoTag::from),
        );
    }
    for (r, sig) in &dto.face_signatures {
        hist.record_face_signature(resolve_cached_face(*r, remap)?, sig.into());
    }
    for (r, adj) in &dto.face_adjacencies {
        let prefs: Vec<cadr::brep::PersistentRef> = adj.iter().copied().map(Into::into).collect();
        hist.record_face_adjacency(resolve_cached_face(*r, remap)?, prefs);
    }

    for ev in &dto.edges {
        let mut results = Vec::with_capacity(ev.results.len());
        for &r in &ev.results {
            results.push(resolve_cached_edge(r, remap)?);
        }
        let signature = ev.signature.as_ref().map(Into::into);
        hist.push_edge(EdgeEvolution {
            source: TopoTag::from(ev.source),
            kind: decode_ev_kind(ev.kind),
            results,
            signature,
        });
    }
    for (src, pref) in &dto.edge_source_refs {
        hist.record_edge_source_ref(TopoTag::from(*src), (*pref).into());
    }
    for (r, pref) in &dto.edge_result_refs {
        hist.record_edge_result_ref(resolve_cached_edge(*r, remap)?, (*pref).into());
    }
    for (r, srcs) in &dto.edge_merges {
        hist.record_edge_merge(
            resolve_cached_edge(*r, remap)?,
            srcs.iter().copied().map(TopoTag::from),
        );
    }
    for (r, sig) in &dto.edge_signatures {
        hist.record_edge_signature(resolve_cached_edge(*r, remap)?, sig.into());
    }
    for (r, adj) in &dto.edge_adjacencies {
        let prefs: Vec<cadr::brep::PersistentRef> = adj.iter().copied().map(Into::into).collect();
        hist.record_edge_adjacency(resolve_cached_edge(*r, remap)?, prefs);
    }

    for ev in &dto.vertices {
        let mut results = Vec::with_capacity(ev.results.len());
        for &r in &ev.results {
            results.push(resolve_cached_vertex(r, remap)?);
        }
        let signature = match &ev.signature {
            Some(s) => Some(s.try_into()?),
            None => None,
        };
        hist.push_vertex(VertexEvolution {
            source: TopoTag::from(ev.source),
            kind: decode_ev_kind(ev.kind),
            results,
            signature,
        });
    }
    for (src, pref) in &dto.vertex_source_refs {
        hist.record_vertex_source_ref(TopoTag::from(*src), (*pref).into());
    }
    for (r, pref) in &dto.vertex_result_refs {
        hist.record_vertex_result_ref(resolve_cached_vertex(*r, remap)?, (*pref).into());
    }
    for (r, srcs) in &dto.vertex_merges {
        hist.record_vertex_merge(
            resolve_cached_vertex(*r, remap)?,
            srcs.iter().copied().map(TopoTag::from),
        );
    }
    for (r, sig) in &dto.vertex_signatures {
        hist.record_vertex_signature(resolve_cached_vertex(*r, remap)?, sig.try_into()?);
    }
    for (r, adj) in &dto.vertex_adjacencies {
        let prefs: Vec<cadr::brep::PersistentRef> = adj.iter().copied().map(Into::into).collect();
        hist.record_vertex_adjacency(resolve_cached_vertex(*r, remap)?, prefs);
    }

    Ok(hist)
}
