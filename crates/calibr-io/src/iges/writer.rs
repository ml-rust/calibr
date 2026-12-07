//! Strict 80-column IGES 5.3 writer supporting B-Rep solids (`186`/`502`–`514`),
//! trimmed parametric surfaces (`144`/`142`), exact NURBS geometry (`126`/`128`),
//! analytic curves (`110`/`100`/`124`), and multi-body subfigures (`308`/`408`).

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI, TAU};

use cadr::brep::{
    BrepModel, Curve, Curve2d, EdgeId, FaceId, LoopId, ShellId, SolidId, Surface, VertexId,
};
use cadr::nurbs::{NurbsCurve, NurbsSurface};
use calibr_step::slice_nurbs_curve_to_range;

use crate::error::IoError;
use crate::iges::{
    IGES_DATA_WIDTH, IGES_PARAM_WIDTH, IgesConfig, format_hollerith, format_iges_f64,
    unit_to_iges_flag_and_name,
};
use crate::math::{cross3, dot3, norm3, normalize_or_default, sub3};

/// Exports all closed solids and open shells in `model` as a strict 80-column IGES 5.3 string.
///
/// When `model` contains multiple bodies, each body is wrapped in a Type `308` Subfigure
/// Definition and instantiated via a Type `408` Singular Subfigure Instance.
pub fn export_iges(model: &BrepModel, config: &IgesConfig) -> Result<String, IoError> {
    validate_config(config)?;

    let solids: Vec<SolidId> = model.solids.iter().map(|(id, _)| id).collect();
    let mut solid_shells: BTreeSet<ShellId> = BTreeSet::new();
    for &sid in &solids {
        if let Some(s) = model.solids.get(sid) {
            solid_shells.insert(s.outer_shell);
            for &vs in &s.inner_shells {
                solid_shells.insert(vs);
            }
        }
    }
    let open_shells: Vec<ShellId> = model
        .shells
        .iter()
        .map(|(id, _)| id)
        .filter(|id| !solid_shells.contains(id))
        .collect();

    if solids.is_empty() && open_shells.is_empty() {
        return Err(IoError::InvalidInput(
            "cannot export IGES from a BrepModel with no solids or shells".to_string(),
        ));
    }

    let mut writer = IgesWriter::new(model, config);
    let total_bodies = solids.len() + open_shells.len();
    let use_subfigures = total_bodies > 1;
    let mut body_idx = 0usize;

    for sid in solids {
        body_idx += 1;
        let top_entities = writer.emit_solid(sid, use_subfigures)?;
        if use_subfigures {
            let name = format!("Solid_{body_idx}");
            let def_de = writer.emit_subfigure_definition(&name, &top_entities);
            writer.emit_subfigure_instance(def_de, [0.0, 0.0, 0.0], 1.0, 0);
        }
    }

    for sh_id in open_shells {
        body_idx += 1;
        let top_entities = writer.emit_open_shell_trimmed(sh_id, use_subfigures)?;
        if use_subfigures && !top_entities.is_empty() {
            let name = format!("Shell_{body_idx}");
            let def_de = writer.emit_subfigure_definition(&name, &top_entities);
            writer.emit_subfigure_instance(def_de, [0.0, 0.0, 0.0], 1.0, 0);
        }
    }

    Ok(writer.finish())
}

/// Exports a single closed `solid` from `model` as a strict 80-column IGES 5.3 string.
pub fn export_solid_iges(
    model: &BrepModel,
    solid: SolidId,
    config: &IgesConfig,
) -> Result<String, IoError> {
    validate_config(config)?;
    if !model.solids.contains(solid) {
        return Err(IoError::InvalidInput(format!(
            "solid {solid:?} does not exist in BrepModel"
        )));
    }
    let mut writer = IgesWriter::new(model, config);
    writer.emit_solid(solid, false)?;
    Ok(writer.finish())
}

fn validate_config(config: &IgesConfig) -> Result<(), IoError> {
    if !config.model_space_scale.is_finite() || config.model_space_scale <= 0.0 {
        return Err(IoError::InvalidInput(
            "IGES model_space_scale must be finite and positive".to_string(),
        ));
    }
    if !config.tolerance_mm.is_finite() || config.tolerance_mm <= 0.0 {
        return Err(IoError::InvalidInput(
            "IGES tolerance_mm must be finite and positive".to_string(),
        ));
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct DirectoryRecord {
    de_seq: usize,
    entity_type: i32,
    param_ptr: usize,
    param_count: usize,
    xform_ptr: usize,
    status: &'static str,
    form: i32,
    label: String,
}

struct IgesWriter<'a> {
    model: &'a BrepModel,
    config: &'a IgesConfig,
    /// Scale from millimetres (internal B-Rep unit) to export IGES unit.
    scale: f64,
    max_coord: f64,
    de_records: Vec<DirectoryRecord>,
    p_lines: Vec<String>,
    edge_curve_cache: BTreeMap<EdgeId, usize>,
}

impl<'a> IgesWriter<'a> {
    fn new(model: &'a BrepModel, config: &'a IgesConfig) -> Self {
        Self {
            model,
            config,
            scale: 1.0 / config.unit.scale_to_mm(),
            max_coord: 0.0,
            de_records: Vec::new(),
            p_lines: Vec::new(),
            edge_curve_cache: BTreeMap::new(),
        }
    }

    fn record_point(&mut self, p: [f64; 3]) -> [f64; 3] {
        let s = self.scale;
        let sp = [p[0] * s, p[1] * s, p[2] * s];
        for c in sp {
            if c.is_finite() {
                self.max_coord = self.max_coord.max(c.abs());
            }
        }
        sp
    }

    fn add_entity(
        &mut self,
        entity_type: i32,
        form: i32,
        xform_ptr: usize,
        subordinate: bool,
        label: &str,
        params: &[String],
    ) -> usize {
        let de_seq = self.de_records.len() * 2 + 1;
        let param_ptr = self.p_lines.len() + 1;

        let mut all_tokens = Vec::with_capacity(1 + params.len());
        all_tokens.push(entity_type.to_string());
        all_tokens.extend(params.iter().cloned());

        let wrapped = pack_param_tokens(&all_tokens, IGES_PARAM_WIDTH);
        let param_count = wrapped.len();
        for chunk in wrapped {
            let p_seq = self.p_lines.len() + 1;
            let line = format!("{chunk:<64} {de_seq:>7}P{p_seq:>7}");
            self.p_lines.push(line);
        }

        let status = if subordinate { "00010001" } else { "00000000" };
        let clean_label: String = label
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
            .take(8)
            .collect();

        self.de_records.push(DirectoryRecord {
            de_seq,
            entity_type,
            param_ptr,
            param_count,
            xform_ptr,
            status,
            form,
            label: clean_label,
        });
        de_seq
    }

    fn finish(self) -> String {
        let mut out = String::new();

        // 1. Start (S) section
        let start_text = format!(
            "IGES 5.3 export generated by Calibr ({})",
            self.config.product_name
        );
        let s_lines = format_start_lines(&start_text);
        let s_count = s_lines.len();
        for line in s_lines {
            out.push_str(&line);
            out.push('\n');
        }

        // 2. Global (G) section
        let (unit_flag, unit_name) = unit_to_iges_flag_and_name(self.config.unit);
        let tol_unit = self.config.tolerance_mm * self.scale;
        let max_coord = if self.max_coord > 0.0 {
            self.max_coord
        } else {
            1.0
        };
        let product_h = format_hollerith(&self.config.product_name);
        let file_h = format_hollerith(&format!("{}.igs", self.config.product_name));
        let sys_h = format_hollerith("Calibr");
        let ver_h = format_hollerith("0.4.1");
        let author_h = format_hollerith(&self.config.author);
        let org_h = format_hollerith(&self.config.organization);
        let date_h = format_hollerith("20260101.000000");

        let g_tokens = vec![
            "1H,".to_string(),
            "1H;".to_string(),
            product_h.clone(),
            file_h,
            sys_h,
            ver_h,
            "32".to_string(),
            "38".to_string(),
            "6".to_string(),
            "308".to_string(),
            "15".to_string(),
            product_h,
            format_iges_f64(self.config.model_space_scale),
            unit_flag.to_string(),
            format_hollerith(unit_name),
            "1".to_string(),
            "0.1".to_string(),
            date_h.clone(),
            format_iges_f64(tol_unit),
            format_iges_f64(max_coord),
            author_h,
            org_h,
            "11".to_string(),
            "0".to_string(),
            date_h,
        ];
        let g_chunks = pack_param_tokens(&g_tokens, IGES_DATA_WIDTH);
        let g_count = g_chunks.len();
        for (idx, chunk) in g_chunks.into_iter().enumerate() {
            let seq = idx + 1;
            out.push_str(&format!("{chunk:<72}G{seq:>7}\n"));
        }

        // 3. Directory Entry (D) section
        let d_count = self.de_records.len() * 2;
        for rec in &self.de_records {
            let seq1 = rec.de_seq;
            let seq2 = rec.de_seq + 1;
            out.push_str(&format!(
                "{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{}D{:>7}\n",
                rec.entity_type, rec.param_ptr, 0, 0, 0, 0, rec.xform_ptr, 0, rec.status, seq1
            ));
            out.push_str(&format!(
                "{:>8}{:>8}{:>8}{:>8}{:>8}{:8}{:8}{:>8}{:>8}D{:>7}\n",
                rec.entity_type, 0, 0, rec.param_count, rec.form, "", "", rec.label, 0, seq2
            ));
        }

        // 4. Parameter Data (P) section
        let p_count = self.p_lines.len();
        for line in &self.p_lines {
            out.push_str(line);
            out.push('\n');
        }

        // 5. Terminate (T) section
        out.push_str(&format!(
            "S{s_count:>7}G{g_count:>7}D{d_count:>7}P{p_count:>7}{:40}T{:>7}\n",
            "", 1
        ));

        out
    }

    fn emit_solid(&mut self, solid_id: SolidId, subordinate: bool) -> Result<Vec<usize>, IoError> {
        let solid = self
            .model
            .solids
            .get(solid_id)
            .ok_or_else(|| IoError::InvalidInput(format!("missing solid {solid_id:?}")))?;

        let mut shell_ids = Vec::with_capacity(1 + solid.inner_shells.len());
        shell_ids.push(solid.outer_shell);
        shell_ids.extend_from_slice(&solid.inner_shells);

        // Collect all unique vertices and edges across all shells in deterministic order.
        let mut vertex_ids: Vec<VertexId> = Vec::new();
        let mut vertex_index: BTreeMap<VertexId, usize> = BTreeMap::new();
        let mut edge_ids: Vec<EdgeId> = Vec::new();
        let mut edge_index: BTreeMap<EdgeId, usize> = BTreeMap::new();

        for &sh_id in &shell_ids {
            let shell = self
                .model
                .shells
                .get(sh_id)
                .ok_or_else(|| IoError::InvalidInput(format!("missing shell {sh_id:?}")))?;
            for &fid in &shell.faces {
                let face = self
                    .model
                    .faces
                    .get(fid)
                    .ok_or_else(|| IoError::InvalidInput(format!("missing face {fid:?}")))?;
                for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied())
                {
                    let ces = self.model.loop_coedges(lid)?;
                    for ce_id in ces {
                        let ce = self.model.coedges.get(ce_id).ok_or_else(|| {
                            IoError::InvalidInput(format!("missing coedge {ce_id:?}"))
                        })?;
                        let edge = self.model.edges.get(ce.edge).ok_or_else(|| {
                            IoError::InvalidInput(format!("missing edge {:?}", ce.edge))
                        })?;
                        if let std::collections::btree_map::Entry::Vacant(e) =
                            edge_index.entry(ce.edge)
                        {
                            let idx = edge_ids.len() + 1;
                            e.insert(idx);
                            edge_ids.push(ce.edge);
                        }
                        for vid in [edge.start, edge.end] {
                            if let std::collections::btree_map::Entry::Vacant(e) =
                                vertex_index.entry(vid)
                            {
                                let idx = vertex_ids.len() + 1;
                                e.insert(idx);
                                vertex_ids.push(vid);
                            }
                        }
                    }
                }
            }
        }

        // Emit Type 502 (Vertex List, Form 1).
        let mut v_params = Vec::with_capacity(1 + vertex_ids.len() * 3);
        v_params.push(vertex_ids.len().to_string());
        for &vid in &vertex_ids {
            let vtx = self
                .model
                .vertices
                .get(vid)
                .ok_or_else(|| IoError::InvalidInput(format!("missing vertex {vid:?}")))?;
            let p = self.record_point(vtx.point);
            v_params.push(format_iges_f64(p[0]));
            v_params.push(format_iges_f64(p[1]));
            v_params.push(format_iges_f64(p[2]));
        }
        let vertex_list_de = self.add_entity(502, 1, 0, true, "VERTLIST", &v_params);

        // Emit 3D edge curves and Type 504 (Edge List, Form 1).
        let mut e_params = Vec::with_capacity(1 + edge_ids.len() * 5);
        e_params.push(edge_ids.len().to_string());
        for &eid in &edge_ids {
            let edge = self
                .model
                .edges
                .get(eid)
                .ok_or_else(|| IoError::InvalidInput(format!("missing edge {eid:?}")))?;
            let curve_de = self.emit_edge_curve(eid)?;
            let sv = *vertex_index
                .get(&edge.start)
                .ok_or_else(|| IoError::InvalidInput("missing start vertex index".to_string()))?;
            let tv = *vertex_index
                .get(&edge.end)
                .ok_or_else(|| IoError::InvalidInput("missing end vertex index".to_string()))?;
            e_params.push(curve_de.to_string());
            e_params.push(vertex_list_de.to_string());
            e_params.push(sv.to_string());
            e_params.push(vertex_list_de.to_string());
            e_params.push(tv.to_string());
        }
        let edge_list_de = self.add_entity(504, 1, 0, true, "EDGELIST", &e_params);

        // Emit Type 514 Shells (with 510 Faces, 508 Loops, 128 Surfaces, and optional 144/142).
        let mut emitted_shell_des = Vec::with_capacity(shell_ids.len());
        let mut trimmed_des: Vec<usize> = Vec::new();

        for &sh_id in &shell_ids {
            let shell = self
                .model
                .shells
                .get(sh_id)
                .ok_or_else(|| IoError::InvalidInput(format!("missing shell {sh_id:?}")))?;
            let mut sh_params = Vec::with_capacity(1 + shell.faces.len() * 2);
            sh_params.push(shell.faces.len().to_string());

            for &fid in &shell.faces {
                let face = self
                    .model
                    .faces
                    .get(fid)
                    .ok_or_else(|| IoError::InvalidInput(format!("missing face {fid:?}")))?;
                let surf_de = self.emit_face_surface_128(fid, &face.surface)?;

                // Emit 508 Loops.
                let outer_508 = self.emit_loop_508(face.outer_loop, edge_list_de, &edge_index)?;
                let mut inner_508s = Vec::with_capacity(face.inner_loops.len());
                for &in_lid in &face.inner_loops {
                    inner_508s.push(self.emit_loop_508(in_lid, edge_list_de, &edge_index)?);
                }

                // Emit 510 Face (Form 1).
                let mut f_params = Vec::with_capacity(4 + inner_508s.len());
                f_params.push(surf_de.to_string());
                f_params.push((1 + inner_508s.len()).to_string());
                f_params.push("1".to_string()); // Outer loop identified as first loop
                f_params.push(outer_508.to_string());
                for in_de in inner_508s {
                    f_params.push(in_de.to_string());
                }
                let face_de = self.add_entity(510, 1, 0, true, "FACE", &f_params);

                sh_params.push(face_de.to_string());
                sh_params.push(if face.sense { "1" } else { "0" }.to_string());

                // Emit companion Type 144 + 142 trimmed parametric surface for universal CAD compatibility.
                if self.config.emit_trimmed_surfaces {
                    let trim_de = self.emit_trimmed_surface_144(fid, surf_de, true)?;
                    trimmed_des.push(trim_de);
                }
            }

            let sh_de = self.add_entity(514, 1, 0, true, "SHELL", &sh_params);
            emitted_shell_des.push(sh_de);
        }

        // Emit Type 186 Manifold Solid B-Rep Object.
        let outer_sh_de = *emitted_shell_des
            .first()
            .ok_or_else(|| IoError::InvalidInput("solid has no outer shell".to_string()))?;
        let void_des = &emitted_shell_des[1..];
        let mut msbo_params = Vec::with_capacity(3 + void_des.len() * 2);
        msbo_params.push(outer_sh_de.to_string());
        msbo_params.push("1".to_string());
        msbo_params.push(void_des.len().to_string());
        for &v_de in void_des {
            msbo_params.push(v_de.to_string());
            msbo_params.push("1".to_string());
        }
        let msbo_de = self.add_entity(186, 0, 0, subordinate, "MSBO", &msbo_params);

        let mut top = Vec::with_capacity(1 + trimmed_des.len());
        top.push(msbo_de);
        top.extend(trimmed_des);
        Ok(top)
    }

    fn emit_open_shell_trimmed(
        &mut self,
        shell_id: ShellId,
        subordinate: bool,
    ) -> Result<Vec<usize>, IoError> {
        let shell = self
            .model
            .shells
            .get(shell_id)
            .ok_or_else(|| IoError::InvalidInput(format!("missing shell {shell_id:?}")))?;
        let mut out = Vec::with_capacity(shell.faces.len());
        for &fid in &shell.faces {
            let face = self
                .model
                .faces
                .get(fid)
                .ok_or_else(|| IoError::InvalidInput(format!("missing face {fid:?}")))?;
            let surf_de = self.emit_face_surface_128(fid, &face.surface)?;
            let trim_de = self.emit_trimmed_surface_144(fid, surf_de, subordinate)?;
            out.push(trim_de);
        }
        Ok(out)
    }

    fn emit_loop_508(
        &mut self,
        loop_id: LoopId,
        edge_list_de: usize,
        edge_index: &BTreeMap<EdgeId, usize>,
    ) -> Result<usize, IoError> {
        let ces = self.model.loop_coedges(loop_id)?;
        let mut params = Vec::with_capacity(1 + ces.len() * 5);
        params.push(ces.len().to_string());
        for ce_id in ces {
            let ce = self
                .model
                .coedges
                .get(ce_id)
                .ok_or_else(|| IoError::InvalidInput(format!("missing coedge {ce_id:?}")))?;
            let e_idx = *edge_index
                .get(&ce.edge)
                .ok_or_else(|| IoError::InvalidInput("missing edge index for loop".to_string()))?;
            params.push("0".to_string()); // Type 0 = Edge
            params.push(edge_list_de.to_string());
            params.push(e_idx.to_string());
            params.push(if ce.sense { "1" } else { "0" }.to_string());
            params.push("0".to_string()); // K = 0 optional pcurves (3D edge exact)
        }
        Ok(self.add_entity(508, 1, 0, true, "LOOP", &params))
    }

    fn emit_trimmed_surface_144(
        &mut self,
        fid: FaceId,
        surf_de: usize,
        subordinate: bool,
    ) -> Result<usize, IoError> {
        let face = self
            .model
            .faces
            .get(fid)
            .ok_or_else(|| IoError::InvalidInput(format!("missing face {fid:?}")))?;
        let outer_142 = self.emit_curve_on_surface_142(face.outer_loop, surf_de)?;
        let mut inner_142s = Vec::with_capacity(face.inner_loops.len());
        for &in_lid in &face.inner_loops {
            inner_142s.push(self.emit_curve_on_surface_142(in_lid, surf_de)?);
        }
        let mut params = Vec::with_capacity(4 + inner_142s.len());
        params.push(surf_de.to_string());
        params.push("1".to_string()); // N1 = 1: outer boundary is PTO
        params.push(inner_142s.len().to_string());
        params.push(outer_142.to_string());
        for in_de in inner_142s {
            params.push(in_de.to_string());
        }
        Ok(self.add_entity(144, 0, 0, subordinate, "TRIMSURF", &params))
    }

    fn emit_curve_on_surface_142(
        &mut self,
        loop_id: LoopId,
        surf_de: usize,
    ) -> Result<usize, IoError> {
        let ces = self.model.loop_coedges(loop_id)?;
        let mut c3_des = Vec::with_capacity(ces.len());
        let mut c2_des = Vec::with_capacity(ces.len());
        let mut all_have_pcurve = !ces.is_empty();

        for ce_id in ces {
            let ce = self
                .model
                .coedges
                .get(ce_id)
                .ok_or_else(|| IoError::InvalidInput(format!("missing coedge {ce_id:?}")))?;
            let c3 = self.emit_edge_curve(ce.edge)?;
            c3_des.push(c3);
            if let Some(pc) = &ce.pcurve {
                let c2 = self.emit_curve2d_126(pc)?;
                c2_des.push(c2);
            } else {
                all_have_pcurve = false;
            }
        }

        let cptr = if c3_des.len() == 1 {
            c3_des[0]
        } else {
            self.emit_composite_curve_102(&c3_des)
        };
        let bptr = if all_have_pcurve {
            if c2_des.len() == 1 {
                c2_des[0]
            } else {
                self.emit_composite_curve_102(&c2_des)
            }
        } else {
            0
        };
        let pref = if bptr != 0 { "3" } else { "2" };
        let params = vec![
            "0".to_string(),
            surf_de.to_string(),
            bptr.to_string(),
            cptr.to_string(),
            pref.to_string(),
        ];
        Ok(self.add_entity(142, 0, 0, true, "CURVONS", &params))
    }

    fn emit_composite_curve_102(&mut self, curve_des: &[usize]) -> usize {
        let mut params = Vec::with_capacity(1 + curve_des.len());
        params.push(curve_des.len().to_string());
        for &de in curve_des {
            params.push(de.to_string());
        }
        self.add_entity(102, 0, 0, true, "COMPCURV", &params)
    }

    fn emit_subfigure_definition(&mut self, name: &str, member_des: &[usize]) -> usize {
        let mut params = Vec::with_capacity(3 + member_des.len());
        params.push("0".to_string()); // DEPTH = 0
        params.push(format_hollerith(name));
        params.push(member_des.len().to_string());
        for &de in member_des {
            params.push(de.to_string());
        }
        self.add_entity(308, 0, 0, true, "SUBDEF", &params)
    }

    fn emit_subfigure_instance(
        &mut self,
        def_de: usize,
        translation: [f64; 3],
        scale: f64,
        xform_ptr: usize,
    ) -> usize {
        let t = self.record_point(translation);
        let params = vec![
            def_de.to_string(),
            format_iges_f64(t[0]),
            format_iges_f64(t[1]),
            format_iges_f64(t[2]),
            format_iges_f64(scale),
        ];
        self.add_entity(408, 0, xform_ptr, false, "SUBINST", &params)
    }

    fn emit_xform_124(&mut self, rot: [[f64; 3]; 3], trans: [f64; 3]) -> usize {
        let params = vec![
            format_iges_f64(rot[0][0]),
            format_iges_f64(rot[0][1]),
            format_iges_f64(rot[0][2]),
            format_iges_f64(trans[0]),
            format_iges_f64(rot[1][0]),
            format_iges_f64(rot[1][1]),
            format_iges_f64(rot[1][2]),
            format_iges_f64(trans[1]),
            format_iges_f64(rot[2][0]),
            format_iges_f64(rot[2][1]),
            format_iges_f64(rot[2][2]),
            format_iges_f64(trans[2]),
        ];
        self.add_entity(124, 0, 0, true, "XFORM", &params)
    }

    fn emit_edge_curve(&mut self, edge_id: EdgeId) -> Result<usize, IoError> {
        if let Some(&de) = self.edge_curve_cache.get(&edge_id) {
            return Ok(de);
        }
        let edge = self
            .model
            .edges
            .get(edge_id)
            .ok_or_else(|| IoError::InvalidInput(format!("missing edge {edge_id:?}")))?;
        let de = self.emit_curve(&edge.curve, edge.t_range)?;
        self.edge_curve_cache.insert(edge_id, de);
        Ok(de)
    }

    fn emit_curve(&mut self, curve: &Curve, t_range: (f64, f64)) -> Result<usize, IoError> {
        match curve {
            Curve::Line { .. } => {
                let p0 = self.record_point(curve.eval(t_range.0));
                let p1 = self.record_point(curve.eval(t_range.1));
                let params = vec![
                    format_iges_f64(p0[0]),
                    format_iges_f64(p0[1]),
                    format_iges_f64(p0[2]),
                    format_iges_f64(p1[0]),
                    format_iges_f64(p1[1]),
                    format_iges_f64(p1[2]),
                ];
                Ok(self.add_entity(110, 0, 0, true, "LINE", &params))
            }
            Curve::Circle {
                center,
                axis,
                ref_dir,
                radius,
            } => {
                let s = self.scale;
                let r_s = *radius * s;
                let c_s = self.record_point(*center);
                let (t0, t1) = t_range;
                let is_full = (t1 - t0).abs() >= TAU - 1e-9;

                let z = normalize_or_default(*axis, [0.0, 0.0, 1.0]);
                let x = normalize_or_default(*ref_dir, [1.0, 0.0, 0.0]);
                let y = normalize_or_default(cross3(z, x), [0.0, 1.0, 0.0]);

                let xy_aligned = (z[0]).abs() < 1e-12
                    && (z[1]).abs() < 1e-12
                    && (z[2] - 1.0).abs() < 1e-12
                    && (x[0] - 1.0).abs() < 1e-12
                    && (x[1]).abs() < 1e-12
                    && (x[2]).abs() < 1e-12;

                if xy_aligned && t1 >= t0 {
                    let sx = c_s[0] + r_s * t0.cos();
                    let sy = c_s[1] + r_s * t0.sin();
                    let (ex, ey) = if is_full {
                        (sx, sy)
                    } else {
                        (c_s[0] + r_s * t1.cos(), c_s[1] + r_s * t1.sin())
                    };
                    let params = vec![
                        format_iges_f64(c_s[2]),
                        format_iges_f64(c_s[0]),
                        format_iges_f64(c_s[1]),
                        format_iges_f64(sx),
                        format_iges_f64(sy),
                        format_iges_f64(ex),
                        format_iges_f64(ey),
                    ];
                    Ok(self.add_entity(100, 0, 0, true, "CIRCARC", &params))
                } else {
                    // Build local-to-world 124 transform matrix. If t1 < t0, flip Z and Y so arc is CCW.
                    let (eff_y, eff_z, a0, a1) = if t1 >= t0 {
                        (y, z, t0, t1)
                    } else {
                        ([-y[0], -y[1], -y[2]], [-z[0], -z[1], -z[2]], -t0, -t1)
                    };
                    let rot = [
                        [x[0], eff_y[0], eff_z[0]],
                        [x[1], eff_y[1], eff_z[1]],
                        [x[2], eff_y[2], eff_z[2]],
                    ];
                    let xform_de = self.emit_xform_124(rot, c_s);
                    let sx = r_s * a0.cos();
                    let sy = r_s * a0.sin();
                    let (ex, ey) = if is_full {
                        (sx, sy)
                    } else {
                        (r_s * a1.cos(), r_s * a1.sin())
                    };
                    let params = vec![
                        "0.0".to_string(),
                        "0.0".to_string(),
                        "0.0".to_string(),
                        format_iges_f64(sx),
                        format_iges_f64(sy),
                        format_iges_f64(ex),
                        format_iges_f64(ey),
                    ];
                    Ok(self.add_entity(100, 0, xform_de, true, "CIRCARC", &params))
                }
            }
            Curve::Ellipse {
                center,
                axis,
                major_dir,
                major_radius,
                minor_radius,
            } => {
                let nc = ellipse_to_nurbs_curve(
                    *center,
                    *axis,
                    *major_dir,
                    *major_radius,
                    *minor_radius,
                    t_range,
                )?;
                self.emit_nurbs_curve_126(&nc)
            }
            Curve::Nurbs(nc) => {
                let sliced = slice_nurbs_curve_to_range(nc, t_range)?;
                self.emit_nurbs_curve_126(&sliced)
            }
        }
    }

    fn emit_nurbs_curve_126(&mut self, nc: &NurbsCurve) -> Result<usize, IoError> {
        let num_pts = nc.num_control_points();
        let deg = nc.degree();
        let k = num_pts.saturating_sub(1);
        let knots = nc.knots();
        let mut weights = Vec::with_capacity(num_pts);
        let mut pts = Vec::with_capacity(num_pts);
        let mut is_poly = true;

        for &[wx, wy, wz, w] in nc.control_points() {
            if !w.is_finite() || w <= 0.0 {
                return Err(IoError::InvalidInput(
                    "NURBS curve has non-positive weight".to_string(),
                ));
            }
            if (w - 1.0).abs() > 1e-12 {
                is_poly = false;
            }
            weights.push(w);
            let p = self.record_point([wx / w, wy / w, wz / w]);
            pts.push(p);
        }

        let closed = if let (Some(&first), Some(&last)) = (pts.first(), pts.last()) {
            norm3(sub3(first, last)) < 1e-9
        } else {
            false
        };

        let mut params = Vec::with_capacity(11 + knots.len() + num_pts * 4);
        params.push(k.to_string());
        params.push(deg.to_string());
        params.push("0".to_string()); // PROP1: nonplanar (general)
        params.push(if closed { "1" } else { "0" }.to_string());
        params.push(if is_poly { "1" } else { "0" }.to_string());
        params.push("0".to_string()); // PROP4: nonperiodic

        for &kv in knots {
            params.push(format_iges_f64(kv));
        }
        for &w in &weights {
            params.push(format_iges_f64(w));
        }
        for p in &pts {
            params.push(format_iges_f64(p[0]));
            params.push(format_iges_f64(p[1]));
            params.push(format_iges_f64(p[2]));
        }

        let (v0, v1) = nc.domain();
        params.push(format_iges_f64(v0));
        params.push(format_iges_f64(v1));
        params.push("0.0".to_string());
        params.push("0.0".to_string());
        params.push("0.0".to_string());

        Ok(self.add_entity(126, 0, 0, true, "NURBSCV", &params))
    }

    fn emit_curve2d_126(&mut self, c2: &Curve2d) -> Result<usize, IoError> {
        let (deg, knots, ctrl_2d_h): (usize, Vec<f64>, Vec<[f64; 3]>) = match c2 {
            Curve2d::Line { origin, dir } => (
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                vec![
                    [origin[0], origin[1], 1.0],
                    [origin[0] + dir[0], origin[1] + dir[1], 1.0],
                ],
            ),
            Curve2d::Circle { center, radius } => {
                let (k, pts_h) = full_circle_2d_nurbs(*center, *radius);
                (2, k, pts_h)
            }
            Curve2d::Nurbs(nc2) => (
                nc2.degree(),
                nc2.knots().to_vec(),
                nc2.control_points().to_vec(),
            ),
        };

        let num_pts = ctrl_2d_h.len();
        let k = num_pts.saturating_sub(1);
        let mut is_poly = true;
        let mut weights = Vec::with_capacity(num_pts);
        let mut pts = Vec::with_capacity(num_pts);
        for &[wu, wv, w] in &ctrl_2d_h {
            if !w.is_finite() || w <= 0.0 {
                return Err(IoError::InvalidInput(
                    "2D NURBS pcurve has non-positive weight".to_string(),
                ));
            }
            if (w - 1.0).abs() > 1e-12 {
                is_poly = false;
            }
            weights.push(w);
            pts.push([wu / w, wv / w]);
        }

        let mut params = Vec::with_capacity(11 + knots.len() + num_pts * 4);
        params.push(k.to_string());
        params.push(deg.to_string());
        params.push("1".to_string()); // Planar (UV space)
        params.push("0".to_string());
        params.push(if is_poly { "1" } else { "0" }.to_string());
        params.push("0".to_string());
        for &kv in &knots {
            params.push(format_iges_f64(kv));
        }
        for &w in &weights {
            params.push(format_iges_f64(w));
        }
        for p in &pts {
            params.push(format_iges_f64(p[0]));
            params.push(format_iges_f64(p[1]));
            params.push("0.0".to_string());
        }
        let v0 = knots.get(deg).copied().unwrap_or(0.0);
        let v1 = knots.get(num_pts).copied().unwrap_or(1.0);
        params.push(format_iges_f64(v0));
        params.push(format_iges_f64(v1));
        params.push("0.0".to_string());
        params.push("0.0".to_string());
        params.push("1.0".to_string());

        Ok(self.add_entity(126, 0, 0, true, "PCURVE", &params))
    }

    fn emit_face_surface_128(&mut self, fid: FaceId, surf: &Surface) -> Result<usize, IoError> {
        let ns = match surf {
            Surface::Nurbs(ns) => ns.clone(),
            Surface::Plane {
                origin,
                u_axis,
                v_axis,
                ..
            } => {
                let (u_min, u_max, v_min, v_max) = self.estimate_face_uv_bounds(fid, surf);
                plane_to_nurbs_surface(*origin, *u_axis, *v_axis, u_min, u_max, v_min, v_max)?
            }
            Surface::Cylinder {
                origin,
                axis,
                ref_dir,
                radius,
            } => {
                let (_, _, v_min, v_max) = self.estimate_face_uv_bounds(fid, surf);
                cylinder_to_nurbs_surface(*origin, *axis, *ref_dir, *radius, v_min, v_max)?
            }
            Surface::Cone {
                apex,
                axis,
                ref_dir,
                half_angle,
            } => {
                let (_, _, v_min, v_max) = self.estimate_face_uv_bounds(fid, surf);
                cone_to_nurbs_surface(*apex, *axis, *ref_dir, *half_angle, v_min, v_max)?
            }
            Surface::Sphere {
                center,
                axis,
                ref_dir,
                radius,
            } => sphere_to_nurbs_surface(*center, *axis, *ref_dir, *radius)?,
            Surface::Torus {
                center,
                axis,
                ref_dir,
                major_radius,
                minor_radius,
            } => torus_to_nurbs_surface(*center, *axis, *ref_dir, *major_radius, *minor_radius)?,
        };
        self.emit_nurbs_surface_128(&ns)
    }

    fn emit_nurbs_surface_128(&mut self, ns: &NurbsSurface) -> Result<usize, IoError> {
        let num_u = ns.num_u();
        let num_v = ns.num_v();
        let deg_u = ns.degree_u();
        let deg_v = ns.degree_v();
        let k1 = num_u.saturating_sub(1);
        let k2 = num_v.saturating_sub(1);
        let knots_u = ns.knots_u();
        let knots_v = ns.knots_v();
        let ctrl = ns.control_points();

        let mut is_poly = true;
        let mut weights = Vec::with_capacity(num_u * num_v);
        let mut pts = Vec::with_capacity(num_u * num_v);

        // IGES Type 128 stores weights and control points in U-fastest order:
        // (0,0), (1,0), ..., (K1,0), (0,1), ..., (K1,K2).
        for j in 0..num_v {
            for i in 0..num_u {
                let &[wx, wy, wz, w] = ctrl.get(i * num_v + j).ok_or_else(|| {
                    IoError::InvalidInput("NURBS surface grid index out of range".to_string())
                })?;
                if !w.is_finite() || w <= 0.0 {
                    return Err(IoError::InvalidInput(
                        "NURBS surface has non-positive weight".to_string(),
                    ));
                }
                if (w - 1.0).abs() > 1e-12 {
                    is_poly = false;
                }
                weights.push(w);
                pts.push(self.record_point([wx / w, wy / w, wz / w]));
            }
        }

        let (u0, u1) = ns.domain_u();
        let (v0, v1) = ns.domain_v();

        let mut params = Vec::with_capacity(13 + knots_u.len() + knots_v.len() + num_u * num_v * 4);
        params.push(k1.to_string());
        params.push(k2.to_string());
        params.push(deg_u.to_string());
        params.push(deg_v.to_string());
        params.push("0".to_string()); // PROP1: closed U
        params.push("0".to_string()); // PROP2: closed V
        params.push(if is_poly { "1" } else { "0" }.to_string());
        params.push("0".to_string()); // PROP4: periodic U
        params.push("0".to_string()); // PROP5: periodic V

        for &kv in knots_u {
            params.push(format_iges_f64(kv));
        }
        for &kv in knots_v {
            params.push(format_iges_f64(kv));
        }
        for &w in &weights {
            params.push(format_iges_f64(w));
        }
        for p in &pts {
            params.push(format_iges_f64(p[0]));
            params.push(format_iges_f64(p[1]));
            params.push(format_iges_f64(p[2]));
        }
        params.push(format_iges_f64(u0));
        params.push(format_iges_f64(u1));
        params.push(format_iges_f64(v0));
        params.push(format_iges_f64(v1));

        Ok(self.add_entity(128, 0, 0, true, "NURBSSF", &params))
    }

    fn estimate_face_uv_bounds(&self, fid: FaceId, surf: &Surface) -> (f64, f64, f64, f64) {
        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;

        if let Some(face) = self.model.faces.get(fid) {
            for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
                if let Ok(ces) = self.model.loop_coedges(lid) {
                    for ce_id in ces {
                        if let Some(ce) = self.model.coedges.get(ce_id)
                            && let Some(edge) = self.model.edges.get(ce.edge)
                        {
                            let (t0, t1) = edge.t_range;
                            for k in 0..=8 {
                                let t = t0 + (t1 - t0) * ((k as f64) / 8.0);
                                let pt = edge.curve.eval(t);
                                if let Ok((u, v)) = surf.uv_project(pt)
                                    && u.is_finite()
                                    && v.is_finite()
                                {
                                    u_min = u_min.min(u);
                                    u_max = u_max.max(u);
                                    v_min = v_min.min(v);
                                    v_max = v_max.max(v);
                                }
                            }
                        }
                    }
                }
            }
        }

        if !u_min.is_finite() || !u_max.is_finite() || (u_max - u_min) < 1e-9 {
            u_min = -1.0;
            u_max = 1.0;
        }
        if !v_min.is_finite() || !v_max.is_finite() || (v_max - v_min) < 1e-9 {
            v_min = -1.0;
            v_max = 1.0;
        }

        // Expand slightly on planar domains so boundary curves sit comfortably inside the patch.
        if matches!(surf, Surface::Plane { .. }) {
            let du = (u_max - u_min) * 0.05;
            let dv = (v_max - v_min) * 0.05;
            (u_min - du, u_max + du, v_min - dv, v_max + dv)
        } else {
            (u_min, u_max, v_min, v_max)
        }
    }
}

fn format_start_lines(text: &str) -> Vec<String> {
    let clean: String = text
        .chars()
        .map(|c| {
            if c.is_ascii_graphic() || c == ' ' {
                c
            } else {
                ' '
            }
        })
        .collect();
    let mut lines = Vec::new();
    let bytes = clean.as_bytes();
    let mut pos = 0usize;
    let mut seq = 1usize;
    while pos < bytes.len() || lines.is_empty() {
        let end = (pos + IGES_DATA_WIDTH).min(bytes.len());
        let chunk = &clean[pos..end];
        lines.push(format!("{chunk:<72}S{seq:>7}"));
        seq += 1;
        pos = end;
    }
    lines
}

/// Packs comma-separated tokens (terminated by `;`) into lines of at most `max_width` ASCII chars.
fn pack_param_tokens(tokens: &[String], max_width: usize) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    let mut current = String::new();

    for (idx, tok) in tokens.iter().enumerate() {
        let is_last = idx + 1 == tokens.len();
        let delim = if is_last { ';' } else { ',' };
        let piece = format!("{tok}{delim}");

        if piece.len() > max_width {
            if !current.is_empty() {
                lines.push(std::mem::take(&mut current));
            }
            let mut start = 0usize;
            while start < piece.len() {
                let end = (start + max_width).min(piece.len());
                lines.push(piece[start..end].to_string());
                start = end;
            }
            continue;
        }

        if current.len() + piece.len() > max_width && !current.is_empty() {
            lines.push(std::mem::take(&mut current));
        }
        current.push_str(&piece);
    }

    if !current.is_empty() {
        lines.push(current);
    }
    if lines.is_empty() {
        lines.push(";".to_string());
    }
    lines
}

/// Exact rational quadratic full-circle NURBS data: 9 `(cos_u, sin_u, weight)` entries and 12 knots.
fn full_circle_template() -> ([([f64; 2], f64); 9], Vec<f64>) {
    let w = FRAC_1_SQRT_2;
    let pts = [
        ([1.0, 0.0], 1.0),
        ([1.0, 1.0], w),
        ([0.0, 1.0], 1.0),
        ([-1.0, 1.0], w),
        ([-1.0, 0.0], 1.0),
        ([-1.0, -1.0], w),
        ([0.0, -1.0], 1.0),
        ([1.0, -1.0], w),
        ([1.0, 0.0], 1.0),
    ];
    let knots = vec![
        0.0,
        0.0,
        0.0,
        FRAC_PI_2,
        FRAC_PI_2,
        PI,
        PI,
        3.0 * FRAC_PI_2,
        3.0 * FRAC_PI_2,
        TAU,
        TAU,
        TAU,
    ];
    (pts, knots)
}

fn full_circle_2d_nurbs(center: [f64; 2], radius: f64) -> (Vec<f64>, Vec<[f64; 3]>) {
    let (tmpl, knots) = full_circle_template();
    let ctrl = tmpl
        .iter()
        .map(|([cx, cy], w)| {
            let x = center[0] + radius * cx;
            let y = center[1] + radius * cy;
            [x * w, y * w, *w]
        })
        .collect();
    (knots, ctrl)
}

fn plane_to_nurbs_surface(
    origin: [f64; 3],
    u_axis: [f64; 3],
    v_axis: [f64; 3],
    u_min: f64,
    u_max: f64,
    v_min: f64,
    v_max: f64,
) -> Result<NurbsSurface, IoError> {
    let us = [u_min, u_max];
    let vs = [v_min, v_max];
    let mut ctrl = Vec::with_capacity(4);
    for &u in &us {
        for &v in &vs {
            let p = [
                origin[0] + u * u_axis[0] + v * v_axis[0],
                origin[1] + u * u_axis[1] + v * v_axis[1],
                origin[2] + u * u_axis[2] + v * v_axis[2],
            ];
            ctrl.push([p[0], p[1], p[2], 1.0]);
        }
    }
    let knots_u = vec![u_min, u_min, u_max, u_max];
    let knots_v = vec![v_min, v_min, v_max, v_max];
    Ok(NurbsSurface::new(1, 1, knots_u, knots_v, 2, 2, ctrl)?)
}

fn cylinder_to_nurbs_surface(
    origin: [f64; 3],
    axis: [f64; 3],
    ref_dir: [f64; 3],
    radius: f64,
    v_min: f64,
    v_max: f64,
) -> Result<NurbsSurface, IoError> {
    let z = normalize_or_default(axis, [0.0, 0.0, 1.0]);
    let x = normalize_or_default(ref_dir, [1.0, 0.0, 0.0]);
    let y = normalize_or_default(cross3(z, x), [0.0, 1.0, 0.0]);
    let (circle, knots_u) = full_circle_template();
    let vs = [v_min, v_max];
    let knots_v = vec![v_min, v_min, v_max, v_max];

    let mut ctrl = Vec::with_capacity(9 * 2);
    for ([cx, cy], w) in &circle {
        for &v in &vs {
            let px = origin[0] + radius * (cx * x[0] + cy * y[0]) + v * z[0];
            let py = origin[1] + radius * (cx * x[1] + cy * y[1]) + v * z[1];
            let pz = origin[2] + radius * (cx * x[2] + cy * y[2]) + v * z[2];
            ctrl.push([px * w, py * w, pz * w, *w]);
        }
    }
    Ok(NurbsSurface::new(2, 1, knots_u, knots_v, 9, 2, ctrl)?)
}

fn cone_to_nurbs_surface(
    apex: [f64; 3],
    axis: [f64; 3],
    ref_dir: [f64; 3],
    half_angle: f64,
    v_min: f64,
    v_max: f64,
) -> Result<NurbsSurface, IoError> {
    let z = normalize_or_default(axis, [0.0, 0.0, 1.0]);
    let x = normalize_or_default(ref_dir, [1.0, 0.0, 0.0]);
    let y = normalize_or_default(cross3(z, x), [0.0, 1.0, 0.0]);
    let (circle, knots_u) = full_circle_template();
    let vs = [v_min, v_max];
    let knots_v = vec![v_min, v_min, v_max, v_max];

    let mut ctrl = Vec::with_capacity(9 * 2);
    for ([cx, cy], w) in &circle {
        for &v in &vs {
            let r = v * half_angle.sin();
            let axial = v * half_angle.cos();
            let px = apex[0] + r * (cx * x[0] + cy * y[0]) + axial * z[0];
            let py = apex[1] + r * (cx * x[1] + cy * y[1]) + axial * z[1];
            let pz = apex[2] + r * (cx * x[2] + cy * y[2]) + axial * z[2];
            ctrl.push([px * w, py * w, pz * w, *w]);
        }
    }
    Ok(NurbsSurface::new(2, 1, knots_u, knots_v, 9, 2, ctrl)?)
}

fn sphere_to_nurbs_surface(
    center: [f64; 3],
    axis: [f64; 3],
    ref_dir: [f64; 3],
    radius: f64,
) -> Result<NurbsSurface, IoError> {
    let z = normalize_or_default(axis, [0.0, 0.0, 1.0]);
    let x = normalize_or_default(ref_dir, [1.0, 0.0, 0.0]);
    let y = normalize_or_default(cross3(z, x), [0.0, 1.0, 0.0]);
    let (circle, knots_u) = full_circle_template();
    let w = FRAC_1_SQRT_2;
    let meridian = [
        (0.0, -radius, 1.0),
        (radius, -radius, w),
        (radius, 0.0, 1.0),
        (radius, radius, w),
        (0.0, radius, 1.0),
    ];
    let knots_v = vec![
        -FRAC_PI_2, -FRAC_PI_2, -FRAC_PI_2, 0.0, 0.0, FRAC_PI_2, FRAC_PI_2, FRAC_PI_2,
    ];

    let mut ctrl = Vec::with_capacity(9 * 5);
    for ([cx, cy], wu) in &circle {
        for &(r, axial, wv) in &meridian {
            let wt = wu * wv;
            let px = center[0] + r * (cx * x[0] + cy * y[0]) + axial * z[0];
            let py = center[1] + r * (cx * x[1] + cy * y[1]) + axial * z[1];
            let pz = center[2] + r * (cx * x[2] + cy * y[2]) + axial * z[2];
            ctrl.push([px * wt, py * wt, pz * wt, wt]);
        }
    }
    Ok(NurbsSurface::new(2, 2, knots_u, knots_v, 9, 5, ctrl)?)
}

fn torus_to_nurbs_surface(
    center: [f64; 3],
    axis: [f64; 3],
    ref_dir: [f64; 3],
    major_radius: f64,
    minor_radius: f64,
) -> Result<NurbsSurface, IoError> {
    let z = normalize_or_default(axis, [0.0, 0.0, 1.0]);
    let x = normalize_or_default(ref_dir, [1.0, 0.0, 0.0]);
    let y = normalize_or_default(cross3(z, x), [0.0, 1.0, 0.0]);
    let (circle_u, knots_u) = full_circle_template();
    let (circle_v, knots_v) = full_circle_template();

    let mut ctrl = Vec::with_capacity(9 * 9);
    for ([ux, uy], wu) in &circle_u {
        for ([vc, vs], wv) in &circle_v {
            let wt = wu * wv;
            let r = major_radius + minor_radius * vc;
            let axial = minor_radius * vs;
            let px = center[0] + r * (ux * x[0] + uy * y[0]) + axial * z[0];
            let py = center[1] + r * (ux * x[1] + uy * y[1]) + axial * z[1];
            let pz = center[2] + r * (ux * x[2] + uy * y[2]) + axial * z[2];
            ctrl.push([px * wt, py * wt, pz * wt, wt]);
        }
    }
    Ok(NurbsSurface::new(2, 2, knots_u, knots_v, 9, 9, ctrl)?)
}

fn ellipse_to_nurbs_curve(
    center: [f64; 3],
    axis: [f64; 3],
    major_dir: [f64; 3],
    major_radius: f64,
    minor_radius: f64,
    t_range: (f64, f64),
) -> Result<NurbsCurve, IoError> {
    let z = normalize_or_default(axis, [0.0, 0.0, 1.0]);
    let x_proj = sub3(
        major_dir,
        [
            z[0] * dot3(major_dir, z),
            z[1] * dot3(major_dir, z),
            z[2] * dot3(major_dir, z),
        ],
    );
    let x = normalize_or_default(x_proj, [1.0, 0.0, 0.0]);
    let y = normalize_or_default(cross3(z, x), [0.0, 1.0, 0.0]);

    let (t0, t1) = t_range;
    let delta = t1 - t0;
    let n_segs = ((delta.abs() / FRAC_PI_2).ceil() as usize).clamp(1, 4);
    let dtheta = delta / (n_segs as f64);
    let half = dtheta * 0.5;
    let w_mid = half.cos();

    let eval_pt = |theta: f64| -> [f64; 3] {
        let c = theta.cos() * major_radius;
        let s = theta.sin() * minor_radius;
        [
            center[0] + c * x[0] + s * y[0],
            center[1] + c * x[1] + s * y[1],
            center[2] + c * x[2] + s * y[2],
        ]
    };

    let mut ctrl = Vec::with_capacity(2 * n_segs + 1);
    let p_start = eval_pt(t0);
    ctrl.push([p_start[0], p_start[1], p_start[2], 1.0]);

    for seg in 0..n_segs {
        let a0 = t0 + (seg as f64) * dtheta;
        let a_mid = a0 + half;
        let a1 = a0 + dtheta;

        let cm = a_mid.cos() * major_radius / w_mid;
        let sm = a_mid.sin() * minor_radius / w_mid;
        let pm = [
            center[0] + cm * x[0] + sm * y[0],
            center[1] + cm * x[1] + sm * y[1],
            center[2] + cm * x[2] + sm * y[2],
        ];
        ctrl.push([pm[0] * w_mid, pm[1] * w_mid, pm[2] * w_mid, w_mid]);

        let p_end = eval_pt(a1);
        ctrl.push([p_end[0], p_end[1], p_end[2], 1.0]);
    }

    let mut knots = Vec::with_capacity(2 * n_segs + 4);
    knots.push(t0);
    knots.push(t0);
    knots.push(t0);
    for seg in 1..n_segs {
        let kv = t0 + (seg as f64) * dtheta;
        knots.push(kv);
        knots.push(kv);
    }
    knots.push(t1);
    knots.push(t1);
    knots.push(t1);

    Ok(NurbsCurve::new(2, knots, ctrl)?)
}
