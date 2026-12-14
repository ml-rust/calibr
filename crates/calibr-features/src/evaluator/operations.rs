//! Hole, fillet, chamfer, shell, offset, NURBS, datum, sheet-metal, and surface evaluation.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI, TAU};

use cadr::brep::{
    BrepError, EvolutionHistory, HoleKind, HoleSpec, OriginFeature, PathChain, PathSegment3d,
    Profile2d, ProfileLoop2d, ProfileSegment2d,
};
use cadr::nurbs::NurbsCurve2d;
use calibr_model::{BodyId, FeatureId};
use calibr_sketch::{Sketch2d, SketchSegmentKind};

use crate::error::FeatureError;
use crate::kernel::{
    HistoryRoleKind, KernelSolid, enrich_step_history, kernel_boundary_surface, kernel_chamfer,
    kernel_draft, kernel_far_side_seat, kernel_fillet, kernel_helix_thread, kernel_hole,
    kernel_loft_surface, kernel_nurbs_loft, kernel_nurbs_sweep, kernel_offset_open_shell,
    kernel_offset_solid, kernel_rib, kernel_shell, kernel_surface_extend, kernel_surface_knit,
    kernel_surface_trim, kernel_sweep_profile_chain_solid, kernel_sweep_surface,
    kernel_teardrop_hole, kernel_thicken, kernel_variable_fillet, profile2d_to_nurbs_section,
    propagate_tangent_chain,
};
use crate::sheet_metal::{
    ChainedFlangeSpec, ChainedSheetMetalPart, ContourFlangeSpec, FlangeEdge, FlangeSpec, HemSpec,
    JogSpec, SheetMetalModel, SheetMetalPart, build_chained_sheet_metal_solid,
    build_contour_flange_solid, build_sheet_metal_model_solid,
};
use crate::spec::{
    BodyRole, BoundarySurfaceSpec, ChamferMode, ChamferOp, DatumAxisSource, DatumAxisSpec,
    DatumPlaneRef, DatumPlaneSpec, DatumPointSource, DatumPointSpec, DraftSpec, FilletOp,
    HelixThreadSpec, HoleKindSpec, HoleOp, LoftSurfaceSpec, NurbsLoftFeatureSpec, NurbsSectionSpec,
    NurbsSweepFeatureSpec, OffsetSolidSpec, ProfileSource, RibSpec, SheetBaseFlangeSpec,
    SheetChainedFlangeSpec, SheetContourFlangeSpec, SheetEdgeFlangeSpec, SheetHemSpec,
    SheetJogSpec, ShellSpec, SketchPlaneSpec, SurfaceExtendSpec, SurfaceKnitSpec, SurfaceTrimSpec,
    SweepSurfaceSpec, ThickenSpec, VariableFilletSpec,
};

use super::eval::{eval_primitive_output, sample_edge_selector_3d, sample_sketch_curve_3d};
use super::features::{
    apply_generative_target, hole_bore_and_seat_info, resolve_hole_entry_and_dir,
};
use super::patterns::{
    resolve_edge_selection, resolve_edge_selector, resolve_face_selector, resolve_profile,
    resolve_sketch_plane,
};
use super::types::{
    DatumAxis, DatumPlane, DatumPoint, DatumRegistry, EvalOutput, LiveBodySlot, TappedHoleMetadata,
    UpdatedBody, WaveEvalCtx,
};

pub(super) fn eval_hole_feature(
    fid: FeatureId,
    h: &HoleOp,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&h.target_body)
        .ok_or(FeatureError::MissingBody(h.target_body))?;

    let (entry_point, direction) = resolve_hole_entry_and_dir(
        fid,
        h.on_face.as_ref(),
        h.entry_point_mm,
        h.face_offset_uv_mm,
        h.direction,
        base,
    )?;

    let mut tapped_meta: Option<TappedHoleMetadata> = None;
    let (bore_diameter_mm, front_seat_depth_mm, is_blind) = hole_bore_and_seat_info(h);

    if h.far_side_seat.is_some() && is_blind {
        return Err(FeatureError::InvalidParameter(format!(
            "hole {fid} cannot specify a far_side_seat on a blind hole"
        )));
    }

    let (out_solid, hist) = match h.kind {
        HoleKindSpec::Simple {
            diameter_mm,
            depth_mm,
            tip_angle_rad,
        } => kernel_hole(
            &base.solid,
            HoleSpec::new(
                entry_point,
                direction,
                HoleKind::Simple {
                    diameter: diameter_mm,
                    depth: depth_mm,
                    tip_angle: tip_angle_rad,
                },
                origin,
            ),
        )?,
        HoleKindSpec::Counterbore {
            diameter_mm,
            depth_mm,
            cbore_diameter_mm,
            cbore_depth_mm,
        } => kernel_hole(
            &base.solid,
            HoleSpec::new(
                entry_point,
                direction,
                HoleKind::Counterbore {
                    diameter: diameter_mm,
                    depth: depth_mm,
                    cbore_diameter: cbore_diameter_mm,
                    cbore_depth: cbore_depth_mm,
                },
                origin,
            ),
        )?,
        HoleKindSpec::Countersink {
            diameter_mm,
            depth_mm,
            csink_diameter_mm,
            csink_angle_rad,
        } => kernel_hole(
            &base.solid,
            HoleSpec::new(
                entry_point,
                direction,
                HoleKind::Countersink {
                    diameter: diameter_mm,
                    depth: depth_mm,
                    csink_diameter: csink_diameter_mm,
                    csink_angle: csink_angle_rad,
                },
                origin,
            ),
        )?,
        HoleKindSpec::Tapped {
            pitch_mm,
            minor_diameter_mm,
            depth_mm,
        } => {
            if !pitch_mm.is_finite() || pitch_mm <= 0.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "tapped hole {fid} pitch_mm must be finite and positive, got {pitch_mm}"
                )));
            }
            if !minor_diameter_mm.is_finite() || minor_diameter_mm <= 0.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "tapped hole {fid} minor_diameter_mm must be finite and positive, got {minor_diameter_mm}"
                )));
            }
            tapped_meta = Some(TappedHoleMetadata {
                feature_id: fid,
                pitch_mm,
                minor_diameter_mm,
                depth_mm,
                entry_point_mm: entry_point,
                direction,
            });
            kernel_hole(
                &base.solid,
                HoleSpec::new(
                    entry_point,
                    direction,
                    HoleKind::Simple {
                        diameter: minor_diameter_mm,
                        depth: depth_mm,
                        tip_angle: None,
                    },
                    origin,
                ),
            )?
        }
        HoleKindSpec::Teardrop {
            diameter_mm,
            depth_mm,
            overhang_angle_deg,
            up_axis,
        } => kernel_teardrop_hole(
            &base.solid,
            entry_point,
            direction,
            diameter_mm,
            depth_mm,
            overhang_angle_deg,
            up_axis,
            origin,
        )?,
    };

    let mut output = if let Some(seat) = h.far_side_seat {
        let mut hist_1 = hist;
        enrich_step_history(
            Some((&base.solid, &base.history)),
            None,
            &out_solid,
            origin,
            HistoryRoleKind::Boolean,
            &mut hist_1,
        )?;
        let mut mid_chain = base.history.clone();
        mid_chain.push(hist_1.clone());

        let step_origin = OriginFeature::new(origin.feature_id, origin.step.saturating_add(1));
        let (final_solid, mut hist_2) = kernel_far_side_seat(
            &base.solid,
            &out_solid,
            entry_point,
            direction,
            bore_diameter_mm,
            front_seat_depth_mm,
            seat,
            step_origin,
        )?;
        enrich_step_history(
            Some((&out_solid, &mid_chain)),
            None,
            &final_solid,
            step_origin,
            HistoryRoleKind::Boolean,
            &mut hist_2,
        )?;
        let mut next_chain = mid_chain;
        next_chain.push(hist_2.clone());
        EvalOutput {
            updated_bodies: vec![UpdatedBody {
                id: h.target_body,
                name: None,
                role: None,
                solid: final_solid,
                history: next_chain,
            }],
            emitted_histories: vec![hist_1, hist_2],
            ..EvalOutput::empty(fid)
        }
    } else {
        finalize_single_body_edit(
            fid,
            h.target_body,
            base,
            out_solid,
            hist,
            origin,
            HistoryRoleKind::Boolean,
        )?
    };
    if let Some(meta) = tapped_meta {
        output.emitted_tapped_hole = Some((h.target_body, meta));
    }
    if !h.extra_entry_points_mm.is_empty() {
        let mut cur_solid = output
            .updated_bodies
            .first()
            .map(|b| b.solid.clone())
            .unwrap_or_else(|| base.solid.clone());
        let mut cur_history = output
            .updated_bodies
            .first()
            .map(|b| b.history.clone())
            .unwrap_or_else(|| base.history.clone());
        let mut emitted = output.emitted_histories.clone();
        for (extra_idx, &extra_pt) in h.extra_entry_points_mm.iter().enumerate() {
            let step_origin = OriginFeature::new(
                origin.feature_id,
                origin.step.saturating_add(2 + extra_idx as u32),
            );
            let single = HoleOp {
                target_body: h.target_body,
                on_face: h.on_face.clone(),
                entry_point_mm: Some(extra_pt),
                face_offset_uv_mm: None,
                direction: Some(direction),
                kind: h.kind,
                far_side_seat: h.far_side_seat,
                standard: h.standard.clone(),
                extra_entry_points_mm: Vec::new(),
            };
            let temp_slot = LiveBodySlot {
                name: base.name.clone(),
                role: base.role,
                solid: cur_solid.clone(),
                history: cur_history.clone(),
            };
            let mut temp_slots = BTreeMap::new();
            temp_slots.insert(h.target_body, temp_slot);
            let sub_out = eval_hole_feature(fid, &single, &temp_slots, step_origin)?;
            if let Some(ub) = sub_out.updated_bodies.into_iter().next() {
                cur_solid = ub.solid;
                cur_history = ub.history;
            }
            emitted.extend(sub_out.emitted_histories);
        }
        output.updated_bodies = vec![UpdatedBody {
            id: h.target_body,
            name: None,
            role: None,
            solid: cur_solid,
            history: cur_history,
        }];
        output.emitted_histories = emitted;
    }
    Ok(output)
}

pub(super) fn eval_fillet_feature(
    fid: FeatureId,
    fil: &FilletOp,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&fil.target_body)
        .ok_or(FeatureError::MissingBody(fil.target_body))?;
    let (out_solid, hist) = if !fil.variable_radii.is_empty() {
        let mut resolved = Vec::new();
        let mut seen_edges = BTreeSet::new();
        for (sel, law) in &fil.variable_radii {
            let seeds = resolve_edge_selector(&base.solid, &base.history, sel, fid)?;
            let expanded = if fil.tangent_chain {
                propagate_tangent_chain(&base.solid, &seeds, fil.tangent_angle_tol_deg)
            } else {
                seeds
            };
            for eid in expanded {
                if seen_edges.insert(eid) {
                    resolved.push((eid, law.clone()));
                }
            }
        }
        kernel_variable_fillet(&base.solid, &resolved)?
    } else {
        let seeds = resolve_edge_selection(&base.solid, &base.history, &fil.edges, fid)?;
        let edge_ids = if fil.tangent_chain {
            propagate_tangent_chain(&base.solid, &seeds, fil.tangent_angle_tol_deg)
        } else {
            seeds
        };
        kernel_fillet(&base.solid, &edge_ids, fil.radius_mm)?
    };
    finalize_single_body_edit(
        fid,
        fil.target_body,
        base,
        out_solid,
        hist,
        origin,
        HistoryRoleKind::Blend,
    )
}

pub(super) fn eval_chamfer_feature(
    fid: FeatureId,
    ch: &ChamferOp,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&ch.target_body)
        .ok_or(FeatureError::MissingBody(ch.target_body))?;
    let seeds = resolve_edge_selection(&base.solid, &base.history, &ch.edges, fid)?;
    let edge_ids = if ch.tangent_chain {
        propagate_tangent_chain(&base.solid, &seeds, ch.tangent_angle_tol_deg)
    } else {
        seeds
    };
    let (d1_mm, d2_mm) = match ch.mode {
        ChamferMode::TwoDistances => (ch.d1_mm, ch.d2_mm),
        ChamferMode::DistanceAngle {
            distance_mm,
            angle_deg,
        } => {
            if !distance_mm.is_finite() || distance_mm <= 0.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "chamfer {fid} distance_mm must be positive, got {distance_mm}"
                )));
            }
            if !angle_deg.is_finite() || angle_deg <= 0.0 || angle_deg >= 90.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "chamfer {fid} angle_deg must be in (0, 90), got {angle_deg}"
                )));
            }
            (distance_mm, distance_mm * angle_deg.to_radians().tan())
        }
    };
    let (out_solid, hist) = kernel_chamfer(&base.solid, &edge_ids, d1_mm, d2_mm)?;
    finalize_single_body_edit(
        fid,
        ch.target_body,
        base,
        out_solid,
        hist,
        origin,
        HistoryRoleKind::Blend,
    )
}

pub(super) fn eval_shell_feature(
    fid: FeatureId,
    sh: &ShellSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&sh.body)
        .ok_or(FeatureError::MissingBody(sh.body))?;
    let mut open_faces = Vec::with_capacity(sh.open_faces.len());
    for sel in &sh.open_faces {
        open_faces.push(resolve_face_selector(&base.solid, &base.history, sel, fid)?);
    }
    open_faces.sort();
    open_faces.dedup();
    let (out_solid, hist) = kernel_shell(&base.solid, sh.thickness, &open_faces)?;
    finalize_single_body_edit(
        fid,
        sh.body,
        base,
        out_solid,
        hist,
        origin,
        HistoryRoleKind::Shell,
    )
}

pub(super) fn eval_offset_solid_feature(
    fid: FeatureId,
    off: &OffsetSolidSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&off.body)
        .ok_or(FeatureError::MissingBody(off.body))?;
    if base.role == BodyRole::Surface {
        let (out_solid, hist) = kernel_offset_open_shell(&base.solid, off.distance, origin)?;
        return finalize_single_body_edit(
            fid,
            off.body,
            base,
            out_solid,
            hist,
            origin,
            HistoryRoleKind::Surface,
        );
    }
    let (out_solid, hist) = kernel_offset_solid(&base.solid, off.distance)?;
    finalize_single_body_edit(
        fid,
        off.body,
        base,
        out_solid,
        hist,
        origin,
        HistoryRoleKind::Offset,
    )
}

pub(super) fn eval_variable_fillet_feature(
    fid: FeatureId,
    vf: &VariableFilletSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&vf.body)
        .ok_or(FeatureError::MissingBody(vf.body))?;
    if vf.edge_laws.is_empty() {
        return Err(FeatureError::InvalidParameter(format!(
            "variable fillet feature {fid} requires at least one edge law"
        )));
    }
    let mut resolved = Vec::new();
    let mut seen_edges = BTreeSet::new();
    for (sel, law) in &vf.edge_laws {
        let seeds = resolve_edge_selector(&base.solid, &base.history, sel, fid)?;
        let expanded = if vf.tangent_chain {
            propagate_tangent_chain(&base.solid, &seeds, vf.tangent_angle_tol_deg)
        } else {
            seeds
        };
        for eid in expanded {
            if seen_edges.insert(eid) {
                resolved.push((eid, law.clone()));
            }
        }
    }
    let (out_solid, hist) = kernel_variable_fillet(&base.solid, &resolved)?;
    finalize_single_body_edit(
        fid,
        vf.body,
        base,
        out_solid,
        hist,
        origin,
        HistoryRoleKind::Blend,
    )
}

pub(super) fn eval_nurbs_sweep_feature(
    fid: FeatureId,
    sw: &NurbsSweepFeatureSpec,
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let (tool_solid, mut tool_hist) = if !sw.path_sketches.is_empty() {
        let profile = if let Some(sketch_name) = &sw.profile_sketch {
            resolve_profile(
                &ProfileSource::Sketch {
                    name: sketch_name.clone(),
                    region_index: 0,
                },
                ctx.sketch_registry,
                ctx.sketches,
                ctx.datums,
            )?
        } else {
            nurbs_section_to_profile2d(&sw.profile)?
        };
        let spine = build_path_chain_from_sketches(
            &sw.path_sketches,
            ctx.sketch_registry,
            ctx.sketches,
            ctx.datums,
        )?;
        if sw.closed_spine && !spine.is_closed() {
            return Err(FeatureError::InvalidParameter(format!(
                "nurbs_sweep {fid} closed_spine=true but lifted path_sketches chain is open"
            )));
        }
        kernel_sweep_profile_chain_solid(&profile, &spine, sw.spine_samples)?
    } else {
        let resolved_spec;
        let effective = if let Some(sketch_name) = &sw.profile_sketch {
            let prof = resolve_profile(
                &ProfileSource::Sketch {
                    name: sketch_name.clone(),
                    region_index: 0,
                },
                ctx.sketch_registry,
                ctx.sketches,
                ctx.datums,
            )?;
            let section = profile2d_to_nurbs_section(&prof, true)?;
            let mut cloned = sw.clone();
            cloned.profile = section;
            resolved_spec = cloned;
            &resolved_spec
        } else {
            sw
        };
        kernel_nurbs_sweep(effective)?
    };
    enrich_step_history(
        None,
        None,
        &tool_solid,
        origin,
        HistoryRoleKind::Sweep,
        &mut tool_hist,
    )?;
    apply_generative_target(
        sw.target,
        sw.cut,
        BodyRole::Solid,
        fid,
        origin,
        tool_solid,
        tool_hist,
        ctx.slots,
    )
}

fn nurbs_section_to_profile2d(spec: &NurbsSectionSpec) -> Result<Profile2d, FeatureError> {
    match spec {
        NurbsSectionSpec::Circle {
            center_mm,
            u_axis,
            v_axis,
            radius_mm,
        } => {
            if !radius_mm.is_finite() || *radius_mm <= 0.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "sweep circle radius_mm must be finite and positive, got {radius_mm}"
                )));
            }
            let loop_2d = ProfileLoop2d::circle([center_mm[0], center_mm[1]], *radius_mm)?;
            Ok(Profile2d::new(
                [0.0, 0.0, 0.0],
                *u_axis,
                *v_axis,
                loop_2d,
                Vec::new(),
            )?)
        }
        NurbsSectionSpec::Points { points_mm, .. } => {
            if points_mm.len() < 3 {
                return Err(FeatureError::InvalidParameter(format!(
                    "sweep profile requires at least 3 points, got {}",
                    points_mm.len()
                )));
            }
            for &p in points_mm {
                if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                    return Err(FeatureError::InvalidParameter(
                        "sweep profile point contains non-finite coordinates".to_string(),
                    ));
                }
            }
            let mut pts2: Vec<[f64; 2]> = points_mm.iter().map(|p| [p[0], p[1]]).collect();
            if pts2.len() > 3
                && (pts2[0][0] - pts2[pts2.len() - 1][0])
                    .hypot(pts2[0][1] - pts2[pts2.len() - 1][1])
                    <= 1e-7
            {
                pts2.pop();
            }
            let mut area2 = 0.0;
            for i in 0..pts2.len() {
                let a = pts2[i];
                let b = pts2[(i + 1) % pts2.len()];
                area2 += a[0] * b[1] - b[0] * a[1];
            }
            if area2 < 0.0 {
                pts2.reverse();
            }
            let outer = ProfileLoop2d::polygon(&pts2)?;
            Ok(Profile2d::xy(outer, Vec::new())?)
        }
    }
}

fn build_path_chain_from_sketches(
    path_sketches: &[String],
    sketch_registry: &BTreeMap<String, ProfileSource>,
    sketches: &BTreeMap<String, Sketch2d>,
    datums: &DatumRegistry,
) -> Result<PathChain, FeatureError> {
    let mut raw_segments: Vec<PathSegment3d> = Vec::new();
    for sketch_name in path_sketches {
        if let Some(sk) = sketches.get(sketch_name) {
            let plane = sk.plane;
            let mut count = 0usize;
            for seg in sk.segments.values() {
                if seg.is_construction {
                    continue;
                }
                for pseg in sketch_kind_to_profile_segments(&seg.kind)? {
                    raw_segments.push(PathSegment3d::Sketch2d {
                        segment: pseg,
                        plane_origin: plane.origin,
                        u_axis: plane.u_axis,
                        v_axis: plane.v_axis,
                    });
                    count += 1;
                }
            }
            if count == 0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "path sketch `{sketch_name}` contains no non-construction segments"
                )));
            }
        } else if sketch_registry.contains_key(sketch_name) {
            let prof = resolve_profile(
                &ProfileSource::Sketch {
                    name: sketch_name.clone(),
                    region_index: 0,
                },
                sketch_registry,
                sketches,
                datums,
            )?;
            for pseg in prof.outer.segments {
                raw_segments.push(PathSegment3d::Sketch2d {
                    segment: pseg,
                    plane_origin: prof.plane_origin,
                    u_axis: prof.u_axis,
                    v_axis: prof.v_axis,
                });
            }
        } else {
            return Err(FeatureError::MissingSketch(sketch_name.clone()));
        }
    }

    if raw_segments.len() >= 2 {
        let (s0, e0) = path_sketch_segment_endpoints(&raw_segments[0])?;
        let (s1, e1) = path_sketch_segment_endpoints(&raw_segments[1])?;
        let d0_fwd = dist3(e0, s1).min(dist3(e0, e1));
        let d0_rev = dist3(s0, s1).min(dist3(s0, e1));
        if d0_fwd > 1e-5 && d0_rev <= 1e-5 {
            flip_path_sketch_segment(&mut raw_segments[0]);
        }
    }

    for i in 1..raw_segments.len() {
        let (_, prev_end) = path_sketch_segment_endpoints(&raw_segments[i - 1])?;
        let (cur_start, cur_end) = path_sketch_segment_endpoints(&raw_segments[i])?;
        if dist3(cur_start, prev_end) > 1e-5 && dist3(cur_end, prev_end) <= 1e-5 {
            flip_path_sketch_segment(&mut raw_segments[i]);
        }
    }

    Ok(PathChain::new(raw_segments)?)
}

pub(super) fn sketch_kind_to_profile_segments(
    kind: &SketchSegmentKind,
) -> Result<Vec<ProfileSegment2d>, FeatureError> {
    kind.validate()?;
    match kind {
        SketchSegmentKind::Line { start, end } => Ok(vec![ProfileSegment2d::Line {
            start: *start,
            end: *end,
        }]),
        SketchSegmentKind::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => Ok(vec![ProfileSegment2d::Arc {
            center: *center,
            radius: *radius,
            start_angle: *start_angle,
            sweep: *sweep,
        }]),
        SketchSegmentKind::Circle { center, radius } => Ok(vec![ProfileSegment2d::Circle {
            center: *center,
            radius: *radius,
            ccw: true,
        }]),
        SketchSegmentKind::Nurbs(nc) => Ok(vec![ProfileSegment2d::Nurbs(nc.clone())]),
        SketchSegmentKind::Ellipse {
            center,
            major_end,
            minor_radius,
        } => {
            let dx = major_end[0] - center[0];
            let dy = major_end[1] - center[1];
            let a = dx.hypot(dy);
            let u_hat = [dx / a, dy / a];
            let v_hat = [-u_hat[1], u_hat[0]];
            let b = *minor_radius;
            let w = FRAC_1_SQRT_2;
            let local_pts: [([f64; 2], f64); 9] = [
                ([a, 0.0], 1.0),
                ([a, b], w),
                ([0.0, b], 1.0),
                ([-a, b], w),
                ([-a, 0.0], 1.0),
                ([-a, -b], w),
                ([0.0, -b], 1.0),
                ([a, -b], w),
                ([a, 0.0], 1.0),
            ];
            let mut ctrl_pts = Vec::with_capacity(9);
            for ([lx, ly], wt) in local_pts {
                let px = center[0] + lx * u_hat[0] + ly * v_hat[0];
                let py = center[1] + lx * u_hat[1] + ly * v_hat[1];
                ctrl_pts.push([px * wt, py * wt, wt]);
            }
            let knots = vec![
                0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
            ];
            let nc = NurbsCurve2d::new(2, knots, ctrl_pts).map_err(BrepError::from)?;
            Ok(vec![ProfileSegment2d::Nurbs(nc)])
        }
        SketchSegmentKind::Slot {
            center_a,
            center_b,
            radius,
        } => {
            let dx = center_b[0] - center_a[0];
            let dy = center_b[1] - center_a[1];
            let len = dx.hypot(dy);
            let ux = dx / len;
            let uy = dy / len;
            let nr = [uy, -ux];
            let nl = [-uy, ux];
            let theta = uy.atan2(ux);
            let a_right = [center_a[0] + radius * nr[0], center_a[1] + radius * nr[1]];
            let b_right = [center_b[0] + radius * nr[0], center_b[1] + radius * nr[1]];
            let b_left = [center_b[0] + radius * nl[0], center_b[1] + radius * nl[1]];
            let a_left = [center_a[0] + radius * nl[0], center_a[1] + radius * nl[1]];
            Ok(vec![
                ProfileSegment2d::Line {
                    start: a_right,
                    end: b_right,
                },
                ProfileSegment2d::Arc {
                    center: *center_b,
                    radius: *radius,
                    start_angle: theta - FRAC_PI_2,
                    sweep: PI,
                },
                ProfileSegment2d::Line {
                    start: b_left,
                    end: a_left,
                },
                ProfileSegment2d::Arc {
                    center: *center_a,
                    radius: *radius,
                    start_angle: theta + FRAC_PI_2,
                    sweep: PI,
                },
            ])
        }
        SketchSegmentKind::Polygon {
            center,
            radius,
            sides,
            rotation,
        } => {
            let n = *sides as usize;
            let mut verts = Vec::with_capacity(n);
            for k in 0..n {
                let ang = rotation + (k as f64) * TAU / (n as f64);
                let (s, c) = ang.sin_cos();
                verts.push([center[0] + radius * c, center[1] + radius * s]);
            }
            let mut segs = Vec::with_capacity(n);
            for k in 0..n {
                segs.push(ProfileSegment2d::Line {
                    start: verts[k],
                    end: verts[(k + 1) % n],
                });
            }
            Ok(segs)
        }
    }
}

fn path_sketch_segment_endpoints(
    seg: &PathSegment3d,
) -> Result<([f64; 3], [f64; 3]), FeatureError> {
    match seg {
        PathSegment3d::Sketch2d {
            segment,
            plane_origin,
            u_axis,
            v_axis,
        } => {
            let (d0, d1) = segment.domain();
            let uv0 = segment.eval(d0)?;
            let uv1 = segment.eval(d1)?;
            let lift = |uv: [f64; 2]| -> [f64; 3] {
                [
                    plane_origin[0] + uv[0] * u_axis[0] + uv[1] * v_axis[0],
                    plane_origin[1] + uv[0] * u_axis[1] + uv[1] * v_axis[1],
                    plane_origin[2] + uv[0] * u_axis[2] + uv[1] * v_axis[2],
                ]
            };
            Ok((lift(uv0), lift(uv1)))
        }
        PathSegment3d::Curve {
            curve,
            t_range,
            sense,
        } => {
            let p0 = curve.try_eval(t_range.0)?;
            let p1 = curve.try_eval(t_range.1)?;
            Ok(if *sense { (p0, p1) } else { (p1, p0) })
        }
    }
}

fn flip_path_sketch_segment(seg: &mut PathSegment3d) {
    if let PathSegment3d::Sketch2d { segment, .. } = seg {
        *segment = match std::mem::replace(
            segment,
            ProfileSegment2d::Line {
                start: [0.0, 0.0],
                end: [1.0, 0.0],
            },
        ) {
            ProfileSegment2d::Line { start, end } => ProfileSegment2d::Line {
                start: end,
                end: start,
            },
            ProfileSegment2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => ProfileSegment2d::Arc {
                center,
                radius,
                start_angle: start_angle + sweep,
                sweep: -sweep,
            },
            ProfileSegment2d::Circle {
                center,
                radius,
                ccw,
            } => ProfileSegment2d::Circle {
                center,
                radius,
                ccw: !ccw,
            },
            ProfileSegment2d::Nurbs(nc) => ProfileSegment2d::Nurbs(nc.reverse()),
        };
    }
}

#[inline]
pub(super) fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

pub(super) fn eval_nurbs_loft_feature(
    fid: FeatureId,
    lf: &NurbsLoftFeatureSpec,
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let resolved_spec;
    let effective = if !lf.section_sketches.is_empty() {
        let mut sections = Vec::with_capacity(lf.section_sketches.len());
        for sketch_name in &lf.section_sketches {
            let prof = resolve_profile(
                &ProfileSource::Sketch {
                    name: sketch_name.clone(),
                    region_index: 0,
                },
                ctx.sketch_registry,
                ctx.sketches,
                ctx.datums,
            )?;
            sections.push(profile2d_to_nurbs_section(&prof, false)?);
        }
        let mut cloned = lf.clone();
        cloned.sections = sections;
        resolved_spec = cloned;
        &resolved_spec
    } else {
        lf
    };
    let (tool_solid, mut tool_hist) = kernel_nurbs_loft(effective)?;
    enrich_step_history(
        None,
        None,
        &tool_solid,
        origin,
        HistoryRoleKind::Loft,
        &mut tool_hist,
    )?;
    apply_generative_target(
        lf.target,
        lf.cut,
        BodyRole::Solid,
        fid,
        origin,
        tool_solid,
        tool_hist,
        ctx.slots,
    )
}

fn finalize_single_body_edit(
    fid: FeatureId,
    target_body: BodyId,
    base: &LiveBodySlot,
    out_solid: KernelSolid,
    mut hist: EvolutionHistory,
    origin: OriginFeature,
    role_kind: HistoryRoleKind,
) -> Result<EvalOutput, FeatureError> {
    enrich_step_history(
        Some((&base.solid, &base.history)),
        None,
        &out_solid,
        origin,
        role_kind,
        &mut hist,
    )?;
    let mut next_chain = base.history.clone();
    next_chain.push(hist.clone());
    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: target_body,
            name: None,
            role: None,
            solid: out_solid,
            history: next_chain,
        }],
        emitted_histories: vec![hist],
        ..EvalOutput::empty(fid)
    })
}

pub(super) fn eval_datum_plane_feature(
    fid: FeatureId,
    dp: &DatumPlaneSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    datums: &DatumRegistry,
) -> Result<EvalOutput, FeatureError> {
    if !dp.offset_mm.is_finite() {
        return Err(FeatureError::InvalidParameter(format!(
            "datum_plane {} `{}` offset_mm must be finite, got {}",
            fid, dp.name, dp.offset_mm
        )));
    }
    let (base_origin, u_axis, mut v_axis, mut normal) = match &dp.reference {
        DatumPlaneRef::Xy => (
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ),
        DatumPlaneRef::Xz => (
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ),
        DatumPlaneRef::Yz => (
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ),
        DatumPlaneRef::Face { body, face } => {
            let slot = slots.get(body).ok_or(FeatureError::MissingBody(*body))?;
            let face_id = resolve_face_selector(&slot.solid, &slot.history, face, fid)?;
            let (prof, out_normal) = slot.solid.planar_face_profile(face_id)?;
            (prof.plane_origin, prof.u_axis, prof.v_axis, out_normal)
        }
        DatumPlaneRef::Datum(ref_name) => {
            let parent = datums.planes.get(ref_name).ok_or_else(|| {
                FeatureError::InvalidParameter(format!(
                    "datum_plane {fid} references unknown datum plane `{ref_name}`"
                ))
            })?;
            (
                parent.origin_mm,
                parent.u_axis,
                parent.v_axis,
                parent.normal,
            )
        }
        DatumPlaneRef::Custom {
            origin_mm,
            u_axis,
            v_axis,
        } => {
            let sp = SketchPlaneSpec::Custom {
                origin_mm: *origin_mm,
                u_axis: *u_axis,
                v_axis: *v_axis,
            }
            .to_sketch_plane()?;
            let n = [
                sp.u_axis[1] * sp.v_axis[2] - sp.u_axis[2] * sp.v_axis[1],
                sp.u_axis[2] * sp.v_axis[0] - sp.u_axis[0] * sp.v_axis[2],
                sp.u_axis[0] * sp.v_axis[1] - sp.u_axis[1] * sp.v_axis[0],
            ];
            (sp.origin, sp.u_axis, sp.v_axis, n)
        }
    };

    let origin_mm = [
        base_origin[0] + dp.offset_mm * normal[0],
        base_origin[1] + dp.offset_mm * normal[1],
        base_origin[2] + dp.offset_mm * normal[2],
    ];
    if dp.flip_normal {
        normal = [-normal[0], -normal[1], -normal[2]];
        v_axis = [-v_axis[0], -v_axis[1], -v_axis[2]];
    }

    Ok(EvalOutput {
        emitted_datum_plane: Some(DatumPlane {
            name: dp.name.clone(),
            origin_mm,
            normal,
            u_axis,
            v_axis,
        }),
        ..EvalOutput::empty(fid)
    })
}

pub(super) fn eval_datum_axis_feature(
    fid: FeatureId,
    da: &DatumAxisSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
) -> Result<EvalOutput, FeatureError> {
    let (origin_mm, raw_dir) = match &da.source {
        DatumAxisSource::TwoPoints { start_mm, end_mm } => (
            *start_mm,
            [
                end_mm[0] - start_mm[0],
                end_mm[1] - start_mm[1],
                end_mm[2] - start_mm[2],
            ],
        ),
        DatumAxisSource::PointDirection {
            origin_mm,
            direction,
        } => (*origin_mm, *direction),
        DatumAxisSource::CylindricalFace { body, face } => {
            let slot = slots.get(body).ok_or(FeatureError::MissingBody(*body))?;
            let face_id = resolve_face_selector(&slot.solid, &slot.history, face, fid)?;
            slot.solid.face_axis_info(face_id)?
        }
    };
    let len = (raw_dir[0] * raw_dir[0] + raw_dir[1] * raw_dir[1] + raw_dir[2] * raw_dir[2]).sqrt();
    if !len.is_finite() || len <= 1e-12 {
        return Err(FeatureError::InvalidParameter(format!(
            "datum_axis {fid} `{}` has degenerate zero-length direction",
            da.name
        )));
    }
    let direction = [raw_dir[0] / len, raw_dir[1] / len, raw_dir[2] / len];
    Ok(EvalOutput {
        emitted_datum_axis: Some(DatumAxis {
            name: da.name.clone(),
            origin_mm,
            direction,
        }),
        ..EvalOutput::empty(fid)
    })
}

pub(super) fn eval_datum_point_feature(
    fid: FeatureId,
    dp: &DatumPointSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    datums: &DatumRegistry,
) -> Result<EvalOutput, FeatureError> {
    let point_mm = match &dp.source {
        DatumPointSource::Coords(p) => {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(FeatureError::InvalidParameter(format!(
                    "datum_point {fid} `{}` has non-finite coordinates",
                    dp.name
                )));
            }
            *p
        }
        DatumPointSource::FaceCentroid { body, face } => {
            let slot = slots.get(body).ok_or(FeatureError::MissingBody(*body))?;
            let face_id = resolve_face_selector(&slot.solid, &slot.history, face, fid)?;
            slot.solid.face_signature(face_id)?.centroid
        }
        DatumPointSource::PlaneUv { datum_plane, uv_mm } => {
            let plane = datums.planes.get(datum_plane).ok_or_else(|| {
                FeatureError::InvalidParameter(format!(
                    "datum_point {fid} references unknown datum plane `{datum_plane}`"
                ))
            })?;
            [
                plane.origin_mm[0] + uv_mm[0] * plane.u_axis[0] + uv_mm[1] * plane.v_axis[0],
                plane.origin_mm[1] + uv_mm[0] * plane.u_axis[1] + uv_mm[1] * plane.v_axis[1],
                plane.origin_mm[2] + uv_mm[0] * plane.u_axis[2] + uv_mm[1] * plane.v_axis[2],
            ]
        }
    };
    Ok(EvalOutput {
        emitted_datum_point: Some(DatumPoint {
            name: dp.name.clone(),
            point_mm,
        }),
        ..EvalOutput::empty(fid)
    })
}

pub(super) fn eval_draft_feature(
    fid: FeatureId,
    dr: &DraftSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&dr.body)
        .ok_or(FeatureError::MissingBody(dr.body))?;

    let (neutral_origin, pull_dir) = if let Some(nf_sel) = &dr.neutral_face {
        let nf_id = resolve_face_selector(&base.solid, &base.history, nf_sel, fid)?;
        let (orig, out_n) = base.solid.face_plane_info(nf_id)?;
        let pull = if dr.pull_direction == [0.0, 0.0, 0.0] {
            [-out_n[0], -out_n[1], -out_n[2]]
        } else {
            dr.pull_direction
        };
        (orig, pull)
    } else {
        (dr.neutral_plane_origin_mm, dr.pull_direction)
    };

    let mut face_ids = Vec::with_capacity(dr.faces.len());
    for sel in &dr.faces {
        face_ids.push(resolve_face_selector(&base.solid, &base.history, sel, fid)?);
    }
    face_ids.sort();
    face_ids.dedup();

    let (out_solid, hist) =
        kernel_draft(&base.solid, dr, neutral_origin, pull_dir, &face_ids, origin)?;
    finalize_single_body_edit(
        fid,
        dr.body,
        base,
        out_solid,
        hist,
        origin,
        HistoryRoleKind::Draft,
    )
}

pub(super) fn eval_rib_feature(
    fid: FeatureId,
    rb: &RibSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    datums: &DatumRegistry,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&rb.target_body)
        .ok_or(FeatureError::MissingBody(rb.target_body))?;
    let resolved_plane = resolve_sketch_plane(&rb.plane, datums)?;
    let (out_solid, rib_hist, mut bool_hist) =
        kernel_rib(&base.solid, rb, &resolved_plane, origin)?;
    let step_origin = OriginFeature::new(origin.feature_id, origin.step.saturating_add(1));
    enrich_step_history(
        Some((&base.solid, &base.history)),
        None,
        &out_solid,
        step_origin,
        HistoryRoleKind::Rib,
        &mut bool_hist,
    )?;
    let mut next_chain = base.history.clone();
    next_chain.push(bool_hist.clone());
    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: rb.target_body,
            name: None,
            role: None,
            solid: out_solid,
            history: next_chain,
        }],
        emitted_histories: vec![rib_hist, bool_hist],
        ..EvalOutput::empty(fid)
    })
}

pub(super) fn eval_helix_thread_feature(
    fid: FeatureId,
    ht: &HelixThreadSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let (tool_solid, mut tool_hist) = kernel_helix_thread(ht)?;
    enrich_step_history(
        None,
        None,
        &tool_solid,
        origin,
        HistoryRoleKind::Helix,
        &mut tool_hist,
    )?;
    apply_generative_target(
        ht.target,
        ht.cut,
        BodyRole::Solid,
        fid,
        origin,
        tool_solid,
        tool_hist,
        slots,
    )
}

pub(super) fn eval_sheet_base_flange_feature(
    fid: FeatureId,
    sb: &SheetBaseFlangeSpec,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let part = SheetMetalPart {
        name: sb.name.clone(),
        thickness_mm: sb.thickness_mm,
        base_width_mm: sb.width_mm,
        base_depth_mm: sb.depth_mm,
        base_holes: sb.base_holes.clone(),
        allowance: sb.allowance.clone(),
        flanges: Vec::new(),
    };
    let model = SheetMetalModel::new(part);
    let (solid, mut hist) = build_sheet_metal_model_solid(&model, origin)?;
    enrich_step_history(
        None,
        None,
        &solid,
        origin,
        HistoryRoleKind::SheetMetal,
        &mut hist,
    )?;
    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: sb.body,
            name: Some(sb.name.clone()),
            role: Some(BodyRole::Solid),
            solid,
            history: vec![hist.clone()],
        }],
        emitted_histories: vec![hist],
        updated_sheet_model: Some((sb.body, model)),
        ..EvalOutput::empty(fid)
    })
}

pub(super) fn eval_sheet_edge_flange_feature(
    fid: FeatureId,
    se: &SheetEdgeFlangeSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    sheet_models: &BTreeMap<BodyId, SheetMetalModel>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&se.target_body)
        .ok_or(FeatureError::MissingBody(se.target_body))?;
    let mut model = sheet_models.get(&se.target_body).cloned().ok_or_else(|| {
        FeatureError::InvalidParameter(format!(
            "sheet_edge_flange {fid} targets body {} which is not a sheet-metal body",
            se.target_body
        ))
    })?;

    let mut flange = FlangeSpec::on_edge(
        se.flange_id,
        se.edge,
        model.part.base_width_mm,
        model.part.base_depth_mm,
        se.length_mm,
        se.angle_rad,
        se.inner_radius_mm,
        se.direction,
        se.relief,
    );
    if let Some([s0, s1]) = se.span_mm {
        let (ep0, ep1) = se
            .edge
            .endpoints(model.part.base_width_mm, model.part.base_depth_mm);
        let len = (ep1[0] - ep0[0]).hypot(ep1[1] - ep0[1]);
        if len > 1e-9 {
            let tx = (ep1[0] - ep0[0]) / len;
            let ty = (ep1[1] - ep0[1]) / len;
            flange.edge_start = [ep0[0] + s0 * tx, ep0[1] + s0 * ty];
            flange.edge_end = [ep0[0] + s1 * tx, ep0[1] + s1 * ty];
        }
    }
    model.part.flanges.push(flange);

    rebuild_sheet_metal_body(fid, se.target_body, base, model, origin)
}

pub(super) fn eval_sheet_hem_feature(
    fid: FeatureId,
    sh: &SheetHemSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    sheet_models: &BTreeMap<BodyId, SheetMetalModel>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&sh.target_body)
        .ok_or(FeatureError::MissingBody(sh.target_body))?;
    let mut model = sheet_models.get(&sh.target_body).cloned().ok_or_else(|| {
        FeatureError::InvalidParameter(format!(
            "sheet_hem {fid} targets body {} which is not a sheet-metal body",
            sh.target_body
        ))
    })?;
    model.hems.push(HemSpec {
        id: sh.hem_id,
        edge: sh.edge,
        length_mm: sh.length_mm,
        inner_radius_mm: sh.inner_radius_mm,
        direction: sh.direction,
        kind: sh.kind,
    });
    rebuild_sheet_metal_body(fid, sh.target_body, base, model, origin)
}

pub(super) fn eval_sheet_jog_feature(
    fid: FeatureId,
    sj: &SheetJogSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    sheet_models: &BTreeMap<BodyId, SheetMetalModel>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&sj.target_body)
        .ok_or(FeatureError::MissingBody(sj.target_body))?;
    let mut model = sheet_models.get(&sj.target_body).cloned().ok_or_else(|| {
        FeatureError::InvalidParameter(format!(
            "sheet_jog {fid} targets body {} which is not a sheet-metal body",
            sj.target_body
        ))
    })?;
    model.jogs.push(JogSpec {
        id: sj.jog_id,
        edge: sj.edge,
        offset_mm: sj.offset_mm,
        run_mm: sj.run_mm,
        angle_rad: sj.angle_rad,
        inner_radius_mm: sj.inner_radius_mm,
        direction: sj.direction,
    });
    rebuild_sheet_metal_body(fid, sj.target_body, base, model, origin)
}

pub(super) fn eval_sheet_contour_flange_feature(
    fid: FeatureId,
    sc: &SheetContourFlangeSpec,
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let profile_points_mm = if let Some(ref sketch_name) = sc.profile_sketch {
        sample_sketch_polyline_2d(sketch_name, ctx)?
    } else {
        sc.profile_points_mm.clone()
    };
    let spec = ContourFlangeSpec {
        name: sc.name.clone(),
        profile_points_mm,
        thickness_mm: sc.thickness_mm,
        inner_radius_mm: sc.inner_radius_mm,
        extrude_width_mm: sc.extrude_width_mm,
        allowance: sc.allowance.clone(),
    };
    let (solid, mut hist) = build_contour_flange_solid(&spec, origin)?;
    enrich_step_history(
        None,
        None,
        &solid,
        origin,
        HistoryRoleKind::SheetMetal,
        &mut hist,
    )?;
    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: sc.body,
            name: Some(sc.name.clone()),
            role: Some(BodyRole::Solid),
            solid,
            history: vec![hist.clone()],
        }],
        emitted_histories: vec![hist],
        updated_contour_sheet: Some((sc.body, spec)),
        ..EvalOutput::empty(fid)
    })
}

pub(super) fn eval_sheet_chained_flange_feature(
    fid: FeatureId,
    scf: &SheetChainedFlangeSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    sheet_models: &BTreeMap<BodyId, SheetMetalModel>,
    chained_sheets: &BTreeMap<BodyId, ChainedSheetMetalPart>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&scf.target_body)
        .ok_or(FeatureError::MissingBody(scf.target_body))?;
    let mut chained = if let Some(existing) = chained_sheets.get(&scf.target_body) {
        existing.clone()
    } else if let Some(sm) = sheet_models.get(&scf.target_body) {
        if !sm.hems.is_empty() || !sm.jogs.is_empty() || sm.part.flanges.len() > 1 {
            return Err(FeatureError::InvalidParameter(format!(
                "sheet_chained_flange {fid} requires a single-edge sheet base/flange on body {}",
                scf.target_body
            )));
        }
        let attach_edge = sm
            .part
            .flanges
            .first()
            .and_then(|f| {
                FlangeEdge::from_segment(
                    f.edge_start,
                    f.edge_end,
                    sm.part.base_width_mm,
                    sm.part.base_depth_mm,
                )
            })
            .unwrap_or(FlangeEdge::Right);
        let (base_length_mm, width_mm) = match attach_edge {
            FlangeEdge::Front | FlangeEdge::Back => (sm.part.base_depth_mm, sm.part.base_width_mm),
            FlangeEdge::Left | FlangeEdge::Right => (sm.part.base_width_mm, sm.part.base_depth_mm),
        };
        let chained_flanges = sm
            .part
            .flanges
            .first()
            .map(|f| {
                vec![ChainedFlangeSpec {
                    id: f.id,
                    parent_flange_id: 0,
                    length_mm: f.length_mm,
                    angle_rad: f.angle_rad,
                    inner_radius_mm: f.inner_radius_mm,
                    direction: f.direction,
                    relief: f.relief,
                }]
            })
            .unwrap_or_default();
        ChainedSheetMetalPart {
            name: sm.part.name.clone(),
            thickness_mm: sm.part.thickness_mm,
            base_length_mm,
            width_mm,
            attach_edge,
            allowance: sm.part.allowance.clone(),
            chained_flanges,
        }
    } else {
        return Err(FeatureError::InvalidParameter(format!(
            "sheet_chained_flange {fid} targets body {} which is not a sheet-metal body",
            scf.target_body
        )));
    };

    let parent_flange_id = if scf.parent_flange_id == 0 {
        chained.chained_flanges.last().map_or(0, |f| f.id)
    } else {
        scf.parent_flange_id
    };
    chained.chained_flanges.push(ChainedFlangeSpec {
        id: scf.flange_id,
        parent_flange_id,
        length_mm: scf.length_mm,
        angle_rad: scf.angle_rad,
        inner_radius_mm: scf.inner_radius_mm,
        direction: scf.direction,
        relief: scf.relief,
    });

    let (solid, mut hist) = build_chained_sheet_metal_solid(&chained, origin)?;
    enrich_step_history(
        Some((&base.solid, &base.history)),
        None,
        &solid,
        origin,
        HistoryRoleKind::SheetMetal,
        &mut hist,
    )?;
    let mut next_chain = base.history.clone();
    next_chain.push(hist.clone());
    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: scf.target_body,
            name: None,
            role: None,
            solid,
            history: next_chain,
        }],
        emitted_histories: vec![hist],
        updated_chained_sheet: Some((scf.target_body, chained)),
        ..EvalOutput::empty(fid)
    })
}

fn sample_sketch_polyline_2d(
    sketch_name: &str,
    ctx: &WaveEvalCtx<'_>,
) -> Result<Vec<[f64; 2]>, FeatureError> {
    let mut pts = Vec::new();
    let push_pt = |pts: &mut Vec<[f64; 2]>, p: [f64; 2]| {
        if pts
            .last()
            .is_none_or(|&prev: &[f64; 2]| (prev[0] - p[0]).hypot(prev[1] - p[1]) > 1e-7)
        {
            pts.push(p);
        }
    };
    if let Some(sk) = ctx.sketches.get(sketch_name) {
        for seg in sk.segments.values() {
            if seg.is_construction {
                continue;
            }
            for pseg in sketch_kind_to_profile_segments(&seg.kind)? {
                let (d0, d1) = pseg.domain();
                let steps = match pseg {
                    ProfileSegment2d::Line { .. } => 1,
                    _ => 8,
                };
                for k in 0..=steps {
                    let t = d0 + (d1 - d0) * (k as f64 / steps as f64);
                    push_pt(&mut pts, pseg.eval(t)?);
                }
            }
        }
    } else if ctx.sketch_registry.contains_key(sketch_name) {
        let prof = resolve_profile(
            &ProfileSource::Sketch {
                name: sketch_name.to_string(),
                region_index: 0,
            },
            ctx.sketch_registry,
            ctx.sketches,
            ctx.datums,
        )?;
        for pseg in &prof.outer.segments {
            let (d0, d1) = pseg.domain();
            let steps = match pseg {
                ProfileSegment2d::Line { .. } => 1,
                _ => 8,
            };
            for k in 0..=steps {
                let t = d0 + (d1 - d0) * (k as f64 / steps as f64);
                push_pt(&mut pts, pseg.eval(t)?);
            }
        }
    } else {
        return Err(FeatureError::MissingSketch(sketch_name.to_string()));
    }
    if pts.len() < 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "contour flange sketch `{sketch_name}` produced fewer than 2 points"
        )));
    }
    Ok(pts)
}

fn rebuild_sheet_metal_body(
    fid: FeatureId,
    target_body: BodyId,
    base: &LiveBodySlot,
    model: SheetMetalModel,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let (solid, mut hist) = build_sheet_metal_model_solid(&model, origin)?;
    enrich_step_history(
        Some((&base.solid, &base.history)),
        None,
        &solid,
        origin,
        HistoryRoleKind::SheetMetal,
        &mut hist,
    )?;
    let mut next_chain = base.history.clone();
    next_chain.push(hist.clone());
    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: target_body,
            name: None,
            role: None,
            solid,
            history: next_chain,
        }],
        emitted_histories: vec![hist],
        updated_sheet_model: Some((target_body, model)),
        ..EvalOutput::empty(fid)
    })
}

pub(super) fn eval_loft_surface_feature(
    fid: FeatureId,
    ls: &LoftSurfaceSpec,
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let mut resolved_sections = ls.sections.clone();
    for sk_name in &ls.section_sketches {
        resolved_sections.push(sample_sketch_curve_3d(sk_name, ctx)?);
    }
    for (bid, sel) in &ls.section_edges {
        resolved_sections.push(sample_edge_selector_3d(fid, *bid, sel, ctx.slots)?);
    }
    let mut resolved_guides = ls.guides.clone();
    for sk_name in &ls.guide_sketches {
        resolved_guides.push(sample_sketch_curve_3d(sk_name, ctx)?);
    }
    for (bid, sel) in &ls.guide_edges {
        resolved_guides.push(sample_edge_selector_3d(fid, *bid, sel, ctx.slots)?);
    }
    let resolved = LoftSurfaceSpec {
        sections: resolved_sections,
        guides: resolved_guides,
        ..ls.clone()
    };
    let (solid, hist) = kernel_loft_surface(&resolved, origin)?;
    Ok(eval_primitive_output(
        fid,
        ls.body,
        BodyRole::Surface,
        solid,
        hist,
    ))
}

pub(super) fn eval_sweep_surface_feature(
    fid: FeatureId,
    ss: &SweepSurfaceSpec,
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let profile_points = if let Some(ref sk_name) = ss.profile_sketch {
        sample_sketch_curve_3d(sk_name, ctx)?
    } else if let Some((bid, ref sel)) = ss.profile_edge {
        sample_edge_selector_3d(fid, bid, sel, ctx.slots)?
    } else {
        ss.profile_points.clone()
    };
    let rail_points = if let Some(ref sk_name) = ss.rail_sketch {
        sample_sketch_curve_3d(sk_name, ctx)?
    } else if let Some((bid, ref sel)) = ss.rail_edge {
        sample_edge_selector_3d(fid, bid, sel, ctx.slots)?
    } else {
        ss.rail_points.clone()
    };
    let rail2_points = if let Some(ref sk_name) = ss.rail2_sketch {
        Some(sample_sketch_curve_3d(sk_name, ctx)?)
    } else if let Some((bid, ref sel)) = ss.rail2_edge {
        Some(sample_edge_selector_3d(fid, bid, sel, ctx.slots)?)
    } else {
        ss.rail2_points.clone()
    };
    let resolved = SweepSurfaceSpec {
        profile_points,
        rail_points,
        rail2_points,
        ..ss.clone()
    };
    let (solid, hist) = kernel_sweep_surface(&resolved, origin)?;
    Ok(eval_primitive_output(
        fid,
        ss.body,
        BodyRole::Surface,
        solid,
        hist,
    ))
}

pub(super) fn eval_boundary_surface_feature(
    fid: FeatureId,
    bs: &BoundarySurfaceSpec,
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let target = ctx.slots.get(&bs.body).map(|slot| &slot.solid);
    let mut boundary_curves = bs.boundary_curves.clone();
    for sk_name in &bs.boundary_sketches {
        boundary_curves.push(sample_sketch_curve_3d(sk_name, ctx)?);
    }
    for (bid, sel) in &bs.boundary_edges {
        boundary_curves.push(sample_edge_selector_3d(fid, *bid, sel, ctx.slots)?);
    }
    let resolved = BoundarySurfaceSpec {
        boundary_curves,
        ..bs.clone()
    };
    let (solid, hist) = kernel_boundary_surface(target, &resolved, origin)?;
    Ok(eval_primitive_output(
        fid,
        bs.body,
        BodyRole::Surface,
        solid,
        hist,
    ))
}

pub(super) fn eval_surface_trim_feature(
    fid: FeatureId,
    st: &SurfaceTrimSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    if st.target_body == st.tool_body {
        return Err(FeatureError::InvalidParameter(format!(
            "surface_trim feature {fid} cannot use identical target and tool body {}",
            st.target_body
        )));
    }
    let target = slots
        .get(&st.target_body)
        .ok_or(FeatureError::MissingBody(st.target_body))?;
    let tool = slots
        .get(&st.tool_body)
        .ok_or(FeatureError::MissingBody(st.tool_body))?;
    let (out_solid, hist) = kernel_surface_trim(&target.solid, &tool.solid, st, origin)?;
    let mut next_chain = target.history.clone();
    next_chain.push(hist.clone());
    let removed = if st.consume_tool {
        vec![st.tool_body]
    } else {
        Vec::new()
    };
    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: st.target_body,
            name: None,
            role: Some(BodyRole::Surface),
            solid: out_solid,
            history: next_chain,
        }],
        removed_bodies: removed,
        emitted_histories: vec![hist],
        ..EvalOutput::empty(fid)
    })
}

pub(super) fn eval_surface_extend_feature(
    fid: FeatureId,
    se: &SurfaceExtendSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&se.body)
        .ok_or(FeatureError::MissingBody(se.body))?;
    let face_id = match &se.face {
        Some(sel) => resolve_face_selector(&base.solid, &base.history, sel, fid)?,
        None => *base.solid.face_ids().first().ok_or_else(|| {
            FeatureError::NonManifold(format!("surface_extend {fid} target body has no faces"))
        })?,
    };
    let (out_solid, hist) = kernel_surface_extend(&base.solid, face_id, se, origin)?;
    let mut next_chain = base.history.clone();
    next_chain.push(hist.clone());
    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: se.body,
            name: None,
            role: Some(BodyRole::Surface),
            solid: out_solid,
            history: next_chain,
        }],
        emitted_histories: vec![hist],
        ..EvalOutput::empty(fid)
    })
}

pub(super) fn eval_surface_knit_feature(
    fid: FeatureId,
    sk: &SurfaceKnitSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    if sk.source_bodies.is_empty() {
        return Err(FeatureError::InvalidParameter(format!(
            "surface_knit feature {fid} requires at least one source body"
        )));
    }
    let mut seen = BTreeSet::new();
    let mut ordered = Vec::with_capacity(sk.source_bodies.len());
    for &bid in &sk.source_bodies {
        if seen.insert(bid) {
            ordered.push(bid);
        }
    }
    let mut sources = Vec::with_capacity(ordered.len());
    for &bid in &ordered {
        let slot = slots.get(&bid).ok_or(FeatureError::MissingBody(bid))?;
        sources.push(&slot.solid);
    }
    let (out_solid, is_closed, hist) = kernel_surface_knit(&sources, sk, origin)?;
    let role = if is_closed {
        BodyRole::Solid
    } else {
        BodyRole::Surface
    };
    let removed = if sk.consume_sources {
        ordered.into_iter().filter(|&bid| bid != sk.body).collect()
    } else {
        Vec::new()
    };
    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: sk.body,
            name: None,
            role: Some(role),
            solid: out_solid,
            history: vec![hist.clone()],
        }],
        removed_bodies: removed,
        emitted_histories: vec![hist],
        ..EvalOutput::empty(fid)
    })
}

pub(super) fn eval_thicken_feature(
    fid: FeatureId,
    th: &ThickenSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&th.body)
        .ok_or(FeatureError::MissingBody(th.body))?;
    let (out_solid, hist) = kernel_thicken(&base.solid, th, origin)?;
    let mut next_chain = base.history.clone();
    next_chain.push(hist.clone());
    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: th.body,
            name: None,
            role: Some(BodyRole::Solid),
            solid: out_solid,
            history: next_chain,
        }],
        emitted_histories: vec![hist],
        ..EvalOutput::empty(fid)
    })
}
