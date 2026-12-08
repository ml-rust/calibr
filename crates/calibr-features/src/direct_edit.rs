//! Non-destructive direct-edit delta nodes (`MoveFace`, `OffsetFace`, `DeleteFace`, `DraftFace`,
//! `ReplaceFace`, `KnifeImprint`) with PTN tracking.

use cadr::brep::{
    BooleanOp, BrepError, BrepModel, EvolutionHistory, ExtrudeConfig, FaceId, LocalRole,
    OriginFeature, Profile2d, SolidId, Surface, SurfaceKind, imprint_segment_on_face, move_faces,
    replace_face,
};
use calibr_model::{EntityAnchor, FeatureId};
use serde::{Deserialize, Serialize};

use crate::error::FeatureError;
use crate::kernel::{
    HistoryRoleKind, KernelSolid, enrich_step_history, kernel_boolean, kernel_draft,
    kernel_extrude, kernel_extrude_cylinder_or_ring, kernel_offset_curved_face,
    retarget_direct_edit_history, shift_profile_along_normal,
};
use crate::spec::DraftSpec;

const MIN_EDIT_MAG_MM: f64 = 1e-6;
const DIRECT_EDIT_TOL_MM: f64 = 1e-6;

/// Non-destructive direct-edit delta operation layered on top of a parametric solid body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DirectEditOp {
    /// Translate a resolved face by `delta_mm` (supporting both normal and tangential moves).
    MoveFace {
        /// Persistent topological anchor resolving strictly to the face to move.
        target: EntityAnchor,
        /// Desired 3D translation vector in millimeters.
        delta_mm: [f64; 3],
    },
    /// Offset a resolved face (`Plane`, `Cylinder`, `Sphere`, `Cone`, `Torus`, or `Nurbs`)
    /// along its outward unit normal by `distance_mm`.
    OffsetFace {
        /// Persistent topological anchor resolving strictly to the face to offset.
        target: EntityAnchor,
        /// Signed normal offset distance in millimeters (`> 0` grows outward, `< 0` shrinks inward).
        distance_mm: f64,
    },
    /// Remove an isolated boss cap or pocket floor face and heal the surrounding solid boundary.
    DeleteFace {
        /// Persistent topological anchor resolving strictly to the face to remove and heal.
        target: EntityAnchor,
    },
    /// Taper a resolved planar face around a neutral plane along `pull_direction` by `angle_deg`.
    DraftFace {
        /// Persistent topological anchor resolving strictly to a planar face.
        face_ref: EntityAnchor,
        /// Mold pull direction vector.
        pull_direction: [f64; 3],
        /// Point lying on the stationary neutral plane in millimeters.
        neutral_plane_origin: [f64; 3],
        /// Draft angle in degrees (`> 0` tapers inward along `pull_direction`).
        angle_deg: f64,
    },
    /// Replace a resolved face's supporting surface with a plane defined by
    /// `plane_origin_mm` and `plane_normal`, re-solving incident vertices and edges.
    ReplaceFace {
        /// Persistent topological anchor resolving strictly to the face to replace.
        target: EntityAnchor,
        /// Point lying on the replacement plane in millimeters.
        plane_origin_mm: [f64; 3],
        /// Outward normal vector of the replacement plane (normalized before use).
        plane_normal: [f64; 3],
    },
    /// Split a resolved planar face along the 3D line segment from `start_mm` to `end_mm`.
    KnifeImprint {
        /// Persistent topological anchor resolving strictly to a planar face.
        target: EntityAnchor,
        /// First 3D endpoint of the imprint line segment in millimeters.
        start_mm: [f64; 3],
        /// Second 3D endpoint of the imprint line segment in millimeters.
        end_mm: [f64; 3],
    },
}

/// Applies `op` non-destructively to `body`, resolving all PTN anchors against `history_chain`.
///
/// Never falls back silently when an anchor fails to resolve or geometry is unhealable.
pub fn apply_direct_edit(
    body: &KernelSolid,
    history_chain: &[EvolutionHistory],
    op: &DirectEditOp,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let feature = FeatureId(origin.feature_id);
    match op {
        DirectEditOp::OffsetFace {
            target,
            distance_mm,
        } => {
            if !distance_mm.is_finite() || distance_mm.abs() <= MIN_EDIT_MAG_MM {
                return Err(FeatureError::InvalidParameter(format!(
                    "OffsetFace distance_mm must be finite and non-zero, got {distance_mm}"
                )));
            }
            let face_id = body.resolve_face_anchor(history_chain, target, feature)?;
            match body.face_surface_kind(face_id)? {
                SurfaceKind::Plane => {
                    let (profile, _) = body.planar_face_profile(face_id)?;
                    apply_signed_face_offset(
                        body,
                        history_chain,
                        face_id,
                        &profile,
                        *distance_mm,
                        origin,
                    )
                }
                SurfaceKind::Cylinder => apply_cylindrical_face_offset(
                    body,
                    history_chain,
                    face_id,
                    *distance_mm,
                    origin,
                ),
                SurfaceKind::Sphere
                | SurfaceKind::Cone
                | SurfaceKind::Torus
                | SurfaceKind::Nurbs => {
                    kernel_offset_curved_face(body, history_chain, face_id, *distance_mm, origin)
                }
            }
        }
        DirectEditOp::MoveFace { target, delta_mm } => {
            apply_move_face(body, history_chain, target, *delta_mm, origin)
        }
        DirectEditOp::DeleteFace { target } => {
            let face_id = body.resolve_face_anchor(history_chain, target, feature)?;
            if let Some((profile, signed_offset)) = body.find_healable_face_offset(face_id)? {
                return apply_delete_face_heal(
                    body,
                    history_chain,
                    face_id,
                    &profile,
                    signed_offset,
                    origin,
                );
            }
            if let Some((out_solid, hist)) = body.delete_blend_face_and_heal(face_id, origin)? {
                return enrich_and_validate_direct_edit(
                    body,
                    history_chain,
                    out_solid,
                    hist,
                    origin,
                );
            }
            Err(FeatureError::UnsupportedFeature(format!(
                "cannot heal surrounding geometry after deleting face {face_id:?}"
            )))
        }
        DirectEditOp::DraftFace {
            face_ref,
            pull_direction,
            neutral_plane_origin,
            angle_deg,
        } => apply_draft_face(
            body,
            history_chain,
            face_ref,
            *pull_direction,
            *neutral_plane_origin,
            *angle_deg,
            origin,
        ),
        DirectEditOp::ReplaceFace {
            target,
            plane_origin_mm,
            plane_normal,
        } => apply_replace_face(
            body,
            history_chain,
            target,
            *plane_origin_mm,
            *plane_normal,
            origin,
        ),
        DirectEditOp::KnifeImprint {
            target,
            start_mm,
            end_mm,
        } => apply_knife_imprint(body, history_chain, target, *start_mm, *end_mm, origin),
    }
}

#[inline]
fn is_finite_vec3(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn vec3_norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn apply_move_face(
    body: &KernelSolid,
    history_chain: &[EvolutionHistory],
    target: &EntityAnchor,
    delta_mm: [f64; 3],
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if !is_finite_vec3(delta_mm) {
        return Err(FeatureError::InvalidParameter(
            "MoveFace delta_mm contains non-finite coordinate".to_string(),
        ));
    }
    let delta_norm = vec3_norm(delta_mm);
    if !delta_norm.is_finite() || delta_norm <= MIN_EDIT_MAG_MM {
        return Err(FeatureError::InvalidParameter(format!(
            "MoveFace delta_mm must have norm > {MIN_EDIT_MAG_MM}, got {delta_mm:?}"
        )));
    }
    let face_id = body.resolve_face_anchor(history_chain, target, FeatureId(origin.feature_id))?;
    let mut model = body.model.clone();
    match move_faces(
        &mut model,
        body.solid,
        &[face_id],
        delta_mm,
        DIRECT_EDIT_TOL_MM,
    ) {
        Ok((new_solid, hist)) => {
            finalize_direct_edit_solid(body, history_chain, model, new_solid, hist, origin)
        }
        Err(move_err) => {
            if let Ok((profile, out_normal)) = body.planar_face_profile(face_id) {
                let signed_dist = delta_mm[0] * out_normal[0]
                    + delta_mm[1] * out_normal[1]
                    + delta_mm[2] * out_normal[2];
                if signed_dist.is_finite() && signed_dist.abs() > MIN_EDIT_MAG_MM {
                    return apply_signed_face_offset(
                        body,
                        history_chain,
                        face_id,
                        &profile,
                        signed_dist,
                        origin,
                    );
                }
            }
            Err(FeatureError::Kernel(move_err))
        }
    }
}

fn apply_draft_face(
    body: &KernelSolid,
    history_chain: &[EvolutionHistory],
    face_ref: &EntityAnchor,
    pull_direction: [f64; 3],
    neutral_plane_origin: [f64; 3],
    angle_deg: f64,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let face_id =
        body.resolve_face_anchor(history_chain, face_ref, FeatureId(origin.feature_id))?;
    let draft_spec = DraftSpec {
        body: calibr_model::BodyId(0),
        pull_direction,
        neutral_plane_origin_mm: neutral_plane_origin,
        neutral_face: None,
        angle_deg,
        faces: Vec::new(),
    };
    let (out_solid, hist) = kernel_draft(
        body,
        &draft_spec,
        neutral_plane_origin,
        pull_direction,
        &[face_id],
        origin,
    )?;
    enrich_and_validate_direct_edit(body, history_chain, out_solid, hist, origin)
}

fn apply_replace_face(
    body: &KernelSolid,
    history_chain: &[EvolutionHistory],
    target: &EntityAnchor,
    plane_origin_mm: [f64; 3],
    plane_normal: [f64; 3],
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if !is_finite_vec3(plane_origin_mm) {
        return Err(FeatureError::InvalidParameter(
            "ReplaceFace plane_origin_mm contains non-finite coordinate".to_string(),
        ));
    }
    if !is_finite_vec3(plane_normal) {
        return Err(FeatureError::InvalidParameter(
            "ReplaceFace plane_normal contains non-finite coordinate".to_string(),
        ));
    }
    let norm = vec3_norm(plane_normal);
    if !norm.is_finite() || norm <= MIN_EDIT_MAG_MM {
        return Err(FeatureError::InvalidParameter(format!(
            "ReplaceFace plane_normal must be non-zero, got {plane_normal:?}"
        )));
    }
    let unit_normal = [
        plane_normal[0] / norm,
        plane_normal[1] / norm,
        plane_normal[2] / norm,
    ];
    let face_id = body.resolve_face_anchor(history_chain, target, FeatureId(origin.feature_id))?;
    let face_sense = body
        .model
        .faces
        .get(face_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?
        .sense;
    let surf_normal = if face_sense {
        unit_normal
    } else {
        [-unit_normal[0], -unit_normal[1], -unit_normal[2]]
    };
    let target_surface = Surface::plane(plane_origin_mm, surf_normal)?;
    let mut model = body.model.clone();
    let (new_solid, hist) = replace_face(
        &mut model,
        body.solid,
        face_id,
        target_surface,
        DIRECT_EDIT_TOL_MM,
    )?;
    finalize_direct_edit_solid(body, history_chain, model, new_solid, hist, origin)
}

fn apply_knife_imprint(
    body: &KernelSolid,
    history_chain: &[EvolutionHistory],
    target: &EntityAnchor,
    start_mm: [f64; 3],
    end_mm: [f64; 3],
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if !is_finite_vec3(start_mm) || !is_finite_vec3(end_mm) {
        return Err(FeatureError::InvalidParameter(
            "KnifeImprint endpoints contain non-finite coordinates".to_string(),
        ));
    }
    let seg_len = vec3_norm([
        end_mm[0] - start_mm[0],
        end_mm[1] - start_mm[1],
        end_mm[2] - start_mm[2],
    ]);
    if !seg_len.is_finite() || seg_len <= MIN_EDIT_MAG_MM {
        return Err(FeatureError::InvalidParameter(format!(
            "KnifeImprint segment length must exceed {MIN_EDIT_MAG_MM}, got {seg_len}"
        )));
    }
    let face_id = body.resolve_face_anchor(history_chain, target, FeatureId(origin.feature_id))?;
    let mut model = body.model.clone();
    let (new_solid, _split_faces, hist) = imprint_segment_on_face(
        &mut model,
        body.solid,
        face_id,
        start_mm,
        end_mm,
        DIRECT_EDIT_TOL_MM,
    )?;
    finalize_direct_edit_solid(body, history_chain, model, new_solid, hist, origin)
}

fn enrich_and_validate_direct_edit(
    body: &KernelSolid,
    history_chain: &[EvolutionHistory],
    out_solid: KernelSolid,
    mut hist: EvolutionHistory,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    enrich_step_history(
        Some((body, history_chain)),
        None,
        &out_solid,
        origin,
        HistoryRoleKind::DirectEdit,
        &mut hist,
    )?;
    out_solid.validate()?;
    Ok((out_solid, hist))
}

fn finalize_direct_edit_solid(
    body: &KernelSolid,
    history_chain: &[EvolutionHistory],
    model: BrepModel,
    new_solid: SolidId,
    hist: EvolutionHistory,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let out_solid = KernelSolid::new(model, new_solid)?;
    enrich_and_validate_direct_edit(body, history_chain, out_solid, hist, origin)
}

fn build_signed_delta_solid(
    profile: &Profile2d,
    signed_dist: f64,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory, BooleanOp, LocalRole), FeatureError> {
    let abs_dist = signed_dist.abs();
    let (delta_profile, op, cap_role) = if signed_dist > 0.0 {
        (
            profile.clone(),
            BooleanOp::Union,
            LocalRole::CapEnd { index: 0 },
        )
    } else {
        (
            shift_profile_along_normal(profile, signed_dist)?,
            BooleanOp::Difference,
            LocalRole::CapStart { index: 0 },
        )
    };
    let (delta_solid, delta_hist) =
        kernel_extrude(&delta_profile, ExtrudeConfig::new(abs_dist, false, origin))?;
    Ok((delta_solid, delta_hist, op, cap_role))
}

fn apply_signed_face_offset(
    body: &KernelSolid,
    history_chain: &[EvolutionHistory],
    face_id: FaceId,
    profile: &Profile2d,
    signed_dist: f64,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let (delta_solid, delta_hist, op, cap_role) =
        build_signed_delta_solid(profile, signed_dist, origin)?;
    let delta_cap_fid = delta_solid
        .find_face_by_origin_role(&delta_hist, origin, cap_role)
        .ok_or_else(|| {
            FeatureError::Kernel(BrepError::DegenerateTopology(
                "missing cap face on direct-edit extrusion delta".to_string(),
            ))
        })?;

    let (out_solid, mut bool_hist) = kernel_boolean(body, &delta_solid, op)?;
    retarget_direct_edit_history(&mut bool_hist, &out_solid, face_id, delta_cap_fid);
    enrich_and_validate_direct_edit(body, history_chain, out_solid, bool_hist, origin)
}

fn apply_delete_face_heal(
    body: &KernelSolid,
    history_chain: &[EvolutionHistory],
    face_id: FaceId,
    profile: &Profile2d,
    signed_offset: f64,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let (delta_solid, _, op, _) = build_signed_delta_solid(profile, signed_offset, origin)?;
    let (out_solid, bool_hist) = match kernel_boolean(body, &delta_solid, op) {
        Ok(res) => res,
        Err(FeatureError::NonManifold(_) | FeatureError::Kernel(_)) => {
            return Err(FeatureError::UnsupportedFeature(format!(
                "deleting face {face_id:?} cannot heal without leaving empty or open topology"
            )));
        }
        Err(other) => return Err(other),
    };

    let props = out_solid.mass_properties(1.0)?;
    if !props.volume.is_finite() || props.volume <= 1e-9 {
        return Err(FeatureError::UnsupportedFeature(format!(
            "deleting face {face_id:?} produced non-positive solid volume {}",
            props.volume
        )));
    }

    enrich_and_validate_direct_edit(body, history_chain, out_solid, bool_hist, origin)
}

fn apply_cylindrical_face_offset(
    body: &KernelSolid,
    history_chain: &[EvolutionHistory],
    face_id: FaceId,
    delta_radius: f64,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let cyl_info = body.face_cylinder_info(face_id)?;
    let cyl_origin = cyl_info.origin;
    let axis = cyl_info.axis;
    let radius = cyl_info.radius;
    let is_exterior_boss = cyl_info.is_exterior_boss;
    let s_min = cyl_info.s_min;
    let s_max = cyl_info.s_max;
    let new_radius = radius + delta_radius;
    if !new_radius.is_finite() || new_radius <= MIN_EDIT_MAG_MM {
        return Err(FeatureError::InvalidParameter(format!(
            "cylindrical OffsetFace produces non-positive radius {new_radius} (from {radius} + {delta_radius})"
        )));
    }

    let (delta_solid, delta_hist, bool_op, target_side_role) = if is_exterior_boss {
        if delta_radius > 0.0 {
            let (cyl, hist) = kernel_extrude_cylinder_or_ring(
                cyl_origin, axis, s_min, s_max, new_radius, None, origin,
            )?;
            (cyl, hist, BooleanOp::Union, LocalRole::Side { index: 0 })
        } else {
            let outer_trim = radius + 0.5 * (radius - new_radius).max(0.5);
            let (ring, hist) = kernel_extrude_cylinder_or_ring(
                cyl_origin,
                axis,
                s_min,
                s_max,
                outer_trim,
                Some(new_radius),
                origin,
            )?;
            (
                ring,
                hist,
                BooleanOp::Difference,
                LocalRole::Side { index: 1 },
            )
        }
    } else if delta_radius > 0.0 {
        // Enlarging an interior bore from `radius` to `new_radius`: subtract cylinder of `new_radius`.
        // Pad open axial ends slightly so the cutting cylinder caps never graze coplanar planar faces.
        let pad = 0.5 * (s_max - s_min).clamp(0.1, 2.0);
        let (cyl, hist) = kernel_extrude_cylinder_or_ring(
            cyl_origin,
            axis,
            s_min - pad,
            s_max + pad,
            new_radius,
            None,
            origin,
        )?;
        (
            cyl,
            hist,
            BooleanOp::Difference,
            LocalRole::Side { index: 0 },
        )
    } else {
        // Shrinking an interior bore from `radius` to `new_radius`: union annular sleeve `[new_radius, radius]`.
        let (ring, hist) = kernel_extrude_cylinder_or_ring(
            cyl_origin,
            axis,
            s_min,
            s_max,
            radius,
            Some(new_radius),
            origin,
        )?;
        (ring, hist, BooleanOp::Union, LocalRole::Side { index: 1 })
    };

    let delta_cyl_fid = delta_solid
        .find_face_by_origin_role(&delta_hist, origin, target_side_role)
        .or_else(|| {
            delta_solid
                .face_ids()
                .into_iter()
                .find(|&fid| delta_solid.face_surface_kind(fid).ok() == Some(SurfaceKind::Cylinder))
        })
        .ok_or_else(|| {
            FeatureError::Kernel(BrepError::DegenerateTopology(
                "missing cylindrical face on direct-edit radial delta".to_string(),
            ))
        })?;

    let (out_solid, mut bool_hist) = kernel_boolean(body, &delta_solid, bool_op)?;
    retarget_direct_edit_history(&mut bool_hist, &out_solid, face_id, delta_cyl_fid);
    enrich_and_validate_direct_edit(body, history_chain, out_solid, bool_hist, origin)
}

#[cfg(test)]
mod tests {
    use cadr::brep::{EntityKind, PersistentRef, ProfileLoop2d};
    use calibr_model::{PtnResolution, PtnResolver};

    use super::*;

    fn make_box_solid(
        origin: OriginFeature,
        min_xy: [f64; 2],
        max_xy: [f64; 2],
        z_base: f64,
        height: f64,
    ) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
        let outer = ProfileLoop2d::polygon(&[
            [min_xy[0], min_xy[1]],
            [max_xy[0], min_xy[1]],
            [max_xy[0], max_xy[1]],
            [min_xy[0], max_xy[1]],
        ])?;
        let prof = Profile2d::new(
            [0.0, 0.0, z_base],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            outer,
            Vec::new(),
        )?;
        kernel_extrude(&prof, ExtrudeConfig::new(height, false, origin))
    }

    #[test]
    fn offset_face_and_move_face_preserve_ptn_and_exact_volumes()
    -> Result<(), Box<dyn std::error::Error>> {
        let orig1 = OriginFeature::new(1, 0);
        let (box_solid, hist1) = make_box_solid(orig1, [0.0, 0.0], [10.0, 5.0], 0.0, 4.0)?;
        let cap_ref = PersistentRef::root(orig1, EntityKind::Face, LocalRole::CapEnd { index: 0 });
        let anchor = EntityAnchor::from_persistent_ref(cap_ref);

        let (off_solid, hist2) = apply_direct_edit(
            &box_solid,
            std::slice::from_ref(&hist1),
            &DirectEditOp::OffsetFace {
                target: anchor.clone(),
                distance_mm: 3.0,
            },
            OriginFeature::new(2, 0),
        )?;
        assert!((off_solid.mass_properties(1.0)?.volume - 10.0 * 5.0 * 7.0).abs() < 1e-6);

        let chain2 = [hist1.clone(), hist2.clone()];
        let moved_res =
            PtnResolver::new().resolve_face_anchor_in_model(&off_solid.model, &chain2, &anchor)?;
        assert!(moved_res.is_resolved());

        let (moved_solid, hist3) = apply_direct_edit(
            &off_solid,
            &chain2,
            &DirectEditOp::MoveFace {
                target: anchor.clone(),
                delta_mm: [0.0, 0.0, -2.0],
            },
            OriginFeature::new(3, 0),
        )?;
        assert!((moved_solid.mass_properties(1.0)?.volume - 10.0 * 5.0 * 5.0).abs() < 1e-6);

        let chain3 = [hist1, hist2, hist3];
        let final_res = PtnResolver::new().resolve_face_anchor_in_model(
            &moved_solid.model,
            &chain3,
            &anchor,
        )?;
        let (final_fid, _, _) = final_res.into_result()?;
        let (_, n) = moved_solid.face_plane_info(final_fid)?;
        assert!((n[2] - 1.0).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn delete_face_heals_isolated_boss_and_rejects_unhealable_cube_face()
    -> Result<(), Box<dyn std::error::Error>> {
        let orig_plate = OriginFeature::new(1, 0);
        let (plate, hist_plate) = make_box_solid(orig_plate, [0.0, 0.0], [20.0, 10.0], 0.0, 4.0)?;

        let orig_boss = OriginFeature::new(2, 0);
        let (boss, hist_boss) = make_box_solid(orig_boss, [5.0, 2.0], [15.0, 8.0], 4.0, 5.0)?;

        let (combined, mut hist_union) = kernel_boolean(&plate, &boss, BooleanOp::Union)?;
        enrich_step_history(
            Some((&plate, std::slice::from_ref(&hist_plate))),
            Some((&boss, std::slice::from_ref(&hist_boss))),
            &combined,
            OriginFeature::new(3, 0),
            HistoryRoleKind::Boolean,
            &mut hist_union,
        )?;
        let expected_combined = 20.0 * 10.0 * 4.0 + 10.0 * 6.0 * 5.0;
        assert!((combined.mass_properties(1.0)?.volume - expected_combined).abs() < 1e-6);

        let boss_top_ref =
            PersistentRef::root(orig_boss, EntityKind::Face, LocalRole::CapEnd { index: 0 });
        let boss_top_anchor = EntityAnchor::from_persistent_ref(boss_top_ref);

        let chain_before = [hist_plate, hist_union];
        let (healed, hist_del) = apply_direct_edit(
            &combined,
            &chain_before,
            &DirectEditOp::DeleteFace {
                target: boss_top_anchor.clone(),
            },
            OriginFeature::new(4, 0),
        )?;
        assert!((healed.mass_properties(1.0)?.volume - 20.0 * 10.0 * 4.0).abs() < 1e-6);

        // Deleted boss face resolves explicitly to Deleted without silent fallback.
        let chain_after = [chain_before[0].clone(), chain_before[1].clone(), hist_del];
        let after_res = PtnResolver::new().resolve_face_anchor_in_model(
            &healed.model,
            &chain_after,
            &boss_top_anchor,
        )?;
        assert!(matches!(after_res, PtnResolution::Deleted { .. }));

        let err = apply_direct_edit(
            &healed,
            &chain_after,
            &DirectEditOp::OffsetFace {
                target: boss_top_anchor,
                distance_mm: 2.0,
            },
            OriginFeature::new(5, 0),
        );
        assert!(matches!(err, Err(FeatureError::PtnUnresolved { .. })));

        // Deleting a boundary face of a bare cube cannot heal cleanly and returns an explicit error.
        let orig_cube = OriginFeature::new(10, 0);
        let (cube, cube_hist) = make_box_solid(orig_cube, [0.0, 0.0], [5.0, 5.0], 0.0, 5.0)?;
        let cube_top = EntityAnchor::from_persistent_ref(PersistentRef::root(
            orig_cube,
            EntityKind::Face,
            LocalRole::CapEnd { index: 0 },
        ));
        let cube_del = apply_direct_edit(
            &cube,
            &[cube_hist],
            &DirectEditOp::DeleteFace { target: cube_top },
            OriginFeature::new(11, 0),
        );
        assert!(matches!(cube_del, Err(FeatureError::UnsupportedFeature(_))));
        Ok(())
    }

    #[test]
    fn direct_edit_draft_face_and_curved_offset_face() -> Result<(), Box<dyn std::error::Error>> {
        use std::f64::consts::PI;

        use crate::kernel::{kernel_sphere, kernel_torus};
        use crate::spec::{BodyRole, SphereSpec, TorusSpec};

        // 1. DraftFace on a single side face of a [0, 10] x [0, 10] x [0, 10] box.
        let orig_box = OriginFeature::new(1, 0);
        let (box_solid, hist_box) = make_box_solid(orig_box, [0.0, 0.0], [10.0, 10.0], 0.0, 10.0)?;
        let side_ref =
            PersistentRef::root(orig_box, EntityKind::Face, LocalRole::Side { index: 1 });
        let side_anchor = EntityAnchor::from_persistent_ref(side_ref);
        let angle_deg = 10.0_f64;

        let (drafted, hist_draft) = apply_direct_edit(
            &box_solid,
            std::slice::from_ref(&hist_box),
            &DirectEditOp::DraftFace {
                face_ref: side_anchor.clone(),
                pull_direction: [0.0, 0.0, 1.0],
                neutral_plane_origin: [0.0, 0.0, 0.0],
                angle_deg,
            },
            OriginFeature::new(2, 0),
        )?;
        drafted.validate()?;
        // Drafting one side face inward by angle_deg removes a triangular prism of volume
        // 0.5 * (10 * tan(10 deg)) * 10 * 10.
        let expected_draft_vol = 1000.0 - 0.5 * (10.0 * angle_deg.to_radians().tan()) * 10.0 * 10.0;
        let actual_draft_vol = drafted.mass_properties(1.0)?.volume;
        assert!(
            (actual_draft_vol - expected_draft_vol).abs() < 1e-4,
            "expected drafted volume {expected_draft_vol}, got {actual_draft_vol}"
        );
        let chain_draft = [hist_box, hist_draft];
        let resolved_side = PtnResolver::new().resolve_face_anchor_in_model(
            &drafted.model,
            &chain_draft,
            &side_anchor,
        )?;
        assert!(resolved_side.is_resolved());

        // 2. Curved OffsetFace on a Sphere (r = 5 -> r = 7).
        let orig_sph = OriginFeature::new(10, 0);
        let (sph, hist_sph) = kernel_sphere(
            &SphereSpec {
                body: calibr_model::BodyId(1),
                center: [0.0, 0.0, 0.0],
                radius: 5.0,
                role: BodyRole::Solid,
            },
            orig_sph,
        )?;
        let sph_fid = sph.face_ids()[0];
        let sph_pref = hist_sph
            .face_result_ref(sph_fid)
            .ok_or("missing sphere face persistent ref")?;
        let sph_anchor = EntityAnchor::from_persistent_ref(sph_pref);
        let (off_sph, _) = apply_direct_edit(
            &sph,
            std::slice::from_ref(&hist_sph),
            &DirectEditOp::OffsetFace {
                target: sph_anchor.clone(),
                distance_mm: 2.0,
            },
            OriginFeature::new(11, 0),
        )?;
        let expected_sph_vol = (4.0 / 3.0) * PI * 7.0_f64.powi(3);
        let actual_sph_vol = off_sph.mass_properties(1.0)?.volume;
        assert!(
            (actual_sph_vol - expected_sph_vol).abs() < 1e-2,
            "expected sphere volume {expected_sph_vol}, got {actual_sph_vol}"
        );

        // 3. Curved OffsetFace on a Torus (R = 10, r = 2 -> r = 3) and spindle foldback rejection.
        let orig_tor = OriginFeature::new(20, 0);
        let (tor, hist_tor) = kernel_torus(
            &TorusSpec {
                body: calibr_model::BodyId(2),
                center: [0.0, 0.0, 0.0],
                axis: [0.0, 0.0, 1.0],
                major_radius: 10.0,
                minor_radius: 2.0,
                role: BodyRole::Solid,
            },
            orig_tor,
        )?;
        let tor_fid = tor.face_ids()[0];
        let tor_pref = hist_tor
            .face_result_ref(tor_fid)
            .ok_or("missing torus face persistent ref")?;
        let tor_anchor = EntityAnchor::from_persistent_ref(tor_pref);
        let (off_tor, _) = apply_direct_edit(
            &tor,
            std::slice::from_ref(&hist_tor),
            &DirectEditOp::OffsetFace {
                target: tor_anchor.clone(),
                distance_mm: 1.0,
            },
            OriginFeature::new(21, 0),
        )?;
        let expected_tor_vol = 2.0 * PI * PI * 10.0 * 3.0_f64.powi(2);
        let actual_tor_vol = off_tor.mass_properties(1.0)?.volume;
        assert!(
            (actual_tor_vol - expected_tor_vol).abs() < 1e-1,
            "expected torus volume {expected_tor_vol}, got {actual_tor_vol}"
        );

        // Self-intersecting spindle torus offset (r + 9 = 11 >= R = 10) must propagate error.
        let spindle_err = apply_direct_edit(
            &tor,
            std::slice::from_ref(&hist_tor),
            &DirectEditOp::OffsetFace {
                target: tor_anchor,
                distance_mm: 9.0,
            },
            OriginFeature::new(22, 0),
        );
        assert!(matches!(
            spindle_err,
            Err(FeatureError::Kernel(BrepError::SelfIntersectingOffset(_)))
        ));
        Ok(())
    }

    #[test]
    fn tangential_move_face_preserves_exact_volume() -> Result<(), Box<dyn std::error::Error>> {
        let orig1 = OriginFeature::new(1, 0);
        let (box_solid, hist1) = make_box_solid(orig1, [0.0, 0.0], [40.0, 20.0], 0.0, 10.0)?;
        let cap_ref = PersistentRef::root(orig1, EntityKind::Face, LocalRole::CapEnd { index: 0 });
        let anchor = EntityAnchor::from_persistent_ref(cap_ref);

        let (sheared, hist2) = apply_direct_edit(
            &box_solid,
            std::slice::from_ref(&hist1),
            &DirectEditOp::MoveFace {
                target: anchor.clone(),
                delta_mm: [5.0, 0.0, 0.0],
            },
            OriginFeature::new(2, 0),
        )?;
        sheared.validate()?;
        assert_eq!(sheared.topology_counts(), (8, 12, 6));
        let vol = sheared.mass_properties(1.0)?.volume;
        assert!(
            (vol - 8000.0).abs() < 1e-3,
            "expected tangential move volume 8000.0, got {vol}"
        );

        let chain2 = [hist1, hist2];
        let res =
            PtnResolver::new().resolve_face_anchor_in_model(&sheared.model, &chain2, &anchor)?;
        assert!(res.is_resolved());
        Ok(())
    }

    #[test]
    fn replace_face_tilted_plane_exact_trapezoid_volume() -> Result<(), Box<dyn std::error::Error>>
    {
        let orig1 = OriginFeature::new(1, 0);
        let (box_solid, hist1) = make_box_solid(orig1, [0.0, 0.0], [40.0, 20.0], 0.0, 10.0)?;
        let cap_ref = PersistentRef::root(orig1, EntityKind::Face, LocalRole::CapEnd { index: 0 });
        let anchor = EntityAnchor::from_persistent_ref(cap_ref);

        // Plane z(x) = 10 + 0.1 * x => z(0) = 10, z(40) = 14.
        // Exact trapezoidal prism volume = 40 * 20 * (10 + 14) / 2 = 9600.0 mm^3.
        let expected_vol = 40.0 * 20.0 * 0.5 * (10.0 + 14.0);
        let (replaced, hist2) = apply_direct_edit(
            &box_solid,
            std::slice::from_ref(&hist1),
            &DirectEditOp::ReplaceFace {
                target: anchor.clone(),
                plane_origin_mm: [0.0, 0.0, 10.0],
                plane_normal: [-0.1, 0.0, 1.0],
            },
            OriginFeature::new(2, 0),
        )?;
        replaced.validate()?;
        assert_eq!(replaced.topology_counts(), (8, 12, 6));
        let vol = replaced.mass_properties(1.0)?.volume;
        assert!(
            (vol - expected_vol).abs() < 1e-3,
            "expected trapezoid volume {expected_vol}, got {vol}"
        );

        let chain2 = [hist1, hist2];
        let res =
            PtnResolver::new().resolve_face_anchor_in_model(&replaced.model, &chain2, &anchor)?;
        assert!(res.is_resolved());
        Ok(())
    }

    #[test]
    fn knife_imprint_splits_face_into_two_manifold_regions()
    -> Result<(), Box<dyn std::error::Error>> {
        let orig1 = OriginFeature::new(1, 0);
        let (box_solid, hist1) = make_box_solid(orig1, [0.0, 0.0], [40.0, 20.0], 0.0, 10.0)?;
        assert_eq!(box_solid.face_ids().len(), 6);
        let cap_ref = PersistentRef::root(orig1, EntityKind::Face, LocalRole::CapEnd { index: 0 });
        let anchor = EntityAnchor::from_persistent_ref(cap_ref);

        let (imprinted, _hist2) = apply_direct_edit(
            &box_solid,
            std::slice::from_ref(&hist1),
            &DirectEditOp::KnifeImprint {
                target: anchor,
                start_mm: [20.0, 0.0, 10.0],
                end_mm: [20.0, 20.0, 10.0],
            },
            OriginFeature::new(2, 0),
        )?;
        imprinted.validate()?;
        assert_eq!(imprinted.face_ids().len(), 7);
        let vol = imprinted.mass_properties(1.0)?.volume;
        assert!(
            (vol - 8000.0).abs() < 1e-3,
            "expected imprinted box volume 8000.0, got {vol}"
        );
        Ok(())
    }
}
