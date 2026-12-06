//! Non-destructive direct-edit delta nodes (`MoveFace`, `OffsetFace`, `DeleteFace`) with PTN tracking.

use cadr::brep::{
    BooleanOp, BrepError, EvolutionHistory, ExtrudeConfig, LocalRole, OriginFeature, Profile2d,
    SurfaceKind,
};
use calibr_model::{EntityAnchor, FeatureId};
use serde::{Deserialize, Serialize};

use crate::error::FeatureError;
use crate::kernel::{
    HistoryRoleKind, KernelSolid, enrich_step_history, kernel_boolean, kernel_extrude,
    kernel_extrude_cylinder_or_ring, retarget_direct_edit_history, shift_profile_along_normal,
};

const MIN_EDIT_MAG_MM: f64 = 1e-6;

/// Non-destructive direct-edit delta operation layered on top of a parametric solid body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DirectEditOp {
    /// Translate a resolved planar face along the face normal component of `delta_mm`.
    MoveFace {
        /// Persistent topological anchor resolving strictly to a planar face.
        target: EntityAnchor,
        /// Desired 3D translation vector in millimeters; projected onto the face outward normal.
        delta_mm: [f64; 3],
    },
    /// Offset a resolved planar face along its outward unit normal by `distance_mm`.
    OffsetFace {
        /// Persistent topological anchor resolving strictly to a planar face.
        target: EntityAnchor,
        /// Signed normal offset distance in millimeters (`> 0` grows outward, `< 0` shrinks inward).
        distance_mm: f64,
    },
    /// Remove an isolated boss cap or pocket floor face and heal the surrounding solid boundary.
    DeleteFace {
        /// Persistent topological anchor resolving strictly to the face to remove and heal.
        target: EntityAnchor,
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
                other => Err(FeatureError::UnsupportedFeature(format!(
                    "OffsetFace on {other:?} face {face_id:?} is unsupported"
                ))),
            }
        }
        DirectEditOp::MoveFace { target, delta_mm } => {
            if !delta_mm[0].is_finite() || !delta_mm[1].is_finite() || !delta_mm[2].is_finite() {
                return Err(FeatureError::InvalidParameter(
                    "MoveFace delta_mm contains non-finite coordinate".to_string(),
                ));
            }
            let face_id = body.resolve_face_anchor(history_chain, target, feature)?;
            let (profile, out_normal) = body.planar_face_profile(face_id)?;
            let signed_dist = delta_mm[0] * out_normal[0]
                + delta_mm[1] * out_normal[1]
                + delta_mm[2] * out_normal[2];
            if !signed_dist.is_finite() || signed_dist.abs() <= MIN_EDIT_MAG_MM {
                return Err(FeatureError::InvalidParameter(format!(
                    "MoveFace delta {delta_mm:?} has negligible component along face normal {out_normal:?}"
                )));
            }
            apply_signed_face_offset(body, history_chain, face_id, &profile, signed_dist, origin)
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
            if let Some((out_solid, mut hist)) = body.delete_blend_face_and_heal(face_id, origin)? {
                enrich_step_history(
                    Some((body, history_chain)),
                    None,
                    &out_solid,
                    origin,
                    HistoryRoleKind::DirectEdit,
                    &mut hist,
                )?;
                out_solid.validate()?;
                return Ok((out_solid, hist));
            }
            Err(FeatureError::UnsupportedFeature(format!(
                "cannot heal surrounding geometry after deleting face {face_id:?}"
            )))
        }
    }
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
    face_id: cadr::brep::FaceId,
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
    enrich_step_history(
        Some((body, history_chain)),
        None,
        &out_solid,
        origin,
        HistoryRoleKind::DirectEdit,
        &mut bool_hist,
    )?;
    out_solid.validate()?;
    Ok((out_solid, bool_hist))
}

fn apply_delete_face_heal(
    body: &KernelSolid,
    history_chain: &[EvolutionHistory],
    face_id: cadr::brep::FaceId,
    profile: &Profile2d,
    signed_offset: f64,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let (delta_solid, _, op, _) = build_signed_delta_solid(profile, signed_offset, origin)?;
    let (out_solid, mut bool_hist) = match kernel_boolean(body, &delta_solid, op) {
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

    enrich_step_history(
        Some((body, history_chain)),
        None,
        &out_solid,
        origin,
        HistoryRoleKind::DirectEdit,
        &mut bool_hist,
    )?;
    out_solid.validate()?;
    Ok((out_solid, bool_hist))
}

fn apply_cylindrical_face_offset(
    body: &KernelSolid,
    history_chain: &[EvolutionHistory],
    face_id: cadr::brep::FaceId,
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
    enrich_step_history(
        Some((body, history_chain)),
        None,
        &out_solid,
        origin,
        HistoryRoleKind::DirectEdit,
        &mut bool_hist,
    )?;
    out_solid.validate()?;
    Ok((out_solid, bool_hist))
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
}
