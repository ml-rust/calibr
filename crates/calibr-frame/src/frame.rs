//! 3D structural frame / weldment solid generator, end treatments, and deterministic cut-list BOM.

use std::collections::BTreeMap;

use cadr::brep::{
    BooleanOp, BrepError, BrepModel, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d,
    SolidId, TopologyReport, boolean_solids, extrude_profile,
};
use serde::{Deserialize, Serialize};

use crate::error::FrameError;
use crate::profiles::{STEEL_DENSITY_KG_M3, SteelProfileSpec, build_profile_2d, lookup_profile};

const MIN_SEGMENT_LEN_MM: f64 = 1.0e-3;
const MAX_MITER_DEG: f64 = 75.0;

/// End cut treatment applied to the start or end of a [`FrameMemberSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum EndTreatment {
    /// Square cut perpendicular to the member centerline.
    Square,
    /// Miter cut tilted by `angle_deg` (degrees, `-75.0..=75.0`) about the member's local `v` axis.
    Miter(f64),
    /// Coped cut subtracting the overlapping volume of another frame member.
    Cope {
        /// Identifier of the target member against which this end is coped.
        target_member_id: u64,
    },
    /// Arbitrary plane trim removing material on the `+normal` side of the plane through `point`.
    TrimToPlane {
        /// Point lying on the trim plane in world mm.
        point: [f64; 3],
        /// Outward normal pointing toward the removed half-space.
        normal: [f64; 3],
    },
}

/// Parametric specification of a single 3D structural frame member.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameMemberSpec {
    /// Unique stable member identifier.
    pub id: u64,
    /// 3D wireframe start point `[x, y, z]` in millimeters.
    pub start: [f64; 3],
    /// 3D wireframe end point `[x, y, z]` in millimeters.
    pub end: [f64; 3],
    /// Standard structural profile designation (e.g. `"IPE200"`, `"RHS80x50x4"`).
    pub profile_code: String,
    /// Roll rotation angle of the cross-section about the member centerline in degrees.
    pub roll_angle_deg: f64,
    /// Cut treatment at `start`.
    pub start_treatment: EndTreatment,
    /// Cut treatment at `end`.
    pub end_treatment: EndTreatment,
}

impl FrameMemberSpec {
    /// Creates a square-cut member with zero roll angle.
    pub fn square(
        id: u64,
        start: [f64; 3],
        end: [f64; 3],
        profile_code: impl Into<String>,
    ) -> Self {
        Self {
            id,
            start,
            end,
            profile_code: profile_code.into(),
            roll_angle_deg: 0.0,
            start_treatment: EndTreatment::Square,
            end_treatment: EndTreatment::Square,
        }
    }
}

/// Built 3D B-Rep solid and verified engineering metrics for a single frame member.
#[derive(Debug, Clone)]
pub struct BuiltFrameMember {
    /// Stable member identifier.
    pub id: u64,
    /// Standard profile designation code.
    pub profile_code: String,
    /// Analytical Euclidean distance between `start` and `end` in millimeters.
    pub nominal_length_mm: f64,
    /// Exact required bar cut length along the member axis in millimeters.
    pub cut_length_mm: f64,
    /// Start miter angle in degrees (`0.0` for square/cope/non-miter trims).
    pub start_miter_deg: f64,
    /// End miter angle in degrees (`0.0` for square/cope/non-miter trims).
    pub end_miter_deg: f64,
    /// Solid volume in mm^3 from B-Rep topology/divergence evaluation.
    pub volume_mm3: f64,
    /// Solid mass in kilograms (`volume_mm3 * 1e-9 * density_kg_m3`).
    pub mass_kg: f64,
    /// Standalone watertight B-Rep model containing `solid_id`.
    pub model: BrepModel,
    /// Solid identifier inside `model`.
    pub solid_id: SolidId,
    /// Verified manifold and Euler-Poincare topology report.
    pub topology: TopologyReport,
}

/// Complete built structural frame assembly keyed deterministically by member ID.
#[derive(Debug, Clone)]
pub struct FrameAssembly {
    /// Built members ordered by stable member ID.
    pub members: BTreeMap<u64, BuiltFrameMember>,
    /// Material density in kg/m^3 used to compute member masses.
    pub density_kg_m3: f64,
}

impl FrameAssembly {
    /// Total steel mass across all members in kilograms.
    pub fn total_mass_kg(&self) -> f64 {
        self.members.values().map(|m| m.mass_kg).sum()
    }

    /// Generates a deterministic fabrication cut-list BOM for this assembly.
    pub fn generate_cut_list(&self) -> CutListBom {
        generate_cut_list(self)
    }
}

/// Single fabrication line item in a [`CutListBom`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CutListItem {
    /// Frame member identifier.
    pub member_id: u64,
    /// Standard profile designation code.
    pub profile_code: String,
    /// Exact saw cut length along the member axis in millimeters.
    pub cut_length_mm: f64,
    /// Start miter angle in degrees.
    pub start_miter_deg: f64,
    /// End miter angle in degrees.
    pub end_miter_deg: f64,
    /// Member mass in kilograms.
    pub mass_kg: f64,
}

/// Aggregated stock requirement per structural steel profile designation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileBarTotal {
    /// Number of cut members using this profile.
    pub count: usize,
    /// Sum of cut lengths for this profile in millimeters.
    pub total_bar_length_mm: f64,
    /// Sum of member masses for this profile in kilograms.
    pub total_mass_kg: f64,
}

/// Deterministic structural fabrication cut-list bill of materials.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CutListBom {
    /// Ordered per-member cut items sorted deterministically by `(profile_code, member_id)`.
    pub items: Vec<CutListItem>,
    /// Per-profile aggregated bar length and mass totals.
    pub profile_totals: BTreeMap<String, ProfileBarTotal>,
    /// Grand total bar length across all profiles in millimeters.
    pub total_bar_length_mm: f64,
    /// Grand total steel mass across all profiles in kilograms.
    pub total_mass_kg: f64,
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn is_finite3(a: [f64; 3]) -> bool {
    a[0].is_finite() && a[1].is_finite() && a[2].is_finite()
}

fn orthonormal_basis_from_normal(w: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ref_up = if w[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u_raw = cross3(ref_up, w);
    let u_len = norm3(u_raw);
    let u = scale3(u_raw, 1.0 / u_len);
    let v = cross3(w, u);
    (u, v)
}

struct MemberFrame {
    len: f64,
    u: [f64; 3],
    v: [f64; 3],
    w: [f64; 3],
}

fn member_frame(
    start: [f64; 3],
    end: [f64; 3],
    roll_angle_deg: f64,
    member_id: u64,
) -> Result<MemberFrame, FrameError> {
    if !is_finite3(start) || !is_finite3(end) {
        return Err(FrameError::DegenerateSegment {
            member_id,
            reason: "non-finite segment endpoints".to_string(),
        });
    }
    if !roll_angle_deg.is_finite() {
        return Err(FrameError::InvalidAngle {
            member_id,
            reason: format!("roll_angle_deg must be finite, got {roll_angle_deg}"),
        });
    }
    let delta = sub3(end, start);
    let len = norm3(delta);
    if !len.is_finite() || len < MIN_SEGMENT_LEN_MM {
        return Err(FrameError::DegenerateSegment {
            member_id,
            reason: format!("segment length {len} mm is below minimum {MIN_SEGMENT_LEN_MM} mm"),
        });
    }
    let w = scale3(delta, 1.0 / len);
    let (u0, v0) = orthonormal_basis_from_normal(w);
    let (s, c) = roll_angle_deg.to_radians().sin_cos();
    let u = add3(scale3(u0, c), scale3(v0, s));
    let v = add3(scale3(u0, -s), scale3(v0, c));
    Ok(MemberFrame { len, u, v, w })
}

fn validate_miter_angle(member_id: u64, angle_deg: f64) -> Result<f64, FrameError> {
    if !angle_deg.is_finite() || angle_deg.abs() > MAX_MITER_DEG {
        return Err(FrameError::InvalidAngle {
            member_id,
            reason: format!(
                "miter angle must be finite within [-{MAX_MITER_DEG}, {MAX_MITER_DEG}] deg, got {angle_deg}"
            ),
        });
    }
    Ok(angle_deg)
}

fn single_solid_id(model: &BrepModel) -> Result<SolidId, FrameError> {
    model.solids.iter().next().map(|(id, _)| id).ok_or_else(|| {
        FrameError::Brep(BrepError::DegenerateTopology(
            "Boolean operation produced empty solid set".to_string(),
        ))
    })
}

fn trim_solid_by_halfspace(
    model: &BrepModel,
    solid_id: SolidId,
    plane_point: [f64; 3],
    remove_normal: [f64; 3],
    extent_mm: f64,
    origin: OriginFeature,
) -> Result<(BrepModel, SolidId), FrameError> {
    let n_len = norm3(remove_normal);
    let n = scale3(remove_normal, 1.0 / n_len);
    let (u, v) = orthonormal_basis_from_normal(n);
    let half = extent_mm;
    let rect =
        ProfileLoop2d::polygon(&[[-half, -half], [half, -half], [half, half], [-half, half]])?;
    let profile = Profile2d::new(plane_point, u, v, rect, Vec::new())?;
    let mut cutter = BrepModel::new();
    let (cutter_solid, _) = extrude_profile(
        &mut cutter,
        &profile,
        ExtrudeConfig::new(extent_mm, false, origin),
    )?;
    let (trimmed, _) = boolean_solids(
        model,
        solid_id,
        &cutter,
        cutter_solid,
        BooleanOp::Difference,
    )?;
    let out_id = single_solid_id(&trimmed)?;
    Ok((trimmed, out_id))
}

fn axial_extent_mm(model: &BrepModel, axis_origin: [f64; 3], w_axis: [f64; 3]) -> f64 {
    let mut min_z = f64::INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    for (_, v) in model.vertices.iter() {
        let z = dot3(sub3(v.point, axis_origin), w_axis);
        if z < min_z {
            min_z = z;
        }
        if z > max_z {
            max_z = z;
        }
    }
    if min_z.is_finite() && max_z.is_finite() && max_z > min_z {
        max_z - min_z
    } else {
        0.0
    }
}

fn miter_margin_mm(profile: &SteelProfileSpec, treatment: EndTreatment) -> Result<f64, FrameError> {
    match treatment {
        EndTreatment::Miter(deg) if deg.abs() > 1.0e-9 => {
            let rad = deg.abs().to_radians();
            Ok(profile.max_extent_mm() * rad.tan() + 10.0)
        }
        _ => Ok(0.0),
    }
}

fn treatment_miter_deg(treatment: EndTreatment) -> f64 {
    match treatment {
        EndTreatment::Miter(deg) => deg,
        _ => 0.0,
    }
}

struct PendingCope {
    member_id: u64,
    target_id: u64,
    axis_origin: [f64; 3],
    w_axis: [f64; 3],
}

/// Builds watertight 3D B-Rep solids for every member in `specs` using [`STEEL_DENSITY_KG_M3`].
pub fn build_frame_assembly(specs: &[FrameMemberSpec]) -> Result<FrameAssembly, FrameError> {
    build_frame_assembly_with_density(specs, STEEL_DENSITY_KG_M3)
}

/// Builds watertight 3D B-Rep solids for every member in `specs` using a custom `density_kg_m3`.
pub fn build_frame_assembly_with_density(
    specs: &[FrameMemberSpec],
    density_kg_m3: f64,
) -> Result<FrameAssembly, FrameError> {
    if !density_kg_m3.is_finite() || density_kg_m3 <= 0.0 {
        return Err(FrameError::InvalidDensity(density_kg_m3));
    }

    let mut members: BTreeMap<u64, BuiltFrameMember> = BTreeMap::new();
    let mut pending_copes: Vec<PendingCope> = Vec::new();

    for spec in specs {
        if members.contains_key(&spec.id) {
            return Err(FrameError::DuplicateMemberId(spec.id));
        }

        let profile_spec = lookup_profile(&spec.profile_code)?;
        let MemberFrame {
            len: nominal_len,
            u: u_axis,
            v: v_axis,
            w: w_axis,
        } = member_frame(spec.start, spec.end, spec.roll_angle_deg, spec.id)?;

        if let EndTreatment::Miter(deg) = spec.start_treatment {
            validate_miter_angle(spec.id, deg)?;
        }
        if let EndTreatment::Miter(deg) = spec.end_treatment {
            validate_miter_angle(spec.id, deg)?;
        }

        let pad_start = miter_margin_mm(&profile_spec, spec.start_treatment)?;
        let pad_end = miter_margin_mm(&profile_spec, spec.end_treatment)?;
        let extrude_origin = sub3(spec.start, scale3(w_axis, pad_start));
        let extrude_len = nominal_len + pad_start + pad_end;

        let profile = build_profile_2d(&profile_spec, extrude_origin, u_axis, v_axis)?;
        let mut model = BrepModel::new();
        let (mut solid_id, _) = extrude_profile(
            &mut model,
            &profile,
            ExtrudeConfig::new(extrude_len, false, OriginFeature::new(spec.id, 0)),
        )?;

        let trim_extent = (extrude_len + 4.0 * profile_spec.max_extent_mm()).max(200.0);

        // Apply start plane cut if Miter or TrimToPlane.
        match spec.start_treatment {
            EndTreatment::Miter(deg) if deg.abs() > 1.0e-9 => {
                let rad = deg.to_radians();
                let (s, c) = rad.sin_cos();
                // Outward normal pointing into the removed (-w) half-space, tilted about v_axis.
                let remove_normal = add3(scale3(w_axis, -c), scale3(u_axis, s));
                let (m, sid) = trim_solid_by_halfspace(
                    &model,
                    solid_id,
                    spec.start,
                    remove_normal,
                    trim_extent,
                    OriginFeature::new(spec.id, 1),
                )?;
                model = m;
                solid_id = sid;
            }
            EndTreatment::TrimToPlane { point, normal } => {
                if !is_finite3(point) || !is_finite3(normal) || norm3(normal) <= 1.0e-12 {
                    return Err(FrameError::InvalidTrimPlane {
                        member_id: spec.id,
                        reason: "start trim plane point/normal is invalid".to_string(),
                    });
                }
                let (m, sid) = trim_solid_by_halfspace(
                    &model,
                    solid_id,
                    point,
                    normal,
                    trim_extent,
                    OriginFeature::new(spec.id, 1),
                )?;
                model = m;
                solid_id = sid;
            }
            EndTreatment::Cope { target_member_id } => {
                if target_member_id == spec.id {
                    return Err(FrameError::InvalidCopeTarget {
                        member_id: spec.id,
                        target_id: target_member_id,
                    });
                }
                pending_copes.push(PendingCope {
                    member_id: spec.id,
                    target_id: target_member_id,
                    axis_origin: spec.start,
                    w_axis,
                });
            }
            EndTreatment::Square | EndTreatment::Miter(_) => {}
        }

        // Apply end plane cut if Miter or TrimToPlane.
        match spec.end_treatment {
            EndTreatment::Miter(deg) if deg.abs() > 1.0e-9 => {
                let rad = deg.to_radians();
                let (s, c) = rad.sin_cos();
                // Outward normal pointing into the removed (+w) half-space, tilted about v_axis.
                let remove_normal = add3(scale3(w_axis, c), scale3(u_axis, s));
                let (m, sid) = trim_solid_by_halfspace(
                    &model,
                    solid_id,
                    spec.end,
                    remove_normal,
                    trim_extent,
                    OriginFeature::new(spec.id, 2),
                )?;
                model = m;
                solid_id = sid;
            }
            EndTreatment::TrimToPlane { point, normal } => {
                if !is_finite3(point) || !is_finite3(normal) || norm3(normal) <= 1.0e-12 {
                    return Err(FrameError::InvalidTrimPlane {
                        member_id: spec.id,
                        reason: "end trim plane point/normal is invalid".to_string(),
                    });
                }
                let (m, sid) = trim_solid_by_halfspace(
                    &model,
                    solid_id,
                    point,
                    normal,
                    trim_extent,
                    OriginFeature::new(spec.id, 2),
                )?;
                model = m;
                solid_id = sid;
            }
            EndTreatment::Cope { target_member_id } => {
                if target_member_id == spec.id {
                    return Err(FrameError::InvalidCopeTarget {
                        member_id: spec.id,
                        target_id: target_member_id,
                    });
                }
                pending_copes.push(PendingCope {
                    member_id: spec.id,
                    target_id: target_member_id,
                    axis_origin: spec.start,
                    w_axis,
                });
            }
            EndTreatment::Square | EndTreatment::Miter(_) => {}
        }

        let topology = model.check_manifold_and_euler(solid_id)?;
        let volume_mm3 = topology.volume;
        let mass_kg = volume_mm3 * 1.0e-9 * density_kg_m3;
        let cut_length_mm = axial_extent_mm(&model, spec.start, w_axis);

        members.insert(
            spec.id,
            BuiltFrameMember {
                id: spec.id,
                profile_code: profile_spec.code,
                nominal_length_mm: nominal_len,
                cut_length_mm,
                start_miter_deg: treatment_miter_deg(spec.start_treatment),
                end_miter_deg: treatment_miter_deg(spec.end_treatment),
                volume_mm3,
                mass_kg,
                model,
                solid_id,
                topology,
            },
        );
    }

    // Second pass: resolve cope Boolean differences against target member solids.
    for cope in pending_copes {
        let Some(target) = members.get(&cope.target_id) else {
            return Err(FrameError::InvalidCopeTarget {
                member_id: cope.member_id,
                target_id: cope.target_id,
            });
        };
        let target_model = target.model.clone();
        let target_solid = target.solid_id;

        if let Some(member) = members.get_mut(&cope.member_id) {
            let (coped_model, _) = boolean_solids(
                &member.model,
                member.solid_id,
                &target_model,
                target_solid,
                BooleanOp::Difference,
            )?;
            let coped_solid = single_solid_id(&coped_model)?;
            let topology = coped_model.check_manifold_and_euler(coped_solid)?;
            let volume_mm3 = topology.volume;
            let mass_kg = volume_mm3 * 1.0e-9 * density_kg_m3;
            let cut_length_mm = axial_extent_mm(&coped_model, cope.axis_origin, cope.w_axis);

            member.model = coped_model;
            member.solid_id = coped_solid;
            member.topology = topology;
            member.volume_mm3 = volume_mm3;
            member.mass_kg = mass_kg;
            member.cut_length_mm = cut_length_mm;
        }
    }

    Ok(FrameAssembly {
        members,
        density_kg_m3,
    })
}

/// Generates a deterministic [`CutListBom`] from a built [`FrameAssembly`].
pub fn generate_cut_list(assembly: &FrameAssembly) -> CutListBom {
    let mut items: Vec<CutListItem> = assembly
        .members
        .values()
        .map(|m| CutListItem {
            member_id: m.id,
            profile_code: m.profile_code.clone(),
            cut_length_mm: m.cut_length_mm,
            start_miter_deg: m.start_miter_deg,
            end_miter_deg: m.end_miter_deg,
            mass_kg: m.mass_kg,
        })
        .collect();

    items.sort_by(|a, b| {
        a.profile_code
            .cmp(&b.profile_code)
            .then_with(|| a.member_id.cmp(&b.member_id))
    });

    let mut profile_totals: BTreeMap<String, ProfileBarTotal> = BTreeMap::new();
    let mut total_bar_length_mm = 0.0_f64;
    let mut total_mass_kg = 0.0_f64;

    for item in &items {
        total_bar_length_mm += item.cut_length_mm;
        total_mass_kg += item.mass_kg;
        let entry = profile_totals
            .entry(item.profile_code.clone())
            .or_insert(ProfileBarTotal {
                count: 0,
                total_bar_length_mm: 0.0,
                total_mass_kg: 0.0,
            });
        entry.count += 1;
        entry.total_bar_length_mm += item.cut_length_mm;
        entry.total_mass_kg += item.mass_kg;
    }

    CutListBom {
        items,
        profile_totals,
        total_bar_length_mm,
        total_mass_kg,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiles::standard_profile_catalog;

    #[test]
    fn all_catalog_profiles_match_2d_area_and_extrude_watertight() -> Result<(), FrameError> {
        let catalog = standard_profile_catalog();
        assert!(catalog.len() >= 40, "expected >= 40 standard profiles");

        for spec in catalog.values() {
            let prof = build_profile_2d(spec, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])?;
            let outer_area = prof.outer.signed_area()?;
            let hole_area: f64 = prof
                .holes
                .iter()
                .map(|h| h.signed_area())
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .sum();
            let net_area = outer_area + hole_area;
            let rel_err = (net_area - spec.properties.area_mm2).abs() / spec.properties.area_mm2;
            assert!(
                rel_err < 1.0e-9,
                "profile {} area mismatch: 2d={net_area}, prop={}",
                spec.code,
                spec.properties.area_mm2
            );

            let mut model = BrepModel::new();
            let (solid, _) = extrude_profile(
                &mut model,
                &prof,
                ExtrudeConfig::new(500.0, false, OriginFeature::new(1, 0)),
            )?;
            let topo = model.check_manifold_and_euler(solid)?;
            let expected_vol = spec.properties.area_mm2 * 500.0;
            let vol_err = (topo.volume - expected_vol).abs() / expected_vol;
            assert!(
                vol_err < 1.0e-6,
                "profile {} extruded volume error {vol_err:.3e}",
                spec.code
            );
        }
        Ok(())
    }

    #[test]
    fn miter_and_cope_and_trim_end_treatments_are_watertight() -> Result<(), FrameError> {
        let specs = vec![
            // Main horizontal beam.
            FrameMemberSpec::square(1, [0.0, 0.0, 0.0], [2000.0, 0.0, 0.0], "IPE200"),
            // Mitered diagonal brace (45 deg at start, -45 deg at end).
            FrameMemberSpec {
                id: 2,
                start: [0.0, 500.0, 0.0],
                end: [1000.0, 500.0, 0.0],
                profile_code: "RHS80x50x4".to_string(),
                roll_angle_deg: 0.0,
                start_treatment: EndTreatment::Miter(45.0),
                end_treatment: EndTreatment::Miter(-45.0),
            },
            // Coped vertical column intersecting beam 1 at start.
            FrameMemberSpec {
                id: 3,
                start: [1000.0, 0.0, -50.0],
                end: [1000.0, 0.0, 1200.0],
                profile_code: "UPN100".to_string(),
                roll_angle_deg: 0.0,
                start_treatment: EndTreatment::Cope {
                    target_member_id: 1,
                },
                end_treatment: EndTreatment::TrimToPlane {
                    point: [1000.0, 0.0, 1100.0],
                    normal: [0.0, 0.0, 1.0],
                },
            },
        ];

        let asm = build_frame_assembly(&specs)?;
        assert_eq!(asm.members.len(), 3);
        for m in asm.members.values() {
            assert!(m.topology.volume > 0.0);
            assert!(m.cut_length_mm > 0.0);
        }

        // Mitered RHS80x50x4 (width=50 along u) at +-45 deg has outer length = 1000 + 2 * 25 * tan(45) = 1050 mm.
        let m2 = &asm.members[&2];
        assert!(
            (m2.cut_length_mm - 1050.0).abs() < 0.1,
            "mitered cut length expected 1050.0, got {}",
            m2.cut_length_mm
        );
        // Symmetric +-45 deg miter preserves exact volume = A * 1000.
        let rhs_spec = lookup_profile("RHS80x50x4")?;
        let expected_vol = rhs_spec.properties.area_mm2 * 1000.0;
        let rel_vol_err = (m2.volume_mm3 - expected_vol).abs() / expected_vol;
        assert!(
            rel_vol_err < 1.0e-6,
            "mitered volume mismatch: rel_err={rel_vol_err:.3e}"
        );

        // Trimmed member 3 ends at z=1100 mm instead of z=1200 mm.
        let m3 = &asm.members[&3];
        assert!(m3.cut_length_mm < 1160.0);
        Ok(())
    }

    #[test]
    fn twenty_member_3d_steel_truss_portal_frame_analytical_cut_list_and_mass()
    -> Result<(), FrameError> {
        // 3D two-bay steel portal frame with roof truss and cross-bracing: exactly 20 members
        // spanning IPE, HEA, UPN, L, RHS, and CHS structural profiles.
        // Nodes:
        //   Ground (z=0):     A0=(0,0,0), B0=(6000,0,0), C0=(0,4000,0), D0=(6000,4000,0)
        //   Eave (z=3500):    A1=(0,0,3500), B1=(6000,0,3500), C1=(0,4000,3500), D1=(6000,4000,3500)
        //   Mid-eave:         M1=(3000,0,3500), M2=(3000,4000,3500)
        //   Ridge (z=5000):   R1=(3000,0,5000), R2=(3000,4000,5000)
        let a0 = [0.0, 0.0, 0.0];
        let b0 = [6000.0, 0.0, 0.0];
        let c0 = [0.0, 4000.0, 0.0];
        let d0 = [6000.0, 4000.0, 0.0];
        let a1 = [0.0, 0.0, 3500.0];
        let b1 = [6000.0, 0.0, 3500.0];
        let c1 = [0.0, 4000.0, 3500.0];
        let d1 = [6000.0, 4000.0, 3500.0];
        let m1 = [3000.0, 0.0, 3500.0];
        let m2 = [3000.0, 4000.0, 3500.0];
        let r1 = [3000.0, 0.0, 5000.0];
        let r2 = [3000.0, 4000.0, 5000.0];

        let specs = vec![
            // 4 corner columns (HEA160)
            FrameMemberSpec::square(1, a0, a1, "HEA160"),
            FrameMemberSpec::square(2, b0, b1, "HEA160"),
            FrameMemberSpec::square(3, c0, c1, "HEA160"),
            FrameMemberSpec::square(4, d0, d1, "HEA160"),
            // 4 bottom chords of roof trusses (IPE200)
            FrameMemberSpec::square(5, a1, m1, "IPE200"),
            FrameMemberSpec::square(6, m1, b1, "IPE200"),
            FrameMemberSpec::square(7, c1, m2, "IPE200"),
            FrameMemberSpec::square(8, m2, d1, "IPE200"),
            // 4 rafters (IPE180)
            FrameMemberSpec::square(9, a1, r1, "IPE180"),
            FrameMemberSpec::square(10, b1, r1, "IPE180"),
            FrameMemberSpec::square(11, c1, r2, "IPE180"),
            FrameMemberSpec::square(12, d1, r2, "IPE180"),
            // 2 king posts (RHS80x50x4)
            FrameMemberSpec::square(13, m1, r1, "RHS80x50x4"),
            FrameMemberSpec::square(14, m2, r2, "RHS80x50x4"),
            // 3 longitudinal eaves & ridge purlins (UPN140)
            FrameMemberSpec::square(15, a1, c1, "UPN140"),
            FrameMemberSpec::square(16, b1, d1, "UPN140"),
            FrameMemberSpec::square(17, r1, r2, "UPN140"),
            // 1 tie beam between mid-eave nodes (CHS76.1x3.2)
            FrameMemberSpec::square(18, m1, m2, "CHS76.1x3.2"),
            // 2 portal wall wind braces (L60x60x6)
            FrameMemberSpec::square(19, a0, c1, "L60x60x6"),
            FrameMemberSpec::square(20, b0, d1, "L60x60x6"),
        ];
        assert_eq!(specs.len(), 20);

        let asm = build_frame_assembly(&specs)?;
        assert_eq!(asm.members.len(), 20);

        let bom = asm.generate_cut_list();
        assert_eq!(bom.items.len(), 20);

        // Verify analytical Euclidean segment lengths (< 0.1 mm) and exact total steel mass (< 1e-4 rel err).
        let mut expected_total_len_mm = 0.0_f64;
        let mut expected_total_mass_kg = 0.0_f64;

        for spec in &specs {
            let dx = spec.end[0] - spec.start[0];
            let dy = spec.end[1] - spec.start[1];
            let dz = spec.end[2] - spec.start[2];
            let exact_len_mm = (dx * dx + dy * dy + dz * dz).sqrt();
            let prof = lookup_profile(&spec.profile_code)?;
            let exact_mass_kg = prof.properties.mass_per_m_kg * (exact_len_mm * 1.0e-3);

            expected_total_len_mm += exact_len_mm;
            expected_total_mass_kg += exact_mass_kg;

            let built = &asm.members[&spec.id];
            // Watertight manifold solid check already ran in build_frame_assembly; re-verify positive volume & genus.
            assert!(built.topology.volume > 0.0);
            assert!(
                (built.cut_length_mm - exact_len_mm).abs() < 0.1,
                "member {} cut length diff = {:.6} mm",
                spec.id,
                (built.cut_length_mm - exact_len_mm).abs()
            );
            let m_rel = (built.mass_kg - exact_mass_kg).abs() / exact_mass_kg;
            assert!(
                m_rel < 1.0e-4,
                "member {} mass rel err = {:.3e}",
                spec.id,
                m_rel
            );
        }

        assert!((bom.total_bar_length_mm - expected_total_len_mm).abs() < 0.1);
        let total_mass_rel_err =
            (bom.total_mass_kg - expected_total_mass_kg).abs() / expected_total_mass_kg;
        assert!(
            total_mass_rel_err < 1.0e-4,
            "total steel mass rel err = {total_mass_rel_err:.3e}"
        );
        assert_eq!(bom.profile_totals.len(), 7);
        Ok(())
    }
}
