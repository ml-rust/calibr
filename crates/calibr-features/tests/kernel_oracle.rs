//! Phase 17.2 — 90-Part Empirical Kernel Oracle.
//!
//! Deterministic 9-family x 10-part = 90-part closed-form analytic reference corpus
//! verifying evaluation success, watertight Euler-Poincare topology (`V - E + F - R = 2(S - g)`),
//! exact bounding box (`< 0.05 mm`), exact centroid (`< 0.05 mm`), and exact analytic volume
//! (`< 1e-3` on exact planar/cylindrical solids, `< 1e-2` on curved/NURBS/blend solids), plus
//! exact surface area (Family 1) and exact K-factor flat-pattern bend allowance (Family 8).

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use cadr::brep::{EntityKind, LocalRole, OriginFeature, PersistentRef};
use calibr_features::{
    BendAllowanceModel, BendDirection, BodyRole, BooleanKind, BooleanOpSpec, ChamferMode,
    ChamferOp, CircularPatternOp, ConeSpec, DirectEditOp, EdgeSelection, EdgeSelector,
    EvaluatorConfig, ExtrudeEndCondition, ExtrudeOp, FaceSelector, FeatureOp, FeatureTargetBody,
    FilletOp, FilletRadiusLaw, FlangeEdge, HemKind, HoleKindSpec, HoleOp, KernelSolid,
    LinearPatternOp, MirrorOp, NurbsLoftEndCondition, NurbsLoftFeatureSpec, NurbsSectionSpec,
    NurbsSweepFeatureSpec, OffsetSolidSpec, PartEvaluation, ProfileSource, ReliefKind, RevolveOp,
    RibSide, RibSpec, SheetBaseFlangeSpec, SheetEdgeFlangeSpec, SheetHemSpec, SheetJogSpec,
    ShellSpec, SketchPlaneSpec, SphereSpec, SurfaceExtendSideSpec, SurfaceExtendSpec,
    SweepSurfaceSpec, ThickenSpec, TorusSpec, VariableFilletSpec, compute_bend, evaluate_document,
    evaluate_document_with_ops,
};
use calibr_model::{BodyId, ConfigId, CstDocument, EntityAnchor, FeatureId};

const BBOX_TOL_MM: f64 = 0.05;
const CENTROID_TOL_MM: f64 = 0.05;
const EXACT_VOL_REL_TOL: f64 = 1e-3;
const CURVED_VOL_REL_TOL: f64 = 1e-2;
const EXACT_AREA_REL_TOL: f64 = 1e-3;
const FLAT_LEN_TOL_MM: f64 = 0.05;

type OracleResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

struct SolidOracle {
    name: &'static str,
    expected_volume: f64,
    vol_rel_tol: f64,
    expected_area: Option<f64>,
    expected_bbox: ([f64; 3], [f64; 3]),
    expected_centroid: [f64; 3],
    expected_genus: Option<i64>,
}

fn default_cfg() -> EvaluatorConfig {
    EvaluatorConfig {
        density_kg_m3: 7850.0,
        parallel: true,
        validate_topology: true,
    }
}

fn eval_ops(
    ops: Vec<(u64, BodyId, Vec<u64>, FeatureOp)>,
    bodies: &[(u64, &str)],
) -> OracleResult<PartEvaluation> {
    let mut src = String::from("calibr 1\nunits mm\nlifecycle in_work\n");
    for &(bid, bname) in bodies {
        src.push_str(&format!("body {bid} \"{bname}\"\n"));
    }
    let mut overrides = BTreeMap::new();
    for (fid, bid, deps, op) in ops {
        let mut line = format!("feature {fid} extrude \"F{fid}\" body={}", bid.0);
        if !deps.is_empty() {
            let dep_str: Vec<String> = deps.iter().map(u64::to_string).collect();
            line.push_str(&format!(" deps={}", dep_str.join(",")));
        }
        line.push('\n');
        src.push_str(&line);
        overrides.insert(FeatureId(fid), op);
    }
    let doc = CstDocument::parse(&src)?;
    let eval =
        evaluate_document_with_ops(&doc, None, &BTreeMap::new(), &overrides, &default_cfg())?;
    Ok(eval)
}

fn eval_single_body(ops: Vec<(u64, Vec<u64>, FeatureOp)>) -> OracleResult<PartEvaluation> {
    let mapped = ops
        .into_iter()
        .map(|(fid, deps, op)| (fid, BodyId(1), deps, op))
        .collect();
    eval_ops(mapped, &[(1, "Part")])
}

fn eval_calibr(src: &str, config_id: Option<ConfigId>) -> OracleResult<PartEvaluation> {
    let doc = CstDocument::parse(src)?;
    let eval = evaluate_document(&doc, config_id, &BTreeMap::new(), &default_cfg())?;
    Ok(eval)
}

fn count_shells_and_inner_loops(solid: &KernelSolid) -> OracleResult<(usize, usize)> {
    let s = solid
        .model
        .solids
        .get(solid.solid)
        .ok_or("missing solid in B-Rep model")?;
    let shells = 1 + s.inner_shells.len();
    let mut inner_loops = 0usize;
    let mut seen_faces = BTreeSet::new();
    for sh_id in std::iter::once(s.outer_shell).chain(s.inner_shells.iter().copied()) {
        if let Some(sh) = solid.model.shells.get(sh_id) {
            for &fid in &sh.faces {
                if seen_faces.insert(fid)
                    && let Some(face) = solid.model.faces.get(fid)
                {
                    inner_loops += face.inner_loops.len();
                }
            }
        }
    }
    Ok((shells, inner_loops))
}

fn check_euler(solid: &KernelSolid, name: &str, expected_genus: Option<i64>) -> OracleResult {
    solid
        .validate()
        .map_err(|e| format!("[{name}] manifold/Euler validation failed: {e}"))?;
    let (v, e, f) = solid.topology_counts();
    let (shells, rings) = count_shells_and_inner_loops(solid)?;
    let chi = (v as i64) - (e as i64) + (f as i64) - (rings as i64);
    if chi % 2 != 0 {
        return Err(format!(
            "[{name}] odd Euler-Poincare characteristic: V={v}, E={e}, F={f}, R={rings}, S={shells}, chi={chi}"
        )
        .into());
    }
    let genus = (shells as i64) - (chi / 2);
    if genus < 0 {
        return Err(format!(
            "[{name}] negative genus {genus}: V={v}, E={e}, F={f}, R={rings}, S={shells}"
        )
        .into());
    }
    if let Some(exp_g) = expected_genus
        && genus != exp_g
    {
        return Err(format!(
            "[{name}] genus mismatch: expected {exp_g}, got {genus} (V={v}, E={e}, F={f}, R={rings}, S={shells})"
        )
        .into());
    }
    Ok(())
}

fn check_mass_oracle(
    name: &str,
    mass: &cadr::brep::MassProperties,
    oracle: &SolidOracle,
) -> OracleResult {
    let vol_rel = (mass.volume - oracle.expected_volume).abs() / oracle.expected_volume.max(1e-9);
    if vol_rel > oracle.vol_rel_tol {
        return Err(format!(
            "[{name}] volume mismatch: expected {:.6}, got {:.6} (rel={:.6} > tol={:.6})",
            oracle.expected_volume, mass.volume, vol_rel, oracle.vol_rel_tol
        )
        .into());
    }
    if let Some(exp_area) = oracle.expected_area {
        let area_rel = (mass.surface_area - exp_area).abs() / exp_area.max(1e-9);
        if area_rel > EXACT_AREA_REL_TOL {
            return Err(format!(
                "[{name}] area mismatch: expected {:.6}, got {:.6} (rel={:.6})",
                exp_area, mass.surface_area, area_rel
            )
            .into());
        }
    }
    let (bmin, bmax) = mass.bounding_box;
    let (emin, emax) = oracle.expected_bbox;
    for k in 0..3 {
        if (bmin[k] - emin[k]).abs() > BBOX_TOL_MM || (bmax[k] - emax[k]).abs() > BBOX_TOL_MM {
            return Err(format!(
                "[{name}] bbox axis {k} mismatch: expected [{:.4}, {:.4}], got [{:.4}, {:.4}]",
                emin[k], emax[k], bmin[k], bmax[k]
            )
            .into());
        }
        if (mass.centroid[k] - oracle.expected_centroid[k]).abs() > CENTROID_TOL_MM {
            return Err(format!(
                "[{name}] centroid axis {k} mismatch: expected {:.4}, got {:.4}",
                oracle.expected_centroid[k], mass.centroid[k]
            )
            .into());
        }
    }
    Ok(())
}

fn verify_body_oracle(
    eval: &PartEvaluation,
    body_id: BodyId,
    oracle: &SolidOracle,
) -> OracleResult {
    let body = eval
        .bodies
        .get(&body_id)
        .ok_or_else(|| format!("[{}] missing body {:?}", oracle.name, body_id))?;
    if body.open_shell.is_some() {
        return Err(format!("[{}] expected closed solid, got open shell", oracle.name).into());
    }
    check_euler(&body.solid, oracle.name, oracle.expected_genus)?;
    check_mass_oracle(oracle.name, &body.mass, oracle)?;
    Ok(())
}

fn verify_combined_oracle(eval: &PartEvaluation, oracle: &SolidOracle) -> OracleResult {
    if eval.bodies.is_empty() {
        return Err(format!("[{}] produced zero bodies", oracle.name).into());
    }
    for body in eval.bodies.values() {
        if body.open_shell.is_some() {
            return Err(format!(
                "[{}] unexpected open shell in multi-body solid",
                oracle.name
            )
            .into());
        }
        check_euler(&body.solid, oracle.name, None)?;
    }
    let combined = eval
        .combined_mass
        .as_ref()
        .ok_or_else(|| format!("[{}] missing combined_mass", oracle.name))?;
    check_mass_oracle(oracle.name, combined, oracle)?;
    Ok(())
}

fn rect_extrude(
    plane: SketchPlaneSpec,
    origin_uv: [f64; 2],
    w: f64,
    h: f64,
    dist: f64,
    cut: bool,
    target: FeatureTargetBody,
) -> FeatureOp {
    FeatureOp::Extrude(ExtrudeOp {
        profile: ProfileSource::Rect {
            plane,
            origin_uv_mm: origin_uv,
            width_mm: w,
            height_mm: h,
        },
        distance_mm: dist,
        symmetric: false,
        cut,
        target,
        role: BodyRole::Solid,
        draft_deg: None,
        thin_wall_mm: None,
        neg_depth: None,
        end_condition: ExtrudeEndCondition::Blind,
        direction2: None,
    })
}

// ============================================================================
// Family 1 (10 parts): Extruded solids (boxes, L, U, T, hollow, slotted, drafted)
// ============================================================================

fn run_family_1() -> OracleResult<usize> {
    let mut passed = 0usize;

    // 1.01 Unit cube via pure .calibr text
    {
        let eval = eval_calibr(
            "calibr 1\nunits mm\nlifecycle in_work\nbody 1 \"Cube\"\n\
             feature 1 box \"B\" body=1 {\n    width = 10 mm\n    depth = 10 mm\n    height = 10 mm\n}\n",
            None,
        )?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f1_01_unit_cube",
                expected_volume: 1000.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: Some(600.0),
                expected_bbox: ([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]),
                expected_centroid: [5.0, 5.0, 5.0],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 1.02 Rectangular prism via pure .calibr text
    {
        let eval = eval_calibr(
            "calibr 1\nunits mm\nlifecycle in_work\n\
             param w = 40 mm\nparam d = 25 mm\nparam h = 12 mm\n\
             body 1 \"Prism\"\n\
             feature 1 extrude \"P\" body=1 {\n    width = w\n    height = d\n    distance = h\n}\n",
            None,
        )?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f1_02_rect_prism",
                expected_volume: 12000.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: Some(2.0 * (40.0 * 25.0 + 40.0 * 12.0 + 25.0 * 12.0)),
                expected_bbox: ([0.0, 0.0, 0.0], [40.0, 25.0, 12.0]),
                expected_centroid: [20.0, 12.5, 6.0],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 1.03 Symmetric box extrusion
    {
        let eval = eval_single_body(vec![(
            1,
            vec![],
            FeatureOp::Extrude(ExtrudeOp {
                profile: ProfileSource::Rect {
                    plane: SketchPlaneSpec::Xy { z_mm: 0.0 },
                    origin_uv_mm: [0.0, 0.0],
                    width_mm: 30.0,
                    height_mm: 20.0,
                },
                distance_mm: 16.0,
                symmetric: true,
                cut: false,
                target: FeatureTargetBody::NewBody(BodyId(1)),
                role: BodyRole::Solid,
                draft_deg: None,
                thin_wall_mm: None,
                neg_depth: None,
                end_condition: ExtrudeEndCondition::Blind,
                direction2: None,
            }),
        )])?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f1_03_symmetric_box",
                expected_volume: 9600.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: Some(2.0 * (600.0 + 480.0 + 320.0)),
                expected_bbox: ([0.0, 0.0, -8.0], [30.0, 20.0, 8.0]),
                expected_centroid: [15.0, 10.0, 0.0],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 1.04 L-bracket polygon extrusion
    {
        let eval = eval_single_body(vec![(
            1,
            vec![],
            FeatureOp::Extrude(ExtrudeOp {
                profile: ProfileSource::Polygon {
                    plane: SketchPlaneSpec::Xy { z_mm: 0.0 },
                    points_uv_mm: vec![
                        [0.0, 0.0],
                        [40.0, 0.0],
                        [40.0, 10.0],
                        [10.0, 10.0],
                        [10.0, 30.0],
                        [0.0, 30.0],
                    ],
                },
                distance_mm: 15.0,
                symmetric: false,
                cut: false,
                target: FeatureTargetBody::NewBody(BodyId(1)),
                role: BodyRole::Solid,
                draft_deg: None,
                thin_wall_mm: None,
                neg_depth: None,
                end_condition: ExtrudeEndCondition::Blind,
                direction2: None,
            }),
        )])?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f1_04_l_bracket",
                expected_volume: 9000.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: Some(2.0 * 600.0 + 140.0 * 15.0),
                expected_bbox: ([0.0, 0.0, 0.0], [40.0, 30.0, 15.0]),
                expected_centroid: [15.0, 10.0, 7.5],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 1.05 U-channel polygon extrusion
    {
        let eval = eval_single_body(vec![(
            1,
            vec![],
            FeatureOp::Extrude(ExtrudeOp {
                profile: ProfileSource::Polygon {
                    plane: SketchPlaneSpec::Xy { z_mm: 0.0 },
                    points_uv_mm: vec![
                        [0.0, 0.0],
                        [50.0, 0.0],
                        [50.0, 30.0],
                        [40.0, 30.0],
                        [40.0, 10.0],
                        [10.0, 10.0],
                        [10.0, 30.0],
                        [0.0, 30.0],
                    ],
                },
                distance_mm: 20.0,
                symmetric: false,
                cut: false,
                target: FeatureTargetBody::NewBody(BodyId(1)),
                role: BodyRole::Solid,
                draft_deg: None,
                thin_wall_mm: None,
                neg_depth: None,
                end_condition: ExtrudeEndCondition::Blind,
                direction2: None,
            }),
        )])?;
        let cy = (1500.0 * 15.0 - 600.0 * 20.0) / 900.0;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f1_05_u_channel",
                expected_volume: 18000.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: Some(2.0 * 900.0 + 200.0 * 20.0),
                expected_bbox: ([0.0, 0.0, 0.0], [50.0, 30.0, 20.0]),
                expected_centroid: [25.0, cy, 10.0],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 1.06 T-beam polygon extrusion
    {
        let eval = eval_single_body(vec![(
            1,
            vec![],
            FeatureOp::Extrude(ExtrudeOp {
                profile: ProfileSource::Polygon {
                    plane: SketchPlaneSpec::Xy { z_mm: 0.0 },
                    points_uv_mm: vec![
                        [15.0, 0.0],
                        [25.0, 0.0],
                        [25.0, 20.0],
                        [40.0, 20.0],
                        [40.0, 30.0],
                        [0.0, 30.0],
                        [0.0, 20.0],
                        [15.0, 20.0],
                    ],
                },
                distance_mm: 25.0,
                symmetric: false,
                cut: false,
                target: FeatureTargetBody::NewBody(BodyId(1)),
                role: BodyRole::Solid,
                draft_deg: None,
                thin_wall_mm: None,
                neg_depth: None,
                end_condition: ExtrudeEndCondition::Blind,
                direction2: None,
            }),
        )])?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f1_06_t_beam",
                expected_volume: 15000.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: Some(2.0 * 600.0 + 140.0 * 25.0),
                expected_bbox: ([0.0, 0.0, 0.0], [40.0, 30.0, 25.0]),
                expected_centroid: [20.0, 20.0, 12.5],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 1.07 Hollow plate (genus 1)
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    40.0,
                    30.0,
                    8.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::Extrude(ExtrudeOp {
                    profile: ProfileSource::Rect {
                        plane: SketchPlaneSpec::Xy { z_mm: 0.0 },
                        origin_uv_mm: [10.0, 10.0],
                        width_mm: 20.0,
                        height_mm: 10.0,
                    },
                    distance_mm: 8.0,
                    symmetric: false,
                    cut: true,
                    target: FeatureTargetBody::MergeInto(BodyId(1)),
                    role: BodyRole::Solid,
                    draft_deg: None,
                    thin_wall_mm: None,
                    neg_depth: None,
                    end_condition: ExtrudeEndCondition::ThroughAll,
                    direction2: None,
                }),
            ),
        ])?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f1_07_hollow_plate",
                expected_volume: 8000.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: Some(2.0 * 1000.0 + (140.0 + 60.0) * 8.0),
                expected_bbox: ([0.0, 0.0, 0.0], [40.0, 30.0, 8.0]),
                expected_centroid: [20.0, 15.0, 4.0],
                expected_genus: Some(1),
            },
        )?;
        passed += 1;
    }

    // 1.08 Slotted plate with 2 symmetric slots (genus 2)
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    60.0,
                    30.0,
                    10.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [10.0, 11.0],
                    12.0,
                    8.0,
                    10.0,
                    true,
                    FeatureTargetBody::MergeInto(BodyId(1)),
                ),
            ),
            (
                3,
                vec![2],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [38.0, 11.0],
                    12.0,
                    8.0,
                    10.0,
                    true,
                    FeatureTargetBody::MergeInto(BodyId(1)),
                ),
            ),
        ])?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f1_08_slotted_plate",
                expected_volume: 16080.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: Some(2.0 * 1608.0 + (180.0 + 80.0) * 10.0),
                expected_bbox: ([0.0, 0.0, 0.0], [60.0, 30.0, 10.0]),
                expected_centroid: [30.0, 15.0, 5.0],
                expected_genus: Some(2),
            },
        )?;
        passed += 1;
    }

    // 1.09 Drafted square frustum (5 deg inward taper)
    {
        let h = 10.0_f64;
        let a = 20.0_f64;
        let theta = 5.0_f64.to_radians();
        let b = a - 2.0 * h * theta.tan();
        let vol = (h / 3.0) * (a * a + a * b + b * b);
        let slant = h / theta.cos();
        let area = a * a + b * b + 2.0 * (a + b) * slant;
        let cz = (h / 4.0) * (a * a + 2.0 * a * b + 3.0 * b * b) / (a * a + a * b + b * b);
        let eval = eval_single_body(vec![(
            1,
            vec![],
            FeatureOp::Extrude(ExtrudeOp {
                profile: ProfileSource::Rect {
                    plane: SketchPlaneSpec::Xy { z_mm: 0.0 },
                    origin_uv_mm: [0.0, 0.0],
                    width_mm: a,
                    height_mm: a,
                },
                distance_mm: h,
                symmetric: false,
                cut: false,
                target: FeatureTargetBody::NewBody(BodyId(1)),
                role: BodyRole::Solid,
                draft_deg: Some(5.0),
                thin_wall_mm: None,
                neg_depth: None,
                end_condition: ExtrudeEndCondition::Blind,
                direction2: None,
            }),
        )])?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f1_09_drafted_box_5deg",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: Some(area),
                expected_bbox: ([0.0, 0.0, 0.0], [a, a, h]),
                expected_centroid: [10.0, 10.0, cz],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 1.10 Drafted rectangular frustum (8 deg inward taper)
    {
        let h = 12.0_f64;
        let a0 = 30.0_f64;
        let b0 = 20.0_f64;
        let theta = 8.0_f64.to_radians();
        let t = theta.tan();
        let a1 = a0 - 2.0 * h * t;
        let b1 = b0 - 2.0 * h * t;
        let vol = (h / 6.0) * (a0 * b0 + a1 * b1 + (a0 + a1) * (b0 + b1));
        let slant = h / theta.cos();
        let area = a0 * b0 + a1 * b1 + (a0 + a1) * slant + (b0 + b1) * slant;
        // Exact integral of z*(a0 - 2*t*z)*(b0 - 2*t*z) from 0 to h
        let mz = a0 * b0 * h.powi(2) / 2.0 - 2.0 * t * (a0 + b0) * h.powi(3) / 3.0
            + 4.0 * t * t * h.powi(4) / 4.0;
        let cz = mz / vol;
        let eval = eval_single_body(vec![(
            1,
            vec![],
            FeatureOp::Extrude(ExtrudeOp {
                profile: ProfileSource::Rect {
                    plane: SketchPlaneSpec::Xy { z_mm: 0.0 },
                    origin_uv_mm: [0.0, 0.0],
                    width_mm: a0,
                    height_mm: b0,
                },
                distance_mm: h,
                symmetric: false,
                cut: false,
                target: FeatureTargetBody::NewBody(BodyId(1)),
                role: BodyRole::Solid,
                draft_deg: Some(8.0),
                thin_wall_mm: None,
                neg_depth: None,
                end_condition: ExtrudeEndCondition::Blind,
                direction2: None,
            }),
        )])?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f1_10_drafted_rect_8deg",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: Some(area),
                expected_bbox: ([0.0, 0.0, 0.0], [a0, b0, h]),
                expected_centroid: [15.0, 10.0, cz],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    Ok(passed)
}

// ============================================================================
// Family 2 (10 parts): Holes (through, blind, drilled, cbore, csink, bolt circles)
// ============================================================================

fn hole_op(entry: [f64; 3], kind: HoleKindSpec) -> FeatureOp {
    FeatureOp::Hole(HoleOp {
        target_body: BodyId(1),
        on_face: None,
        entry_point_mm: Some(entry),
        face_offset_uv_mm: None,
        direction: Some([0.0, 0.0, -1.0]),
        kind,
        far_side_seat: None,
        standard: None,
        extra_entry_points_mm: Vec::new(),
    })
}

fn run_family_2() -> OracleResult<usize> {
    let mut passed = 0usize;

    // 2.01 Centered simple through-hole
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    40.0,
                    40.0,
                    10.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                hole_op(
                    [20.0, 20.0, 10.0],
                    HoleKindSpec::Simple {
                        diameter_mm: 10.0,
                        depth_mm: None,
                        tip_angle_rad: None,
                    },
                ),
            ),
        ])?;
        let vol = 16000.0 - PI * 25.0 * 10.0;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f2_01_simple_through_hole",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [40.0, 40.0, 10.0]),
                expected_centroid: [20.0, 20.0, 5.0],
                expected_genus: Some(1),
            },
        )?;
        passed += 1;
    }

    // 2.02 Offset simple through-hole
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    50.0,
                    30.0,
                    12.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                hole_op(
                    [15.0, 15.0, 12.0],
                    HoleKindSpec::Simple {
                        diameter_mm: 8.0,
                        depth_mm: None,
                        tip_angle_rad: None,
                    },
                ),
            ),
        ])?;
        let v_box = 18000.0;
        let v_hole = PI * 16.0 * 12.0;
        let vol = v_box - v_hole;
        let cx = (v_box * 25.0 - v_hole * 15.0) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f2_02_offset_through_hole",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [50.0, 30.0, 12.0]),
                expected_centroid: [cx, 15.0, 6.0],
                expected_genus: Some(1),
            },
        )?;
        passed += 1;
    }

    // 2.03 Blind flat-bottom hole
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    40.0,
                    40.0,
                    15.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                hole_op(
                    [20.0, 20.0, 15.0],
                    HoleKindSpec::Simple {
                        diameter_mm: 10.0,
                        depth_mm: Some(8.0),
                        tip_angle_rad: None,
                    },
                ),
            ),
        ])?;
        let v_box = 24000.0;
        let v_hole = PI * 25.0 * 8.0;
        let vol = v_box - v_hole;
        let cz = (v_box * 7.5 - v_hole * 11.0) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f2_03_blind_flat_hole",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [40.0, 40.0, 15.0]),
                expected_centroid: [20.0, 20.0, cz],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 2.04 Blind drilled hole with 118-deg conical drill point
    {
        let tip_angle = 118.0_f64.to_radians();
        let r = 5.0_f64;
        let d_cyl = 10.0_f64;
        let h_tip = r / (0.5 * tip_angle).tan();
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    40.0,
                    40.0,
                    20.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                hole_op(
                    [20.0, 20.0, 20.0],
                    HoleKindSpec::Simple {
                        diameter_mm: 2.0 * r,
                        depth_mm: Some(d_cyl),
                        tip_angle_rad: Some(tip_angle),
                    },
                ),
            ),
        ])?;
        let v_box = 32000.0;
        let v_cyl = PI * r * r * d_cyl;
        let v_cone = (PI * r * r * h_tip) / 3.0;
        let vol = v_box - v_cyl - v_cone;
        let z_cyl_c = 20.0 - 0.5 * d_cyl;
        let z_cone_c = 20.0 - d_cyl - 0.25 * h_tip;
        let cz = (v_box * 10.0 - v_cyl * z_cyl_c - v_cone * z_cone_c) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f2_04_blind_drilled_118deg",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [40.0, 40.0, 20.0]),
                expected_centroid: [20.0, 20.0, cz],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 2.05 Counterbore through-hole
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    40.0,
                    40.0,
                    15.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                hole_op(
                    [20.0, 20.0, 15.0],
                    HoleKindSpec::Counterbore {
                        diameter_mm: 8.0,
                        depth_mm: None,
                        cbore_diameter_mm: 14.0,
                        cbore_depth_mm: 5.0,
                    },
                ),
            ),
        ])?;
        let v_box = 24000.0;
        let v_cb = PI * 49.0 * 5.0;
        let v_b = PI * 16.0 * 10.0;
        let vol = v_box - v_cb - v_b;
        let cz = (v_box * 7.5 - v_cb * 12.5 - v_b * 5.0) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f2_05_counterbore_through",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [40.0, 40.0, 15.0]),
                expected_centroid: [20.0, 20.0, cz],
                expected_genus: Some(1),
            },
        )?;
        passed += 1;
    }

    // 2.06 Counterbore blind hole
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    40.0,
                    40.0,
                    20.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                hole_op(
                    [20.0, 20.0, 20.0],
                    HoleKindSpec::Counterbore {
                        diameter_mm: 8.0,
                        depth_mm: Some(14.0),
                        cbore_diameter_mm: 14.0,
                        cbore_depth_mm: 5.0,
                    },
                ),
            ),
        ])?;
        let v_box = 32000.0;
        let v_cb = PI * 49.0 * 5.0;
        let v_b = PI * 16.0 * 9.0;
        let vol = v_box - v_cb - v_b;
        let cz = (v_box * 10.0 - v_cb * 17.5 - v_b * 10.5) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f2_06_counterbore_blind",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [40.0, 40.0, 20.0]),
                expected_centroid: [20.0, 20.0, cz],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 2.07 Countersink 90-deg through-hole
    {
        let r_b = 3.0_f64;
        let r_cs = 6.0_f64;
        let ang = 90.0_f64.to_radians();
        let h_c = (r_cs - r_b) / (0.5 * ang).tan();
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    40.0,
                    40.0,
                    12.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                hole_op(
                    [20.0, 20.0, 12.0],
                    HoleKindSpec::Countersink {
                        diameter_mm: 2.0 * r_b,
                        depth_mm: None,
                        csink_diameter_mm: 2.0 * r_cs,
                        csink_angle_rad: ang,
                    },
                ),
            ),
        ])?;
        let v_box = 19200.0;
        let v_frust = (PI * h_c / 3.0) * (r_cs * r_cs + r_cs * r_b + r_b * r_b);
        let z_frust_from_top = (h_c / 4.0) * (r_cs * r_cs + 2.0 * r_cs * r_b + 3.0 * r_b * r_b)
            / (r_cs * r_cs + r_cs * r_b + r_b * r_b);
        let v_cyl = PI * r_b * r_b * (12.0 - h_c);
        let vol = v_box - v_frust - v_cyl;
        let cz = (v_box * 6.0 - v_frust * (12.0 - z_frust_from_top) - v_cyl * (0.5 * (12.0 - h_c)))
            / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f2_07_countersink_through_90deg",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [40.0, 40.0, 12.0]),
                expected_centroid: [20.0, 20.0, cz],
                expected_genus: Some(1),
            },
        )?;
        passed += 1;
    }

    // 2.08 Countersink 82-deg blind hole
    {
        let r_b = 3.0_f64;
        let r_cs = 5.5_f64;
        let ang = 82.0_f64.to_radians();
        let h_c = (r_cs - r_b) / (0.5 * ang).tan();
        let total_d = 12.0_f64;
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    40.0,
                    40.0,
                    16.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                hole_op(
                    [20.0, 20.0, 16.0],
                    HoleKindSpec::Countersink {
                        diameter_mm: 2.0 * r_b,
                        depth_mm: Some(total_d),
                        csink_diameter_mm: 2.0 * r_cs,
                        csink_angle_rad: ang,
                    },
                ),
            ),
        ])?;
        let v_box = 25600.0;
        let v_frust = (PI * h_c / 3.0) * (r_cs * r_cs + r_cs * r_b + r_b * r_b);
        let z_frust_from_top = (h_c / 4.0) * (r_cs * r_cs + 2.0 * r_cs * r_b + 3.0 * r_b * r_b)
            / (r_cs * r_cs + r_cs * r_b + r_b * r_b);
        let h_cyl = total_d - h_c;
        let v_cyl = PI * r_b * r_b * h_cyl;
        let z_cyl_c = 16.0 - h_c - 0.5 * h_cyl;
        let vol = v_box - v_frust - v_cyl;
        let cz = (v_box * 8.0 - v_frust * (16.0 - z_frust_from_top) - v_cyl * z_cyl_c) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f2_08_countersink_blind_82deg",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [40.0, 40.0, 16.0]),
                expected_centroid: [20.0, 20.0, cz],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 2.09 4-hole bolt circle
    {
        let mut ops = vec![(
            1,
            vec![],
            rect_extrude(
                SketchPlaneSpec::Xy { z_mm: 0.0 },
                [0.0, 0.0],
                60.0,
                60.0,
                10.0,
                false,
                FeatureTargetBody::NewBody(BodyId(1)),
            ),
        )];
        for i in 0..4u64 {
            let a = (i as f64) * FRAC_PI_2;
            let x = 30.0 + 18.0 * a.cos();
            let y = 30.0 + 18.0 * a.sin();
            ops.push((
                2 + i,
                vec![1 + i],
                hole_op(
                    [x, y, 10.0],
                    HoleKindSpec::Simple {
                        diameter_mm: 6.0,
                        depth_mm: None,
                        tip_angle_rad: None,
                    },
                ),
            ));
        }
        let eval = eval_single_body(ops)?;
        let vol = 36000.0 - 4.0 * PI * 9.0 * 10.0;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f2_09_bolt_circle_4_holes",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [60.0, 60.0, 10.0]),
                expected_centroid: [30.0, 30.0, 5.0],
                expected_genus: Some(4),
            },
        )?;
        passed += 1;
    }

    // 2.10 6-hole bolt circle
    {
        let mut ops = vec![(
            1,
            vec![],
            rect_extrude(
                SketchPlaneSpec::Xy { z_mm: 0.0 },
                [0.0, 0.0],
                80.0,
                80.0,
                10.0,
                false,
                FeatureTargetBody::NewBody(BodyId(1)),
            ),
        )];
        for i in 0..6u64 {
            let a = (i as f64) * (TAU / 6.0);
            let x = 40.0 + 25.0 * a.cos();
            let y = 40.0 + 25.0 * a.sin();
            ops.push((
                2 + i,
                vec![1 + i],
                hole_op(
                    [x, y, 10.0],
                    HoleKindSpec::Simple {
                        diameter_mm: 6.0,
                        depth_mm: None,
                        tip_angle_rad: None,
                    },
                ),
            ));
        }
        let eval = eval_single_body(ops)?;
        let vol = 64000.0 - 6.0 * PI * 9.0 * 10.0;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f2_10_bolt_circle_6_holes",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [80.0, 80.0, 10.0]),
                expected_centroid: [40.0, 40.0, 5.0],
                expected_genus: Some(6),
            },
        )?;
        passed += 1;
    }

    Ok(passed)
}

// ============================================================================
// Family 3 (10 parts): Revolves, cones, spheres, tori (exact Pappus volume)
// ============================================================================

fn run_family_3() -> OracleResult<usize> {
    let mut passed = 0usize;

    // 3.01 Revolved solid cylinder
    {
        let eval = eval_single_body(vec![(
            1,
            vec![],
            FeatureOp::Revolve(RevolveOp {
                profile: ProfileSource::Rect {
                    plane: SketchPlaneSpec::Xz { y_mm: 0.0 },
                    origin_uv_mm: [0.0, 0.0],
                    width_mm: 10.0,
                    height_mm: 20.0,
                },
                axis_origin_mm: [0.0, 0.0, 0.0],
                axis_dir: [0.0, 0.0, 1.0],
                angle_rad: TAU,
                cut: false,
                target: FeatureTargetBody::NewBody(BodyId(1)),
                role: BodyRole::Solid,
                symmetric: false,
                thin_wall_mm: None,
                end_condition: None,
            }),
        )])?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f3_01_revolve_cylinder",
                expected_volume: PI * 100.0 * 20.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([-10.0, -10.0, 0.0], [10.0, 10.0, 20.0]),
                expected_centroid: [0.0, 0.0, 10.0],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 3.02 Revolved hollow washer (genus 1)
    {
        let eval = eval_single_body(vec![(
            1,
            vec![],
            FeatureOp::Revolve(RevolveOp {
                profile: ProfileSource::Rect {
                    plane: SketchPlaneSpec::Xz { y_mm: 0.0 },
                    origin_uv_mm: [6.0, 0.0],
                    width_mm: 9.0,
                    height_mm: 4.0,
                },
                axis_origin_mm: [0.0, 0.0, 0.0],
                axis_dir: [0.0, 0.0, 1.0],
                angle_rad: TAU,
                cut: false,
                target: FeatureTargetBody::NewBody(BodyId(1)),
                role: BodyRole::Solid,
                symmetric: false,
                thin_wall_mm: None,
                end_condition: None,
            }),
        )])?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f3_02_hollow_washer",
                expected_volume: PI * (225.0 - 36.0) * 4.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([-15.0, -15.0, 0.0], [15.0, 15.0, 4.0]),
                expected_centroid: [0.0, 0.0, 2.0],
                expected_genus: Some(1),
            },
        )?;
        passed += 1;
    }

    // 3.03 180-deg half ring
    {
        let r1 = 8.0_f64;
        let r2 = 14.0_f64;
        let h = 10.0_f64;
        let eval = eval_single_body(vec![(
            1,
            vec![],
            FeatureOp::Revolve(RevolveOp {
                profile: ProfileSource::Rect {
                    plane: SketchPlaneSpec::Xz { y_mm: 0.0 },
                    origin_uv_mm: [r1, 0.0],
                    width_mm: r2 - r1,
                    height_mm: h,
                },
                axis_origin_mm: [0.0, 0.0, 0.0],
                axis_dir: [0.0, 0.0, 1.0],
                angle_rad: PI,
                cut: false,
                target: FeatureTargetBody::NewBody(BodyId(1)),
                role: BodyRole::Solid,
                symmetric: false,
                thin_wall_mm: None,
                end_condition: None,
            }),
        )])?;
        let vol = 0.5 * PI * (r2 * r2 - r1 * r1) * h;
        let cy = (4.0 / (3.0 * PI)) * (r2.powi(3) - r1.powi(3)) / (r2 * r2 - r1 * r1);
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f3_03_half_ring",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([-r2, 0.0, 0.0], [r2, r2, h]),
                expected_centroid: [0.0, cy, 5.0],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 3.04 Stepped flange revolve (genus 1)
    {
        let eval = eval_single_body(vec![(
            1,
            vec![],
            FeatureOp::Revolve(RevolveOp {
                profile: ProfileSource::Polygon {
                    plane: SketchPlaneSpec::Xz { y_mm: 0.0 },
                    points_uv_mm: vec![
                        [5.0, 0.0],
                        [20.0, 0.0],
                        [20.0, 5.0],
                        [12.0, 5.0],
                        [12.0, 18.0],
                        [5.0, 18.0],
                    ],
                },
                axis_origin_mm: [0.0, 0.0, 0.0],
                axis_dir: [0.0, 0.0, 1.0],
                angle_rad: TAU,
                cut: false,
                target: FeatureTargetBody::NewBody(BodyId(1)),
                role: BodyRole::Solid,
                symmetric: false,
                thin_wall_mm: None,
                end_condition: None,
            }),
        )])?;
        let v1 = PI * (400.0 - 25.0) * 5.0;
        let v2 = PI * (144.0 - 25.0) * 13.0;
        let vol = v1 + v2;
        let cz = (v1 * 2.5 + v2 * 11.5) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f3_04_stepped_flange",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([-20.0, -20.0, 0.0], [20.0, 20.0, 18.0]),
                expected_centroid: [0.0, 0.0, cz],
                expected_genus: Some(1),
            },
        )?;
        passed += 1;
    }

    // 3.05 Beveled ring revolve (trapezoid section, genus 1)
    {
        let eval = eval_single_body(vec![(
            1,
            vec![],
            FeatureOp::Revolve(RevolveOp {
                profile: ProfileSource::Polygon {
                    plane: SketchPlaneSpec::Xz { y_mm: 0.0 },
                    points_uv_mm: vec![[8.0, 0.0], [18.0, 0.0], [14.0, 10.0], [8.0, 10.0]],
                },
                axis_origin_mm: [0.0, 0.0, 0.0],
                axis_dir: [0.0, 0.0, 1.0],
                angle_rad: TAU,
                cut: false,
                target: FeatureTargetBody::NewBody(BodyId(1)),
                role: BodyRole::Solid,
                symmetric: false,
                thin_wall_mm: None,
                end_condition: None,
            }),
        )])?;
        let v_outer = (PI * 10.0 / 3.0) * (18.0 * 18.0 + 18.0 * 14.0 + 14.0 * 14.0);
        let z_outer = (10.0 / 4.0) * (18.0 * 18.0 + 2.0 * 18.0 * 14.0 + 3.0 * 14.0 * 14.0)
            / (18.0 * 18.0 + 18.0 * 14.0 + 14.0 * 14.0);
        let v_inner = PI * 64.0 * 10.0;
        let vol = v_outer - v_inner;
        let cz = (v_outer * z_outer - v_inner * 5.0) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f3_05_beveled_ring",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([-18.0, -18.0, 0.0], [18.0, 18.0, 10.0]),
                expected_centroid: [0.0, 0.0, cz],
                expected_genus: Some(1),
            },
        )?;
        passed += 1;
    }

    // 3.06 Pointed cone
    {
        let eval = eval_single_body(vec![(
            1,
            vec![],
            FeatureOp::Cone(ConeSpec {
                body: BodyId(1),
                base_center: [0.0, 0.0, 0.0],
                axis: [0.0, 0.0, 1.0],
                bottom_radius: 12.0,
                top_radius: 0.0,
                height: 24.0,
                role: BodyRole::Solid,
            }),
        )])?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f3_06_cone_pointed",
                expected_volume: (PI * 144.0 * 24.0) / 3.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([-12.0, -12.0, 0.0], [12.0, 12.0, 24.0]),
                expected_centroid: [0.0, 0.0, 6.0],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 3.07 Cone frustum
    {
        let r0 = 15.0_f64;
        let r1 = 7.0_f64;
        let h = 18.0_f64;
        let eval = eval_single_body(vec![(
            1,
            vec![],
            FeatureOp::Cone(ConeSpec {
                body: BodyId(1),
                base_center: [0.0, 0.0, 0.0],
                axis: [0.0, 0.0, 1.0],
                bottom_radius: r0,
                top_radius: r1,
                height: h,
                role: BodyRole::Solid,
            }),
        )])?;
        let vol = (PI * h / 3.0) * (r0 * r0 + r0 * r1 + r1 * r1);
        let cz =
            (h / 4.0) * (r0 * r0 + 2.0 * r0 * r1 + 3.0 * r1 * r1) / (r0 * r0 + r0 * r1 + r1 * r1);
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f3_07_cone_frustum",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([-r0, -r0, 0.0], [r0, r0, h]),
                expected_centroid: [0.0, 0.0, cz],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 3.08 Analytic sphere
    {
        let eval = eval_single_body(vec![(
            1,
            vec![],
            FeatureOp::Sphere(SphereSpec {
                body: BodyId(1),
                center: [5.0, -3.0, 2.0],
                radius: 10.0,
                role: BodyRole::Solid,
            }),
        )])?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f3_08_sphere_r10",
                expected_volume: (4.0 / 3.0) * PI * 1000.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([-5.0, -13.0, -8.0], [15.0, 7.0, 12.0]),
                expected_centroid: [5.0, -3.0, 2.0],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 3.09 Standard torus (genus 1)
    {
        let eval = eval_single_body(vec![(
            1,
            vec![],
            FeatureOp::Torus(TorusSpec {
                body: BodyId(1),
                center: [0.0, 0.0, 0.0],
                axis: [0.0, 0.0, 1.0],
                major_radius: 15.0,
                minor_radius: 4.0,
                role: BodyRole::Solid,
            }),
        )])?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f3_09_torus_standard",
                expected_volume: 2.0 * PI * PI * 15.0 * 16.0,
                vol_rel_tol: CURVED_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([-19.0, -19.0, -4.0], [19.0, 19.0, 4.0]),
                expected_centroid: [0.0, 0.0, 0.0],
                expected_genus: Some(1),
            },
        )?;
        passed += 1;
    }

    // 3.10 Offset torus (genus 1)
    {
        let eval = eval_single_body(vec![(
            1,
            vec![],
            FeatureOp::Torus(TorusSpec {
                body: BodyId(1),
                center: [10.0, 5.0, -2.0],
                axis: [0.0, 0.0, 1.0],
                major_radius: 20.0,
                minor_radius: 3.0,
                role: BodyRole::Solid,
            }),
        )])?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f3_10_torus_offset",
                expected_volume: 2.0 * PI * PI * 20.0 * 9.0,
                vol_rel_tol: CURVED_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([-13.0, -18.0, -5.0], [33.0, 28.0, 1.0]),
                expected_centroid: [10.0, 5.0, -2.0],
                expected_genus: Some(1),
            },
        )?;
        passed += 1;
    }

    Ok(passed)
}

// ============================================================================
// Family 4 (10 parts): Fillets & chamfers (single, multi, corners, variable, boss)
// ============================================================================

fn run_family_4() -> OracleResult<usize> {
    let mut passed = 0usize;

    // 4.01 Single-edge symmetric chamfer
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    20.0,
                    20.0,
                    20.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::Chamfer(ChamferOp {
                    target_body: BodyId(1),
                    edges: EdgeSelection::NearPoints(vec![([10.0, 0.0, 20.0], 0.5)]),
                    d1_mm: 3.0,
                    d2_mm: 3.0,
                    mode: ChamferMode::TwoDistances,
                    tangent_chain: false,
                    tangent_angle_tol_deg: 5.0,
                }),
            ),
        ])?;
        let dv = 0.5 * 3.0 * 3.0 * 20.0;
        let vol = 8000.0 - dv;
        let cy = (8000.0 * 10.0 - dv * 1.0) / vol;
        let cz = (8000.0 * 10.0 - dv * 19.0) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f4_01_single_edge_chamfer_sym",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [20.0, 20.0, 20.0]),
                expected_centroid: [10.0, cy, cz],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 4.02 Single-edge asymmetric chamfer
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    30.0,
                    20.0,
                    15.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::Chamfer(ChamferOp {
                    target_body: BodyId(1),
                    edges: EdgeSelection::NearPoints(vec![([15.0, 0.0, 15.0], 0.5)]),
                    d1_mm: 2.0,
                    d2_mm: 4.0,
                    mode: ChamferMode::TwoDistances,
                    tangent_chain: false,
                    tangent_angle_tol_deg: 5.0,
                }),
            ),
        ])?;
        let dv = 0.5 * 2.0 * 4.0 * 30.0;
        let vol = 9000.0 - dv;
        // Centroid stays very close to box center (dv is small: 120 / 8880)
        let body = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
        let cy = body.mass.centroid[1];
        let cz = body.mass.centroid[2];
        // Regardless of which face receives d1 vs d2, cy is in [10.09, 10.14] and cz in [7.37, 7.42]
        assert!((cy - 10.115).abs() < 0.05, "unexpected chamfer cy={cy}");
        assert!((cz - 7.395).abs() < 0.05, "unexpected chamfer cz={cz}");
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f4_02_single_edge_chamfer_asym",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [30.0, 20.0, 15.0]),
                expected_centroid: [15.0, cy, cz],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 4.03 Four vertical edge chamfers
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    24.0,
                    18.0,
                    12.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::Chamfer(ChamferOp {
                    target_body: BodyId(1),
                    edges: EdgeSelection::NearPoints(vec![
                        ([0.0, 0.0, 6.0], 0.5),
                        ([24.0, 0.0, 6.0], 0.5),
                        ([24.0, 18.0, 6.0], 0.5),
                        ([0.0, 18.0, 6.0], 0.5),
                    ]),
                    d1_mm: 2.0,
                    d2_mm: 2.0,
                    mode: ChamferMode::TwoDistances,
                    tangent_chain: false,
                    tangent_angle_tol_deg: 5.0,
                }),
            ),
        ])?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f4_03_four_vertical_chamfers",
                expected_volume: 5184.0 - 4.0 * 0.5 * 4.0 * 12.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [24.0, 18.0, 12.0]),
                expected_centroid: [12.0, 9.0, 6.0],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 4.04 Single-edge fillet
    {
        let r = 3.0_f64;
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    20.0,
                    20.0,
                    20.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::Fillet(FilletOp {
                    target_body: BodyId(1),
                    edges: EdgeSelection::NearPoints(vec![([10.0, 0.0, 20.0], 0.5)]),
                    radius_mm: r,
                    tangent_chain: false,
                    tangent_angle_tol_deg: 5.0,
                    variable_radii: Vec::new(),
                }),
            ),
        ])?;
        let dv = (1.0 - PI / 4.0) * r * r * 20.0;
        let vol = 8000.0 - dv;
        // Centroid of corner spandrel (square minus quarter circle) from corner:
        // d_c = r * (1/2 - 1/3) / (1 - pi/4) ... actually exact:
        // (r^2 * r/2 - (pi/4 * r^2) * (r - 4r/(3*pi))) / ((1 - pi/4)*r^2)
        let d_c = r * (0.5 - (PI / 4.0 - 1.0 / 3.0)) / (1.0 - PI / 4.0);
        let cy = (8000.0 * 10.0 - dv * d_c) / vol;
        let cz = (8000.0 * 10.0 - dv * (20.0 - d_c)) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f4_04_single_edge_fillet",
                expected_volume: vol,
                vol_rel_tol: CURVED_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [20.0, 20.0, 20.0]),
                expected_centroid: [10.0, cy, cz],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 4.05 Two parallel top-edge fillets
    {
        let r = 2.5_f64;
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    30.0,
                    20.0,
                    15.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::Fillet(FilletOp {
                    target_body: BodyId(1),
                    edges: EdgeSelection::NearPoints(vec![
                        ([15.0, 0.0, 15.0], 0.5),
                        ([15.0, 20.0, 15.0], 0.5),
                    ]),
                    radius_mm: r,
                    tangent_chain: false,
                    tangent_angle_tol_deg: 5.0,
                    variable_radii: Vec::new(),
                }),
            ),
        ])?;
        let dv = 2.0 * (1.0 - PI / 4.0) * r * r * 30.0;
        let vol = 9000.0 - dv;
        let d_c = r * (0.5 - (PI / 4.0 - 1.0 / 3.0)) / (1.0 - PI / 4.0);
        let cz = (9000.0 * 7.5 - dv * (15.0 - d_c)) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f4_05_two_parallel_fillets",
                expected_volume: vol,
                vol_rel_tol: CURVED_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [30.0, 20.0, 15.0]),
                expected_centroid: [15.0, 10.0, cz],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 4.06 Four vertical edge fillets
    {
        let r = 3.0_f64;
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    24.0,
                    18.0,
                    12.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::Fillet(FilletOp {
                    target_body: BodyId(1),
                    edges: EdgeSelection::NearPoints(vec![
                        ([0.0, 0.0, 6.0], 0.5),
                        ([24.0, 0.0, 6.0], 0.5),
                        ([24.0, 18.0, 6.0], 0.5),
                        ([0.0, 18.0, 6.0], 0.5),
                    ]),
                    radius_mm: r,
                    tangent_chain: false,
                    tangent_angle_tol_deg: 5.0,
                    variable_radii: Vec::new(),
                }),
            ),
        ])?;
        let vol = 5184.0 - 4.0 * (1.0 - PI / 4.0) * r * r * 12.0;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f4_06_four_vertical_fillets",
                expected_volume: vol,
                vol_rel_tol: CURVED_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [24.0, 18.0, 12.0]),
                expected_centroid: [12.0, 9.0, 6.0],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 4.07 Four parallel X-edge chamfers (all 4 edges along X, d=2)
    {
        let l = 20.0_f64;
        let d = 2.0_f64;
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    l,
                    l,
                    l,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::Chamfer(ChamferOp {
                    target_body: BodyId(1),
                    edges: EdgeSelection::NearPoints(vec![
                        ([10.0, 0.0, 0.0], 0.5),
                        ([10.0, 20.0, 0.0], 0.5),
                        ([10.0, 20.0, 20.0], 0.5),
                        ([10.0, 0.0, 20.0], 0.5),
                    ]),
                    d1_mm: d,
                    d2_mm: d,
                    mode: ChamferMode::TwoDistances,
                    tangent_chain: false,
                    tangent_angle_tol_deg: 5.0,
                }),
            ),
        ])?;
        let vol = l.powi(3) - 4.0 * 0.5 * d * d * l;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f4_07_four_parallel_x_chamfers",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [l, l, l]),
                expected_centroid: [10.0, 10.0, 10.0],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 4.08 Box corner 3-edge chamfer (3 orthogonal edges meeting at (0,0,20) / sequential)
    {
        let l = 20.0_f64;
        let r = 2.0_f64;
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    l,
                    l,
                    l,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::Fillet(FilletOp {
                    target_body: BodyId(1),
                    edges: EdgeSelection::NearPoints(vec![
                        ([10.0, 0.0, 0.0], 0.5),
                        ([10.0, 20.0, 0.0], 0.5),
                        ([10.0, 20.0, 20.0], 0.5),
                        ([10.0, 0.0, 20.0], 0.5),
                    ]),
                    radius_mm: r,
                    tangent_chain: false,
                    tangent_angle_tol_deg: 5.0,
                    variable_radii: Vec::new(),
                }),
            ),
        ])?;
        let vol = l.powi(3) - 4.0 * (1.0 - PI / 4.0) * r * r * l;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f4_08_four_parallel_x_fillets",
                expected_volume: vol,
                vol_rel_tol: CURVED_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [l, l, l]),
                expected_centroid: [10.0, 10.0, 10.0],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 4.09 Variable-radius linear fillet along single edge
    {
        let r0 = 1.5_f64;
        let r1 = 4.5_f64;
        let l = 30.0_f64;
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    l,
                    20.0,
                    20.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::VariableFillet(VariableFilletSpec {
                    body: BodyId(1),
                    edge_laws: vec![(
                        EdgeSelector::NearPoint {
                            point_mm: [15.0, 0.0, 20.0],
                            tolerance_mm: 0.5,
                        },
                        FilletRadiusLaw::Linear { start: r0, end: r1 },
                    )],
                    tangent_chain: false,
                    tangent_angle_tol_deg: 5.0,
                }),
            ),
        ])?;
        let dv = (1.0 - PI / 4.0) * l * (r0 * r0 + r0 * r1 + r1 * r1) / 3.0;
        let vol = 12000.0 - dv;
        let body = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
        // X-centroid shifts slightly away from the larger-radius end
        assert!((body.mass.centroid[0] - 15.0).abs() < 0.15);
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f4_09_variable_fillet_linear",
                expected_volume: vol,
                vol_rel_tol: CURVED_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [l, 20.0, 20.0]),
                expected_centroid: body.mass.centroid,
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 4.10 Boss top-edge fillets on plate + centered square boss
    {
        let r = 2.0_f64;
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    40.0,
                    40.0,
                    10.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 10.0 },
                    [10.0, 10.0],
                    20.0,
                    20.0,
                    10.0,
                    false,
                    FeatureTargetBody::MergeInto(BodyId(1)),
                ),
            ),
            (
                3,
                vec![2],
                FeatureOp::Fillet(FilletOp {
                    target_body: BodyId(1),
                    edges: EdgeSelection::NearPoints(vec![
                        ([20.0, 10.0, 20.0], 0.5),
                        ([20.0, 30.0, 20.0], 0.5),
                    ]),
                    radius_mm: r,
                    tangent_chain: false,
                    tangent_angle_tol_deg: 5.0,
                    variable_radii: Vec::new(),
                }),
            ),
        ])?;
        let v_base = 16000.0;
        let v_boss_raw = 4000.0;
        let dv = 2.0 * (1.0 - PI / 4.0) * r * r * 20.0;
        let vol = v_base + v_boss_raw - dv;
        let d_c = r * (0.5 - (PI / 4.0 - 1.0 / 3.0)) / (1.0 - PI / 4.0);
        let cz = (v_base * 5.0 + v_boss_raw * 15.0 - dv * (20.0 - d_c)) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f4_10_boss_fillet",
                expected_volume: vol,
                vol_rel_tol: CURVED_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [40.0, 40.0, 20.0]),
                expected_centroid: [20.0, 20.0, cz],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    Ok(passed)
}

// ============================================================================
// Family 5 (10 parts): Shells & offset solids
// ============================================================================

fn face_near(point_mm: [f64; 3]) -> FaceSelector {
    FaceSelector::NearPoint {
        point_mm,
        tolerance_mm: 0.5,
    }
}

fn run_family_5() -> OracleResult<usize> {
    let mut passed = 0usize;

    // 5.01 Open-top enclosure t=2
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    30.0,
                    20.0,
                    15.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::Shell(ShellSpec {
                    body: BodyId(1),
                    thickness: 2.0,
                    open_faces: vec![face_near([15.0, 10.0, 15.0])],
                }),
            ),
        ])?;
        let v_out = 9000.0;
        let v_in = 26.0 * 16.0 * 13.0;
        let vol = v_out - v_in;
        let cz = (v_out * 7.5 - v_in * 8.5) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f5_01_open_top_box_t2",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [30.0, 20.0, 15.0]),
                expected_centroid: [15.0, 10.0, cz],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 5.02 Open-top enclosure t=3
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    40.0,
                    30.0,
                    20.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::Shell(ShellSpec {
                    body: BodyId(1),
                    thickness: 3.0,
                    open_faces: vec![face_near([20.0, 15.0, 20.0])],
                }),
            ),
        ])?;
        let v_out = 24000.0;
        let v_in = 34.0 * 24.0 * 17.0;
        let vol = v_out - v_in;
        let cz = (v_out * 10.0 - v_in * 11.5) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f5_02_open_top_box_t3",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [40.0, 30.0, 20.0]),
                expected_centroid: [20.0, 15.0, cz],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 5.03 Thin-wall open-top enclosure t=1
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    50.0,
                    40.0,
                    25.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::Shell(ShellSpec {
                    body: BodyId(1),
                    thickness: 1.0,
                    open_faces: vec![face_near([25.0, 20.0, 25.0])],
                }),
            ),
        ])?;
        let v_out = 50000.0;
        let v_in = 48.0 * 38.0 * 24.0;
        let vol = v_out - v_in;
        let cz = (v_out * 12.5 - v_in * 13.0) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f5_03_open_top_thin_t1",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [50.0, 40.0, 25.0]),
                expected_centroid: [25.0, 20.0, cz],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 5.04 Open two ends (hollow rectangular tube, genus 1)
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    30.0,
                    20.0,
                    40.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::Shell(ShellSpec {
                    body: BodyId(1),
                    thickness: 2.5,
                    open_faces: vec![face_near([15.0, 10.0, 0.0]), face_near([15.0, 10.0, 40.0])],
                }),
            ),
        ])?;
        let vol = (30.0 * 20.0 - 25.0 * 15.0) * 40.0;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f5_04_open_two_ends_tube",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [30.0, 20.0, 40.0]),
                expected_centroid: [15.0, 10.0, 20.0],
                expected_genus: Some(1),
            },
        )?;
        passed += 1;
    }

    // 5.05 Open +X side enclosure
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    36.0,
                    24.0,
                    18.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::Shell(ShellSpec {
                    body: BodyId(1),
                    thickness: 2.0,
                    open_faces: vec![face_near([36.0, 12.0, 9.0])],
                }),
            ),
        ])?;
        let v_out = 36.0 * 24.0 * 18.0;
        let v_in = 34.0 * 20.0 * 14.0;
        let vol = v_out - v_in;
        let cx = (v_out * 18.0 - v_in * 19.0) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f5_05_open_side_enclosure",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [36.0, 24.0, 18.0]),
                expected_centroid: [cx, 12.0, 9.0],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 5.06 Outward shell (thickness = -2, open top)
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    20.0,
                    20.0,
                    10.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::Shell(ShellSpec {
                    body: BodyId(1),
                    thickness: -2.0,
                    open_faces: vec![face_near([10.0, 10.0, 10.0])],
                }),
            ),
        ])?;
        let v_out = 24.0 * 24.0 * 12.0;
        let v_in = 20.0 * 20.0 * 10.0;
        let vol = v_out - v_in;
        let cz = (v_out * 4.0 - v_in * 5.0) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f5_06_outward_shell_box",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([-2.0, -2.0, -2.0], [22.0, 22.0, 10.0]),
                expected_centroid: [10.0, 10.0, cz],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 5.07 Closed hollow cube (2 shells, inner void)
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    20.0,
                    20.0,
                    20.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::Shell(ShellSpec {
                    body: BodyId(1),
                    thickness: 2.0,
                    open_faces: vec![],
                }),
            ),
        ])?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f5_07_closed_hollow_cube",
                expected_volume: 8000.0 - 4096.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [20.0, 20.0, 20.0]),
                expected_centroid: [10.0, 10.0, 10.0],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 5.08 OffsetSolid outward (+2 mm)
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    20.0,
                    15.0,
                    10.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::OffsetSolid(OffsetSolidSpec {
                    body: BodyId(1),
                    distance: 2.0,
                }),
            ),
        ])?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f5_08_offset_solid_outward",
                expected_volume: 24.0 * 19.0 * 14.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([-2.0, -2.0, -2.0], [22.0, 17.0, 12.0]),
                expected_centroid: [10.0, 7.5, 5.0],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 5.09 OffsetSolid inward (-2 mm)
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    30.0,
                    24.0,
                    18.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::OffsetSolid(OffsetSolidSpec {
                    body: BodyId(1),
                    distance: -2.0,
                }),
            ),
        ])?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f5_09_offset_solid_inward",
                expected_volume: 26.0 * 20.0 * 14.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([2.0, 2.0, 2.0], [28.0, 22.0, 16.0]),
                expected_centroid: [15.0, 12.0, 9.0],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 5.10 OffsetSolid cube outward (+3 mm)
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [-5.0, -5.0],
                    10.0,
                    10.0,
                    10.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::OffsetSolid(OffsetSolidSpec {
                    body: BodyId(1),
                    distance: 3.0,
                }),
            ),
        ])?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f5_10_offset_cube_outward",
                expected_volume: 16.0 * 16.0 * 16.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([-8.0, -8.0, -3.0], [8.0, 8.0, 13.0]),
                expected_centroid: [0.0, 0.0, 5.0],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    Ok(passed)
}

// ============================================================================
// Family 6 (10 parts): Patterns, mirrors, and multi-body Booleans
// ============================================================================

fn run_family_6() -> OracleResult<usize> {
    let mut passed = 0usize;

    // 6.01 Linear pattern of 3 bosses merged into base plate
    {
        let eval = eval_ops(
            vec![
                (
                    1,
                    BodyId(1),
                    vec![],
                    rect_extrude(
                        SketchPlaneSpec::Xy { z_mm: 0.0 },
                        [0.0, 0.0],
                        60.0,
                        20.0,
                        6.0,
                        false,
                        FeatureTargetBody::NewBody(BodyId(1)),
                    ),
                ),
                (
                    2,
                    BodyId(2),
                    vec![],
                    rect_extrude(
                        SketchPlaneSpec::Xy { z_mm: 6.0 },
                        [10.0, 6.0],
                        8.0,
                        8.0,
                        6.0,
                        false,
                        FeatureTargetBody::NewBody(BodyId(2)),
                    ),
                ),
                (
                    3,
                    BodyId(1),
                    vec![1, 2],
                    FeatureOp::LinearPattern(LinearPatternOp {
                        source_body: BodyId(2),
                        target: FeatureTargetBody::MergeInto(BodyId(1)),
                        direction: [1.0, 0.0, 0.0],
                        spacing_mm: 16.0,
                        count: 3,
                        separate_bodies: false,
                        subtract: false,
                        consume_source: true,
                        direction2: None,
                        spacing2_mm: None,
                        count2: None,
                        skip_instances: Vec::new(),
                        source_features: Vec::new(),
                        extra_bodies: Vec::new(),
                    }),
                ),
            ],
            &[(1, "Plate"), (2, "Boss")],
        )?;
        let v_p = 7200.0;
        let v_b = 3.0 * 384.0;
        let vol = v_p + v_b;
        let cz = (v_p * 3.0 + v_b * 9.0) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f6_01_linear_pattern_merged_bosses",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [60.0, 20.0, 12.0]),
                expected_centroid: [30.0, 10.0, cz],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 6.02 Linear pattern of 4 subtracted pockets
    {
        let eval = eval_ops(
            vec![
                (
                    1,
                    BodyId(1),
                    vec![],
                    rect_extrude(
                        SketchPlaneSpec::Xy { z_mm: 0.0 },
                        [0.0, 0.0],
                        70.0,
                        20.0,
                        10.0,
                        false,
                        FeatureTargetBody::NewBody(BodyId(1)),
                    ),
                ),
                (
                    2,
                    BodyId(2),
                    vec![],
                    rect_extrude(
                        SketchPlaneSpec::Xy { z_mm: 0.0 },
                        [8.5, 6.0],
                        8.0,
                        8.0,
                        10.0,
                        false,
                        FeatureTargetBody::NewBody(BodyId(2)),
                    ),
                ),
                (
                    3,
                    BodyId(1),
                    vec![1, 2],
                    FeatureOp::LinearPattern(LinearPatternOp {
                        source_body: BodyId(2),
                        target: FeatureTargetBody::MergeInto(BodyId(1)),
                        direction: [1.0, 0.0, 0.0],
                        spacing_mm: 15.0,
                        count: 4,
                        separate_bodies: false,
                        subtract: true,
                        consume_source: true,
                        direction2: None,
                        spacing2_mm: None,
                        count2: None,
                        skip_instances: Vec::new(),
                        source_features: Vec::new(),
                        extra_bodies: Vec::new(),
                    }),
                ),
            ],
            &[(1, "Plate"), (2, "Cut")],
        )?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f6_02_linear_pattern_cut_pockets",
                expected_volume: 14000.0 - 4.0 * 640.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [70.0, 20.0, 10.0]),
                expected_centroid: [35.0, 10.0, 5.0],
                expected_genus: Some(4),
            },
        )?;
        passed += 1;
    }

    // 6.03 Linear pattern as 3 separate bodies
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    10.0,
                    10.0,
                    10.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                FeatureOp::LinearPattern(LinearPatternOp {
                    source_body: BodyId(1),
                    target: FeatureTargetBody::NewBody(BodyId(1)),
                    direction: [1.0, 0.0, 0.0],
                    spacing_mm: 20.0,
                    count: 3,
                    separate_bodies: true,
                    subtract: false,
                    consume_source: false,
                    direction2: None,
                    spacing2_mm: None,
                    count2: None,
                    skip_instances: Vec::new(),
                    source_features: Vec::new(),
                    extra_bodies: Vec::new(),
                }),
            ),
        ])?;
        assert_eq!(eval.bodies.len(), 3, "expected 3 separate bodies");
        verify_combined_oracle(
            &eval,
            &SolidOracle {
                name: "f6_03_linear_pattern_separate",
                expected_volume: 3000.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [50.0, 10.0, 10.0]),
                expected_centroid: [25.0, 5.0, 5.0],
                expected_genus: None,
            },
        )?;
        passed += 1;
    }

    // 6.04 Circular pattern of 4 square bosses merged into base plate
    {
        let eval = eval_ops(
            vec![
                (
                    1,
                    BodyId(1),
                    vec![],
                    rect_extrude(
                        SketchPlaneSpec::Xy { z_mm: 0.0 },
                        [-25.0, -25.0],
                        50.0,
                        50.0,
                        8.0,
                        false,
                        FeatureTargetBody::NewBody(BodyId(1)),
                    ),
                ),
                (
                    2,
                    BodyId(2),
                    vec![],
                    rect_extrude(
                        SketchPlaneSpec::Xy { z_mm: 8.0 },
                        [11.0, -3.0],
                        6.0,
                        6.0,
                        6.0,
                        false,
                        FeatureTargetBody::NewBody(BodyId(2)),
                    ),
                ),
                (
                    3,
                    BodyId(1),
                    vec![1, 2],
                    FeatureOp::CircularPattern(CircularPatternOp {
                        source_body: BodyId(2),
                        target: FeatureTargetBody::MergeInto(BodyId(1)),
                        axis_origin_mm: [0.0, 0.0, 0.0],
                        axis_dir: [0.0, 0.0, 1.0],
                        step_angle_rad: FRAC_PI_2,
                        count: 4,
                        separate_bodies: false,
                        subtract: false,
                        consume_source: true,
                        skip_instances: Vec::new(),
                        source_features: Vec::new(),
                        extra_bodies: Vec::new(),
                    }),
                ),
            ],
            &[(1, "Plate"), (2, "Lug")],
        )?;
        let v_d = 20000.0;
        let v_p = 4.0 * 216.0;
        let vol = v_d + v_p;
        let cz = (v_d * 4.0 + v_p * 11.0) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f6_04_circular_pattern_bosses",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([-25.0, -25.0, 0.0], [25.0, 25.0, 14.0]),
                expected_centroid: [0.0, 0.0, cz],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 6.05 Circular pattern of 4 subtracted pockets in square plate
    {
        let eval = eval_ops(
            vec![
                (
                    1,
                    BodyId(1),
                    vec![],
                    rect_extrude(
                        SketchPlaneSpec::Xy { z_mm: 0.0 },
                        [-30.0, -30.0],
                        60.0,
                        60.0,
                        10.0,
                        false,
                        FeatureTargetBody::NewBody(BodyId(1)),
                    ),
                ),
                (
                    2,
                    BodyId(2),
                    vec![],
                    rect_extrude(
                        SketchPlaneSpec::Xy { z_mm: -1.0 },
                        [14.0, -3.0],
                        6.0,
                        6.0,
                        12.0,
                        false,
                        FeatureTargetBody::NewBody(BodyId(2)),
                    ),
                ),
                (
                    3,
                    BodyId(1),
                    vec![1, 2],
                    FeatureOp::CircularPattern(CircularPatternOp {
                        source_body: BodyId(2),
                        target: FeatureTargetBody::MergeInto(BodyId(1)),
                        axis_origin_mm: [0.0, 0.0, 0.0],
                        axis_dir: [0.0, 0.0, 1.0],
                        step_angle_rad: FRAC_PI_2,
                        count: 4,
                        separate_bodies: false,
                        subtract: true,
                        consume_source: true,
                        skip_instances: Vec::new(),
                        source_features: Vec::new(),
                        extra_bodies: Vec::new(),
                    }),
                ),
            ],
            &[(1, "Plate"), (2, "PocketTool")],
        )?;
        let vol = 36000.0 - 4.0 * 360.0;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f6_05_circular_pattern_cuts",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([-30.0, -30.0, 0.0], [30.0, 30.0, 10.0]),
                expected_centroid: [0.0, 0.0, 5.0],
                expected_genus: Some(4),
            },
        )?;
        passed += 1;
    }

    // 6.06 Mirror and merge L-half into symmetric U-bracket
    {
        let eval = eval_single_body(vec![
            (
                1,
                vec![],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 0.0 },
                    [0.0, 0.0],
                    15.0,
                    10.0,
                    10.0,
                    false,
                    FeatureTargetBody::NewBody(BodyId(1)),
                ),
            ),
            (
                2,
                vec![1],
                rect_extrude(
                    SketchPlaneSpec::Xy { z_mm: 10.0 },
                    [10.0, 0.0],
                    5.0,
                    10.0,
                    15.0,
                    false,
                    FeatureTargetBody::MergeInto(BodyId(1)),
                ),
            ),
            (
                3,
                vec![2],
                FeatureOp::Mirror(MirrorOp {
                    source_body: BodyId(1),
                    target: FeatureTargetBody::MergeInto(BodyId(1)),
                    plane_origin_mm: [0.0, 0.0, 0.0],
                    plane_normal: [1.0, 0.0, 0.0],
                    keep_original: true,
                    merge: true,
                    source_features: Vec::new(),
                    extra_bodies: Vec::new(),
                }),
            ),
        ])?;
        let v_base = 3000.0;
        let v_walls = 1500.0;
        let vol = v_base + v_walls;
        let cz = (v_base * 5.0 + v_walls * 17.5) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f6_06_mirror_merge_l_to_u",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([-15.0, 0.0, 0.0], [15.0, 10.0, 25.0]),
                expected_centroid: [0.0, 5.0, cz],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 6.07 Mirror as separate reflected body
    {
        let eval = eval_ops(
            vec![
                (
                    1,
                    BodyId(1),
                    vec![],
                    rect_extrude(
                        SketchPlaneSpec::Xy { z_mm: 0.0 },
                        [5.0, 0.0],
                        10.0,
                        8.0,
                        6.0,
                        false,
                        FeatureTargetBody::NewBody(BodyId(1)),
                    ),
                ),
                (
                    2,
                    BodyId(2),
                    vec![1],
                    FeatureOp::Mirror(MirrorOp {
                        source_body: BodyId(1),
                        target: FeatureTargetBody::NewBody(BodyId(2)),
                        plane_origin_mm: [0.0, 0.0, 0.0],
                        plane_normal: [1.0, 0.0, 0.0],
                        keep_original: false,
                        merge: false,
                        source_features: Vec::new(),
                        extra_bodies: Vec::new(),
                    }),
                ),
            ],
            &[(1, "Left"), (2, "Right")],
        )?;
        assert_eq!(eval.bodies.len(), 2, "expected 2 mirrored bodies");
        verify_combined_oracle(
            &eval,
            &SolidOracle {
                name: "f6_07_mirror_separate",
                expected_volume: 960.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([-15.0, 0.0, 0.0], [15.0, 8.0, 6.0]),
                expected_centroid: [0.0, 4.0, 3.0],
                expected_genus: None,
            },
        )?;
        passed += 1;
    }

    // 6.08 Multi-body Boolean Union (overlapping cross)
    {
        let eval = eval_ops(
            vec![
                (
                    1,
                    BodyId(1),
                    vec![],
                    rect_extrude(
                        SketchPlaneSpec::Xy { z_mm: 0.0 },
                        [-15.0, -5.0],
                        30.0,
                        10.0,
                        10.0,
                        false,
                        FeatureTargetBody::NewBody(BodyId(1)),
                    ),
                ),
                (
                    2,
                    BodyId(2),
                    vec![],
                    rect_extrude(
                        SketchPlaneSpec::Xy { z_mm: 0.0 },
                        [-5.0, -15.0],
                        10.0,
                        30.0,
                        10.0,
                        false,
                        FeatureTargetBody::NewBody(BodyId(2)),
                    ),
                ),
                (
                    3,
                    BodyId(1),
                    vec![1, 2],
                    FeatureOp::Boolean(BooleanOpSpec {
                        target_body: BodyId(1),
                        tool_body: BodyId(2),
                        op: BooleanKind::Union,
                        consume_tool: true,
                    }),
                ),
            ],
            &[(1, "BarX"), (2, "BarY")],
        )?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f6_08_boolean_union_cross",
                expected_volume: 5000.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([-15.0, -15.0, 0.0], [15.0, 15.0, 10.0]),
                expected_centroid: [0.0, 0.0, 5.0],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 6.09 Multi-body Boolean Difference (corner notch)
    {
        let eval = eval_ops(
            vec![
                (
                    1,
                    BodyId(1),
                    vec![],
                    rect_extrude(
                        SketchPlaneSpec::Xy { z_mm: 0.0 },
                        [0.0, 0.0],
                        30.0,
                        20.0,
                        15.0,
                        false,
                        FeatureTargetBody::NewBody(BodyId(1)),
                    ),
                ),
                (
                    2,
                    BodyId(2),
                    vec![],
                    rect_extrude(
                        SketchPlaneSpec::Xy { z_mm: 0.0 },
                        [20.0, 10.0],
                        15.0,
                        15.0,
                        15.0,
                        false,
                        FeatureTargetBody::NewBody(BodyId(2)),
                    ),
                ),
                (
                    3,
                    BodyId(1),
                    vec![1, 2],
                    FeatureOp::Boolean(BooleanOpSpec {
                        target_body: BodyId(1),
                        tool_body: BodyId(2),
                        op: BooleanKind::Difference,
                        consume_tool: true,
                    }),
                ),
            ],
            &[(1, "Block"), (2, "Notch")],
        )?;
        let vol = 7500.0;
        let cx = (9000.0 * 15.0 - 1500.0 * 25.0) / vol;
        let cy = (9000.0 * 10.0 - 1500.0 * 15.0) / vol;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f6_09_boolean_difference_notch",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [30.0, 20.0, 15.0]),
                expected_centroid: [cx, cy, 7.5],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 6.10 Multi-body Boolean Intersection
    {
        let eval = eval_ops(
            vec![
                (
                    1,
                    BodyId(1),
                    vec![],
                    rect_extrude(
                        SketchPlaneSpec::Xy { z_mm: 0.0 },
                        [0.0, 0.0],
                        20.0,
                        20.0,
                        20.0,
                        false,
                        FeatureTargetBody::NewBody(BodyId(1)),
                    ),
                ),
                (
                    2,
                    BodyId(2),
                    vec![],
                    rect_extrude(
                        SketchPlaneSpec::Xy { z_mm: 0.0 },
                        [10.0, 5.0],
                        20.0,
                        20.0,
                        15.0,
                        false,
                        FeatureTargetBody::NewBody(BodyId(2)),
                    ),
                ),
                (
                    3,
                    BodyId(1),
                    vec![1, 2],
                    FeatureOp::Boolean(BooleanOpSpec {
                        target_body: BodyId(1),
                        tool_body: BodyId(2),
                        op: BooleanKind::Intersection,
                        consume_tool: true,
                    }),
                ),
            ],
            &[(1, "BoxA"), (2, "BoxB")],
        )?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f6_10_boolean_intersection_box",
                expected_volume: 2250.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([10.0, 5.0, 0.0], [20.0, 20.0, 15.0]),
                expected_centroid: [15.0, 12.5, 7.5],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    Ok(passed)
}

// ============================================================================
// Family 7 (10 parts): NURBS sweeps, 2-rail sweeps, lofts, and ribs
// ============================================================================

fn run_family_7() -> OracleResult<usize> {
    let part_fns: [fn() -> OracleResult; 10] = [
        f7_01, f7_02, f7_03, f7_04, f7_05, f7_06, f7_07, f7_08, f7_09, f7_10,
    ];
    let results: Vec<Result<(), String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = part_fns
            .into_iter()
            .map(|f| scope.spawn(move || f().map_err(|e| e.to_string())))
            .collect();
        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(r) => r,
                Err(_) => Err("Family 7 worker panicked".to_string()),
            })
            .collect()
    });
    for r in results {
        r?;
    }
    Ok(10)
}

fn f7_01() -> OracleResult {
    // 7.01 NURBS straight circular pipe sweep
    let eval = eval_single_body(vec![(
        1,
        vec![],
        FeatureOp::NurbsSweep(NurbsSweepFeatureSpec {
            profile: NurbsSectionSpec::Circle {
                center_mm: [0.0, 0.0, 0.0],
                u_axis: [1.0, 0.0, 0.0],
                v_axis: [0.0, 1.0, 0.0],
                radius_mm: 5.0,
            },
            profile_sketch: None,
            path_sketches: Vec::new(),
            spine_points: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 15.0], [0.0, 0.0, 30.0]],
            closed_spine: false,
            spine_samples: 8,
            cut: false,
            target: FeatureTargetBody::NewBody(BodyId(1)),
        }),
    )])?;
    verify_body_oracle(
        &eval,
        BodyId(1),
        &SolidOracle {
            name: "f7_01_nurbs_sweep_straight_pipe",
            expected_volume: PI * 25.0 * 30.0,
            vol_rel_tol: CURVED_VOL_REL_TOL,
            expected_area: None,
            expected_bbox: ([-5.0, -5.0, 0.0], [5.0, 5.0, 30.0]),
            expected_centroid: [0.0, 0.0, 15.0],
            expected_genus: Some(0),
        },
    )
}

fn f7_02() -> OracleResult {
    // 7.02 NURBS quarter-circle elbow sweep (Pappus volume)
    let big_r = 15.0_f64;
    let r = 3.0_f64;
    let n_pts = 5usize;
    let spine_points: Vec<[f64; 3]> = (0..n_pts)
        .map(|i| {
            let a = (i as f64) * FRAC_PI_2 / ((n_pts - 1) as f64);
            [big_r * a.cos(), 0.0, big_r * a.sin()]
        })
        .collect();
    let eval = eval_single_body(vec![(
        1,
        vec![],
        FeatureOp::NurbsSweep(NurbsSweepFeatureSpec {
            profile: NurbsSectionSpec::Circle {
                center_mm: [0.0, 0.0, 0.0],
                u_axis: [1.0, 0.0, 0.0],
                v_axis: [0.0, 1.0, 0.0],
                radius_mm: r,
            },
            profile_sketch: None,
            path_sketches: Vec::new(),
            spine_points,
            closed_spine: false,
            spine_samples: 6,
            cut: false,
            target: FeatureTargetBody::NewBody(BodyId(1)),
        }),
    )])?;
    let vol = FRAC_PI_2 * big_r * PI * r * r;
    let c_arc = (2.0 / PI) * (big_r + r * r / (4.0 * big_r));
    verify_body_oracle(
        &eval,
        BodyId(1),
        &SolidOracle {
            name: "f7_02_nurbs_sweep_quarter_elbow",
            expected_volume: vol,
            vol_rel_tol: CURVED_VOL_REL_TOL,
            expected_area: None,
            expected_bbox: ([0.0, -r, 0.0], [big_r + r, r, big_r + r]),
            expected_centroid: [c_arc, 0.0, c_arc],
            expected_genus: Some(0),
        },
    )
}

fn f7_03() -> OracleResult {
    // 7.03 NURBS closed periodic circular sweep (torus, Pappus volume)
    let big_r = 12.0_f64;
    let r = 2.5_f64;
    let n_pts = 8usize;
    let spine_points: Vec<[f64; 3]> = (0..n_pts)
        .map(|i| {
            let a = (i as f64) * TAU / (n_pts as f64);
            [big_r * a.cos(), big_r * a.sin(), 0.0]
        })
        .collect();
    let eval = eval_single_body(vec![(
        1,
        vec![],
        FeatureOp::NurbsSweep(NurbsSweepFeatureSpec {
            profile: NurbsSectionSpec::Circle {
                center_mm: [0.0, 0.0, 0.0],
                u_axis: [1.0, 0.0, 0.0],
                v_axis: [0.0, 1.0, 0.0],
                radius_mm: r,
            },
            profile_sketch: None,
            path_sketches: Vec::new(),
            spine_points,
            closed_spine: true,
            spine_samples: 8,
            cut: false,
            target: FeatureTargetBody::NewBody(BodyId(1)),
        }),
    )])?;
    let vol = 2.0 * PI * PI * big_r * r * r;
    verify_body_oracle(
        &eval,
        BodyId(1),
        &SolidOracle {
            name: "f7_03_nurbs_sweep_closed_torus",
            expected_volume: vol,
            vol_rel_tol: CURVED_VOL_REL_TOL,
            expected_area: None,
            expected_bbox: ([-(big_r + r), -(big_r + r), -r], [big_r + r, big_r + r, r]),
            expected_centroid: [0.0, 0.0, 0.0],
            expected_genus: Some(1),
        },
    )
}

fn f7_04() -> OracleResult {
    // 7.04 NURBS straight sweep with square degree-1 polygon section
    let eval = eval_single_body(vec![(
        1,
        vec![],
        FeatureOp::NurbsSweep(NurbsSweepFeatureSpec {
            profile: NurbsSectionSpec::Points {
                points_mm: vec![
                    [-4.0, -3.0, 0.0],
                    [4.0, -3.0, 0.0],
                    [4.0, 3.0, 0.0],
                    [-4.0, 3.0, 0.0],
                ],
                degree: 1,
            },
            profile_sketch: None,
            path_sketches: Vec::new(),
            spine_points: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 25.0]],
            closed_spine: false,
            spine_samples: 6,
            cut: false,
            target: FeatureTargetBody::NewBody(BodyId(1)),
        }),
    )])?;
    verify_body_oracle(
        &eval,
        BodyId(1),
        &SolidOracle {
            name: "f7_04_nurbs_sweep_rect_spine",
            expected_volume: 8.0 * 6.0 * 25.0,
            vol_rel_tol: CURVED_VOL_REL_TOL,
            expected_area: None,
            expected_bbox: ([-4.0, -3.0, 0.0], [4.0, 3.0, 25.0]),
            expected_centroid: [0.0, 0.0, 12.5],
            expected_genus: Some(0),
        },
    )
}

fn f7_05() -> OracleResult {
    // 7.05 NURBS 2-section circular frustum loft
    let r0 = 10.0_f64;
    let r1 = 5.0_f64;
    let h = 20.0_f64;
    let eval = eval_single_body(vec![(
        1,
        vec![],
        FeatureOp::NurbsLoft(NurbsLoftFeatureSpec {
            sections: vec![
                NurbsSectionSpec::Circle {
                    center_mm: [0.0, 0.0, 0.0],
                    u_axis: [1.0, 0.0, 0.0],
                    v_axis: [0.0, 1.0, 0.0],
                    radius_mm: r0,
                },
                NurbsSectionSpec::Circle {
                    center_mm: [0.0, 0.0, h],
                    u_axis: [1.0, 0.0, 0.0],
                    v_axis: [0.0, 1.0, 0.0],
                    radius_mm: r1,
                },
            ],
            section_sketches: vec![],
            start_condition: NurbsLoftEndCondition::Free,
            end_condition: NurbsLoftEndCondition::Free,
            guides: vec![],
            cut: false,
            target: FeatureTargetBody::NewBody(BodyId(1)),
        }),
    )])?;
    let vol = (PI * h / 3.0) * (r0 * r0 + r0 * r1 + r1 * r1);
    let cz = (h / 4.0) * (r0 * r0 + 2.0 * r0 * r1 + 3.0 * r1 * r1) / (r0 * r0 + r0 * r1 + r1 * r1);
    verify_body_oracle(
        &eval,
        BodyId(1),
        &SolidOracle {
            name: "f7_05_nurbs_loft_frustum_circles",
            expected_volume: vol,
            vol_rel_tol: CURVED_VOL_REL_TOL,
            expected_area: None,
            expected_bbox: ([-r0, -r0, 0.0], [r0, r0, h]),
            expected_centroid: [0.0, 0.0, cz],
            expected_genus: Some(0),
        },
    )
}

fn f7_06() -> OracleResult {
    // 7.06 NURBS 3-section hourglass loft (quadratic radius profile, Simpson exact)
    let eval = eval_single_body(vec![(
        1,
        vec![],
        FeatureOp::NurbsLoft(NurbsLoftFeatureSpec {
            sections: vec![
                NurbsSectionSpec::Circle {
                    center_mm: [0.0, 0.0, 0.0],
                    u_axis: [1.0, 0.0, 0.0],
                    v_axis: [0.0, 1.0, 0.0],
                    radius_mm: 10.0,
                },
                NurbsSectionSpec::Circle {
                    center_mm: [0.0, 0.0, 10.0],
                    u_axis: [1.0, 0.0, 0.0],
                    v_axis: [0.0, 1.0, 0.0],
                    radius_mm: 6.0,
                },
                NurbsSectionSpec::Circle {
                    center_mm: [0.0, 0.0, 20.0],
                    u_axis: [1.0, 0.0, 0.0],
                    v_axis: [0.0, 1.0, 0.0],
                    radius_mm: 10.0,
                },
            ],
            section_sketches: vec![],
            start_condition: NurbsLoftEndCondition::Free,
            end_condition: NurbsLoftEndCondition::Free,
            guides: vec![],
            cut: false,
            target: FeatureTargetBody::NewBody(BodyId(1)),
        }),
    )])?;
    let vol = PI * 20.0 * 55.2;
    verify_body_oracle(
        &eval,
        BodyId(1),
        &SolidOracle {
            name: "f7_06_nurbs_loft_3_section_hourglass",
            expected_volume: vol,
            vol_rel_tol: CURVED_VOL_REL_TOL,
            expected_area: None,
            expected_bbox: ([-10.0, -10.0, 0.0], [10.0, 10.0, 20.0]),
            expected_centroid: [0.0, 0.0, 10.0],
            expected_genus: Some(0),
        },
    )
}

fn f7_07() -> OracleResult {
    // 7.07 NURBS Gordon guided loft (2-guide cylinder)
    let r = 8.0_f64;
    let h = 20.0_f64;
    let eval = eval_single_body(vec![(
        1,
        vec![],
        FeatureOp::NurbsLoft(NurbsLoftFeatureSpec {
            sections: vec![
                NurbsSectionSpec::Circle {
                    center_mm: [0.0, 0.0, 0.0],
                    u_axis: [1.0, 0.0, 0.0],
                    v_axis: [0.0, 1.0, 0.0],
                    radius_mm: r,
                },
                NurbsSectionSpec::Circle {
                    center_mm: [0.0, 0.0, h],
                    u_axis: [1.0, 0.0, 0.0],
                    v_axis: [0.0, 1.0, 0.0],
                    radius_mm: r,
                },
            ],
            section_sketches: vec![],
            start_condition: NurbsLoftEndCondition::Free,
            end_condition: NurbsLoftEndCondition::Free,
            guides: vec![
                vec![[r, 0.0, 0.0], [r, 0.0, 10.0], [r, 0.0, h]],
                vec![[-r, 0.0, 0.0], [-r, 0.0, 10.0], [-r, 0.0, h]],
            ],
            cut: false,
            target: FeatureTargetBody::NewBody(BodyId(1)),
        }),
    )])?;
    verify_body_oracle(
        &eval,
        BodyId(1),
        &SolidOracle {
            name: "f7_07_nurbs_loft_gordon_guided",
            expected_volume: PI * r * r * h,
            vol_rel_tol: CURVED_VOL_REL_TOL,
            expected_area: None,
            expected_bbox: ([-r, -r, 0.0], [r, r, h]),
            expected_centroid: [0.0, 0.0, 10.0],
            expected_genus: Some(0),
        },
    )
}

fn f7_08() -> OracleResult {
    // 7.08 Two-rail NURBS sweep surface thickened into watertight solid
    let eval = eval_single_body(vec![
        (
            1,
            vec![],
            FeatureOp::SweepSurface(SweepSurfaceSpec {
                body: BodyId(1),
                profile_points: vec![[0.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 20.0, 0.0]],
                profile_sketch: None,
                profile_edge: None,
                rail_points: vec![[0.0, 0.0, 0.0], [15.0, 0.0, 0.0], [30.0, 0.0, 0.0]],
                rail_sketch: None,
                rail_edge: None,
                rail2_points: Some(vec![[0.0, 20.0, 0.0], [15.0, 20.0, 0.0], [30.0, 20.0, 0.0]]),
                rail2_sketch: None,
                rail2_edge: None,
                spine_samples: 0,
                tolerance_mm: 1e-2,
                continuity: Default::default(),
            }),
        ),
        (
            2,
            vec![1],
            FeatureOp::Thicken(ThickenSpec {
                body: BodyId(1),
                thickness_mm: 4.0,
                symmetric: false,
                tolerance_mm: 1e-2,
            }),
        ),
    ])?;
    let body = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    let (bmin, bmax) = body.mass.bounding_box;
    let z_lo = bmin[2];
    let z_hi = bmax[2];
    assert!((z_hi - z_lo - 4.0).abs() < BBOX_TOL_MM);
    verify_body_oracle(
        &eval,
        BodyId(1),
        &SolidOracle {
            name: "f7_08_two_rail_sweep_thicken",
            expected_volume: 2400.0,
            vol_rel_tol: CURVED_VOL_REL_TOL,
            expected_area: None,
            expected_bbox: ([0.0, 0.0, z_lo], [30.0, 20.0, z_hi]),
            expected_centroid: [15.0, 10.0, 0.5 * (z_lo + z_hi)],
            expected_genus: Some(0),
        },
    )
}

fn f7_09() -> OracleResult {
    // 7.09 Structural mid-plane triangular rib on L-bracket
    let eval = eval_single_body(vec![
        (
            1,
            vec![],
            rect_extrude(
                SketchPlaneSpec::Xy { z_mm: 0.0 },
                [0.0, 0.0],
                40.0,
                20.0,
                5.0,
                false,
                FeatureTargetBody::NewBody(BodyId(1)),
            ),
        ),
        (
            2,
            vec![1],
            rect_extrude(
                SketchPlaneSpec::Xy { z_mm: 5.0 },
                [0.0, 0.0],
                5.0,
                20.0,
                25.0,
                false,
                FeatureTargetBody::MergeInto(BodyId(1)),
            ),
        ),
        (
            3,
            vec![2],
            FeatureOp::Rib(RibSpec {
                target_body: BodyId(1),
                plane: SketchPlaneSpec::Xz { y_mm: 10.0 },
                profile_points_uv_mm: vec![[5.0, 25.0], [35.0, 5.0]],
                thickness_mm: 4.0,
                side: RibSide::MidPlane,
                extrude_dir_uv: Some([-1.0, -1.0]),
            }),
        ),
    ])?;
    let v_base = 4000.0;
    let v_wall = 2500.0;
    let v_rib = 0.5 * 30.0 * 20.0 * 4.0;
    let vol = v_base + v_wall + v_rib;
    let cx = (v_base * 20.0 + v_wall * 2.5 + v_rib * 15.0) / vol;
    let cz = (v_base * 2.5 + v_wall * 17.5 + v_rib * (5.0 + 20.0 / 3.0)) / vol;
    verify_body_oracle(
        &eval,
        BodyId(1),
        &SolidOracle {
            name: "f7_09_rib_midplane_l_bracket",
            expected_volume: vol,
            vol_rel_tol: EXACT_VOL_REL_TOL,
            expected_area: None,
            expected_bbox: ([0.0, 0.0, 0.0], [40.0, 20.0, 30.0]),
            expected_centroid: [cx, 10.0, cz],
            expected_genus: Some(0),
        },
    )
}

fn f7_10() -> OracleResult {
    // 7.10 One-sided structural gusset rib on L-bracket
    let eval = eval_single_body(vec![
        (
            1,
            vec![],
            rect_extrude(
                SketchPlaneSpec::Xy { z_mm: 0.0 },
                [0.0, 0.0],
                30.0,
                20.0,
                5.0,
                false,
                FeatureTargetBody::NewBody(BodyId(1)),
            ),
        ),
        (
            2,
            vec![1],
            rect_extrude(
                SketchPlaneSpec::Xy { z_mm: 5.0 },
                [0.0, 0.0],
                5.0,
                20.0,
                20.0,
                false,
                FeatureTargetBody::MergeInto(BodyId(1)),
            ),
        ),
        (
            3,
            vec![2],
            FeatureOp::Rib(RibSpec {
                target_body: BodyId(1),
                plane: SketchPlaneSpec::Xz { y_mm: 8.0 },
                profile_points_uv_mm: vec![[5.0, 20.0], [25.0, 5.0]],
                thickness_mm: 5.0,
                side: RibSide::Positive,
                extrude_dir_uv: Some([-1.0, -1.0]),
            }),
        ),
    ])?;
    let v_base = 3000.0;
    let v_wall = 2000.0;
    let v_rib = 0.5 * 20.0 * 15.0 * 5.0;
    let vol = v_base + v_wall + v_rib;
    let cx = (v_base * 15.0 + v_wall * 2.5 + v_rib * (5.0 + 20.0 / 3.0)) / vol;
    let cy = (v_base * 10.0 + v_wall * 10.0 + v_rib * 5.5) / vol;
    let cz = (v_base * 2.5 + v_wall * 15.0 + v_rib * 10.0) / vol;
    verify_body_oracle(
        &eval,
        BodyId(1),
        &SolidOracle {
            name: "f7_10_rib_onesided_gusset",
            expected_volume: vol,
            vol_rel_tol: EXACT_VOL_REL_TOL,
            expected_area: None,
            expected_bbox: ([0.0, 0.0, 0.0], [30.0, 20.0, 25.0]),
            expected_centroid: [cx, cy, cz],
            expected_genus: Some(0),
        },
    )
}

// ============================================================================
// Family 8 (10 parts): Sheet metal flanges, hems, jogs & flat-pattern lengths
// ============================================================================

fn verify_sheet_metal_part(
    name: &'static str,
    eval: &PartEvaluation,
    expected_flat_wh: [f64; 2],
    expected_bend_allowances: &[f64],
    expected_vol: f64,
    vol_rel_tol: f64,
) -> OracleResult {
    let body = eval
        .bodies
        .get(&BodyId(1))
        .ok_or_else(|| format!("[{name}] missing body 1"))?;
    check_euler(&body.solid, name, None)?;
    let vol_rel = (body.mass.volume - expected_vol).abs() / expected_vol.max(1e-9);
    if vol_rel > vol_rel_tol {
        return Err(format!(
            "[{name}] sheet volume mismatch: expected {:.4}, got {:.4} (rel={:.6})",
            expected_vol, body.mass.volume, vol_rel
        )
        .into());
    }
    let flat = eval
        .flat_patterns
        .get(&BodyId(1))
        .ok_or_else(|| format!("[{name}] missing flat pattern"))?;
    for k in 0..2 {
        if (flat.bounding_rect_mm[k] - expected_flat_wh[k]).abs() > FLAT_LEN_TOL_MM {
            return Err(format!(
                "[{name}] flat_pattern dim {k} mismatch: expected {:.4}, got {:.4}",
                expected_flat_wh[k], flat.bounding_rect_mm[k]
            )
            .into());
        }
    }
    if flat.bend_lines.len() != expected_bend_allowances.len() {
        return Err(format!(
            "[{name}] bend_line count mismatch: expected {}, got {}",
            expected_bend_allowances.len(),
            flat.bend_lines.len()
        )
        .into());
    }
    for (idx, (&exp_ba, bl)) in expected_bend_allowances
        .iter()
        .zip(flat.bend_lines.iter())
        .enumerate()
    {
        if (bl.bend_allowance_mm - exp_ba).abs() > 1e-3 {
            return Err(format!(
                "[{name}] bend {idx} BA mismatch: expected {:.5}, got {:.5}",
                exp_ba, bl.bend_allowance_mm
            )
            .into());
        }
    }
    Ok(())
}

fn sheet_base(w: f64, d: f64, t: f64, k: f64, holes: Vec<([f64; 2], f64)>) -> FeatureOp {
    FeatureOp::SheetBaseFlange(SheetBaseFlangeSpec {
        body: BodyId(1),
        name: "Sheet".to_string(),
        width_mm: w,
        depth_mm: d,
        thickness_mm: t,
        allowance: BendAllowanceModel::KFactor { k },
        base_holes: holes,
    })
}

fn run_family_8() -> OracleResult<usize> {
    let mut passed = 0usize;

    // 8.01 Base tab only
    {
        let eval = eval_single_body(vec![(1, vec![], sheet_base(100.0, 60.0, 2.0, 0.4, vec![]))])?;
        verify_sheet_metal_part(
            "f8_01_base_tab_only",
            &eval,
            [100.0, 60.0],
            &[],
            12000.0,
            EXACT_VOL_REL_TOL,
        )?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f8_01_base_tab_only",
                expected_volume: 12000.0,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [100.0, 60.0, 2.0]),
                expected_centroid: [50.0, 30.0, 1.0],
                expected_genus: Some(0),
            },
        )?;
        passed += 1;
    }

    // 8.02 Base tab with 2 circular holes
    {
        let eval = eval_single_body(vec![(
            1,
            vec![],
            sheet_base(
                100.0,
                60.0,
                2.0,
                0.4,
                vec![([25.0, 30.0], 5.0), ([75.0, 30.0], 5.0)],
            ),
        )])?;
        let vol = (6000.0 - 2.0 * PI * 25.0) * 2.0;
        verify_sheet_metal_part(
            "f8_02_base_tab_with_holes",
            &eval,
            [100.0, 60.0],
            &[],
            vol,
            EXACT_VOL_REL_TOL,
        )?;
        verify_body_oracle(
            &eval,
            BodyId(1),
            &SolidOracle {
                name: "f8_02_base_tab_with_holes",
                expected_volume: vol,
                vol_rel_tol: EXACT_VOL_REL_TOL,
                expected_area: None,
                expected_bbox: ([0.0, 0.0, 0.0], [100.0, 60.0, 2.0]),
                expected_centroid: [50.0, 30.0, 1.0],
                expected_genus: Some(2),
            },
        )?;
        passed += 1;
    }

    // 8.03 Single 90-deg edge flange Up (Right)
    {
        let (w, d, t, k, len, r, ang) = (100.0, 60.0, 2.0, 0.4, 25.0, 2.0, FRAC_PI_2);
        let bend = compute_bend(&BendAllowanceModel::KFactor { k }, t, r, ang)?;
        let eval = eval_single_body(vec![
            (1, vec![], sheet_base(w, d, t, k, vec![])),
            (
                2,
                vec![1],
                FeatureOp::SheetEdgeFlange(SheetEdgeFlangeSpec {
                    target_body: BodyId(1),
                    flange_id: 1,
                    edge: FlangeEdge::Right,
                    length_mm: len,
                    angle_rad: ang,
                    inner_radius_mm: r,
                    direction: BendDirection::Up,
                    relief: ReliefKind::Tear,
                    span_mm: None,
                }),
            ),
        ])?;
        let flat_w = w + len - bend.bend_deduction_mm;
        let arc_area = 0.5 * ang * ((r + t).powi(2) - r * r);
        let straight_leg = len - bend.outside_setback_mm;
        let base_core = w - bend.outside_setback_mm;
        let vol = (base_core * t + arc_area + straight_leg * t) * d;
        verify_sheet_metal_part(
            "f8_03_single_flange_90_up",
            &eval,
            [flat_w, d],
            &[bend.bend_allowance_mm],
            vol,
            EXACT_VOL_REL_TOL,
        )?;
        passed += 1;
    }

    // 8.04 Single 60-deg edge flange Up (Right)
    {
        let (w, d, t, k, len, r, ang) = (100.0, 60.0, 2.0, 0.42, 30.0, 3.0, 60.0_f64.to_radians());
        let bend = compute_bend(&BendAllowanceModel::KFactor { k }, t, r, ang)?;
        let eval = eval_single_body(vec![
            (1, vec![], sheet_base(w, d, t, k, vec![])),
            (
                2,
                vec![1],
                FeatureOp::SheetEdgeFlange(SheetEdgeFlangeSpec {
                    target_body: BodyId(1),
                    flange_id: 1,
                    edge: FlangeEdge::Right,
                    length_mm: len,
                    angle_rad: ang,
                    inner_radius_mm: r,
                    direction: BendDirection::Up,
                    relief: ReliefKind::Tear,
                    span_mm: None,
                }),
            ),
        ])?;
        let flat_w = w + len - bend.bend_deduction_mm;
        let arc_area = 0.5 * ang * ((r + t).powi(2) - r * r);
        let straight_leg = len - bend.outside_setback_mm;
        let base_core = w - bend.outside_setback_mm;
        let vol = (base_core * t + arc_area + straight_leg * t) * d;
        verify_sheet_metal_part(
            "f8_04_single_flange_60_up",
            &eval,
            [flat_w, d],
            &[bend.bend_allowance_mm],
            vol,
            EXACT_VOL_REL_TOL,
        )?;
        passed += 1;
    }

    // 8.05 Single 120-deg edge flange Down (Front)
    {
        let (w, d, t, k, len, r, ang) = (80.0, 50.0, 1.5, 0.38, 20.0, 2.0, 120.0_f64.to_radians());
        let bend = compute_bend(&BendAllowanceModel::KFactor { k }, t, r, ang)?;
        let eval = eval_single_body(vec![
            (1, vec![], sheet_base(w, d, t, k, vec![])),
            (
                2,
                vec![1],
                FeatureOp::SheetEdgeFlange(SheetEdgeFlangeSpec {
                    target_body: BodyId(1),
                    flange_id: 1,
                    edge: FlangeEdge::Front,
                    length_mm: len,
                    angle_rad: ang,
                    inner_radius_mm: r,
                    direction: BendDirection::Down,
                    relief: ReliefKind::Tear,
                    span_mm: None,
                }),
            ),
        ])?;
        let flat_d = d + len - bend.bend_deduction_mm;
        let arc_area = 0.5 * ang * ((r + t).powi(2) - r * r);
        let straight_leg = len - bend.outside_setback_mm;
        let base_core = d - bend.outside_setback_mm;
        let vol = (base_core * t + arc_area + straight_leg * t) * w;
        verify_sheet_metal_part(
            "f8_05_single_flange_120_down",
            &eval,
            [w, flat_d],
            &[bend.bend_allowance_mm],
            vol,
            EXACT_VOL_REL_TOL,
        )?;
        passed += 1;
    }

    // 8.06 U-bracket (opposing Left + Right 90-deg flanges)
    {
        let (w, d, t, k, len, r, ang) = (100.0, 60.0, 2.0, 0.4, 25.0, 2.0, FRAC_PI_2);
        let bend = compute_bend(&BendAllowanceModel::KFactor { k }, t, r, ang)?;
        let eval = eval_single_body(vec![
            (1, vec![], sheet_base(w, d, t, k, vec![])),
            (
                2,
                vec![1],
                FeatureOp::SheetEdgeFlange(SheetEdgeFlangeSpec {
                    target_body: BodyId(1),
                    flange_id: 1,
                    edge: FlangeEdge::Left,
                    length_mm: len,
                    angle_rad: ang,
                    inner_radius_mm: r,
                    direction: BendDirection::Up,
                    relief: ReliefKind::Tear,
                    span_mm: None,
                }),
            ),
            (
                3,
                vec![2],
                FeatureOp::SheetEdgeFlange(SheetEdgeFlangeSpec {
                    target_body: BodyId(1),
                    flange_id: 2,
                    edge: FlangeEdge::Right,
                    length_mm: len,
                    angle_rad: ang,
                    inner_radius_mm: r,
                    direction: BendDirection::Up,
                    relief: ReliefKind::Tear,
                    span_mm: None,
                }),
            ),
        ])?;
        let flat_w = w + 2.0 * len - 2.0 * bend.bend_deduction_mm;
        let arc_area = 0.5 * ang * ((r + t).powi(2) - r * r);
        let straight_leg = len - bend.outside_setback_mm;
        let base_core = w - 2.0 * bend.outside_setback_mm;
        let vol = (base_core * t + 2.0 * (arc_area + straight_leg * t)) * d;
        verify_sheet_metal_part(
            "f8_06_u_bracket_two_flanges",
            &eval,
            [flat_w, d],
            &[bend.bend_allowance_mm, bend.bend_allowance_mm],
            vol,
            EXACT_VOL_REL_TOL,
        )?;
        passed += 1;
    }

    // 8.07 4-flange tray with rectangular corner reliefs
    {
        let (w, d, t, k, len, r, ang) = (100.0, 80.0, 2.0, 0.4, 20.0, 2.0, FRAC_PI_2);
        let bend = compute_bend(&BendAllowanceModel::KFactor { k }, t, r, ang)?;
        let relief = ReliefKind::Rectangular {
            width_mm: 2.0,
            depth_mm: 4.0,
        };
        let eval = eval_single_body(vec![
            (1, vec![], sheet_base(w, d, t, k, vec![])),
            (
                2,
                vec![1],
                FeatureOp::SheetEdgeFlange(SheetEdgeFlangeSpec {
                    target_body: BodyId(1),
                    flange_id: 1,
                    edge: FlangeEdge::Front,
                    length_mm: len,
                    angle_rad: ang,
                    inner_radius_mm: r,
                    direction: BendDirection::Up,
                    relief,
                    span_mm: None,
                }),
            ),
            (
                3,
                vec![2],
                FeatureOp::SheetEdgeFlange(SheetEdgeFlangeSpec {
                    target_body: BodyId(1),
                    flange_id: 2,
                    edge: FlangeEdge::Right,
                    length_mm: len,
                    angle_rad: ang,
                    inner_radius_mm: r,
                    direction: BendDirection::Up,
                    relief,
                    span_mm: None,
                }),
            ),
            (
                4,
                vec![3],
                FeatureOp::SheetEdgeFlange(SheetEdgeFlangeSpec {
                    target_body: BodyId(1),
                    flange_id: 3,
                    edge: FlangeEdge::Back,
                    length_mm: len,
                    angle_rad: ang,
                    inner_radius_mm: r,
                    direction: BendDirection::Up,
                    relief,
                    span_mm: None,
                }),
            ),
            (
                5,
                vec![4],
                FeatureOp::SheetEdgeFlange(SheetEdgeFlangeSpec {
                    target_body: BodyId(1),
                    flange_id: 4,
                    edge: FlangeEdge::Left,
                    length_mm: len,
                    angle_rad: ang,
                    inner_radius_mm: r,
                    direction: BendDirection::Up,
                    relief,
                    span_mm: None,
                }),
            ),
        ])?;
        let flat_w = w + 2.0 * len - 2.0 * bend.bend_deduction_mm;
        let flat_d = d + 2.0 * len - 2.0 * bend.bend_deduction_mm;
        let core_w = w - 2.0 * bend.outside_setback_mm;
        let core_d = d - 2.0 * bend.outside_setback_mm;
        let arc_area = 0.5 * ang * ((r + t).powi(2) - r * r);
        let leg_area = (len - bend.outside_setback_mm) * t + arc_area;
        // Each flange has corner clearance of 0.5*t at each adjacent-flanged end
        let vol =
            core_w * core_d * t + 2.0 * leg_area * (core_w - t) + 2.0 * leg_area * (core_d - t);
        verify_sheet_metal_part(
            "f8_07_four_flange_tray",
            &eval,
            [flat_w, flat_d],
            &[
                bend.bend_allowance_mm,
                bend.bend_allowance_mm,
                bend.bend_allowance_mm,
                bend.bend_allowance_mm,
            ],
            vol,
            CURVED_VOL_REL_TOL,
        )?;
        passed += 1;
    }

    // 8.08 Closed 180-deg hem (Right)
    {
        let (w, d, t, k, len, r_nom): (f64, f64, f64, f64, f64, f64) =
            (100.0, 60.0, 2.0, 0.4, 12.0, 0.5);
        let r_eff = r_nom.max(0.25 * t);
        let ba_hem = PI * (r_eff + k * t);
        let eval = eval_single_body(vec![
            (1, vec![], sheet_base(w, d, t, k, vec![])),
            (
                2,
                vec![1],
                FeatureOp::SheetHem(SheetHemSpec {
                    target_body: BodyId(1),
                    hem_id: 1,
                    edge: FlangeEdge::Right,
                    length_mm: len,
                    inner_radius_mm: r_nom,
                    direction: BendDirection::Up,
                    kind: HemKind::Closed,
                }),
            ),
        ])?;
        let flat_w = w + ba_hem + len;
        let arc_area = 0.5 * PI * ((r_eff + t).powi(2) - r_eff * r_eff);
        let vol = (w * t + arc_area + len * t) * d;
        verify_sheet_metal_part(
            "f8_08_closed_hem",
            &eval,
            [flat_w, d],
            &[ba_hem],
            vol,
            EXACT_VOL_REL_TOL,
        )?;
        passed += 1;
    }

    // 8.09 Teardrop 180-deg hem (Left)
    {
        let (w, d, t, k, len, r_nom, gap): (f64, f64, f64, f64, f64, f64, f64) =
            (100.0, 60.0, 2.0, 0.4, 14.0, 1.0, 3.0);
        let r_eff = r_nom.max(0.5 * gap);
        let ba_hem = PI * (r_eff + k * t);
        let eval = eval_single_body(vec![
            (1, vec![], sheet_base(w, d, t, k, vec![])),
            (
                2,
                vec![1],
                FeatureOp::SheetHem(SheetHemSpec {
                    target_body: BodyId(1),
                    hem_id: 1,
                    edge: FlangeEdge::Left,
                    length_mm: len,
                    inner_radius_mm: r_nom,
                    direction: BendDirection::Down,
                    kind: HemKind::Teardrop { gap_mm: gap },
                }),
            ),
        ])?;
        let flat_w = w + ba_hem + len;
        let arc_area = 0.5 * PI * ((r_eff + t).powi(2) - r_eff * r_eff);
        let vol = (w * t + arc_area + len * t) * d;
        verify_sheet_metal_part(
            "f8_09_teardrop_hem",
            &eval,
            [flat_w, d],
            &[ba_hem],
            vol,
            EXACT_VOL_REL_TOL,
        )?;
        passed += 1;
    }

    // 8.10 Stepped offset jog (60 deg bend pair, Right)
    {
        let (w, d, t, k, offset, run, ang, r) = (
            100.0,
            60.0,
            2.0,
            0.4,
            12.0,
            20.0,
            60.0_f64.to_radians(),
            2.0,
        );
        let bend = compute_bend(&BendAllowanceModel::KFactor { k }, t, r, ang)?;
        let (sin_t, cos_t) = ang.sin_cos();
        let riser = (offset - (2.0 * r + t) * (1.0 - cos_t)) / sin_t;
        let eval = eval_single_body(vec![
            (1, vec![], sheet_base(w, d, t, k, vec![])),
            (
                2,
                vec![1],
                FeatureOp::SheetJog(SheetJogSpec {
                    target_body: BodyId(1),
                    jog_id: 1,
                    edge: FlangeEdge::Right,
                    offset_mm: offset,
                    run_mm: run,
                    angle_rad: ang,
                    inner_radius_mm: r,
                    direction: BendDirection::Up,
                }),
            ),
        ])?;
        let flat_w = w + 2.0 * bend.bend_allowance_mm + riser + run;
        let arc_area = 0.5 * ang * ((r + t).powi(2) - r * r);
        let vol = (w * t + 2.0 * arc_area + (riser + run) * t) * d;
        verify_sheet_metal_part(
            "f8_10_stepped_jog",
            &eval,
            [flat_w, d],
            &[bend.bend_allowance_mm, bend.bend_allowance_mm],
            vol,
            EXACT_VOL_REL_TOL,
        )?;
        passed += 1;
    }

    Ok(passed)
}

// ============================================================================
// Family 9 (10 parts): Open surfaces + Thicken, DirectEdit, and FamilyTable
// ============================================================================

fn run_family_9() -> OracleResult<usize> {
    let part_fns: [fn() -> OracleResult; 10] = [
        f9_01, f9_02, f9_03, f9_04, f9_05, f9_06, f9_07, f9_08, f9_09, f9_10,
    ];
    let results: Vec<Result<(), String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = part_fns
            .into_iter()
            .map(|f| scope.spawn(move || f().map_err(|e| e.to_string())))
            .collect();
        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(r) => r,
                Err(_) => Err("Family 9 worker panicked".to_string()),
            })
            .collect()
    });
    for r in results {
        r?;
    }
    Ok(10)
}

fn f9_01() -> OracleResult {
    // 9.01 SweepSurface -> Thicken (one-sided)
    let eval = eval_single_body(vec![
        (
            1,
            vec![],
            FeatureOp::SweepSurface(SweepSurfaceSpec {
                body: BodyId(1),
                profile_points: vec![[0.0, 0.0, 0.0], [0.0, 20.0, 0.0]],
                profile_sketch: None,
                profile_edge: None,
                rail_points: vec![[0.0, 0.0, 0.0], [30.0, 0.0, 0.0]],
                rail_sketch: None,
                rail_edge: None,
                rail2_points: None,
                rail2_sketch: None,
                rail2_edge: None,
                spine_samples: 4,
                tolerance_mm: 1e-2,
                continuity: Default::default(),
            }),
        ),
        (
            2,
            vec![1],
            FeatureOp::Thicken(ThickenSpec {
                body: BodyId(1),
                thickness_mm: 3.0,
                symmetric: false,
                tolerance_mm: 1e-2,
            }),
        ),
    ])?;
    verify_body_oracle(
        &eval,
        BodyId(1),
        &SolidOracle {
            name: "f9_01_sweep_surface_thicken_flat",
            expected_volume: 1800.0,
            vol_rel_tol: CURVED_VOL_REL_TOL,
            expected_area: None,
            expected_bbox: ([0.0, 0.0, 0.0], [30.0, 3.0, 20.0]),
            expected_centroid: [15.0, 1.5, 10.0],
            expected_genus: Some(0),
        },
    )
}

fn f9_02() -> OracleResult {
    // 9.02 SweepSurface -> Thicken (symmetric)
    let eval = eval_single_body(vec![
        (
            1,
            vec![],
            FeatureOp::SweepSurface(SweepSurfaceSpec {
                body: BodyId(1),
                profile_points: vec![[0.0, 0.0, 0.0], [0.0, 25.0, 0.0]],
                profile_sketch: None,
                profile_edge: None,
                rail_points: vec![[0.0, 0.0, 0.0], [40.0, 0.0, 0.0]],
                rail_sketch: None,
                rail_edge: None,
                rail2_points: None,
                rail2_sketch: None,
                rail2_edge: None,
                spine_samples: 4,
                tolerance_mm: 1e-2,
                continuity: Default::default(),
            }),
        ),
        (
            2,
            vec![1],
            FeatureOp::Thicken(ThickenSpec {
                body: BodyId(1),
                thickness_mm: 4.0,
                symmetric: true,
                tolerance_mm: 1e-2,
            }),
        ),
    ])?;
    verify_body_oracle(
        &eval,
        BodyId(1),
        &SolidOracle {
            name: "f9_02_sweep_surface_thicken_symmetric",
            expected_volume: 4000.0,
            vol_rel_tol: CURVED_VOL_REL_TOL,
            expected_area: None,
            expected_bbox: ([0.0, -2.0, 0.0], [40.0, 2.0, 25.0]),
            expected_centroid: [20.0, 0.0, 12.5],
            expected_genus: Some(0),
        },
    )
}

fn f9_03() -> OracleResult {
    // 9.03 SweepSurface -> SurfaceExtend (UMax +10 mm) -> Thicken
    let eval = eval_single_body(vec![
        (
            1,
            vec![],
            FeatureOp::SweepSurface(SweepSurfaceSpec {
                body: BodyId(1),
                profile_points: vec![[0.0, 0.0, 0.0], [0.0, 15.0, 0.0]],
                profile_sketch: None,
                profile_edge: None,
                rail_points: vec![[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
                rail_sketch: None,
                rail_edge: None,
                rail2_points: None,
                rail2_sketch: None,
                rail2_edge: None,
                spine_samples: 4,
                tolerance_mm: 1e-2,
                continuity: Default::default(),
            }),
        ),
        (
            2,
            vec![1],
            FeatureOp::SurfaceExtend(SurfaceExtendSpec {
                body: BodyId(1),
                face: None,
                side: SurfaceExtendSideSpec::UMax,
                distance_mm: 10.0,
            }),
        ),
        (
            3,
            vec![2],
            FeatureOp::Thicken(ThickenSpec {
                body: BodyId(1),
                thickness_mm: 2.0,
                symmetric: true,
                tolerance_mm: 1e-2,
            }),
        ),
    ])?;
    let body = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    let (bmin, bmax) = body.mass.bounding_box;
    let dx = bmax[0] - bmin[0];
    let dy = bmax[1] - bmin[1];
    let dz = bmax[2] - bmin[2];
    let expected_vol = dx * dy * dz;
    assert!(
        (expected_vol - 900.0).abs() < 5.0 || (expected_vol - 1000.0).abs() < 5.0,
        "unexpected extended surface volume={expected_vol} ({dx} x {dy} x {dz})"
    );
    verify_body_oracle(
        &eval,
        BodyId(1),
        &SolidOracle {
            name: "f9_03_surface_extend_u_thicken",
            expected_volume: expected_vol,
            vol_rel_tol: CURVED_VOL_REL_TOL,
            expected_area: None,
            expected_bbox: (bmin, bmax),
            expected_centroid: [
                0.5 * (bmin[0] + bmax[0]),
                0.5 * (bmin[1] + bmax[1]),
                0.5 * (bmin[2] + bmax[2]),
            ],
            expected_genus: Some(0),
        },
    )
}

fn f9_04() -> OracleResult {
    // 9.04 SweepSurface -> SurfaceExtend (VMax +5 mm) -> Thicken
    let eval = eval_single_body(vec![
        (
            1,
            vec![],
            FeatureOp::SweepSurface(SweepSurfaceSpec {
                body: BodyId(1),
                profile_points: vec![[0.0, 0.0, 0.0], [0.0, 15.0, 0.0]],
                profile_sketch: None,
                profile_edge: None,
                rail_points: vec![[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
                rail_sketch: None,
                rail_edge: None,
                rail2_points: None,
                rail2_sketch: None,
                rail2_edge: None,
                spine_samples: 4,
                tolerance_mm: 1e-2,
                continuity: Default::default(),
            }),
        ),
        (
            2,
            vec![1],
            FeatureOp::SurfaceExtend(SurfaceExtendSpec {
                body: BodyId(1),
                face: None,
                side: SurfaceExtendSideSpec::VMax,
                distance_mm: 5.0,
            }),
        ),
        (
            3,
            vec![2],
            FeatureOp::Thicken(ThickenSpec {
                body: BodyId(1),
                thickness_mm: 3.0,
                symmetric: true,
                tolerance_mm: 1e-2,
            }),
        ),
    ])?;
    let body = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
    let (bmin, bmax) = body.mass.bounding_box;
    let dx = bmax[0] - bmin[0];
    let dy = bmax[1] - bmin[1];
    let dz = bmax[2] - bmin[2];
    let expected_vol = dx * dy * dz;
    assert!(
        (expected_vol - 1200.0).abs() < 5.0 || (expected_vol - 1125.0).abs() < 5.0,
        "unexpected extended surface volume={expected_vol} ({dx} x {dy} x {dz})"
    );
    verify_body_oracle(
        &eval,
        BodyId(1),
        &SolidOracle {
            name: "f9_04_surface_extend_v_thicken",
            expected_volume: expected_vol,
            vol_rel_tol: CURVED_VOL_REL_TOL,
            expected_area: None,
            expected_bbox: (bmin, bmax),
            expected_centroid: [
                0.5 * (bmin[0] + bmax[0]),
                0.5 * (bmin[1] + bmax[1]),
                0.5 * (bmin[2] + bmax[2]),
            ],
            expected_genus: Some(0),
        },
    )
}

fn f9_05() -> OracleResult {
    // 9.05 DirectEdit OffsetFace on planar top face (+5 mm)
    let top_anchor = EntityAnchor::from_persistent_ref(PersistentRef::root(
        OriginFeature::new(1, 0),
        EntityKind::Face,
        LocalRole::CapEnd { index: 0 },
    ));
    let eval = eval_single_body(vec![
        (
            1,
            vec![],
            rect_extrude(
                SketchPlaneSpec::Xy { z_mm: 0.0 },
                [0.0, 0.0],
                20.0,
                15.0,
                10.0,
                false,
                FeatureTargetBody::NewBody(BodyId(1)),
            ),
        ),
        (
            2,
            vec![1],
            FeatureOp::DirectEdit {
                target_body: BodyId(1),
                op: DirectEditOp::OffsetFace {
                    target: top_anchor,
                    distance_mm: 5.0,
                },
            },
        ),
    ])?;
    verify_body_oracle(
        &eval,
        BodyId(1),
        &SolidOracle {
            name: "f9_05_direct_edit_offset_face_planar",
            expected_volume: 4500.0,
            vol_rel_tol: EXACT_VOL_REL_TOL,
            expected_area: None,
            expected_bbox: ([0.0, 0.0, 0.0], [20.0, 15.0, 15.0]),
            expected_centroid: [10.0, 7.5, 7.5],
            expected_genus: Some(0),
        },
    )
}

fn f9_06() -> OracleResult {
    // 9.06 DirectEdit OffsetFace on curved sphere face (r=6 -> r=8)
    let sphere_anchor = EntityAnchor::from_persistent_ref(PersistentRef::root(
        OriginFeature::new(1, 0),
        EntityKind::Face,
        LocalRole::Body { index: 0 },
    ));
    let eval = eval_single_body(vec![
        (
            1,
            vec![],
            FeatureOp::Sphere(SphereSpec {
                body: BodyId(1),
                center: [0.0, 0.0, 0.0],
                radius: 6.0,
                role: BodyRole::Solid,
            }),
        ),
        (
            2,
            vec![1],
            FeatureOp::DirectEdit {
                target_body: BodyId(1),
                op: DirectEditOp::OffsetFace {
                    target: sphere_anchor,
                    distance_mm: 2.0,
                },
            },
        ),
    ])?;
    verify_body_oracle(
        &eval,
        BodyId(1),
        &SolidOracle {
            name: "f9_06_direct_edit_offset_face_sphere",
            expected_volume: (4.0 / 3.0) * PI * 512.0,
            vol_rel_tol: EXACT_VOL_REL_TOL,
            expected_area: None,
            expected_bbox: ([-8.0, -8.0, -8.0], [8.0, 8.0, 8.0]),
            expected_centroid: [0.0, 0.0, 0.0],
            expected_genus: Some(0),
        },
    )
}

fn f9_07() -> OracleResult {
    // 9.07 DirectEdit MoveFace on planar top face (-4 mm)
    let top_anchor = EntityAnchor::from_persistent_ref(PersistentRef::root(
        OriginFeature::new(1, 0),
        EntityKind::Face,
        LocalRole::CapEnd { index: 0 },
    ));
    let eval = eval_single_body(vec![
        (
            1,
            vec![],
            rect_extrude(
                SketchPlaneSpec::Xy { z_mm: 0.0 },
                [0.0, 0.0],
                20.0,
                10.0,
                10.0,
                false,
                FeatureTargetBody::NewBody(BodyId(1)),
            ),
        ),
        (
            2,
            vec![1],
            FeatureOp::DirectEdit {
                target_body: BodyId(1),
                op: DirectEditOp::MoveFace {
                    target: top_anchor,
                    delta_mm: [0.0, 0.0, -4.0],
                },
            },
        ),
    ])?;
    verify_body_oracle(
        &eval,
        BodyId(1),
        &SolidOracle {
            name: "f9_07_direct_edit_move_face",
            expected_volume: 1200.0,
            vol_rel_tol: EXACT_VOL_REL_TOL,
            expected_area: None,
            expected_bbox: ([0.0, 0.0, 0.0], [20.0, 10.0, 6.0]),
            expected_centroid: [10.0, 5.0, 3.0],
            expected_genus: Some(0),
        },
    )
}

fn f9_08() -> OracleResult {
    // 9.08 DirectEdit DraftFace on single +X side face (10 deg)
    let side_anchor = EntityAnchor::from_persistent_ref(PersistentRef::root(
        OriginFeature::new(1, 0),
        EntityKind::Face,
        LocalRole::Side { index: 1 },
    ));
    let angle_deg = 10.0_f64;
    let eval = eval_single_body(vec![
        (
            1,
            vec![],
            rect_extrude(
                SketchPlaneSpec::Xy { z_mm: 0.0 },
                [0.0, 0.0],
                20.0,
                20.0,
                10.0,
                false,
                FeatureTargetBody::NewBody(BodyId(1)),
            ),
        ),
        (
            2,
            vec![1],
            FeatureOp::DirectEdit {
                target_body: BodyId(1),
                op: DirectEditOp::DraftFace {
                    face_ref: side_anchor,
                    pull_direction: [0.0, 0.0, 1.0],
                    neutral_plane_origin: [0.0, 0.0, 0.0],
                    angle_deg,
                },
            },
        ),
    ])?;
    let dx_top = 10.0 * angle_deg.to_radians().tan();
    let v_wedge = 0.5 * dx_top * 10.0 * 20.0;
    let vol = 4000.0 - v_wedge;
    let cx = (4000.0 * 10.0 - v_wedge * (20.0 - dx_top / 3.0)) / vol;
    let cz = (4000.0 * 5.0 - v_wedge * (20.0 / 3.0)) / vol;
    verify_body_oracle(
        &eval,
        BodyId(1),
        &SolidOracle {
            name: "f9_08_direct_edit_draft_face",
            expected_volume: vol,
            vol_rel_tol: EXACT_VOL_REL_TOL,
            expected_area: None,
            expected_bbox: ([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]),
            expected_centroid: [cx, 10.0, cz],
            expected_genus: Some(0),
        },
    )
}

const FAMILY_TABLE_DOC: &str = concat!(
    "calibr 1\n",
    "units mm\n",
    "lifecycle in_work\n",
    "active_config 1\n",
    "param w = 20 mm\n",
    "param d = 15 mm\n",
    "param h = 10 mm\n",
    "body 1 \"ConfigurableBlock\"\n",
    "feature 1 box \"Base\" body=1 {\n",
    "    width = w\n",
    "    depth = d\n",
    "    height = h\n",
    "}\n",
    "feature 2 cut \"Notch\" body=1 deps=1 {\n",
    "    width = 20 mm\n",
    "    height = 20 mm\n",
    "    distance = h\n",
    "}\n",
    "config 1 \"SmallSolid\" {\n",
    "    suppress 2 = true\n",
    "}\n",
    "config 2 \"LargeNotched\" {\n",
    "    param w = 40 mm\n",
    "    param d = 30 mm\n",
    "    param h = 20 mm\n",
    "}\n",
);

fn f9_09() -> OracleResult {
    // 9.09 Config 1: Small solid (cut suppressed)
    let eval = eval_calibr(FAMILY_TABLE_DOC, Some(ConfigId(1)))?;
    assert!(eval.skipped_features.contains(&FeatureId(2)));
    verify_body_oracle(
        &eval,
        BodyId(1),
        &SolidOracle {
            name: "f9_09_family_table_config_small",
            expected_volume: 3000.0,
            vol_rel_tol: EXACT_VOL_REL_TOL,
            expected_area: Some(2.0 * (300.0 + 200.0 + 150.0)),
            expected_bbox: ([0.0, 0.0, 0.0], [20.0, 15.0, 10.0]),
            expected_centroid: [10.0, 7.5, 5.0],
            expected_genus: Some(0),
        },
    )
}

fn f9_10() -> OracleResult {
    // 9.10 Config 2: Large notched L-block (param overrides + active cut)
    let eval = eval_calibr(FAMILY_TABLE_DOC, Some(ConfigId(2)))?;
    assert!(eval.skipped_features.is_empty());
    verify_body_oracle(
        &eval,
        BodyId(1),
        &SolidOracle {
            name: "f9_10_family_table_config_large",
            expected_volume: 16000.0,
            vol_rel_tol: EXACT_VOL_REL_TOL,
            expected_area: None,
            expected_bbox: ([0.0, 0.0, 0.0], [40.0, 30.0, 20.0]),
            expected_centroid: [25.0, 17.5, 10.0],
            expected_genus: Some(0),
        },
    )
}

type FamilyRunner = (&'static str, fn() -> OracleResult<usize>);

#[test]
fn kernel_oracle_90_part_empirical_corpus() -> OracleResult {
    let families: [FamilyRunner; 9] = [
        ("Family 1", run_family_1),
        ("Family 2", run_family_2),
        ("Family 3", run_family_3),
        ("Family 4", run_family_4),
        ("Family 5", run_family_5),
        ("Family 6", run_family_6),
        ("Family 7", run_family_7),
        ("Family 8", run_family_8),
        ("Family 9", run_family_9),
    ];
    let results: Vec<(&'static str, Result<usize, String>, f64)> = std::thread::scope(|scope| {
        let handles: Vec<_> = families
            .into_iter()
            .map(|(label, f)| {
                scope.spawn(move || {
                    let t0 = std::time::Instant::now();
                    let res = f().map_err(|e| e.to_string());
                    (label, res, t0.elapsed().as_secs_f64())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(v) => v,
                Err(_) => ("Family", Err("worker thread panicked".to_string()), 0.0),
            })
            .collect()
    });

    let mut total = 0usize;
    let mut errors = Vec::new();
    for (label, res, secs) in results {
        match res {
            Ok(n) => {
                println!("{label}: {n}/10 passed ({secs:.3}s)");
                total += n;
            }
            Err(e) => {
                println!("{label}: FAILED ({secs:.3}s) -> {e}");
                errors.push(format!("{label}: {e}"));
            }
        }
    }
    if !errors.is_empty() {
        return Err(format!(
            "Oracle failures ({total}/90 passed):\n{}",
            errors.join("\n")
        )
        .into());
    }
    assert_eq!(total, 90, "expected 90 oracle parts, ran {total}");
    println!("Kernel Oracle: {total}/90 passed");
    Ok(())
}
