# Centrifugal Pump Impeller & Bolted Volute Housing Benchmark (`impeller`)

- **Status:** PASS
- **Total Runtime:** 1407606.6 ms
- **Scorecard:** 98.75 / 100.00 (CAD 30.00/30, CAM 28.75/30, CAE 25.00/25, Workflow 15.00/15)

## Assertions
| Gate | Passed | Actual | Threshold | Notes |
| --- | --- | --- | --- | --- |
| step1_impeller_watertight | PASS | open_brep=0, open_mesh=0, genus=1, vol=169472.5 mm^3 | open_brep == 0 && open_mesh == 0 && vol > 0 | V=50 E=75 F=34 chi=0 |
| step1_assembly_mates_and_interference | PASS | converged=true, dof=0, interferences=0, residual=6.38e-14 | converged == true && remaining_dof == 0 && interferences == 0 | 7 eBOM lines |
| step1_drawing_ptn_and_housing_bore | PASS | dangling=0, bore=`Ø24 H7/g6 (+0.021/0 | -0.007/-0.020)`, bearing=`Ø52 H7/g6 (+0.030/0 | -0.010/-0.029)` | 0 dangling anchors + Ø24 H7/g6 & Ø52 H7 resolved | 4 dims, 3 GDT frames |
| step1_cam_gouge_collision_and_lint | PASS | max_gouge=0.0000 mm, gouge_cells=0, collisions=0, lint_ok=true | max_gouge <= 0.05 mm && cells == 0 && collisions == 0 && lint == true | impeller_ops=12, housing_ops=3 |
| step2_static_equilibrium_and_fos | PASS | peak_vm=57.58 MPa, min_fos=4.56, rel_dF=2.734e-10, rel_dM=3.464e-10 | rel_dF < 0.01 && rel_dM < 0.01 && min_fos >= 1.5 | Tet10 elems=26942, pressure_tris=2509 |
| step2_modal_frequencies_and_doublet | PASS | f1=2436.1 Hz, min_doublet_split=0.266% | 6 modes, f1 in [2000, 6500] Hz, symmetric doublet < 1.5% | f1..f6=[2436.0796988813495, 2442.5717992801483, 2526.1497232390525, 2957.571891825619, 3005.659103955232, 4611.775219305722] |
| step2_bolted_flange_clamp_and_oring_seal | PASS | separated=false, residual_clamp=86689.5 N, oring_gap=0.000000 mm | !flange_separated && clamp > 0 && oring_gap <= 1e-4 mm | 96 kN total preload vs 10602.9 N axial thrust |
| step3_stress_reduction_and_ptn_survival | PASS | peak_step1=57.58 MPa -> peak_step3=49.68 MPa (ratio=0.863), dangling=0 | peak_step3 <= 0.90 * peak_step1 && 0 dangling && 0 open edges | blade root peak 57.58 -> 49.68 MPa |
| step4_assoc_regen_6to7_blades_and_bore_26 | PASS | open_edges=0/0, dangling=0, bore=`Ø26 H7/g6 (+0.021/0 | -0.007/-0.020)`, ops7=14, gouge=0.0000 mm, coll=0, pdf=true, dxf=true | 0 open, 0 dangling, Ø26 H7/g6, 14 impeller ops, 0 gouges/collisions, PDF+DXF ok | Verified end-to-end CAD -> 2D PTN -> CAM regen after 6->7 blade mutation |
| viewport_11_shots_constructed | PASS | 11 shots | == 11 | All 11 CAD, Assembly, Drawing, FEA, CAM, and Regen Diff shots ready |

## Scorecard Breakdown
| Category | Criterion | Score | Max | Rationale |
| --- | --- | --- | --- | --- |
| CAD | Multi-Section NURBS Blade & Watertight Manifold | 10.00 | 10.00 | Revolve + G2-smooth NURBS loft blade + shroud cut + bore/keyway verified with 0 open B-Rep/mesh edges. |
| CAD | Provenance Root Fillet & Circular Pattern | 8.00 | 8.00 | Rolling-ball concave root fillet selected via `ByFeatureOrigin` survives blade thickness, fillet radius, and 6->7 blade pattern edits. |
| CAD | Multi-Part Assembly Mates & Interference | 6.00 | 6.00 | Impeller, volute housing, cover plate, 6205 bearing, DIN 6885 key, O-ring, and 8xM8 bolts converged with 0 DOF and 0 volumetric interference. |
| CAD | Associative A3 Drawing, GD&T & PDF/DXF Export | 6.00 | 6.00 | Third-angle A3 Top/FullSection/Front/Detail views with ISO H7/g6 fits, GD&T FCFs, datum targets, PDF/A-2b, and DXF export. |
| CAM | Adaptive Channel Roughing & Groove/Drill | 10.00 | 10.00 | T1 adaptive channel clearing, T3 O-ring contour, T4 8xM8 peck drill, and flipped rear bearing bore pass `numr` dexel gouge checks with 0 gouge cells. |
| CAM | Narrow-Channel & Multi-Axis Finishing (3+2 Cap <= 4/5) | 3.75 | 5.00 | Capped honestly at 3.75/5: uses tilted 3+2 indexed ball finishing (`b=8 deg`) across all channels; simultaneous continuous 5-axis blade-flank SWARF is out of scope. |
| CAM | Tool, Shank, Holder & Rapid Collision Verification | 8.00 | 8.00 | Exact world-space `check_indexed_collisions` across clearance-sphere transitions reports 0 shank, holder, and rapid collisions. |
| CAM | Haas G-Code Post-Processing & Safety Linting | 7.00 | 7.00 | Balanced `G68.2`/`G69` indexed blocks, zero NaN/Inf literals, and safe rapid retracts verified via `lint_gcode_safety`. |
| CAE | Tet10 Static Stress, Equilibrium & Design Reduction | 9.00 | 9.00 | 12,000 RPM centrifugal + 0.35 MPa hydraulic pressure + 12 N*m torque achieves <1% reaction imbalance and <=0.90x peak stress after Step 3 upgrade. |
| CAE | Tet10 Modal Vibration & Cyclic Mode Pairing | 8.00 | 8.00 | LOBPCG generalized symmetric modal solve produces 6 natural frequencies with f1 in [2000, 6500] Hz and symmetric doublets within 1.5%. |
| CAE | Multi-Material Bolt Preload & O-Ring Flange Contact | 8.00 | 8.00 | Al 6061-T6 flanges + 8xM8 Class 8.8 steel bolts (96 kN preload) retain positive clamping under 0.60 MPa pressure with 0.0 mm O-ring gap. |
| Workflow | End-to-End Parameter Mutation (6->7 Blades, Ø24->26) | 8.00 | 8.00 | Single parameter edit regenerates watertight CAD, resolves all 2D PTN anchors with 0 dangling refs, and rebuilds 7-channel 3+2 CAM. |
| Workflow | Deterministic Outputs, Viewport Shots & Artifacts | 7.00 | 7.00 | Deterministic `BTreeMap`/`BTreeSet` pipeline emitting JSON, Markdown, PDF/A-2b, DXF, Haas NC files, and 11 `BenchShotSpec`s. |

## Stage Timings
| Stage | Duration (ms) |
| --- | --- |
| step1_cad_impeller | 53000.19 |
| step1_assembly | 15968.53 |
| step1_associative_drawing | 101749.00 |
| step1_cam_3plus2 | 53244.94 |
| step2_cae_tet10_static | 183861.79 |
| step2_cae_tet10_modal | 415719.72 |
| step2_cae_bolted_flange_contact | 573.45 |
| step3_cad_stress_upgrade | 74865.07 |
| step3_drawing_ptn | 6112.50 |
| step3_cae_tet10_static | 196266.43 |
| step4_cad_assoc_regen | 94547.26 |
| step4_drawing_export | 6152.44 |
| step4_cam_regen_7ch | 182377.22 |
| shots_and_scene_build | 23167.25 |

## Solver Metrics
| Metric | Value |
| --- | --- |
| `step1_mass_kg` | 0.457602 |
| `step1_max_von_mises_mpa` | 57.577 |
| `step1_min_fos` | 4.562 |
| `step1_volume_mm3` | 169472.506 |
| `step2_bolted_residual_clamp_n` | 86689.47 |
| `step2_modal_doublet_rel_diff` | 0.002665 |
| `step2_modal_f1_hz` | 2436.08 |
| `step2_oring_max_gap_mm` | 0.000000 |
| `step3_max_von_mises_mpa` | 49.682 |
| `step3_stress_reduction_ratio` | 0.8629 |
| `step4_bore_callout` | Ø26 H7/g6 (+0.021/0 | -0.007/-0.020) |
| `step4_cam_impeller_ops` | 14 |
| `step4_cam_max_gouge_mm` | 0.00000 |

## Artifacts
- `drawing_dxf`: `/mnt/tmp/calibr-impeller-shots/impeller-a3-7b.dxf`
- `drawing_pdfa2b`: `/mnt/tmp/calibr-impeller-shots/impeller-a3-7b.pdf`
- `gcode_housing_step1`: `/mnt/tmp/calibr-impeller-shots/housing-step1.nc`
- `gcode_housing_step4`: `/mnt/tmp/calibr-impeller-shots/housing-step4.nc`
- `gcode_impeller_step1`: `/mnt/tmp/calibr-impeller-shots/impeller-step1.nc`
- `gcode_impeller_step4`: `/mnt/tmp/calibr-impeller-shots/impeller-step4.nc`
- `report_json`: `/mnt/tmp/calibr-impeller-shots/benchmark-report.json`
- `report_markdown`: `/mnt/tmp/calibr-impeller-shots/benchmark-report.md`
