# Changelog

All notable changes to `calibr` are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
`calibr` uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.9.0] - 2026-12-09

### Added

- `calibr-sketch`, `calibr-app`: add persistent `ProfileRegionId` hashing, exact 2D planar region Booleans (`boolean_sketch_profiles`, `apply_profile_boolean_to_sketch`, Sketch ribbon Region Union/Cut/Intersect), analytic oblique circle and ellipse projection, `cadr` chirality step guards, and inline math/unit expressions in drafting and HUD fields. Use Region Union, Region Cut, or Region Intersect in the Sketch ribbon.
- `calibr-features`: add FDM/SLA/custom radial and axial thread clearances (`ThreadClearancePreset`), far-side counterbore and countersink seats (`FarSideSeatSpec`), 45-degree teardrop horizontal holes (`HoleKindSpec::Teardrop`), and composite `PathChain` multi-sketch sweeps (`path_sketches`, `kernel_sweep_profile_along_chain`). Set `clearance`, `far_side_counterbore`, `far_side_countersink`, `kind = "teardrop"`, or `path_sketches` in `.calibr` features.
- `calibr-step`, `calibr-io`: add AP242 PMI face anchors (`GEOMETRIC_ITEM_SPECIFIC_USAGE`) and material-condition modifiers (`MODIFIED_GEOMETRIC_TOLERANCE`) in `calibr-step`, plus opaque foreign metadata round-trip preservation on `StepDocument` and `IoMesh` (glTF root `extras`).
- `calibr-draw`: add an invisible Type3 `/Font` + `/ToUnicode` searchable text layer aligned with stroked CAD glyphs in PDF/A-2b export and optional `topo_anchor` fields on `GdtAnnotation` and `DatumTargetCallout`.
- `calibr-assembly`, `calibr-app`: add per-instance `FamilyTable` `config_id` on `InstanceNode`, `solve_kinematic_joint_driver` and `StudioState::step_kinematic_joint`, non-clobbering visibility restore in `toggle_isolate_body` / `isolate_assembly_instance`, and non-blocking `spawn_blocking` background file imports (`open_file_async`).
- `calibr-view`, `calibr-app`: add capability-probed WGSL compute path tracer (`WgpuPathTracer`, `pathtrace.wgsl`, TDR-safe tiling, automatic WebGL2/GLES CPU fallback) and opt-in `--features video-export` AV1 MP4/MKV turntable export via `vidr 0.1.2`. Rebuild `calibr-app` with `--features video-export` to enable `export_turntable_video`.

### Changed

- `workspace`: require `cadr 0.6.4` for 2D `Profile2d` region Booleans, `ChiralityGuard2`, and composite `PathChain` sweep/loft.

## [0.8.0] - 2026-12-09

### Added

- `calibr-sim`, `calibr-app`: add 3D Print Pre-Flight Check detecting floating bodies, grounded disconnected islands, overhang angles excluding bed contact, and open boundary edges, with red/amber/magenta 3D overlays and 1-click Drop to Build Plate. Click Print Check in the Inspect workspace.
- `calibr-assembly`, `calibr-app`: add per-mate conflict and residual diagnostics (`diagnose_mates`, `MateStatus`) and 3D red/amber viewport overlays for conflicting mates and interfering body pairs. Run Interference or mate diagnostics in Assembly.
- `calibr-model`, `calibr-app`: add atomic `.calibr` file saves (`write_atomic_str`) and 64 MiB byte-bounded `VecDeque` undo history (`CommandHistory::with_capacity_and_budget`).

### Changed

- `calibr-view`: replace per-frame `mapped_at_creation` dynamic vertex buffers with persistent `DynamicVertexBuffer`, key GPU uploads on monotonic `geometry_revision`, cache `SceneBody::local_aabb`, and add 16 KiB uniform fallback for WebGL2/GLES fragment styles.
- `calibr-sketch`: replace `O(L^2)` hole-nesting loop in `extract_profiles` with an `O(L log L)` X-axis sweep-line indexed by loop AABBs.
- `workspace`: require `cadr 0.6.3` for typed `BrepError::BallDoesNotFit` fillet/chamfer clearance diagnostics.

### Fixed

- `calibr-io`: enforce pre-allocation byte/count caps (`IoError::AllocationLimitExceeded`) across `.3dm`, `.3mf`, `.FCStd`, `.f3d`/`.f3z` ZIP/XML archives, and binary/ASCII STL parsers.
- `calibr-axp`: reject unknown JSON parameter keys at runtime across all 26 capabilities, enforce symlink-safe `--read-root`/`--write-root` path confinement, cap HTTP request bodies at 16 MiB (`MAX_AXP_HTTP_BODY_BYTES`), and add `wrap_untrusted_cad_text`.

## [0.7.0] - 2026-12-08

### Added

- `calibr-sim`, `calibr-view`, `calibr-app`: add async FP64 structural FEA with cooperative cancellation, exact nodal reaction balance, Factor of Safety plot mode, ISO clipping, interactive 3D stress probe, h-adaptive convergence with singularity detection, and torque/bearing loads. Open Simulation Setup in the Sim workspace.
- `calibr-features`, `calibr-app`: add direct B-Rep `ReplaceFace`, `KnifeImprint`, and tangential `MoveFace` ops, `WorkspaceProfile::Direct` with single-key shortcuts (`E/B/C/O/Q/X/K`), and face-selected move gizmos. Switch to the Direct profile from the top bar.
- `calibr-study`, `calibr-app`: add parametric Design Study crate and panel with maximin Latin Hypercube DOE, constrained NSGA-II Pareto optimization, unit-normalized SLSQP, memoized CAD+FEA evaluation, and 1-click winning config apply. Click Design Study in the Sim workspace.
- `calibr-view`, `calibr-app`: add `WorkspaceMode::Render`, progressive physically based BVH path tracer with smooth normals and thin-lens camera DOF, `matlr` 0.3 optical appearance bridge (`ior`, `transmission`, `clearcoat`, `anisotropy`), PNG export, and 360-degree turntable camera export. Switch to the Render tab.
- `calibr-ergo`, `calibr-app`: add Ergonomic Analysis crate and panel with ANSUR II PCA manikins, 7-DOF coupled-limit arm IK, SAE J826 eyellipse and BVH sightline occlusion, RULA/REBA/NIOSH 1991 evaluators, Winter COM balance, exact `SceneBvh::closest_point` hand clearance, and 3D manikin overlays. Click Ergonomics in Inspect or Sim.

### Changed

- `workspace`: require `cadr 0.6.2`, `femr 0.4`, `solvr 0.6.2`, and `matlr 0.3`. Update local `.cargo/config.toml` or crates.io index before building.

## [0.6.0] - 2026-12-08

### Added

- `calibr-io`, `calibr-cli`, `calibr-app`: add pure-Rust `.f3d` and `.f3z` import alongside `.FCStd` and `.3dm` support. Open or import native CAD archives directly from CLI or Studio.
- `calibr-studio-core`, `calibr-web`: add `wasm32`-clean shared studio core and browser workbench crate. Build with `--target wasm32-unknown-unknown`.
- `calibr-axp`, `calibr-app`: add floating and detachable AI Assistant with encrypted `vault.rkyv` key storage, `rkyv` session persistence, System 1 intent gating, SSE streaming with live step status, 26 AXP capabilities including `calibr.view.camera`, multi-viewer `ActiveViewSnapshot`, and `ExportSummary` metadata. Configure a provider in Assistant Settings.
- `calibr-axp`, `calibr-app`: add opt-in `--automation` loopback `ActivityBus` SSE stream (`GET /v1/events`, `GET /v1/activity`, `GET /v1/ui-tree`, `GET /v1/state`) and `calibr-cu` closed-loop computer-use CLI. Launch with `calibr-app --automation` to connect `calibr-cu`.
- `calibr-app`: add Exploded View inspector panel with transverse-corridor Auto Explode, manual multi-axis steps, 3D gizmo drag, and 0-100% slider. Click Explode in Assembly workspace.
- `calibr-app`: add expandable per-body feature tree and bundled Geist typography across light and dark themes.

### Changed

- `calibr-view`, `calibr-app`: widen `OrbitCamera::fit_bounds` framing margin to 1.35x, auto-fit viewport on Assistant part replacement, dock Assistant flush right by default, and set default cloud compaction budget to 128k tokens.

### Fixed

- `calibr-axp`: reject absolute `..` path traversal and symlink escapes in `calibr.io.export`, auto-create parent directories, export all bodies in multi-body STEP/STL/3MF, enforce atomic `ActivityBus` sequencing with SSE lag replay, and harden LLM SSE error handling.
- `calibr-app`: make Assistant document sync single-step undoable with atomic rollback on evaluation errors, use OS CSPRNG tokens for detached Assistant loopback auth, and gate automation snapshot syncing to `--automation` mode.

## [0.5.0] - 2026-12-07

### Added

- `calibr-io`, `calibr-cli`: add pure-Rust IGES 5.3 reader/writer, 2D DXF/SVG sketch import into `.calibr` CST, KiCad `.kicad_pcb` importer with manifold B-Rep board generation, and CLI `stl|obj|glb|3mf -> step|iges` conversion via `cadr::mesh::mesh_to_brep_analytic`.
- `calibr-features`: add `BodyRole::Surface` open-shell support, 7 Class-A surface CST ops (`LoftSurface`, `SweepSurface`, `BoundarySurface`, `SurfaceTrim`, `SurfaceExtend`, `SurfaceKnit`, `Thicken`), curved `DirectEditOp::OffsetFace` + `DraftFace`, trapezoidal 60° `HelixThread`, and a 90-part closed-form analytic kernel oracle (`tests/kernel_oracle.rs`).
- `calibr-ai`, `calibr-axp`: add 46-variant typed `CadCommand` bus + `ViewportHost` trait and embedded zero-wasmtime `axp 0.1` in-process host (`calibr-axp`) with `calibr.review.drawing`, `calibr.tutor.diagnose`, `calibr.hygiene.audit`, `calibr.view.screenshot`, 6 thin meta-tools, and loopback `axp-transport` router.
- `calibr-view`, `calibr-app`: add pickable 3D gizmos, live `ActiveGizmoDrag` push/pull with `Esc` abort and single `Ctrl+Z` revert, interactive face-anchored sketching, selection-adaptive RMB context menus, `NavPreset::Trackpad` two-finger pan, Mesh scan-to-CAD toolbar, `WorkspaceMode::Surface` + `SurfaceKnit` inspector, Start Hub with 4 curated samples and tutorials, Copilot drawer with `@mentions` and 3D ghost-diff previews, 1-click 3MF slicer export, 4x MSAA, dashed `HiddenLine` GPU back-edges, and GPU magenta `open_boundary_edges`.
- `calibr-model`, `calibr-mbd`, `calibr-sim`: add 7-SI thermal/time/force/pressure units, `SE(3)` PGS-LCP contact + Rigid-Body IPC with curved `SE(3)` CCD and 100-coin sorting benchmark, decoupled Neo-Hookean/Mooney-Rivlin/Ogden hyperelasticity, orthotropic 3D-printed FEA + Tsai-Wu + Goodman S-N fatigue, and coupled thermo-mechanical FEA with Robin convection.

### Changed

- `workspace`: require `cadr 0.6` and `femr 0.3`; include `calibr-axp` (crates.io `axp 0.1.0`) in workspace.
- `calibr-draw`, `calibr-io`: render loaded XREF entities transformed and clipped in SVG/DXF; bind STEP AP242 PMI to persistent `EntityAnchor` refs.
- `calibr-cam`: emit native per-dialect 5-axis tilted workplane cycles (`CYCLE800`, `G68.2` + `G53.1`) and tilted `FlatEndMill`/`BullNoseEndMill` dexel stamping.

### Fixed

- `calibr-app`: fix multi-body STEP/IGES export, remove STL-to-STEP AABB fallback, wire `FamilyTable::resolve` config switching, real `diff_documents` baseline, `PartEvaluation.flat_patterns`, and `DragDropped` file open.

## [0.4.1] - 2026-12-07

### Added

- `calibr-sim`: expose `SparsePreconditioner::{Jacobi, Chebyshev, Amg}` in `solve_tet_static_with_config`, and add `nonlinear` J2 elastoplastic radial-return and frictionless penalty contact solvers.
- `calibr-cam`: add 3+2 indexed 4/5-axis CNC positioning (`IndexedWorkPlane`, `IndexedOperation`, `G68.2` post-processing) and runtime-generic dexel gouge verification.
- `calibr-draw`, `calibr-io`: add disk XREF loading with BLAKE3 hot-reload and cycle detection, ISO/ASME 2D GD&T Feature Control Frames, and STEP AP242 GD&T PMI export (`export_step_with_pmi`).
- `calibr-view`: port studio HDRI IBL, GGX PBR, ACES tone mapping, 16-tap depth SSAO, ground contact shadows, analytical section caps, FEA Von Mises colormap, and 3D/2D overlays into `wgpu` shaders (`pbr.wgsl`, `ssao.wgsl`, `shadow.wgsl`, `section_cap.wgsl`, `overlay.wgsl`).
- `calibr-app`: wire live `evaluate_document_with_store` + `ModelStore` caching into parameter edits, Undo/Redo, and feature tools, wire `shared_numr_wgpu_client()` into live FEA, wire native `rfd` file dialogs and real STEP/STL/DXF/GLB export + SVG import, and bundle `Inter` and `JetBrainsMono` fonts.
- `calibr`, `calibr-cli`: re-export `calibr-frame`, `calibr-accel`, `calibr-mbd`, and `calibr-cam` from the facade crate and wire `calibr cam` and `calibr accel` CLI subcommands.

### Changed

- `calibr-cli`: remove silent `CpuRuntime` fallbacks in `cmd_dfm` and `cmd_fea` so requested GPU backends dispatch directly or report the missing feature flag.
- `workspace`: require `cadr 0.5.1` and `femr 0.2.1`.

### Fixed

- `calibr-view`, `calibr-app`: add missing 3D overlay glyphs (`E`, `J`, `K`, `Q`, `W`, `°`, `±`, `Ø`, `×`), dark backdrop pills behind floating 3D callouts, `#FFFFFF` dimension text knockouts, ISO A3 2D drawing occlusion classification, and word-boundary status-bar pill compaction.

## [0.4.0] - 2026-12-06

### Added

- `calibr-view`, `calibr-app`: add zero-readback `wgpu` viewport (`WgpuViewportPipeline::render_to_texture_view`), Cook-Torrance GGX + ACES + HDRI IBL + SSAO (`ShadingMode::RealisticPbr`), real Undo/Redo, editable `Ctrl+1` Inspector, OS file I/O and WAL crash recovery, 5 Workspace Profiles, Drafting 2D bar, Maker Shape Bin, and Paper-Space layout tabs.
- `calibr-sim`, `calibr-mbd`, `calibr-cam`: add multi-body contact/friction, bolt preload, 3D beam and DKT shell elements, `J2` elastoplasticity, `calibr-mbd` RK4 rigid-body dynamics and helical storyboards, and `calibr-cam` 2.5D/5-axis/lathe toolpaths, dexel gouge verification, and G-code post-processors.
- `calibr-features`, `calibr-frame`, `calibr-accel`: add Maker primitives (`Sphere`, `Cone`, `Torus`, `Wedge`, `Prism`, `Text3d`, `Solid`/`Hole`, `Group`, `Align`, `DropToWorkplane`), drafted/thin/asymmetric/`UpToFace` extrude, tapped holes, tangent-chain fillets, Sheet Metal v2 (`unbend -> cut -> rebend`), `ModelStore` incremental regen cache, `calibr-frame` structural weldments, and `calibr-accel` rules and calculators.
- `calibr-model`, `calibr-step`, `calibr-assembly`, `calibr-sketch`, `calibr-draw`, `calibr-io`, `calibr-ai`: add CST assembly and `ExternalLink` directives, nested `NAUO` STEP and AnyCAD PTN rebinding, ASME/DIN Content Center AutoDrop and shrinkwrap simplify, `F3` OSNAP/`F8` Ortho, layers, blocks, Scribble NURBS, `TextNote`, `MultiLeader`, `XrefSheet`, SVG import, DXF tables/blocks, glTF 2.0 PBR, and sandboxed macro runner.

### Changed

- `calibr-sim`: switch static, modal, and buckling solvers to device-resident `numr 1.1` sparse CG and shift-invert Lanczos; accelerate mesher and DFM queries with `cadr::brep::TriangleBvh`.
- `calibr-view`, `calibr-app`: eliminate per-orbit mesh rebuilds, cache `SceneBvh` per revision with pixel-space pick tolerances, and wire `NavPreset::resolve_drag`.
- `calibr-sketch`, `calibr-assembly`: accelerate profile extraction with a 2D spatial hash grid and mesh clearance with `TriangleBvh`.
- `workspace`: require `cadr 0.5` and `numr 1.1`.

### Fixed

- `calibr-draw`: include `DrawingLayer::Text` in PDF/A-2b layer order, render lowercase and `±`/`Ø`/`°` UTF-8 strokes, and draw linear dimension arrowheads.
- `calibr-io`: skip degenerate triangles with warnings in `import_stl` instead of aborting.

## [0.3.0] - 2026-12-06

### Added

- `calibr-features`: add `DatumPlane`, `DatumAxis`, `DatumPoint`, `Draft`, `Rib`, `HelixThread`, loft `guides`, CST-wired sheet metal (`SheetBaseFlange`, `SheetEdgeFlange`, `SheetHem`, `SheetJog`), cylindrical `OffsetFace`, and fillet/chamfer `DeleteFace` healing.
- `calibr-sketch`, `calibr-view`: add `Ellipse`, `Slot`, and `Polygon` segments, NURBS `Tangent`/`EqualLength`, sketch overlays, and interaction-style `NavPreset` bindings.
- `calibr-step`, `calibr-draw`, `calibr-assembly`, `calibr-ai`, `calibr-cli`: add STEP extruded/revolved/offset/pcurve/AP242 PMI, multi-page PDF/A-2b with BOM/weld/surface-finish callouts, `Slot`/`Cam`/`Screw`/`Width`/`Symmetric` mates and kinematic motion, real sketch extraction in MCP/diff, and CLI `--backend` and flexible FEA BC flags.

### Changed

- `calibr-app`: migrate desktop studio to `dioxus-native`, `blitz-dom`/`blitz-paint` (`custom-widget`), and `anyrender_vello_gpu`/`anyrender_vello_cpu` with 7 workspace modes and dual-theme CSS design system.
- `calibr-sim`: replace dense `O(n_dof^2)` FEA/FCM assembly with CSR sparse SSOR-PCG (`131x` NAFEMS LE10 speedup, 11,700-DOF scaling) and lift mesher (`128^3`) and DFM (`2,048` points, `5x5` NURBS UV) caps.

## [0.2.0] - 2026-12-06

### Added

- `calibr-features`: add `Shell`, `OffsetSolid`, `VariableFillet`, `NurbsSweep`, and `NurbsLoft` parametric features backed by `cadr 0.4` with semantic PTN history.
- `calibr-cli`: add `draw` (SVG/DXF/PDF-A-2b), `dfm`, `fea` (Tet10 static + MSH 4.1 / `.inp` export), and `mcp` (JSON-RPC 2.0 `--call` and `--stdio`) subcommands.

### Changed

- `workspace`: upgrade `cadr` dependency to `0.4`.

## [0.1.1] - 2026-12-06

### Added

- `calibr-sim`: add curved `Tet10` FEA (static, modal, thermal, buckling), immersed Finite Cell Method, SIMP topology optimization, Gmsh MSH 4.1 / CalculiX `.inp` handoff, live DFM checks, and 100k Monte Carlo tolerance stack-up.
- `calibr-ai`: add MCP server, lossless CST LSP, 3D visual diff, and IDF 3.0 ECAD sync.

### Changed

- `workspace`: require `cadr 0.3.1`.

### Removed

- `workspace`: drop unused `solvr` workspace dependency.

## [0.1.0] - 2026-12-06

### Added

- `workspace`: initial pure-Rust parametric CAD studio release (`calibr-model`, `calibr-sketch`, `calibr-features`, `calibr-step`, `calibr-io`, `calibr-draw`, `calibr-assembly`, `calibr-sim`, `calibr-ai`, `calibr-view`, `calibr`).

[Unreleased]: https://github.com/ml-rust/calibr/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/ml-rust/calibr/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/ml-rust/calibr/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/ml-rust/calibr/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/ml-rust/calibr/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/ml-rust/calibr/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/ml-rust/calibr/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/ml-rust/calibr/releases/tag/v0.1.0
