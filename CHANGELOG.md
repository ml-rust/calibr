# Changelog

All notable changes to `calibr` are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
`calibr` uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2026-12-06

- `calibr-view`, `calibr-app`: add zero-readback `wgpu` viewport (`WgpuViewportPipeline::render_to_texture_view`), Cook-Torrance GGX + ACES + HDRI IBL + SSAO (`ShadingMode::RealisticPbr`), cached `SceneBvh`, real Undo/Redo, editable `Ctrl+1` Inspector, OS I/O & WAL recovery, 5 Workspace Profiles, Drafting 2D bar, Maker Shape Bin, and Paper-Space layout tabs.
- `calibr-sim`, `calibr-mbd`, `calibr-cam`: switch to device-resident `numr 1.1` sparse CG and shift-invert modal/buckling, add contact/friction, bolt preload, 3D beam & DKT shell, `J2` elastoplasticity, `calibr-mbd` RK4 dynamics + helical storyboards, and `calibr-cam` 2.5D/5-axis/lathe toolpaths + dexel gouge verification + G-code post-processors.
- `calibr-features`, `calibr-frame`, `calibr-accel`: add Maker primitives (`Sphere`/`Cone`/`Torus`/`Wedge`/`Prism`/`Text3d`, `Solid`/`Hole`, `Group`/`Align`/`DropToWorkplane`), drafted/thin/asymmetric/`UpToFace` extrude, tapped holes, tangent-chain fillets, Sheet Metal v2 (`unbend -> cut -> rebend`), `ModelStore` incremental regen cache, `calibr-frame` structural weldments, and `calibr-accel` rules + calculators.
- `calibr-model`, `calibr-step`, `calibr-assembly`, `calibr-sketch`, `calibr-draw`, `calibr-io`, `calibr-ai`: add CST assembly & `ExternalLink` directives, nested `NAUO` STEP + AnyCAD Hungarian PTN rebinding, ASME/DIN Content Center AutoDrop + shrinkwrap simplify, `F3` OSNAP/`F8` Ortho, layers/blocks/Scribble NURBS, PDF arrowheads/UTF-8/`TextNote`/`MultiLeader`/`XrefSheet`, SVG import, DXF tables/blocks, glTF 2.0 PBR, and sandboxed macro runner.

## [0.3.0] - 2026-12-06

- `calibr-app`: migrate desktop studio to `dioxus-native`, `blitz-dom`/`blitz-paint` (`custom-widget`), and `anyrender_vello_gpu`/`anyrender_vello_cpu` with 7 workspace modes and dual-theme CSS design system.
- `calibr-sim`: replace dense `O(n_dof^2)` FEA/FCM assembly with CSR sparse SSOR-PCG (`131x` NAFEMS LE10 speedup, 11,700-DOF scaling), lift mesher (`128^3`) and DFM (`2,048` points, `5x5` NURBS UV) caps; verified CUDA builds/tests on NVIDIA L4 (`sm_89`).
- `calibr-features`: add `DatumPlane`/`DatumAxis`/`DatumPoint`, `Draft`, `Rib`, `HelixThread`, loft `guides`, CST-wired sheet metal (`SheetBaseFlange`, `SheetEdgeFlange`, `SheetHem`, `SheetJog`), cylindrical `OffsetFace`, and fillet/chamfer `DeleteFace` healing.
- `calibr-sketch`, `calibr-view`: add `Ellipse`, `Slot`, and `Polygon` segments, NURBS `Tangent`/`EqualLength`, sketch overlays, and interaction-style `NavPreset` bindings.
- `calibr-step`, `calibr-draw`, `calibr-assembly`, `calibr-ai`, `calibr-cli`: add STEP extruded/revolved/offset/pcurve/AP242 PMI, multi-page PDF/A-2b with BOM/weld/surface-finish callouts, `Slot`/`Cam`/`Screw`/`Width`/`Symmetric` mates and kinematic motion, real sketch extraction in MCP/diff, and CLI `--backend` / flexible FEA BC flags.

## [0.2.0] - 2026-12-06

- `calibr-features`: add `Shell`, `OffsetSolid`, `VariableFillet`, `NurbsSweep`, and `NurbsLoft` parametric features backed by `cadr 0.4` with semantic PTN history.
- `calibr-cli`: add `draw` (SVG/DXF/PDF-A-2b), `dfm`, `fea` (Tet10 static + MSH 4.1 / `.inp` export), and `mcp` (JSON-RPC 2.0 `--call` and `--stdio`) subcommands.
- `workspace`: upgrade `cadr` dependency to `0.4`.

## [0.1.1] - 2026-12-06

- `calibr-sim`: add curved `Tet10` FEA (static, modal, thermal, buckling), immersed Finite Cell Method, SIMP topology optimization, Gmsh MSH 4.1 / CalculiX `.inp` handoff, live DFM checks, and 100k Monte Carlo tolerance stack-up.
- `calibr-ai`: add MCP server, lossless CST LSP, 3D visual diff, and IDF 3.0 ECAD sync.
- `workspace`: require `cadr 0.3.1` and drop unused `solvr` workspace dependency.

## [0.1.0] - 2026-12-06

- `workspace`: initial pure-Rust parametric CAD studio release (`calibr-model`, `calibr-sketch`, `calibr-features`, `calibr-step`, `calibr-io`, `calibr-draw`, `calibr-assembly`, `calibr-sim`, `calibr-ai`, `calibr-view`, `calibr`).

[Unreleased]: https://github.com/ml-rust/calibr/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/ml-rust/calibr/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/ml-rust/calibr/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/ml-rust/calibr/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/ml-rust/calibr/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/ml-rust/calibr/releases/tag/v0.1.0
