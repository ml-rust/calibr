<div align="center">

# calibr

<h3>Open-source parametric 3D CAD, assembly, sheet metal, 2D drawing, FEA, and CNC CAM studio in pure Rust.</h3>

<p>
  Local-first, Apache-2.0, zero <code>unsafe</code>, and GPU-ready. Built on
  <a href="https://github.com/ml-rust/cadr">cadr</a>,
  <a href="https://github.com/ml-rust/femr">femr</a>, and
  <a href="https://github.com/ml-rust/numr">numr</a>.
</p>

<p>
  <a href="#showcase"><strong>Showcase</strong></a>
  ·
  <a href="#what-works"><strong>Features</strong></a>
  ·
  <a href="#download"><strong>Download</strong></a>
  ·
  <a href="#crates"><strong>Crates</strong></a>
  ·
  <a href="#cli"><strong>CLI</strong></a>
  ·
  <a href="#building-from-source"><strong>Build</strong></a>
</p>

<p>
  <a href="https://github.com/ml-rust/calibr/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/ml-rust/calibr/ci.yml?branch=main&label=CI" alt="CI status">
  </a>
  <a href="https://github.com/ml-rust/calibr/releases/latest">
    <img src="https://img.shields.io/github/v/release/ml-rust/calibr?label=release" alt="Latest release">
  </a>
  <a href="https://crates.io/crates/calibr">
    <img src="https://img.shields.io/crates/v/calibr.svg" alt="crates.io">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/github/license/ml-rust/calibr" alt="License: Apache-2.0">
  </a>
  <a href="https://discord.gg/jBhFk9kHPg">
    <img src="https://img.shields.io/discord/1453357769720594543?label=Discord&logo=discord&logoColor=white&color=5865F2" alt="Join the Discord">
  </a>
  <a href="https://github.com/ml-rust/calibr/stargazers">
    <img src="https://img.shields.io/github/stars/ml-rust/calibr?style=social" alt="GitHub stars">
  </a>
</p>

<p>
  <img src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/showcase/A01_dark_bracket.png" alt="Calibr Studio — Parametric 3D CAD workspace" width="100%">
</p>
<p><em>Calibr Studio: exact B-Rep parametric modeling, live feature tree, and hardware-accelerated CAD shading in a single pure-Rust binary.</em></p>

</div>

## Showcase

<table>
  <tr>
    <td align="center" width="50%">
      <img src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/showcase/A13_dark_sim_fea.png" alt="Integrated FEA Von Mises stress contours and colorbar" width="100%"><br>
      <strong>Integrated FEA &amp; Multiphysics</strong> — Tet4/Tet10 static, modal, thermal, buckling, J2 elastoplastic, contact, and immersed GPU FCM
    </td>
    <td align="center" width="50%">
      <img src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/showcase/A11_light_drawing.png" alt="Associative 2D ISO A3 multi-view engineering drawing" width="100%"><br>
      <strong>Associative 2D Drawings</strong> — Analytic HLR multi-view projections, ISO/ASME GD&amp;T, hole tables, and PDF/A-2b + DXF export
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/showcase/A10_dark_assembly.png" alt="Multi-part assembly with mates and socket-head cap screws" width="100%"><br>
      <strong>Assemblies &amp; MBD</strong> — Instanced SE(3) mates, interference checks, standard fasteners, RK4 dynamics, and eBOM/mBOM
    </td>
    <td align="center" width="50%">
      <img src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/showcase/A12_dark_sheet_metal.png" alt="Sheet metal U-bracket with analytical 90-degree bends" width="100%"><br>
      <strong>Sheet Metal &amp; Weldments</strong> — Base/edge flanges, hems, jogs, K-factor unfold/flat patterns, and structural steel frames
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/showcase/A14_light_maker.png" alt="Maker mode with primitives, holes, and light theme" width="100%"><br>
      <strong>Maker &amp; 3D Print Mode</strong> — Primitives, Solid/Hole booleans, Group/Align, watertight STL/3MF export, and live DFM checks
    </td>
    <td align="center" width="50%">
      <img src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/showcase/A15_dark_realistic_pbr.png" alt="Studio PBR viewport with ACES tone mapping and HDRI lighting" width="100%"><br>
      <strong>Studio PBR Viewport</strong> — Cook-Torrance GGX, 4-preset HDRI IBL, ACES tone mapping, 16-tap depth SSAO, and 4x MSAA
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/showcase/A16_dark_mold_draft.png" alt="3-zone signed Mold Draft Map with parting line and tooling inspector" width="100%"><br>
      <strong>Mold Tooling &amp; Draft Map</strong> — Pull-direction 3-zone draft shading (core/marginal/cavity), ray-cast undercut detection, and parting-line extraction
    </td>
    <td align="center" width="50%">
      <img src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/showcase/A17_dark_class_a_zebra.png" alt="Class-A C2 NURBS surface with Zebra stripes and 3D curvature comb" width="100%"><br>
      <strong>Class-A Surfacing</strong> — Smooth C2/G2 NURBS lofts/sweeps/fills, Zebra reflections, 3D curvature combs, and per-edge G0/G1/G2 continuity reports
    </td>
  </tr>
</table>

*All screenshots are captured automatically in CI at `2.0x` HiDPI on the [`screenshots`](https://github.com/ml-rust/calibr/tree/screenshots) branch.*

## What Works

- **Pure-Rust exact kernel**: Built on [cadr](https://github.com/ml-rust/cadr) with adaptive Shewchuk + exact rational predicates, Radial-Edge B-Rep, NURBS, Catmull-Clark SubD -> watertight NURBS solid, analytic quadric/NURBS mesh-to-B-Rep, and curved HLR. Zero C++ or OCCT dependencies.
- **Parametric modeling & Git-diffable IR**: Lossless `.calibr` text CST serves as the single source of truth across GUI edits, external editors, CLI, and AI automation, backed by `redb`/`rkyv` incremental caching and persistent topological naming (PTN).
- **Integrated simulation & DFM**: Built on [femr](https://github.com/ml-rust/femr) and [numr](https://github.com/ml-rust/numr) (CPU/CUDA/WebGPU) for Tet4/Tet10 static, modal, thermal, buckling, J2 elastoplastic, contact, SIMP topology optimization, immersed GPU FCM, live DFM linting, and Monte Carlo tolerance stack-up.
- **Multi-axis CNC CAM**: 2.5D adaptive pockets, contours, drilling, 3+2 indexed positioning (`G68.2` / `CYCLE800`), 5-axis finishing, lathe turning, `numr` dexel gouge verification, and 5 G-code post-processors.
- **Interchange & 3D printing**: STEP AP214/AP242 with semantic GD&T PMI (`EntityAnchor`), tolerant vendor healing, watertight STL/3MF/OBJ/glTF, true-arc DXF, SVG, PDF/A-2b, URDF, and IDF 3.0 ECAD.
- **Memory-safe & deterministic**: Enforces `unsafe_code = "forbid"`, zero-panic Clippy lints, and deterministic `BTreeMap`/`BTreeSet` ordering across every crate.

## Download

Pre-built binaries for Linux, macOS, and Windows are published on [GitHub Releases](https://github.com/ml-rust/calibr/releases/latest).

Or install the headless CLI from crates.io:

```sh
cargo install calibr-cli
```

## Crates

| Crate | What it does |
| --- | --- |
| [`calibr-model`](crates/calibr-model) | Lossless `.calibr` CST IR, multi-body/configuration DAG, PTN resolver, and `redb`/`rkyv` cache |
| [`calibr-sketch`](crates/calibr-sketch) | 2D parametric constraint sketcher, OSNAP/Ortho, freehand NURBS scribble, and planar profile extractor |
| [`calibr-features`](crates/calibr-features) | Multi-body 3D ops (extrude, revolve, fillet, variable fillet, chamfer, shell, draft, rib, thread, NURBS sweep/loft, patterns, direct edit, sheet metal) |
| [`calibr-step`](crates/calibr-step) | Pure-Rust STEP AP214/AP242 (ISO 10303-21) reader, writer, tolerant healer, and AnyCAD PTN rebinding |
| [`calibr-io`](crates/calibr-io) | STEP AP242 GD&T PMI, STL, 3MF, OBJ, glTF/GLB, true-arc DXF, and SVG interchange |
| [`calibr-draw`](crates/calibr-draw) | Associative 2D drawings, ISO/ASME GD&T FCFs, disk XREFs with hot-reload, hole tables, and PDF/A-2b + DXF export |
| [`calibr-assembly`](crates/calibr-assembly) | Instanced assembly DAG, `SE(3)` mates, AutoDrop standard hardware, interference checks, URDF, and eBOM/mBOM |
| [`calibr-frame`](crates/calibr-frame) | Structural steel weldments, miter/cope end treatments, and cut-list BOMs |
| [`calibr-accel`](crates/calibr-accel) | Design accelerators (VDI 2230 bolts, shafts, ISO 281 bearings, Wahl springs, involute gears) and design rules |
| [`calibr-sim`](crates/calibr-sim) | Watertight Tet4/Tet10 mesher, sparse `numr`/`femr` FEA (static/modal/thermal/buckling/J2/contact), GPU FCM, DFM linter, and tolerance stack-up |
| [`calibr-mbd`](crates/calibr-mbd) | RK4 rigid-body dynamics, joint reaction export to FEA, and collision-aware exploded storyboards |
| [`calibr-cam`](crates/calibr-cam) | 2.5D, 3+2 indexed, 5-axis, and lathe toolpaths, `numr` dexel gouge checking, and Fanuc/Haas/Siemens/LinuxCNC/GRBL posts |
| [`calibr-ai`](crates/calibr-ai) | `.calibr` LSP server, 3D semantic `ModelDiff`, IDF 3.0 ECAD sync, and AI tool router |
| [`calibr-view`](crates/calibr-view) | Hardware-accelerated `wgpu` CAD viewport (PBR, HDRI IBL, SSAO, 4x MSAA, 6-plane section caps, FEA contours, SAH BVH picking) |
| [`calibr-app`](crates/calibr-app) | Pure-Rust desktop studio (`wgpu` + `dioxus-native`) with 5 workspace profiles, bundled `Inter`/`JetBrainsMono` fonts, and native OS dialogs |
| [`calibr-cli`](crates/calibr-cli) | Headless CLI (`new`, `regen`, `mass`, `diff`, `check`, `convert`, `heal`, `draw`, `dfm`, `fea`, `cam`, `accel`, `mcp`) |

## CLI

| Subcommand | Purpose |
| --- | --- |
| `new` | Create a starter parametric `.calibr` document |
| `regen` | Regenerate B-Rep solids and report topology and canonical digest |
| `mass` | Compute per-body and combined mass properties |
| `diff` | Compare parameters, features, mass deltas, and digests between two `.calibr` files |
| `check` | Check syntax, DAG acyclicity, full regen, manifold topology, and volume |
| `convert` | Convert between `.calibr`, STEP (`.step`/`.stp`), and meshes (`.stl`/`.obj`/`.glb`/`.3mf`) |
| `heal` | Import STEP with tolerant healing, re-export AP242 STEP, and report repairs |
| `draw` | Generate associative 2D manufacturing drawings (PDF/A-2b and DXF) |
| `dfm` | Run manufacturability linting (wall thickness, draft, hole depth, radii) |
| `fea` | Mesh solids and run static, modal, thermal, elastoplastic, or contact FEA (`--study`, `--preconditioner`, `--backend`) |
| `cam` | Generate 2.5D or 3+2 indexed CNC toolpaths, verify dexel gouges, and emit G-code |
| `accel` | Run mechanical engineering calculators (bolts, shafts, bearings, springs, gears) |

## Backends

| Runtime | Feature | Precision | Notes |
| --- | --- | --- | --- |
| `CpuRuntime` | Default (`rayon`) or `--no-default-features` | `F64`, `F32` | Default backend |
| `CudaRuntime` | `cuda` | `F64`, `F32` | NVIDIA GPUs via `numr/cuda` |
| `WgpuRuntime` | `wgpu` | `F32` | Vulkan, Metal, and DirectX 12 via `numr/wgpu` |

## Building from Source

Requires Rust 1.95 or newer:

```sh
git clone https://github.com/ml-rust/calibr.git
cd calibr
cargo nextest run --workspace
cargo run --release -p calibr-app
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
