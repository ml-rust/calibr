<div align="center">

# calibr

<h3>Pure-Rust parametric 3D CAD, assembly, drawing, and FEA studio. Local-first, exact, and GPU-ready.</h3>

<p>
Parametric solid modeling, 2D constraint sketching, STEP AP214/AP242 interchange, manufacturing drawings, assemblies, and integrated finite-element simulation in Rust, built on <a href="https://github.com/ml-rust/cadr">cadr</a>, <a href="https://github.com/ml-rust/femr">femr</a>, <a href="https://github.com/ml-rust/solvr">solvr</a>, and <a href="https://github.com/ml-rust/numr">numr</a>.
</p>

<p>
  <a href="#crates"><strong>Crates</strong></a>
  ·
  <a href="#cli"><strong>CLI</strong></a>
  ·
  <a href="#backends"><strong>Backends</strong></a>
  ·
  <a href="#building-from-source"><strong>Build</strong></a>
</p>

<p>
  <a href="https://discord.gg/jBhFk9kHPg">
    <img src="https://img.shields.io/discord/1453357769720594543?label=Discord&logo=discord&logoColor=white&color=5865F2" alt="Join the Discord">
  </a>
</p>

<p>
  <a href="https://github.com/ml-rust/calibr/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/ml-rust/calibr/ci.yml?branch=main&label=ci" alt="CI status">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/github/license/ml-rust/calibr" alt="License">
  </a>
  <a href="https://github.com/ml-rust/calibr/stargazers">
    <img src="https://img.shields.io/github/stars/ml-rust/calibr?style=social" alt="GitHub stars">
  </a>
</p>

</div>

`calibr` is an open-source mechanical CAD and simulation studio in Rust. It pairs a local-first, Git-diffable parametric feature graph with exact B-Rep geometry, STEP AP214/AP242 interchange, 2D manufacturing drawings, assemblies, and native FEA with no C++ or cloud dependencies.

- Canonical `.calibr` text IR serves as the single source of truth across GUI edits, external editors, MCP tools, and CLI automation.
- Built on [cadr](https://github.com/ml-rust/cadr) (exact predicates, Radial-Edge B-Rep, NURBS, constraints, curved HLR), [femr](https://github.com/ml-rust/femr) (FEA), [solvr](https://github.com/ml-rust/solvr), and [numr](https://github.com/ml-rust/numr) (CPU, CUDA, and WebGPU compute).
- Enforces `unsafe_code = "forbid"` and zero-panic error handling across every crate in the workspace.

## Crates

| Crate | What it does |
| --- | --- |
| [`calibr-model`](crates/calibr-model) | Canonical parametric CST IR, multi-body/configuration feature DAG, and persistent topological naming |
| [`calibr-sketch`](crates/calibr-sketch) | 2D parametric constraint sketcher and planar half-edge profile extractor |
| [`calibr-features`](crates/calibr-features) | Multi-body 3D feature modeling (extrude, revolve, fillet, variable fillet, chamfer, shell, offset, NURBS sweep/loft, patterns, direct edits, sheet metal) |
| [`calibr-step`](crates/calibr-step) | Pure-Rust STEP AP214/AP242 (ISO 10303-21) reader, writer, and tolerant geometry healer |
| [`calibr-io`](crates/calibr-io) | Mesh (STL, 3MF, OBJ, glTF) and 2D vector (true-arc DXF, SVG) interchange |
| [`calibr-draw`](crates/calibr-draw) | Associative 2D manufacturing drawings, hole tables, cosmetic threads, GD&T/MBD, and PDF/A-2b + DXF export |
| [`calibr-assembly`](crates/calibr-assembly) | Instanced assembly DAG, `SE(3)` mate and kinematic motion solver, standard hardware library, interference checks, URDF export, and eBOM/mBOM |
| [`calibr-sim`](crates/calibr-sim) | Watertight Tet4/Tet10 meshing, `femr` FEA bridge, live GPU DFM linter, and Monte Carlo tolerance stack-up |
| [`calibr-ai`](crates/calibr-ai) | Local/BYOK MCP JSON-RPC 2.0 tool server, `.calibr` LSP server, 3D Git diff engine, and IDF 3.0 ECAD import |
| [`calibr-view`](crates/calibr-view) | Hardware-accelerated CAD viewport controller, CAD shading modes, SAH BVH sub-element picking, and 3D diff overlays |
| [`calibr-app`](crates/calibr-app) | Pure-Rust `dioxus-native` desktop studio with live 3D viewport, feature tree, interactive 2D sketcher, and inspector |
| [`calibr-cli`](crates/calibr-cli) | Headless CLI for regeneration, STEP conversion/healing, mass/DFM checks, drawings, FEA, and MCP |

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
| `fea` | Mesh solids and run linear static finite-element stress and displacement analysis |
| `mcp` | Serve the JSON-RPC 2.0 MCP tool router over stdio for a `.calibr` document |

## Backends

| Runtime | Feature | Precision | Notes |
| --- | --- | --- | --- |
| `CpuRuntime` | Default (`rayon`) or `--no-default-features` | `F64`, `F32` | Default backend |
| `CudaRuntime` | `cuda` | `F64`, `F32` | NVIDIA GPUs via `numr/cuda` |
| `WgpuRuntime` | `wgpu` | `F32` | Vulkan, Metal, and DirectX 12 via `numr/wgpu` |

## Building from Source

Requires Rust 1.95 or newer:

```bash
git clone https://github.com/ml-rust/calibr.git
cd calibr
cargo nextest run --workspace
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
