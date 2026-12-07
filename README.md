<div align="center">

# calibr

<h3>Free, open-source 3D CAD, simulation, 2D drawings, and CNC CAM.</h3>

<p>
  Design parts and assemblies, check strength before you build, prepare 3D prints, generate shop drawings, and export G-code — locally on your machine with no subscriptions and no cloud lock-in.
</p>

<p>
  <a href="#download"><strong>Download</strong></a>
  ·
  <a href="#what-you-can-do"><strong>What You Can Do</strong></a>
  ·
  <a href="#showcase"><strong>Showcase</strong></a>
  ·
  <a href="#quick-guides"><strong>Quick Guides</strong></a>
  ·
  <a href="#supported-formats"><strong>File Formats</strong></a>
  ·
  <a href="#for-developers"><strong>Developers</strong></a>
</p>

<p>
  <a href="https://github.com/ml-rust/calibr/releases/latest">
    <img src="https://img.shields.io/github/v/release/ml-rust/calibr?label=Download&color=2563eb" alt="Download latest release">
  </a>
  <a href="https://github.com/ml-rust/calibr/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/ml-rust/calibr/ci.yml?branch=main&label=CI" alt="CI status">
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

</div>

## Download

Grab a pre-built release for **Windows**, **macOS**, or **Linux** from [GitHub Releases](https://github.com/ml-rust/calibr/releases/latest):

- **Windows**: Per-user installer (`.exe`, no admin rights needed) or portable `.zip`.
- **macOS**: `.dmg` disk image for Apple Silicon and Intel Macs.
- **Linux**: `.deb` package (with desktop launcher and `.calibr` file association) or `.tar.gz`.

## What You Can Do

- **Model 3D parts & assemblies**: Sketch with constraints, push/pull faces, fillet, chamfer, shell, thread, pattern, and assemble moving parts with interference checks.
- **Test before you build**: Pick a real material (Aluminum, Steel, Titanium, Rubber, or 3D-printed PLA/PETG/ABS) and run stress, thermal, vibration, or mechanism contact checks right inside the app.
- **Prepare 3D prints & clean 3D scans**: Import noisy `.stl` scans, move/scale/smooth/cut them, check thin walls, export watertight `.stl`/`.3mf`, or convert scans into editable **STEP** and **IGES** files.
- **Create Class-A surfaces & check molds**: Build smooth curved housings, inspect reflections with Zebra stripes and curvature combs, check mold draft angles and undercuts, and knit surfaces into watertight solids.
- **Generate 2D drawings & CNC G-code**: Turn 3D parts into dimensioned ISO/ASME shop drawings (PDF & DXF), unfold sheet-metal flat patterns, and generate verified 2.5D/3+2/5-axis CNC toolpaths.
- **Use the built-in AI Copilot safely**: Ask the Copilot to check drawings for missing callouts, explain why a sketch won't constrain, or preview a design edit in 3D before you approve it — every edit reverts with one `Ctrl+Z`.

## Showcase

<table>
  <tr>
    <td align="center" width="50%">
      <img src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/showcase/A13_dark_sim_fea.png" alt="Stress and thermal simulation with Von Mises colorbar" width="100%"><br>
      <strong>Built-In Stress &amp; Thermal Simulation</strong> — Check weak spots and safety factors on real metals and 3D-printed plastics
    </td>
    <td align="center" width="50%">
      <img src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/showcase/A11_light_drawing.png" alt="2D multi-view engineering drawing sheet" width="100%"><br>
      <strong>2D Shop Drawings</strong> — Multi-view projections, dimensions, GD&amp;T callouts, title blocks, and PDF/DXF export
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/showcase/A10_dark_assembly.png" alt="Multi-part mechanical assembly with bolts" width="100%"><br>
      <strong>Assemblies &amp; Hardware</strong> — Mate parts together, drop standard bolts, check clearances, and export a BOM
    </td>
    <td align="center" width="50%">
      <img src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/showcase/A12_dark_sheet_metal.png" alt="Sheet metal U-bracket with bends and mounting holes" width="100%"><br>
      <strong>Sheet Metal &amp; Flat Patterns</strong> — Design bent brackets and enclosures and unfold them for laser cutting
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/showcase/A14_light_maker.png" alt="Maker mode for 3D printing in light theme" width="100%"><br>
      <strong>Maker &amp; 3D Print Mode</strong> — Drop shapes and holes, group/align, check wall thickness, and send to your slicer
    </td>
    <td align="center" width="50%">
      <img src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/showcase/A15_dark_realistic_pbr.png" alt="Realistic studio lighting preview" width="100%"><br>
      <strong>Realistic Studio Preview</strong> — Inspect finishes and lighting live on your GPU
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/showcase/A16_dark_mold_draft.png" alt="Mold draft angle map with parting line" width="100%"><br>
      <strong>Mold Draft &amp; Undercut Check</strong> — See core, cavity, and marginal draft zones plus parting lines for injection molding
    </td>
    <td align="center" width="50%">
      <img src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/showcase/A17_dark_class_a_zebra.png" alt="Smooth Class-A surface with Zebra reflection stripes and curvature comb" width="100%"><br>
      <strong>Class-A Surfacing</strong> — Inspect reflection flow with Zebra stripes, curvature combs, and edge continuity checks
    </td>
  </tr>
</table>

## Quick Guides

### 1. Design a Part for 3D Printing
1. Open **Calibr** and pick **Part** or **Maker** from the Start Hub.
2. Sketch a profile (or drop basic shapes and holes), drag faces to size, and add fillets.
3. Click **DFM** to flag thin walls or steep overhangs before printing.
4. Click **Send to Slicer** (or export **3MF** / **STL**) to print.

### 2. Convert a 3D Scan (`.stl`) to Editable CAD (`.step` / `.iges`)
1. Drag and drop your `.stl` scan into the viewport.
2. Use the **Mesh** toolbar to **Move**, **Scale**, **Smooth**, **Plane Cut**, **Repair**, or **Decimate**.
3. Click **Convert to B-Rep** to fit clean planes, cylinders, cones, spheres, tori, and smooth surfaces.
4. Export directly to **STEP** (`.step`) or **IGES** (`.igs`).

### 3. Check Mold Draft & Class-A Surface Quality
1. Open the **Automotive Side-Mirror Housing** sample from the Start Hub (or import your own `.step`/`.igs`).
2. Switch to **Zebra** and toggle **Combs** to verify smooth reflections across curved blends.
3. Click **Mold Draft**, pick your pull direction (`+Z`, `+X`, `+Y`), and set your minimum draft angle (`2.0°`) to highlight core, cavity, marginal bands, and undercuts.
4. Export **STEP** along with the tooling review summary.

### 4. Ask the Built-In Copilot
Click **Copilot** in the top bar (or press `Ctrl+K`) to run one-click playbooks:
- **Pre-Release Drawing Review**: Finds dangling dimensions, mismatched hole callouts, and blank title-block fields.
- **Sketch & Rebuild Tutor**: Explains why a sketch won't constrain or why a feature failed, and previews a fix.
- **Tooling & DFM Review**: Summarizes surface gaps, draft issues, and undercuts before handoff.

## Supported Formats

- **CAD Solids & Surfaces**: `.calibr` (Git-friendly text), STEP (`.step`/`.stp`), IGES (`.igs`/`.iges`), FreeCAD (`.FCStd`), Rhino (`.3dm`)
- **3D Printing & Meshes**: STL (`.stl`), 3MF (`.3mf`), OBJ (`.obj`), glTF/GLB (`.glb`)
- **2D Drawings & Electronics**: DXF (`.dxf`), SVG (`.svg`), PDF/A-2b (`.pdf`), KiCad (`.kicad_pcb`), IDF 3.0 (`.emn`/`.emp`)
- **Manufacturing & Robotics**: CNC G-code (Fanuc, Haas, Siemens, LinuxCNC, GRBL), URDF

## For Developers

`calibr` is written in 100% pure Rust (`unsafe_code = "forbid"`, Apache-2.0) on [cadr](https://github.com/ml-rust/cadr), [femr](https://github.com/ml-rust/femr), [cfdr](https://github.com/ml-rust/cfdr), [matlr](https://github.com/ml-rust/matlr), [numr](https://github.com/ml-rust/numr), and [axp](https://github.com/ml-rust/axp).

```sh
git clone https://github.com/ml-rust/calibr.git
cd calibr
cargo run --release -p calibr-app
```

<details>
<summary><strong>CLI commands, workspace crates, and GPU backends</strong></summary>

### CLI (`cargo install calibr-cli`)

| Subcommand | Purpose |
| --- | --- |
| `new` / `regen` / `check` | Create, regenerate, and validate `.calibr` models |
| `mass` / `diff` | Compute mass properties and compare two `.calibr` revisions |
| `convert` / `heal` | Convert between `.calibr`, STEP, IGES, STL, 3MF, OBJ, and GLB (including scan-to-STEP/IGES) |
| `draw` | Generate 2D shop drawings (PDF/A-2b and DXF) |
| `dfm` / `fea` | Run DFM linting and static, modal, thermal, buckling, elastoplastic, hyperelastic, orthotropic, contact, or thermo-mechanical FEA |
| `mbd` / `cfd` | Run rigid-body contact/IPC simulations (`--preset coin-sorter`) and 1D pipe, Aero VLM, or 3D LBM fluid checks |
| `cam` / `accel` | Generate 2.5D or 3+2 indexed CNC G-code and run mechanical design calculators |
| `axp` / `mcp` | Serve the embedded AXP / MCP agent interface |

### Workspace Crates

| Crate | Role |
| --- | --- |
| [`calibr-model`](crates/calibr-model) | Lossless `.calibr` CST IR, configurations, PTN, and `redb`/`rkyv` cache |
| [`calibr-sketch`](crates/calibr-sketch) | 2D constraint solver, OSNAP/Ortho, freehand NURBS, profile extraction |
| [`calibr-features`](crates/calibr-features) | Parametric solid, surface, sheet-metal, and direct-edit features (90-part kernel oracle) |
| [`calibr-step`](crates/calibr-step) | STEP AP214/AP242 reader, writer, tolerant healer, and AnyCAD PTN rebinding |
| [`calibr-io`](crates/calibr-io) | IGES 5.3, STEP PMI, STL, 3MF, OBJ, glTF, DXF, SVG, `.FCStd`, `.3dm`, `.kicad_pcb` |
| [`calibr-draw`](crates/calibr-draw) | Associative 2D drawings, GD&T FCFs, disk XREFs, hole tables, PDF/A-2b & DXF |
| [`calibr-assembly`](crates/calibr-assembly) | Instanced assemblies, `SE(3)` mates, standard fasteners, interference, URDF, BOM |
| [`calibr-frame`](crates/calibr-frame) | Structural weldments and cut-list BOMs |
| [`calibr-accel`](crates/calibr-accel) | Bolts, shafts, bearings, springs, gears, and design rules |
| [`calibr-sim`](crates/calibr-sim) | Tet4/Tet10 mesher, sparse FEA, nonlinear/orthotropic/thermo-mech, GPU FCM, DFM, mold tooling |
| [`calibr-mbd`](crates/calibr-mbd) | RK4 dynamics, `SE(3)` contact & Rigid-Body IPC, exploded storyboards |
| [`calibr-cam`](crates/calibr-cam) | 2.5D, 3+2 indexed, 5-axis, lathe toolpaths, dexel gouge check, 5 G-code posts |
| [`calibr-ai`](crates/calibr-ai) | Typed `CadCommand` bus, LSP server, 3D `ModelDiff`, IDF 3.0 ECAD |
| [`calibr-axp`](crates/calibr-axp) | In-process zero-wasmtime `axp 0.1` host, drawing/tooling review, sketch tutor |
| [`calibr-view`](crates/calibr-view) | `wgpu` CAD viewport (PBR, HDRI, SSAO, 4x MSAA, 3-zone Draft Map, Zebra, FEA contours, gizmos) |
| [`calibr-app`](crates/calibr-app) | Native desktop studio (`wgpu` + `dioxus-native`) |
| [`calibr-cli`](crates/calibr-cli) | Headless automation CLI |

### Compute Backends

| Runtime | Feature | Precision |
| --- | --- | --- |
| `CpuRuntime` | Default (`rayon`) | `F64`, `F32` |
| `CudaRuntime` | `cuda` | `F64`, `F32` |
| `WgpuRuntime` | `wgpu` | `F32` (Vulkan, Metal, DX12) |

</details>

## License

Apache License 2.0. See [LICENSE](LICENSE).
