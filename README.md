<div align="center">

# calibr

<h3>Free, open-source 3D CAD, simulation, 2D drawings, and CNC CAM.</h3>

<p>
  Design parts and assemblies, check strength before you build, prepare 3D prints, generate shop drawings, and export G-code — locally on your machine with no subscriptions and no cloud lock-in.
</p>

<p>
  <a href="https://ml-rust.github.io/calibr/"><strong>Try Live in Browser</strong></a>
  ·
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
  <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/bracket-hero.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/light/bracket-hero.png"><img alt="Calibr Studio — Parametric 3D CAD workspace" src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/bracket-hero.png" width="100%"></picture>
</p>

</div>

## Download

Grab a pre-built release for **Windows**, **macOS**, or **Linux** from [GitHub Releases](https://github.com/ml-rust/calibr/releases/latest):

- **Windows**: Per-user installer (`.exe`, no admin rights needed) or portable `.zip`.
- **macOS**: `.dmg` disk image for Apple Silicon and Intel Macs.
- **Linux**:
  - `.AppImage`: runs on most distributions without installing. Make it executable, then double-click it or run `./calibr-*.AppImage`. Add `--cli` to run the command-line tool, for example `./calibr-*.AppImage --cli --version`.
  - `.deb` package for Debian and Ubuntu (with desktop launcher and `.calibr` file association), or `.tar.gz`.

Calibr uses your graphics card through Vulkan, Metal, or DirectX. On Linux, keep your graphics drivers up to date.

### First launch

Files with `-unsigned` in the name are not signed by a verified publisher yet, so your system asks you to confirm the first time:

- **macOS**: Right-click Calibr in Applications and choose **Open**, then **Open** again. On macOS 15 or later, open the app once, then go to **System Settings → Privacy & Security** and click **Open Anyway**.
- **Windows**: If SmartScreen says "Windows protected your PC", click **More info**, then **Run anyway**.

You only need to do this once.

### Check your download

Each release has a `SHA256SUMS.txt` file. To check a file, download it into the same folder as `SHA256SUMS.txt` and run:

- **Linux**: `sha256sum --check --ignore-missing SHA256SUMS.txt`
- **macOS**: `shasum -a 256 --check --ignore-missing SHA256SUMS.txt`
- **Windows (PowerShell)**: `Get-FileHash .\calibr-*-setup*.exe -Algorithm SHA256`, then compare the hash with the matching line in `SHA256SUMS.txt`.

The line for your file must end in `OK`. To confirm a file was built by this repository's release workflow, run `gh attestation verify <file> --repo ml-rust/calibr` with the [GitHub CLI](https://cli.github.com/). When a Linux package has a matching `.asc` file, check it with `gpg --import calibr-linux-signing-key.asc`, then `gpg --verify <file>.asc <file>`.

## What You Can Do

- **Model 3D parts & assemblies**: Sketch with constraints, push/pull faces, fillet, chamfer, shell, thread, pattern, and assemble moving parts with interference checks.
- **Test before you build**: Pick a real material (Aluminum, Steel, Titanium, Rubber, or 3D-printed PLA/PETG/ABS) and run stress, thermal, vibration, or mechanism contact checks right inside the app.
- **Prepare 3D prints & clean 3D scans**: Import noisy `.stl` scans, move/scale/smooth/cut them, check thin walls, export watertight `.stl`/`.3mf`, or convert scans into editable **STEP** and **IGES** files.
- **Create Class-A surfaces & check molds**: Build smooth curved housings, inspect reflections with Zebra stripes and curvature combs, check mold draft angles and undercuts, and knit surfaces into watertight solids.
- **Generate 2D drawings & CNC G-code**: Turn 3D parts into dimensioned ISO/ASME shop drawings (PDF & DXF), unfold sheet-metal flat patterns, and generate verified 2.5D/3+2/5-axis CNC toolpaths.
- **Use the built-in AI Assistant safely**: Ask the Assistant to check drawings for missing callouts, explain why a sketch won't constrain, or preview a design edit in 3D before you approve it — every edit reverts with one `Ctrl+Z`.

## Showcase

Run the browser WebAssembly sandbox at **[Try Live in Browser](https://ml-rust.github.io/calibr/)**, or inspect the dark/light views below.

| 2D Sketch & Constraints | Direct Face Push/Pull & 3D Gizmo |
| --- | --- |
| <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/sketch-constraints.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/light/sketch-constraints.png"><img alt="2D parametric sketch workbench with constraints and dimensions" src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/sketch-constraints.png" width="100%"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/direct-edit.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/light/direct-edit.png"><img alt="Direct face push/pull and 3D gizmo editing" src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/direct-edit.png" width="100%"></picture> |
| **Section Plane & Exact Measurement** | **Parameter Family Tables & Configurations** |
| <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/section-measure.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/light/section-measure.png"><img alt="Live section plane and exact CAD measurement probes" src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/section-measure.png" width="100%"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/configurations.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/light/configurations.png"><img alt="Parameter family tables and part configurations" src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/configurations.png" width="100%"></picture> |
| **Assemblies & Hardware Mates** | **Assembly Exploded View** |
| <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/assembly-mates.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/light/assembly-mates.png"><img alt="Multi-part mechanical assembly with mates and bolts" src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/assembly-mates.png" width="100%"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/assembly-exploded.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/light/assembly-exploded.png"><img alt="Exploded view of multi-part mechanical assembly" src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/assembly-exploded.png" width="100%"></picture> |
| **2D Shop Drawings** | **Sheet Metal & Flat Patterns** |
| <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/drawing-sheet.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/light/drawing-sheet.png"><img alt="2D multi-view engineering drawing sheet with GD&T callouts" src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/drawing-sheet.png" width="100%"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/sheet-metal.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/light/sheet-metal.png"><img alt="Sheet metal U-bracket with bends and flat pattern" src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/sheet-metal.png" width="100%"></picture> |
| **STEP / CAD Import & Topology Healing** | **Built-In Stress & Thermal FEA** |
| <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/step-heal.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/light/step-heal.png"><img alt="STEP import and B-Rep topology healing diagnostics" src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/step-heal.png" width="100%"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/sim-fea.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/light/sim-fea.png"><img alt="Stress and thermal simulation with Von Mises colorbar" src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/sim-fea.png" width="100%"></picture> |
| **Mold Draft & Undercut Check** | **Class-A Surfacing (Zebra & Combs)** |
| <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/mold-draft.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/light/mold-draft.png"><img alt="Mold draft angle map with parting line" src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/mold-draft.png" width="100%"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/class-a-zebra.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/light/class-a-zebra.png"><img alt="Smooth Class-A surface with Zebra reflection stripes and curvature comb" src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/class-a-zebra.png" width="100%"></picture> |
| **Maker & 3D Print Mode** | **Realistic PBR Materials & Lighting** |
| <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/maker-shapes.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/light/maker-shapes.png"><img alt="Maker mode for 3D printing with shape library" src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/maker-shapes.png" width="100%"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/realistic-pbr.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/light/realistic-pbr.png"><img alt="Realistic PBR studio lighting preview" src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/realistic-pbr.png" width="100%"></picture> |
| **AI Assistant Chat & Patch Preview** | **BYOK Assistant Settings** |
| <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/assistant-chat.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/light/assistant-chat.png"><img alt="Built-in AI Assistant chat with patch preview" src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/assistant-chat.png" width="100%"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/assistant-settings.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/light/assistant-settings.png"><img alt="BYOK AI Assistant provider settings" src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/assistant-settings.png" width="100%"></picture> |
| **Start Hub & Interactive Onboarding** | **Parametric 3D CAD Workspace** |
| <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/start-hub.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/light/start-hub.png"><img alt="Start Hub with templates, curated samples, interactive tutorials, and recent files" src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/start-hub.png" width="100%"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/bracket-hero.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/light/bracket-hero.png"><img alt="Calibr Studio — Parametric 3D CAD workspace" src="https://raw.githubusercontent.com/ml-rust/calibr/screenshots/dark/bracket-hero.png" width="100%"></picture> |

### Showcase Demos (`calibr-demo record`) & Web Sandbox

Record deterministic 1440p60 MP4 or MKV walkthroughs, step PNGs, captions, and Markdown guides with `calibr-demo record`:

| Trajectory | Scenario |
| --- | --- |
| [`scenarios/tutorials/mounting_bracket_1440p60.trajectory.json`](scenarios/tutorials/mounting_bracket_1440p60.trajectory.json) | 6061-T6 mounting bracket sketch, 3D features, linear static FEA, and four-view HLR drawing |
| [`scenarios/tutorials/ai_closed_loop_optimize_1440p60.trajectory.json`](scenarios/tutorials/ai_closed_loop_optimize_1440p60.trajectory.json) | Cantilever baseline FEA, Assistant safety-factor optimization, staged patch approval, and drawing inspection |
| [`scenarios/tutorials/assembly_motion_explode_1440p60.trajectory.json`](scenarios/tutorials/assembly_motion_explode_1440p60.trajectory.json) | Mounting bracket assembly, ISO 4762 M8 fastener mate, interference check, rigid-body dynamics, and exploded view |

```sh
cargo run --release -p calibr-app --features video-export --bin calibr-demo -- \
  record scenarios/tutorials/mounting_bracket_1440p60.trajectory.json --out out/demo --video mp4
```

Open the hosted sandbox at **[Try Live in Browser](https://ml-rust.github.io/calibr/)**, or build `calibr-web` locally with `scripts/ci/build_web_wasm.sh`:

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli
scripts/ci/build_web_wasm.sh dist/calibr-web
```

The script outputs `index.html` and `pkg/` into `dist/calibr-web` (or the path passed as `$1`).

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

### 4. Ask the Built-In Assistant
Click **Assistant** in the top bar (or press `Ctrl+Shift+A`) to chat with your own LLM endpoint (Ollama Cloud, Ollama Local, OpenAI, Blazr) or run one-click playbooks:
- **Pre-Release Drawing Review**: Finds dangling dimensions, mismatched hole callouts, and blank title-block fields.
- **Sketch & Rebuild Tutor**: Explains why a sketch won't constrain or why a feature failed, and previews a fix.
- **Tooling & DFM Review**: Summarizes surface gaps, draft issues, and undercuts before handoff.

## Supported Formats

- **CAD Solids & Surfaces**: `.calibr` (Git-friendly text), STEP (`.step`/`.stp`), IGES (`.igs`/`.iges`), `.FCStd`, `.3dm`, `.f3d`/`.f3z`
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

### Demo Mode (`calibr-demo` / `calibr-trajectory`)

Record deterministic walkthrough videos, step PNGs, captions, and Markdown guides from a `.trajectory.json` script without live screen capture:

```sh
cargo run --release -p calibr-app --features video-export --bin calibr-demo -- record scenarios/tutorials/mounting_bracket_1440p60.trajectory.json --out out/demo --video mp4
```

`calibr-demo record` is a CLI alias for `calibr-trajectory compile` (`--video mp4|mkv|none`).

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
