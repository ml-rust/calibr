# AGENTS.md

Workspace rules for `calibr` — pure-Rust parametric 3D CAD, assembly, drawing, and FEA studio on `cadr`, `femr`, `solvr`, and `numr`.

## Architectural Invariants

- **Zero `unsafe`**: `unsafe_code = "forbid"` across the entire workspace.
- **Zero panics**: Deny `unwrap_used`, `expect_used`, `panic`, `todo`, `unimplemented`, and `unreachable` across all crates.
- **Strict kernel boundary**: All exact predicates, B-Rep topology, NURBS, SSI, Booleans, constraint solvers, and HLR belong in `cadr`. `calibr` owns parametric feature history, sketching, STEP/CAD interchange, drawings, assemblies, FEA workflow, and desktop UI.
- **Dynamic `numr` runtime & `DType`**: Write every tensor, solver, DFM, Monte Carlo, and GPU-compute routine generic over `R: numr::Runtime` (CPU, CUDA, WGPU) and dynamic `numr::DType` (`F64`, `F32`). Never hardcode a concrete runtime or dtype unless strictly required (exact `f64`/rational predicates in B-Rep topology, or `WgpuRuntime` for swapchain rendering).
- **Single source of truth**: The canonical Git-diffable CST IR is the sole source of truth for design intent. Local caches (`redb`/`rkyv`) stay disposable and gitignored.
- **Serialization formats**: Prefer `rkyv`, `zerompk`, and `sonic-rs` for internal binary/cache/IPC serialization. Use JSON (`sonic-rs` / `serde_json`) only for HTTP, MCP, LSP, or external API endpoints.
- **Strict determinism**: Avoid nondeterministic `HashMap`/`HashSet` iteration in geometry, PTN, IR serialization, and meshing. Reduce parallel `rayon` loops in canonical entity-ID order.
- **Clean crate dependencies**: `calibr-view` must never depend on `calibr-ai`. Keep `calibr-app` at the leaf of the dependency graph.
- **Analytical & fuzz gating**: Gate every geometry op, STEP round-trip, PTN threshold sweep, drawing projection, and FEA study on analytical benchmarks and property/fuzz tests.
- **Student-gate tutorial loop**: Treat every tutorial trajectory as a product-truth test, never just media generation. Render and inspect click-moment and mid-transition frames extracted from `walkthrough.mp4` alongside settled stills (never settled still PNGs alone) from a zero-prior learner's seat; fix every exposed GUI, UX, or kernel gap in product code (never fake steps or prompt workarounds) until zero broken steps remain, then escalate to a harder tutorial. Enforce the **Zero-Magic Reproducibility Rule**: any unshown click, missed button target, teleported dropdown/plane/face pick, or non-scalable control is automatic `BROKEN`.
- **Menu/tool vs execute separation**: Workspace tabs and modeling/simulation tools open their setup panel with explicit `Apply` or `Run` controls; only atomic ribbon controls (`Undo`, `Redo`, `Fit`, `Iso`, `Shading`, `Projection`, `Theme`) execute immediately.

## Public Repo Hygiene

- Never put internal plans, research notes, strategic direction, or dev logs in `README.md`, `docs/`, code comments, or commits. Keep them in gitignored `.agents/prep/`, `research/`, `plans/`, or `devlog/`.
- Commit `Cargo.lock` only when resolved against published crates.io versions. Never commit a `Cargo.lock` generated with local `.cargo/config.toml` `[patch.crates-io]` overrides, `.cargo/config.toml`, machine-local paths, or downstream deployment details.

## Build & Test

- Copy `.cargo/config.toml.example` to `.cargo/config.toml` for local sibling `numr`/`solvr`/`cadr`/`femr` paths.
- Check before committing:
  - `cargo fmt --all --check`
  - `cargo clippy --workspace --all-targets -- -D warnings`
  - `cargo doc --workspace --no-deps` (with `RUSTDOCFLAGS="-D warnings"`)
  - `cargo nextest run --workspace --all-targets`
  - `cargo test --workspace --doc`
