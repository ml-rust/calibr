# Changelog

All notable changes to `calibr` are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
`calibr` uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/ml-rust/calibr/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/ml-rust/calibr/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/ml-rust/calibr/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/ml-rust/calibr/releases/tag/v0.1.0
