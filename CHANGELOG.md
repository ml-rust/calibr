# Changelog

All notable changes to `calibr` are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
`calibr` uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.17.0] - 2026-12-17

### Added

- `calibr-axp`, `calibr-app`, `calibr-cli`, and `calibr-dogfood` upgrade to AXP `1.0.0-beta.1` (`axp-proto`, `axp-client`) and `0.11.0-beta.1` (`axp-core`, `axp-transport`, `axp-studio`), adding protocol `1.0.0` negotiation with `0.2.0` fallback, `"1.0"` `x-calibr.cad` vendor profile support, and structured `ErrorDetail` reporting.
- `calibr-axp` adds `fs.read($workspace)` and `fs.write($workspace)` capability grant checks across `calibr.io.import`, `calibr.io.export`, `calibr.drawing.generate`, `calibr.cam.generate`, and `calibr.fs.list_files`, artifact emission on export/drawing/CAM outputs, and `JobEmitter` progress reporting on CFD, MBD, and CAM jobs.
- `calibr axp` adds `--min-protocol-version`, `--state-dir` (on-disk artifact and durable `redb` persistence), `--reattach-window-secs`, and `--socket` (Unix domain socket) options with graceful shutdown via `serve_with_shutdown` and `serve_unix_with_shutdown`.
- `calibr-cu` adds `attach_job_events_stream` waiting for non-terminal jobs and streaming artifact downloads via `download_artifact_to_writer`.
- `calibr-sim` adds a tetrahedral mesh quality optimizer and medial seeding for improved volume mesh element quality.
- `calibr-web` and `calibr-studio-core` add a WebGPU viewport, worker snapshot synchronization, zero-copy `render_rgba8_into` scratch reuse, a light theme default, and SIMD `wasm-opt` builds.

### Changed

- `calibr-axp` delegates capability input schema validation to `axp_core::validate_schema` (preserving strict unknown-key rejection, `oneOf` action routing, and exclusive numeric bounds), enforces an 8 MiB HTTP request body limit on loopback policies, and defaults `build_loopback_policy` and desktop automation servers to minimum protocol version `1.0.0`.
- `calibr-app` binds automation and detached assistant loopback listeners synchronously before publishing local discovery manifests and shuts down servers cleanly via `oneshot` handles.
- `calibr-view` caches HDRI panels, skips unused PBR branches, reuses raster buffers, and culls backfaces during rendering.
- `calibr-studio-core` removes the FEA mesh retry fallback and refines target edge sizing for thin-wall samples.

### Fixed

- `calibr.io.export` updates its capability annotation from read-only to mutating (`read_only = false`), and `calibr.fs.list_files` rejects absolute or traversing `subdir` paths before capability checks.
- `calibr-dogfood` captures pre-job JSON-RPC `strict_validate` errors into `ToolCallRecord` so `IndependentAuditor` classifies them as schema tickets instead of aborting runs.
- `calibr-view` evaluates grid `fwidth` in uniform control flow and deserializes `null` `iso_clip_max` values as infinity.

## [0.16.0] - 2026-12-16

### Added

- `calibr-studio-core` and `calibr-web` provide an interactive browser CAD sandbox with five parametric samples, ViewCube navigation, analytical section planes, FP64 linear static FEA contours, four-view ISO A3 drawings, and STEP or STL export.
- `scripts/ci/build_web_wasm.sh` and the Pages workflow build and deploy the `calibr-web` WebAssembly bundle to GitHub Pages.
- `calibr-assembly` exposes `HardwareDimensions` and `resolve_hardware_dimensions` for exact ISO and ASME fastener dimensions from the catalog tables.
- The Insert Assembly Component inspector renders an isometric 3D preview, a dimensioned 2D orthographic drawing, specification badges, and inch length expression evaluation for all fastener families.
- Motion setup adds per-body ground-pin toggles, auto-grounds base bodies, aligns rigid-body joints with assembly transforms, and preserves world-space joint anchors when changing parent or child bodies.
- `calibr-axp` adds `UiClick`, `UiType`, `UiSelectOption`, `UiKeyPress`, `MotionSetBodyFixed`, `ToolSetupSetParam`, and `ToolSetupApply` actions alongside `min_fos_lt`, `min_fos_ge`, `explode_factor`, `tempo`, and `doc_title` trajectory controls.
- Trajectory compilation supports `--tempo` playback scaling, strict interactive validation, 3D viewport mate picking, live UI replay, and animated exploded views and motion playback across the new optimization and assembly tutorials.

### Changed

- Concentric assembly mates probe host bore endpoints to seat coaxial fasteners flush, and exploded views separate horizontal sleeves and fasteners along world X while vertical bolts lift along Z.
- The Motion workspace renames Run MBD to Run Motion, compacts the Motion panel and timeline controls, and closes the docked timeline when leaving Motion without an active job.
- Browser lists and virtual trees remove duplicate standard codes and suffixes and tighten row spacing.

### Fixed

- `calibr-sim` guards mesher timing and trace environment reads for `wasm32` targets so volume meshing runs in browser builds.
- Simulation meshing, live FEA, parametric design studies, and Assistant optimization share unified target edge sizing while `calibr-study` computes peak von Mises stress from nodal tensors.
- FEA scalar colorbars compare safety factors against `fos_threshold`, geometry edits and empty-document undo or redo clear stale legends, and headless simulation meshing runs synchronously.
- Assistant review cards pin above the chat composer, hide duplicate safety-factor rows, format arrows consistently, restrict the Back to properties button on narrow drawers, and fall back to `sketch_json` in document diffs.
- Document tabs preserve width when clipping long titles, focused unit inputs keep active user edits across re-renders, viewport toasts hide while the Assistant drawer is open, and model snapshots retain inserted assembly components.
- Assembly mate resolution breaks face alignment ties toward the target direction and applies distance mate flips directly.

## [0.15.0] - 2026-12-15

### Added

- `calibr-ai` adds `OptimizeGoal`, `FeaMetricSnapshot`, and `parse_optimize_goal_from_prompt` for typed safety-factor, displacement, and mass optimization goals with unit normalization.
- `calibr-study` adds a deterministic closed-loop CAD and FP64 FEA optimizer (`run_closed_loop_optimize`) with physics warm-starting, bracketed bisection, multi-variable fallback, and cancellation support.
- `calibr-axp` registers the `calibr.sim.optimize` capability and `StudioAction::AssistantOptimizeDesign` action for headless dry-run optimization and live Studio review staging.
- Assistant review cards display before-and-after FEA metrics (`Min FOS`, `Peak VM`, `Max Disp`, `Mass`) and run optimization asynchronously off the UI thread with atomic approve, discard, and undo.
- Feature Builder adds live 3D drag handles for Blind Extrude, Cut, Fillet, and Chamfer with real-time dimension readouts and unit-formatted commit values.
- `calibr-view` adds 26-zone ViewCube face, edge, and corner snapping with hover highlights, drag-to-orbit promotion, and GPU section-cap caching.
- Studio wires file shortcuts (`Ctrl+N`, `Ctrl+S`, `Ctrl+Shift+S`, `Ctrl+I`, `Ctrl+W`, `Ctrl+,`), TopBar Preferences controls, and persisted recent files and settings.

### Changed

- Assistant ghost-diff previews live in `CopilotState::preview_ghost_bodies` via `LiveFrameOverrides` and tessellate post-patch B-Rep geometry using the active material density instead of mutating scene bodies.
- Live orbit, hover, ViewCube hover, and gizmo drag ticks update `LiveOverridesOwned` without cloning `ViewportSnapshot` or rebuilding unchanged overlay caches.
- GPU 2D overlay rendering emits thick and dashed strokes for lines, polylines, and circles and draws a circular triad center hub to match CPU rendering.

### Fixed

- Non-undo CST edits and config switches invalidate staged ghost previews and flag revision conflicts.
- Multi-tab close and `Ctrl+W` prompt before discarding dirty edits, and text inputs and blocking modals suppress background modeling, undo, redo, and tab shortcuts.
- Workspace switches clear stale Feature Builder gizmo handles and cancel active drags, and candidate FEA surface tractions exclude fixed-node triangles.

## [0.14.0] - 2026-12-15

### Added

- `calibr-view` adds `LiveFrameOverrides`, `render_to_texture_view_with_overrides`, and `hit_test_viewcube` for zero-copy live camera, hover, and preview rendering and interactive ViewCube snapping.
- GPU 2D polygon fills triangulate hole cutouts with Eberly hole bridging and ear clipping to match CPU even-odd rendering.
- Simulation browsers add dedicated Thermal BCs, Contacts, Bolt Preloads, Design Studies, and empty-study collections with single-object inspectors, load and support draft cancel or apply bars, and study-switch confirmation.
- The collapsible lower panel adds tabbed Jobs, FEA Convergence, and Motion Timeline views toggled from a clickable status-bar Jobs button.
- Assistant patch staging evaluates a live B-Rep preview diff to display added and removed ghost geometry in the viewport, and narrow layouts add a Back to properties button.
- The File menu adds Recent files and a Preferences popover, open tabs disambiguate duplicate filenames with parent folders, and Render Studio PNG export opens a native save dialog with resolution readout.

### Changed

- CPU ViewCube and corner triad overlays scale by `dpi_scale`, and 2D callout pills clamp inside viewport bounds and separate vertically to avoid overlaps.
- CAM G-code post-processing now requires a passing dexel and gouge verification run before emitting NC output.
- Motion playback ticks run at the studio root so lower-panel timeline playback continues when the right inspector is closed.

### Fixed

- Assistant ghost preview bodies are excluded from mesh exports, mass properties, and BOM generation and are cleaned up on undo, redo, save, import, and document switches.
- Simulation multi-physics browser edits refresh 3D viewport overlays immediately, and `sync_bridge` tracks Simulation workspace entry and progressive path-tracer samples.
- Headless screenshot CI no longer installs system JetBrains Mono fonts that conflicted with bundled Orlo font checks.

## [0.13.0] - 2026-12-15

### Breaking

- `calibr-view::RenderConfig` adds `dpi_scale` and drops `Eq`, and `CadScene` and `SelectionState` add `overlay_revision` and `hovered_faces`, so construct them with `Default::default()` or update explicit struct literals.

### Added

- Studio adopts a six-region workspace shell with a vertical workbench rail, context-sensitive tool strip, unified search pill, collapsible lower panel, and drag-resizable browser and inspector docks.
- Dedicated browsers and flat single-object inspectors cover Part, Sketch, Simulation, Assembly, Sheet Metal, Surface, Drawing, CAM, Motion, Render, Inspect, Ergonomics, and Print Preflight workbenches.
- An upper-left viewport display HUD provides quick controls for shading, fit, projection, isometric view, and active mode pills.
- Assistant patches display inline parameter and feature review cards with per-body 3D ghost-diff highlights and shared browser diff badges.
- Simulation workflows display floating 3D callout pills for loads and supports and highlight all coplanar faces on hover.
- Demo Mode adds a `calibr-demo record` CLI alias to compile `.trajectory.json` walkthroughs into videos, step frames, and Markdown guides.

### Changed

- Compact Sketch and Part tool strips collapse secondary tools into a More popover while keeping Finish Sketch and Cancel pinned.
- Offscreen rendering and drawing sheets scale HUD overlays, title blocks, BOM tables, and sheet frames by `dpi_scale` and fit ISO and ANSI aspect ratios symmetrically.
- Simulation colorbar legends dock below the upper-left viewport HUD, and the File menu adds Save As, Import, and Close actions.

### Fixed

- Overlay 3D meshes respect active section planes, apply depth bias against solid faces, and cache GPU buffers across camera navigation.
- Hidden and clipped faces no longer trigger false selection or hover highlights, and Assistant patch previews reject stale document or configuration revisions.
- Sketch status bars report the active plane name and offset, and Assembly viewports fit and label bounds cleanly.

## [0.12.0] - 2026-12-14

### Added

- Simulation studies now support multi-body per-body materials, tie constraints, multi-item supports and loads, thermal convection, topology optimization, contact, bolt preload, and elasto-plastic analyses.
- The Simulation Setup panel now organizes materials, supports, and loads in a unified collapsible tree with separate Setup and Results tabs and a searchable Material Library modal.
- Part modeling adds surface continuity and open offsets, sheet-metal flanges, standard hole wizards, exact B-Rep face and edge measurement, feature renaming, and a Design Table modal for parameters.
- Sketching adds horizontal, vertical, diameter, and driven dimensions, slot primitives, live drag solving, and a sketch-plane grid.
- Assembly, Drawing, CAM, Motion, Render, and Ergonomics workbenches add BOM and mate management, hatching and markers, B-Rep machining feature extraction, live BSDF path-traced rendering, spine flexion controls, and build-volume and thin-wall preflight checks.
- Studio automation adds a unified AXP host with strict capability schemas, lazy state snapshots, and trajectory video export up to 1440p60 AV1.

### Changed

- Simulation, video export, material library, and automation dependencies now require femr 0.6.2, vidr 0.1.3, matlr 0.3, and axp 0.7.0.
- Viewport navigation defaults to right-mouse orbit and middle-mouse pan with consistent zoom and orbit directions.

### Fixed

- Tangential and grazing FEA load glyphs offset cleanly from solid faces instead of penetrating the mesh.
- Sketch-plane grids stay restricted to the Sketch workspace, and modal backdrops block interaction with background panels.
- Assembly overlap detection now probes degenerate topology without false negatives.

## [0.11.0] - 2026-12-11

### Added

- `studio`: Calibr opens to a blank document with the Start Hub, an interactive feature builder panel, and live 2D sketch previews on the canvas. Pick a sample or template from Start Hub to start from an example.
- `window`: The main window sizes itself to the active display, remembers its size, position, and maximized state across mixed-DPI monitors, and enforces minimum sizes so panels do not overlap. No action needed.
- `interface`: Interface Size presets (90%, 100%, 110%, 125%) scale all chrome and text while keeping the 3D viewport crisp. Click the UI percentage chip in the status bar or choose a preset in Settings.
- `modeling`: Fillets and chamfers can select sharp edges directly, profiles support inline hole cutouts, and multi-edge chamfers fall back to vertex-disjoint batches when needed. No action needed.
- `automation`: Live Studio control and semantic UI inspection now run on AXP 0.2 with real DOM bounds and a unified action dispatcher across UI controls, CLI (`calibr-cu action`), and the Assistant. Update external AXP clients to AXP 0.2.

### Changed

- `typography`: Bundled UI and 3D viewport typography now uses Orlo Sans and Orlo Mono with larger minimum text sizes, true Unicode math and unit symbols, and no system font fallback. No action needed.

### Fixed

- `viewer`: 3D picking, gizmo dragging, sketching, zoom-to-cursor, and 2D HUD overlays now use consistent logical coordinates and scale cleanly on HiDPI displays. No action needed.
- `studio`: Toolbar accent icons, sidebar action buttons, tree and status-bar ellipses, platform shortcut labels, and stacked inspector rows now render cleanly without clipping in Dark and Light themes. No action needed.
- `meshing`: Boundary face recovery now splits the longest edge of unpierced obtuse boundary triangles instead of inserting their centroid, preventing sliver cascades during volume meshing. Remesh models that failed with a boundary face recovery error.
- `modeling`: Flush boolean contacts apply a small perturbation fallback, mirrored circle spans are validated, and AXP export paths are confined to safe output directories. Rebuild models that failed on flush contacts.
- `installers`: Desktop packages ship the Orlo Open Font License notice alongside the application license. No action needed.

## [0.10.1] - 2026-12-10

### Fixed

- `viewer`: Calibr Studio no longer crashes at startup on Windows with a `wgpu` validation error. Download 0.10.1 to replace 0.10.0.

## [0.10.0] - 2026-12-10

### Added

- `CAM`: toolpaths are checked for shank and holder collisions on 3-axis, 3+2, and 5-axis moves, and G-code is linted for unsafe rapids, missing spindle start, and missing retracts before you send it to a machine.
- `simulation`: spinning parts can take centrifugal loads, results report whether reaction forces balance the applied loads, and one analysis can mix several materials.
- `modeling`: fillets and chamfers can target the edges a specific feature created, so they keep the right edges when the model changes.
- `drawings`: datum targets stay attached to their geometry and move with the view when the drawing updates.
- `installers`: Linux releases now come as an AppImage that runs on most distributions without installing. Download it from the release page.
- `installers`: every release lists a SHA-256 checksum for each file, and GitHub can confirm the files were built by this repository. Check your download with the commands in the README before installing.
- `installers`: macOS and Windows downloads are signed by the publisher when a signing certificate is available. Files without a signature carry `-unsigned` in the name; see the README for how to open them the first time.
- `simulation`: Static solves can use an incomplete Cholesky (IC(0)) preconditioner, and large modal solves are equilibrated for stiff and soft regions. Pick IC(0) when Jacobi converges slowly.
- `benchmarks`: An end-to-end impeller benchmark covers modelling, meshing, simulation, toolpaths and drawings, and screenshots can render benchmark views. Run `calibr-bench` to reproduce the published numbers.

### Changed

- `collision`: Viewer picking, assembly clearance and interference, and multibody contact now use the shared `cadr` 0.6.5 collision and spatial-index queries. No action needed.
- `simulation`: static, modal, buckling, thermal, orthotropic, thermo-mechanical, nonlinear plasticity, elasto-plastic, contact, multi-body contact, bolt preload, beam and shell, and immersed (finite cell) analyses now run on the femr 0.6 solvers. Contact and bolt preload results now report the real support reaction forces instead of zeros, and beam and shell results report the equilibrium residual in SI units; other results are unchanged. No action needed.

### Fixed

- `installers`: the macOS app and the Windows installer show the Calibr icon, and the Windows installer lists its version in file properties.
- `installers`: Linux downloads run on Ubuntu 22.04 and other distributions of the same age, not only the newest ones. Use the `.deb`, `.tar.gz`, or AppImage on those systems.
- `installers`: the Linux `.deb` package now also suggests the Vulkan drivers Calibr needs for graphics. Nothing to do if your graphics already work.
- `assembly`: clearance between parts whose meshes pass through each other now reads 0. No action needed.
- `meshing`: Volume meshing runs in parallel and removes sliver elements, so meshes are faster to build and give steadier results. Remesh to pick this up.
- `assembly`: Interference checks skip parts that are clearly apart, so large assemblies check much faster. No action needed.
- `modeling`: Closed NURBS curves keep their seam tangent, so features on lofted and revolved bodies no longer break at the seam. Rebuild models that failed this way.

## [0.9.0] - 2026-12-09

### Added

- `sketch`: combine closed sketch regions with Union, Cut, and Intersect from the Sketch ribbon. Regions keep their identity when the sketch changes, so features built on them stay attached.
- `sketch`: type math and units straight into dimension fields, for example `25mm + 1/8in`.
- `3D printing`: holes and threads can get clearance presets for FDM or SLA printers, horizontal holes can use a teardrop shape that prints without supports, and counterbores and countersinks can sit on the far side of a part.
- `modeling`: sweep a profile along a path made of several connected sketches.
- `drawings`: text in exported PDF drawings is now searchable and selectable.
- `import/export`: STEP files keep GD&T attached to the right faces, and STEP and glTF files keep extra metadata from other CAD tools when you save them back out.
- `assembly`: each instance of a part can use its own configuration, isolating a part no longer loses the visibility you set before, and large files open in the background without freezing the app.
- `rendering`: the Render workspace uses your GPU for path tracing and falls back to the CPU on systems that cannot. Turntable videos can be exported as MP4 or MKV in builds with the `video-export` feature.

### Changed

- `build`: building from source needs `cadr` 0.6.4.

## [0.8.0] - 2026-12-09

### Added

- `3D printing`: Print Check in the Inspect workspace highlights floating bodies, disconnected islands, steep overhangs, and holes in the mesh, and one click drops the part onto the build plate.
- `assembly`: mates that conflict and parts that collide are highlighted in red and amber in the viewport, with a reason for each conflicting mate.
- `files`: saving a `.calibr` file can no longer leave a half-written file if the app is interrupted.

### Changed

- `viewport`: orbiting and editing large models is smoother and uses less memory, and undo history is capped at 64 MiB so long sessions stay responsive.
- `sketch`: sketches with many holes and loops build profiles much faster.
- `build`: building from source needs `cadr` 0.6.3. Fillets and chamfers that are too large now say so instead of failing silently.

### Fixed

- `security`: damaged or hostile `.3dm`, `.3mf`, `.FCStd`, `.f3d`, `.f3z`, and STL files are rejected before they can exhaust memory.
- `security`: the AI Assistant only reads and writes inside the folders you allow, rejects malformed tool requests, and treats text from CAD files as data, not instructions.

## [0.7.0] - 2026-12-08

### Added

- `simulation`: stress analysis runs in the background and can be cancelled, shows factor of safety, lets you probe stress at any point in 3D, refines the mesh until results converge, warns about stress singularities, and supports torque and bearing loads. Open Simulation Setup in the Sim workspace.
- `modeling`: the Direct profile lets you push, pull, replace, and imprint faces without a feature history, with one-key shortcuts. Pick Direct from the top bar.
- `design study`: Design Study in the Sim workspace explores parameter ranges, finds the best trade-offs between goals such as weight and stress, and applies the winning design in one click.
- `rendering`: the Render workspace produces photorealistic images with depth of field and glass, coated, and brushed materials, and exports PNG stills and 360-degree turntables.
- `ergonomics`: Ergonomics in Inspect or Sim places human manikins in your design to check reach, sightlines, posture scores (RULA, REBA, NIOSH), balance, and hand clearance.

### Changed

- `build`: building from source needs `cadr` 0.6.2, `femr` 0.4, `solvr` 0.6.2, and `matlr` 0.3.

## [0.6.0] - 2026-12-08

### Added

- `import/export`: open Fusion 360 `.f3d` and `.f3z` files, alongside FreeCAD and Rhino files.
- `web`: calibr can run in the browser.
- `assistant`: the AI Assistant can float or detach into its own window, streams its progress step by step, stores your API keys encrypted, and remembers past sessions. Set up a provider in Assistant Settings.
- `automation`: start `calibr-app --automation` to let local scripts and agents watch and drive the app.
- `assembly`: Explode in the Assembly workspace spreads parts apart automatically or step by step, with a drag handle and a slider.
- `interface`: the feature tree expands per body, and new typography looks sharper in light and dark themes.

### Changed

- `viewport`: zoom-to-fit leaves more margin, the view refits when the Assistant replaces a part, and the Assistant docks on the right by default.

### Fixed

- `assistant`: exports cannot write outside the chosen folder, multi-body exports include every body, and an Assistant edit undoes in one step and rolls back cleanly if it fails.
- `security`: the detached Assistant and automation mode use secure random access tokens, and automation data is only shared when you start with `--automation`.

## [0.5.0] - 2026-12-07

### Added

- `import/export`: read and write IGES, import DXF and SVG sketches, import KiCad circuit boards as 3D boards, and convert STL, OBJ, GLB, and 3MF meshes to STEP or IGES from the command line.
- `modeling`: surface modeling with loft, sweep, boundary, trim, extend, knit, and thicken, plus offset and draft on curved faces and 60-degree helical threads.
- `assistant`: the AI Assistant can review drawings, explain modeling errors, audit models, and take viewport screenshots.
- `interface`: drag 3D handles to push and pull faces live (`Esc` cancels, one `Ctrl+Z` undoes), sketch directly on faces, use context menus that match your selection, and pan with two fingers on a trackpad.
- `interface`: a Start Hub with sample projects and tutorials, a Copilot drawer that previews changes in 3D before you accept them, and one-click 3MF export for slicers.
- `viewport`: smoother edges, dashed hidden lines, and open mesh edges highlighted in magenta.
- `simulation`: thermal and time-based units, rigid-body contact and collision, rubber-like materials, 3D-printed material strength and fatigue, and combined heat and stress analysis.

### Changed

- `drawings`: referenced drawings (XREFs) show in the right place in SVG and DXF exports, and STEP GD&T stays attached to faces after edits.
- `CAM`: 5-axis tilted work planes are written with each controller's native cycles.
- `build`: building from source needs `cadr` 0.6 and `femr` 0.3.

### Fixed

- `import/export`: multi-body STEP and IGES exports include every body, STL to STEP no longer falls back to a bounding box, configuration switching works, and dropping a file on the window opens it.

## [0.4.1] - 2026-12-07

### Added

- `simulation`: plastic deformation and frictionless contact, with faster solver options for large models.
- `CAM`: 3+2 indexed 4- and 5-axis machining with gouge checks.
- `drawings`: referenced drawings reload when their file changes, feature control frames follow ISO and ASME, and STEP export includes GD&T.
- `viewport`: the GPU viewport gains realistic lighting, ambient occlusion, ground shadows, solid section caps, and stress colour maps.
- `interface`: edits, undo, and redo update the model live, simulations run on the GPU, open and save use your system's file dialogs, and export to STEP, STL, DXF, and GLB works from the app.
- `CLI`: `calibr cam` and `calibr accel` commands.

### Changed

- `CLI`: `dfm` and `fea` with a GPU backend now report a missing feature instead of quietly running on the CPU.
- `build`: building from source needs `cadr` 0.5.1 and `femr` 0.2.1.

### Fixed

- `viewport`: 3D labels show every letter and symbol, sit on a dark backdrop, and stay readable over the model; 2D drawings hide lines correctly; status bar text shortens at word boundaries.

## [0.4.0] - 2026-12-06

### Added

- `viewport`: a fast GPU viewport with realistic materials and lighting.
- `interface`: undo and redo, an editable Inspector (`Ctrl+1`), crash recovery, five workspace profiles, a 2D drafting bar, a shape bin for quick parts, and paper-space layout tabs.
- `simulation`: contact with friction, bolt preload, beam and shell elements, plastic deformation, and rigid-body motion studies.
- `CAM`: 2.5D, 5-axis, and lathe toolpaths with gouge checks and G-code output.
- `modeling`: quick primitives (sphere, cone, torus, wedge, prism, 3D text), align and drop-to-plane, drafted, thin, and up-to-face extrudes, tapped holes, tangent-chain fillets, sheet metal unbend and rebend, weldment frames, and engineering calculators. Rebuilds after an edit are faster.
- `assembly`: linked parts, nested STEP assemblies, a standard parts library, and simplified shrinkwrap parts.
- `sketch`: object snaps (`F3`), ortho mode (`F8`), layers, blocks, freehand curves, notes, and multi-leaders.
- `import/export`: SVG import, fuller DXF support, glTF with materials, and a sandboxed macro runner.

### Changed

- `simulation`: static, vibration, and buckling analyses are much faster on large models.
- `viewport`: orbiting no longer rebuilds the model, and picking small items is more accurate.
- `build`: building from source needs `cadr` 0.5 and `numr` 1.1.

### Fixed

- `drawings`: PDF exports include text, lowercase letters and the `±`, `Ø`, and `°` symbols, and arrowheads on linear dimensions.
- `import/export`: STL files with degenerate triangles import with a warning instead of failing.

## [0.3.0] - 2026-12-06

### Added

- `modeling`: datum planes, axes, and points, draft, ribs, helical threads, loft guide curves, sheet metal flanges, hems, and jogs, and face offset and delete.
- `sketch`: ellipses, slots, and polygons, tangent and equal-length constraints on curves, and navigation presets that match other CAD tools.
- `drawings`: multi-page PDF drawings with bills of materials, weld symbols, and surface finish callouts.
- `assembly`: slot, cam, screw, width, and symmetric mates with motion.
- `import/export`: STEP export of extrusions, revolves, and GD&T.

### Changed

- `interface`: a new desktop app with seven workspaces and light and dark themes.
- `simulation`: stress analysis is up to 131 times faster and handles much larger models.

## [0.2.0] - 2026-12-06

### Added

- `modeling`: shell, offset solid, variable-radius fillets, and freeform sweeps and lofts.
- `CLI`: `draw` exports drawings to SVG, DXF, and PDF, `dfm` checks manufacturability, `fea` runs stress analysis, and `mcp` connects AI tools.

### Changed

- `build`: building from source needs `cadr` 0.4.

## [0.1.1] - 2026-12-06

### Added

- `simulation`: stress, vibration, heat, and buckling analysis, topology optimization, manufacturability checks, tolerance stack-ups, and export to Gmsh and CalculiX.
- `assistant`: AI tools can read and edit models, compare versions in 3D, and sync with ECAD tools.

### Changed

- `build`: building from source needs `cadr` 0.3.1.

## [0.1.0] - 2026-12-06

### Added

- First release: parametric modeling, sketching, assemblies, 2D drawings, STEP and mesh import and export, and simulation.

[Unreleased]: https://github.com/ml-rust/calibr/compare/v0.16.0...HEAD
[0.16.0]: https://github.com/ml-rust/calibr/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/ml-rust/calibr/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/ml-rust/calibr/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/ml-rust/calibr/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/ml-rust/calibr/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/ml-rust/calibr/compare/v0.10.1...v0.11.0
[0.10.1]: https://github.com/ml-rust/calibr/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/ml-rust/calibr/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/ml-rust/calibr/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/ml-rust/calibr/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/ml-rust/calibr/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/ml-rust/calibr/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/ml-rust/calibr/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/ml-rust/calibr/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/ml-rust/calibr/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/ml-rust/calibr/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/ml-rust/calibr/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/ml-rust/calibr/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/ml-rust/calibr/releases/tag/v0.1.0
