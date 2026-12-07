//! Rigid-body contact dynamics (`calibr mbd`) and continuum fluid dynamics (`calibr cfd`)
//! CLI subcommand handlers.

use std::collections::BTreeMap;
use std::time::Instant;

use calibr::mbd::{
    CatchBinSpec, ContactBodySpec, ContactSceneSpec, ContactShape, ContactSimConfig, IpcConfig,
    RampSlot, StaticColliderSpec, simulate_contact_scene, simulate_ipc_scene,
};
use cfdr::aero::{WingPlanform, solve_wing_vlm};
use cfdr::lbm::{LbmConfig, LbmGrid};
use cfdr::network::{HydraulicPistonPort, NetworkNode, OrificeValve, PipeNetwork, PipeSegment};
use clap::{Subcommand, ValueEnum};
use serde::Serialize;

use crate::commands::CliError;

const MM_TO_M: f64 = 1e-3;

/// Supported preset scenes for `calibr mbd`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliMbdPreset {
    /// Graduated 3-denomination slotted ramp coin sorter benchmark.
    #[value(name = "coin-sorter")]
    CoinSorter,
}

impl CliMbdPreset {
    const fn as_str(self) -> &'static str {
        match self {
            Self::CoinSorter => "coin-sorter",
        }
    }
}

/// Supported rigid-body contact solvers for `calibr mbd`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliMbdSolver {
    /// Warm-started Projected Gauss-Seidel (PGS-LCP) with CCD sub-stepping.
    Pgs,
    /// Incremental Potential Contact (IPC) log-barrier solver on `SE(3)`.
    Ipc,
}

impl CliMbdSolver {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Pgs => "pgs",
            Self::Ipc => "ipc",
        }
    }
}

/// Supported sub-modes for `calibr cfd`.
#[derive(Debug, Clone, Subcommand)]
pub enum CliCfdMode {
    /// Solve a pressurized pipe and hydraulic piston network via `cfdr::network::PipeNetwork`.
    Pipe {
        /// Upstream reservoir piezometric head in meters.
        #[arg(long, default_value_t = 50.0)]
        head_m: f64,
        /// Internal pipe diameter in meters.
        #[arg(long, default_value_t = 0.05)]
        diameter_m: f64,
        /// Pipe length in meters.
        #[arg(long, default_value_t = 25.0)]
        length_m: f64,
        /// Hydraulic piston effective area in square meters.
        #[arg(long, default_value_t = 0.005)]
        piston_area_m2: f64,
        /// Volumetric outflow demand at the actuator junction in m^3/s.
        #[arg(long, default_value_t = 0.002)]
        demand_m3_s: f64,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Solve 3D lifting wing aerodynamics via `cfdr::aero::solve_wing_vlm`.
    Wing {
        /// Total wingspan in meters.
        #[arg(long, default_value_t = 10.0)]
        span: f64,
        /// Root chord in meters.
        #[arg(long, default_value_t = 1.5)]
        root_chord: f64,
        /// Tip chord in meters.
        #[arg(long, default_value_t = 0.8)]
        tip_chord: f64,
        /// Angle of attack in degrees.
        #[arg(long, default_value_t = 5.0, allow_hyphen_values = true)]
        alpha: f64,
        /// Freestream airspeed in m/s.
        #[arg(long, default_value_t = 50.0)]
        airspeed: f64,
        /// Air density in kg/m^3.
        #[arg(long, default_value_t = 1.225)]
        rho: f64,
        /// Leading-edge sweep angle in degrees.
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        sweep: f64,
        /// Dihedral angle in degrees.
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        dihedral: f64,
        /// Geometric wingtip twist in degrees.
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        twist: f64,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Run a D3Q19 Lattice Boltzmann channel/Poiseuille flow simulation via `cfdr::lbm`.
    Lbm {
        /// Grid cells along X (streamwise periodic axis).
        #[arg(long, default_value_t = 8)]
        nx: usize,
        /// Grid cells along Y (wall-normal bounded axis, >= 4).
        #[arg(long, default_value_t = 12)]
        ny: usize,
        /// Grid cells along Z (spanwise periodic axis).
        #[arg(long, default_value_t = 4)]
        nz: usize,
        /// Number of LBM time steps to run.
        #[arg(long, default_value_t = 100)]
        steps: usize,
        /// Lattice kinematic viscosity (`> 0`).
        #[arg(long, default_value_t = 0.1)]
        viscosity: f64,
        /// Streamwise body force density in lattice units.
        #[arg(long, default_value_t = 1e-4)]
        body_force_x: f64,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
}

/// JSON report emitted by `calibr mbd`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MbdReport {
    /// Preset scene identifier.
    pub preset: String,
    /// Contact solver backend (`pgs` or `ipc`).
    pub solver: String,
    /// Number of simulated dynamic coins.
    pub coins: usize,
    /// Total simulation steps executed.
    pub steps: usize,
    /// Per-bin settled coin counts (deterministic sorted order).
    pub bin_counts: BTreeMap<String, usize>,
    /// Number of coins not inside any catch bin at simulation end.
    pub unsorted_count: usize,
    /// Sorted IDs of bodies flagged as jammed.
    pub jammed_body_ids: Vec<usize>,
    /// Count of jammed bodies.
    pub jam_count: usize,
    /// Maximum penetration depth in meters (PGS solver).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_penetration_m: Option<f64>,
    /// Minimum separation distance in meters (IPC solver).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_distance_m: Option<f64>,
    /// Wall-clock runtime in milliseconds.
    pub runtime_ms: f64,
}

/// JSON report emitted by `calibr cfd pipe`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CfdPipeReport {
    /// CFD mode identifier (`pipe`).
    pub mode: String,
    /// Piezometric heads at each network node in meters.
    pub heads_m: Vec<f64>,
    /// Gauge pressures at each network node in Pascals.
    pub pressures_pa: Vec<f64>,
    /// Pipe segment volumetric flow rates in m^3/s.
    pub pipe_flows_m3_s: Vec<f64>,
    /// Valve volumetric flow rates in m^3/s.
    pub valve_flows_m3_s: Vec<f64>,
    /// Hydraulic piston actuator forces in Newtons.
    pub piston_forces_n: Vec<f64>,
    /// Maximum head residual in meters.
    pub max_head_residual_m: f64,
    /// Maximum continuity flow residual in m^3/s.
    pub max_flow_residual_m3_s: f64,
    /// Number of Global Gradient Algorithm iterations.
    pub iterations: usize,
}

/// JSON report emitted by `calibr cfd wing`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CfdWingReport {
    /// CFD mode identifier (`wing`).
    pub mode: String,
    /// Total wingspan in meters.
    pub span_m: f64,
    /// Root chord in meters.
    pub root_chord_m: f64,
    /// Tip chord in meters.
    pub tip_chord_m: f64,
    /// Angle of attack in degrees.
    pub alpha_deg: f64,
    /// Freestream airspeed in m/s.
    pub airspeed_m_s: f64,
    /// Planform reference area in m^2.
    pub reference_area_m2: f64,
    /// Aspect ratio `b^2 / S`.
    pub aspect_ratio: f64,
    /// 3D wing lift coefficient `C_L`.
    pub cl: f64,
    /// Trefftz-plane induced drag coefficient `C_Di`.
    pub cd_induced: f64,
    /// Pitching moment coefficient `C_M` about root quarter-chord.
    pub cm_pitch: f64,
    /// Dimensional lift force in Newtons.
    pub lift_n: f64,
}

/// JSON report emitted by `calibr cfd lbm`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CfdLbmReport {
    /// CFD mode identifier (`lbm`).
    pub mode: String,
    /// Grid dimensions `[nx, ny, nz]`.
    pub dims: [usize; 3],
    /// Completed LBM time steps.
    pub steps_completed: usize,
    /// Peak streamwise velocity `max(ux)` in lattice units.
    pub peak_velocity: f64,
    /// Integrated cross-sectional volumetric flow rate `sum(ux)` at mid-channel in lattice units.
    pub flow_rate: f64,
    /// Momentum-exchange hydrodynamic force `[Fx, Fy, Fz]` on solid walls.
    pub wall_force: [f64; 3],
}

/// Runs a preset rigid-body contact dynamics simulation (`calibr mbd`).
pub fn cmd_mbd(
    preset: CliMbdPreset,
    solver: CliMbdSolver,
    coins: usize,
    json: bool,
) -> Result<String, CliError> {
    if coins == 0 {
        return Err(CliError::InvalidArgs(
            "coins must be >= 1 for MBD simulation".to_string(),
        ));
    }

    let (scene, sim_steps) = match preset {
        CliMbdPreset::CoinSorter => build_coin_sorter_scene(coins),
    };

    let start = Instant::now();
    let (final_bins, jammed_body_ids, max_penetration_m, min_distance_m) = match solver {
        CliMbdSolver::Pgs => {
            let cfg = ContactSimConfig {
                dt_s: 2e-3,
                steps: sim_steps,
                pgs_iterations: 20,
                max_ccd_substeps: 6,
                record_stride: sim_steps.max(1),
                ..ContactSimConfig::default()
            };
            let res = simulate_contact_scene(&scene, &cfg)?;
            (
                res.final_bins,
                res.jam_report
                    .jammed_body_ids
                    .into_iter()
                    .collect::<Vec<_>>(),
                Some(res.max_penetration_m),
                None,
            )
        }
        CliMbdSolver::Ipc => {
            let ipc_steps = sim_steps.min(600);
            let cfg = IpcConfig {
                dt_s: 2e-3,
                steps: ipc_steps,
                d_hat_m: 1e-4,
                barrier_stiffness: 1e5,
                eps_v_m_s: 1e-3,
                max_newton_iters: 25,
                newton_tol: 1e-6,
                record_stride: ipc_steps.max(1),
                ..IpcConfig::default()
            };
            let res = simulate_ipc_scene(&scene, &cfg)?;
            (
                res.final_bins,
                res.jammed_body_ids.into_iter().collect::<Vec<_>>(),
                None,
                Some(res.min_distance_m),
            )
        }
    };
    let runtime_ms = start.elapsed().as_secs_f64() * 1e3;

    let mut bin_counts: BTreeMap<String, usize> = BTreeMap::new();
    for bin in &scene.catch_bins {
        bin_counts.insert(bin.name.clone(), 0);
    }
    let mut unsorted_count = 0usize;
    for maybe_bin in final_bins.values() {
        match maybe_bin {
            Some(name) => {
                *bin_counts.entry(name.clone()).or_insert(0) += 1;
            }
            None => {
                unsorted_count += 1;
            }
        }
    }

    let executed_steps = match solver {
        CliMbdSolver::Pgs => sim_steps,
        CliMbdSolver::Ipc => sim_steps.min(600),
    };
    let jam_count = jammed_body_ids.len();

    let report = MbdReport {
        preset: preset.as_str().to_string(),
        solver: solver.as_str().to_string(),
        coins,
        steps: executed_steps,
        bin_counts,
        unsorted_count,
        jammed_body_ids,
        jam_count,
        max_penetration_m,
        min_distance_m,
        runtime_ms,
    };

    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
    }

    let bins_str: Vec<String> = report
        .bin_counts
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    let mut out = format!(
        "mbd preset={} solver={} coins={} steps={} runtime={:.2} ms\n",
        report.preset, report.solver, report.coins, report.steps, report.runtime_ms
    );
    out.push_str(&format!(
        "  bins: [{}], unsorted={}, jams={}\n",
        bins_str.join(", "),
        report.unsorted_count,
        report.jam_count
    ));
    if let Some(pen) = report.max_penetration_m {
        out.push_str(&format!("  max_penetration={pen:.6} m\n"));
    }
    if let Some(dist) = report.min_distance_m {
        out.push_str(&format!("  min_distance={dist:.6} m\n"));
    }
    Ok(out)
}

/// Runs a continuum fluid dynamics analysis (`calibr cfd`).
pub fn cmd_cfd(mode: CliCfdMode) -> Result<String, CliError> {
    match mode {
        CliCfdMode::Pipe {
            head_m,
            diameter_m,
            length_m,
            piston_area_m2,
            demand_m3_s,
            json,
        } => cmd_cfd_pipe(
            head_m,
            diameter_m,
            length_m,
            piston_area_m2,
            demand_m3_s,
            json,
        ),
        CliCfdMode::Wing {
            span,
            root_chord,
            tip_chord,
            alpha,
            airspeed,
            rho,
            sweep,
            dihedral,
            twist,
            json,
        } => cmd_cfd_wing(
            span, root_chord, tip_chord, alpha, airspeed, rho, sweep, dihedral, twist, json,
        ),
        CliCfdMode::Lbm {
            nx,
            ny,
            nz,
            steps,
            viscosity,
            body_force_x,
            json,
        } => cmd_cfd_lbm(nx, ny, nz, steps, viscosity, body_force_x, json),
    }
}

fn cmd_cfd_pipe(
    head_m: f64,
    diameter_m: f64,
    length_m: f64,
    piston_area_m2: f64,
    demand_m3_s: f64,
    json: bool,
) -> Result<String, CliError> {
    for (flag, val) in [
        ("head-m", head_m),
        ("diameter-m", diameter_m),
        ("length-m", length_m),
        ("piston-area-m2", piston_area_m2),
    ] {
        if !val.is_finite() || val <= 0.0 {
            return Err(CliError::InvalidArgs(format!(
                "{flag} must be finite and > 0, got {val}"
            )));
        }
    }
    if !demand_m3_s.is_finite() {
        return Err(CliError::InvalidArgs(format!(
            "demand-m3-s must be finite, got {demand_m3_s}"
        )));
    }

    let mut net = PipeNetwork::new();
    net.nodes = vec![
        NetworkNode::FixedHead {
            head_m,
            elevation_m: 0.0,
        },
        NetworkNode::Junction {
            elevation_m: 0.0,
            demand_m3_s,
        },
        NetworkNode::FixedHead {
            head_m: 0.0,
            elevation_m: 0.0,
        },
    ];
    net.pipes = vec![PipeSegment {
        from: 0,
        to: 1,
        length_m,
        diameter_m,
        roughness_m: 4.5e-5,
        minor_loss_k: 0.5,
    }];
    net.valves = vec![OrificeValve {
        from: 1,
        to: 2,
        area_m2: 0.25 * std::f64::consts::PI * diameter_m * diameter_m * 0.25,
        discharge_coeff: 0.65,
        opening_fraction: 0.5,
    }];
    net.piston_ports = vec![HydraulicPistonPort::new(1, piston_area_m2)];

    let sol = net.solve_steady(1e-9, 100)?;
    let report = CfdPipeReport {
        mode: "pipe".to_string(),
        heads_m: sol.heads_m,
        pressures_pa: sol.pressures_pa,
        pipe_flows_m3_s: sol.pipe_flows_m3_s,
        valve_flows_m3_s: sol.valve_flows_m3_s,
        piston_forces_n: sol.piston_forces_n,
        max_head_residual_m: sol.max_head_residual_m,
        max_flow_residual_m3_s: sol.max_flow_residual_m3_s,
        iterations: sol.iterations,
    };

    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
    }

    let junction_head = report.heads_m.get(1).copied().unwrap_or(0.0);
    let pipe_flow = report.pipe_flows_m3_s.first().copied().unwrap_or(0.0);
    let piston_force = report.piston_forces_n.first().copied().unwrap_or(0.0);
    Ok(format!(
        "cfd pipe: junction_head={junction_head:.4} m, pipe_flow={pipe_flow:.6} m^3/s, piston_force={piston_force:.2} N, iters={}\n",
        report.iterations
    ))
}

#[allow(clippy::too_many_arguments)]
fn cmd_cfd_wing(
    span: f64,
    root_chord: f64,
    tip_chord: f64,
    alpha: f64,
    airspeed: f64,
    rho: f64,
    sweep: f64,
    dihedral: f64,
    twist: f64,
    json: bool,
) -> Result<String, CliError> {
    let planform = WingPlanform {
        span_m: span,
        root_chord_m: root_chord,
        tip_chord_m: tip_chord,
        sweep_deg: sweep,
        dihedral_deg: dihedral,
        twist_deg: twist,
    };
    let res = solve_wing_vlm(&planform, alpha, airspeed, rho)?;
    let report = CfdWingReport {
        mode: "wing".to_string(),
        span_m: span,
        root_chord_m: root_chord,
        tip_chord_m: tip_chord,
        alpha_deg: alpha,
        airspeed_m_s: airspeed,
        reference_area_m2: planform.reference_area_m2(),
        aspect_ratio: planform.aspect_ratio(),
        cl: res.cl,
        cd_induced: res.cd_induced,
        cm_pitch: res.cm_pitch,
        lift_n: res.lift_n,
    };

    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
    }

    Ok(format!(
        "cfd wing (span={:.2} m, cr={:.2} m, ct={:.2} m, alpha={:.2} deg, V={:.2} m/s): C_L={:.5}, C_Di={:.5}, C_M={:.5}, lift={:.2} N\n",
        report.span_m,
        report.root_chord_m,
        report.tip_chord_m,
        report.alpha_deg,
        report.airspeed_m_s,
        report.cl,
        report.cd_induced,
        report.cm_pitch,
        report.lift_n
    ))
}

fn cmd_cfd_lbm(
    nx: usize,
    ny: usize,
    nz: usize,
    steps: usize,
    viscosity: f64,
    body_force_x: f64,
    json: bool,
) -> Result<String, CliError> {
    if nx < 2 || ny < 4 || nz < 1 {
        return Err(CliError::InvalidArgs(format!(
            "LBM channel requires nx >= 2, ny >= 4, nz >= 1, got ({nx}, {ny}, {nz})"
        )));
    }
    if steps == 0 {
        return Err(CliError::InvalidArgs("LBM steps must be >= 1".to_string()));
    }

    let cfg = LbmConfig {
        dims: [nx, ny, nz],
        periodic: [true, false, true],
        viscosity,
        body_force: [body_force_x, 0.0, 0.0],
        initial_density: 1.0,
        n_steps: steps,
    };
    let mut grid = LbmGrid::new(cfg)?;
    // Set no-slip solid walls at y = 0 and y = ny - 1 for Poiseuille channel flow.
    for z in 0..nz {
        for x in 0..nx {
            grid.set_solid(x, 0, z, true)?;
            grid.set_solid(x, ny - 1, z, true)?;
        }
    }

    let res = grid.run(steps);
    let mut peak_velocity = 0.0_f64;
    for v in &res.velocity {
        peak_velocity = peak_velocity.max(v[0]);
    }
    let mid_x = nx / 2;
    let mut flow_rate = 0.0_f64;
    for z in 0..nz {
        for y in 1..(ny - 1) {
            let idx = grid.cell_index(mid_x, y, z);
            flow_rate += res.velocity[idx][0];
        }
    }

    let report = CfdLbmReport {
        mode: "lbm".to_string(),
        dims: [nx, ny, nz],
        steps_completed: res.steps_completed,
        peak_velocity,
        flow_rate,
        wall_force: res.wall_force,
    };

    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
    }

    Ok(format!(
        "cfd lbm ({}x{}x{}, steps={}): peak_velocity={:.6}, flow_rate={:.6}\n",
        nx, ny, nz, report.steps_completed, report.peak_velocity, report.flow_rate
    ))
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale3(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

fn make_vertical_baffle_mesh(
    x_m: f64,
    y_half_m: f64,
    z_bottom_m: f64,
    z_top_m: f64,
) -> StaticColliderSpec {
    let half_t = 0.008_f64;
    let xm = x_m - half_t;
    let xp = x_m + half_t;
    let positions_m = vec![
        [xm, -y_half_m, z_bottom_m],
        [xm, y_half_m, z_bottom_m],
        [xm, y_half_m, z_top_m],
        [xm, -y_half_m, z_top_m],
        [xp, -y_half_m, z_bottom_m],
        [xp, y_half_m, z_bottom_m],
        [xp, y_half_m, z_top_m],
        [xp, -y_half_m, z_top_m],
    ];
    let triangles = vec![[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]];
    StaticColliderSpec {
        name: format!("baffle_x_{x_m:.3}"),
        shape: ContactShape::StaticTriMesh {
            positions_m,
            triangles,
        },
        mu_static: 0.3,
        mu_kinetic: 0.3,
        mu_rolling: 0.0,
        restitution: 0.05,
    }
}

fn build_coin_sorter_scene(coins: usize) -> (ContactSceneSpec, usize) {
    let theta = 15.0_f64.to_radians();
    let tangent = [theta.cos(), 0.0, -theta.sin()];
    let normal = [theta.sin(), 0.0, theta.cos()];
    let lateral = [0.0, 1.0, 0.0];

    let spacing_m = 0.042;
    let feed_end_m = 0.06 + (coins as f64) * spacing_m;
    let slot10 = RampSlot {
        bin_name: "10_sen".to_string(),
        start_m: feed_end_m + 0.06,
        end_m: feed_end_m + 0.24,
        opening_width_m: 0.0195,
    };
    let slot20 = RampSlot {
        bin_name: "20_sen".to_string(),
        start_m: slot10.end_m + 0.04,
        end_m: slot10.end_m + 0.22,
        opening_width_m: 0.0214,
    };
    let slot50 = RampSlot {
        bin_name: "50_sen".to_string(),
        start_m: slot20.end_m + 0.04,
        end_m: slot20.end_m + 0.22,
        opening_width_m: 0.0235,
    };
    let ramp_length_m = slot50.end_m + 0.15;
    let floor_z = 0.05_f64;
    let origin_z = floor_z + ramp_length_m * theta.sin() + 0.12;
    let origin_m = [0.0, 0.0, origin_z];

    let ramp_point = |s: f64, y: f64, z_off: f64| -> [f64; 3] {
        add3(
            origin_m,
            add3(
                scale3(tangent, s),
                add3(scale3(lateral, y), scale3(normal, z_off)),
            ),
        )
    };

    let coin_rot = [
        [tangent[0], lateral[0], normal[0]],
        [tangent[1], lateral[1], normal[1]],
        [tangent[2], lateral[2], normal[2]],
    ];

    let mut coin_specs = Vec::with_capacity(coins);
    for idx in 0..coins {
        let (kind_name, diam_mm, thick_mm, mass_g) = match idx % 3 {
            0 => ("10_sen", 18.80, 1.50, 2.98),
            1 => ("20_sen", 20.60, 1.75, 4.18),
            _ => ("50_sen", 22.65, 1.92, 5.66),
        };
        let radius_m = 0.5 * diam_mm * MM_TO_M;
        let thickness_m = thick_mm * MM_TO_M;
        let mass_kg = mass_g * 1e-3;
        let i_zz = 0.5 * mass_kg * radius_m * radius_m;
        let i_xx = (1.0 / 12.0) * mass_kg * (3.0 * radius_m * radius_m + thickness_m * thickness_m);

        let s_pos = (feed_end_m - 0.02) - (idx as f64) * spacing_m;
        let pos = ramp_point(s_pos, 0.0, 0.5 * thickness_m + 5e-5);
        let body_id = idx + 1;
        coin_specs.push(ContactBodySpec {
            id: body_id,
            name: format!("{kind_name}_{body_id:03}"),
            shape: ContactShape::CylinderDisk {
                radius_m,
                thickness_m,
            },
            mass_kg,
            inertia_diag_kg_m2: [i_xx, i_xx, i_zz],
            initial_pos_m: pos,
            initial_rot: coin_rot,
            initial_vel_m_s: scale3(tangent, 0.15),
            initial_omega_rad_s: [0.0; 3],
            mu_static: 0.22,
            mu_kinetic: 0.22,
            mu_rolling: 0.005,
            restitution: 0.08,
        });
    }

    let x10_start = ramp_point(slot10.start_m, 0.0, 0.0)[0];
    let x10_end = ramp_point(slot10.end_m, 0.0, 0.0)[0];
    let z10_start_under = ramp_point(slot10.start_m, 0.0, -0.020)[2];
    let z10_under = ramp_point(slot10.end_m + 0.025, 0.0, -0.020)[2];
    let x20_end = ramp_point(slot20.end_m, 0.0, 0.0)[0];
    let z20_under = ramp_point(slot20.end_m + 0.025, 0.0, -0.020)[2];
    let x50_end = ramp_point(slot50.end_m, 0.0, 0.0)[0];
    let z50_under = ramp_point(slot50.end_m + 0.025, 0.0, -0.020)[2];

    let div_10_start = x10_start - 0.025;
    let div_10_20 = x10_end + 0.015;
    let div_20_50 = x20_end + 0.015;
    let div_50_end = x50_end + 0.025;
    let bin_y_half = 0.06_f64;

    let static_colliders = vec![
        StaticColliderSpec {
            name: "coin_sorter_ramp".to_string(),
            shape: ContactShape::StaticSlottedRamp {
                origin_m,
                tangent,
                normal,
                lateral,
                length_m: ramp_length_m,
                width_m: 0.024,
                slots: vec![slot10, slot20, slot50],
            },
            mu_static: 0.22,
            mu_kinetic: 0.22,
            mu_rolling: 0.005,
            restitution: 0.05,
        },
        StaticColliderSpec {
            name: "bin_floor".to_string(),
            shape: ContactShape::StaticPlane {
                origin_m: [0.0, 0.0, floor_z],
                normal: [0.0, 0.0, 1.0],
            },
            mu_static: 0.5,
            mu_kinetic: 0.4,
            mu_rolling: 0.02,
            restitution: 0.05,
        },
        StaticColliderSpec {
            name: "bin_wall_neg_y".to_string(),
            shape: ContactShape::StaticPlane {
                origin_m: [0.0, -bin_y_half, floor_z],
                normal: [0.0, 1.0, 0.0],
            },
            mu_static: 0.3,
            mu_kinetic: 0.3,
            mu_rolling: 0.0,
            restitution: 0.05,
        },
        StaticColliderSpec {
            name: "bin_wall_pos_y".to_string(),
            shape: ContactShape::StaticPlane {
                origin_m: [0.0, bin_y_half, floor_z],
                normal: [0.0, -1.0, 0.0],
            },
            mu_static: 0.3,
            mu_kinetic: 0.3,
            mu_rolling: 0.0,
            restitution: 0.05,
        },
        make_vertical_baffle_mesh(div_10_start, bin_y_half, floor_z, z10_start_under),
        make_vertical_baffle_mesh(div_10_20, bin_y_half, floor_z, z10_under),
        make_vertical_baffle_mesh(div_20_50, bin_y_half, floor_z, z20_under),
        StaticColliderSpec {
            name: "bin_50_endstop".to_string(),
            shape: ContactShape::StaticPlane {
                origin_m: [div_50_end, 0.0, floor_z],
                normal: [-1.0, 0.0, 0.0],
            },
            mu_static: 0.3,
            mu_kinetic: 0.3,
            mu_rolling: 0.0,
            restitution: 0.05,
        },
    ];

    let catch_bins = vec![
        CatchBinSpec {
            name: "10_sen".to_string(),
            min_m: [div_10_start, -bin_y_half - 0.005, floor_z - 0.01],
            max_m: [div_10_20, bin_y_half + 0.005, z10_under + 0.01],
        },
        CatchBinSpec {
            name: "20_sen".to_string(),
            min_m: [div_10_20, -bin_y_half - 0.005, floor_z - 0.01],
            max_m: [div_20_50, bin_y_half + 0.005, z20_under + 0.01],
        },
        CatchBinSpec {
            name: "50_sen".to_string(),
            min_m: [div_20_50, -bin_y_half - 0.005, floor_z - 0.01],
            max_m: [div_50_end, bin_y_half + 0.005, z50_under + 0.01],
        },
    ];

    let max_travel_m = ramp_length_m;
    let est_time_s = (2.0 * max_travel_m / 0.45).sqrt() + 0.9;
    let steps = ((est_time_s / 2e-3).ceil() as usize).clamp(400, 3200);

    let scene = ContactSceneSpec {
        bodies: coin_specs,
        static_colliders,
        catch_bins,
        gravity_m_s2: [0.0, 0.0, -9.81],
    };
    (scene, steps)
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use crate::commands::{Cli, dispatch};

    #[test]
    fn cli_mbd_coin_sorter_and_cfd_wing_pipe_lbm_pass() -> Result<(), Box<dyn std::error::Error>> {
        // 1. MBD coin-sorter with PGS solver
        let mbd_pgs_cli = Cli::try_parse_from([
            "calibr",
            "mbd",
            "--preset",
            "coin-sorter",
            "--solver",
            "pgs",
            "--coins",
            "6",
            "--json",
        ])?;
        let mbd_pgs_json = dispatch(mbd_pgs_cli)?;
        let pgs_val: serde_json::Value = serde_json::from_str(&mbd_pgs_json)?;
        assert_eq!(pgs_val["preset"], serde_json::json!("coin-sorter"));
        assert_eq!(pgs_val["solver"], serde_json::json!("pgs"));
        assert_eq!(pgs_val["coins"], serde_json::json!(6));
        assert_eq!(pgs_val["jam_count"], serde_json::json!(0));
        assert_eq!(pgs_val["bin_counts"]["10_sen"], serde_json::json!(2));
        assert_eq!(pgs_val["bin_counts"]["20_sen"], serde_json::json!(2));
        assert_eq!(pgs_val["bin_counts"]["50_sen"], serde_json::json!(2));

        // 2. MBD coin-sorter with IPC solver
        let mbd_ipc_cli = Cli::try_parse_from([
            "calibr",
            "mbd",
            "--preset",
            "coin-sorter",
            "--solver",
            "ipc",
            "--coins",
            "3",
            "--json",
        ])?;
        let mbd_ipc_json = dispatch(mbd_ipc_cli)?;
        let ipc_val: serde_json::Value = serde_json::from_str(&mbd_ipc_json)?;
        assert_eq!(ipc_val["solver"], serde_json::json!("ipc"));
        assert_eq!(ipc_val["coins"], serde_json::json!(3));
        assert!(ipc_val["runtime_ms"].as_f64().unwrap_or(-1.0) >= 0.0);

        // 3. CFD pipe network with hydraulic piston
        let pipe_cli = Cli::try_parse_from(["calibr", "cfd", "pipe", "--json"])?;
        let pipe_json = dispatch(pipe_cli)?;
        let pipe_val: serde_json::Value = serde_json::from_str(&pipe_json)?;
        assert_eq!(pipe_val["mode"], serde_json::json!("pipe"));
        let piston_force = pipe_val["piston_forces_n"][0]
            .as_f64()
            .ok_or("missing piston force")?;
        assert!(piston_force > 0.0 && piston_force.is_finite());

        // 4. CFD wing VLM
        let wing_cli = Cli::try_parse_from([
            "calibr",
            "cfd",
            "wing",
            "--span",
            "10.0",
            "--root-chord",
            "1.5",
            "--tip-chord",
            "0.8",
            "--alpha",
            "5.0",
            "--airspeed",
            "50.0",
            "--json",
        ])?;
        let wing_json = dispatch(wing_cli)?;
        let wing_val: serde_json::Value = serde_json::from_str(&wing_json)?;
        assert_eq!(wing_val["mode"], serde_json::json!("wing"));
        let cl = wing_val["cl"].as_f64().ok_or("missing cl")?;
        let cdi = wing_val["cd_induced"]
            .as_f64()
            .ok_or("missing cd_induced")?;
        let lift_n = wing_val["lift_n"].as_f64().ok_or("missing lift_n")?;
        assert!(cl > 0.2 && cl < 0.8);
        assert!(cdi > 0.0);
        assert!(lift_n > 1000.0);

        // 5. CFD LBM Poiseuille channel flow
        let lbm_cli = Cli::try_parse_from([
            "calibr", "cfd", "lbm", "--nx", "6", "--ny", "10", "--nz", "3", "--steps", "60",
            "--json",
        ])?;
        let lbm_json = dispatch(lbm_cli)?;
        let lbm_val: serde_json::Value = serde_json::from_str(&lbm_json)?;
        assert_eq!(lbm_val["mode"], serde_json::json!("lbm"));
        assert_eq!(lbm_val["steps_completed"], serde_json::json!(60));
        let peak_v = lbm_val["peak_velocity"]
            .as_f64()
            .ok_or("missing peak_velocity")?;
        let flow_rate = lbm_val["flow_rate"].as_f64().ok_or("missing flow_rate")?;
        assert!(peak_v > 0.0 && peak_v.is_finite());
        assert!(flow_rate > 0.0 && flow_rate.is_finite());

        Ok(())
    }
}
