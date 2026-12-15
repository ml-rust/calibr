//! Curated parametric sample documents shared by Calibr Studio desktop and web sandboxes.

use serde::{Deserialize, Serialize};

/// Curated parametric `.calibr` sample document shipped with Calibr Studio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StudioSample {
    /// Stable sample identifier (for example `"mounting-bracket"`).
    pub id: &'static str,
    /// Display title shown in the sample selector.
    pub title: &'static str,
    /// Short engineering summary describing geometry and workflow.
    pub subtitle: &'static str,
    /// Category badge label (`Part`, `Sheet Metal`, `Simulation`, `Parametric`, `Surface / Mold`).
    pub category: &'static str,
    /// Canonical `.calibr` CST document source.
    pub cst_source: &'static str,
}

/// Serializable metadata summary for one curated studio sample.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SampleSummary {
    /// Stable sample identifier (for example `"mounting-bracket"`).
    pub id: String,
    /// Display title shown in the sample selector.
    pub title: String,
    /// Short engineering summary describing geometry and workflow.
    pub subtitle: String,
    /// Category badge label (`Part`, `Sheet Metal`, `Simulation`, `Parametric`, `Surface / Mold`).
    pub category: String,
}

impl From<&StudioSample> for SampleSummary {
    fn from(sample: &StudioSample) -> Self {
        Self {
            id: sample.id.to_string(),
            title: sample.title.to_string(),
            subtitle: sample.subtitle.to_string(),
            category: sample.category.to_string(),
        }
    }
}

/// Canonical list of the 5 curated parametric Calibr Studio samples.
pub const CURATED_SAMPLES: &[StudioSample] = &[
    StudioSample {
        id: "mounting-bracket",
        title: "Mounting Bracket",
        subtitle: "Multi-body machined L-bracket with counterbored holes, shaft bore, and corner rounds",
        category: "Part",
        cst_source: concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "active_config 1\n",
            "param flange_w = 64 mm\n",
            "param span_y = 42 mm\n",
            "param web_h = 46 mm\n",
            "param wall = 12 mm\n",
            "body 1 \"Machined Bracket\"\n",
            "body 2 \"Bearing Clamp\"\n",
            "body 3 \"M6 Bolt A\"\n",
            "body 4 \"M6 Bolt B\"\n",
            "feature 1 extrude \"L-Flange Base\" body=1 {\n",
            "    plane = xz\n",
            "    points = [[0 mm, 0 mm], [64 mm, 0 mm], [64 mm, 12 mm], [14 mm, 12 mm], [14 mm, 46 mm], [0 mm, 46 mm]]\n",
            "    distance = span_y\n",
            "    symmetric = true\n",
            "}\n",
            "feature 2 hole \"Clamp Mount A\" body=1 deps=1 {\n",
            "    entry_point = [46 mm, -11 mm, 12 mm]\n",
            "    direction = -z\n",
            "    diameter = 6.5 mm\n",
            "    cbore_diameter = 11 mm\n",
            "    cbore_depth = 4 mm\n",
            "    depth = through\n",
            "}\n",
            "feature 3 hole \"Clamp Mount B\" body=1 deps=2 {\n",
            "    entry_point = [46 mm, 11 mm, 12 mm]\n",
            "    direction = -z\n",
            "    diameter = 6.5 mm\n",
            "    cbore_diameter = 11 mm\n",
            "    cbore_depth = 4 mm\n",
            "    depth = through\n",
            "}\n",
            "feature 4 hole \"Shaft Bore\" body=1 deps=3 {\n",
            "    entry_point = [14 mm, 0 mm, 30 mm]\n",
            "    direction = -x\n",
            "    diameter = 14 mm\n",
            "    depth = through\n",
            "}\n",
            "feature 5 fillet \"Corner Rounds\" body=1 deps=4 {\n",
            "    radius = 4 mm\n",
            "    edges = near:[64 mm, -21 mm, 6 mm] | [64 mm, 21 mm, 6 mm]\n",
            "    edge_tol = 2 mm\n",
            "}\n",
            "feature 6 cylinder \"Clamp Housing\" body=2 {\n",
            "    plane = yz@14 mm\n",
            "    center = [0 mm, 30 mm]\n",
            "    radius = 12 mm\n",
            "    height = 24 mm\n",
            "}\n",
            "feature 7 hole \"Bearing Bore\" body=2 deps=6 {\n",
            "    entry_point = [38 mm, 0 mm, 30 mm]\n",
            "    direction = -x\n",
            "    diameter = 14 mm\n",
            "    depth = through\n",
            "}\n",
            "feature 8 cylinder \"Fastener M6-A\" body=3 {\n",
            "    plane = xy@4 mm\n",
            "    center = [46 mm, -11 mm]\n",
            "    radius = 3.2 mm\n",
            "    height = 12 mm\n",
            "}\n",
            "feature 9 cylinder \"Fastener M6-B\" body=4 {\n",
            "    plane = xy@4 mm\n",
            "    center = [46 mm, 11 mm]\n",
            "    radius = 3.2 mm\n",
            "    height = 12 mm\n",
            "}\n",
            "config 1 \"Production\" {\n",
            "    material = \"6061-T6\"\n",
            "    part_number = \"BRK-204\"\n",
            "}\n",
        ),
    },
    StudioSample {
        id: "sheet-metal-u-bracket",
        title: "Sheet-Metal U-Bracket",
        subtitle: "2.0 mm 5052-H32 base flange with dual 90° bends (K=0.44) and live flat-pattern unfold",
        category: "Sheet Metal",
        cst_source: concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "param thickness = 2 mm\n",
            "param k_factor = 0.44\n",
            "param bend_r = 2 mm\n",
            "body 1 \"Sheet-Metal U-Bracket\"\n",
            "feature 1 sheet_base_flange \"Base Flange\" body=1 {\n",
            "    width = 100 mm\n",
            "    depth = 60 mm\n",
            "    thickness = 2 mm\n",
            "    k_factor = 0.44\n",
            "}\n",
            "feature 2 sheet_edge_flange \"Right Edge Flange\" body=1 deps=1 {\n",
            "    edge = right\n",
            "    length = 28 mm\n",
            "    angle = 90 deg\n",
            "    radius = 2 mm\n",
            "}\n",
            "feature 3 sheet_edge_flange \"Left Edge Flange\" body=1 deps=2 {\n",
            "    edge = left\n",
            "    length = 28 mm\n",
            "    angle = 90 deg\n",
            "    radius = 2 mm\n",
            "}\n",
        ),
    },
    StudioSample {
        id: "fea-l-bracket",
        title: "6061-T6 FEA L-Bracket",
        subtitle: "Cantilever aluminum L-bracket ready for tetrahedral meshing and Von Mises static stress",
        category: "Simulation",
        cst_source: concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "active_config 1\n",
            "param arm_x = 70 mm\n",
            "param arm_z = 50 mm\n",
            "param width_y = 32 mm\n",
            "param wall = 10 mm\n",
            "body 1 \"6061-T6 FEA L-Bracket\"\n",
            "feature 1 extrude \"L-Bracket Profile\" body=1 {\n",
            "    plane = xz\n",
            "    points = [[0 mm, 0 mm], [70 mm, 0 mm], [70 mm, 10 mm], [10 mm, 10 mm], [10 mm, 50 mm], [0 mm, 50 mm]]\n",
            "    distance = width_y\n",
            "    symmetric = true\n",
            "}\n",
            "feature 2 hole \"Anchor Mount Bore\" body=1 deps=1 {\n",
            "    entry_point = [52 mm, 0 mm, 10 mm]\n",
            "    direction = -z\n",
            "    diameter = 8 mm\n",
            "    depth = through\n",
            "}\n",
            "feature 3 hole \"Load Clevis Bore\" body=1 deps=2 {\n",
            "    entry_point = [10 mm, 0 mm, 36 mm]\n",
            "    direction = -x\n",
            "    diameter = 8 mm\n",
            "    depth = through\n",
            "}\n",
            "config 1 \"6061-T6\" {\n",
            "    material = \"6061-T6\"\n",
            "    part_number = \"FEA-LBRK-01\"\n",
            "}\n",
        ),
    },
    StudioSample {
        id: "parametric-coin-sorter",
        title: "Parametric Coin Sorter",
        subtitle: "Equation-driven sorter tray with four calibrated coin drop apertures",
        category: "Parametric",
        cst_source: concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "param tray_len = 140 mm\n",
            "param tray_w = 48 mm\n",
            "param tray_h = 12 mm\n",
            "param slot_d1 = 18.5 mm\n",
            "param slot_d2 = 20.0 mm\n",
            "param slot_d3 = 22.0 mm\n",
            "param slot_d4 = 25.0 mm\n",
            "body 1 \"Parametric Coin Sorter\"\n",
            "feature 1 box \"Sorter Tray Plate\" body=1 {\n",
            "    origin = [0 mm, 0 mm, 0 mm]\n",
            "    width = tray_len\n",
            "    depth = tray_w\n",
            "    height = tray_h\n",
            "}\n",
            "feature 2 hole \"Coin Aperture 1\" body=1 deps=1 {\n",
            "    entry_point = [22 mm, 24 mm, 12 mm]\n",
            "    direction = -z\n",
            "    diameter = 18.5 mm\n",
            "    depth = through\n",
            "}\n",
            "feature 3 hole \"Coin Aperture 2\" body=1 deps=2 {\n",
            "    entry_point = [54 mm, 24 mm, 12 mm]\n",
            "    direction = -z\n",
            "    diameter = 20.0 mm\n",
            "    depth = through\n",
            "}\n",
            "feature 4 hole \"Coin Aperture 3\" body=1 deps=3 {\n",
            "    entry_point = [88 mm, 24 mm, 12 mm]\n",
            "    direction = -z\n",
            "    diameter = 22.0 mm\n",
            "    depth = through\n",
            "}\n",
            "feature 5 hole \"Coin Aperture 4\" body=1 deps=4 {\n",
            "    entry_point = [122 mm, 24 mm, 12 mm]\n",
            "    direction = -z\n",
            "    diameter = 25.0 mm\n",
            "    depth = through\n",
            "}\n",
        ),
    },
    StudioSample {
        id: "side-mirror-housing",
        title: "Automotive Side-Mirror Housing",
        subtitle: "Aerodynamic drafted injection-molded mirror shell with 3° mold draft, actuator boss, and mounting bore",
        category: "Surface / Mold",
        cst_source: concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "param housing_len = 135 mm\n",
            "param housing_w = 78 mm\n",
            "param shell_h = 46 mm\n",
            "param draft_deg = 3.0\n",
            "body 1 \"Side-Mirror Housing\"\n",
            "feature 1 extrude \"Aero Shell Blank\" body=1 {\n",
            "    plane = xy\n",
            "    points = [[0 mm, 10 mm], [26 mm, 0 mm], [108 mm, 0 mm], [135 mm, 18 mm], [135 mm, 60 mm], [104 mm, 78 mm], [22 mm, 78 mm], [0 mm, 64 mm]]\n",
            "    distance = shell_h\n",
            "}\n",
            "feature 2 draft \"Outer Mold Draft 3deg\" body=1 deps=1 {\n",
            "    pull_direction = [0, 0, 1]\n",
            "    neutral_origin = [0 mm, 0 mm, 0 mm]\n",
            "    angle_deg = draft_deg\n",
            "}\n",
            "feature 3 hole \"Actuator Harness Bore\" body=1 deps=2 {\n",
            "    entry_point = [42 mm, 39 mm, 46 mm]\n",
            "    direction = -z\n",
            "    diameter = 16 mm\n",
            "    depth = through\n",
            "}\n",
            "feature 4 hole \"Mirror Mount Boss\" body=1 deps=3 {\n",
            "    entry_point = [98 mm, 39 mm, 46 mm]\n",
            "    direction = -z\n",
            "    diameter = 10 mm\n",
            "    depth = through\n",
            "}\n",
        ),
    },
];

/// Returns all 5 curated [`StudioSample`] definitions.
#[must_use]
pub fn curated_samples() -> Vec<StudioSample> {
    CURATED_SAMPLES.to_vec()
}

/// Returns lightweight [`SampleSummary`] records for all 5 curated samples.
#[must_use]
pub fn list_samples() -> Vec<SampleSummary> {
    CURATED_SAMPLES.iter().map(SampleSummary::from).collect()
}

/// Looks up one curated [`StudioSample`] by its stable `id`.
#[must_use]
pub fn find_sample(id: &str) -> Option<StudioSample> {
    let clean = id.trim();
    CURATED_SAMPLES
        .iter()
        .find(|sample| sample.id == clean)
        .copied()
}
