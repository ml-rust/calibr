//! Parallel determinism test comparing 1-thread vs 32-thread regeneration.

use std::collections::BTreeMap;

use calibr_features::rayon::ThreadPoolBuilder;
use calibr_features::{EvaluatorConfig, PartEvaluation, evaluate_document};
use calibr_model::{BodyId, CstDocument};

fn build_complex_multibody_document() -> Result<CstDocument, Box<dyn std::error::Error>> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param base_w = 120 mm\n",
        "param base_d = 60 mm\n",
        "param base_h = 8 mm\n",
        "body 1 \"Chassis\"\n",
        "body 2 \"PinCluster\"\n",
        "body 3 \"RotorRing\"\n",
        "body 4 \"CounterWeight\"\n",
        "feature 1 box \"BasePlate\" body=1 {\n",
        "    width = base_w\n",
        "    depth = base_d\n",
        "    height = base_h\n",
        "}\n",
        "feature 2 box \"PinSeed\" body=2 {\n",
        "    origin = [10 mm, 10 mm, 8 mm]\n",
        "    width = 8 mm\n",
        "    depth = 40 mm\n",
        "    height = 6 mm\n",
        "}\n",
        "feature 4 box \"ArmSeed\" body=3 {\n",
        "    origin = [-3 mm, -3 mm, 0 mm]\n",
        "    width = 18 mm\n",
        "    depth = 6 mm\n",
        "    height = 5 mm\n",
        "}\n",
        "feature 3 circular_pattern \"ArmSeedArray\" body=3 deps=4 {\n",
        "    source = 3\n",
        "    axis_origin = [0 mm, 0 mm, 0 mm]\n",
        "    axis = z\n",
        "    step_angle = 45 deg\n",
        "    count = 8\n",
        "}\n",
        "feature 5 box \"WeightSeed\" body=4 {\n",
        "    origin = [200 mm, 0 mm, 0 mm]\n",
        "    width = 12 mm\n",
        "    depth = 10 mm\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 6 linear_pattern \"PinArray\" body=1 deps=1,2 {\n",
        "    source = 2\n",
        "    target = 1\n",
        "    mode = merge\n",
        "    consume_source = true\n",
        "    direction = x\n",
        "    spacing = 18 mm\n",
        "    count = 6\n",
        "}\n",
        "feature 7 hole \"PlateBore\" body=1 deps=6 {\n",
        "    entry_point = [60 mm, 30 mm, 8 mm]\n",
        "    direction = -z\n",
        "    diameter = 6 mm\n",
        "}\n",
        "feature 8 linear_pattern \"WeightArray\" body=4 deps=5 {\n",
        "    direction = x\n",
        "    spacing = 8 mm\n",
        "    count = 6\n",
        "}\n",
        "feature 9 mirror \"MirroredWeight\" body=4 deps=8 {\n",
        "    origin = [200 mm, 0 mm, 0 mm]\n",
        "    plane = yz\n",
        "    keep_original = true\n",
        "    merge = true\n",
        "}\n",
    );

    Ok(CstDocument::parse(src)?)
}

fn evaluate_in_pool(
    doc: &CstDocument,
    threads: usize,
) -> Result<PartEvaluation, Box<dyn std::error::Error>> {
    let pool = ThreadPoolBuilder::new().num_threads(threads).build()?;
    let sketches = BTreeMap::new();
    let cfg = EvaluatorConfig {
        parallel: true,
        validate_topology: true,
        ..EvaluatorConfig::default()
    };
    Ok(pool.install(|| evaluate_document(doc, None, &sketches, &cfg))?)
}

fn assert_mass_props_bit_identical(
    a: &calibr_features::BodyState,
    b: &calibr_features::BodyState,
    id: BodyId,
) -> Result<(), Box<dyn std::error::Error>> {
    if a.mass.volume.to_bits() != b.mass.volume.to_bits() {
        return Err(format!("body {id} volume bit mismatch").into());
    }
    if a.mass.surface_area.to_bits() != b.mass.surface_area.to_bits() {
        return Err(format!("body {id} surface_area bit mismatch").into());
    }
    if a.mass.mass.to_bits() != b.mass.mass.to_bits() {
        return Err(format!("body {id} mass bit mismatch").into());
    }
    for k in 0..3 {
        if a.mass.centroid[k].to_bits() != b.mass.centroid[k].to_bits() {
            return Err(format!("body {id} centroid[{k}] bit mismatch").into());
        }
        if a.mass.principal_moments[k].to_bits() != b.mass.principal_moments[k].to_bits() {
            return Err(format!("body {id} principal_moments[{k}] bit mismatch").into());
        }
    }
    Ok(())
}

#[test]
fn eval_1_core_vs_32_core_is_bit_identical() -> Result<(), Box<dyn std::error::Error>> {
    let doc = build_complex_multibody_document()?;

    let eval_1 = evaluate_in_pool(&doc, 1)?;
    let eval_32 = evaluate_in_pool(&doc, 32)?;

    assert_eq!(eval_1.digest, eval_32.digest);
    assert_eq!(eval_1.bodies.len(), 3);
    assert_eq!(eval_32.bodies.len(), 3);

    let keys_1: Vec<BodyId> = eval_1.bodies.keys().copied().collect();
    let keys_32: Vec<BodyId> = eval_32.bodies.keys().copied().collect();
    assert_eq!(keys_1, keys_32);

    for bid in keys_1 {
        let b1 = eval_1.bodies.get(&bid).ok_or("missing 1-core body")?;
        let b32 = eval_32.bodies.get(&bid).ok_or("missing 32-core body")?;
        assert_eq!(b1.solid.topology_counts(), b32.solid.topology_counts());
        assert_mass_props_bit_identical(b1, b32, bid)?;
    }

    let c1 = eval_1
        .combined_mass
        .as_ref()
        .ok_or("missing 1-core combined")?;
    let c32 = eval_32
        .combined_mass
        .as_ref()
        .ok_or("missing 32-core combined")?;
    assert_eq!(c1.volume.to_bits(), c32.volume.to_bits());
    assert_eq!(c1.surface_area.to_bits(), c32.surface_area.to_bits());
    assert_eq!(c1.mass.to_bits(), c32.mass.to_bits());
    for k in 0..3 {
        assert_eq!(c1.centroid[k].to_bits(), c32.centroid[k].to_bits());
    }
    Ok(())
}
