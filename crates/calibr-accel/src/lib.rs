//! Sandboxed conditional rules engine and analytical mechanical design accelerators
//! (involute gears, stepped shafts, VDI 2230 bolted joints, ISO 281 rolling bearings,
//! and helical compression springs) for Calibr.

pub mod bearings_springs;
pub mod bolted_joint;
pub mod error;
pub mod gears;
pub mod rules;
pub mod shaft;

pub use bearings_springs::{
    BearingKind, BearingLifeResult, BearingSpec, CompressionSpringResult, CompressionSpringSpec,
    compute_bearing_life, compute_compression_spring,
};
pub use bolted_joint::{BoltedJointResult, BoltedJointSpec, compute_bolted_joint};
pub use error::AccelError;
pub use gears::{
    GearGeometry, GearLoadSpec, GearSpec, GearStressResult, build_gear_solid,
    build_involute_gear_profile, compute_gear_geometry, compute_gear_stress,
};
pub use rules::{
    ArithOp, CompareOp, RuleAction, RuleCond, RuleEvalReport, RuleExpr, RuleSet, RuleValueExpr,
    RuleWarning, evaluate_rules,
};
pub use shaft::{
    BearingSupport, RadialLoad, ShaftAnalysisResult, ShaftSegment, ShaftSpec, ShaftStationResult,
    analyze_shaft, build_shaft_solid,
};
