//! Blind AXP `0.2.0` dogfooding actor, independent oracle auditor, and scenario harness.

pub mod actor;
pub mod auditor;
pub mod scenario;

pub use actor::{
    ActorError, ActorRunTrace, BlindActorDriver, BlindActorSession, ScriptedBlindActor,
    ScriptedStep, ToolCallRecord, run_blind_actor,
};
pub use auditor::{
    AuditReport, AuditorError, DogfoodTicket, FrictionMetrics, IndependentAuditor,
    OracleCheckResult, TicketCategory,
};
pub use scenario::{
    BboxOracleSpec, OracleSpec, ScenarioError, ScenarioSpec, load_scenario, load_scenarios_dir,
};
