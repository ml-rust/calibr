//! Instanced assembly DAG, SE(3) mate solver, standard hardware library,
//! interference checks, and eBOM/mBOM for Calibr.

use thiserror::Error;

/// Errors returned by assembly mating and interference checks.
#[derive(Debug, Error)]
pub enum AssemblyError {
    /// Assembly mates are mutually inconsistent.
    #[error("conflicting assembly mates: {0}")]
    MateConflict(String),
    /// Referenced component instance does not exist.
    #[error("unknown instance id: {0}")]
    UnknownInstance(u64),
}

/// Stable identifier for a component instance inside an assembly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InstanceId(pub u64);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_id_ordering_is_deterministic() {
        assert!(InstanceId(10) < InstanceId(20));
    }
}
