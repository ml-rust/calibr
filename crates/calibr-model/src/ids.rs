//! Deterministic identifiers and BLAKE3 content hashes for parametric models.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::ModelError;

/// Stable identifier for a feature node inside a Calibr document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FeatureId(pub u64);

impl fmt::Display for FeatureId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Stable identifier for a solid or surface body inside a multi-body part document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BodyId(pub u64);

impl fmt::Display for BodyId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Stable identifier for a configuration / family-table variant inside a document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ConfigId(pub u64);

impl fmt::Display for ConfigId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Monotonic revision identifier for local WAL or history records.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RevisionId(pub u64);

impl fmt::Display for RevisionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// 256-bit BLAKE3 content digest used for deterministic model and checkpoint keys.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ContentHash(pub [u8; 32]);

impl ContentHash {
    /// All-zero sentinel hash.
    pub const ZERO: Self = Self([0u8; 32]);

    /// Computes the BLAKE3 digest of `bytes`.
    #[inline]
    pub fn of_bytes(bytes: &[u8]) -> Self {
        Self(*blake3::hash(bytes).as_bytes())
    }

    /// Returns the digest encoded as 64 lowercase hexadecimal ASCII characters.
    pub fn to_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        const HEX: &[u8; 16] = b"0123456789abcdef";
        for &byte in &self.0 {
            out.push(char::from(HEX[usize::from(byte >> 4)]));
            out.push(char::from(HEX[usize::from(byte & 0x0f)]));
        }
        out
    }

    /// Parses a 64-character hexadecimal string (upper or lower case) into a [`ContentHash`].
    pub fn from_hex(hex: &str) -> Result<Self, ModelError> {
        let hash = blake3::Hash::from_hex(hex)
            .map_err(|err| ModelError::InvalidContentHash(err.to_string()))?;
        Ok(Self(*hash.as_bytes()))
    }
}

impl fmt::Debug for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ContentHash({})", self.to_hex())
    }
}

impl fmt::Display for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_hash_round_trips_hex_and_orders_deterministically()
    -> Result<(), Box<dyn std::error::Error>> {
        let h1 = ContentHash::of_bytes(b"calibr 1\nunits mm\n");
        let h2 = ContentHash::of_bytes(b"calibr 1\nunits in\n");
        assert_ne!(h1, h2);

        let hex = h1.to_hex();
        assert_eq!(hex.len(), 64);
        let parsed = ContentHash::from_hex(&hex)?;
        assert_eq!(parsed, h1);

        let upper = hex.to_ascii_uppercase();
        assert_eq!(ContentHash::from_hex(&upper)?, h1);

        assert!(ContentHash::from_hex("deadbeef").is_err());
        assert!(ContentHash::from_hex(&"z".repeat(64)).is_err());

        assert!(FeatureId(1) < FeatureId(2));
        assert!(BodyId(1) < BodyId(2));
        assert!(ConfigId(1) < ConfigId(2));
        assert!(RevisionId(1) < RevisionId(2));
        Ok(())
    }
}
