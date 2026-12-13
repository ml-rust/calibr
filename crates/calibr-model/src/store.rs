//! Disposable embedded local cache (`redb` + bytecheck-validated `rkyv`) for WAL crash
//! recovery, bounded undo/redo ring buffer, and content-addressed B-Rep checkpoints.

use std::collections::VecDeque;
use std::path::Path;

use redb::{Database, ReadableDatabase, ReadableTable, ReadableTableMetadata, TableDefinition};
use serde::{Deserialize, Serialize};

use crate::config::Configuration;
use crate::cst::{CstDocument, FeatureDecl};
use crate::dag::RollbackCursor;
use crate::error::ModelError;
use crate::ids::{BodyId, ConfigId, ContentHash, FeatureId};
use crate::lifecycle::LifecycleState;
use crate::patch::{CstPatch, PatchOp};
use crate::units::Unit;

const STORE_SCHEMA_VERSION: u64 = 1;

const META_SCHEMA_VERSION: &str = "schema_version";
const META_WAL_NEXT_SEQ: &str = "wal_next_seq";
const META_CHECKPOINT_NEXT_SEQ: &str = "checkpoint_next_seq";
const META_CHECKPOINT_TOTAL_BYTES: &str = "checkpoint_total_bytes";
const UNDO_DEFAULT_KEY: &str = "default";

const META: TableDefinition<'_, &str, u64> = TableDefinition::new("meta");
const WAL: TableDefinition<'_, ([u8; 32], u64), &[u8]> = TableDefinition::new("wal");
const UNDO_STATE: TableDefinition<'_, &str, &[u8]> = TableDefinition::new("undo_state");
const CHECKPOINTS: TableDefinition<'_, [u8; 32], &[u8]> = TableDefinition::new("checkpoints");
const CHECKPOINT_LRU: TableDefinition<'_, u64, [u8; 32]> = TableDefinition::new("checkpoint_lru");

/// Configuration bounds for [`ModelStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelStoreConfig {
    /// Maximum number of entries retained in the persisted undo/redo ring buffer.
    pub undo_capacity: usize,
    /// Maximum number of B-Rep checkpoints retained before LRU eviction.
    pub max_checkpoint_entries: usize,
    /// Maximum total payload bytes across cached checkpoints before LRU eviction.
    pub max_checkpoint_bytes: u64,
}

impl Default for ModelStoreConfig {
    fn default() -> Self {
        Self {
            undo_capacity: 128,
            max_checkpoint_entries: 256,
            max_checkpoint_bytes: 256 * 1024 * 1024,
        }
    }
}

/// Invertible undo/redo history item pairing an inverse undo patch with its forward redo patch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UndoEntry {
    /// Inverse patch restoring the prior document state.
    pub undo: CstPatch,
    /// Forward patch re-applying the mutation.
    pub redo: CstPatch,
}

impl UndoEntry {
    /// Creates an [`UndoEntry`] from paired undo and redo patches.
    pub fn new(undo: CstPatch, redo: CstPatch) -> Self {
        Self { undo, redo }
    }
}

impl From<(CstPatch, CstPatch)> for UndoEntry {
    fn from((undo, redo): (CstPatch, CstPatch)) -> Self {
        Self { undo, redo }
    }
}

impl From<CstPatch> for UndoEntry {
    fn from(patch: CstPatch) -> Self {
        Self {
            undo: patch.clone(),
            redo: patch,
        }
    }
}

/// Bounded deterministic undo/redo ring buffer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UndoStack {
    capacity: usize,
    undo_buf: VecDeque<UndoEntry>,
    redo_buf: VecDeque<UndoEntry>,
}

impl UndoStack {
    /// Creates an empty [`UndoStack`] bounded to `capacity` entries (`0` disables history).
    pub fn new(capacity: usize) -> Self {
        let initial = capacity.min(1024);
        Self {
            capacity,
            undo_buf: VecDeque::with_capacity(initial),
            redo_buf: VecDeque::with_capacity(initial),
        }
    }

    /// Returns the maximum entry capacity of the undo ring buffer.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the number of entries currently available to undo.
    #[inline]
    pub fn undo_len(&self) -> usize {
        self.undo_buf.len()
    }

    /// Returns the number of entries currently available to redo.
    #[inline]
    pub fn redo_len(&self) -> usize {
        self.redo_buf.len()
    }

    /// Pushes a new undoable entry, clearing any stale redo branch and evicting the oldest entry
    /// when full.
    pub fn push_undo(&mut self, entry: impl Into<UndoEntry>) {
        self.redo_buf.clear();
        if self.capacity == 0 {
            return;
        }
        while self.undo_buf.len() >= self.capacity {
            self.undo_buf.pop_front();
        }
        self.undo_buf.push_back(entry.into());
    }

    /// Removes and returns the oldest entry from the front of the undo buffer in `O(1)` time.
    pub fn pop_oldest_undo(&mut self) -> Option<UndoEntry> {
        self.undo_buf.pop_front()
    }

    /// Pops the most recent undo entry, pushes it onto the redo stack, and returns it.
    pub fn undo(&mut self) -> Option<UndoEntry> {
        let entry = self.undo_buf.pop_back()?;
        if self.capacity > 0 {
            while self.redo_buf.len() >= self.capacity {
                self.redo_buf.pop_front();
            }
            self.redo_buf.push_back(entry.clone());
        }
        Some(entry)
    }

    /// Pops the most recent redo entry, pushes it back onto the undo stack, and returns it.
    pub fn redo(&mut self) -> Option<UndoEntry> {
        let entry = self.redo_buf.pop_back()?;
        if self.capacity > 0 {
            while self.undo_buf.len() >= self.capacity {
                self.undo_buf.pop_front();
            }
            self.undo_buf.push_back(entry.clone());
        }
        Some(entry)
    }

    /// Clears all entries from the redo branch.
    pub fn clear_redo(&mut self) {
        self.redo_buf.clear();
    }

    /// Applies `forward` atomically to `doc` and records `(inverse, forward)` in the ring buffer.
    pub fn apply_and_push(
        &mut self,
        doc: &mut CstDocument,
        forward: &CstPatch,
    ) -> Result<(), ModelError> {
        let inverse = doc.apply_patch(forward)?;
        self.push_undo(UndoEntry::new(inverse, forward.clone()));
        Ok(())
    }

    /// Undoes the latest recorded operation against `doc`.
    pub fn undo_document(&mut self, doc: &mut CstDocument) -> Result<bool, ModelError> {
        let Some(entry) = self.undo_buf.back() else {
            return Ok(false);
        };
        let _ = doc.apply_patch(&entry.undo)?;
        let _ = self.undo();
        Ok(true)
    }

    /// Redoes the latest undone operation against `doc`.
    pub fn redo_document(&mut self, doc: &mut CstDocument) -> Result<bool, ModelError> {
        let Some(entry) = self.redo_buf.back() else {
            return Ok(false);
        };
        let _ = doc.apply_patch(&entry.redo)?;
        let _ = self.redo();
        Ok(true)
    }
}

/// Content-addressed key for cached feature / B-Rep evaluation checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CheckpointKey(pub ContentHash);

impl CheckpointKey {
    /// Wraps an existing [`ContentHash`] as a [`CheckpointKey`].
    #[inline]
    pub const fn from_hash(hash: ContentHash) -> Self {
        Self(hash)
    }

    /// Returns the underlying [`ContentHash`].
    #[inline]
    pub const fn as_hash(&self) -> ContentHash {
        self.0
    }

    /// Derives a deterministic BLAKE3 [`CheckpointKey`] from configuration, rollback cursor,
    /// feature identifier, feature content hash, and upstream input checkpoint hashes.
    pub fn derive(
        config_id: Option<ConfigId>,
        rollback: RollbackCursor,
        feature_id: FeatureId,
        feature_hash: ContentHash,
        input_hashes: &[ContentHash],
    ) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"calibr:checkpoint:v1");
        match config_id {
            Some(cid) => {
                hasher.update(&[1]);
                hasher.update(&cid.0.to_le_bytes());
            }
            None => {
                hasher.update(&[0]);
            }
        }
        match rollback {
            RollbackCursor::End => {
                hasher.update(&[0]);
            }
            RollbackCursor::At(fid) => {
                hasher.update(&[1]);
                hasher.update(&fid.0.to_le_bytes());
            }
        }
        hasher.update(&feature_id.0.to_le_bytes());
        hasher.update(&feature_hash.0);
        hasher.update(&(input_hashes.len() as u64).to_le_bytes());
        for input in input_hashes {
            hasher.update(&input.0);
        }
        Self(ContentHash(*hasher.finalize().as_bytes()))
    }
}

/// Cached B-Rep checkpoint payload and LRU metadata stored in [`ModelStore`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointEntry {
    /// Content-addressed BLAKE3 key.
    pub key: CheckpointKey,
    /// Serialized B-Rep or tessellated geometry checkpoint bytes.
    pub payload: Vec<u8>,
    /// Payload length in bytes.
    pub byte_len: u64,
    /// Monotonic LRU access sequence number.
    pub last_access_seq: u64,
}

/// Disposable local cache backed by `redb` and bytecheck-validated `rkyv` archives.
#[derive(Debug)]
pub struct ModelStore {
    db: Database,
    config: ModelStoreConfig,
}

impl ModelStore {
    /// Opens or initializes a [`ModelStore`] at `path` using [`ModelStoreConfig::default`].
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        Self::open_with_config(path, ModelStoreConfig::default())
    }

    /// Opens or initializes a [`ModelStore`] at `path` with explicit capacity bounds.
    pub fn open_with_config(
        path: impl AsRef<Path>,
        config: ModelStoreConfig,
    ) -> Result<Self, ModelError> {
        let path_ref = path.as_ref();
        if let Some(parent) = path_ref.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(|err| ModelError::Store(format!("failed to create cache dir: {err}")))?;
        }

        let db = Database::create(path_ref)
            .map_err(|err| ModelError::Store(format!("failed to open redb store: {err}")))?;

        let tx = db.begin_write().map_err(store_err)?;
        {
            let mut meta = tx.open_table(META).map_err(store_err)?;
            let existing_ver = meta
                .get(META_SCHEMA_VERSION)
                .map_err(store_err)?
                .map(|g| g.value());
            if let Some(ver_val) = existing_ver {
                if ver_val != STORE_SCHEMA_VERSION {
                    return Err(ModelError::Store(format!(
                        "unsupported ModelStore schema version {ver_val} (expected {STORE_SCHEMA_VERSION})"
                    )));
                }
            } else {
                meta.insert(META_SCHEMA_VERSION, STORE_SCHEMA_VERSION)
                    .map_err(store_err)?;
                meta.insert(META_WAL_NEXT_SEQ, 1).map_err(store_err)?;
                meta.insert(META_CHECKPOINT_NEXT_SEQ, 1)
                    .map_err(store_err)?;
                meta.insert(META_CHECKPOINT_TOTAL_BYTES, 0)
                    .map_err(store_err)?;
            }
            let _ = tx.open_table(WAL).map_err(store_err)?;
            let mut undo_table = tx.open_table(UNDO_STATE).map_err(store_err)?;
            let has_undo = undo_table
                .get(UNDO_DEFAULT_KEY)
                .map_err(store_err)?
                .is_some();
            if !has_undo {
                let empty = StoredUndoStack {
                    capacity: config.undo_capacity as u64,
                    undo_buf: Vec::new(),
                    redo_buf: Vec::new(),
                };
                let bytes = encode_rkyv(&empty)?;
                undo_table
                    .insert(UNDO_DEFAULT_KEY, bytes.as_slice())
                    .map_err(store_err)?;
            }
            let _ = tx.open_table(CHECKPOINTS).map_err(store_err)?;
            let _ = tx.open_table(CHECKPOINT_LRU).map_err(store_err)?;
        }
        tx.commit().map_err(store_err)?;

        Ok(Self { db, config })
    }

    /// Returns the configured capacity bounds for this store.
    #[inline]
    pub const fn config(&self) -> ModelStoreConfig {
        self.config
    }

    /// Appends an uncommitted `patch` associated with `base_hash` to the crash-recovery WAL.
    pub fn wal_append(&self, base_hash: ContentHash, patch: &CstPatch) -> Result<u64, ModelError> {
        let stored = StoredCstPatch::try_from(patch)?;
        let bytes = encode_rkyv(&stored)?;

        let tx = self.db.begin_write().map_err(wal_err)?;
        let seq = {
            let mut meta = tx.open_table(META).map_err(wal_err)?;
            let seq = meta
                .get(META_WAL_NEXT_SEQ)
                .map_err(wal_err)?
                .map_or(1, |g| g.value());
            meta.insert(META_WAL_NEXT_SEQ, seq + 1).map_err(wal_err)?;
            let mut wal = tx.open_table(WAL).map_err(wal_err)?;
            wal.insert((base_hash.0, seq), bytes.as_slice())
                .map_err(wal_err)?;
            seq
        };
        tx.commit().map_err(wal_err)?;
        Ok(seq)
    }

    /// Loads all uncommitted WAL patches recorded for `base_hash` in append order.
    pub fn wal_load(&self, base_hash: ContentHash) -> Result<Vec<CstPatch>, ModelError> {
        let tx = self.db.begin_read().map_err(wal_err)?;
        let wal = tx.open_table(WAL).map_err(wal_err)?;
        let mut out = Vec::new();
        for item in wal
            .range((base_hash.0, 0u64)..=(base_hash.0, u64::MAX))
            .map_err(wal_err)?
        {
            let (_k, v) = item.map_err(wal_err)?;
            let stored = decode_rkyv::<StoredCstPatch>(v.value())?;
            out.push(CstPatch::try_from(stored)?);
        }
        Ok(out)
    }

    /// Removes all WAL entries associated with `base_hash`.
    pub fn wal_clear(&self, base_hash: ContentHash) -> Result<(), ModelError> {
        let tx = self.db.begin_write().map_err(wal_err)?;
        {
            let mut wal = tx.open_table(WAL).map_err(wal_err)?;
            let mut keys = Vec::new();
            for item in wal
                .range((base_hash.0, 0u64)..=(base_hash.0, u64::MAX))
                .map_err(wal_err)?
            {
                let (k, _v) = item.map_err(wal_err)?;
                keys.push(k.value());
            }
            for key in keys {
                let _ = wal.remove(key).map_err(wal_err)?;
            }
        }
        tx.commit().map_err(wal_err)?;
        Ok(())
    }

    /// Loads the persisted [`UndoStack`] ring buffer from the store.
    pub fn load_undo_stack(&self) -> Result<UndoStack, ModelError> {
        let tx = self.db.begin_read().map_err(store_err)?;
        let table = tx.open_table(UNDO_STATE).map_err(store_err)?;
        let Some(guard) = table.get(UNDO_DEFAULT_KEY).map_err(store_err)? else {
            return Ok(UndoStack::new(self.config.undo_capacity));
        };
        let stored = decode_rkyv::<StoredUndoStack>(guard.value())?;
        UndoStack::try_from(stored)
    }

    /// Persists `stack` into the store's undo/redo ring buffer table.
    pub fn save_undo_stack(&self, stack: &UndoStack) -> Result<(), ModelError> {
        let stored = StoredUndoStack::try_from(stack)?;
        let bytes = encode_rkyv(&stored)?;
        let tx = self.db.begin_write().map_err(store_err)?;
        {
            let mut table = tx.open_table(UNDO_STATE).map_err(store_err)?;
            table
                .insert(UNDO_DEFAULT_KEY, bytes.as_slice())
                .map_err(store_err)?;
        }
        tx.commit().map_err(store_err)?;
        Ok(())
    }

    /// Pushes an undoable entry into the persisted ring buffer, clearing redo history.
    pub fn push_undo(&self, entry: impl Into<UndoEntry>) -> Result<(), ModelError> {
        let mut stack = self.load_undo_stack()?;
        stack.capacity = self.config.undo_capacity;
        stack.push_undo(entry);
        self.save_undo_stack(&stack)
    }

    /// Pops and returns the latest undo entry from the persisted ring buffer.
    pub fn undo(&self) -> Result<Option<UndoEntry>, ModelError> {
        let mut stack = self.load_undo_stack()?;
        let out = stack.undo();
        self.save_undo_stack(&stack)?;
        Ok(out)
    }

    /// Pops and returns the latest redo entry from the persisted ring buffer.
    pub fn redo(&self) -> Result<Option<UndoEntry>, ModelError> {
        let mut stack = self.load_undo_stack()?;
        let out = stack.redo();
        self.save_undo_stack(&stack)?;
        Ok(out)
    }

    /// Clears the persisted redo branch.
    pub fn clear_redo(&self) -> Result<(), ModelError> {
        let mut stack = self.load_undo_stack()?;
        stack.clear_redo();
        self.save_undo_stack(&stack)
    }

    /// Stores a B-Rep checkpoint payload under `key` and enforces bounded LRU eviction.
    pub fn put_checkpoint(&self, key: CheckpointKey, payload: Vec<u8>) -> Result<(), ModelError> {
        let payload_len = payload.len() as u64;
        if self.config.max_checkpoint_entries == 0 || payload_len > self.config.max_checkpoint_bytes
        {
            return Err(ModelError::Store(format!(
                "checkpoint payload size ({payload_len} bytes) exceeds store bounds"
            )));
        }

        let tx = self.db.begin_write().map_err(store_err)?;
        {
            let mut meta = tx.open_table(META).map_err(store_err)?;
            let mut cp_table = tx.open_table(CHECKPOINTS).map_err(store_err)?;
            let mut lru_table = tx.open_table(CHECKPOINT_LRU).map_err(store_err)?;

            let mut total_bytes = meta
                .get(META_CHECKPOINT_TOTAL_BYTES)
                .map_err(store_err)?
                .map_or(0, |g| g.value());
            let seq = meta
                .get(META_CHECKPOINT_NEXT_SEQ)
                .map_err(store_err)?
                .map_or(1, |g| g.value());
            meta.insert(META_CHECKPOINT_NEXT_SEQ, seq + 1)
                .map_err(store_err)?;

            let existing_info =
                if let Some(prev_guard) = cp_table.get(key.as_hash().0).map_err(store_err)? {
                    let prev = decode_rkyv::<StoredCheckpointEntry>(prev_guard.value())?;
                    Some((prev.last_access_seq, prev.byte_len))
                } else {
                    None
                };
            if let Some((old_seq, old_len)) = existing_info {
                let _ = lru_table.remove(old_seq).map_err(store_err)?;
                total_bytes = total_bytes.saturating_sub(old_len);
            }

            let entry = StoredCheckpointEntry {
                key: key.as_hash().0,
                payload,
                byte_len: payload_len,
                last_access_seq: seq,
            };
            let encoded = encode_rkyv(&entry)?;
            cp_table
                .insert(key.as_hash().0, encoded.as_slice())
                .map_err(store_err)?;
            lru_table.insert(seq, key.as_hash().0).map_err(store_err)?;
            total_bytes = total_bytes.saturating_add(payload_len);

            let _evicted = evict_lru_in_tx(
                &mut cp_table,
                &mut lru_table,
                &mut total_bytes,
                self.config.max_checkpoint_entries,
                self.config.max_checkpoint_bytes,
            )?;
            meta.insert(META_CHECKPOINT_TOTAL_BYTES, total_bytes)
                .map_err(store_err)?;
        }
        tx.commit().map_err(store_err)?;
        Ok(())
    }

    /// Fetches a cached checkpoint by `key`, refreshing its LRU access sequence when present.
    pub fn get_checkpoint(
        &self,
        key: CheckpointKey,
    ) -> Result<Option<CheckpointEntry>, ModelError> {
        {
            let read_tx = self.db.begin_read().map_err(store_err)?;
            let cp_table = read_tx.open_table(CHECKPOINTS).map_err(store_err)?;
            if cp_table.get(key.as_hash().0).map_err(store_err)?.is_none() {
                return Ok(None);
            }
        }

        let tx = self.db.begin_write().map_err(store_err)?;
        let refreshed = {
            let mut meta = tx.open_table(META).map_err(store_err)?;
            let mut cp_table = tx.open_table(CHECKPOINTS).map_err(store_err)?;
            let mut lru_table = tx.open_table(CHECKPOINT_LRU).map_err(store_err)?;

            let Some(guard) = cp_table.get(key.as_hash().0).map_err(store_err)? else {
                return Ok(None);
            };
            let current = decode_rkyv::<StoredCheckpointEntry>(guard.value())?;
            drop(guard);

            let seq = meta
                .get(META_CHECKPOINT_NEXT_SEQ)
                .map_err(store_err)?
                .map_or(1, |g| g.value());
            meta.insert(META_CHECKPOINT_NEXT_SEQ, seq + 1)
                .map_err(store_err)?;

            let _ = lru_table
                .remove(current.last_access_seq)
                .map_err(store_err)?;
            let refreshed = StoredCheckpointEntry {
                key: current.key,
                payload: current.payload,
                byte_len: current.byte_len,
                last_access_seq: seq,
            };
            let encoded = encode_rkyv(&refreshed)?;
            cp_table
                .insert(key.as_hash().0, encoded.as_slice())
                .map_err(store_err)?;
            lru_table.insert(seq, key.as_hash().0).map_err(store_err)?;
            refreshed
        };
        tx.commit().map_err(store_err)?;

        Ok(Some(CheckpointEntry {
            key: CheckpointKey(ContentHash(refreshed.key)),
            payload: refreshed.payload,
            byte_len: refreshed.byte_len,
            last_access_seq: refreshed.last_access_seq,
        }))
    }

    /// Evicts least-recently-used checkpoints until both `max_entries` and `max_bytes` hold.
    pub fn evict_lru(&self, max_entries: usize, max_bytes: u64) -> Result<usize, ModelError> {
        let tx = self.db.begin_write().map_err(store_err)?;
        let evicted = {
            let mut meta = tx.open_table(META).map_err(store_err)?;
            let mut cp_table = tx.open_table(CHECKPOINTS).map_err(store_err)?;
            let mut lru_table = tx.open_table(CHECKPOINT_LRU).map_err(store_err)?;
            let mut total_bytes = meta
                .get(META_CHECKPOINT_TOTAL_BYTES)
                .map_err(store_err)?
                .map_or(0, |g| g.value());
            let evicted = evict_lru_in_tx(
                &mut cp_table,
                &mut lru_table,
                &mut total_bytes,
                max_entries,
                max_bytes,
            )?;
            meta.insert(META_CHECKPOINT_TOTAL_BYTES, total_bytes)
                .map_err(store_err)?;
            evicted
        };
        tx.commit().map_err(store_err)?;
        Ok(evicted)
    }

    /// Returns the number of currently cached checkpoints.
    pub fn checkpoint_count(&self) -> Result<usize, ModelError> {
        let tx = self.db.begin_read().map_err(store_err)?;
        let table = tx.open_table(CHECKPOINTS).map_err(store_err)?;
        let len = table.len().map_err(store_err)?;
        Ok(usize::try_from(len).unwrap_or(usize::MAX))
    }

    /// Returns the total payload byte size currently occupied by cached checkpoints.
    pub fn checkpoint_total_bytes(&self) -> Result<u64, ModelError> {
        let tx = self.db.begin_read().map_err(store_err)?;
        let meta = tx.open_table(META).map_err(store_err)?;
        Ok(meta
            .get(META_CHECKPOINT_TOTAL_BYTES)
            .map_err(store_err)?
            .map_or(0, |g| g.value()))
    }
}

fn evict_lru_in_tx(
    cp_table: &mut redb::Table<'_, [u8; 32], &[u8]>,
    lru_table: &mut redb::Table<'_, u64, [u8; 32]>,
    total_bytes: &mut u64,
    max_entries: usize,
    max_bytes: u64,
) -> Result<usize, ModelError> {
    let mut count = usize::try_from(cp_table.len().map_err(store_err)?).unwrap_or(usize::MAX);
    let mut evicted = 0usize;
    while count > max_entries || *total_bytes > max_bytes {
        let Some((seq_guard, key_guard)) = lru_table.pop_first().map_err(store_err)? else {
            break;
        };
        let key_bytes = key_guard.value();
        drop((seq_guard, key_guard));

        if let Some(removed) = cp_table.remove(key_bytes).map_err(store_err)? {
            let entry = decode_rkyv::<StoredCheckpointEntry>(removed.value())?;
            *total_bytes = total_bytes.saturating_sub(entry.byte_len);
            count = count.saturating_sub(1);
            evicted += 1;
        }
    }
    Ok(evicted)
}

fn store_err(err: impl std::fmt::Display) -> ModelError {
    ModelError::Store(err.to_string())
}

fn wal_err(err: impl std::fmt::Display) -> ModelError {
    ModelError::Wal(err.to_string())
}

fn encode_rkyv<T>(value: &T) -> Result<rkyv::util::AlignedVec, ModelError>
where
    T: for<'a> rkyv::Serialize<
            rkyv::api::high::HighSerializer<
                rkyv::util::AlignedVec,
                rkyv::ser::allocator::ArenaHandle<'a>,
                rkyv::rancor::Error,
            >,
        >,
{
    rkyv::to_bytes::<rkyv::rancor::Error>(value).map_err(|err| ModelError::Archive(err.to_string()))
}

fn decode_rkyv<T>(bytes: &[u8]) -> Result<T, ModelError>
where
    T: rkyv::Archive,
    T::Archived: rkyv::Portable
        + for<'a> rkyv::bytecheck::CheckBytes<rkyv::api::high::HighValidator<'a, rkyv::rancor::Error>>
        + rkyv::Deserialize<T, rkyv::api::high::HighDeserializer<rkyv::rancor::Error>>,
{
    let mut aligned: rkyv::util::AlignedVec<16> =
        rkyv::util::AlignedVec::with_capacity(bytes.len());
    aligned.extend_from_slice(bytes);
    rkyv::from_bytes::<T, rkyv::rancor::Error>(aligned.as_slice())
        .map_err(|err| ModelError::Archive(err.to_string()))
}

#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
struct StoredFeatureDecl {
    id: u64,
    kind: String,
    name: String,
    suppressed: bool,
    body: Option<u64>,
    deps: Vec<u64>,
    params: Vec<(String, String)>,
}

impl From<&FeatureDecl> for StoredFeatureDecl {
    fn from(decl: &FeatureDecl) -> Self {
        Self {
            id: decl.id.0,
            kind: decl.kind.clone(),
            name: decl.name.clone(),
            suppressed: decl.suppressed,
            body: decl.body.map(|b| b.0),
            deps: decl.deps.iter().map(|d| d.0).collect(),
            params: decl
                .params
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        }
    }
}

impl From<StoredFeatureDecl> for FeatureDecl {
    fn from(stored: StoredFeatureDecl) -> Self {
        let params = stored.params.into_iter().collect();
        Self::new(FeatureId(stored.id), stored.kind, stored.name)
            .with_suppressed(stored.suppressed)
            .with_body(stored.body.map(BodyId))
            .with_deps(stored.deps.into_iter().map(FeatureId).collect())
            .with_params(params)
    }
}

#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
struct StoredConfiguration {
    id: u64,
    name: String,
    param_overrides: Vec<(String, String)>,
    suppress_overrides: Vec<(u64, bool)>,
    material: Option<String>,
    part_number: Option<String>,
    bom_excluded: bool,
    fea_defeature_min_radius_mm: Option<f64>,
}

impl From<&Configuration> for StoredConfiguration {
    fn from(cfg: &Configuration) -> Self {
        Self {
            id: cfg.id.0,
            name: cfg.name.clone(),
            param_overrides: cfg
                .param_overrides
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            suppress_overrides: cfg
                .suppress_overrides
                .iter()
                .map(|(k, v)| (k.0, *v))
                .collect(),
            material: cfg.material.clone(),
            part_number: cfg.part_number.clone(),
            bom_excluded: cfg.bom_excluded,
            fea_defeature_min_radius_mm: cfg.fea_defeature_min_radius_mm,
        }
    }
}

impl From<StoredConfiguration> for Configuration {
    fn from(stored: StoredConfiguration) -> Self {
        Self {
            id: ConfigId(stored.id),
            name: stored.name,
            param_overrides: stored.param_overrides.into_iter().collect(),
            suppress_overrides: stored
                .suppress_overrides
                .into_iter()
                .map(|(k, v)| (FeatureId(k), v))
                .collect(),
            material: stored.material,
            part_number: stored.part_number,
            bom_excluded: stored.bom_excluded,
            fea_defeature_min_radius_mm: stored.fea_defeature_min_radius_mm,
        }
    }
}

#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
enum StoredPatchOp {
    SetHeaderUnits(u8),
    SetLifecycle(u8),
    SetActiveConfig(Option<u64>),
    SetRollbackCursor(Option<u64>),
    UpsertParam {
        name: String,
        expr: String,
    },
    RemoveParam(String),
    UpsertBody {
        id: u64,
        name: String,
    },
    RemoveBody(u64),
    InsertFeature {
        before: Option<u64>,
        feature: StoredFeatureDecl,
    },
    UpdateFeatureParam {
        feature_id: u64,
        key: String,
        value: Option<String>,
    },
    RemoveFeature(u64),
    RenameFeature {
        feature_id: u64,
        name: String,
    },
    SetFeatureSuppressed {
        feature_id: u64,
        suppressed: bool,
    },
    SetFeatureBody {
        feature_id: u64,
        body: Option<u64>,
    },
    MoveFeatureBefore {
        feature_id: u64,
        before: Option<u64>,
    },
    UpsertConfig(StoredConfiguration),
    RemoveConfig(u64),
}

impl TryFrom<&PatchOp> for StoredPatchOp {
    type Error = ModelError;

    fn try_from(op: &PatchOp) -> Result<Self, Self::Error> {
        Ok(match op {
            PatchOp::SetHeaderUnits(u) => {
                if !u.is_length() {
                    return Err(ModelError::InvalidUnit(format!(
                        "header unit must be a length unit, got `{u}`"
                    )));
                }
                Self::SetHeaderUnits(unit_to_u8(*u))
            }
            PatchOp::SetLifecycle(s) => Self::SetLifecycle(lifecycle_to_u8(*s)),
            PatchOp::SetActiveConfig(c) => Self::SetActiveConfig(c.map(|id| id.0)),
            PatchOp::SetRollbackCursor(f) => Self::SetRollbackCursor(f.map(|id| id.0)),
            PatchOp::UpsertParam { name, expr } => Self::UpsertParam {
                name: name.clone(),
                expr: expr.clone(),
            },
            PatchOp::RemoveParam(name) => Self::RemoveParam(name.clone()),
            PatchOp::UpsertBody { id, name } => Self::UpsertBody {
                id: id.0,
                name: name.clone(),
            },
            PatchOp::RemoveBody(id) => Self::RemoveBody(id.0),
            PatchOp::InsertFeature { before, feature } => Self::InsertFeature {
                before: before.map(|id| id.0),
                feature: StoredFeatureDecl::from(feature.as_ref()),
            },
            PatchOp::UpdateFeatureParam {
                feature_id,
                key,
                value,
            } => Self::UpdateFeatureParam {
                feature_id: feature_id.0,
                key: key.clone(),
                value: value.clone(),
            },
            PatchOp::RemoveFeature(id) => Self::RemoveFeature(id.0),
            PatchOp::RenameFeature { feature_id, name } => Self::RenameFeature {
                feature_id: feature_id.0,
                name: name.clone(),
            },
            PatchOp::SetFeatureSuppressed {
                feature_id,
                suppressed,
            } => Self::SetFeatureSuppressed {
                feature_id: feature_id.0,
                suppressed: *suppressed,
            },
            PatchOp::SetFeatureBody { feature_id, body } => Self::SetFeatureBody {
                feature_id: feature_id.0,
                body: body.map(|b| b.0),
            },
            PatchOp::MoveFeatureBefore { feature_id, before } => Self::MoveFeatureBefore {
                feature_id: feature_id.0,
                before: before.map(|b| b.0),
            },
            PatchOp::UpsertConfig(cfg) => {
                Self::UpsertConfig(StoredConfiguration::from(cfg.as_ref()))
            }
            PatchOp::RemoveConfig(id) => Self::RemoveConfig(id.0),
        })
    }
}

impl TryFrom<StoredPatchOp> for PatchOp {
    type Error = ModelError;

    fn try_from(op: StoredPatchOp) -> Result<Self, Self::Error> {
        Ok(match op {
            StoredPatchOp::SetHeaderUnits(u) => {
                let unit = u8_to_unit(u)?;
                if !unit.is_length() {
                    return Err(ModelError::Archive(format!(
                        "header unit must be a length unit, got `{unit}`"
                    )));
                }
                Self::SetHeaderUnits(unit)
            }
            StoredPatchOp::SetLifecycle(s) => Self::SetLifecycle(u8_to_lifecycle(s)?),
            StoredPatchOp::SetActiveConfig(c) => Self::SetActiveConfig(c.map(ConfigId)),
            StoredPatchOp::SetRollbackCursor(f) => Self::SetRollbackCursor(f.map(FeatureId)),
            StoredPatchOp::UpsertParam { name, expr } => Self::UpsertParam { name, expr },
            StoredPatchOp::RemoveParam(name) => Self::RemoveParam(name),
            StoredPatchOp::UpsertBody { id, name } => Self::UpsertBody {
                id: BodyId(id),
                name,
            },
            StoredPatchOp::RemoveBody(id) => Self::RemoveBody(BodyId(id)),
            StoredPatchOp::InsertFeature { before, feature } => Self::InsertFeature {
                before: before.map(FeatureId),
                feature: Box::new(FeatureDecl::from(feature)),
            },
            StoredPatchOp::UpdateFeatureParam {
                feature_id,
                key,
                value,
            } => Self::UpdateFeatureParam {
                feature_id: FeatureId(feature_id),
                key,
                value,
            },
            StoredPatchOp::RemoveFeature(id) => Self::RemoveFeature(FeatureId(id)),
            StoredPatchOp::RenameFeature { feature_id, name } => Self::RenameFeature {
                feature_id: FeatureId(feature_id),
                name,
            },
            StoredPatchOp::SetFeatureSuppressed {
                feature_id,
                suppressed,
            } => Self::SetFeatureSuppressed {
                feature_id: FeatureId(feature_id),
                suppressed,
            },
            StoredPatchOp::SetFeatureBody { feature_id, body } => Self::SetFeatureBody {
                feature_id: FeatureId(feature_id),
                body: body.map(BodyId),
            },
            StoredPatchOp::MoveFeatureBefore { feature_id, before } => Self::MoveFeatureBefore {
                feature_id: FeatureId(feature_id),
                before: before.map(FeatureId),
            },
            StoredPatchOp::UpsertConfig(cfg) => {
                Self::UpsertConfig(Box::new(Configuration::from(cfg)))
            }
            StoredPatchOp::RemoveConfig(id) => Self::RemoveConfig(ConfigId(id)),
        })
    }
}

#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
struct StoredCstPatch {
    ops: Vec<StoredPatchOp>,
}

impl TryFrom<&CstPatch> for StoredCstPatch {
    type Error = ModelError;

    fn try_from(patch: &CstPatch) -> Result<Self, Self::Error> {
        let mut ops = Vec::with_capacity(patch.ops.len());
        for op in &patch.ops {
            ops.push(StoredPatchOp::try_from(op)?);
        }
        Ok(Self { ops })
    }
}

impl TryFrom<StoredCstPatch> for CstPatch {
    type Error = ModelError;

    fn try_from(stored: StoredCstPatch) -> Result<Self, Self::Error> {
        let mut ops = Vec::with_capacity(stored.ops.len());
        for op in stored.ops {
            ops.push(PatchOp::try_from(op)?);
        }
        Ok(Self { ops })
    }
}

#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
struct StoredUndoEntry {
    undo: StoredCstPatch,
    redo: StoredCstPatch,
}

impl TryFrom<&UndoEntry> for StoredUndoEntry {
    type Error = ModelError;

    fn try_from(entry: &UndoEntry) -> Result<Self, Self::Error> {
        Ok(Self {
            undo: StoredCstPatch::try_from(&entry.undo)?,
            redo: StoredCstPatch::try_from(&entry.redo)?,
        })
    }
}

impl TryFrom<StoredUndoEntry> for UndoEntry {
    type Error = ModelError;

    fn try_from(stored: StoredUndoEntry) -> Result<Self, Self::Error> {
        Ok(Self {
            undo: CstPatch::try_from(stored.undo)?,
            redo: CstPatch::try_from(stored.redo)?,
        })
    }
}

#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
struct StoredUndoStack {
    capacity: u64,
    undo_buf: Vec<StoredUndoEntry>,
    redo_buf: Vec<StoredUndoEntry>,
}

impl TryFrom<&UndoStack> for StoredUndoStack {
    type Error = ModelError;

    fn try_from(stack: &UndoStack) -> Result<Self, Self::Error> {
        let mut undo_buf = Vec::with_capacity(stack.undo_buf.len());
        for entry in &stack.undo_buf {
            undo_buf.push(StoredUndoEntry::try_from(entry)?);
        }
        let mut redo_buf = Vec::with_capacity(stack.redo_buf.len());
        for entry in &stack.redo_buf {
            redo_buf.push(StoredUndoEntry::try_from(entry)?);
        }
        Ok(Self {
            capacity: stack.capacity as u64,
            undo_buf,
            redo_buf,
        })
    }
}

impl TryFrom<StoredUndoStack> for UndoStack {
    type Error = ModelError;

    fn try_from(stored: StoredUndoStack) -> Result<Self, Self::Error> {
        let mut undo_buf = VecDeque::with_capacity(stored.undo_buf.len());
        for entry in stored.undo_buf {
            undo_buf.push_back(UndoEntry::try_from(entry)?);
        }
        let mut redo_buf = VecDeque::with_capacity(stored.redo_buf.len());
        for entry in stored.redo_buf {
            redo_buf.push_back(UndoEntry::try_from(entry)?);
        }
        Ok(Self {
            capacity: usize::try_from(stored.capacity).unwrap_or(usize::MAX),
            undo_buf,
            redo_buf,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
struct StoredCheckpointEntry {
    key: [u8; 32],
    payload: Vec<u8>,
    byte_len: u64,
    last_access_seq: u64,
}

const fn unit_to_u8(u: Unit) -> u8 {
    match u {
        Unit::Dimensionless => 0,
        Unit::Mm => 1,
        Unit::Cm => 2,
        Unit::M => 3,
        Unit::In => 4,
        Unit::Ft => 5,
        Unit::Rad => 6,
        Unit::Deg => 7,
        Unit::Kg => 8,
        Unit::G => 9,
        Unit::Lb => 10,
        Unit::Kelvin => 11,
        Unit::DeltaKelvin => 12,
        Unit::DeltaCelsius => 13,
        Unit::Second => 14,
        Unit::Newton => 15,
        Unit::Pascal => 16,
        Unit::MegaPascal => 17,
        Unit::GigaPascal => 18,
    }
}

fn u8_to_unit(tag: u8) -> Result<Unit, ModelError> {
    match tag {
        0 => Ok(Unit::Dimensionless),
        1 => Ok(Unit::Mm),
        2 => Ok(Unit::Cm),
        3 => Ok(Unit::M),
        4 => Ok(Unit::In),
        5 => Ok(Unit::Ft),
        6 => Ok(Unit::Rad),
        7 => Ok(Unit::Deg),
        8 => Ok(Unit::Kg),
        9 => Ok(Unit::G),
        10 => Ok(Unit::Lb),
        11 => Ok(Unit::Kelvin),
        12 => Ok(Unit::DeltaKelvin),
        13 => Ok(Unit::DeltaCelsius),
        14 => Ok(Unit::Second),
        15 => Ok(Unit::Newton),
        16 => Ok(Unit::Pascal),
        17 => Ok(Unit::MegaPascal),
        18 => Ok(Unit::GigaPascal),
        other => Err(ModelError::Archive(format!("unknown Unit tag {other}"))),
    }
}

const fn lifecycle_to_u8(s: LifecycleState) -> u8 {
    match s {
        LifecycleState::InWork => 0,
        LifecycleState::InReview => 1,
        LifecycleState::Released => 2,
        LifecycleState::Obsolete => 3,
    }
}

fn u8_to_lifecycle(tag: u8) -> Result<LifecycleState, ModelError> {
    match tag {
        0 => Ok(LifecycleState::InWork),
        1 => Ok(LifecycleState::InReview),
        2 => Ok(LifecycleState::Released),
        3 => Ok(LifecycleState::Obsolete),
        other => Err(ModelError::Archive(format!(
            "unknown LifecycleState tag {other}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static NEXT_TEST_ID: AtomicU64 = AtomicU64::new(1);

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Result<Self, Box<dyn std::error::Error>> {
            let id = NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "calibr-model-store-{label}-{}-{id}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir)?;
            Ok(Self { path: dir })
        }

        fn db_path(&self) -> PathBuf {
            self.path.join("cache.redb")
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn wal_recovers_uncommitted_patches_across_reopen() -> Result<(), Box<dyn std::error::Error>> {
        let temp = TempDirGuard::new("wal")?;
        let db_path = temp.db_path();

        let base_doc = CstDocument::parse(concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "param w = 10 mm\n",
        ))?;
        let base_hash = base_doc.content_hash();

        let patch1 = CstPatch::single(PatchOp::UpsertParam {
            name: "w".to_string(),
            expr: "25 mm".to_string(),
        });
        let patch2 = CstPatch::single(PatchOp::UpsertBody {
            id: BodyId(1),
            name: "Body".to_string(),
        });

        {
            let store = ModelStore::open(&db_path)?;
            let seq1 = store.wal_append(base_hash, &patch1)?;
            let seq2 = store.wal_append(base_hash, &patch2)?;
            assert!(seq2 > seq1);
        }

        let reopened = ModelStore::open(&db_path)?;
        let loaded = reopened.wal_load(base_hash)?;
        assert_eq!(loaded, vec![patch1.clone(), patch2.clone()]);

        let mut recovered = base_doc.clone();
        for p in &loaded {
            let _ = recovered.apply_patch(p)?;
        }
        assert_eq!(recovered.params()[0].expr, "25 mm");
        assert_eq!(recovered.bodies().len(), 1);

        reopened.wal_clear(base_hash)?;
        assert!(reopened.wal_load(base_hash)?.is_empty());
        Ok(())
    }

    #[test]
    fn undo_ring_buffer_bounds_capacity_and_persists() -> Result<(), Box<dyn std::error::Error>> {
        let temp = TempDirGuard::new("undo")?;
        let db_path = temp.db_path();
        let cfg = ModelStoreConfig {
            undo_capacity: 2,
            ..ModelStoreConfig::default()
        };

        let mut doc =
            CstDocument::parse("calibr 1\nunits mm\nlifecycle in_work\nparam x = 1 mm\n")?;
        let store = ModelStore::open_with_config(&db_path, cfg)?;

        for val in ["2 mm", "3 mm", "4 mm"] {
            let fwd = CstPatch::single(PatchOp::UpsertParam {
                name: "x".to_string(),
                expr: val.to_string(),
            });
            let inv = doc.apply_patch(&fwd)?;
            store.push_undo(UndoEntry::new(inv, fwd))?;
        }

        drop(store);
        let reopened = ModelStore::open_with_config(&db_path, cfg)?;
        let mut stack = reopened.load_undo_stack()?;
        assert_eq!(stack.undo_len(), 2);

        assert!(stack.undo_document(&mut doc)?);
        assert_eq!(doc.params()[0].expr, "3 mm");
        assert!(stack.undo_document(&mut doc)?);
        assert_eq!(doc.params()[0].expr, "2 mm");
        assert!(!stack.undo_document(&mut doc)?);

        assert!(stack.redo_document(&mut doc)?);
        assert_eq!(doc.params()[0].expr, "3 mm");

        let branch_fwd = CstPatch::single(PatchOp::UpsertParam {
            name: "x".to_string(),
            expr: "99 mm".to_string(),
        });
        stack.apply_and_push(&mut doc, &branch_fwd)?;
        assert_eq!(stack.redo_len(), 0);
        reopened.save_undo_stack(&stack)?;

        let e = reopened.undo()?.ok_or("expected persisted undo entry")?;
        let _ = doc.apply_patch(&e.undo)?;
        assert_eq!(doc.params()[0].expr, "3 mm");
        reopened.clear_redo()?;
        assert!(reopened.redo()?.is_none());
        Ok(())
    }

    #[test]
    fn checkpoint_cache_evicts_lru_by_entries_and_bytes() -> Result<(), Box<dyn std::error::Error>>
    {
        let temp = TempDirGuard::new("checkpoint")?;
        let db_path = temp.db_path();
        let cfg = ModelStoreConfig {
            undo_capacity: 16,
            max_checkpoint_entries: 3,
            max_checkpoint_bytes: 10,
        };
        let store = ModelStore::open_with_config(&db_path, cfg)?;

        let k1 = CheckpointKey::derive(
            Some(ConfigId(1)),
            RollbackCursor::End,
            FeatureId(1),
            ContentHash::of_bytes(b"f1"),
            &[],
        );
        let k2 = CheckpointKey::derive(
            Some(ConfigId(1)),
            RollbackCursor::End,
            FeatureId(2),
            ContentHash::of_bytes(b"f2"),
            &[k1.as_hash()],
        );
        let k3 = CheckpointKey::derive(
            Some(ConfigId(1)),
            RollbackCursor::At(FeatureId(2)),
            FeatureId(3),
            ContentHash::of_bytes(b"f3"),
            &[k2.as_hash()],
        );
        assert_ne!(k1, k2);
        assert_ne!(k2, k3);

        store.put_checkpoint(k1, vec![1, 2, 3, 4])?;
        store.put_checkpoint(k2, vec![5, 6, 7, 8])?;
        assert_eq!(store.checkpoint_count()?, 2);
        assert_eq!(store.checkpoint_total_bytes()?, 8);

        // Touch k1 so k2 becomes the least recently used entry.
        let hit1 = store.get_checkpoint(k1)?.ok_or("missing k1")?;
        assert_eq!(hit1.payload, vec![1, 2, 3, 4]);

        // Inserting k3 (4 bytes -> total 12 > 10) must evict k2 and keep k1 and k3.
        store.put_checkpoint(k3, vec![9, 10, 11, 12])?;
        assert_eq!(store.checkpoint_count()?, 2);
        assert!(store.checkpoint_total_bytes()? <= 10);
        assert!(store.get_checkpoint(k2)?.is_none());
        assert!(store.get_checkpoint(k1)?.is_some());
        assert!(store.get_checkpoint(k3)?.is_some());

        let evicted = store.evict_lru(1, 10)?;
        assert_eq!(evicted, 1);
        assert_eq!(store.checkpoint_count()?, 1);
        Ok(())
    }
}
