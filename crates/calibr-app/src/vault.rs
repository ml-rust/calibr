//! Encrypted local credential vault backed by `rkyv` (with `bytecheck`) and `blake3` XOF/MAC.
//!
//! Stores API keys in a sibling `vault.rkyv` file alongside `settings.json`, encrypted with a
//! per-user 256-bit master key held in `.vault.key` (`0o600` on Unix). Plaintext key bytes are
//! never written to `settings.json` or stored unencrypted in `vault.rkyv`.

use std::collections::BTreeMap;
use std::collections::hash_map::RandomState;
use std::fs::{self, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use rkyv::rancor::Error as RkyvError;
use rkyv::util::AlignedVec;

/// Magic byte prefix identifying an encrypted Calibr credential vault file.
pub const VAULT_MAGIC: &[u8; 8] = b"CALRVLT1";

/// Current encrypted credential vault format version.
pub const VAULT_VERSION: u32 = 1;

/// Filename of the encrypted credential vault sibling to `settings.json`.
pub const VAULT_FILE_NAME: &str = "vault.rkyv";

/// Filename of the 256-bit master key sibling to `vault.rkyv`.
pub const VAULT_KEY_FILE_NAME: &str = ".vault.key";

/// Domain separation label for deriving the 256-bit MAC key from the master key.
const MAC_KEY_DOMAIN: &[u8] = b"calibr-vault-mac-key-v1";

/// Monotonic counter mixed into every entropy draw so rapid calls never repeat.
static ENTROPY_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
struct VaultFile {
    version: u32,
    nonce: [u8; 24],
    ciphertext: Vec<u8>,
    tag: [u8; 32],
}

#[derive(Debug, Clone, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
struct VaultEntries {
    keys: BTreeMap<String, String>,
}

/// Returns the sibling `vault.rkyv` path for a given `settings.json` path.
pub fn vault_path_for_settings(settings_path: &Path) -> PathBuf {
    settings_path.with_file_name(VAULT_FILE_NAME)
}

/// Returns the sibling `.vault.key` path for a given `vault.rkyv` path.
pub fn key_path_for_vault(vault_path: &Path) -> PathBuf {
    vault_path.with_file_name(VAULT_KEY_FILE_NAME)
}

/// Encrypts and atomically persists `keys` into `vault_path` (`0o600` on Unix).
///
/// Generates and persists a sibling `.vault.key` (`0o600` on Unix) on first use.
pub fn save_vault_keys(vault_path: &Path, keys: &BTreeMap<String, String>) -> Result<(), String> {
    if let Some(parent) = vault_path.parent()
        && !parent.as_os_str().is_empty()
    {
        create_private_dir_all(parent)?;
    }

    let key_path = key_path_for_vault(vault_path);
    let master_key = load_or_create_master_key(&key_path)?;

    let mut clean_keys = BTreeMap::new();
    for (profile_id, secret) in keys {
        let trimmed = secret.trim();
        if !trimmed.is_empty() {
            clean_keys.insert(profile_id.clone(), trimmed.to_owned());
        }
    }

    let entries = VaultEntries { keys: clean_keys };
    let plaintext = rkyv::to_bytes::<RkyvError>(&entries)
        .map_err(|err| format!("failed to serialize vault entries: {err}"))?;

    let nonce: [u8; 24] = generate_random_bytes();
    let ciphertext = apply_keystream(&master_key, &nonce, plaintext.as_slice());
    let mac_key = derive_mac_key(&master_key);
    let tag = compute_tag(&mac_key, VAULT_VERSION, &nonce, &ciphertext);

    let vault_file = VaultFile {
        version: VAULT_VERSION,
        nonce,
        ciphertext,
        tag,
    };
    let archived = rkyv::to_bytes::<RkyvError>(&vault_file)
        .map_err(|err| format!("failed to serialize encrypted vault envelope: {err}"))?;

    let mut payload = Vec::with_capacity(VAULT_MAGIC.len().saturating_add(archived.len()));
    payload.extend_from_slice(VAULT_MAGIC);
    payload.extend_from_slice(archived.as_slice());

    atomic_write_private(vault_path, &payload)
}

/// Loads, authenticates, and decrypts all stored API keys from `vault_path`.
///
/// Returns an empty map if `vault_path` does not exist. Returns an error if the file is
/// truncated, has an invalid magic prefix or version, fails `bytecheck`, or fails constant-time
/// MAC authentication.
pub fn load_vault_keys(vault_path: &Path) -> Result<BTreeMap<String, String>, String> {
    if !vault_path.exists() {
        return Ok(BTreeMap::new());
    }

    let raw = fs::read(vault_path)
        .map_err(|err| format!("failed to read vault `{}`: {err}", vault_path.display()))?;
    if raw.len() < VAULT_MAGIC.len() || &raw[..VAULT_MAGIC.len()] != VAULT_MAGIC {
        return Err(format!(
            "invalid vault magic header in `{}`",
            vault_path.display()
        ));
    }

    let mut aligned_envelope: AlignedVec<16> = AlignedVec::new();
    aligned_envelope.extend_from_slice(&raw[VAULT_MAGIC.len()..]);
    let vault_file = rkyv::from_bytes::<VaultFile, RkyvError>(aligned_envelope.as_slice())
        .map_err(|err| {
            format!(
                "failed to decode vault envelope `{}`: {err}",
                vault_path.display()
            )
        })?;

    if vault_file.version != VAULT_VERSION {
        return Err(format!(
            "unsupported vault version {} in `{}` (expected {VAULT_VERSION})",
            vault_file.version,
            vault_path.display()
        ));
    }

    let key_path = key_path_for_vault(vault_path);
    let master_key = load_master_key(&key_path)?;
    let mac_key = derive_mac_key(&master_key);
    let expected_tag = compute_tag(
        &mac_key,
        vault_file.version,
        &vault_file.nonce,
        &vault_file.ciphertext,
    );

    if !ct_eq_32(&expected_tag, &vault_file.tag) {
        return Err(format!(
            "vault authentication failed for `{}`: ciphertext or tag tampered",
            vault_path.display()
        ));
    }

    let plaintext = apply_keystream(&master_key, &vault_file.nonce, &vault_file.ciphertext);
    let mut aligned_plain: AlignedVec<16> = AlignedVec::new();
    aligned_plain.extend_from_slice(&plaintext);
    let entries =
        rkyv::from_bytes::<VaultEntries, RkyvError>(aligned_plain.as_slice()).map_err(|err| {
            format!(
                "failed to decode vault payload `{}`: {err}",
                vault_path.display()
            )
        })?;

    Ok(entries.keys)
}

fn derive_mac_key(master_key: &[u8; 32]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new_keyed(master_key);
    hasher.update(MAC_KEY_DOMAIN);
    *hasher.finalize().as_bytes()
}

fn apply_keystream(master_key: &[u8; 32], nonce: &[u8; 24], data: &[u8]) -> Vec<u8> {
    let mut hasher = blake3::Hasher::new_keyed(master_key);
    hasher.update(VAULT_MAGIC);
    hasher.update(nonce);
    let mut xof = hasher.finalize_xof();
    let mut out = vec![0_u8; data.len()];
    xof.fill(&mut out);
    for (dst, src) in out.iter_mut().zip(data.iter()) {
        *dst ^= *src;
    }
    out
}

fn compute_tag(mac_key: &[u8; 32], version: u32, nonce: &[u8; 24], ciphertext: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new_keyed(mac_key);
    hasher.update(VAULT_MAGIC);
    hasher.update(&version.to_le_bytes());
    hasher.update(nonce);
    hasher.update(ciphertext);
    *hasher.finalize().as_bytes()
}

fn ct_eq_32(lhs: &[u8; 32], rhs: &[u8; 32]) -> bool {
    let mut diff = 0_u8;
    for (a, b) in lhs.iter().zip(rhs.iter()) {
        diff |= a ^ b;
    }
    diff == 0
}

fn generate_random_bytes<const N: usize>() -> [u8; N] {
    let mut hasher = blake3::Hasher::new();

    #[cfg(unix)]
    {
        use std::io::Read;
        if let Ok(mut urandom) = fs::File::open("/dev/urandom") {
            let mut os_buf = [0_u8; 64];
            if urandom.read_exact(&mut os_buf).is_ok() {
                hasher.update(&os_buf);
            }
        }
    }

    for round in 0_u64..4 {
        let state = RandomState::new();
        let mut std_hasher = state.build_hasher();
        std_hasher.write_u64(round);
        hasher.update(&std_hasher.finish().to_le_bytes());
    }

    let wall_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0_u128, |d| d.as_nanos());
    hasher.update(&wall_nanos.to_le_bytes());

    let mono_elapsed = Instant::now().elapsed().as_nanos();
    hasher.update(&mono_elapsed.to_le_bytes());
    hasher.update(&std::process::id().to_le_bytes());
    let seq = ENTROPY_COUNTER.fetch_add(1, Ordering::Relaxed);
    hasher.update(&seq.to_le_bytes());

    let mut out = [0_u8; N];
    hasher.finalize_xof().fill(&mut out);
    out
}

fn load_or_create_master_key(key_path: &Path) -> Result<[u8; 32], String> {
    if key_path.exists() {
        return load_master_key(key_path);
    }

    if let Some(parent) = key_path.parent()
        && !parent.as_os_str().is_empty()
    {
        create_private_dir_all(parent)?;
    }

    let key: [u8; 32] = generate_random_bytes();
    atomic_write_private(key_path, &key)?;
    Ok(key)
}

fn load_master_key(key_path: &Path) -> Result<[u8; 32], String> {
    let raw = fs::read(key_path)
        .map_err(|err| format!("failed to read vault key `{}`: {err}", key_path.display()))?;
    let key: [u8; 32] = raw.try_into().map_err(|bytes: Vec<u8>| {
        format!(
            "invalid vault key length in `{}`: expected 32 bytes, found {}",
            key_path.display(),
            bytes.len()
        )
    })?;
    Ok(key)
}

fn atomic_write_private(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        create_private_dir_all(parent)?;
    }

    let (tmp_path, mut file) = create_unique_temp_sibling(path)?;
    let write_result = (|| -> Result<(), String> {
        file.write_all(bytes).map_err(|err| {
            format!(
                "failed to write temporary vault file `{}`: {err}",
                tmp_path.display()
            )
        })?;
        file.sync_all().map_err(|err| {
            format!(
                "failed to sync temporary vault file `{}`: {err}",
                tmp_path.display()
            )
        })?;
        Ok(())
    })();

    drop(file);

    if let Err(err) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to replace `{}` from `{}`: {err}",
            path.display(),
            tmp_path.display()
        ));
    }

    Ok(())
}

fn create_private_dir_all(parent: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;

        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(parent)
            .map_err(|err| {
                format!(
                    "failed to create vault directory `{}`: {err}",
                    parent.display()
                )
            })
    }

    #[cfg(not(unix))]
    {
        fs::create_dir_all(parent).map_err(|err| {
            format!(
                "failed to create vault directory `{}`: {err}",
                parent.display()
            )
        })
    }
}

fn create_unique_temp_sibling(path: &Path) -> Result<(PathBuf, fs::File), String> {
    let pid = std::process::id();
    let base_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(VAULT_FILE_NAME);

    for attempt in 0_u128..64 {
        let nanos = base_nanos.saturating_add(attempt);
        let tmp_path = path.with_file_name(format!("{file_name}.tmp.{pid}.{nanos}"));
        match open_private_new_file(&tmp_path) {
            Ok(file) => return Ok((tmp_path, file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(format!(
                    "failed to create temporary vault file `{}`: {err}",
                    tmp_path.display()
                ));
            }
        }
    }

    Err(format!(
        "failed to allocate unique temporary sibling for `{}` after 64 attempts",
        path.display()
    ))
}

fn open_private_new_file(path: &Path) -> std::io::Result<fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)?;
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
        Ok(file)
    }

    #[cfg(not(unix))]
    {
        OpenOptions::new().write(true).create_new(true).open(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_test_dir(tag: &str) -> Result<PathBuf, String> {
        let seq = ENTROPY_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "calibr-vault-test-{tag}-{}-{nanos}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir)
            .map_err(|err| format!("failed to create test dir `{}`: {err}", dir.display()))?;
        Ok(dir)
    }

    fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
        !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
    }

    #[test]
    fn vault_roundtrip_encrypts_keys_and_rejects_tampering() -> Result<(), String> {
        let dir = unique_test_dir("roundtrip")?;
        let vault_path = dir.join(VAULT_FILE_NAME);
        let key_path = key_path_for_vault(&vault_path);

        let secret_openai = "sk-proj-calibr-vault-secret-9876543210";
        let secret_ollama = "ollama-cloud-secret-abcdef123456";

        let mut keys = BTreeMap::new();
        keys.insert("openai".to_owned(), secret_openai.to_owned());
        keys.insert("ollama_cloud".to_owned(), secret_ollama.to_owned());

        save_vault_keys(&vault_path, &keys)?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            let vault_meta =
                fs::metadata(&vault_path).map_err(|err| format!("failed to stat vault: {err}"))?;
            assert_eq!(vault_meta.permissions().mode() & 0o777, 0o600);

            let key_meta = fs::metadata(&key_path)
                .map_err(|err| format!("failed to stat vault key: {err}"))?;
            assert_eq!(key_meta.permissions().mode() & 0o777, 0o600);
        }

        let raw_bytes =
            fs::read(&vault_path).map_err(|err| format!("failed to read vault bytes: {err}"))?;
        assert!(raw_bytes.starts_with(VAULT_MAGIC));
        assert!(
            !contains_subslice(&raw_bytes, secret_openai.as_bytes()),
            "raw OpenAI API key bytes must never appear in vault.rkyv"
        );
        assert!(
            !contains_subslice(&raw_bytes, secret_ollama.as_bytes()),
            "raw Ollama API key bytes must never appear in vault.rkyv"
        );

        let loaded = load_vault_keys(&vault_path)?;
        assert_eq!(loaded, keys);

        // Flip 1 bit in ciphertext and confirm authentication fails cleanly.
        let mut aligned: AlignedVec<16> = AlignedVec::new();
        aligned.extend_from_slice(&raw_bytes[VAULT_MAGIC.len()..]);
        let mut tampered_ciphertext = rkyv::from_bytes::<VaultFile, RkyvError>(aligned.as_slice())
            .map_err(|err| format!("failed to decode vault for tamper test: {err}"))?;
        if let Some(first) = tampered_ciphertext.ciphertext.first_mut() {
            *first ^= 0x01;
        }
        let tampered_ct_bytes = rkyv::to_bytes::<RkyvError>(&tampered_ciphertext)
            .map_err(|err| format!("failed to re-encode tampered ciphertext: {err}"))?;
        let mut tampered_file = Vec::with_capacity(VAULT_MAGIC.len() + tampered_ct_bytes.len());
        tampered_file.extend_from_slice(VAULT_MAGIC);
        tampered_file.extend_from_slice(tampered_ct_bytes.as_slice());
        fs::write(&vault_path, &tampered_file)
            .map_err(|err| format!("failed to write tampered ciphertext vault: {err}"))?;
        assert!(
            load_vault_keys(&vault_path).is_err(),
            "1-bit ciphertext tamper must fail MAC verification"
        );

        // Flip 1 bit in authentication tag and confirm authentication fails cleanly.
        let mut tampered_tag = rkyv::from_bytes::<VaultFile, RkyvError>(aligned.as_slice())
            .map_err(|err| format!("failed to decode vault for tag tamper test: {err}"))?;
        tampered_tag.tag[0] ^= 0x80;
        let tampered_tag_bytes = rkyv::to_bytes::<RkyvError>(&tampered_tag)
            .map_err(|err| format!("failed to re-encode tampered tag: {err}"))?;
        let mut tampered_tag_file =
            Vec::with_capacity(VAULT_MAGIC.len() + tampered_tag_bytes.len());
        tampered_tag_file.extend_from_slice(VAULT_MAGIC);
        tampered_tag_file.extend_from_slice(tampered_tag_bytes.as_slice());
        fs::write(&vault_path, &tampered_tag_file)
            .map_err(|err| format!("failed to write tampered tag vault: {err}"))?;
        assert!(
            load_vault_keys(&vault_path).is_err(),
            "1-bit tag tamper must fail MAC verification"
        );

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
