//! Crash-safe atomic file-save helpers for `.calibr` documents and binary artifacts.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Atomically writes `bytes` to `path` via a unique sibling temporary file.
///
/// Creates missing parent directories, writes and flushes (`sync_all`) to a sibling
/// `<filename>.calibr.tmp.<pid>.<counter>` file created with `create_new(true)`,
/// then atomically renames the temporary file onto `path`. Removes the temporary
/// file on any write, sync, or rename error.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), io::Error> {
    let file_name = path.file_name().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "atomic write target path must include a file name",
        )
    })?;

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let pid = std::process::id();
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut tmp_name = file_name.to_os_string();
    tmp_name.push(format!(".calibr.tmp.{pid}.{seq}"));
    let tmp_path = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    };

    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)?;

    if let Err(err) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    drop(file);

    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    Ok(())
}

/// Atomically writes UTF-8 `text` to `path` via [`write_atomic`].
pub fn write_atomic_str(path: &Path, text: &str) -> Result<(), io::Error> {
    write_atomic(path, text.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_atomic_str_creates_overwrites_and_leaves_no_tmp_files()
    -> Result<(), Box<dyn std::error::Error>> {
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "calibr_model_atomic_test_{}_{}",
            std::process::id(),
            seq
        ));
        let nested_dir = dir.join("nested");
        let target = nested_dir.join("part.calibr");

        let v1 = "calibr 1\nunits mm\nlifecycle in_work\nbody 1 \"A\"\n";
        write_atomic_str(&target, v1)?;
        assert_eq!(fs::read_to_string(&target)?, v1);

        let v2 = "calibr 1\nunits mm\nlifecycle released\nbody 1 \"B\"\n";
        write_atomic_str(&target, v2)?;
        assert_eq!(fs::read_to_string(&target)?, v2);

        let mut entries = Vec::new();
        for entry in fs::read_dir(&nested_dir)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().into_owned();
            assert!(
                !name.contains(".tmp."),
                "unexpected leftover temp file: {name}"
            );
            entries.push(name);
        }
        assert_eq!(entries, vec!["part.calibr".to_string()]);

        fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
