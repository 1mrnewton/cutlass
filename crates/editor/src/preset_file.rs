//! The file a shelf of the user's own presets is kept in.

use std::io;
use std::path::Path;

use serde_json::Value;

/// Put `bytes`, a whole preset file, in place of the one at `path`, its
/// folder made when it is missing.
///
/// It is the only copy, so it is replaced in one step: a full disk or a
/// crash part way leaves the presets that were there. A file there that is
/// no JSON was cut short or damaged, and reads as no presets; it is kept
/// beside as `<name>.damaged`, not written over.
pub fn write_preset_file(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    // A link is followed, so the file it names is the one replaced.
    let target = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let damaged = std::fs::read(&target)
        .is_ok_and(|held| !held.is_empty() && serde_json::from_slice::<Value>(&held).is_err());
    if damaged {
        let mut name = target.file_name().unwrap_or_default().to_os_string();
        name.push(".damaged");
        std::fs::rename(&target, target.with_file_name(name))?;
    }
    cutlass_store::write_atomic(&target, bytes)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::write_preset_file;

    #[test]
    fn presets_are_replaced_whole_and_a_damaged_file_is_kept_beside() {
        let dir = std::env::temp_dir().join(format!("cutlass-presets-{}", std::process::id()));
        let file = dir.join("Presets").join("text.json");
        write_preset_file(&file, b"[1]").unwrap();
        // The old file is never written into, so nothing can cut it short:
        // a second name for it still holds all it held.
        let old = dir.join("old");
        fs::hard_link(&file, &old).unwrap();
        write_preset_file(&file, b"[1,2]").unwrap();
        assert_eq!(fs::read(&old).unwrap(), b"[1]");
        assert_eq!(fs::read(&file).unwrap(), b"[1,2]");

        fs::write(&file, b"[1,2").unwrap();
        write_preset_file(&file, b"[3]").unwrap();
        assert_eq!(fs::read(&file).unwrap(), b"[3]");
        let aside = file.with_file_name("text.json.damaged");
        assert_eq!(fs::read(aside).unwrap(), b"[1,2");
        assert_eq!(fs::read_dir(dir.join("Presets")).unwrap().count(), 2);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_preset_file_stays_a_link() {
        let dir = std::env::temp_dir().join(format!("cutlass-preset-link-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("kept.json"), b"[1]").unwrap();
        let link = dir.join("text.json");
        std::os::unix::fs::symlink(dir.join("kept.json"), &link).unwrap();
        write_preset_file(&link, b"[2]").unwrap();
        assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
        assert_eq!(fs::read(dir.join("kept.json")).unwrap(), b"[2]");
        fs::remove_dir_all(&dir).unwrap();
    }
}
