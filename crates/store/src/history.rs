//! The undo history saved beside a timeline's draft,
//! `Timelines/<id>/cutlass_history.json`.
//!
//! The file holds a format version, the fingerprint of the draft the
//! history ends at, and the history as the session wrote it. It is written
//! after the draft, so a crash between the two leaves a history whose
//! fingerprint is not the draft's: reading drops it, and it is never put
//! on the wrong draft. A draft changed since by another app, an older
//! build or a repair at open does not match either, and neither does a
//! file of an unknown version or one that does not read.
//!
//! The fingerprint is of the draft as the session holds it, written as
//! JSON, not of the file's bytes: the history's patches start from that.

use std::fmt;
use std::io::{BufWriter, Write};
use std::path::Path;

use cutlass_model::Draft;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::StoreError;
use crate::folder::{
    TIMELINES_DIR, canonicalize_root, read_optional, require_component, write_bytes,
};
use crate::json::parse_struct;

/// The history file's name, in the timeline's folder.
pub const HISTORY_FILE: &str = "cutlass_history.json";

/// The format this build writes and reads.
const HISTORY_VERSION: u64 = 1;

/// The file as it is written.
#[derive(Serialize)]
struct Writing<'a> {
    version: u64,
    ends_at: Fingerprint,
    history: &'a Value,
}

/// A draft's SHA-256 and length, written as JSON.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Fingerprint {
    sha256: String,
    bytes: u64,
}

/// Bytes written into a hash, counted, and kept nowhere.
struct Hashing(Sha256, u64);

impl Write for Hashing {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.update(bytes);
        self.1 = self.1.saturating_add(bytes.len() as u64);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The fingerprint of `draft`. `file` is what [`crate::write_draft`] wrote
/// for it, when that is at hand.
fn fingerprint(draft: &Draft, file: Option<&[u8]>) -> Result<Fingerprint, serde_json::Error> {
    let mut hashing = Hashing(Sha256::new(), 0);
    // Only compound clips are laid out otherwise in the file than in
    // memory. Without one it is the same JSON and a line's end.
    match file.and_then(|file| file.strip_suffix(b"\n")) {
        Some(json) if draft.materials.drafts.is_empty() => {
            hashing.write_all(json).map_err(serde_json::Error::io)?;
        }
        _ => {
            let mut writer = BufWriter::with_capacity(64 * 1024, &mut hashing);
            serde_json::to_writer(&mut writer, draft)?;
            writer.flush().map_err(serde_json::Error::io)?;
        }
    }
    let Hashing(hash, bytes) = hashing;
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let sha256 = hash
        .finalize()
        .iter()
        .flat_map(|byte| [HEX[usize::from(byte >> 4)], HEX[usize::from(byte & 15)]])
        .map(char::from)
        .collect();
    Ok(Fingerprint { sha256, bytes })
}

/// Why no history was read back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NoHistory {
    /// The timeline has none.
    None,
    /// The file does not read: why.
    Unreadable(String),
    /// A newer build wrote it, in this format.
    Version(u64),
    /// It ends at another draft than the one opened.
    OtherDraft,
}

impl fmt::Display for NoHistory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => write!(f, "there is no saved undo history"),
            Self::Unreadable(why) => write!(f, "the saved undo history does not read: {why}"),
            Self::Version(version) => write!(
                f,
                "the saved undo history is in format {version}, newer than this build reads"
            ),
            Self::OtherDraft => write!(
                f,
                "the saved undo history ends at another draft than the one on disk"
            ),
        }
    }
}

impl std::error::Error for NoHistory {}

/// The undo history saved beside timeline `timeline_id` of the project at
/// `path`, when it ends at `draft`, the draft as opened.
pub fn read_history(path: &Path, timeline_id: &str, draft: &Draft) -> Result<Value, NoHistory> {
    let unreadable = |error: StoreError| NoHistory::Unreadable(error.to_string());
    require_component(timeline_id).map_err(unreadable)?;
    let root = canonicalize_root(path).map_err(unreadable)?;
    let file = root
        .join(TIMELINES_DIR)
        .join(timeline_id)
        .join(HISTORY_FILE);
    let bytes = read_optional(&file)
        .map_err(unreadable)?
        .ok_or(NoHistory::None)?;
    let mut saved: Value = parse_struct(&bytes, &file).map_err(unreadable)?;
    match saved.get("version").and_then(Value::as_u64) {
        Some(HISTORY_VERSION) => {}
        Some(version) => return Err(NoHistory::Version(version)),
        None => return Err(NoHistory::Unreadable("it has no version".to_owned())),
    }
    let ends_at = saved
        .get_mut("ends_at")
        .map(Value::take)
        .and_then(|ends_at| serde_json::from_value::<Fingerprint>(ends_at).ok())
        .ok_or_else(|| NoHistory::Unreadable("it has no fingerprint".to_owned()))?;
    let opened =
        fingerprint(draft, None).map_err(|error| NoHistory::Unreadable(error.to_string()))?;
    if ends_at != opened {
        return Err(NoHistory::OtherDraft);
    }
    saved
        .get_mut("history")
        .map(Value::take)
        .ok_or_else(|| NoHistory::Unreadable("it has no history".to_owned()))
}

/// Write `history` beside timeline `timeline_id` under the canonical
/// `root`, ending at `draft`, which the save wrote as `drafted`.
pub(crate) fn write_history(
    root: &Path,
    timeline_id: &str,
    draft: &Draft,
    drafted: &[u8],
    history: &Value,
) -> Result<(), StoreError> {
    let file = root
        .join(TIMELINES_DIR)
        .join(timeline_id)
        .join(HISTORY_FILE);
    let json = |error: serde_json::Error| StoreError::Json {
        path: file.clone(),
        message: error.to_string(),
    };
    let writing = Writing {
        version: HISTORY_VERSION,
        ends_at: fingerprint(draft, Some(drafted)).map_err(json)?,
        history,
    };
    let mut bytes = serde_json::to_vec(&writing).map_err(json)?;
    bytes.push(b'\n');
    write_bytes(root, &file, &bytes)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use cutlass_model::{Draft, MaterialDraft, MaterialId, MaterialVideo, Segment, TimeRange};
    use serde_json::{Value, json};

    use super::{HISTORY_FILE, NoHistory, fingerprint, read_history};
    use crate::{Folder, duplicate_project, open, rename_project};

    struct Temp {
        path: PathBuf,
    }

    impl Temp {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("cutlass-store-history-{}-{n}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    /// A draft with a clip, a fraction that does not write short, and a
    /// compound clip, which the file lays out unlike memory.
    fn draft() -> Draft {
        let mut draft = Draft::empty("D");
        draft.name = "Trip".to_owned();
        let mut video = MaterialVideo::new("v");
        video.kind = "video".to_owned();
        video.duration = cutlass_model::Micros(9_000_000);
        draft.materials.videos.push(video.clone());
        let mut clip = Segment::new("a", "v", TimeRange::new(0, 2_000_000));
        clip.clip.alpha = 0.1 + 0.2;
        draft.tracks[0].segments.push(clip);
        let mut inside = Draft::empty("inside");
        inside.materials.videos.push(video);
        inside.tracks[0]
            .segments
            .push(Segment::new("i", "v", TimeRange::new(0, 1_000_000)));
        draft.materials.drafts.push(MaterialDraft {
            id: MaterialId::new("group"),
            kind: "combination".to_owned(),
            name: "Group".to_owned(),
            draft: Some(Box::new(inside)),
            ..MaterialDraft::default()
        });
        draft.tracks[0].segments.push(Segment::new(
            "g",
            "group",
            TimeRange::new(2_000_000, 1_000_000),
        ));
        draft
    }

    fn history() -> Value {
        json!({"undo": [[{"set": {"at": ["name"], "to": "Before"}}]], "redo": []})
    }

    fn file(root: &Path) -> PathBuf {
        root.join("Timelines/D").join(HISTORY_FILE)
    }

    #[test]
    fn a_history_saved_with_the_draft_reads_back_with_the_draft_opened_again() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        let draft = draft();
        assert_eq!(read_history(&temp.path, "D", &draft), Err(NoHistory::None));
        Folder::new(draft.clone())
            .save_with_history(&root, Some(&history()))
            .unwrap();
        assert!(file(&root).is_file());
        // What open reads back, compound clip and all, is the draft the
        // history ends at.
        let opened = open(&root).unwrap().folder.draft;
        assert_eq!(opened, draft);
        assert_eq!(read_history(&root, "D", &opened), Ok(history()));
        let mut other = draft;
        other.name = "Else".to_owned();
        assert_eq!(read_history(&root, "D", &other), Err(NoHistory::OtherDraft));
        assert_eq!(read_history(&root, "E", &other), Err(NoHistory::None));
        assert!(matches!(
            read_history(&root, "../D", &other),
            Err(NoHistory::Unreadable(_))
        ));
    }

    #[test]
    fn a_draft_written_without_its_history_leaves_one_that_no_longer_matches() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        let draft = draft();
        Folder::new(draft.clone())
            .save_with_history(&root, Some(&history()))
            .unwrap();
        // As a crash after the draft and before the history leaves it, or
        // another app's save.
        let mut moved = draft.clone();
        moved.tracks[0].segments[0].clip.alpha = 0.5;
        Folder::new(moved.clone()).save(&root).unwrap();
        assert!(file(&root).is_file());
        let opened = open(&root).unwrap().folder.draft;
        assert_eq!(
            read_history(&root, "D", &opened),
            Err(NoHistory::OtherDraft)
        );
        // Writing the same draft again keeps it.
        Folder::new(draft.clone())
            .save_with_history(&root, Some(&history()))
            .unwrap();
        Folder::new(draft.clone()).save(&root).unwrap();
        assert_eq!(read_history(&root, "D", &draft), Ok(history()));
    }

    #[test]
    fn a_fingerprint_is_the_same_from_the_file_as_from_the_draft() {
        let grouped = draft();
        let mut plain = grouped.clone();
        plain.tracks[0].segments.pop();
        plain.materials.drafts.clear();
        for draft in [grouped, plain] {
            let file = crate::write_draft(&draft).unwrap();
            let whole = fingerprint(&draft, Some(&file)).unwrap();
            assert_eq!(whole, fingerprint(&draft, None).unwrap());
            let json = serde_json::to_vec(&draft).unwrap();
            assert_eq!(whole.bytes, json.len() as u64);
        }
    }

    #[test]
    fn a_newer_format_or_a_file_that_does_not_read_is_dropped() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        let draft = draft();
        Folder::new(draft.clone())
            .save_with_history(&root, Some(&history()))
            .unwrap();
        let mut saved: Value = serde_json::from_slice(&fs::read(file(&root)).unwrap()).unwrap();
        saved["version"] = json!(2);
        fs::write(file(&root), serde_json::to_vec(&saved).unwrap()).unwrap();
        assert_eq!(read_history(&root, "D", &draft), Err(NoHistory::Version(2)));
        saved["version"] = json!(1);
        saved.as_object_mut().unwrap().remove("ends_at");
        fs::write(file(&root), serde_json::to_vec(&saved).unwrap()).unwrap();
        assert!(matches!(
            read_history(&root, "D", &draft),
            Err(NoHistory::Unreadable(_))
        ));
        fs::write(file(&root), b"{\"version\": 1, ").unwrap();
        assert!(matches!(
            read_history(&root, "D", &draft),
            Err(NoHistory::Unreadable(_))
        ));
    }

    #[test]
    fn a_renamed_project_keeps_its_history_and_a_copy_starts_fresh() {
        let temp = Temp::new();
        let root = temp.path.join("Trip");
        Folder::new(draft())
            .save_with_history(&root, Some(&history()))
            .unwrap();
        rename_project(&root, "Holiday").unwrap();
        let renamed = open(&root).unwrap().folder.draft;
        assert_eq!(renamed.name, "Holiday");
        assert_eq!(read_history(&root, "D", &renamed), Ok(history()));
        let copy = duplicate_project(&root).unwrap();
        assert!(!file(&copy).exists());
        let copied = open(&copy).unwrap().folder.draft;
        assert_eq!(read_history(&copy, "D", &copied), Err(NoHistory::None));
    }
}
