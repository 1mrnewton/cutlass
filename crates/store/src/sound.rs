//! Cleaned sounds: a clip's sound with Reduce noise or Enhance voice,
//! kept in the project's `Resources/audio_voice` folder, and the voice or
//! the rest Isolate voice pulls out, in `Resources/audio_separated`.
//!
//! A cleaned sound is one stretch of one source file's sound, at the
//! file's own rate and channels and lined up with it sample for sample,
//! as a WAV of 32-bit floats. It is made once by a job and kept with the
//! project, so export and other machines find it. Its name works as a
//! video copy's does: a hash of the file as it is on disk, how it was
//! cleaned and the model, then the stretch. So trimming a clip keeps it,
//! and a changed source or setting finds none.
//!
//! A separated sound is a file a clip of its own plays, so nothing here
//! removes it.

use std::path::{Path, PathBuf};

use cutlass_model::TimeRange;

use crate::StoreError;
use crate::enhance::{copy_file_as, find_copy_as, source_stems};

const VOICE_DIR: &str = "audio_voice";
const SEPARATED_DIR: &str = "audio_separated";
const EXTENSION: &str = "wav";

/// What a cleaned or separated sound was made from and how.
#[derive(Clone, Debug, PartialEq)]
pub struct SoundKey {
    /// The source file, as the shell opened it.
    pub source: PathBuf,
    /// How it was cleaned, written out: such as `noise`, `enhance 75`,
    /// `voice` or `rest`.
    pub clean: String,
    /// The model and method that made it, so a better one makes new ones.
    pub model: String,
}

impl SoundKey {
    fn stems(&self, project: &Path) -> Result<Vec<String>, StoreError> {
        let mut bytes = b"sound\0".to_vec();
        bytes.extend_from_slice(self.clean.as_bytes());
        bytes.push(0);
        bytes.extend_from_slice(self.model.as_bytes());
        source_stems(project, &self.source, &bytes)
    }
}

/// Which folder a sound goes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SoundKind {
    /// A clip's cleaned sound, which the clip plays in place of its file.
    Cleaned,
    /// A voice or the rest, which a clip of its own plays.
    Separated,
}

impl SoundKind {
    const fn folder(self) -> &'static str {
        match self {
            Self::Cleaned => VOICE_DIR,
            Self::Separated => SEPARATED_DIR,
        }
    }
}

/// Where the sound of `range` made as `key` says goes, in the project at
/// `project`. The folder is made; the file is not.
pub fn sound_file(
    project: &Path,
    kind: SoundKind,
    key: &SoundKey,
    range: &TimeRange,
) -> Result<PathBuf, StoreError> {
    copy_file_as(
        project,
        &key.stems(project)?,
        kind.folder(),
        range,
        EXTENSION,
    )
}

/// The shortest sound made as `key` says whose stretch covers `range`,
/// and that stretch, or `None` when there is none or the source cannot be
/// read.
#[must_use]
pub fn find_sound(
    project: &Path,
    kind: SoundKind,
    key: &SoundKey,
    range: &TimeRange,
) -> Option<(PathBuf, TimeRange)> {
    find_copy_as(
        project,
        &key.stems(project).ok()?,
        kind.folder(),
        range,
        EXTENSION,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(source: &Path, clean: &str) -> SoundKey {
        SoundKey {
            source: source.to_path_buf(),
            clean: clean.into(),
            model: "m".into(),
        }
    }

    #[test]
    fn a_sound_is_found_by_its_source_cleaning_and_stretch() {
        let dir = std::env::temp_dir().join(format!("cutlass-sound-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("talk.m4a");
        std::fs::write(&source, b"sound").unwrap();
        let held = TimeRange::new(1_000, 5_000_000);
        let file = sound_file(&dir, SoundKind::Cleaned, &key(&source, "noise"), &held).unwrap();
        assert!(file.to_string_lossy().contains("audio_voice"));
        assert!(file.to_string_lossy().ends_with("-1000-5000000.wav"));
        std::fs::write(&file, b"made").unwrap();

        let inside = TimeRange::new(2_000, 1_000_000);
        let (found, stretch) =
            find_sound(&dir, SoundKind::Cleaned, &key(&source, "noise"), &inside).unwrap();
        assert_eq!(
            (found.canonicalize().unwrap(), stretch),
            (file.canonicalize().unwrap(), held)
        );
        // Another cleaning, another folder, a wider stretch: none.
        assert!(find_sound(&dir, SoundKind::Cleaned, &key(&source, "voice"), &inside).is_none());
        assert!(find_sound(&dir, SoundKind::Separated, &key(&source, "noise"), &inside).is_none());
        let wider = TimeRange::new(0, 10_000_000);
        assert!(find_sound(&dir, SoundKind::Cleaned, &key(&source, "noise"), &wider).is_none());
        // A changed source finds none.
        std::fs::write(&source, b"another sound").unwrap();
        assert!(find_sound(&dir, SoundKind::Cleaned, &key(&source, "noise"), &inside).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_video_copy_with_the_same_name_is_not_a_sound() {
        let dir = std::env::temp_dir().join(format!("cutlass-sound-mp4-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("talk.m4a");
        std::fs::write(&source, b"sound").unwrap();
        let range = TimeRange::new(0, 1_000_000);
        let file = sound_file(&dir, SoundKind::Separated, &key(&source, "voice"), &range).unwrap();
        std::fs::write(file.with_extension("mp4"), b"not this").unwrap();
        assert!(find_sound(&dir, SoundKind::Separated, &key(&source, "voice"), &range).is_none());
        assert!(
            sound_file(
                &dir,
                SoundKind::Cleaned,
                &key(&source, "x"),
                &TimeRange::new(0, 0)
            )
            .is_err()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
