//! Lines of text into sound files, the job every shell runs.
//!
//! Each line becomes a WAV in a cache folder, named by its text, voice and
//! speed ([`crate::key`]), so the same line is made once. The model loads
//! into a slot the caller keeps, so the next job finds it there; a voice
//! not yet on the device is fetched first.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use cutlass_download::fetch_model;

use crate::{RATE, Speaker, VoiceError, catalog, key, wav};

/// Speeds a picker offers, as the model takes them (1 is its own pace).
pub const SLOWEST: f32 = 0.5;
pub const FASTEST: f32 = 2.0;

/// The model between jobs: empty until the first one loads it, and empty
/// again when the owner lets it go to give its memory back.
pub type Slot = Mutex<Option<Speaker>>;

/// What a job is doing, for the shell to say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Fetching the picked voice's own file, half a megabyte.
    FetchingVoice,
    /// Reading the model into memory.
    Loading,
    /// Saying line `index` (from 0) of `count`.
    Speaking { index: usize, count: usize },
}

/// How a job hears from its shell and tells it how far it is.
pub struct Work<'a> {
    /// Asked often; yes stops the job with [`VoiceError::Cancelled`].
    pub cancelled: &'a dyn Fn() -> bool,
    pub stage: &'a dyn Fn(Stage),
    /// How much is made, 0 to 1 over every line.
    pub fraction: &'a dyn Fn(f32),
}

/// `text` as it is said: runs of spaces and line ends as one space, or
/// `None` when it has no letter or digit.
#[must_use]
pub fn words(text: &str) -> Option<String> {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    text.chars().any(char::is_alphanumeric).then_some(text)
}

/// A few words to hear voice `id` by.
#[must_use]
pub fn sample_text(id: &str) -> String {
    format!(
        "Hi, I'm {}. This is how your words will sound.",
        catalog::voice(id).name
    )
}

/// Make each of `lines` into a WAV file in `cache`, said by `voice` at
/// `speed` (held to [`SLOWEST`]..[`FASTEST`]), and answer the files in the
/// order of `lines`. A line made before is used again, and when every line
/// was, the model is not loaded at all. Otherwise the model in `dir` (its
/// folder, [`catalog::folder`]) is loaded into `slot` unless it is there,
/// after the voice's file is fetched beside it when it is missing. Long
/// lines are said a few sentences at a time ([`Speaker::say`]).
///
/// # Errors
///
/// [`VoiceError::Cancelled`] when stopped, [`VoiceError::Io`] when the
/// voice did not download or a file did not write, and why the model
/// failed otherwise. Files made before the failure stay in the cache.
pub fn make(
    slot: &Slot,
    dir: &Path,
    cache: &Path,
    lines: &[String],
    voice: &str,
    speed: f32,
    work: &Work<'_>,
) -> Result<Vec<PathBuf>, VoiceError> {
    let entry = catalog::voice(voice);
    let speed = speed.clamp(SLOWEST, FASTEST);
    let files: Vec<PathBuf> = lines
        .iter()
        .map(|line| cache.join(format!("{}.wav", key(line, entry.id, speed))))
        .collect();
    let count = lines.len().max(1) as f32;
    let mut guard = None;
    for (index, (line, file)) in lines.iter().zip(&files).enumerate() {
        if (work.cancelled)() {
            return Err(VoiceError::Cancelled);
        }
        if !file.is_file() {
            let speaker = match &mut guard {
                Some(guard) => guard,
                empty => empty.insert(ready(slot, dir, entry, work)?),
            };
            let speaker = speaker
                .as_mut()
                .ok_or_else(|| VoiceError::Io("the voice model did not load".to_owned()))?;
            (work.stage)(Stage::Speaking {
                index,
                count: lines.len(),
            });
            let samples = speaker.say(line, entry.id, speed, work.cancelled, &|part| {
                (work.fraction)((index as f32 + part) / count);
            })?;
            wav::write(file, &samples, RATE)?;
        }
        (work.fraction)((index + 1) as f32 / count);
    }
    Ok(files)
}

/// The slot with the model in it and `entry`'s file on the device.
fn ready<'a>(
    slot: &'a Slot,
    dir: &Path,
    entry: &'static catalog::VoiceEntry,
    work: &Work<'_>,
) -> Result<std::sync::MutexGuard<'a, Option<Speaker>>, VoiceError> {
    if !catalog::present(dir) {
        return Err(VoiceError::Io(
            "the voice model is not on this device".to_owned(),
        ));
    }
    if !catalog::voice_present(dir, entry.id) {
        (work.stage)(Stage::FetchingVoice);
        // The folder is `Models/<FOLDER>`; the fetch names it itself.
        let models = dir
            .parent()
            .ok_or_else(|| VoiceError::Io("the voice model has no folder".to_owned()))?;
        if dir.file_name().and_then(|name| name.to_str()) != Some(catalog::FOLDER) {
            return Err(VoiceError::Io(format!(
                "the voice {} is not on this device",
                entry.name
            )));
        }
        fetch_model(&entry.file, models, work.cancelled, &|_| {}).map_err(|message| {
            if (work.cancelled)() {
                VoiceError::Cancelled
            } else {
                VoiceError::Io(format!(
                    "the voice {} did not download: {message}",
                    entry.name
                ))
            }
        })?;
    }
    let mut guard = slot
        .lock()
        .map_err(|_| VoiceError::Io("the voice model failed before".to_owned()))?;
    if guard.is_none() {
        (work.stage)(Stage::Loading);
        *guard = Some(Speaker::load(dir)?);
    }
    Ok(guard)
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};

    use super::*;

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("cutlass-voice-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn words_are_one_spaced_line_or_nothing() {
        assert_eq!(words("  Hello\n  there. ").as_deref(), Some("Hello there."));
        assert_eq!(words("7"), Some("7".to_owned()));
        assert_eq!(words(" ... \n"), None);
        assert_eq!(words(""), None);
        assert!(sample_text("bf_emma").contains("Emma"));
        assert!(sample_text("nobody").contains("Heart"));
    }

    #[test]
    fn lines_made_before_are_used_again_without_the_model() {
        let cache = temp("made-before");
        let lines = ["Hello.".to_owned(), "Again.".to_owned()];
        // Out of range speeds are held, so 9 is the fastest's file.
        for line in &lines {
            let name = format!("{}.wav", key(line, "bf_emma", FASTEST));
            std::fs::write(cache.join(name), b"RIFF").unwrap();
        }
        let slot = Slot::default();
        let stages = RefCell::new(Vec::new());
        let last = Cell::new(0.0_f32);
        let work = Work {
            cancelled: &|| false,
            stage: &|stage| stages.borrow_mut().push(stage),
            fraction: &|part| last.set(part),
        };
        // No model folder at all: nothing is asked of it.
        let nowhere = cache.join("no-model");
        let files = make(&slot, &nowhere, &cache, &lines, "bf_emma", 9.0, &work).unwrap();
        assert_eq!(files.len(), 2);
        assert!(files.iter().all(|file| file.is_file()));
        assert!(stages.borrow().is_empty());
        assert!(slot.lock().unwrap().is_none());
        assert!((last.get() - 1.0).abs() < 1e-6);
        // No lines: no files, no model.
        assert!(
            make(&slot, &nowhere, &cache, &[], "bf_emma", 1.0, &work)
                .unwrap()
                .is_empty()
        );
        std::fs::remove_dir_all(&cache).unwrap();
    }

    #[test]
    fn a_missing_model_or_a_stop_makes_nothing() {
        let cache = temp("missing");
        let slot = Slot::default();
        let lines = ["Hello.".to_owned()];
        let quiet = Work {
            cancelled: &|| false,
            stage: &|_| {},
            fraction: &|_| {},
        };
        let missing = make(&slot, &cache.join("none"), &cache, &lines, "", 1.0, &quiet);
        assert_eq!(
            missing,
            Err(VoiceError::Io(
                "the voice model is not on this device".to_owned()
            ))
        );
        let stopped = Work {
            cancelled: &|| true,
            ..quiet
        };
        assert_eq!(
            make(
                &slot,
                &cache.join("none"),
                &cache,
                &lines,
                "",
                1.0,
                &stopped
            ),
            Err(VoiceError::Cancelled)
        );
        assert_eq!(std::fs::read_dir(&cache).unwrap().count(), 0);
        std::fs::remove_dir_all(&cache).unwrap();
    }

    /// With the model beside the checkout: a line is said into the cache,
    /// the model stays in the slot, and the second call reads the file.
    #[test]
    fn a_line_is_said_once_and_the_model_stays_loaded() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files")
            .join(catalog::FOLDER);
        if !catalog::present(&dir) || !catalog::voice_present(&dir, "af_heart") {
            return;
        }
        let cache = temp("said-once");
        let slot = Slot::default();
        let stages = RefCell::new(Vec::new());
        let work = Work {
            cancelled: &|| false,
            stage: &|stage| stages.borrow_mut().push(stage),
            fraction: &|_| {},
        };
        let lines = ["Hello from Accra.".to_owned()];
        let files = make(&slot, &dir, &cache, &lines, "af_heart", 1.0, &work).unwrap();
        let bytes = std::fs::read(&files[0]).unwrap();
        assert_eq!(&bytes[..4], b"RIFF");
        // More than half a second of 24 kHz 16-bit sound.
        assert!(bytes.len() > 24_000, "{}", bytes.len());
        assert_eq!(
            *stages.borrow(),
            [Stage::Loading, Stage::Speaking { index: 0, count: 1 }]
        );
        assert!(slot.lock().unwrap().is_some());
        stages.borrow_mut().clear();
        let again = make(&slot, &dir, &cache, &lines, "af_heart", 1.0, &work).unwrap();
        assert_eq!(again, files);
        assert!(stages.borrow().is_empty());
        std::fs::remove_dir_all(&cache).unwrap();
    }
}
