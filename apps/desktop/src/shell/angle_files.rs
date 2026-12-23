//! Whether the files of a multi-camera clip's angles are there and can be
//! read, so a camera with nothing to show says why.
//!
//! Asking never waits for a file to be read: whether one is there is looked
//! at once a second, and reading one that is new or has changed is done by
//! a thread of its own.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant, SystemTime};

use cutlass_model::{Draft, MaterialRef, Segment};

use super::Shell;

/// How long what was seen of a file is taken to hold.
const HOLDS: Duration = Duration::from_secs(1);

/// What keeps a file from playing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileTrouble {
    Missing,
    /// It is there and is not a picture, movie or sound Cutlass can read.
    Unreadable,
}

impl FileTrouble {
    /// In two words, for a cell or a list.
    #[must_use]
    pub fn short(self) -> &'static str {
        match self {
            Self::Missing => "File missing",
            Self::Unreadable => "File unreadable",
        }
    }

    /// What is wrong with the angle `name` and how to put it right.
    #[must_use]
    pub fn help(self, name: &str) -> String {
        let (what, with) = match self {
            Self::Missing => ("is missing", "Link to media"),
            Self::Unreadable => ("cannot be read", "Replace clip"),
        };
        format!(
            "The file of {name} {what}. Open the multi-camera clip, right-click that camera's clip and choose {with}"
        )
    }
}

/// The length and age of a file: another one is another file.
type Stamp = (u64, Option<SystemTime>);

struct Known {
    seen: Instant,
    /// `None` when it was not there.
    stamp: Option<Stamp>,
    /// `None` while it is being read.
    trouble: Option<Option<FileTrouble>>,
}

struct Reader {
    ask: Sender<(PathBuf, Stamp)>,
    said: Receiver<(PathBuf, Stamp, bool)>,
}

impl Reader {
    /// A thread that reads the files asked of it, until this is dropped.
    fn start() -> Option<Self> {
        let (ask, asked) = channel::<(PathBuf, Stamp)>();
        let (say, said) = channel();
        let started = std::thread::Builder::new()
            .name("angle-files".into())
            .spawn(move || {
                for (file, stamp) in asked {
                    let read = cutlass_probe::probe(&file);
                    if let Err(error) = &read {
                        cutlass_logger::warn!(
                            "an angle's file {} cannot be read: {error}",
                            file.display()
                        );
                    }
                    if say.send((file, stamp, read.is_ok())).is_err() {
                        return;
                    }
                }
            });
        match started {
            Ok(_) => Some(Self { ask, said }),
            Err(error) => {
                cutlass_logger::warn!("the angles' files are not looked at: {error}");
                None
            }
        }
    }
}

#[derive(Default)]
struct Files {
    known: HashMap<PathBuf, Known>,
    reader: Option<Reader>,
    /// One that would not play does now, so what was drawn without it is
    /// stale.
    healed: bool,
}

impl Files {
    fn hear(&mut self) {
        let Some(reader) = &self.reader else {
            return;
        };
        while let Ok((file, stamp, reads)) = reader.said.try_recv() {
            if let Some(known) = self.known.get_mut(&file)
                && known.stamp == Some(stamp)
            {
                known.trouble = Some((!reads).then_some(FileTrouble::Unreadable));
            }
        }
    }

    fn trouble(&mut self, file: &Path) -> Option<FileTrouble> {
        self.hear();
        let old = self.known.get(file);
        if let Some(known) = old
            && known.seen.elapsed() < HOLDS
        {
            return known.trouble.flatten();
        }
        let data = std::fs::metadata(file).ok().filter(|data| data.is_file());
        let stamp = data.map(|data| (data.len(), data.modified().ok()));
        let same = old.is_some_and(|known| known.stamp == stamp);
        let was = old.and_then(|known| known.trouble.flatten());
        let trouble = match stamp {
            _ if same => old.and_then(|known| known.trouble),
            None => {
                cutlass_logger::warn!("an angle's file {} is missing", file.display());
                Some(Some(FileTrouble::Missing))
            }
            Some(stamp) => {
                self.healed |= was.is_some();
                if self.reader.is_none() {
                    self.reader = Reader::start();
                }
                let asked = self
                    .reader
                    .as_ref()
                    .is_some_and(|reader| reader.ask.send((file.to_path_buf(), stamp)).is_ok());
                // With nothing to read it, it is taken to be fine.
                (!asked).then_some(None)
            }
        };
        self.known.insert(
            file.to_path_buf(),
            Known {
                seen: Instant::now(),
                stamp,
                trouble,
            },
        );
        trouble.flatten()
    }

    fn pending(&mut self) -> bool {
        self.hear();
        self.known.values().any(|known| known.trouble.is_none())
    }
}

/// What is known of the angles' files.
#[derive(Default)]
pub(super) struct AngleFiles(RefCell<Files>);

impl AngleFiles {
    /// Whether a file is being read, so the answer may change soon.
    pub(super) fn pending(&self) -> bool {
        self.0.borrow_mut().pending()
    }

    /// Whether a file came back since this was last asked.
    pub(super) fn healed(&self) -> bool {
        std::mem::take(&mut self.0.borrow_mut().healed)
    }
}

impl Shell {
    /// What keeps the file `clip`, a clip of `inside`, plays from playing.
    /// `None` when it plays, is still being read, or has no file.
    pub(super) fn clip_trouble(&self, inside: &Draft, clip: &Segment) -> Option<FileTrouble> {
        let stored = match inside.materials.get(clip.material_id.as_str())? {
            MaterialRef::Video(video) => &video.path,
            MaterialRef::Audio(audio) => &audio.path,
            _ => return None,
        };
        if stored.is_empty() {
            return None;
        }
        match self.sound_file(stored) {
            Ok(file) => self.angle_files.0.borrow_mut().trouble(&file),
            // Not a path into the project.
            Err(_) => Some(FileTrouble::Missing),
        }
    }

    /// An angle's file is being read, to say whether it can be.
    #[must_use]
    pub fn angle_files_pending(&self) -> bool {
        self.angle_files.pending()
    }
}

#[cfg(test)]
mod tests;
