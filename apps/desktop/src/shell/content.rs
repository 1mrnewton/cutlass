//! Downloadable content from `assets.cutlass.sh`: what the index offers,
//! and the sticker sets the user downloaded into the Cutlass folder.
//!
//! At launch the sets in the folder are read into the sticker catalog and
//! the last index that checked is shown; a fresh index is asked for in the
//! background. A set downloads as a job; when it lands the catalog is read
//! again, so its stickers are on the shelf at once.

use std::path::PathBuf;
use std::sync::mpsc;

use cutlass_content::{ContentError, Index, Library};
use cutlass_download::Http;

use super::{Shell, ShellError};

type Refreshed = Result<Index, ContentError>;

#[derive(Default)]
pub(crate) struct Content {
    library: Option<Library>,
    /// The last index that checked.
    index: Option<Index>,
    refreshing: Option<mpsc::Receiver<Refreshed>>,
    /// Why the last fresh index did not come, until one does.
    failed: Option<String>,
}

/// A sticker set the shelf offers or holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OfferedSet {
    pub id: String,
    pub name: String,
    pub author: String,
    pub license: String,
    pub stickers: u32,
    pub bytes: u64,
    /// The version in the folder, when it is there.
    pub installed: Option<String>,
    /// A newer version than the one in the folder is offered.
    pub update: bool,
}

fn library_at(folder: PathBuf) -> Library {
    if cfg!(test) {
        // Tests never reach the network: nothing listens on port 9.
        Library::from("http://127.0.0.1:9", cutlass_content::PUBLIC_KEY, folder)
    } else {
        Library::new(folder)
    }
}

impl Shell {
    /// Keep downloaded content in `folder` from now on: read the sticker
    /// sets there into the shelf and show the last index that checked.
    pub fn keep_content_folder(&mut self, folder: PathBuf) {
        let library = library_at(folder);
        for problem in cutlass_stickers::load_sets(&library.sticker_sets()) {
            cutlass_logger::warn!("sticker set left out: {problem}");
        }
        self.content.index = library.cached();
        self.content.library = Some(library);
    }

    /// Ask for a fresh index in the background, unless one is on its way.
    pub fn refresh_content(&mut self) {
        let Some(library) = self.content.library.clone() else {
            return;
        };
        if self.content.refreshing.is_some() {
            return;
        }
        let (send, receive) = mpsc::channel();
        let spawned = std::thread::Builder::new()
            .name("content index".to_owned())
            .spawn(move || {
                let _ = send.send(library.refresh(&Http::new()));
            });
        if spawned.is_ok() {
            self.content.refreshing = Some(receive);
        }
    }

    /// Take a fresh index when it has come. True when the shelf changed.
    pub fn poll_content(&mut self) -> bool {
        let Some(receive) = &self.content.refreshing else {
            return false;
        };
        let refreshed = match receive.try_recv() {
            Ok(refreshed) => refreshed,
            Err(mpsc::TryRecvError::Empty) => return false,
            Err(mpsc::TryRecvError::Disconnected) => {
                Err(ContentError::Fetch("the check stopped".to_owned()))
            }
        };
        self.content.refreshing = None;
        match refreshed {
            Ok(index) => {
                self.content.index = Some(index);
                self.content.failed = None;
            }
            Err(error) => {
                cutlass_logger::warn!("content index: {error}");
                self.content.failed = Some(error.to_string());
            }
        }
        true
    }

    /// Whether a fresh index is on its way.
    #[must_use]
    pub fn content_refreshing(&self) -> bool {
        self.content.refreshing.is_some()
    }

    /// Why the last fresh index did not come, while none has since.
    #[must_use]
    pub fn content_failed(&self) -> Option<&str> {
        self.content.failed.as_deref()
    }

    /// Every sticker set offered or in the folder: the index's order, then
    /// any in the folder it no longer names.
    #[must_use]
    pub fn sticker_sets(&self) -> Vec<OfferedSet> {
        let Some(library) = &self.content.library else {
            return Vec::new();
        };
        let installed = library.installed();
        let version_of = |id: &str| {
            installed
                .iter()
                .find(|set| set.id == id)
                .map(|set| set.version.clone())
        };
        let mut sets: Vec<OfferedSet> = self
            .content
            .index
            .iter()
            .flat_map(|index| &index.sticker_sets)
            .map(|set| {
                let installed = version_of(&set.id);
                OfferedSet {
                    id: set.id.clone(),
                    name: set.name.clone(),
                    author: set.author.clone(),
                    license: set.license.clone(),
                    stickers: set.stickers,
                    bytes: set.bytes,
                    update: installed
                        .as_ref()
                        .is_some_and(|version| *version != set.version),
                    installed,
                }
            })
            .collect();
        for set in installed {
            if !sets.iter().any(|offered| offered.id == set.id) {
                sets.push(OfferedSet {
                    name: set.id.clone(),
                    id: set.id,
                    author: String::new(),
                    license: String::new(),
                    stickers: 0,
                    bytes: 0,
                    installed: Some(set.version),
                    update: false,
                });
            }
        }
        sets
    }

    /// Download the sticker set `id` the index offers, as a job; its
    /// stickers are on the shelf when it lands.
    pub fn download_sticker_set(&mut self, id: &str) -> Result<(), ShellError> {
        let (Some(library), Some(index)) = (&self.content.library, &self.content.index) else {
            return Err(ShellError::Unavailable(
                "the list of sticker sets has not come yet".to_owned(),
            ));
        };
        let Some(set) = index.sticker_set(id).cloned() else {
            return Err(ShellError::Unavailable(format!(
                "no sticker set {id} is offered"
            )));
        };
        let library = library.clone();
        let label = format!("Download {}", set.name);
        self.start_job(&label, move |progress| {
            progress.stage(&format!("Downloading {}", set.name));
            let result = library.install_sticker_set(
                &Http::new(),
                &set,
                &|| progress.cancelled(),
                &|fraction| progress.fraction(fraction),
            );
            Box::new(move |shell: &mut Shell| match result {
                Ok(_) => {
                    shell.reload_sticker_sets();
                    shell.set_notice(format!("{} is on the sticker shelf", set.name));
                    Ok(())
                }
                Err(ContentError::Stopped) => Ok(()),
                Err(error) => Err(ShellError::Unavailable(format!(
                    "{} did not download: {error}",
                    set.name
                ))),
            })
        })
    }

    /// Take the sticker set `id` off the shelf and out of the folder.
    /// Projects keep the stickers they placed.
    pub fn remove_sticker_set(&mut self, id: &str) -> Result<(), ShellError> {
        let Some(library) = &self.content.library else {
            return Ok(());
        };
        library
            .remove_sticker_set(id)
            .map_err(|error| ShellError::Io(error.to_string()))?;
        self.reload_sticker_sets();
        Ok(())
    }

    fn reload_sticker_sets(&mut self) {
        if let Some(library) = &self.content.library {
            for problem in cutlass_stickers::load_sets(&library.sticker_sets()) {
                cutlass_logger::warn!("sticker set left out: {problem}");
            }
        }
    }
}
