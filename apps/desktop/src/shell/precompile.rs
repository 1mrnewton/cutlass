//! Pre-process a compound or template clip: draw the draft inside it ahead
//! into a movie, so the preview plays that one file for the clip instead
//! of drawing every layer inside it each frame.
//!
//! A pre-processed clip is named by its inside as it was drawn: the file's
//! key is a hash of the draft inside, so any change inside leaves it
//! behind and an undo back to the same inside finds it again, as do later
//! runs while the file stays in the cache. The movie keeps the clip's see-
//! through parts, so what is under it still shows. The clip's sound still
//! comes from the draft inside, and export never reads the file: an
//! exported movie draws every layer as the project has it. A multi-camera
//! clip is not pre-processed: its clips share one inside and each shows its
//! own angle of it.

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use cutlass_codec::{CodecId, ContainerId};
use cutlass_model::{Draft, FrameRate, MaterialRef, SegmentId, TimeRange, template_length};
use cutlass_playback::FrameCache;
use cutlass_session::Session;

use super::render_space::touch;
use super::{Shell, ShellError, export_failure, locate};

/// Why a multi-camera clip is not pre-processed.
const MULTICAM_LIVE: &str = "a multi-camera clip is not pre-processed: each cut shows its own \
                             angle, so one file cannot stand in for them all";

/// How often a copy in use looks whether its files are still in the
/// folder. Another Cutlass on the same folder can delete one for room.
const FILE_LOOK: Duration = Duration::from_secs(1);
/// A file played that was last marked as used longer ago than this is
/// marked again, so one played every day outlasts renders left behind.
const USED_AGAIN: Duration = Duration::from_secs(60 * 60);

/// A copy of the open draft and what it was made from.
struct Made {
    /// The draft's id and revision.
    id: String,
    revision: u64,
    /// `None` when no clip in the draft has a file.
    copy: Option<Rc<Session>>,
    /// The files the copy plays.
    files: Vec<PathBuf>,
    /// When the files were last seen in the folder.
    seen: Instant,
}

impl Made {
    /// The copy for the draft `id` at `revision`, or `None` when this one
    /// is of another draft or a file it plays has gone. The files are
    /// looked for once every [`FILE_LOOK`], not on every frame.
    fn copy_for(&mut self, id: &str, revision: u64, now: Instant) -> Option<Option<Rc<Session>>> {
        if self.id != id || self.revision != revision {
            return None;
        }
        if now.saturating_duration_since(self.seen) >= FILE_LOOK {
            if !self.files.iter().all(|file| file.is_file()) {
                return None;
            }
            self.seen = now;
        }
        Some(self.copy.clone())
    }
}

/// Whether `file` is there, marking it as used now when it has not been
/// for [`USED_AGAIN`].
fn played(file: &std::path::Path) -> bool {
    let Ok(meta) = std::fs::metadata(file) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    let stale = meta
        .modified()
        .ok()
        .and_then(|used| SystemTime::now().duration_since(used).ok())
        .is_some_and(|ago| ago >= USED_AGAIN);
    if stale {
        touch(file);
    }
    true
}

/// The preview's copy of the open draft with each pre-processed clip
/// playing its file, made again when the draft changes.
#[derive(Default)]
pub(crate) struct Precompiled {
    /// The copy last made.
    made: RefCell<Option<Made>>,
    /// Pictures of the copy, apart from the timeline's.
    pub(crate) cache: RefCell<FrameCache>,
    /// Whether the clip picked at a revision has a file: the draft's id,
    /// the revision, the clip and the answer.
    picked: RefCell<Option<(String, u64, SegmentId, bool)>>,
}

impl Precompiled {
    /// Make the copy again on the next frame.
    pub(crate) fn forget(&self) {
        self.made.borrow_mut().take();
        self.picked.borrow_mut().take();
        self.cache.borrow_mut().clear();
    }
}

/// The file of a pre-processed clip whose inside has `key`, in `folder`.
fn file_for(folder: &std::path::Path, key: u64) -> PathBuf {
    folder.join(format!("compound-{key:016x}.webp"))
}

/// The key in the name [`file_for`] gives a file.
pub(super) fn read_file_name(name: &str) -> Option<u64> {
    let key = name.strip_prefix("compound-")?.strip_suffix(".webp")?;
    u64::from_str_radix(key, 16).ok()
}

impl Shell {
    /// Whether the selected clip is a compound or template clip that can
    /// be pre-processed.
    #[must_use]
    pub fn precompile_enabled(&self) -> bool {
        self.precompile_target().is_ok()
    }

    /// Whether the selected compound or template clip plays a file drawn
    /// from its inside as it is now.
    #[must_use]
    pub fn precompiled_selected(&self) -> bool {
        let Some(session) = self.session.as_ref() else {
            return false;
        };
        let Ok((segment, inside)) = self.precompile_target() else {
            return false;
        };
        let (id, revision) = (session.draft().id.to_string(), session.revision());
        if let Some((seen, at, clip, answer)) = self.precompiled.picked.borrow().as_ref()
            && *seen == id
            && *at == revision
            && *clip == segment
        {
            return *answer;
        }
        let answer = file_for(&self.renders_folder(), key_of(&inside)).is_file();
        *self.precompiled.picked.borrow_mut() = Some((id, revision, segment, answer));
        answer
    }

    /// The selected clip's segment and the draft inside it.
    fn precompile_target(&self) -> Result<(SegmentId, Draft), ShellError> {
        let draft = self.session_draft()?;
        let id = self
            .selected()
            .ok_or_else(|| ShellError::Unavailable("pick a compound clip first".to_owned()))?;
        let (segment, _) = locate(draft, id)
            .ok_or_else(|| ShellError::Unavailable("pick a compound clip first".to_owned()))?;
        match draft.materials.get(segment.material_id.as_str()) {
            // One file could hold only one of its angles, for every clip.
            Some(MaterialRef::Draft(material)) if material.multicam.is_some() => {
                Err(ShellError::Unavailable(MULTICAM_LIVE.to_owned()))
            }
            Some(MaterialRef::Draft(material)) => material
                .draft
                .as_deref()
                .filter(|inside| template_length(inside).0 > 0)
                .map(|inside| (segment.id.clone(), inside.clone()))
                .ok_or_else(|| ShellError::Unavailable("the compound clip is empty".to_owned())),
            _ => Err(ShellError::Unavailable(
                "only a compound or template clip is pre-processed".to_owned(),
            )),
        }
    }

    /// Draw the selected compound or template clip's inside ahead as a job,
    /// so the preview plays one file for it. A file already drawn for the
    /// inside as it is is taken at once.
    pub fn precompile_selected(&mut self) -> Result<(), ShellError> {
        let (_, inside) = self.precompile_target()?;
        let key = key_of(&inside);
        let folder = self.renders_folder();
        let path = file_for(&folder, key);
        if path.is_file() {
            touch(&path);
            self.precompiled.forget();
            self.set_notice("Pre-processed".to_owned());
            return Ok(());
        }
        let length = template_length(&inside);
        let side = cutlass_export::render_side(
            inside.canvas_config.width,
            inside.canvas_config.height,
            false,
        );
        let request = cutlass_export::ExportRequest {
            range: TimeRange::new(0, length.0),
            short_side: side,
            codec: CodecId::Webp,
            bitrate: 0,
            frame_rate: inside.frame_rate().unwrap_or(FrameRate::FPS_30),
            container: ContainerId::Still,
            audio: None,
            sidecar: None,
            late_by: 0,
            constant_rate: false,
            prores: cutlass_export::ProresProfile::Standard,
        };
        cutlass_export::validate(&request).map_err(export_failure)?;
        let models = self.models_ahead(&inside, &request.range)?;
        std::fs::create_dir_all(&folder).map_err(|error| ShellError::Io(error.to_string()))?;
        let root = self.path.clone();
        let readers = self.readers.clone();
        let encoders = self.encoders.clone();
        let fonts = Arc::clone(&self.face);
        let gpu = self.gpu.as_ref().map(|preview| {
            let renderer = preview.renderer();
            (renderer.device().clone(), renderer.queue().clone())
        });
        self.start_job("Pre-process", move |progress| {
            let renderer = gpu.map(|(device, queue)| cutlass_render::Renderer::new(device, queue));
            progress.stage("Drawing the compound clip");
            let mut report = |done: u64, total: u64| {
                if total > 0 {
                    #[allow(clippy::cast_precision_loss)]
                    progress.fraction(done as f32 / total as f32);
                }
                !progress.cancelled()
            };
            let sources = cutlass_export::MovieSources {
                draft: &inside,
                root: root.as_deref(),
                readers: &readers,
                fonts: &*fonts,
                renderer: renderer.as_ref(),
                encoders: &encoders,
            };
            let written = models.read().and_then(|()| {
                cutlass_export::write_animation(&sources, &request, false, &path, &mut report)
                    .map_err(|error| export_failure(error.without_kept()))?;
                models
                    .check()
                    .inspect_err(|_| super::render::drop_file(&path))
            });
            Box::new(move |shell: &mut Shell| {
                written?;
                shell.precompiled.forget();
                shell.prune_renders();
                shell.set_notice("Pre-processed".to_owned());
                Ok(())
            })
        })
    }

    /// The session the preview draws for the open draft: a copy with each
    /// pre-processed clip playing its file, or `None` when no clip has one
    /// and the draft itself is drawn.
    pub(crate) fn precompiled_session(&self) -> Option<Rc<Session>> {
        self.precompiled_session_at(Instant::now())
    }

    fn precompiled_session_at(&self, now: Instant) -> Option<Rc<Session>> {
        let session = self.session.as_ref()?;
        let draft = session.draft();
        if draft.materials.drafts.is_empty() {
            return None;
        }
        let id = draft.id.to_string();
        let revision = session.revision();
        if let Some(made) = self.precompiled.made.borrow_mut().as_mut()
            && let Some(copy) = made.copy_for(&id, revision, now)
        {
            return copy;
        }
        let folder = self.renders_folder();
        let mut copy = draft.clone();
        let mut files = Vec::new();
        for material in &mut copy.materials.drafts {
            // Its clips show different rows of the one inside.
            if material.multicam.is_some() {
                continue;
            }
            let Some(inside) = material.draft.as_deref() else {
                continue;
            };
            let key = key_of(inside);
            let path = file_for(&folder, key);
            if !played(&path) {
                continue;
            }
            let length = template_length(inside);
            let mut stand =
                cutlass_export::stand_in(inside, &path, &TimeRange::new(0, length.0), key);
            stand.id = format!("precompiled-{key:016x}").into();
            material.draft = Some(Box::new(stand));
            files.push(path);
        }
        let made = (!files.is_empty()).then(|| {
            // Its own id per revision, so a picture drawn from one copy is
            // never taken for another's.
            copy.id = format!("{id}-precompiled-{revision}").into();
            Rc::new(Session::open(copy))
        });
        self.precompiled.cache.borrow_mut().clear();
        *self.precompiled.made.borrow_mut() = Some(Made {
            id,
            revision,
            copy: made.clone(),
            files,
            seen: now,
        });
        made
    }
}

/// The key a pre-processed file of `inside` is named by.
pub(super) fn key_of(inside: &Draft) -> u64 {
    cutlass_export::render_key(inside)
}

#[cfg(test)]
mod tests;
