//! The 3D models this process has read, each file once.
//!
//! A model's file may be large and is read whole, so it is read off the
//! thread that draws: a preview is told it is not here yet and draws again,
//! an export waits. The store itself holds no model, only where one is while
//! somebody does: [`Models`] keeps those of one open draft, across its
//! revisions and shared with its compounds, so an edit elsewhere never reads
//! a file again and closing the project lets them go. A film may show more
//! models than fit in memory, one after another, so past [`MOST`] those no
//! frame has asked for lately go before that, and are read again when they
//! are next shown. A file that did not read is remembered with why, until it
//! changes on disk, which a preview notices without an edit. The one exception is a model just imported, which
//! [`lent`] holds until it is asked for.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError, Weak};
use std::time::SystemTime;

use cutlass_glb::Model;
use cutlass_glb::limits::Limits;
use cutlass_model::{Draft, Micros, TimeRange};

use crate::model3d::ModelMotion;

mod lent;
pub use lent::{lend_model, recall_models};

/// The most files read at once off the caller's thread. A model takes many
/// times its file while it is read.
const READERS: usize = 2;

/// What the models of one open draft may take together, in bytes. A frame
/// always has the ones it draws, whatever they take.
const MOST: usize = 512 << 20;

/// Why a file could not be tried at all, or a reader stopped short.
const UNREADABLE: &str = "the file could not be read";
const MISSING: &str = "the file is missing";

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Which file a path names now: a copy put in its place is another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stamp {
    length: u64,
    modified: Option<SystemTime>,
}

impl Stamp {
    /// `None` when there is no file at `path`.
    fn of(path: &Path) -> Option<Self> {
        let about = std::fs::metadata(path).ok()?;
        about.is_file().then(|| Self {
            length: about.len(),
            modified: about.modified().ok(),
        })
    }
}

/// Whether a preview's GPU has a model, so that a frame with it draws at
/// once. One that has not gets it meanwhile, off the thread that draws, and
/// the frame does without. Asked for each model of each frame.
pub type ModelGate = Arc<dyn Fn(&Arc<Model>) -> bool + Send + Sync>;

type Made = Result<Arc<Model>, String>;

/// One reading of a file, held by everyone who waits for it.
#[derive(Default)]
struct Job {
    made: Mutex<Option<Made>>,
    done: Condvar,
}

impl Job {
    fn finish(&self, made: Made) {
        locked(&self.made).get_or_insert(made);
        self.done.notify_all();
    }

    fn made(&self) -> Option<Made> {
        locked(&self.made).clone()
    }

    fn wait(&self) -> Made {
        let mut made = locked(&self.made);
        loop {
            match made.as_ref() {
                Some(made) => return made.clone(),
                None => {
                    made = self.done.wait(made).unwrap_or_else(PoisonError::into_inner);
                }
            }
        }
    }
}

/// Answers those who wait even if the reader never got to an answer.
struct Answering(Arc<Job>);

impl Drop for Answering {
    fn drop(&mut self) {
        self.0.finish(Err(UNREADABLE.to_owned()));
    }
}

enum Entry {
    Reading(Arc<Job>),
    Read(Weak<Model>),
    Failed(String),
}

#[derive(Default)]
struct Store {
    files: HashMap<PathBuf, (Stamp, Entry)>,
    /// The animations of the files read lately, kept when the model itself
    /// is gone so that a picker need not have it read again.
    motions: HashMap<PathBuf, (Stamp, Arc<[ModelMotion]>)>,
    /// Held for whoever asks next, the last one lent last.
    lent: Vec<lent::Lent>,
    /// A thread waits for the time of those to be up.
    timing: bool,
    /// How often each file was read, for tests.
    #[cfg(test)]
    reads: HashMap<PathBuf, usize>,
}

/// The most files whose animations are remembered.
const MOTIONS: usize = 256;

impl Store {
    fn remember(&mut self, path: &Path, stamp: Stamp, model: &Model) {
        if self.motions.len() >= MOTIONS && !self.motions.contains_key(path) {
            // Read again when next asked for, which few of them will be.
            self.motions.clear();
        }
        let motions = ModelMotion::all(model);
        self.motions.insert(path.to_path_buf(), (stamp, motions));
    }
}

fn store() -> &'static Mutex<Store> {
    static STORE: OnceLock<Mutex<Store>> = OnceLock::new();
    STORE.get_or_init(Mutex::default)
}

/// Places for [`READERS`], taken while a file is read off its caller's
/// thread.
struct Places {
    taken: Mutex<usize>,
    freed: Condvar,
}

pub(crate) struct Place;

static PLACES: Places = Places {
    taken: Mutex::new(0),
    freed: Condvar::new(),
};

impl Place {
    fn take() -> Self {
        let mut taken = locked(&PLACES.taken);
        while *taken >= READERS {
            taken = PLACES
                .freed
                .wait(taken)
                .unwrap_or_else(PoisonError::into_inner);
        }
        *taken += 1;
        Self
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        let mut taken = locked(&PLACES.taken);
        *taken = taken.saturating_sub(1);
        drop(taken);
        PLACES.freed.notify_one();
    }
}

/// The model in the file at `path`, no more of it read than a model may
/// take.
fn read(path: &Path) -> Made {
    let most = Limits::default().file_bytes as u64;
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|file| file.take(most.saturating_add(1)).read_to_end(&mut bytes))
        .map_err(|error| format!("{UNREADABLE}: {error}"))?;
    Model::parse(&bytes)
        .map(Arc::new)
        .map_err(|error| error.to_string())
}

/// Reads `path` for `job` and leaves in the store what came of it.
fn work(path: &Path, stamp: Stamp, job: Arc<Job>) {
    let answering = Answering(job);
    let made = read(path);
    let kept = match &made {
        Ok(model) => Entry::Read(Arc::downgrade(model)),
        Err(reason) => {
            cutlass_logger::warn!("3d model: {}: {reason}", path.display());
            Entry::Failed(reason.clone())
        }
    };
    let mut store = locked(store());
    if let Ok(model) = &made {
        store.remember(path, stamp, model);
    }
    answering.0.finish(made);
    // Unless the file changed meanwhile and is being read again.
    if let Some(entry) = store.files.get_mut(path)
        && entry.0 == stamp
    {
        entry.1 = kept;
    }
}

/// How the file at `path`, as `stamp` says it is, stands: read, failed, or
/// a job to wait for. With `wait` a file nobody has read is read on this
/// thread, else on one of its own.
fn ask(path: &Path, stamp: Stamp, wait: bool) -> Asked {
    ask_in(locked(store()), path, stamp, wait)
}

/// [`ask`] of a store already locked, by who has just looked in it for
/// something else: between two locks a reader could end, and with nobody
/// holding the model the file would be read again.
fn ask_in(found: MutexGuard<'_, Store>, path: &Path, stamp: Stamp, wait: bool) -> Asked {
    let job = {
        let mut store = found;
        if let Some((known, entry)) = store.files.get(path)
            && *known == stamp
        {
            match entry {
                Entry::Reading(job) => return Asked::Reading(Arc::clone(job)),
                Entry::Failed(reason) => return Asked::Made(Err(reason.clone())),
                Entry::Read(model) => {
                    if let Some(model) = model.upgrade() {
                        return Asked::Made(Ok(model));
                    }
                }
            }
        }
        // Files nobody holds any more need no entry.
        store.files.retain(
            |_, (_, entry)| !matches!(entry, Entry::Read(model) if model.strong_count() == 0),
        );
        let job = Arc::new(Job::default());
        store.files.insert(
            path.to_path_buf(),
            (stamp, Entry::Reading(Arc::clone(&job))),
        );
        #[cfg(test)]
        {
            *store.reads.entry(path.to_path_buf()).or_default() += 1;
        }
        job
    };
    if wait {
        work(path, stamp, Arc::clone(&job));
        return Asked::Reading(job);
    }
    let started = std::thread::Builder::new()
        .name("cutlass-3d-model".to_owned())
        .spawn({
            let (path, job) = (path.to_path_buf(), Arc::clone(&job));
            move || {
                let _place = Place::take();
                work(&path, stamp, job);
            }
        });
    if let Err(error) = started {
        // Tried again when it is next asked for.
        job.finish(Err(format!("{UNREADABLE}: {error}")));
        locked(store()).files.remove(path);
    }
    Asked::Reading(job)
}

enum Asked {
    Made(Made),
    Reading(Arc<Job>),
}

/// Why the 3D model at `path` does not show: its file is not there, or was
/// read and refused. `None` for one that reads, or that nobody has asked
/// for yet. Never reads the file.
#[must_use]
pub fn model_problem(path: &Path) -> Option<String> {
    let Some(stamp) = Stamp::of(path) else {
        return Some(MISSING.to_owned());
    };
    match locked(store()).files.get(path) {
        Some((known, Entry::Failed(reason))) if *known == stamp => Some(reason.clone()),
        _ => None,
    }
}

/// Whether the 3D model at `path` is being read now. Never reads the file.
#[must_use]
pub fn model_reading(path: &Path) -> bool {
    matches!(
        locked(store()).files.get(path),
        Some((_, Entry::Reading(_)))
    )
}

/// The 3D model at `path` while somebody holds it. Never reads the file, so
/// it can be asked for as often as a window is drawn.
#[must_use]
pub fn held_model(path: &Path) -> Option<Arc<Model>> {
    match locked(store()).files.get(path) {
        Some((_, Entry::Read(model))) => model.upgrade(),
        _ => None,
    }
}

/// The animations in the 3D model file at `path`, for a picker, in the
/// file's order. It never waits: `None` while the file is being read, which
/// this starts when nobody has. A file that is missing or was refused has
/// none, and [`model_problem`] says why.
#[must_use]
pub fn model_motions(path: &Path) -> Option<Arc<[ModelMotion]>> {
    let Some(stamp) = Stamp::of(path) else {
        return Some(Arc::default());
    };
    let store = locked(store());
    if let Some(known) = known_motions(&store, path, stamp) {
        return Some(known);
    }
    match ask_in(store, path, stamp, false) {
        Asked::Made(Ok(model)) => Some(ModelMotion::all(&model)),
        Asked::Made(Err(_)) => Some(Arc::default()),
        Asked::Reading(_) => None,
    }
}

/// [`model_motions`] for a caller that can wait for the file to be read.
///
/// # Errors
///
/// The file is missing or is no model this app reads, in words for the
/// person who added it.
pub fn read_model_motions(path: &Path) -> Result<Arc<[ModelMotion]>, String> {
    let stamp = Stamp::of(path).ok_or(MISSING)?;
    let store = locked(store());
    if let Some(known) = known_motions(&store, path, stamp) {
        return Ok(known);
    }
    let made = match ask_in(store, path, stamp, true) {
        Asked::Made(made) => made,
        Asked::Reading(job) => job.wait(),
    };
    made.map(|model| ModelMotion::all(&model))
}

/// The 3D model at `path`, read here if nobody has it, for a caller that can
/// wait and that lets it go again.
///
/// # Errors
///
/// As [`read_model_motions`].
pub fn read_model(path: &Path) -> Result<Arc<Model>, String> {
    let stamp = Stamp::of(path).ok_or(MISSING)?;
    match ask(path, stamp, true) {
        Asked::Made(made) => made,
        Asked::Reading(job) => job.wait(),
    }
}

fn known_motions(store: &Store, path: &Path, stamp: Stamp) -> Option<Arc<[ModelMotion]>> {
    let (known, motions) = store.motions.get(path)?;
    (*known == stamp).then(|| Arc::clone(motions))
}

/// What one open draft has of a file.
enum Held {
    Reading(Arc<Job>),
    Made(Made),
}

struct Kept {
    held: Held,
    stamp: Stamp,
    /// The revision its stamp was last read in.
    checked: u64,
    /// The frame that last asked for it.
    used: u64,
}

impl Kept {
    /// Whether the file was read and refused.
    fn failed(&self) -> bool {
        match &self.held {
            Held::Made(made) => made.is_err(),
            Held::Reading(job) => matches!(job.made(), Some(Err(_))),
        }
    }

    /// About what it holds in memory.
    fn bytes(&self) -> usize {
        match &self.held {
            Held::Made(Ok(model)) => model.bytes(),
            Held::Made(Err(_)) => 0,
            // Read ahead of time and not asked for since.
            Held::Reading(job) => match locked(&job.made).as_ref() {
                Some(Ok(model)) => model.bytes(),
                _ => 0,
            },
        }
    }
}

/// The models of one open draft and of the compounds in it.
#[derive(Default)]
pub(crate) struct Models {
    state: Mutex<State>,
}

struct State {
    kept: HashMap<PathBuf, Kept>,
    revision: u64,
    frame: u64,
    /// The frame models were last read ahead in.
    ahead: Option<u64>,
    /// See [`MOST`].
    most: usize,
    /// A model was asked for that is still being read, or held back.
    waiting: bool,
    /// See [`Models::hold`].
    held: bool,
    /// See [`Models::set_gate`].
    gate: Option<ModelGate>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            kept: HashMap::new(),
            revision: 0,
            frame: 0,
            ahead: None,
            most: MOST,
            waiting: false,
            held: false,
            gate: None,
        }
    }
}

impl Models {
    /// The model in the file at `path`. One that is being read is waited
    /// for by a `patient` caller; another gets nothing, and
    /// [`Self::take_waiting`] says so.
    pub(crate) fn get(&self, path: &Path, patient: bool) -> Option<Arc<Model>> {
        let job = {
            let mut state = locked(&self.state);
            match state.find(path, patient)? {
                Ok(Ok(model)) if !patient && !state.lets(&model) => {
                    state.waiting = true;
                    return None;
                }
                Ok(made) => return made.ok(),
                Err(job) if !patient => {
                    let _ = job;
                    state.waiting = true;
                    return None;
                }
                Err(job) => job,
            }
        };
        let made = job.wait();
        if let Some(kept) = locked(&self.state).kept.get_mut(path) {
            kept.held = Held::Made(made.clone());
        }
        made.ok()
    }

    /// Give no model to a caller that does not wait, as if each were still
    /// being read, until this is called with `false`.
    pub(crate) fn hold(&self, held: bool) {
        locked(&self.state).held = held;
    }

    /// Give a caller that does not wait only the models `gate` lets by, the
    /// others as if they were still being read.
    pub(crate) fn set_gate(&self, gate: Option<ModelGate>) {
        locked(&self.state).gate = gate;
    }

    /// Whether a model was asked for and was not here yet, since the last
    /// call.
    pub(crate) fn take_waiting(&self) -> bool {
        std::mem::take(&mut locked(&self.state).waiting)
    }

    /// Starts reading the models `draft`, in the project folder `root`,
    /// draws between `from` and `until`, its compounds' too, and those that
    /// are read are shown to the gate, so that the GPU has them in time.
    ///
    /// The frames may be drawn from elsewhere, as while a movie stands for
    /// this stretch, so with none drawn from here since the last call this
    /// one counts as a frame: those read ahead longest ago go.
    pub(crate) fn preroll(&self, root: Option<&Path>, draft: &Draft, from: Micros, until: Micros) {
        if !has_model(draft) {
            return;
        }
        let undrawn = {
            let state = locked(&self.state);
            state.ahead == Some(state.frame)
        };
        if undrawn {
            self.next_frame();
        }
        let range = TimeRange::new(from.0, until.0.saturating_sub(from.0).max(1));
        for clip in crate::nested::drawn_soon(draft, &range) {
            let path = crate::model3d::model_video(clip.draft, clip.segment)
                .and_then(|video| crate::media::stored_file(root, &video.path));
            if let Some(path) = path {
                let mut state = locked(&self.state);
                if let Some(Ok(Ok(model))) = state.find(&path, false) {
                    state.lets(&model);
                }
            }
        }
        let mut state = locked(&self.state);
        state.ahead = Some(state.frame);
    }

    /// `draft`, in the project folder `root`, has changed: the models it no
    /// longer uses are let go, and the files of the rest looked at again.
    pub(crate) fn next_revision(&self, root: Option<&Path>, draft: &Draft) {
        let mut state = locked(&self.state);
        state.revision = state.revision.wrapping_add(1);
        if !state.kept.is_empty() {
            let mut used = HashSet::new();
            paths(draft, root, &mut used);
            state.kept.retain(|path, _| used.contains(path));
        }
    }

    /// A frame is about to be drawn: while the models take more than they
    /// may, those asked for longest ago go. What the last frame drew stays,
    /// as this one most likely draws it too, and so does what was read ahead
    /// of time since.
    pub(crate) fn next_frame(&self) {
        let mut state = locked(&self.state);
        let last = state.frame;
        state.frame = last.wrapping_add(1);
        let gone = state.over(last);
        // Letting go of a large model takes a while: not under the lock.
        drop(state);
        drop(gone);
    }

    /// Let the models take `most` bytes together in place of [`MOST`].
    #[cfg(test)]
    pub(crate) fn hold_at_most(&self, most: usize) {
        locked(&self.state).most = most;
    }

    /// The files of the models it holds.
    #[cfg(test)]
    pub(crate) fn holding(&self) -> HashSet<PathBuf> {
        let state = locked(&self.state);
        let held = state.kept.iter().filter(|(_, kept)| kept.bytes() > 0);
        held.map(|(path, _)| path.clone()).collect()
    }

    pub(crate) fn clear(&self) {
        locked(&self.state).kept.clear();
    }
}

impl State {
    /// Whether a caller that does not wait may have `model` now.
    fn lets(&self, model: &Arc<Model>) -> bool {
        !self.held && self.gate.as_ref().is_none_or(|gate| gate(model))
    }

    /// Takes the models asked for longest ago until the rest take what they
    /// may, and none asked for since frame `last` began.
    fn over(&mut self, last: u64) -> Vec<Kept> {
        let mut gone = Vec::new();
        if self.kept.len() < 2 {
            return gone;
        }
        let mut held: Vec<(u64, usize, PathBuf)> = self
            .kept
            .iter()
            .map(|(path, kept)| (kept.used, kept.bytes(), path.clone()))
            .filter(|(_, bytes, _)| *bytes > 0)
            .collect();
        let mut total = held
            .iter()
            .fold(0_usize, |sum, (_, bytes, _)| sum.saturating_add(*bytes));
        if total <= self.most {
            return gone;
        }
        held.sort_unstable();
        for (used, bytes, path) in held {
            if total <= self.most || used >= last {
                break;
            }
            total = total.saturating_sub(bytes);
            gone.extend(self.kept.remove(&path));
        }
        gone
    }

    /// What the file at `path` gave, or who is reading it. `None` when
    /// there is no such file, which is looked for again each time.
    fn find(&mut self, path: &Path, wait: bool) -> Option<Result<Made, Arc<Job>>> {
        let frame = self.frame;
        if let Some(kept) = self.kept.get_mut(path) {
            kept.used = frame;
            // One that did not read may be put right with no edit made. An
            // export keeps to what it found, as it does for a model.
            let settled = wait || !kept.failed();
            let same = settled && kept.checked == self.revision || {
                kept.checked = self.revision;
                Stamp::of(path) == Some(kept.stamp)
            };
            if same {
                if let Held::Reading(job) = &kept.held
                    && let Some(made) = job.made()
                {
                    kept.held = Held::Made(made);
                }
                return Some(match &kept.held {
                    Held::Made(made) => Ok(made.clone()),
                    Held::Reading(job) => Err(Arc::clone(job)),
                });
            }
            self.kept.remove(path);
        }
        let stamp = Stamp::of(path)?;
        let (held, found) = match ask(path, stamp, wait) {
            Asked::Made(made) => (Held::Made(made.clone()), Ok(made)),
            Asked::Reading(job) => (Held::Reading(Arc::clone(&job)), Err(job)),
        };
        self.kept.insert(
            path.to_path_buf(),
            Kept {
                held,
                stamp,
                checked: self.revision,
                used: frame,
            },
        );
        Some(found)
    }
}

/// Whether `draft` or a compound in it has a 3D model.
#[must_use]
pub fn has_model(draft: &Draft) -> bool {
    draft.materials.videos.iter().any(|video| video.is_model())
        || draft
            .materials
            .drafts
            .iter()
            .any(|material| material.draft.as_deref().is_some_and(has_model))
}

/// The files of the 3D models `draft` and the compounds in it name.
fn paths(draft: &Draft, root: Option<&Path>, used: &mut HashSet<PathBuf>) {
    let own = draft
        .materials
        .videos
        .iter()
        .filter(|video| video.is_model());
    used.extend(own.filter_map(|video| crate::media::stored_file(root, &video.path)));
    for material in &draft.materials.drafts {
        if let Some(child) = material.draft.as_deref() {
            paths(child, root, used);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests;
