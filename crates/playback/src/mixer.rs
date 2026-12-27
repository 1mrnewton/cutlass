//! Mix preview audio on its own thread.
//!
//! The mixer keeps the live stream [`LEAD`] frames ahead of the device in
//! 20 ms windows, so the window's thread never mixes. It owns its own file
//! readers and a copy of the draft it plays. A new play or a stop clears the
//! stream and starts a new generation under the same lock the mixer appends
//! under, so a window mixed for an old position never reaches the device.
//! A draft edited while it plays clears nothing: the windows still to be
//! mixed are mixed from the new one ([`Mixer::follow`]), so the edit is
//! heard once the device has played what is streamed, with no gap.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Duration;

use cutlass_eval::{Heard, ReaderFactory};
use cutlass_model::{Draft, Micros};

use crate::apple::{AudioOutput, AudioSink, FRAME_BYTES, RATE};
use crate::master::{Mastered, PlayMastering};
use crate::preview::{PreviewMix, window_bytes};
use crate::same_sound::same_sound;
use crate::transport::Program;

/// Frames kept streamed ahead of the device: about 128 ms.
pub const LEAD: usize = 6_144;
/// One mixed window: 20 ms, a whole number of microseconds, so windows meet
/// exactly.
pub const WINDOW: u32 = RATE / 50;
/// Window peaks kept for the meter: well past [`LEAD`], so the window the
/// device plays is always among them.
const PEAKS_KEPT: usize = 32;
/// How often a full stream is checked for room.
const POLL: Duration = Duration::from_millis(5);

/// What the mixer plays: a draft from one time to the end of its cut,
/// mastered as `mastering` says.
#[derive(Clone, Debug)]
pub struct MixJob {
    pub draft: Draft,
    pub revision: u64,
    pub root: Option<PathBuf>,
    pub start: Micros,
    pub end: Micros,
    pub mastering: PlayMastering,
}

impl MixJob {
    /// The timeline time `frames` after the start.
    #[must_use]
    pub fn time_at(&self, frames: u64) -> Micros {
        let micros = i128::from(frames) * 1_000_000 / i128::from(RATE);
        Micros(
            self.start
                .0
                .saturating_add(i64::try_from(micros).unwrap_or(i64::MAX)),
        )
    }
}

/// The preview's mixing thread.
pub struct Mixer {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
}

struct Shared {
    state: Mutex<State>,
    wake: Condvar,
    sink: AudioSink,
}

#[derive(Default)]
struct State {
    job: Option<Arc<MixJob>>,
    /// `job` with the draft [`Mixer::adopt`] last took for it, which sounds
    /// the same: later edits are compared with this one.
    taken: Option<Arc<MixJob>>,
    /// The latest draft revision `job` sounds like. The job keeps the one
    /// it was made from when the edits since cannot be heard.
    revision: Option<u64>,
    /// All of `job` is mixed: nothing is left to mix another way.
    ended: bool,
    /// Frames streamed for `job`.
    mixed: u64,
    /// Each recent window's first frame and its left and right peaks.
    peaks: VecDeque<(u64, [f32; 2])>,
    /// Changes on every play and stop. A window mixed for another
    /// generation is dropped.
    generation: u64,
    stop: bool,
}

impl Mixer {
    /// A mixer streaming into `output`, or `None` when the host has no
    /// device stream.
    #[must_use]
    pub fn start(output: &AudioOutput, readers: ReaderFactory) -> Option<Self> {
        let sink = output.sink()?;
        let shared = Arc::new(Shared {
            state: Mutex::new(State::default()),
            wake: Condvar::new(),
            sink,
        });
        let worker_shared = Arc::clone(&shared);
        let worker = std::thread::Builder::new()
            .name("cutlass-mixer".to_owned())
            .spawn(move || run(&worker_shared, &readers))
            .ok()?;
        Some(Self {
            shared,
            worker: Some(worker),
        })
    }

    /// Drop what is streamed and play `job` from its start.
    pub fn play(&self, job: MixJob) {
        let mut state = lock(&self.shared.state);
        self.shared.sink.clear();
        state.start(Some(job));
        self.shared.wake.notify_all();
    }

    /// Take `draft` at `revision` for what is playing in place of the draft
    /// taken at `from`: the mix goes on as it was. For an edit that cannot be
    /// heard and that [`Self::follow`] would not know for one. `false`,
    /// changing nothing, when `from` is not what plays.
    #[must_use]
    pub fn adopt(&self, from: u64, draft: &Draft, revision: u64) -> bool {
        lock(&self.shared.state).adopt(from, draft, revision)
    }

    /// What is playing, if anything is: the draft as it was last taken on.
    #[must_use]
    pub fn job(&self) -> Option<Arc<MixJob>> {
        lock(&self.shared.state).known().cloned()
    }

    /// Go on with the job playing as `program` has it now, its cut ending
    /// at `end`: what is streamed stays, and the windows after it are mixed
    /// from the program's draft. A revision that sounds the same changes
    /// nothing. `false` when there is no job, or none of it is left to mix
    /// and the edit can be heard: [`Self::play`] it anew.
    #[must_use]
    pub fn follow(&self, program: &Program<'_>, end: Micros) -> bool {
        let (job, revision) = {
            let state = lock(&self.shared.state);
            (state.known().cloned(), state.revision)
        };
        let Some(job) = job else {
            return false;
        };
        if revision == Some(program.revision) && job.mastering == program.mastering() {
            return true;
        }
        // Compared and copied with the lock let go, so the mixer never waits.
        let next = changed(&job, program, end);
        lock(&self.shared.state).follow(program.revision, next)
    }

    /// Drop what is streamed and mix nothing.
    pub fn stop(&self) {
        let mut state = lock(&self.shared.state);
        self.shared.sink.clear();
        state.start(None);
    }

    /// All of the playing job is mixed.
    #[must_use]
    pub fn ended(&self) -> bool {
        lock(&self.shared.state).ended
    }

    /// Frames streamed for the playing job.
    #[must_use]
    pub fn mixed(&self) -> u64 {
        lock(&self.shared.state).mixed
    }

    /// The left and right peaks of the window holding stream frame `frame`,
    /// or `None` when it is not mixed or long gone.
    #[must_use]
    pub fn peak_at(&self, frame: u64) -> Option<[f32; 2]> {
        lock(&self.shared.state)
            .peaks
            .iter()
            .find(|(first, _)| (*first..first.saturating_add(u64::from(WINDOW))).contains(&frame))
            .map(|(_, peak)| *peak)
    }

    /// The draft revision being played, if any.
    #[must_use]
    pub fn revision(&self) -> Option<u64> {
        lock(&self.shared.state).revision
    }
}

impl State {
    /// A new generation, with `job` or nothing to mix.
    fn start(&mut self, job: Option<MixJob>) {
        self.revision = job.as_ref().map(|job| job.revision);
        self.job = job.map(Arc::new);
        self.taken = None;
        self.ended = false;
        self.mixed = 0;
        self.peaks.clear();
        self.generation = self.generation.wrapping_add(1);
    }

    /// A step of `job` is mixed, its last when `done`. A job that took its
    /// place meanwhile has nothing mixed past the old one's end: it is let
    /// go, so the next [`Mixer::follow`] asks for a new stream.
    fn stepped(&mut self, job: &Arc<MixJob>, done: bool) {
        self.ended = done;
        if done && !self.job.as_ref().is_some_and(|now| Arc::ptr_eq(now, job)) {
            self.job = None;
            self.taken = None;
            self.revision = None;
        }
    }

    /// The job with the draft it was last taken to play.
    fn known(&self) -> Option<&Arc<MixJob>> {
        self.taken.as_ref().or(self.job.as_ref())
    }

    /// See [`Mixer::adopt`].
    fn adopt(&mut self, from: u64, draft: &Draft, revision: u64) -> bool {
        let Some(known) = self.known().filter(|job| job.revision == from) else {
            return false;
        };
        self.taken = Some(Arc::new(MixJob {
            draft: draft.clone(),
            revision,
            root: known.root.clone(),
            start: known.start,
            end: known.end,
            mastering: known.mastering,
        }));
        self.revision = Some(revision);
        true
    }

    /// See [`Mixer::follow`]: `next` is the job that goes on, or `None`
    /// when `revision` sounds like the one playing.
    fn follow(&mut self, revision: u64, next: Option<MixJob>) -> bool {
        if let Some(next) = next {
            if self.ended {
                return false;
            }
            self.job = Some(Arc::new(next));
            self.taken = None;
        }
        self.revision = Some(revision);
        true
    }
}

/// `job` as `program` has it now, its cut ending at `end`, or `None` when
/// it would sound the same.
fn changed(job: &MixJob, program: &Program<'_>, end: Micros) -> Option<MixJob> {
    let mastering = program.mastering();
    if job.end == end
        && job.mastering == mastering
        && job.root.as_deref() == program.root
        && same_sound(&job.draft, program.draft)
    {
        return None;
    }
    Some(MixJob {
        draft: program.draft.clone(),
        revision: program.revision,
        root: program.root.map(std::path::Path::to_path_buf),
        start: job.start,
        end,
        mastering,
    })
}

/// One job's stream as the mixer makes it: 20 ms windows mixed in order
/// from the job's start and mastered as one stream, the limiter's lag
/// let out at the end of the cut.
struct PlayStream {
    mastered: Mastered,
    /// How `mastered` masters.
    mastering: PlayMastering,
    /// Frames of the mix taken so far.
    fed: u64,
    /// The limiter's last frames are let out.
    flushed: bool,
}

/// What one step of a [`PlayStream`] made: the mix's first frame and its
/// peaks as summed, when a window was mixed, and the mastered bytes ready.
struct Step {
    mixed: Option<(u64, [f32; 2])>,
    bytes: Vec<u8>,
}

impl PlayStream {
    fn new(job: &MixJob) -> Self {
        Self {
            mastered: Mastered::new(job.mastering),
            mastering: job.mastering,
            fed: 0,
            flushed: false,
        }
    }

    /// Everything of the job is mixed and let out.
    fn done(&self) -> bool {
        self.flushed
    }

    /// The next step of `job`, which may have changed since the last one:
    /// the stream goes on from the frame it reached.
    fn step(&mut self, job: &MixJob, readers: &ReaderFactory, heard: &mut Heard) -> Step {
        let mut bytes = Vec::new();
        if self.mastering != job.mastering {
            // What the last limiter holds comes first, so no frame is lost.
            bytes = self.mastered.finish();
            self.mastered = Mastered::new(job.mastering);
            self.mastering = job.mastering;
        }
        let at = job.time_at(self.fed);
        if at.0 >= job.end.0 {
            self.flushed = true;
            bytes.extend(self.mastered.finish());
            crate::preview::clip_to_full_scale(&mut bytes);
            return Step { mixed: None, bytes };
        }
        let mixed = window_bytes(
            PreviewMix {
                draft: &job.draft,
                revision: job.revision,
                time: at,
                frames: WINDOW,
                readers,
                heard,
                root: job.root.as_deref(),
                mastering: PlayMastering::NONE,
            },
            WINDOW,
        );
        // The meter reads the mix as summed; the device gets it mastered.
        let peak = crate::meter::window_peak(&mixed);
        bytes.extend(self.mastered.run(&mixed));
        crate::preview::clip_to_full_scale(&mut bytes);
        let first = self.fed;
        self.fed = self.fed.saturating_add(u64::from(WINDOW));
        Step {
            mixed: Some((first, peak)),
            bytes,
        }
    }
}

/// The first `frames` stereo frames the mixer streams for `job`, as
/// interleaved `f32`: what a device playing from the job's start hears.
#[must_use]
pub fn mastered_mix(job: &MixJob, readers: &ReaderFactory, frames: usize) -> Vec<f32> {
    let mut heard = Heard::new();
    let mut stream = PlayStream::new(job);
    let mut bytes = Vec::new();
    while bytes.len() < frames * FRAME_BYTES && !stream.done() {
        bytes.extend(stream.step(job, readers, &mut heard).bytes);
    }
    bytes.truncate(frames * FRAME_BYTES);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

impl Drop for Mixer {
    fn drop(&mut self) {
        {
            let mut state = lock(&self.shared.state);
            state.stop = true;
            state.job = None;
            self.shared.sink.clear();
        }
        self.shared.wake.notify_all();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn lock(state: &Mutex<State>) -> MutexGuard<'_, State> {
    state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn run(shared: &Shared, readers: &ReaderFactory) {
    let mut heard = Heard::new();
    // The stream of the generation playing.
    let mut stream: Option<(u64, PlayStream)> = None;
    let mut state = lock(&shared.state);
    loop {
        if state.stop {
            return;
        }
        let Some(job) = state.job.clone() else {
            state = shared
                .wake
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            continue;
        };
        let generation = state.generation;
        if stream
            .as_ref()
            .is_none_or(|(playing, _)| *playing != generation)
        {
            stream = Some((generation, PlayStream::new(&job)));
        }
        let Some((_, play)) = stream.as_mut() else {
            continue;
        };
        if play.done() || shared.sink.buffered() >= LEAD {
            state = shared
                .wake
                .wait_timeout(state, POLL)
                .map(|(state, _)| state)
                .unwrap_or_else(|poison| poison.into_inner().0);
            continue;
        }
        drop(state);
        let step = play.step(&job, readers, &mut heard);
        state = lock(&shared.state);
        if state.generation == generation {
            if let Some(mixed) = step.mixed {
                if state.peaks.len() >= PEAKS_KEPT {
                    state.peaks.pop_front();
                }
                state.peaks.push_back(mixed);
            }
            state.stepped(&job, play.done());
            shared.sink.append(&step.bytes);
            let frames = u64::try_from(step.bytes.len() / FRAME_BYTES).unwrap_or(0);
            state.mixed = state.mixed.saturating_add(frames);
        }
    }
}

#[cfg(test)]
mod tests;
