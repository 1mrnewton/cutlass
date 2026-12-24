//! Decode a clip on its own thread, ahead of the time being asked for.
//!
//! The worker owns a second [`Media`] on the same file. A caller posts the
//! source time it needs and waits for the picture that covers it. Between
//! requests the worker decodes forward from the last picture, so a caller
//! moving forward one frame at a time finds the next picture already there.
//! A jump decodes from the keyframe before it, on the worker.
//!
//! The worker keeps at most `ahead` pictures past the asked time and
//! [`BEHIND`] before it. It stops reading ahead at the end of the stream.
//!
//! Moving backward, a long-GOP file can only be decoded forward from a
//! keyframe. So while the asked time moves back the worker keeps every
//! picture it decodes behind it, up to its share of [`BEHIND_BYTES`], and
//! once it has answered it fills in the pictures before those, a keyframe
//! run at a time, so stepping back finds them already decoded. Once no
//! other time has been asked for [`REST`], all but [`BEHIND`] of them go.
//!
//! A time that failed to decode is that read's error. A caller that does
//! not wait gets it until [`RETRY_AFTER`] has passed, then the time is
//! decoded again, so one failed read does not blank a clip for good.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use cutlass_model::{Micros, TimeRange};

use crate::error::EngineError;
use crate::reader::{HeldFrame, Media, Steer};

/// Pictures kept before the asked time, for a short step back.
pub const BEHIND: usize = 2;
/// The memory kept in pictures before the asked time while it moves back,
/// shared equally by every clip moving back at once, so a stack of reversed
/// clips holds no more than one does. A device with little memory keeps
/// less: see [`size_behind_for`].
pub const BEHIND_BYTES: usize = 384 << 20;
/// The least [`size_behind_for`] sets: twenty 1080p pictures.
const BEHIND_LEAST: usize = 64 << 20;
/// What clips opened from now on keep in place of [`BEHIND_BYTES`].
static BEHIND_BUDGET: AtomicUsize = AtomicUsize::new(BEHIND_BYTES);
/// How long the asked time stands still before the pictures kept for moving
/// back are let go. A step back after that decodes from the keyframe again.
const REST: Duration = Duration::from_secs(2);
/// How long a caller that does not wait is given a failed time's error
/// before the time is decoded again.
const RETRY_AFTER: Duration = Duration::from_millis(500);
/// Clips moving back now, which share [`BEHIND_BYTES`].
static MOVING_BACK: AtomicUsize = AtomicUsize::new(0);
/// Pictures this close are one run with no picture missing between them.
const TOUCHING: i64 = 1_000;
/// How often a waiting caller checks that the worker is still running.
const CHECK: Duration = Duration::from_millis(100);
/// How often a decode that follows a drag stores a picture on its way, so a
/// caller that does not wait sees it move.
const PUBLISH: Duration = Duration::from_millis(50);

/// Keep pictures for moving back in a twentieth of this device's `memory`
/// (in bytes), never more than [`BEHIND_BYTES`]. A clip already open keeps
/// the size it started with.
///
/// A phone sets this once: the whole of [`BEHIND_BYTES`] is a large part of
/// what Android lets an app hold on a phone of 3 or 4 GB.
pub fn size_behind_for(memory: u64) {
    BEHIND_BUDGET.store(behind_for(memory), Ordering::Relaxed);
}

fn behind_for(memory: u64) -> usize {
    usize::try_from(memory / 20)
        .unwrap_or(BEHIND_BYTES)
        .clamp(BEHIND_LEAST, BEHIND_BYTES)
}

/// One clip's decode thread and the pictures it has ready.
pub(crate) struct ReadAhead {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
}

struct Shared {
    state: Mutex<State>,
    wake: Condvar,
}

struct State {
    /// The newest time a caller is waiting on, in source time.
    want: Option<Micros>,
    /// Decoded pictures in display order.
    frames: VecDeque<HeldFrame>,
    /// The picture the worker chose for `want`, by start, once decoded.
    /// A time before the first picture or past the last one is answered by a
    /// picture that does not cover it.
    answer: Option<(Micros, Micros)>,
    /// Why the last asked time has no picture, and when it failed.
    failed: Option<(Micros, EngineError, Instant)>,
    /// The time the worker last answered with no picture that covers it, and
    /// what it said: an error, or the nearest picture there is. A caller
    /// that asks for a later time on every call never asks for that one
    /// again, so this is how it learns that waiting is no use. It stands
    /// until a time is answered with its own picture.
    amiss: Option<(Micros, Result<HeldFrame, EngineError>)>,
    /// Decoding forward reached the last picture.
    ended: bool,
    /// The asked time last moved earlier.
    backward: bool,
    /// The count of clips moving back that this one is in while `backward`.
    moving_back: &'static AtomicUsize,
    counted: bool,
    /// What every clip moving back may keep behind, together.
    behind_bytes: usize,
    /// Moving back stopped for [`REST`] and the pictures kept for it went.
    /// The next asked time starts it again.
    resting: bool,
    /// A fill behind this picture start found nothing earlier: the start of
    /// the stream, or a run that would not decode.
    floor: Option<Micros>,
    /// The picture last handed to a caller, shown while a jump decodes.
    shown: Option<HeldFrame>,
    /// The decode under way follows an asked time that moved, as under a
    /// drag, so pictures on its way may be shown.
    following: bool,
    stop: bool,
}

impl ReadAhead {
    /// Start a worker over `media`. `ahead` is at least one.
    pub(crate) fn start(media: Media, cover: TimeRange, ahead: usize) -> Result<Self, EngineError> {
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                want: None,
                frames: VecDeque::new(),
                answer: None,
                failed: None,
                amiss: None,
                ended: false,
                backward: false,
                moving_back: &MOVING_BACK,
                counted: false,
                behind_bytes: BEHIND_BUDGET.load(Ordering::Relaxed),
                resting: false,
                floor: None,
                shown: None,
                following: false,
                stop: false,
            }),
            wake: Condvar::new(),
        });
        let worker_shared = Arc::clone(&shared);
        let ahead = ahead.max(1);
        let worker = std::thread::Builder::new()
            .name("cutlass-read-ahead".to_owned())
            .spawn(move || run(&worker_shared, media, &cover, ahead))
            .map_err(|_| EngineError::NotReady)?;
        Ok(Self {
            shared,
            worker: Some(worker),
        })
    }

    /// The picture that covers `source` if it is decoded, without waiting.
    /// A miss asks the worker for it. A time the worker could not decode is
    /// its error.
    pub(crate) fn try_picture(&self, source: Micros) -> Result<Option<HeldFrame>, EngineError> {
        let mut state = lock(&self.shared.state);
        if let Some(held) = find(&state, source) {
            let held = held.clone();
            if state.want != Some(source) {
                aim(&mut state, source);
                self.shared.wake.notify_all();
            }
            state.shown = Some(held.clone());
            return Ok(Some(held));
        }
        if let Some((at, error, when)) = &state.failed
            && *at == source
        {
            if when.elapsed() < RETRY_AFTER {
                return Err(error.clone());
            }
            state.failed = None;
            state.answer = None;
            self.shared.wake.notify_all();
            return Ok(None);
        }
        if state.want != Some(source) {
            aim(&mut state, source);
            state.answer = None;
            state.failed = None;
            self.shared.wake.notify_all();
        }
        Ok(None)
    }

    /// A picture for a caller that shows something while the asked one
    /// decodes. A jump keeps the picture last handed out, so the pictures
    /// the decode passes on its way are not shown. A decode following a drag
    /// shows the stored picture nearest `source`, so the drag sees it move.
    pub(crate) fn nearest(&self, source: Micros) -> Option<HeldFrame> {
        let state = lock(&self.shared.state);
        if !state.following
            && let Some(shown) = &state.shown
        {
            return Some(shown.clone());
        }
        state
            .frames
            .iter()
            .min_by_key(|held| held.start.0.abs_diff(source.0))
            .cloned()
    }

    /// The decoded picture nearest `source` that the clip has played since
    /// it came on at `entry`: none from before it did. It is the one held
    /// from here on.
    ///
    /// `None` is one still to come. When the worker has already tried a time
    /// since `entry` and has no picture of it, what a caller that waits is
    /// given there stands: the nearest picture, or the error. A worker that
    /// has stopped decodes none, which is an error too.
    pub(crate) fn since(
        &self,
        entry: Micros,
        source: Micros,
    ) -> Result<Option<HeldFrame>, EngineError> {
        let mut state = lock(&self.shared.state);
        let (from, to) = (entry.0.min(source.0), entry.0.max(source.0));
        let held = state
            .frames
            .iter()
            .filter(|held| held.end.0 > from && held.start.0 <= to)
            .min_by_key(|held| held.start.0.abs_diff(source.0))
            .cloned();
        let held = match (held, &state.amiss) {
            (None, Some((at, said))) if (from..=to).contains(&at.0) => Some(said.clone()?),
            (held, _) => held,
        };
        if held.is_some() {
            state.shown.clone_from(&held);
        } else if self.worker.as_ref().is_none_or(JoinHandle::is_finished) {
            return Err(EngineError::NotReady);
        }
        Ok(held)
    }

    /// Drop every decoded picture and decode no more until asked again. The
    /// file and its thread stay.
    pub(crate) fn rest(&self) {
        let mut state = lock(&self.shared.state);
        state.want = None;
        state.frames.clear();
        state.answer = None;
        state.failed = None;
        state.amiss = None;
        state.shown = None;
        state.backward = false;
        count_backward(&mut state);
    }

    /// Ask for the picture that covers `source` without waiting for it, so
    /// it is decoded by the time [`Self::picture`] asks.
    pub(crate) fn prefetch(&self, source: Micros) {
        let mut state = lock(&self.shared.state);
        if state.want == Some(source) || find(&state, source).is_some() {
            return;
        }
        aim(&mut state, source);
        state.answer = None;
        state.failed = None;
        self.shared.wake.notify_all();
    }

    /// The picture that covers `source`, waiting for the worker when it is
    /// not decoded yet. The wait ends when the worker answers, fails, or has
    /// stopped, never after a fixed time, so a busy machine slows the read
    /// instead of returning no picture.
    pub(crate) fn picture(&self, source: Micros) -> Result<HeldFrame, EngineError> {
        let mut state = lock(&self.shared.state);
        if let Some(held) = find(&state, source) {
            let held = held.clone();
            if state.want != Some(source) {
                aim(&mut state, source);
                self.shared.wake.notify_all();
            }
            state.shown = Some(held.clone());
            return Ok(held);
        }
        aim(&mut state, source);
        state.answer = None;
        state.failed = None;
        self.shared.wake.notify_all();
        loop {
            (state, _) = self
                .shared
                .wake
                .wait_timeout_while(state, CHECK, |state| {
                    find(state, source).is_none()
                        && state.failed.as_ref().is_none_or(|(at, ..)| *at != source)
                })
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(held) = find(&state, source) {
                let held = held.clone();
                state.shown = Some(held.clone());
                return Ok(held);
            }
            if state.failed.as_ref().is_some_and(|(at, ..)| *at == source) {
                break;
            }
            if self.worker.as_ref().is_none_or(JoinHandle::is_finished) {
                return Err(EngineError::NotReady);
            }
        }
        match state.failed.take() {
            Some((_, error, _)) => Err(error),
            None => Err(EngineError::NotReady),
        }
    }
}

#[cfg(test)]
impl ReadAhead {
    /// How many decoded pictures are held now.
    pub(crate) fn held(&self) -> usize {
        lock(&self.shared.state).frames.len()
    }
}

impl Drop for ReadAhead {
    fn drop(&mut self) {
        let mut state = lock(&self.shared.state);
        state.stop = true;
        state.backward = false;
        state.resting = false;
        count_backward(&mut state);
        drop(state);
        self.shared.wake.notify_all();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// Ask for `source`, noting whether the asked time moved back.
fn aim(state: &mut State, source: Micros) {
    if let Some(want) = state.want
        && want != source
    {
        state.backward = source.0 < want.0;
        state.resting = false;
    }
    state.want = Some(source);
    count_backward(state);
}

/// Keep the count of clips moving back in step with `state`. One at rest
/// leaves its share to the others.
fn count_backward(state: &mut State) {
    let moving = state.backward && !state.resting;
    if moving != state.counted {
        if moving {
            state.moving_back.fetch_add(1, Ordering::Relaxed);
        } else {
            state.moving_back.fetch_sub(1, Ordering::Relaxed);
        }
        state.counted = moving;
    }
}

/// Let go of the pictures kept for moving back, all but [`BEHIND`] of them:
/// nothing has moved for [`REST`]. They came to hundreds of megabytes, held
/// for as long as the playhead stood there.
fn rest(state: &mut State) {
    state.resting = true;
    // A run cut short here is filled again when the asked time moves.
    state.floor = None;
    count_backward(state);
    trim_behind(state, 0);
}

/// This clip's share of the memory for moving back while it does.
fn behind_budget(state: &State) -> usize {
    state.behind_bytes / state.moving_back.load(Ordering::Relaxed).max(1)
}

fn lock(state: &Mutex<State>) -> MutexGuard<'_, State> {
    state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The stored picture for `source`: one that covers it, or the answer the
/// worker gave for exactly this time.
fn find(state: &State, source: Micros) -> Option<&HeldFrame> {
    if let Some(held) = state
        .frames
        .iter()
        .find(|held| held.start.0 <= source.0 && source.0 < held.end.0)
    {
        return Some(held);
    }
    let (want, start) = state.answer?;
    if want != source {
        return None;
    }
    state.frames.iter().find(|held| held.start == start)
}

/// What the worker decodes next.
enum Job {
    /// A caller waits on this time.
    Answer(Micros),
    /// Read ahead from the end of the last picture.
    Ahead(Micros),
    /// Moving back, decode the pictures before this picture start.
    Behind(Micros),
}

fn next_job(state: &State, ahead: usize) -> Option<Job> {
    let want = state.want?;
    if find(state, want).is_none() {
        if state.failed.as_ref().is_some_and(|(at, ..)| *at == want) {
            return None;
        }
        return Some(Job::Answer(want));
    }
    if state.backward {
        return if state.resting {
            None
        } else {
            behind_job(state, want)
        };
    }
    if state.ended {
        return None;
    }
    let past = state
        .frames
        .iter()
        .filter(|held| held.start.0 > want.0)
        .count();
    if past >= ahead {
        return None;
    }
    state.frames.back().map(|last| Job::Ahead(last.end))
}

/// Fill in before the run of pictures that ends at `want`, once it holds
/// less than three quarters of this clip's [`behind_budget`].
/// Waiting for the run to run low keeps each step back from decoding a
/// keyframe run for one picture.
fn behind_job(state: &State, want: Micros) -> Option<Job> {
    let found = find(state, want)?.start;
    let mut index = state.frames.iter().position(|held| held.start == found)?;
    let mut bytes = 0;
    while index > 0 {
        let (earlier, later) = (&state.frames[index - 1], &state.frames[index]);
        if earlier.end.0.saturating_add(TOUCHING) < later.start.0 {
            break;
        }
        bytes += earlier.frame.byte_size();
        index -= 1;
    }
    let edge = state.frames[index].start;
    if bytes >= behind_budget(state) / 4 * 3 || state.floor == Some(edge) {
        return None;
    }
    Some(Job::Behind(edge))
}

fn run(shared: &Shared, mut media: Media, cover: &TimeRange, ahead: usize) {
    let mut state = lock(&shared.state);
    loop {
        if state.stop {
            return;
        }
        let Some(job) = next_job(&state, ahead) else {
            if state.backward && !state.resting {
                let asked = state.want;
                let (woken, slept) = shared
                    .wake
                    .wait_timeout(state, REST)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                state = woken;
                if slept.timed_out() && !state.stop && state.backward && state.want == asked {
                    rest(&mut state);
                }
                continue;
            }
            state = shared
                .wake
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            continue;
        };
        drop(state);
        let (mut time, answering) = match job {
            Job::Answer(time) => (time, true),
            Job::Ahead(time) => (time, false),
            Job::Behind(edge) => {
                let filled = fill(shared, &mut media, cover, ahead, edge);
                state = lock(&shared.state);
                let interrupted = matches!(filled, Err(EngineError::Interrupted));
                match filled {
                    Ok(held) => store(&mut state, held, ahead),
                    Err(EngineError::Interrupted) => {}
                    Err(_) => state.floor = Some(edge),
                }
                if !interrupted && !state.frames.iter().any(|held| held.start.0 < edge.0) {
                    state.floor = Some(edge);
                }
                shared.wake.notify_all();
                continue;
            }
        };
        let decoded = if answering {
            answer(shared, &mut media, cover, ahead, &mut time)
        } else {
            media.decode_at(time, cover)
        };
        state = lock(&shared.state);
        match decoded {
            Err(EngineError::Interrupted) => {}
            Ok(held) => {
                if answering {
                    state.answer = Some((time, held.start));
                    let covers = held.start.0 <= time.0 && time.0 < held.end.0;
                    state.amiss = (!covers).then(|| (time, Ok(held.clone())));
                    state.ended = false;
                } else if state
                    .frames
                    .back()
                    .is_some_and(|last| held.start.0 <= last.start.0)
                {
                    // Decoding forward returned the last picture again.
                    state.ended = true;
                }
                store(&mut state, held, ahead);
            }
            Err(error) => {
                if answering {
                    state.amiss = Some((time, Err(error.clone())));
                    state.failed = Some((time, error, Instant::now()));
                } else {
                    state.ended = true;
                }
            }
        }
        shared.wake.notify_all();
    }
}

/// Decode toward `target`, following the newest asked time while it is still
/// ahead, so dragging the playhead never waits on a time it has left.
///
/// A time behind the decode stops it; the next job seeks for it. Once the
/// asked time has moved during the decode, as it does under a drag, a
/// picture is stored every [`PUBLISH`], so the caller can show progress
/// toward the asked time instead of holding one picture. A single jump
/// stores nothing on the way: the caller keeps the picture it had until the
/// asked one is ready, instead of showing every picture between them.
fn answer(
    shared: &Shared,
    media: &mut Media,
    cover: &TimeRange,
    ahead: usize,
    target: &mut Micros,
) -> Result<HeldFrame, EngineError> {
    let mut published = Instant::now();
    let mut followed = false;
    lock(&shared.state).following = false;
    let start = *target;
    media.decode_steered(start, cover, &mut |held| {
        let mut state = lock(&shared.state);
        if state.stop {
            return Steer::Stop;
        }
        // Moving back, every picture on the way is one a later step wants.
        if state.backward || (followed && published.elapsed() >= PUBLISH) {
            published = Instant::now();
            store(&mut state, held.clone(), ahead);
            shared.wake.notify_all();
        }
        match state.want {
            Some(want) if want == *target => Steer::Go,
            Some(want) => {
                *target = want;
                followed = true;
                state.following = true;
                Steer::Retarget(want)
            }
            None => Steer::Go,
        }
    })
}

/// Decode the pictures before `edge`, from the keyframe before it, and
/// store each one. A turn forward, or an asked time this run will not reach,
/// stops it.
fn fill(
    shared: &Shared,
    media: &mut Media,
    cover: &TimeRange,
    ahead: usize,
    edge: Micros,
) -> Result<HeldFrame, EngineError> {
    media.decode_steered(Micros(edge.0.saturating_sub(1)), cover, &mut |held| {
        let mut state = lock(&shared.state);
        if state.stop || !state.backward {
            return Steer::Stop;
        }
        store(&mut state, held.clone(), ahead);
        shared.wake.notify_all();
        match state.want {
            Some(want)
                if find(&state, want).is_none() && !(held.start.0 <= want.0 && want.0 < edge.0) =>
            {
                Steer::Stop
            }
            _ => Steer::Go,
        }
    })
}

/// Insert `held` in display order and drop pictures outside the window
/// around the asked time. Moving back, the pictures nearest it are kept up to
/// this clip's [`behind_budget`]; otherwise [`BEHIND`] of them.
fn store(state: &mut State, held: HeldFrame, ahead: usize) {
    if !state.frames.iter().any(|stored| stored.start == held.start) {
        let at = state
            .frames
            .iter()
            .position(|stored| stored.start.0 > held.start.0)
            .unwrap_or(state.frames.len());
        state.frames.insert(at, held);
    }
    let Some(want) = state.want else {
        return;
    };
    let budget = if state.backward && !state.resting {
        behind_budget(state)
    } else {
        0
    };
    trim_behind(state, budget);
    let mut past = 0;
    state.frames.retain(|held| {
        if held.start.0 > want.0 {
            past += 1;
            past <= ahead
        } else {
            true
        }
    });
}

/// Drop the pictures furthest behind the asked time past `budget` bytes,
/// keeping [`BEHIND`] of them whatever they hold.
fn trim_behind(state: &mut State, budget: usize) {
    let Some(want) = state.want else {
        return;
    };
    let answer = state
        .answer
        .filter(|(at, _)| *at == want)
        .map(|(_, start)| start);
    let keep = |held: &HeldFrame| {
        answer == Some(held.start) || held.end.0 > want.0 || held.start.0 > want.0
    };
    let (mut behind, mut bytes) = (0, 0);
    for index in (0..state.frames.len()).rev() {
        if !keep(&state.frames[index]) {
            behind += 1;
            bytes += state.frames[index].frame.byte_size();
            if behind > BEHIND && bytes > budget {
                state.frames.remove(index);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BEHIND, BEHIND_BYTES, BEHIND_LEAST, Job, State, aim, behind_budget, behind_for, next_job,
        rest, store,
    };
    use crate::reader::{DecodedFrame, HeldFrame};
    use cutlass_model::Micros;
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicUsize;

    fn held(start: i64) -> HeldFrame {
        HeldFrame {
            start: Micros(start),
            end: Micros(start + 10),
            frame: DecodedFrame::Platform {
                width: 2,
                height: 2,
                token: 0,
            },
        }
    }

    /// A state with a count of clips moving back of its own, so tests that
    /// run at once do not share one.
    fn state(want: i64) -> State {
        state_counted(want, Box::leak(Box::new(AtomicUsize::new(0))))
    }

    fn state_counted(want: i64, moving_back: &'static AtomicUsize) -> State {
        State {
            want: Some(Micros(want)),
            frames: VecDeque::new(),
            answer: None,
            failed: None,
            amiss: None,
            ended: false,
            backward: false,
            moving_back,
            counted: false,
            behind_bytes: BEHIND_BYTES,
            resting: false,
            floor: None,
            shown: None,
            following: false,
            stop: false,
        }
    }

    #[test]
    fn the_window_keeps_a_few_behind_and_the_lookahead_past() {
        let mut state = state(50);
        for start in [70, 0, 10, 20, 30, 40, 50, 60, 80, 90, 100] {
            store(&mut state, held(start), 3);
        }
        let starts: Vec<i64> = state.frames.iter().map(|held| held.start.0).collect();
        assert_eq!(starts.len(), BEHIND + 1 + 3);
        assert_eq!(starts, [30, 40, 50, 60, 70, 80]);
    }

    fn sized(start: i64, bytes: usize) -> HeldFrame {
        HeldFrame {
            start: Micros(start),
            end: Micros(start + 10),
            frame: DecodedFrame::Coded {
                width: 1,
                height: 1,
                pixel: cutlass_decode::PixelFormat::Yuv420p,
                primaries: cutlass_decode::ColorPrimaries::Bt709,
                transfer: cutlass_decode::Transfer::Bt709,
                matrix: cutlass_decode::ColorMatrix::Unspecified,
                range: cutlass_decode::ColorRange::Unspecified,
                bytes: vec![0; bytes].into(),
            },
        }
    }

    #[test]
    fn moving_back_keeps_the_pictures_behind_up_to_the_memory_budget() {
        let mut state = state(50);
        aim(&mut state, Micros(40));
        assert!(state.backward);
        let each = BEHIND_BYTES / 3;
        for start in [0, 10, 20, 30, 40] {
            store(&mut state, sized(start, each), 3);
        }
        let starts: Vec<i64> = state.frames.iter().map(|held| held.start.0).collect();
        // The picture at 40 covers the asked time. Three behind it fill the
        // budget, so the oldest goes.
        assert_eq!(starts, [10, 20, 30, 40]);
        aim(&mut state, Micros(45));
        assert!(!state.backward);
        store(&mut state, sized(50, each), 3);
        let starts: Vec<i64> = state.frames.iter().map(|held| held.start.0).collect();
        assert_eq!(starts.len(), BEHIND + 2, "{starts:?}");
    }

    #[test]
    fn moving_back_fills_before_the_run_once_it_runs_low() {
        let mut state = state(50);
        aim(&mut state, Micros(40));
        let each = BEHIND_BYTES / 8;
        for start in [20, 30, 40] {
            store(&mut state, sized(start, each), 3);
        }
        assert!(matches!(next_job(&state, 3), Some(Job::Behind(Micros(20)))));
        // A fill that found nothing earlier is not tried again.
        state.floor = Some(Micros(20));
        assert!(next_job(&state, 3).is_none());
        // A full run waits.
        let mut state = state_at(40, true);
        for start in [0, 10, 20, 30, 40] {
            store(&mut state, sized(start, BEHIND_BYTES / 4), 3);
        }
        assert!(next_job(&state, 3).is_none());
        // Moving forward reads ahead instead.
        let mut state = state_at(40, false);
        store(&mut state, sized(40, 1), 3);
        assert!(matches!(next_job(&state, 3), Some(Job::Ahead(Micros(50)))));
    }

    fn state_at(want: i64, backward: bool) -> State {
        let mut state = state(want);
        state.backward = backward;
        state
    }

    #[test]
    fn clips_moving_back_at_once_share_the_memory_budget() {
        let count: &'static AtomicUsize = Box::leak(Box::new(AtomicUsize::new(0)));
        let mut first = state_counted(50, count);
        let mut second = state_counted(50, count);
        aim(&mut first, Micros(40));
        assert_eq!(behind_budget(&first), BEHIND_BYTES);
        aim(&mut second, Micros(40));
        assert_eq!(behind_budget(&first), BEHIND_BYTES / 2);
        // Each keeps half: three pictures of a third of the whole each are
        // more than its share, so only BEHIND of them stay behind.
        let each = BEHIND_BYTES / 3;
        for start in [0, 10, 20, 30, 40] {
            store(&mut first, sized(start, each), 3);
        }
        let starts: Vec<i64> = first.frames.iter().map(|held| held.start.0).collect();
        assert_eq!(starts, [20, 30, 40]);
        // Turning forward leaves the share to the other.
        aim(&mut second, Micros(45));
        assert_eq!(behind_budget(&first), BEHIND_BYTES);
        aim(&mut second, Micros(45));
        assert_eq!(count.load(std::sync::atomic::Ordering::Relaxed), 1);
    }

    #[test]
    fn the_memory_for_moving_back_follows_the_device() {
        const MIB: usize = 1 << 20;
        // Nothing known, or next to nothing: still a run of pictures.
        assert_eq!(behind_for(0), 64 * MIB);
        assert_eq!(behind_for(1 << 30), 64 * MIB);
        // A phone sold as 4 GB reports about 3.7.
        assert_eq!(behind_for(3_700 << 20) / MIB, 185);
        assert_eq!(behind_for(8 << 30), BEHIND_BYTES);
        assert_eq!(behind_for(u64::MAX), BEHIND_BYTES);
        // A clip keeps what its device allows.
        let mut state = state(50);
        state.behind_bytes = BEHIND_LEAST;
        aim(&mut state, Micros(40));
        for start in [0, 10, 20, 30, 40] {
            store(&mut state, sized(start, BEHIND_LEAST / 3), 3);
        }
        let starts: Vec<i64> = state.frames.iter().map(|held| held.start.0).collect();
        assert_eq!(starts, [10, 20, 30, 40]);
    }

    #[test]
    fn at_rest_the_pictures_kept_for_moving_back_go_and_a_step_starts_again() {
        let count: &'static AtomicUsize = Box::leak(Box::new(AtomicUsize::new(0)));
        let mut state = state_counted(50, count);
        aim(&mut state, Micros(40));
        for start in [0, 10, 20, 30, 40] {
            store(&mut state, sized(start, 1), 3);
        }
        assert_eq!(state.frames.len(), 5);
        rest(&mut state);
        let starts: Vec<i64> = state.frames.iter().map(|held| held.start.0).collect();
        // The picture on screen and a short step back stay, nothing is
        // decoded, and the share goes to clips still moving.
        assert_eq!(starts, [20, 30, 40]);
        assert!(next_job(&state, 3).is_none());
        assert_eq!(count.load(std::sync::atomic::Ordering::Relaxed), 0);
        // A picture that lands late does not start the hoard again.
        store(&mut state, sized(10, 1), 3);
        assert_eq!(state.frames.len(), 3);
        // The next step back fills behind it again.
        aim(&mut state, Micros(30));
        assert_eq!(count.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert!(matches!(next_job(&state, 3), Some(Job::Behind(Micros(20)))));
    }

    #[test]
    fn a_picture_is_stored_once() {
        let mut state = state(0);
        store(&mut state, held(0), 4);
        store(&mut state, held(0), 4);
        assert_eq!(state.frames.len(), 1);
    }
}
