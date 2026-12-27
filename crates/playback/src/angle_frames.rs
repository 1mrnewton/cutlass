//! Pictures for the wall of angles, made beside the main preview.
//!
//! The wall is a draft of its own (`cutlass_editor::angle_wall`). A thread
//! evaluates it with its own open clips, so opening nine files or waiting
//! for a slow camera never holds up the window or the program picture. Only
//! the newest time asked for is worked on: when the cameras take longer than
//! that, the wall shows fewer pictures and not older ones. Every camera in a
//! picture is at the same moment, which is what the wall is for.
//!
//! [`WallPace`] says how often to ask. It gives way when the main preview is
//! late, and comes back once that has kept up for a while.

use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use cutlass_engine::{ReaderFactory, map_timeline, placement_of};
use cutlass_eval::{Fonts, FrameLayers};
use cutlass_gpu::Device;
use cutlass_model::{Draft, Micros, Segment};
use cutlass_session::Session;

use crate::FrameCache;

/// Pictures each camera of the wall decodes ahead. The preview keeps 8;
/// nine 4K cameras would hold a gigabyte that way.
pub const WALL_READ_AHEAD: usize = 2;

/// What the wall's pictures are drawn from.
pub struct WallScene {
    /// The page of angles as a draft.
    pub draft: Draft,
    /// The angles on it, in order. Files of other angles are closed.
    pub angles: Vec<String>,
    pub root: Option<PathBuf>,
    /// The preview's readers, which open proxies.
    pub readers: ReaderFactory,
    /// Another number than the scene before says its files may have changed
    /// on disk, and to open them again.
    pub files: u64,
    pub fonts: Arc<dyn Fonts + Send + Sync>,
}

/// One picture of the wall to make.
#[derive(Clone)]
pub struct WallAsk {
    pub scene: Arc<WallScene>,
    /// The time inside the multi-camera clip.
    pub time: Micros,
    /// How far on to open clips early. Below zero when the clip plays
    /// backwards.
    pub horizon: Micros,
}

/// A picture of the wall, or why there is none.
pub struct WallPicture {
    pub scene: Arc<WallScene>,
    pub time: Micros,
    pub layers: Result<FrameLayers, String>,
}

#[derive(Default)]
struct Mail {
    ask: Option<WallAsk>,
    working: bool,
    done: Option<WallPicture>,
    stop: bool,
}

struct Shared {
    mail: Mutex<Mail>,
    wake: Condvar,
}

impl Shared {
    fn mail(&self) -> MutexGuard<'_, Mail> {
        // The mail is whole between any two statements that hold it.
        self.mail.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The thread that makes the wall's pictures. Dropping it closes the files
/// once the picture under way is done, without waiting for it.
pub struct AngleFrames {
    shared: Arc<Shared>,
    worker: JoinHandle<()>,
}

impl AngleFrames {
    /// Start the thread. `device` draws what has to be drawn on the CPU.
    pub fn start<D: Device + Send + 'static>(device: D) -> std::io::Result<Self>
    where
        D::Error: std::fmt::Display,
    {
        let shared = Arc::new(Shared {
            mail: Mutex::default(),
            wake: Condvar::new(),
        });
        let worker = std::thread::Builder::new()
            .name("cutlass-angle-wall".to_owned())
            .spawn({
                let shared = Arc::clone(&shared);
                move || work(&shared, device)
            })?;
        Ok(Self { shared, worker })
    }

    /// Make this picture next, in place of one asked for and not begun.
    pub fn ask(&self, ask: WallAsk) {
        self.shared.mail().ask = Some(ask);
        self.shared.wake.notify_one();
    }

    /// The newest picture made since the last call.
    pub fn take(&self) -> Option<WallPicture> {
        self.shared.mail().done.take()
    }

    /// A picture is asked for, being made, or waiting to be taken.
    #[must_use]
    pub fn is_busy(&self) -> bool {
        let mail = self.shared.mail();
        self.is_running() && (mail.ask.is_some() || mail.working || mail.done.is_some())
    }

    /// The thread is there to answer. One that failed is started again by
    /// its owner.
    #[must_use]
    pub fn is_running(&self) -> bool {
        !self.worker.is_finished()
    }
}

impl Drop for AngleFrames {
    fn drop(&mut self) {
        let mut mail = self.shared.mail();
        mail.stop = true;
        mail.ask = None;
        drop(mail);
        self.shared.wake.notify_one();
    }
}

fn work<D: Device>(shared: &Shared, mut device: D)
where
    D::Error: std::fmt::Display,
{
    let mut cache = FrameCache::new();
    cache.set_read_ahead(WALL_READ_AHEAD);
    let mut open: Option<(Arc<WallScene>, Session)> = None;
    loop {
        let ask = {
            let mut mail = shared.mail();
            loop {
                if mail.stop {
                    return;
                }
                if let Some(ask) = mail.ask.take() {
                    mail.working = true;
                    break ask;
                }
                mail = shared
                    .wake
                    .wait(mail)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        };
        let WallAsk {
            scene,
            time,
            horizon,
        } = ask;
        let same = open
            .as_ref()
            .is_some_and(|(known, _)| Arc::ptr_eq(known, &scene));
        if !same {
            // Each scene is a revision, so a file both read stays open.
            let revision = open
                .as_ref()
                .map_or(0, |(_, session)| session.revision().wrapping_add(1));
            if open.as_ref().is_some_and(|(known, _)| {
                known.angles != scene.angles || known.files != scene.files
            }) {
                cache.clear();
            }
            let session = Session::open(scene.draft.clone()).starting_at(revision);
            open = Some((Arc::clone(&scene), session));
        }
        let Some((_, session)) = open.as_ref() else {
            continue;
        };
        let root = scene.root.as_deref();
        cache.preroll(session, &scene.readers, root, time, horizon);
        let layers = cache
            .layers(
                session,
                &mut device,
                time,
                &scene.readers,
                root,
                &*scene.fonts,
            )
            .map_err(|error| error.to_string());
        let mut mail = shared.mail();
        mail.working = false;
        mail.done = Some(WallPicture {
            scene,
            time,
            layers,
        });
    }
}

/// The time inside the compound clip `segment` of `draft` that it plays at
/// `time`, and whether it plays backwards there. `None` when it plays none.
#[must_use]
pub fn inside_at(draft: &Draft, segment: &Segment, time: Micros) -> Option<(Micros, bool)> {
    let map = placement_of(draft, segment).ok()?;
    Some((map_timeline(&map, time).ok()?, map.reverse))
}

/// Pictures a second the wall asks for, from the most down.
const RATES: [i64; 3] = [30, 15, 8];
const SECOND: i64 = 1_000_000;
/// Two late pictures within this are the preview falling behind; one alone
/// is not.
const TOGETHER: i64 = SECOND;
/// How long a lower rate is given to help before it is lowered again.
const HELPING: i64 = SECOND / 2;
/// How long the preview keeps up before the wall asks for more again.
const CALM: i64 = 3 * SECOND;
/// The longest that wait grows to, when more was too much each time.
const LONG_CALM: i64 = 24 * SECOND;

/// How often the wall is drawn: 30 times a second, falling to 15 and then 8
/// while the main preview is late. Times are any clock that runs on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WallPace {
    step: usize,
    /// When the next picture is asked for.
    next: i64,
    /// Late pictures of the preview close together, and the last of them.
    late: u32,
    late_at: i64,
    changed_at: i64,
    calm: i64,
    /// The last change was to a higher rate.
    raised: bool,
}

impl Default for WallPace {
    fn default() -> Self {
        Self {
            step: 0,
            next: i64::MIN,
            late: 0,
            late_at: i64::MIN,
            changed_at: i64::MIN,
            calm: CALM,
            raised: false,
        }
    }
}

impl WallPace {
    /// The most pictures a second it asks for now.
    #[must_use]
    pub fn rate(&self) -> i64 {
        RATES[self.step.min(RATES.len() - 1)]
    }

    /// Whether to ask for a picture at `now`. Yes counts as asking.
    pub fn due(&mut self, now: Micros) -> bool {
        if now.0 < self.next {
            return false;
        }
        let period = SECOND / self.rate();
        // On the beat while paints keep up, else from now.
        self.next = if now.0.saturating_sub(self.next) < period {
            self.next.saturating_add(period)
        } else {
            now.0.saturating_add(period)
        };
        true
    }

    /// The main preview painted at `now` while playing, `late` or in time.
    pub fn preview_painted(&mut self, now: Micros, late: bool) {
        let now = now.0;
        if late {
            if now.saturating_sub(self.late_at) > TOGETHER {
                self.late = 0;
            }
            self.late = self.late.saturating_add(1);
            self.late_at = now;
            if self.late >= 2
                && self.step + 1 < RATES.len()
                && now.saturating_sub(self.changed_at) >= HELPING
            {
                if self.raised {
                    self.calm = (self.calm * 2).min(LONG_CALM);
                }
                self.change(self.step + 1, now, false);
            }
            return;
        }
        if now.saturating_sub(self.late_at.max(self.changed_at)) < self.calm {
            return;
        }
        match self.step.checked_sub(1) {
            Some(step) => self.change(step, now, true),
            None => {
                self.calm = CALM;
                self.raised = false;
            }
        }
    }

    fn change(&mut self, step: usize, now: i64, raised: bool) {
        self.step = step;
        self.changed_at = now;
        self.late = 0;
        self.raised = raised;
        self.next = self.next.min(now.saturating_add(SECOND / self.rate()));
    }
}

#[cfg(test)]
mod tests;
