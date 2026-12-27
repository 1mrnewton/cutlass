//! Timeline thumbnails, decoded on their own thread.
//!
//! The timeline asks for the picture of a file at a source time. A lookup
//! never decodes and never waits. A miss is queued for the worker, which
//! opens the file with its own readers, decodes that frame, shrinks it to at
//! most [`THUMB_HEIGHT`] rows, and stores it. The newest ask replaces the
//! queue, so tiles that scrolled out of view are dropped. While paused the
//! worker stops between frames, so playback keeps the decoder to itself.
//!
//! Each ask names every tile the timeline shows, those stored already too,
//! so storing one never drops another that is in view.
//!
//! Seeking costs far more than decoding on, so the worker takes the asks in
//! runs: from the most wanted one it steps back to the earliest ask of that
//! file within [`RUN_REACH`], then forward through every ask within reach of
//! the last picture, so one seek serves a run of tiles.
//!
//! A [`ThumbCache`] keeps thumbnails past this run. The worker looks there
//! before it opens a file, and hands it each thumbnail it decodes, so a
//! project opened again shows its filmstrips without decoding them. While a
//! thumbnail is on its way, [`Thumbnails::nearest`] answers the stored one
//! of that file closest in time, so a tile has a picture to stand in.
//!
//! A file with no frames to decode, such as a 3D model, gets its picture
//! from a [`ThumbDrawer`] when the app has one. Its pictures are kept and
//! asked for like any other.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use cutlass_codec::access::{ColorMatrix, ColorRange, PixelFormat};
use cutlass_model::{Micros, TimeRange};
use cutlass_picture::{Picture, rgba_len};

use crate::error::EngineError;
use crate::kept::Kept;
use crate::reader::{DecodedFrame, Media, ReaderFactory};
use crate::source::decoded_picture;
use cutlass_container::DisplayQuarter;

/// Rows in a stored thumbnail, enough for a filmstrip on a sharp screen.
/// A shorter picture keeps its own height.
pub const THUMB_HEIGHT: u32 = 160;

/// Thumbnails kept at once. Past this the oldest out of view is dropped,
/// and tiles in view that do not fit are left without a picture.
pub const MAX_THUMBS: usize = 1200;

/// Bytes of thumbnails kept at once, held to as [`MAX_THUMBS`] is.
pub const MAX_THUMB_BYTES: usize = 96 << 20;

/// How far apart two asks of one file may be and still share a seek: the
/// decoder steps on rather than seeks within this.
const RUN_REACH: i64 = 2_000_000;

/// How long a thumbnail that failed is left alone before an ask tries it
/// again, so a file still being copied in gets its pictures once it is
/// whole, and a broken one is not decoded every frame.
const RETRY_AFTER: Duration = Duration::from_secs(30);

/// How long after its last picture a [`ThumbDrawer`] is told to rest: a
/// library is often looked through in steps, and what it draws with is not
/// to be made ready again at each.
const REST_AFTER: Duration = Duration::from_secs(10);

/// Files the worker keeps open between asks.
const OPEN_FILES: usize = 4;

/// The picture of `path` at source time `time`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ThumbKey {
    pub path: PathBuf,
    pub time: Micros,
}

/// A small RGBA picture, 8 bits a channel, premultiplied as every engine
/// picture is: a half-clear pixel's colour is already scaled by its alpha.
/// A texture upload or an image file that wants straight alpha divides it
/// out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Thumb {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Thumbnails kept from one run to the next, as files on disk are. The
/// worker thread owns it and is the only caller, so it may read and write
/// slowly without holding up a frame.
pub trait ThumbCache: Send {
    /// The thumbnail kept for `key`, when there is one and it reads back.
    fn load(&mut self, key: &ThumbKey) -> Option<Thumb>;

    /// Keep `thumb` for `key`. A failure is the cache's to swallow: the
    /// thumbnail is in memory either way.
    fn keep(&mut self, key: &ThumbKey, thumb: &Thumb);
}

/// Makes the pictures of files that are drawn and not decoded.
pub trait ThumbDrawer: Send + Sync {
    /// Whether the picture of the file at `path` is drawn here. Asked often,
    /// on the caller's thread, so it does not open the file.
    fn draws(&self, path: &Path) -> bool;

    /// The picture for `key`, on the worker thread, or `None` when it cannot
    /// be drawn now.
    fn draw(&self, key: &ThumbKey) -> Option<Thumb>;

    /// Nothing has been drawn for a while: let go of what is only of use to
    /// the next picture. Called on the worker thread.
    fn rest(&self) {}
}

/// The thumbnail store and the thread that fills it.
pub struct Thumbnails {
    shared: Arc<Shared>,
    drawer: Option<Arc<dyn ThumbDrawer>>,
    worker: Option<JoinHandle<()>>,
}

struct Shared {
    state: Mutex<State>,
    wake: Condvar,
}

struct State {
    stored: Kept<ThumbKey, Arc<Thumb>>,
    /// The times stored for each file, in order, for the nearest one.
    times: HashMap<PathBuf, BTreeSet<i64>>,
    wanted: VecDeque<ThumbKey>,
    /// When each ask last failed.
    failed: HashMap<ThumbKey, Instant>,
    /// The ask the worker is decoding now.
    decoding: Option<ThumbKey>,
    /// Each opened file's picture size, upright.
    shapes: HashMap<PathBuf, (u32, u32)>,
    /// The last picture the worker made, where a run goes on from.
    last: Option<ThumbKey>,
    paused: bool,
    /// The worker closes the files it has open.
    let_go: bool,
    closed: bool,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Thumbnails {
    /// Start the worker. `ready` runs on the worker after each thumbnail is
    /// stored, so the caller can draw again.
    pub fn start(factory: ReaderFactory, ready: impl Fn() + Send + 'static) -> Self {
        Self::start_with(factory, None, ready)
    }

    /// [`Self::start`], with `cache` keeping the thumbnails past this run:
    /// the worker reads a thumbnail from it when it has one, and decodes
    /// and hands it the ones it has not.
    pub fn start_with(
        factory: ReaderFactory,
        cache: Option<Box<dyn ThumbCache>>,
        ready: impl Fn() + Send + 'static,
    ) -> Self {
        Self::start_drawing(factory, cache, None, ready)
    }

    /// [`Self::start_with`], with `drawer` making the pictures of the files
    /// it draws.
    pub fn start_drawing(
        factory: ReaderFactory,
        cache: Option<Box<dyn ThumbCache>>,
        drawer: Option<Arc<dyn ThumbDrawer>>,
        ready: impl Fn() + Send + 'static,
    ) -> Self {
        Self::start_resting(factory, cache, drawer, REST_AFTER, ready)
    }

    fn start_resting(
        factory: ReaderFactory,
        mut cache: Option<Box<dyn ThumbCache>>,
        drawer: Option<Arc<dyn ThumbDrawer>>,
        rest_after: Duration,
        ready: impl Fn() + Send + 'static,
    ) -> Self {
        let shared = Arc::new(Shared {
            state: Mutex::new(State::holding(MAX_THUMBS, MAX_THUMB_BYTES)),
            wake: Condvar::new(),
        });
        let worker = {
            let shared = Arc::clone(&shared);
            let drawer = drawer.clone();
            std::thread::Builder::new()
                .name("cutlass-thumbnails".to_owned())
                .spawn(move || {
                    work(
                        &shared,
                        &factory,
                        cache.as_deref_mut(),
                        drawer.as_deref(),
                        rest_after,
                        &ready,
                    );
                })
                .ok()
        };
        Self {
            shared,
            drawer,
            worker,
        }
    }

    /// Whether the picture of the file at `path` is drawn, not decoded. Such
    /// a file has one picture, at its start.
    #[must_use]
    pub fn draws(&self, path: &Path) -> bool {
        self.drawer
            .as_ref()
            .is_some_and(|drawer| drawer.draws(path))
    }

    /// The stored thumbnail for `key`. This never decodes.
    #[must_use]
    pub fn get(&self, key: &ThumbKey) -> Option<Arc<Thumb>> {
        self.shared.lock().stored.get(key).cloned()
    }

    /// The stored thumbnail of `key`'s file closest in time to it, for a
    /// tile to show while its own is on the way. `None` when no thumbnail
    /// of that file is stored. This never decodes.
    #[must_use]
    pub fn nearest(&self, key: &ThumbKey) -> Option<Arc<Thumb>> {
        let state = self.shared.lock();
        let times = state.times.get(&key.path)?;
        let before = times.range(..=key.time.0).next_back();
        let after = times.range(key.time.0..).next();
        let time = match (before, after) {
            (Some(before), Some(after)) => {
                if key.time.0.saturating_sub(*before) <= after.saturating_sub(key.time.0) {
                    before
                } else {
                    after
                }
            }
            (Some(only), None) | (None, Some(only)) => only,
            (None, None) => return None,
        };
        state
            .stored
            .get(&ThumbKey {
                path: key.path.clone(),
                time: Micros(*time),
            })
            .cloned()
    }

    /// Whether `key` was named by the last ask and has no room beside the
    /// ones wanted more, so its thumbnail is not coming.
    #[must_use]
    pub fn left_out(&self, key: &ThumbKey) -> bool {
        let state = self.shared.lock();
        state.stored.left_out(key) && state.decoding.as_ref() != Some(key)
    }

    /// Whether the last try at `key` failed, so its thumbnail is not coming
    /// until an ask after [`RETRY_AFTER`] tries it again. A shell that asks
    /// again while a tile is on its way stops for this one.
    #[must_use]
    pub fn failed(&self, key: &ThumbKey) -> bool {
        self.shared.lock().failed.contains_key(key)
    }

    /// Show the thumbnails of `keys`, every tile in view, most wanted first,
    /// and make those that are missing. The asks replace the earlier ones. A
    /// key already stored or being decoded is not made again; one that
    /// failed is once [`RETRY_AFTER`] has passed. A key named here stays
    /// while those before it leave it room.
    pub fn want(&self, keys: impl IntoIterator<Item = ThumbKey>) {
        let now = Instant::now();
        let mut state = self.shared.lock();
        state
            .failed
            .retain(|_, when| now.duration_since(*when) < RETRY_AFTER);
        let view: Vec<ThumbKey> = keys.into_iter().collect();
        state.stored.look(view.clone());
        let mut seen = HashSet::new();
        let wanted: VecDeque<ThumbKey> = view
            .into_iter()
            .filter(|key| {
                state.stored.get(key).is_none()
                    && !state.stored.left_out(key)
                    && !state.failed.contains_key(key)
                    && state.decoding.as_ref() != Some(key)
            })
            .filter(|key| seen.insert(key.clone()))
            .collect();
        state.wanted = wanted;
        drop(state);
        self.shared.wake.notify_all();
    }

    /// Stop decoding between frames, or carry on.
    pub fn set_paused(&self, paused: bool) {
        self.shared.lock().paused = paused;
        self.shared.wake.notify_all();
    }

    /// Drop the asks and close the files the worker keeps open for the
    /// next one, as when their project closes. The thumbnails stay.
    pub fn close_files(&self) {
        let mut state = self.shared.lock();
        state.wanted.clear();
        state.let_go = true;
        drop(state);
        self.shared.wake.notify_all();
    }

    /// The upright picture size of `path`, once the worker has opened it.
    #[must_use]
    pub fn shape(&self, path: &Path) -> Option<(u32, u32)> {
        self.shared.lock().shapes.get(path).copied()
    }

    /// Asks still waiting for the worker.
    #[must_use]
    pub fn pending(&self) -> usize {
        self.shared.lock().wanted.len()
    }
}

impl Drop for Thumbnails {
    fn drop(&mut self) {
        self.shared.lock().closed = true;
        self.shared.wake.notify_all();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn work(
    shared: &Shared,
    factory: &ReaderFactory,
    mut cache: Option<&mut (dyn ThumbCache + 'static)>,
    drawer: Option<&(dyn ThumbDrawer + 'static)>,
    rest_after: Duration,
    ready: &dyn Fn(),
) {
    let mut open: VecDeque<(PathBuf, Media)> = VecDeque::new();
    // When the drawer made its last picture, until it is told to rest.
    let mut drew: Option<Instant> = None;
    loop {
        let key = {
            let mut state = shared.lock();
            loop {
                if state.closed {
                    return;
                }
                if std::mem::take(&mut state.let_go) {
                    drop(state);
                    open.clear();
                    state = shared.lock();
                    continue;
                }
                let held = &mut *state;
                if !held.paused
                    && let Some(key) = next_ask(&mut held.wanted, held.last.as_ref())
                {
                    if held.stored.get(&key).is_some() {
                        continue;
                    }
                    held.decoding = Some(key.clone());
                    break key;
                }
                let Some(left) = drew.map(|at| rest_after.saturating_sub(at.elapsed())) else {
                    state = shared
                        .wake
                        .wait(state)
                        .unwrap_or_else(PoisonError::into_inner);
                    continue;
                };
                if !left.is_zero() {
                    state = shared
                        .wake
                        .wait_timeout(state, left)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0;
                    continue;
                }
                drop(state);
                rest(drawer, &mut drew);
                state = shared.lock();
            }
        };
        // A kept thumbnail is read back without opening the file.
        let kept = cache.as_mut().and_then(|cache| cache.load(&key));
        let made_now = kept.is_none();
        let drawing = drawer.filter(|drawer| drawer.draws(&key.path));
        let decoded = made_now && drawing.is_none();
        let made = match (kept, drawing) {
            (Some(thumb), _) => Ok(thumb),
            (None, Some(drawer)) => {
                let made = drawer.draw(&key).ok_or(EngineError::NotReady);
                drew = Some(Instant::now());
                made
            }
            (None, None) => thumb_for(factory, &mut open, &key),
        };
        // A long run of decodes never waits above.
        if drew.is_some_and(|at| at.elapsed() >= rest_after) {
            rest(drawer, &mut drew);
        }
        if made_now && let (Ok(thumb), Some(cache)) = (&made, cache.as_mut()) {
            cache.keep(&key, thumb);
        }
        let mut state = shared.lock();
        state.decoding = None;
        if decoded {
            if let Some((path, media)) = open.front() {
                let info = media.info();
                if let (Some(width), Some(height)) = (info.width, info.height) {
                    state
                        .shapes
                        .insert(path.clone(), upright(width, height, info.display));
                }
            }
            // Only a decode moves the stream a run goes on from.
            state.last = Some(key.clone());
        } else if let Ok(thumb) = &made {
            // No reader has the file open: its shape is the thumbnail's own,
            // which is upright and keeps the picture's proportions.
            state
                .shapes
                .entry(key.path.clone())
                .or_insert((thumb.width, thumb.height));
        }
        match made {
            Ok(thumb) => state.store(key, thumb),
            Err(_) => {
                state.failed.insert(key, Instant::now());
            }
        }
        drop(state);
        ready();
    }
}

fn rest(drawer: Option<&(dyn ThumbDrawer + 'static)>, drew: &mut Option<Instant>) {
    *drew = None;
    if let Some(drawer) = drawer {
        drawer.rest();
    }
}

impl State {
    fn holding(count: usize, bytes: usize) -> Self {
        Self {
            stored: Kept::new(count, bytes),
            times: HashMap::new(),
            wanted: VecDeque::new(),
            failed: HashMap::new(),
            decoding: None,
            shapes: HashMap::new(),
            last: None,
            paused: false,
            let_go: false,
            closed: false,
        }
    }

    /// Keep `thumb` as the newest, and ask no more for tiles the store has
    /// no room for beside those wanted more.
    fn store(&mut self, key: ThumbKey, thumb: Thumb) {
        self.times
            .entry(key.path.clone())
            .or_default()
            .insert(key.time.0);
        let bytes = thumb.rgba.len();
        for gone in self.stored.store(key, Arc::new(thumb), bytes) {
            if let Some(times) = self.times.get_mut(&gone.path) {
                times.remove(&gone.time.0);
                if times.is_empty() {
                    self.times.remove(&gone.path);
                }
            }
        }
        let Self { stored, wanted, .. } = self;
        wanted.retain(|key| !stored.left_out(key));
    }
}

/// The ask to decode next, taken out of `wanted`: the earliest one of the
/// file `last` came from at or after it and within [`RUN_REACH`], so the
/// decoder steps on; else, for the most wanted ask, the earliest ask of its
/// file at or before it and within reach, so the run that follows covers it.
fn next_ask(wanted: &mut VecDeque<ThumbKey>, last: Option<&ThumbKey>) -> Option<ThumbKey> {
    let earliest = |path: &PathBuf, from: i64, to: i64| {
        wanted
            .iter()
            .enumerate()
            .filter(|(_, key)| &key.path == path && (from..=to).contains(&key.time.0))
            .min_by_key(|(_, key)| key.time.0)
            .map(|(index, _)| index)
    };
    let on = last.and_then(|last| {
        earliest(
            &last.path,
            last.time.0,
            last.time.0.saturating_add(RUN_REACH),
        )
    });
    let index = match on {
        Some(index) => index,
        None => {
            let front = wanted.front()?;
            earliest(
                &front.path,
                front.time.0.saturating_sub(RUN_REACH),
                front.time.0,
            )?
        }
    };
    wanted.remove(index)
}

fn thumb_for(
    factory: &ReaderFactory,
    open: &mut VecDeque<(PathBuf, Media)>,
    key: &ThumbKey,
) -> Result<Thumb, EngineError> {
    let index = match open.iter().position(|(path, _)| path == &key.path) {
        Some(index) => index,
        None => {
            if open.len() == OPEN_FILES {
                open.pop_back();
            }
            let mut media = factory.open(&key.path)?;
            media.set_still_edge(still_edge(THUMB_HEIGHT));
            open.push_front((key.path.clone(), media));
            0
        }
    };
    let Some(entry) = open.remove(index) else {
        return Err(EngineError::NotReady);
    };
    open.push_front(entry);
    let Some((_, media)) = open.front_mut() else {
        return Err(EngineError::NotReady);
    };
    let length = media
        .info()
        .duration
        .map_or(i64::MAX / 2, |end| end.0.max(1));
    let display = media.info().display;
    let held = media.decode_at(key.time, &TimeRange::new(0, length))?;
    shrink(&held.frame, display, THUMB_HEIGHT)
}

/// The most rows [`frames_of`] gives a picture.
pub const MAX_FRAME_ROWS: u32 = 1080;
/// The most pictures one [`frames_of`] call decodes.
pub const MAX_FRAMES: usize = 120;

/// The pictures of `path` at source times `times`, each turned upright and
/// shrunk to at most `rows` rows, decoded here before it returns. Times
/// are taken in order, so rising times decode on without a seek between
/// them. A time past the end gives the last picture.
///
/// This is for a caller that wants a few pictures larger than a thumbnail
/// and runs it off the thread that draws. More than [`MAX_FRAMES`] times,
/// or more than [`MAX_FRAME_ROWS`] rows, is refused.
pub fn frames_of(
    factory: &ReaderFactory,
    path: &Path,
    times: &[Micros],
    rows: u32,
) -> Result<Vec<Thumb>, EngineError> {
    if times.len() > MAX_FRAMES || rows == 0 || rows > MAX_FRAME_ROWS {
        return Err(EngineError::Window);
    }
    let mut media = factory.open(path)?;
    media.set_still_edge(still_edge(rows));
    let length = media
        .info()
        .duration
        .map_or(i64::MAX / 2, |end| end.0.max(1));
    let display = media.info().display;
    let span = TimeRange::new(0, length);
    times
        .iter()
        .map(|time| {
            let held = media.decode_at(Micros(time.0.max(0)), &span)?;
            shrink(&held.frame, display, rows)
        })
        .collect()
}

/// The edge a photo is decoded at for pictures `rows` tall: four times
/// that, so a panorama up to four times as wide as it is tall still has the
/// rows, and a 12 megapixel photo is not made into a 46 MB picture to give
/// a 160-row tile.
fn still_edge(rows: u32) -> u32 {
    rows.saturating_mul(4)
}

/// `width` by `height` after a display quarter turn.
fn upright(width: u32, height: u32, display: DisplayQuarter) -> (u32, u32) {
    match display {
        DisplayQuarter::Clockwise90 | DisplayQuarter::Clockwise270 => (height, width),
        DisplayQuarter::Zero | DisplayQuarter::Half => (width, height),
    }
}

/// The rows a picture `height` tall is shrunk to, at most `most`, and the
/// width that keeps its shape.
fn thumb_size(width: u32, height: u32, most: u32) -> Option<(u32, u32)> {
    if width == 0 || height == 0 {
        return None;
    }
    let rows = height.min(most);
    let columns = (u64::from(width) * u64::from(rows) + u64::from(height) / 2) / u64::from(height);
    Some((u32::try_from(columns.max(1)).ok()?, rows))
}

/// `frame` shrunk to at most `rows` rows and turned upright. The height
/// is counted upright. A planar 4:2:0 picture in a matrix [`Swing`] knows
/// is averaged in YUV and only the small result is converted.
fn shrink(frame: &DecodedFrame, display: DisplayQuarter, rows: u32) -> Result<Thumb, EngineError> {
    let (coded_w, coded_h) = (frame.width(), frame.height());
    let (up_w, up_h) = upright(coded_w, coded_h, display);
    let (out_w, out_h) = thumb_size(up_w, up_h, rows).ok_or(EngineError::Window)?;
    let size = upright(out_w, out_h, display);
    let frame = frame.on_cpu()?;
    let frame = frame.as_ref();
    if let DecodedFrame::Coded {
        width,
        height,
        pixel: PixelFormat::Yuv420p,
        matrix,
        range,
        bytes,
        ..
    } = frame
        && let Some(swing) = Swing::of(*matrix, *range)
        && let Some(thumb) = shrink_yuv(*width, *height, bytes, size, swing)
    {
        return Ok(turn(thumb, display));
    }
    let Picture::Cpu(picture) = decoded_picture(frame)? else {
        return Err(EngineError::NotReady);
    };
    let (width, height) = size;
    let mut rgba = Vec::with_capacity(rgba_len(width, height).ok_or(EngineError::Window)?);
    for y in 0..height {
        for x in 0..width {
            for channel in 0..4 {
                rgba.push(average(
                    picture.rgba(),
                    (picture.width(), picture.height()),
                    4,
                    channel,
                    (x, y),
                    (width, height),
                ));
            }
        }
    }
    Ok(turn(
        Thumb {
            width,
            height,
            rgba,
        },
        display,
    ))
}

/// `thumb` turned clockwise by `display`.
fn turn(thumb: Thumb, display: DisplayQuarter) -> Thumb {
    if display == DisplayQuarter::Zero {
        return thumb;
    }
    let (src_w, src_h) = (thumb.width as usize, thumb.height as usize);
    let (width, height) = upright(thumb.width, thumb.height, display);
    let mut rgba = Vec::with_capacity(thumb.rgba.len());
    for y in 0..height as usize {
        for x in 0..width as usize {
            let (sx, sy) = match display {
                DisplayQuarter::Zero => (x, y),
                DisplayQuarter::Clockwise90 => (y, src_h - 1 - x),
                DisplayQuarter::Half => (src_w - 1 - x, src_h - 1 - y),
                DisplayQuarter::Clockwise270 => (src_w - 1 - y, x),
            };
            let at = (sy * src_w + sx) * 4;
            rgba.extend_from_slice(&thumb.rgba[at..at + 4]);
        }
    }
    Thumb {
        width,
        height,
        rgba,
    }
}

fn shrink_yuv(
    width: u32,
    height: u32,
    bytes: &[u8],
    (out_w, out_h): (u32, u32),
    swing: Swing,
) -> Option<Thumb> {
    let luma = usize::try_from(width).ok()? * usize::try_from(height).ok()?;
    let (chroma_w, chroma_h) = (width / 2, height / 2);
    let chroma = usize::try_from(chroma_w).ok()? * usize::try_from(chroma_h).ok()?;
    if chroma == 0 || bytes.len() != luma + 2 * chroma {
        return None;
    }
    let (y_plane, rest) = bytes.split_at(luma);
    let (u_plane, v_plane) = rest.split_at(chroma);
    let mut rgba = Vec::with_capacity(rgba_len(out_w, out_h)?);
    for y in 0..out_h {
        for x in 0..out_w {
            let cell = (x, y);
            let size = (out_w, out_h);
            let luma = average(y_plane, (width, height), 1, 0, cell, size);
            let cb = average(u_plane, (chroma_w, chroma_h), 1, 0, cell, size);
            let cr = average(v_plane, (chroma_w, chroma_h), 1, 0, cell, size);
            rgba.extend_from_slice(&swing.rgba(luma, cb, cr));
        }
    }
    Some(Thumb {
        width: out_w,
        height: out_h,
        rgba,
    })
}

/// The mean of `channel` over the source block under output pixel `cell`.
/// A wide block is sampled on a grid of at most 4 by 4.
fn average(
    plane: &[u8],
    (src_w, src_h): (u32, u32),
    stride: usize,
    channel: usize,
    (x, y): (u32, u32),
    (out_w, out_h): (u32, u32),
) -> u8 {
    let span = |at: u32, out: u32, src: u32| {
        let from = u64::from(at) * u64::from(src) / u64::from(out);
        let to = (u64::from(at + 1) * u64::from(src) / u64::from(out)).max(from + 1);
        (from as usize, to.min(u64::from(src)) as usize)
    };
    let (x0, x1) = span(x, out_w, src_w);
    let (y0, y1) = span(y, out_h, src_h);
    let step_x = ((x1 - x0) / 4).max(1);
    let step_y = ((y1 - y0) / 4).max(1);
    let row_len = src_w as usize * stride;
    let (mut sum, mut count) = (0_u32, 0_u32);
    for row in (y0..y1).step_by(step_y) {
        for column in (x0..x1).step_by(step_x) {
            if let Some(value) = plane.get(row * row_len + column * stride + channel) {
                sum += u32::from(*value);
                count += 1;
            }
        }
    }
    if count == 0 {
        return 0;
    }
    u8::try_from((sum + count / 2) / count).unwrap_or(u8::MAX)
}

/// The Y′CbCr weights and sample range a small thumb converts with, as the
/// compositor's matrix step does. The tone step is left out: a thumb is a
/// guide, not a grade.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Swing {
    kr: f32,
    kb: f32,
    full: bool,
}

impl Swing {
    /// The swing for a stream's matrix and range. Unnamed is BT.709 and
    /// studio swing, as the compositor reads them. `None` for a matrix it
    /// has no weights for: the full conversion draws those.
    fn of(matrix: ColorMatrix, range: ColorRange) -> Option<Self> {
        let (kr, kb) = match matrix {
            ColorMatrix::Unspecified | ColorMatrix::Bt709 => (0.2126, 0.0722),
            ColorMatrix::Bt601 => (0.299, 0.114),
            ColorMatrix::Bt2020 => (0.2627, 0.0593),
            _ => return None,
        };
        Some(Self {
            kr,
            kb,
            full: range == ColorRange::Full,
        })
    }

    fn rgba(self, luma: u8, cb: u8, cr: u8) -> [u8; 4] {
        let (y, cb, cr) = if self.full {
            (
                f32::from(luma) / 255.0,
                (f32::from(cb) - 128.0) / 255.0,
                (f32::from(cr) - 128.0) / 255.0,
            )
        } else {
            (
                (f32::from(luma) - 16.0) / 219.0,
                (f32::from(cb) - 128.0) / 224.0,
                (f32::from(cr) - 128.0) / 224.0,
            )
        };
        let (kr, kb) = (self.kr, self.kb);
        let kg = 1.0 - kr - kb;
        let red = y + 2.0 * (1.0 - kr) * cr;
        let green = y - 2.0 * kb * (1.0 - kb) / kg * cb - 2.0 * kr * (1.0 - kr) / kg * cr;
        let blue = y + 2.0 * (1.0 - kb) * cb;
        let byte = |value: f32| (value.clamp(0.0, 1.0) * 255.0).round() as u8;
        [byte(red), byte(green), byte(blue), 255]
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    /// A cache that holds what it is given, and counts.
    #[derive(Default)]
    struct Kept {
        thumbs: HashMap<ThumbKey, Thumb>,
        loads: Arc<Mutex<Vec<ThumbKey>>>,
        keeps: Arc<Mutex<Vec<ThumbKey>>>,
    }

    impl ThumbCache for Kept {
        fn load(&mut self, key: &ThumbKey) -> Option<Thumb> {
            self.loads.lock().unwrap().push(key.clone());
            self.thumbs.get(key).cloned()
        }

        fn keep(&mut self, key: &ThumbKey, thumb: &Thumb) {
            self.keeps.lock().unwrap().push(key.clone());
            self.thumbs.insert(key.clone(), thumb.clone());
        }
    }

    fn key(path: &str, time: i64) -> ThumbKey {
        ThumbKey {
            path: PathBuf::from(path),
            time: Micros(time),
        }
    }

    fn gray(level: u8, width: u32, height: u32) -> Thumb {
        Thumb {
            width,
            height,
            rgba: vec![level; (width * height * 4) as usize],
        }
    }

    /// Wait until the worker has no ask left and has answered `count`.
    fn settle(thumbnails: &Thumbnails, answered: &Arc<Mutex<usize>>, count: usize) {
        let until = Instant::now() + Duration::from_secs(10);
        while (*answered.lock().unwrap() < count || thumbnails.pending() > 0)
            && Instant::now() < until
        {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            *answered.lock().unwrap() >= count,
            "the worker did not answer"
        );
    }

    #[test]
    fn a_kept_thumbnail_is_read_back_without_opening_its_file() {
        // No file is at these paths, and no decoder is registered: a
        // thumbnail can only come from the cache.
        let mut cache = Kept::default();
        cache
            .thumbs
            .insert(key("/a.mp4", 1_000_000), gray(10, 90, 160));
        cache
            .thumbs
            .insert(key("/a.mp4", 5_000_000), gray(50, 90, 160));
        let (loads, keeps) = (Arc::clone(&cache.loads), Arc::clone(&cache.keeps));
        let answered = Arc::new(Mutex::new(0_usize));
        let count = Arc::clone(&answered);
        let thumbnails =
            Thumbnails::start_with(ReaderFactory::default(), Some(Box::new(cache)), move || {
                *count.lock().unwrap() += 1;
            });
        assert!(thumbnails.nearest(&key("/a.mp4", 0)).is_none());
        thumbnails.want([
            key("/a.mp4", 1_000_000),
            key("/a.mp4", 5_000_000),
            key("/a.mp4", 9_000_000),
        ]);
        settle(&thumbnails, &answered, 3);
        assert_eq!(
            thumbnails
                .get(&key("/a.mp4", 1_000_000))
                .map(|thumb| thumb.rgba[0]),
            Some(10)
        );
        assert_eq!(
            thumbnails
                .get(&key("/a.mp4", 5_000_000))
                .map(|thumb| thumb.rgba[0]),
            Some(50)
        );
        // The one the cache does not hold needs the file, which is not
        // there: it fails, and nothing is kept for it.
        assert!(thumbnails.get(&key("/a.mp4", 9_000_000)).is_none());
        assert_eq!(loads.lock().unwrap().len(), 3);
        assert!(keeps.lock().unwrap().is_empty());
        // The tile's shape is known from the thumbnail, the file unopened.
        assert_eq!(thumbnails.shape(Path::new("/a.mp4")), Some((90, 160)));

        // A stored thumbnail is not asked of the cache again, nor a failed one.
        thumbnails.want([key("/a.mp4", 1_000_000), key("/a.mp4", 9_000_000)]);
        assert_eq!(thumbnails.pending(), 0);
        assert_eq!(loads.lock().unwrap().len(), 3);

        // A tile still waiting borrows the stored thumbnail closest in time
        // of its own file, before or after, and none of another file.
        let near = |time: i64| {
            thumbnails
                .nearest(&key("/a.mp4", time))
                .map(|thumb| thumb.rgba[0])
        };
        assert_eq!(near(0), Some(10));
        assert_eq!(near(2_900_000), Some(10));
        assert_eq!(near(3_100_000), Some(50));
        assert_eq!(near(5_000_000), Some(50));
        assert_eq!(near(99_000_000), Some(50));
        assert!(thumbnails.nearest(&key("/b.mp4", 1_000_000)).is_none());
    }

    /// Draws the files named `.glb`, all but one, and counts, the times it
    /// was told to rest too.
    #[derive(Default)]
    struct Draws(Mutex<Vec<ThumbKey>>, Mutex<usize>);

    impl ThumbDrawer for Draws {
        fn draws(&self, path: &Path) -> bool {
            path.extension().is_some_and(|end| end == "glb")
        }

        fn draw(&self, key: &ThumbKey) -> Option<Thumb> {
            self.0.lock().unwrap().push(key.clone());
            (key.path != Path::new("/broken.glb")).then(|| gray(70, 240, 160))
        }

        fn rest(&self) {
            *self.1.lock().unwrap() += 1;
        }
    }

    #[test]
    fn a_drawer_rests_once_after_its_last_picture_also_while_paused() {
        let drawer = Arc::new(Draws::default());
        let answered = Arc::new(Mutex::new(0_usize));
        let count = Arc::clone(&answered);
        let thumbnails = Thumbnails::start_resting(
            ReaderFactory::default(),
            None,
            Some(drawer.clone()),
            Duration::from_millis(100),
            move || *count.lock().unwrap() += 1,
        );
        let rests = || *drawer.1.lock().unwrap();
        let rested = |times: usize| {
            let until = Instant::now() + Duration::from_secs(10);
            while rests() < times && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(1));
            }
            // And no more than that.
            std::thread::sleep(Duration::from_millis(250));
            assert_eq!(rests(), times);
        };
        // A file that is not drawn gives it nothing to rest from.
        thumbnails.want([key("/a.mp4", 0)]);
        settle(&thumbnails, &answered, 1);
        rested(0);
        thumbnails.want([key("/car.glb", 0)]);
        settle(&thumbnails, &answered, 2);
        rested(1);
        thumbnails.want([key("/van.glb", 0)]);
        settle(&thumbnails, &answered, 3);
        thumbnails.set_paused(true);
        thumbnails.want([key("/bus.glb", 0)]);
        rested(2);
        // It draws again afterwards.
        thumbnails.set_paused(false);
        settle(&thumbnails, &answered, 4);
        assert!(thumbnails.get(&key("/bus.glb", 0)).is_some());
    }

    #[test]
    fn a_drawn_thumbnail_is_kept_like_a_decoded_one_and_never_opens_its_file() {
        // No file is at these paths, so a reader would refuse them.
        let cache = Kept::default();
        let (loads, keeps) = (Arc::clone(&cache.loads), Arc::clone(&cache.keeps));
        let drawer = Arc::new(Draws::default());
        let answered = Arc::new(Mutex::new(0_usize));
        let count = Arc::clone(&answered);
        let thumbnails = Thumbnails::start_drawing(
            ReaderFactory::default(),
            Some(Box::new(cache)),
            Some(drawer.clone()),
            move || *count.lock().unwrap() += 1,
        );
        assert!(thumbnails.draws(Path::new("/car.glb")));
        assert!(!thumbnails.draws(Path::new("/a.mp4")));
        let keys = [key("/car.glb", 0), key("/a.mp4", 0), key("/broken.glb", 0)];
        thumbnails.want(keys.clone());
        settle(&thumbnails, &answered, 3);
        let car = thumbnails.get(&keys[0]).unwrap();
        assert_eq!((car.width, car.height, car.rgba[0]), (240, 160, 70));
        assert_eq!(thumbnails.shape(&keys[0].path), Some((240, 160)));
        assert!(thumbnails.get(&keys[1]).is_none());
        assert!(thumbnails.get(&keys[2]).is_none());
        assert_eq!(loads.lock().unwrap().len(), 3);
        assert_eq!(*keeps.lock().unwrap(), [keys[0].clone()]);
        assert_eq!(drawer.0.lock().unwrap().len(), 2);
        // Neither the one that is stored nor the one that failed is drawn
        // again by the next ask.
        thumbnails.want(keys);
        assert_eq!(thumbnails.pending(), 0);
    }

    #[test]
    fn a_drawn_thumbnail_the_cache_has_is_not_drawn() {
        let mut cache = Kept::default();
        cache.thumbs.insert(key("/car.glb", 0), gray(30, 240, 160));
        let drawer = Arc::new(Draws::default());
        let answered = Arc::new(Mutex::new(0_usize));
        let count = Arc::clone(&answered);
        let thumbnails = Thumbnails::start_drawing(
            ReaderFactory::default(),
            Some(Box::new(cache)),
            Some(drawer.clone()),
            move || *count.lock().unwrap() += 1,
        );
        thumbnails.want([key("/car.glb", 0)]);
        settle(&thumbnails, &answered, 1);
        assert_eq!(thumbnails.get(&key("/car.glb", 0)).unwrap().rgba[0], 30);
        assert_eq!(thumbnails.shape(Path::new("/car.glb")), Some((240, 160)));
        assert!(drawer.0.lock().unwrap().is_empty());
    }

    #[test]
    fn a_thumbnail_dropped_for_room_is_no_longer_the_nearest() {
        // Each thumbnail is a megabyte, so the store holds 96 of them.
        let mut cache = Kept::default();
        let asks: Vec<ThumbKey> = (0..120)
            .map(|index| key("/a.mp4", index * 1_000_000))
            .collect();
        for ask in &asks {
            cache.thumbs.insert(ask.clone(), gray(7, 512, 512));
        }
        let answered = Arc::new(Mutex::new(0_usize));
        let count = Arc::clone(&answered);
        let thumbnails =
            Thumbnails::start_with(ReaderFactory::default(), Some(Box::new(cache)), move || {
                *count.lock().unwrap() += 1;
            });
        // Asked for in turn, as a timeline scrolled along them does.
        for (at, asks) in asks.chunks(60).enumerate() {
            thumbnails.want(asks.to_vec());
            settle(&thumbnails, &answered, (at + 1) * 60);
        }
        let stored = asks
            .iter()
            .filter(|ask| thumbnails.get(ask).is_some())
            .count();
        assert_eq!(stored, MAX_THUMB_BYTES / (512 * 512 * 4));
        // Every answer of `nearest` is a thumbnail that is still stored.
        let state = thumbnails.shared.lock();
        let times = &state.times[Path::new("/a.mp4")];
        assert_eq!(times.len(), stored);
        assert!(
            times
                .iter()
                .all(|time| state.stored.get(&key("/a.mp4", *time)).is_some())
        );
    }

    #[test]
    fn tiles_in_view_past_the_room_are_left_out_and_not_made_in_turns() {
        // Each thumbnail is a megabyte: 96 of the 150 in view fit.
        let mut cache = Kept::default();
        let loads = Arc::clone(&cache.loads);
        let asks: Vec<ThumbKey> = (0..150)
            .map(|index| key("/a.mp4", index * 1_000_000))
            .collect();
        for ask in &asks {
            cache.thumbs.insert(ask.clone(), gray(7, 512, 512));
        }
        let thumbnails =
            Thumbnails::start_with(ReaderFactory::default(), Some(Box::new(cache)), || {});
        // Asked four times a second, as a phone does while a tile waits.
        let poll = || {
            let until = Instant::now() + Duration::from_secs(30);
            loop {
                thumbnails.want(asks.clone());
                let settled =
                    |ask: &ThumbKey| thumbnails.get(ask).is_some() || thumbnails.left_out(ask);
                if asks.iter().all(settled) {
                    return loads.lock().unwrap().len();
                }
                assert!(Instant::now() < until, "the tiles never settle");
                std::thread::sleep(Duration::from_millis(2));
            }
        };
        let made = poll();
        assert!((96..=97).contains(&made), "{made} were made");
        assert!(asks[..96].iter().all(|ask| thumbnails.get(ask).is_some()));
        // Shown on, nothing more is made.
        assert_eq!(poll(), made);
    }

    #[test]
    fn a_tall_picture_shrinks_to_the_thumb_height_and_keeps_its_shape() {
        assert_eq!(thumb_size(1920, 1080, THUMB_HEIGHT), Some((284, 160)));
        assert_eq!(thumb_size(720, 1280, THUMB_HEIGHT), Some((90, 160)));
        assert_eq!(thumb_size(40, 20, THUMB_HEIGHT), Some((40, 20)));
        assert_eq!(thumb_size(0, 20, THUMB_HEIGHT), None);
    }

    #[test]
    fn larger_frames_keep_their_shape_and_a_bad_ask_is_refused() {
        // A frame may be asked for larger than a thumbnail; a picture
        // smaller than the ask keeps its own size.
        assert_eq!(thumb_size(1920, 1080, 360), Some((640, 360)));
        assert_eq!(thumb_size(1080, 1920, 360), Some((203, 360)));
        assert_eq!(thumb_size(320, 180, 360), Some((320, 180)));

        let factory = ReaderFactory::new();
        let missing = std::env::temp_dir().join("cutlass-engine-no-such-clip.mov");
        let times = |count: usize| vec![Micros(0); count];
        // Too many pictures, no rows, or too many rows: refused before the
        // file is opened.
        for (count, rows) in [(MAX_FRAMES + 1, 360), (1, 0), (1, MAX_FRAME_ROWS + 1)] {
            assert!(matches!(
                frames_of(&factory, &missing, &times(count), rows),
                Err(EngineError::Window)
            ));
        }
        // A file that is not there is an error, not an empty list.
        assert!(frames_of(&factory, &missing, &times(2), 360).is_err());
    }

    #[test]
    fn a_planar_picture_is_averaged_then_converted() {
        // 4x2, left half white, right half black, no color.
        let (width, height) = (4, 2);
        let mut bytes = vec![235, 235, 16, 16, 235, 235, 16, 16];
        bytes.extend([128, 128, 128, 128]);
        let studio = Swing::of(ColorMatrix::Unspecified, ColorRange::Unspecified).expect("709");
        let thumb = shrink_yuv(width, height, &bytes, (4, 2), studio).expect("thumb");
        assert_eq!((thumb.width, thumb.height), (4, 2));
        assert_eq!(&thumb.rgba[..4], &[255, 255, 255, 255]);
        assert_eq!(&thumb.rgba[8..12], &[0, 0, 0, 255]);
        assert!(shrink_yuv(width, height, &bytes[..10], (4, 2), studio).is_none());
    }

    #[test]
    fn a_thumb_converts_with_the_streams_matrix_and_range() {
        // BT.601 studio-swing red, (Y, Cb, Cr) = (81, 90, 240), reads as red
        // in BT.601 and not in BT.709.
        let bt601 = Swing::of(ColorMatrix::Bt601, ColorRange::Limited).expect("601");
        let bt709 = Swing::of(ColorMatrix::Bt709, ColorRange::Limited).expect("709");
        let red = bt601.rgba(81, 90, 240);
        assert!(red[0] >= 253 && red[1] <= 2 && red[2] <= 2, "{red:?}");
        let off = bt709.rgba(81, 90, 240);
        assert!(off[1] > 20, "{off:?}");
        // Full swing: 0 is black and 255 white, not crushed and clipped.
        let full = Swing::of(ColorMatrix::Bt709, ColorRange::Full).expect("full");
        assert_eq!(full.rgba(255, 128, 128), [255, 255, 255, 255]);
        assert_eq!(full.rgba(128, 128, 128), [128, 128, 128, 255]);
        assert_eq!(bt709.rgba(128, 128, 128), [130, 130, 130, 255]);
        // BT.2020 has its own weights, and a matrix with none is left to the
        // full conversion.
        assert_ne!(
            Swing::of(ColorMatrix::Bt2020, ColorRange::Limited),
            Some(bt709)
        );
        assert!(Swing::of(ColorMatrix::Ycgco, ColorRange::Full).is_none());
        // The shrink reads them from the frame.
        let mut bytes = vec![81; 16];
        bytes.extend([90; 4]);
        bytes.extend([240; 4]);
        let frame = DecodedFrame::Coded {
            width: 4,
            height: 4,
            pixel: PixelFormat::Yuv420p,
            primaries: cutlass_codec::access::ColorPrimaries::Bt601,
            transfer: cutlass_codec::access::Transfer::Bt709,
            matrix: ColorMatrix::Bt601,
            range: ColorRange::Limited,
            bytes: Arc::new(bytes),
        };
        let thumb = shrink(&frame, DisplayQuarter::Zero, 2).expect("thumb");
        assert_eq!(&thumb.rgba[..4], &red);
    }

    #[test]
    fn a_quarter_turn_stands_the_thumb_up() {
        // 2x1: red then blue. Turned clockwise, red is on top.
        let flat = Thumb {
            width: 2,
            height: 1,
            rgba: vec![255, 0, 0, 255, 0, 0, 255, 255],
        };
        let up = turn(flat.clone(), DisplayQuarter::Clockwise90);
        assert_eq!((up.width, up.height), (1, 2));
        assert_eq!(up.rgba, [255, 0, 0, 255, 0, 0, 255, 255]);
        let down = turn(flat.clone(), DisplayQuarter::Clockwise270);
        assert_eq!(down.rgba, [0, 0, 255, 255, 255, 0, 0, 255]);
        assert_eq!(turn(flat.clone(), DisplayQuarter::Zero), flat);
        // A sideways 1280x720 file stands 160 rows tall.
        let (up_w, up_h) = upright(1280, 720, DisplayQuarter::Clockwise90);
        assert_eq!(thumb_size(up_w, up_h, THUMB_HEIGHT), Some((90, 160)));
    }

    #[test]
    fn an_average_covers_the_whole_block() {
        let plane = [0, 100, 200, 60];
        assert_eq!(average(&plane, (4, 1), 1, 0, (0, 0), (2, 1)), 50);
        assert_eq!(average(&plane, (4, 1), 1, 0, (1, 0), (2, 1)), 130);
    }

    fn ask(path: &str, time: i64) -> ThumbKey {
        ThumbKey {
            path: PathBuf::from(path),
            time: Micros(time),
        }
    }

    #[test]
    fn asks_are_taken_in_runs_that_share_a_seek() {
        // Nearest the playhead first, as a timeline asks.
        let mut wanted: VecDeque<ThumbKey> = [5, 6, 4, 7, 3, 8, 2, 9, 1]
            .into_iter()
            .map(|second| ask("a.mp4", second * 500_000))
            .collect();
        wanted.push_back(ask("b.mp4", 2_500_000));
        let mut last = None;
        let mut order = Vec::new();
        while let Some(key) = next_ask(&mut wanted, last.as_ref()) {
            order.push((
                key.path.to_string_lossy().into_owned(),
                key.time.0 / 500_000,
            ));
            last = Some(key);
        }
        let seconds: Vec<i64> = order.iter().map(|(_, time)| *time).collect();
        // Back a run from the first ask, then on through the rest.
        assert_eq!(seconds, [1, 2, 3, 4, 5, 6, 7, 8, 9, 5]);
        assert_eq!(order.last().map(|(path, _)| path.as_str()), Some("b.mp4"));
        assert!(next_ask(&mut VecDeque::new(), None).is_none());
    }

    #[test]
    fn a_far_ask_starts_a_new_run_from_the_most_wanted() {
        let mut wanted: VecDeque<ThumbKey> = [ask("a.mp4", 10_000_000), ask("a.mp4", 0)].into();
        let last = ask("a.mp4", 4_000_000);
        let first = next_ask(&mut wanted, Some(&last)).unwrap();
        assert_eq!(first.time, Micros(10_000_000));
    }

    #[test]
    fn the_ask_being_decoded_is_not_asked_again_and_a_restore_is_kept_once() {
        let thumbs = Thumbnails::start(ReaderFactory::new(), || {});
        thumbs.set_paused(true);
        let (busy, other) = (key("/a.mp4", 0), key("/a.mp4", 1_000_000));
        thumbs.shared.lock().decoding = Some(busy.clone());
        thumbs.want([busy.clone(), other.clone()]);
        assert_eq!(thumbs.shared.lock().wanted, [other]);
        // Storing the same key twice leaves one entry in the order, so the
        // eviction does not drop it while it is still the newest.
        let mut state = thumbs.shared.lock();
        state.store(busy.clone(), gray(1, 2, 2));
        state.store(key("/a.mp4", 2_000_000), gray(2, 2, 2));
        state.store(busy.clone(), gray(3, 2, 2));
        assert_eq!(state.stored.keys(), [key("/a.mp4", 2_000_000), busy]);
        assert_eq!(state.stored.bytes(), 2 * 16);
    }

    #[test]
    fn a_failed_thumbnail_is_asked_again_after_the_wait() {
        let thumbs = Thumbnails::start(ReaderFactory::new(), || {});
        thumbs.set_paused(true);
        let missing = key("/nowhere/missing.mp4", 0);
        thumbs
            .shared
            .lock()
            .failed
            .insert(missing.clone(), Instant::now());
        thumbs.want([missing.clone()]);
        assert_eq!(thumbs.pending(), 0);
        let long_ago = Instant::now()
            .checked_sub(RETRY_AFTER + Duration::from_secs(1))
            .expect("clock");
        thumbs
            .shared
            .lock()
            .failed
            .insert(missing.clone(), long_ago);
        thumbs.want([missing]);
        assert_eq!(thumbs.pending(), 1);
    }

    #[test]
    fn a_missing_file_fails_once_and_is_not_asked_again() {
        let (sender, receiver) = std::sync::mpsc::channel();
        let thumbs = Thumbnails::start(ReaderFactory::new(), move || {
            let _ = sender.send(());
        });
        let key = ThumbKey {
            path: PathBuf::from("/nowhere/missing.mp4"),
            time: Micros(0),
        };
        thumbs.want([key.clone(), key.clone()]);
        receiver
            .recv_timeout(Duration::from_secs(5))
            .expect("the worker answered");
        assert!(thumbs.get(&key).is_none());
        // It says so, and that it is not left out for want of room.
        assert!(thumbs.failed(&key) && !thumbs.left_out(&key));
        thumbs.want([key.clone()]);
        assert_eq!(thumbs.pending(), 0);
        assert!(thumbs.failed(&key));
        // Asked for again after the wait, it is on its way once more.
        thumbs.set_paused(true);
        let long_ago = Instant::now()
            .checked_sub(RETRY_AFTER + Duration::from_secs(1))
            .expect("clock");
        thumbs.shared.lock().failed.insert(key.clone(), long_ago);
        thumbs.want([key.clone()]);
        assert!(!thumbs.failed(&key));
    }

    #[test]
    fn a_paused_store_keeps_its_asks() {
        let thumbs = Thumbnails::start(ReaderFactory::new(), || {});
        thumbs.set_paused(true);
        let key = ThumbKey {
            path: PathBuf::from("/nowhere/missing.mp4"),
            time: Micros(0),
        };
        thumbs.want([key]);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(thumbs.pending(), 1);
    }
}
