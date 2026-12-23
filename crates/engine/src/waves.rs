//! Timeline waveforms, read on their own thread.
//!
//! A file's peaks are the loudest sample, across every channel, in each
//! [`BUCKETS_PER_SECOND`] slice of its audio, counted from the first decoded
//! sample. The worker reads one file start to end and publishes what it has
//! every [`PUBLISH_SECONDS`] of audio, so a long file draws as it is read.
//! A lookup never reads and never waits. While paused the worker stops
//! between buffers, so playback keeps the decoder to itself.
//!
//! Each ask names every file whose waveform the timeline shows, those read
//! already too, so reading one never drops another that is in view.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use cutlass_codec::access::Pcm;
use cutlass_model::Micros;

use crate::error::EngineError;
use crate::kept::Kept;
use crate::reader::ReaderFactory;

/// Peak buckets in one second of audio.
pub const BUCKETS_PER_SECOND: u32 = 100;

/// Seconds of audio read between two publishes of a file's peaks.
const PUBLISH_SECONDS: u32 = 10;

/// Bytes of peaks kept at once, 46 hours of sound however many files it is
/// in. Past this the oldest file out of view is dropped, and files in view
/// that do not fit are left without a waveform rather than read in turns.
const MAX_PEAK_BYTES: usize = 64 << 20;

/// How long a file that failed is left alone before an ask tries it again:
/// long enough that a broken file is not reread every frame, short enough
/// that one still being written or copied in draws once it is whole.
const RETRY_AFTER: Duration = Duration::from_secs(30);

/// A file's peaks, 0 to 1, one per bucket.
#[derive(Clone, Debug, PartialEq)]
pub struct Peaks {
    pub levels: Vec<f32>,
    /// The whole file has been read.
    pub complete: bool,
}

impl Peaks {
    /// The loudest level from `from` up to `to`, source time. A span inside
    /// one bucket reads that bucket. Past what was read is silence.
    #[must_use]
    pub fn level(&self, from: Micros, to: Micros) -> f32 {
        let bucket = |time: Micros| {
            usize::try_from(time.0.max(0).saturating_mul(i64::from(BUCKETS_PER_SECOND)) / 1_000_000)
                .unwrap_or(usize::MAX)
        };
        let (first, last) = (bucket(from.min(to)), bucket(from.max(to)));
        self.levels
            .get(first..=last.min(self.levels.len().saturating_sub(1)))
            .map_or(0.0, |span| span.iter().copied().fold(0.0, f32::max))
    }

    /// The loudest level in each of `columns` equal spans of `duration`, the
    /// file's length in microseconds. Without a length, the peaks say how
    /// long the file is. Past what was read is silence.
    #[must_use]
    pub fn spread(&self, duration: i64, columns: usize) -> Vec<f32> {
        let length = if duration > 0 {
            duration
        } else {
            i64::try_from(self.levels.len())
                .unwrap_or(i64::MAX)
                .saturating_mul(1_000_000)
                / i64::from(BUCKETS_PER_SECOND)
        };
        let count = i64::try_from(columns.max(1)).unwrap_or(i64::MAX);
        (0..count)
            .map(|column| {
                let from = Micros(length.saturating_mul(column) / count);
                let to = Micros((length.saturating_mul(column + 1) / count - 1).max(from.0));
                self.level(from, to)
            })
            .collect()
    }
}

/// The waveform store and the thread that fills it.
pub struct Waveforms {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
}

struct Shared {
    state: Mutex<State>,
    wake: Condvar,
}

struct State {
    stored: Kept<PathBuf, Arc<Peaks>>,
    wanted: VecDeque<PathBuf>,
    /// When each file last failed to read.
    failed: HashMap<PathBuf, Instant>,
    /// The file the worker is reading now.
    reading: Option<PathBuf>,
    paused: bool,
    closed: bool,
}

impl State {
    fn holding(bytes: usize) -> Self {
        Self {
            stored: Kept::new(usize::MAX, bytes),
            wanted: VecDeque::new(),
            failed: HashMap::new(),
            reading: None,
            paused: false,
            closed: false,
        }
    }

    /// Store `peaks` for `path`, and ask no more for files the store has no
    /// room for beside those wanted more.
    fn keep(&mut self, path: &Path, peaks: Peaks) {
        let bytes = peaks.levels.len().saturating_mul(size_of::<f32>());
        self.stored
            .store(path.to_path_buf(), Arc::new(peaks), bytes);
        let Self { stored, wanted, .. } = self;
        wanted.retain(|path| !stored.left_out(path));
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Wait out a pause. False once the store is closing.
    fn resume(&self) -> bool {
        let mut state = self.lock();
        while state.paused && !state.closed {
            state = self
                .wake
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        !state.closed
    }
}

impl Waveforms {
    /// Start the worker. `ready` runs on the worker after each publish, so
    /// the caller can draw again.
    pub fn start(factory: ReaderFactory, ready: impl Fn() + Send + 'static) -> Self {
        Self::start_holding(MAX_PEAK_BYTES, factory, ready)
    }

    /// [`Self::start`], keeping at most `bytes` of peaks.
    fn start_holding(
        bytes: usize,
        factory: ReaderFactory,
        ready: impl Fn() + Send + 'static,
    ) -> Self {
        let shared = Arc::new(Shared {
            state: Mutex::new(State::holding(bytes)),
            wake: Condvar::new(),
        });
        let worker = {
            let shared = Arc::clone(&shared);
            std::thread::Builder::new()
                .name("cutlass-waveforms".to_owned())
                .spawn(move || work(&shared, &factory, &ready))
                .ok()
        };
        Self { shared, worker }
    }

    /// The peaks read so far for `path`. This never reads.
    #[must_use]
    pub fn get(&self, path: &Path) -> Option<Arc<Peaks>> {
        self.shared.lock().stored.get(path).cloned()
    }

    /// Whether `path` was named by the last ask and has no room beside the
    /// files wanted more, so its peaks are not coming.
    #[must_use]
    pub fn left_out(&self, path: &Path) -> bool {
        let state = self.shared.lock();
        state.stored.left_out(path) && state.reading.as_deref() != Some(path)
    }

    /// Whether the last read of `path` failed, so no more of its peaks are
    /// coming until an ask after [`RETRY_AFTER`] tries it again. A shell
    /// that asks again while a file is on its way stops for this one.
    #[must_use]
    pub fn failed(&self, path: &Path) -> bool {
        self.shared.lock().failed.contains_key(path)
    }

    /// Show the waveforms of `paths`, every file in view, most wanted first,
    /// and read those that are missing. The asks replace the earlier ones. A
    /// file read to its end or being read is not read again; one whose read
    /// stopped part way is; one that failed is once [`RETRY_AFTER`] has
    /// passed. A file named here stays while those before it leave it room.
    pub fn want(&self, paths: impl IntoIterator<Item = PathBuf>) {
        let now = Instant::now();
        let mut state = self.shared.lock();
        let view: Vec<PathBuf> = paths.into_iter().collect();
        state.stored.look(view.clone());
        let mut seen = HashSet::new();
        state
            .failed
            .retain(|_, when| now.duration_since(*when) < RETRY_AFTER);
        let wanted: VecDeque<PathBuf> = view
            .into_iter()
            .filter(|path| {
                !state.stored.get(path).is_some_and(|peaks| peaks.complete)
                    && !state.stored.left_out(path)
                    && !state.failed.contains_key(path)
                    && state.reading.as_ref() != Some(path)
            })
            .filter(|path| seen.insert(path.clone()))
            .collect();
        state.wanted = wanted;
        drop(state);
        self.shared.wake.notify_all();
    }

    /// Stop reading between buffers, or carry on.
    pub fn set_paused(&self, paused: bool) {
        self.shared.lock().paused = paused;
        self.shared.wake.notify_all();
    }
}

impl Drop for Waveforms {
    fn drop(&mut self) {
        self.shared.lock().closed = true;
        self.shared.wake.notify_all();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn work(shared: &Shared, factory: &ReaderFactory, ready: &dyn Fn()) {
    loop {
        let path = {
            let mut state = shared.lock();
            loop {
                if state.closed {
                    return;
                }
                if !state.paused
                    && let Some(path) = state.wanted.pop_front()
                {
                    state.reading = Some(path.clone());
                    break path;
                }
                state = shared
                    .wake
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        };
        let publish = |peaks: Peaks| {
            let mut state = shared.lock();
            state.keep(&path, peaks);
            drop(state);
            ready();
        };
        let read = read_peaks(factory, &path, shared, &publish);
        let mut state = shared.lock();
        state.reading = None;
        if read.is_err() {
            // What was read before the error stays drawn; the rest is asked
            // for again after the wait.
            state.failed.insert(path, Instant::now());
            drop(state);
            ready();
        }
    }
}

/// Read `path` start to end, publishing its peaks as they grow.
fn read_peaks(
    factory: &ReaderFactory,
    path: &Path,
    shared: &Shared,
    publish: &dyn Fn(Peaks),
) -> Result<(), EngineError> {
    let mut media = factory.open(path)?;
    let mut folder = Folder::default();
    let mut last_publish = 0_u64;
    while shared.resume() {
        let Some(ready) = media.pull_audio()? else {
            folder.finish();
            folder.levels.shrink_to_fit();
            publish(Peaks {
                levels: folder.levels,
                complete: true,
            });
            return Ok(());
        };
        folder.fold(&ready.pcm)?;
        if folder.seconds() >= last_publish + u64::from(PUBLISH_SECONDS) {
            last_publish = folder.seconds();
            publish(Peaks {
                levels: folder.levels.clone(),
                complete: false,
            });
        }
    }
    Ok(())
}

/// Folds decoded buffers into peak buckets.
#[derive(Default)]
struct Folder {
    levels: Vec<f32>,
    /// Microseconds folded at rates before the current one.
    before_us: u64,
    /// Frames folded at the current rate, and that rate.
    frames: u64,
    rate: u32,
    /// The loudest sample of the bucket still filling.
    open: f32,
}

impl Folder {
    fn fold(&mut self, pcm: &Pcm) -> Result<(), EngineError> {
        if pcm.rate == 0 || pcm.layout.is_empty() {
            return Err(EngineError::Layout);
        }
        if self.rate != pcm.rate {
            // A stream that changes rate part way (an AAC switch, a joined
            // recording) keeps its buckets on time: what came before counts
            // as time, and the new rate counts from there.
            self.before_us = self.elapsed_us();
            self.frames = 0;
            self.rate = pcm.rate;
        }
        let channels = pcm.layout.len();
        let level_at = |frame: usize| -> f32 {
            match (pcm.as_f32(), pcm.as_i16()) {
                (Some(samples), _) => samples[frame * channels..(frame + 1) * channels]
                    .iter()
                    .map(|sample| {
                        if sample.is_finite() {
                            sample.abs()
                        } else {
                            0.0
                        }
                    })
                    .fold(0.0, f32::max),
                (None, Some(samples)) => samples[frame * channels..(frame + 1) * channels]
                    .iter()
                    .map(|sample| f32::from(*sample).abs() / 32_768.0)
                    .fold(0.0, f32::max),
                (None, None) => 0.0,
            }
        };
        let frames = usize::try_from(pcm.samples).map_err(|_| EngineError::Layout)?;
        for frame in 0..frames {
            let bucket = self.bucket();
            let bucket = usize::try_from(bucket).map_err(|_| EngineError::Layout)?;
            while self.levels.len() < bucket {
                self.levels.push(self.open.min(1.0));
                self.open = 0.0;
            }
            self.open = self.open.max(level_at(frame));
            self.frames += 1;
        }
        Ok(())
    }

    /// Close the bucket still filling.
    fn finish(&mut self) {
        if self.frames > 0 {
            self.levels.push(self.open.min(1.0));
            self.open = 0.0;
        }
    }

    fn seconds(&self) -> u64 {
        self.elapsed_us() / 1_000_000
    }

    /// Microseconds folded so far, rounded down.
    fn elapsed_us(&self) -> u64 {
        if self.rate == 0 {
            return self.before_us;
        }
        let now = u128::from(self.frames) * 1_000_000 / u128::from(self.rate);
        self.before_us
            .saturating_add(u64::try_from(now).unwrap_or(u64::MAX))
    }

    /// The bucket the next frame falls in.
    fn bucket(&self) -> u64 {
        let rate = u128::from(self.rate.max(1));
        let micros = u128::from(self.before_us) * rate + u128::from(self.frames) * 1_000_000;
        let bucket = micros * u128::from(BUCKETS_PER_SECOND) / (rate * 1_000_000);
        u64::try_from(bucket).unwrap_or(u64::MAX)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_spread_takes_the_loudest_level_in_each_column() {
        let peaks = Peaks {
            levels: vec![0.1, 0.9, 0.2, 0.3, 0.0, 0.5],
            complete: true,
        };
        // 60 ms of sound across three columns, 20 ms each.
        assert_eq!(peaks.spread(60_000, 3), [0.9, 0.3, 0.5]);
        // Without a stored length, the peaks say how long the file is.
        assert_eq!(peaks.spread(0, 2), [0.9, 0.5]);
    }

    use super::*;
    use cutlass_codec::access::ChannelLayout;

    #[test]
    fn buckets_keep_the_loudest_sample_of_any_channel() {
        let mut folder = Folder::default();
        // 200 stereo frames at 10 kHz: two 10 ms buckets of 100 frames.
        let mut samples = vec![0.0_f32; 400];
        samples[10] = -0.5;
        samples[201] = 0.25;
        samples[399] = 0.75;
        let pcm = Pcm::from_f32(10_000, ChannelLayout::stereo(), samples).unwrap();
        folder.fold(&pcm).unwrap();
        folder.finish();
        assert_eq!(folder.levels, [0.5, 0.75]);
    }

    #[test]
    fn a_level_spans_the_buckets_it_covers_and_past_the_end_is_silent() {
        let peaks = Peaks {
            levels: vec![0.1, 0.9, 0.2],
            complete: true,
        };
        assert_eq!(peaks.level(Micros(0), Micros(5_000)), 0.1);
        assert_eq!(peaks.level(Micros(0), Micros(25_000)), 0.9);
        assert_eq!(peaks.level(Micros(20_000), Micros(20_000)), 0.2);
        assert_eq!(peaks.level(Micros(90_000), Micros(95_000)), 0.0);
    }

    #[test]
    fn a_missing_file_fails_and_is_asked_again_only_after_the_wait() {
        let (sender, receiver) = std::sync::mpsc::channel();
        let waves = Waveforms::start(ReaderFactory::new(), move || {
            let _ = sender.send(());
        });
        let path = PathBuf::from("/nowhere/missing.wav");
        waves.want([path.clone()]);
        receiver
            .recv_timeout(Duration::from_secs(5))
            .expect("the worker answered");
        assert!(waves.get(&path).is_none());
        // It says so, and that it is not left out for want of room.
        assert!(waves.failed(&path) && !waves.left_out(&path));
        assert!(!waves.failed(Path::new("/nowhere/unasked.wav")));
        waves.set_paused(true);
        waves.want([path.clone()]);
        assert!(waves.shared.lock().wanted.is_empty());
        assert!(waves.failed(&path));
        // Once the wait has passed, the next ask tries the file again.
        let long_ago = Instant::now()
            .checked_sub(RETRY_AFTER + Duration::from_secs(1))
            .expect("clock");
        waves.shared.lock().failed.insert(path.clone(), long_ago);
        waves.want([path.clone()]);
        // Asked for again, it is on its way once more.
        assert!(!waves.failed(&path));
        assert_eq!(waves.shared.lock().wanted, [path]);
    }

    #[test]
    fn a_part_read_file_is_asked_again_and_a_whole_one_is_not() {
        let waves = Waveforms::start(ReaderFactory::new(), || {});
        waves.set_paused(true);
        let (part, whole) = (PathBuf::from("/a/part.wav"), PathBuf::from("/a/whole.wav"));
        {
            let mut state = waves.shared.lock();
            let peaks = |complete| Peaks {
                levels: vec![0.5],
                complete,
            };
            state.keep(&part, peaks(false));
            state.keep(&whole, peaks(true));
        }
        waves.want([whole, part.clone()]);
        assert_eq!(waves.shared.lock().wanted, [part]);
    }

    /// Ask for `paths` as a phone does, four times a second, until every
    /// one is read or left out. Answers how many reads ended.
    fn poll(waves: &Waveforms, paths: &[PathBuf], reads: &std::sync::atomic::AtomicUsize) -> usize {
        let settled = |path: &PathBuf| {
            waves.get(path).is_some_and(|peaks| peaks.complete) || waves.left_out(path)
        };
        let before = reads.load(std::sync::atomic::Ordering::SeqCst);
        let until = Instant::now() + Duration::from_secs(30);
        loop {
            waves.want(paths.to_vec());
            if paths.iter().all(settled) {
                return reads.load(std::sync::atomic::Ordering::SeqCst) - before;
            }
            assert!(Instant::now() < until, "the waveforms never settle");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// `count` files of a tenth of a second of sound, ten buckets each.
    fn tones(name: &str, count: usize) -> (PathBuf, Vec<PathBuf>) {
        let folder =
            std::env::temp_dir().join(format!("cutlass-waves-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let mut wave = b"RIFF".to_vec();
        wave.extend_from_slice(&(36 + 1600_u32).to_le_bytes());
        wave.extend_from_slice(b"WAVEfmt ");
        for word in [16_u32, 0x0001_0001, 8_000, 16_000, 0x0010_0002] {
            wave.extend_from_slice(&word.to_le_bytes());
        }
        wave.extend_from_slice(b"data");
        wave.extend_from_slice(&1600_u32.to_le_bytes());
        wave.extend(std::iter::repeat_n([0_u8, 0x40], 800).flatten());
        let paths = (0..count)
            .map(|index| {
                let path = folder.join(format!("{index}.wav"));
                std::fs::write(&path, &wave).unwrap();
                path
            })
            .collect();
        (folder, paths)
    }

    fn counting(bytes: usize) -> (Waveforms, Arc<std::sync::atomic::AtomicUsize>) {
        let reads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count = Arc::clone(&reads);
        let waves = Waveforms::start_holding(bytes, crate::tests::sound_readers(), move || {
            count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });
        (waves, reads)
    }

    #[test]
    fn every_file_in_view_is_read_once_however_many_there_are() {
        let (folder, paths) = tones("many", 200);
        let (waves, reads) = counting(MAX_PEAK_BYTES);
        assert_eq!(poll(&waves, &paths, &reads), 200);
        assert!(paths.iter().all(|path| waves.get(path).is_some()));
        assert_eq!(poll(&waves, &paths, &reads), 0);
        let _ = std::fs::remove_dir_all(folder);
    }

    #[test]
    fn files_in_view_past_the_room_are_left_out_and_not_read_in_turns() {
        let (folder, paths) = tones("room", 40);
        // Room for twelve files of ten buckets.
        let (waves, reads) = counting(12 * 10 * 4);
        let read = poll(&waves, &paths, &reads);
        assert!((12..=13).contains(&read), "{read} files were read");
        // The most wanted are the ones that show.
        assert!(paths[..12].iter().all(|path| waves.get(path).is_some()));
        assert!(paths[12..].iter().all(|path| waves.left_out(path)));
        assert_eq!(poll(&waves, &paths, &reads), 0);
        // What comes into view takes the room of what left it.
        assert!(poll(&waves, &paths[20..32], &reads) <= 13);
        assert!(paths[20..32].iter().all(|path| waves.get(path).is_some()));
        let _ = std::fs::remove_dir_all(folder);
    }

    #[test]
    fn a_rate_change_keeps_the_buckets_on_time() {
        let mut folder = Folder::default();
        // 15 ms at 10 kHz, then 15 ms at 20 kHz, a sound in each half's
        // last millisecond: buckets 1 and 2 of three 10 ms buckets.
        let mut first = vec![0.0_f32; 150];
        first[140] = 0.5;
        let mut second = vec![0.0_f32; 300];
        second[290] = 0.75;
        folder
            .fold(&Pcm::from_f32(10_000, ChannelLayout::mono(), first).unwrap())
            .unwrap();
        folder
            .fold(&Pcm::from_f32(20_000, ChannelLayout::mono(), second).unwrap())
            .unwrap();
        folder.finish();
        assert_eq!(folder.levels, [0.0, 0.5, 0.75]);
        assert_eq!(folder.elapsed_us(), 30_000);
        // A time far past any file does not overflow.
        let peaks = Peaks {
            levels: vec![0.1],
            complete: true,
        };
        assert_eq!(peaks.level(Micros(i64::MAX - 1), Micros(i64::MAX)), 0.0);
    }
}
