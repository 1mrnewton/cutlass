//! PCM for one media segment at one timeline time.
//!
//! A clip at the mix's rate and its own speed is handed over as the file
//! holds it. Any other is brought to the mix's rate and the clip's speed
//! here, by a [`Stream`] that runs on from one window to the next of the
//! same clip and is given the clip's sound either side of the window: the
//! mix asks for a video frame of sound at a time, and a stretch started
//! again at every frame jumps there. The mix applies volume and fades. A clip with a changed voice is changed here, on its own sound
//! before its speed: a [`Voice`] runs on from one window to the next of the
//! same clip, and one that starts mid-clip first hears the sound just
//! before, so playback and export hear the same voice wherever they start. A muted track never reaches this module. A path that leaves the
//! project folder is not opened. A missing file is a hole the playback clock
//! skips.

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};

use cutlass_audio::{Stream, StreamWindow, Voice, downmix, reach};
use cutlass_codec::access::{ChannelLayout, Pcm};
use cutlass_engine::{
    ClipPcm, EngineError, MapError, MapSpeed, Media, ReaderFactory, map_timeline, mean_speed,
    media_path, placement_of,
};
use cutlass_model::{Draft, DraftId, Micros, Segment, SegmentId, VoiceChange};

use crate::AudioError;
use crate::nest_sound::{self, Flip, Nests};

/// Source frames one preview window may ask a file for.
const MAX_SOURCE_FRAMES: u32 = 480_000;

/// Frames a window's reach has to spare before the first its filter reads:
/// [`reach`] asks for two more. A tape handed on from the piece before a
/// cut may start that much after the window's own first frame, as the
/// piece's place in the file is rounded and the tape's is not.
const SPARE_FRAMES: i64 = 2;

/// Files kept open at once. One more closes the file read longest ago,
/// which opens again if it is read again: an export is one revision from
/// end to end, and a project of hundreds of sound files would otherwise
/// pass the files a process may hold open, after which a clip that does
/// not open is silence.
const MAX_OPEN: usize = 64;

/// What [`Heard::clip`] needs from the mix.
pub struct ClipAsk<'a> {
    pub readers: &'a ReaderFactory,
    pub draft: &'a Draft,
    pub revision: u64,
    pub segment: &'a SegmentId,
    pub time: Micros,
    pub frames: u32,
    pub rate: u32,
    pub root: Option<&'a Path>,
}

/// Open audio files, by path.
///
/// A file stays open from one draft revision to the next: it reads the same
/// sound whatever the draft says. A new revision drops a file that changed
/// on disk, and at most [`MAX_OPEN`] are open at any time.
pub struct Heard {
    revision: u64,
    bound: bool,
    open: HashMap<String, Media>,
    /// Counts the reads, and the read each open file was last asked at.
    reads: u64,
    read_at: HashMap<String, u64>,
    /// Each clip's running voice, by the use of the clip: its segment id,
    /// after the compound clips gone into to reach it when there are any.
    voices: HashMap<String, Voice>,
    /// Each clip's run of windows at another rate or speed, by the use of
    /// the clip. A compound clip that is on the timeline twice plays the
    /// clips inside it twice, each from its own place.
    tapes: HashMap<String, Tape>,
    /// The compound clips' runs of windows at another speed, for the mix
    /// that is given this reader's clips.
    nests: Nests,
}

impl Default for Heard {
    fn default() -> Self {
        Self::new()
    }
}

impl Heard {
    #[must_use]
    pub fn new() -> Self {
        Self {
            revision: 0,
            bound: false,
            open: HashMap::new(),
            reads: 0,
            read_at: HashMap::new(),
            voices: HashMap::new(),
            tapes: HashMap::new(),
            nests: Nests::new(),
        }
    }

    /// How many files are open.
    #[must_use]
    pub fn open_count(&self) -> usize {
        self.open.len()
    }

    /// Drops every open file.
    pub fn clear(&mut self) {
        self.open.clear();
        self.read_at.clear();
        self.voices.clear();
        self.tapes.clear();
        self.nests.clear();
        self.revision = 0;
        self.bound = false;
    }

    /// The compound clips followed so far at `revision`, taken out for
    /// one [`crate::audio_slice_kept`] whose clips this reader gives.
    /// Hand them back with [`Self::keep_nests`] for the next window.
    pub fn take_nests(&mut self, revision: u64) -> Nests {
        self.prepare(revision);
        std::mem::take(&mut self.nests)
    }

    /// See [`Self::take_nests`].
    pub fn keep_nests(&mut self, nests: Nests) {
        self.nests = nests;
    }

    /// The sound of `ask.segment` for the `ask.frames` samples from
    /// `ask.time` on.
    ///
    /// A clip at the mix's rate and its own speed is the file's frames
    /// ([`ClipPcm::Ready`]). Any other is those samples themselves, at the
    /// mix's rate and the clip's speed ([`ClipPcm::Timed`]), joined to the
    /// window asked before when this one follows it. A file that cannot be
    /// opened is [`ClipPcm::Missing`].
    pub fn clip(&mut self, ask: ClipAsk<'_>) -> Result<ClipPcm, AudioError> {
        if ask.rate == 0 {
            return Err(AudioError::NoClock);
        }
        if ask.frames == 0 {
            return Ok(ClipPcm::Missing);
        }
        self.prepare(ask.revision);
        let mut seen = Vec::new();
        let Some((owner, segment)) = find(ask.draft, ask.segment, &mut seen) else {
            return Ok(ClipPcm::Missing);
        };
        let Some(stored) = media_path(owner, segment) else {
            return Ok(ClipPcm::Missing);
        };
        let Some(path) = media_file(ask.root, stored) else {
            return Ok(ClipPcm::Missing);
        };
        let span = i64::try_from(u64::from(ask.frames) * 1_000_000 / u64::from(ask.rate.max(1)))
            .unwrap_or(i64::MAX);
        let Some(mut at) = source_at(owner, segment, ask.time, span) else {
            return Ok(ClipPcm::Missing);
        };
        // Reduce noise and Enhance voice play the clip's cleaned sound once
        // it is made: the same stretch of the file, lined up with it. The
        // voice changer then runs on what is read, so it changes the clean
        // voice rather than the noise around it.
        let path = match crate::clean_voice::cleaned_sound(ask.root, &path, segment) {
            Some((cleaned, held)) if held.start.0 <= at.source.0 && at.source.0 <= held.end().0 => {
                at.shift(held.start);
                cleaned
            }
            _ => path,
        };
        let voices = &mut self.voices;
        let tapes = &mut self.tapes;
        self.reads = self.reads.saturating_add(1);
        let Ok(media) = Self::cached(
            &mut self.open,
            (&mut self.read_at, self.reads),
            ask.readers,
            &path,
        ) else {
            return Ok(ClipPcm::Missing);
        };
        let file_rate = media
            .info()
            .streams
            .iter()
            .find_map(|stream| stream.sample_rate)
            .filter(|rate| *rate > 0)
            .unwrap_or(ask.rate);
        // No frames at all for a window of a sample or two of a slow clip:
        // under half a frame of the file. Its samples are still made where
        // the clip is resampled or stretched.
        let count = source_frames(ask.frames, ask.rate, file_rate, at.speed);
        // The mix says which use of the clip it asks for, and whether that
        // use's windows come last first.
        let (trail, backward) = nest_sound::asked();
        let used = (!trail.is_empty()).then(|| format!("{trail}/{}", ask.segment.as_str()));
        let key = used.as_deref().unwrap_or(ask.segment.as_str());
        if at.read != Read::Silent && (file_rate != ask.rate || at.speed != 1.0) {
            let take = Take {
                key,
                trail: &trail,
                path: &path,
                time: ask.time,
                frames: ask.frames,
                rate: ask.rate,
                backward,
            };
            if let Some(timed) = timed(tapes, voices, media, segment, &at, &take, file_rate) {
                return Ok(ClipPcm::Timed(timed));
            }
        }
        tapes.remove(key);
        if count == 0 {
            return Ok(ClipPcm::Missing);
        }
        let read = heard_frames(media, voices, key, segment, &at, count, file_rate);
        Ok(read.map_or(ClipPcm::Missing, ClipPcm::Ready))
    }

    fn prepare(&mut self, revision: u64) {
        if self.bound && self.revision == revision {
            return;
        }
        self.open.retain(|_, media| media.unchanged());
        self.read_at.retain(|key, _| self.open.contains_key(key));
        // Another revision may play a clip at another speed or from
        // another place in its file.
        self.tapes.clear();
        self.nests.clear();
        self.revision = revision;
        self.bound = true;
    }

    fn cached<'a>(
        open: &'a mut HashMap<String, Media>,
        (read_at, now): (&mut HashMap<String, u64>, u64),
        readers: &ReaderFactory,
        path: &Path,
    ) -> Result<&'a mut Media, EngineError> {
        let key = path.to_string_lossy().into_owned();
        read_at.insert(key.clone(), now);
        // A proxy made or removed since the file opened changes what it reads.
        if open
            .get(&key)
            .is_some_and(|media| media.opened() != readers.stand_in(path))
        {
            open.remove(&key);
        }
        if open.contains_key(&key) {
            return open.get_mut(&key).ok_or(EngineError::MissingSegment);
        }
        // One file is read at a time, so any other may be closed.
        while open.len() >= MAX_OPEN {
            let Some(oldest) = open
                .keys()
                .filter(|other| **other != key)
                .min_by_key(|other| read_at.get(*other).copied().unwrap_or(0))
                .cloned()
            else {
                break;
            };
            open.remove(&oldest);
            read_at.remove(&oldest);
        }
        let media = match readers.open(path) {
            Ok(media) => media,
            Err(error) => {
                read_at.remove(&key);
                return Err(error);
            }
        };
        open.insert(key.clone(), media);
        open.get_mut(&key).ok_or(EngineError::MissingSegment)
    }
}

fn find<'a>(
    draft: &'a Draft,
    id: &SegmentId,
    seen: &mut Vec<DraftId>,
) -> Option<(&'a Draft, &'a Segment)> {
    if seen.iter().any(|seen_id| seen_id == &draft.id) {
        return None;
    }
    seen.push(draft.id.clone());
    for track in &draft.tracks {
        if let Some(segment) = track.segments.iter().find(|segment| &segment.id == id) {
            return Some((draft, segment));
        }
    }
    for material in &draft.materials.drafts {
        if let Some(child) = material.draft.as_deref()
            && let Some(found) = find(child, id, seen)
        {
            return Some(found);
        }
    }
    None
}

/// `count` frames of the clip's sound from `at.source` on, as the clip is
/// heard before its speed: read forward or backward, with its voice
/// changed by the voice that runs on from the frames read before.
fn heard_frames(
    media: &mut Media,
    voices: &mut HashMap<String, Voice>,
    key: &str,
    segment: &Segment,
    at: &SourceAt,
    count: u32,
    file_rate: u32,
) -> Option<Pcm> {
    let change = segment.voice.as_ref().filter(|_| at.read != Read::Silent);
    let index = at.index(file_rate);
    let mut voice = change.and_then(|change| {
        let held = voices.remove(key);
        ready_voice(change, held, media, at, index, file_rate)
    });
    let read = match at.read {
        Read::Silent => silence(file_rate, count),
        Read::Forward => media.audio_from(at.source, count).ok(),
        Read::Backward(first) => backward(media, at.source, first, count, file_rate),
    };
    match (read, change, voice.as_mut()) {
        (Some(pcm), Some(change), Some(running)) => {
            let voiced = run_voice(change, running, pcm, index, file_rate);
            if voices.len() >= MAX_OPEN {
                voices.clear();
            }
            if let Some(running) = voice {
                voices.insert(key.to_owned(), running);
            }
            Some(voiced)
        }
        (read, _, _) => read,
    }
}

/// One clip's sound around the window being mixed, as it is heard before
/// its speed, and the stream that brings it to the mix.
///
/// The frames are counted from the clip's first as heard: from its source
/// start going forward, from its end going backward. A window that follows
/// the last one reads only the frames past those held, so the file is
/// still read from end to end once.
///
/// A clip that is only resampled is read by its file's frames instead: see
/// [`Count`].
struct Tape {
    path: PathBuf,
    rate: u32,
    layout: ChannelLayout,
    count: Count,
    /// The compound clips gone into to reach the clip: a piece runs on
    /// from another only in the same use of them.
    trail: String,
    /// Where the clip ends on its timeline: the piece after a cut starts
    /// there.
    until: Micros,
    /// Where its sound stops in the file, as heard: a piece cut from the
    /// same clip starts there.
    leaves: Micros,
    /// The frame `samples` starts at.
    first: i64,
    samples: Vec<f32>,
    /// A read came back short: the clip has no sound past the held frames.
    ended: bool,
    /// The tape holds the clip's sound turned round, for windows asked
    /// last first: see [`Flip`].
    flipped: bool,
    stream: Stream,
}

impl Tape {
    fn past(&self) -> i64 {
        let frames = self.samples.len() / self.layout.len().max(1);
        self.first
            .saturating_add(i64::try_from(frames).unwrap_or(i64::MAX))
    }
}

/// The window [`timed`] is asked for.
struct Take<'a> {
    key: &'a str,
    /// The compound clips gone into to reach the clip, as `key` starts.
    trail: &'a str,
    path: &'a Path,
    time: Micros,
    frames: u32,
    rate: u32,
    /// The clip's windows are asked last first, inside a reversed
    /// compound clip.
    backward: bool,
}

/// The window's samples at the mix's rate and the clip's speed, or `None`
/// when the clip's sound cannot be followed and is read the plain way.
fn timed(
    tapes: &mut HashMap<String, Tape>,
    voices: &mut HashMap<String, Voice>,
    media: &mut Media,
    segment: &Segment,
    at: &SourceAt,
    take: &Take<'_>,
    file_rate: u32,
) -> Option<Pcm> {
    let keep_pitch = !segment.is_tone_modify;
    // A decoder may run at another rate than its stream names. The first
    // read tells, and the window is then worked out again at that rate.
    let mut rate = tapes
        .get(take.key)
        .filter(|tape| tape.path == take.path)
        .map_or(file_rate, |tape| tape.rate);
    for _ in 0..2 {
        let count = Count::of(segment, at, take, rate, keep_pitch);
        let until = Micros(
            segment
                .target
                .start
                .0
                .saturating_add(segment.target.duration.0),
        );
        // Where the clip's sound starts and stops in the file, as heard.
        let (enters, leaves) = match at.read {
            Read::Backward(_) => (at.end, at.first),
            Read::Forward | Read::Silent => (at.first, at.end),
        };
        let mut start = at.heard_micros() as f64 * f64::from(rate) / 1_000_000.0;
        let mut index = micros_to_frames(
            take.time.0.saturating_sub(segment.target.start.0),
            take.rate,
        );
        let mut grid = None;
        if count != Count::Clip {
            (start, index, grid) = file_place(at, take, rate);
        }
        let flip = if take.backward {
            let Some(flip) = Flip::of(at.end.0.saturating_sub(at.first.0), rate) else {
                tapes.remove(take.key);
                return None;
            };
            let step = at.speed * f64::from(rate) / f64::from(take.rate.max(1));
            start = flip.start(start, take.frames, step);
            let length = micros_to_frames(segment.target.duration.0, take.rate);
            index = Flip::index(length, index, take.frames);
            Some(flip)
        } else {
            None
        };
        let wanted = reach(start, take.frames, rate, take.rate, at.speed, keep_pitch).ok()?;
        let mut low = wanted.first;
        let mut high = wanted.first.saturating_add(i64::from(wanted.frames));
        let total = micros_to_frames(at.end.0.saturating_sub(at.first.0), rate);
        // A tape of the file's frames goes past the clip's ends, and past
        // the file's, where it is silence.
        if count == Count::Clip {
            low = low.max(0);
            if total > 0 {
                high = high.min(total);
            }
        }
        if high.saturating_sub(low) > i64::from(MAX_SOURCE_FRAMES) {
            return None;
        }
        let spare = if count == Count::Clip {
            0
        } else {
            SPARE_FRAMES
        };
        let follows = tapes.get(take.key).is_some_and(|tape| {
            tape.path == take.path
                && tape.rate == rate
                && tape.flipped == take.backward
                && tape.count == count
                && tape.first <= low.saturating_add(spare)
                && low <= tape.past()
        });
        if !follows {
            tapes.remove(take.key);
            // The piece before a cut leaves its tape to the piece after:
            // one run through the file, as the uncut clip is.
            let step = at.speed * f64::from(rate) / f64::from(take.rate.max(1));
            let place = (low, start, index);
            let before = (count != Count::Clip)
                .then(|| piece_before(tapes, (take, segment, enters), (rate, count), place, step))
                .flatten();
            if let Some(mut tape) = before.and_then(|key| tapes.remove(&key)) {
                tape.until = until;
                tape.leaves = leaves;
                tapes.insert(take.key.to_owned(), tape);
            }
        }
        let from = tapes.get(take.key).map_or(low, Tape::past);
        let ended = tapes.get(take.key).is_some_and(|tape| tape.ended);
        let mut wrong_rate = None;
        if high > from && !ended {
            let asked = u32::try_from(high - from).ok()?;
            // A turned tape's frames are the clip's as heard, last first.
            let heard_from = flip.map_or(from, |flip| flip.heard(from, high).0);
            // The file's first frame to read.
            let file_from = match count {
                Count::Clip => None,
                Count::File => Some(from),
                // Frames `from` up to `high` are the file's `1 - high` up
                // to `1 - from`, last first.
                Count::FileBackward => Some(1 - high),
            };
            // The frames asked that are before the file's first: silence.
            let before = file_from.map_or(0, |frame| (-frame).clamp(0, i64::from(asked)));
            let read_at = match file_from {
                Some(frame) => at.at_file_frame(frame.saturating_add(before), rate),
                None => at.at_frame(heard_from, rate),
            };
            let before = u32::try_from(before).unwrap_or(0);
            let read = if before < asked {
                let count = asked - before;
                let read = heard_frames(media, voices, take.key, segment, &read_at, count, rate);
                let read = read.as_ref().and_then(stereo_at_most);
                read.as_ref().and_then(floats)
            } else {
                // All of it is before the file: silence joined to a tape.
                let held = tapes.get(take.key);
                held.map(|tape| (rate, tape.layout.clone(), Vec::new()))
            };
            let last_first = count == Count::FileBackward || flip.is_some();
            let read = match read {
                Some((pcm_rate, layout, mut samples))
                    if (last_first || before > 0) && pcm_rate == rate =>
                {
                    let channels = layout.len().max(1);
                    let silence = std::iter::repeat_n(0.0, before as usize * channels);
                    samples.splice(0..0, silence);
                    if last_first {
                        // Sound the file does not hold past its end is the
                        // first of the turned frames, and silence.
                        samples.resize(asked as usize * channels, 0.0);
                        samples = samples
                            .chunks_exact(channels)
                            .rev()
                            .flatten()
                            .copied()
                            .collect();
                    }
                    Some((pcm_rate, layout, samples))
                }
                read => read,
            };
            match read {
                Some((pcm_rate, _, _)) if pcm_rate != rate => wrong_rate = Some(pcm_rate),
                Some((_, layout, samples)) => {
                    let got = samples.len() / layout.len().max(1);
                    let short = got < high.saturating_sub(from) as usize;
                    match tapes.get_mut(take.key) {
                        Some(tape) if tape.layout == layout => {
                            tape.samples.extend_from_slice(&samples);
                            tape.ended = short;
                        }
                        _ => {
                            if tapes.len() >= MAX_OPEN {
                                tapes.clear();
                            }
                            tapes.insert(
                                take.key.to_owned(),
                                Tape {
                                    path: take.path.to_path_buf(),
                                    rate,
                                    layout,
                                    count,
                                    trail: take.trail.to_owned(),
                                    until,
                                    leaves,
                                    first: from,
                                    samples,
                                    ended: short,
                                    flipped: take.backward,
                                    stream: Stream::new(),
                                },
                            );
                        }
                    }
                }
                None => {
                    // Nothing to read where a tape has run up to: the read
                    // before took the file's last frame, and this window
                    // has the silence after it. The next one asks again.
                    match tapes.get_mut(take.key) {
                        Some(tape) if at.read == Read::Forward && !last_first => {
                            let len = tape.samples.len() + asked as usize * tape.layout.len();
                            tape.samples.resize(len, 0.0);
                        }
                        _ => {
                            tapes.remove(take.key);
                            return None;
                        }
                    }
                }
            }
        }
        if let Some(actual) = wrong_rate {
            tapes.remove(take.key);
            rate = actual;
            continue;
        }
        let tape = tapes.get_mut(take.key)?;
        // A file that has ended is followed by silence. Without it the
        // filter makes up for the frames it has not got from those it
        // has: a guess at sound that is not there, which held the file's
        // last level, and more than it, for 34 samples. A clip read back
        // from its own last frame comes back short at its first instead,
        // where the file goes on.
        if tape.ended && at.read == Read::Forward {
            let missing = usize::try_from(high.saturating_sub(tape.past())).unwrap_or(0);
            let len = tape.samples.len() + missing * tape.layout.len().max(1);
            tape.samples.resize(len, 0.0);
        }
        // The frames before this window's reach are done with.
        let channels = tape.layout.len().max(1);
        let drop = usize::try_from(low.saturating_sub(tape.first)).unwrap_or(0);
        let drop = drop.min(tape.samples.len() / channels);
        tape.samples.drain(..drop * channels);
        tape.first = tape.first.saturating_add(i64::try_from(drop).unwrap_or(0));
        let source = Pcm::from_f32(tape.rate, tape.layout.clone(), tape.samples.clone()).ok()?;
        let window = tape.stream.window(&StreamWindow {
            source: &source,
            first: tape.first,
            start,
            index: u64::try_from(index).unwrap_or(0),
            frames: take.frames,
            rate: take.rate,
            speed: at.speed,
            keep_pitch,
            grid,
        });
        return match window {
            // The stream made the window as it is heard; the mix asked
            // for it the other way round.
            Ok(window) if take.backward => nest_sound::turned(&window),
            Ok(window) => Some(window),
            Err(_) => {
                tapes.remove(take.key);
                None
            }
        };
    }
    None
}

/// How a tape's frames are counted.
///
/// A clip played at one speed that is only resampled, from another rate or
/// to a speed its pitch follows, is read by its file's own frames. Each
/// sample of such a clip is one place in the file, whatever clip plays it.
/// Read with the file's sound either side, and from where its time falls
/// between two frames, a piece of a split clip makes the samples the uncut
/// clip makes, and the pieces meet at the cut. Read from each piece's own
/// first whole frame, with nothing before or after it, they did not: a cut
/// ticked.
///
/// A clip at the mix's rate and its own speed is not resampled. One with a
/// changed voice, a kept pitch at another speed or a speed curve, and one
/// inside a reversed compound clip, is heard as itself, from its own first
/// frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Count {
    /// From the clip's first frame as heard, and no further than its last.
    Clip,
    /// The file's own frames from its first, past the clip's ends where
    /// the file goes on.
    File,
    /// The same for a clip played backward, in the order it is heard:
    /// frame `n` is the file's frame `-n`.
    FileBackward,
}

impl Count {
    fn of(segment: &Segment, at: &SourceAt, take: &Take<'_>, rate: u32, keep_pitch: bool) -> Self {
        // At its own speed a clip is resampled from another rate; at any
        // other, when its pitch follows, from any rate.
        let only_resampled = if at.speed == 1.0 {
            rate != take.rate
        } else {
            !keep_pitch
        };
        let resampled = !take.backward && at.steady && segment.voice.is_none() && only_resampled;
        match at.read {
            Read::Forward if resampled => Self::File,
            Read::Backward(_) if resampled => Self::FileBackward,
            Read::Forward | Read::Backward(_) | Read::Silent => Self::Clip,
        }
    }
}

/// Where a window counted by the file's frames starts: in those frames at
/// `rate`, on the timeline in the mix's samples, and where the mix's
/// samples fall in the file.
///
/// The window's time is a whole microsecond; its first sample is the mix's
/// nearest, and reads where that sample's own time is in the file. At
/// speed 1 the file is one stretch ahead of the timeline all through the
/// clip, and through every piece cut from it, so the mix's sample zero is
/// one place in the file for all of them. Backward, the file's time and
/// the timeline's add up to one number instead, and the sample heard is
/// the frame that ends at the file's time.
fn file_place(at: &SourceAt, take: &Take<'_>, rate: u32) -> (f64, i64, Option<f64>) {
    let index = micros_to_frames(take.time.0, take.rate);
    let per_micro = f64::from(rate) / 1_000_000.0;
    let backward = matches!(at.read, Read::Backward(_));
    if at.speed == 1.0 {
        let grid = if backward {
            1.0 - at.source.0.saturating_add(take.time.0) as f64 * per_micro
        } else {
            at.source.0.saturating_sub(take.time.0) as f64 * per_micro
        };
        let start = grid + index as f64 * (f64::from(rate) / f64::from(take.rate.max(1)));
        return (start, index, Some(grid));
    }
    // From the window's time to its nearest sample's, in microseconds.
    let late = (i128::from(index) * 1_000_000 - i128::from(take.time.0) * i128::from(take.rate))
        as f64
        / f64::from(take.rate.max(1));
    let start = if backward {
        1.0 - (at.source.0 as f64 - late * at.speed) * per_micro
    } else {
        (at.source.0 as f64 + late * at.speed) * per_micro
    };
    (start, index, Some(start))
}

/// The tape of the piece this window's clip was cut from: one that ends
/// where the clip starts, on the timeline and at `enters` in the file (to
/// the microsecond a split rounds to), and
/// has played up to this window. `(low, start, index)` are the window's
/// first frame to read, where its first sample reads and that sample's
/// place on the timeline, and `step` the frames a sample moves on.
///
/// A window's time is good to a sample or so, and a run of windows counts
/// its samples from its first. A piece's place in the file is a whole
/// microsecond, which at another speed is not quite where the piece
/// before stops. The piece after a cut goes on with the count and the
/// place of the one before, as the uncut clip does, rather than start its
/// own a sample or part of a frame off.
fn piece_before(
    tapes: &HashMap<String, Tape>,
    (take, segment, enters): (&Take<'_>, &Segment, Micros),
    (rate, count): (u32, Count),
    (low, start, index): (i64, f64, i64),
    step: f64,
) -> Option<String> {
    let index = u64::try_from(index).ok()?;
    tapes
        .iter()
        .find(|(_, tape)| {
            tape.count == count
                && !tape.flipped
                && tape.until == segment.target.start
                // Split rounds each piece's place to a microsecond.
                && tape.leaves.0.abs_diff(enters.0) <= 1
                && tape.rate == rate
                && tape.trail == take.trail
                && tape.path == take.path
                && tape.first <= low.saturating_add(SPARE_FRAMES)
                && low <= tape.past()
                && (tape.stream.reads() - start).abs() <= 2.0 * step + 1.0
                && tape
                    .stream
                    .next()
                    .is_some_and(|next| next.abs_diff(index) <= 1)
        })
        .map(|(key, _)| key.clone())
}

/// The nearest frame at `rate` to `micros`; none before zero.
pub(crate) fn micros_to_frames(micros: i64, rate: u32) -> i64 {
    let frames = (i128::from(micros.max(0)) * i128::from(rate) + 500_000) / 1_000_000;
    i64::try_from(frames).unwrap_or(i64::MAX)
}

/// `pcm`'s rate, layout and samples as floats at full scale.
fn floats(pcm: &Pcm) -> Option<(u32, ChannelLayout, Vec<f32>)> {
    let samples = match pcm.as_f32() {
        Some(samples) => samples.to_vec(),
        None => pcm
            .as_i16()?
            .iter()
            .map(|sample| f32::from(*sample) / 32_767.0)
            .collect(),
    };
    Some((pcm.rate, pcm.layout.clone(), samples))
}

/// How the file is read for one window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Read {
    /// From the source time on.
    Forward,
    /// Back from the source time, no earlier than the first source
    /// microsecond, then played last sample first.
    Backward(Micros),
    /// A frozen picture holds still and makes no sound.
    Silent,
}

/// Where a window starts in the file, how fast it is read, and which way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SourceAt {
    pub(crate) source: Micros,
    pub(crate) speed: f64,
    pub(crate) read: Read,
    /// The clip's source range: where its sound starts and ends in the file.
    pub(crate) first: Micros,
    pub(crate) end: Micros,
    /// The clip plays at one speed from end to end, not along a curve.
    pub(crate) steady: bool,
}

impl SourceAt {
    /// The window's first frame as heard, counted at `rate` from the
    /// clip's first: from the source start going forward, from its end
    /// going backward.
    fn index(&self, rate: u32) -> u64 {
        u64::try_from(micros_to_frames(self.heard_micros(), rate)).unwrap_or(0)
    }
}

impl SourceAt {
    /// From the clip's first frame as heard to the window's first, in
    /// microseconds of the file.
    pub(crate) fn heard_micros(&self) -> i64 {
        match self.read {
            Read::Backward(_) => self.end.0.saturating_sub(self.source.0),
            Read::Forward | Read::Silent => self.source.0.saturating_sub(self.first.0),
        }
        .max(0)
    }

    /// The same clip read from heard frame `frame` at `rate`, so its
    /// [`Self::index`] there is `frame`.
    pub(crate) fn at_frame(&self, frame: i64, rate: u32) -> Self {
        let micros =
            (i128::from(frame.max(0)) * 1_000_000 + i128::from(rate / 2)) / i128::from(rate.max(1));
        let micros = i64::try_from(micros).unwrap_or(i64::MAX);
        let source = match self.read {
            Read::Backward(_) => self.end.0.saturating_sub(micros),
            Read::Forward | Read::Silent => self.first.0.saturating_add(micros),
        };
        Self {
            source: Micros(source),
            ..*self
        }
    }

    /// The file read forward from its own frame `frame` at `rate`, whatever
    /// the clip's source range is and whichever way the clip plays.
    fn at_file_frame(&self, frame: i64, rate: u32) -> Self {
        let micros =
            (i128::from(frame.max(0)) * 1_000_000 + i128::from(rate / 2)) / i128::from(rate.max(1));
        Self {
            source: Micros(i64::try_from(micros).unwrap_or(i64::MAX)),
            read: Read::Forward,
            ..*self
        }
    }

    /// The same window in a file that starts `start` into this one.
    /// Its frames are counted as before, so a voice change runs on.
    fn shift(&mut self, start: Micros) {
        let back = |time: Micros| Micros(time.0.saturating_sub(start.0).max(0));
        self.source = Micros(self.source.0.saturating_sub(start.0));
        self.first = back(self.first);
        self.end = back(self.end);
        if let Read::Backward(first) = self.read {
            self.read = Read::Backward(back(first));
        }
    }
}

/// Where the window that starts at `time` and runs `span` microseconds
/// reads. It reads at the span's mean speed, as the mix stretches it, so on
/// a speed curve the next window starts where this one stops.
pub(crate) fn source_at(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    span: i64,
) -> Option<SourceAt> {
    match placement_of(draft, segment) {
        Ok(map) => {
            let speed = mean_speed(&map, time, Micros(time.0.saturating_add(span))).ok()?;
            let source = map_timeline(&map, time).ok()?;
            let read = if map.freeze.is_some() {
                Read::Silent
            } else if map.reverse {
                // `map_timeline` gives the last microsecond still to play;
                // the window ends just after it.
                Read::Backward(map.source.start)
            } else {
                Read::Forward
            };
            let source = match read {
                Read::Backward(_) => Micros(source.0.saturating_add(1)),
                Read::Forward | Read::Silent => source,
            };
            Some(SourceAt {
                source,
                speed,
                read,
                first: map.source.start,
                end: Micros(map.source.start.0.saturating_add(map.source.duration.0)),
                steady: matches!(map.speed, MapSpeed::Constant(_)),
            })
        }
        Err(MapError::NoSource) => {
            let elapsed = time.0.saturating_sub(segment.target.start.0).max(0);
            Some(SourceAt {
                source: Micros(elapsed),
                speed: 1.0,
                read: Read::Forward,
                first: Micros(0),
                end: Micros(segment.target.duration.0),
                steady: true,
            })
        }
        Err(_) => None,
    }
}

/// The voice that changes the window at frame `index`: the one held from
/// the clip's last window when it runs on from there, or a new one. A new
/// one going forward first hears the frames just before the window, as
/// many as its echoes and rooms remember, so it sounds as a run from the
/// clip's start would. `None` for a voice this build does not know.
fn ready_voice(
    change: &VoiceChange,
    held: Option<Voice>,
    media: &mut Media,
    at: &SourceAt,
    index: u64,
    rate: u32,
) -> Option<Voice> {
    if let Some(held) = held
        && held.is(&change.id, change.amount, rate, held.channels())
        && held.next().abs_diff(index) <= 1
    {
        return Some(held);
    }
    let mut fresh = Voice::new(&change.id, change.amount, rate, 1)?;
    let lead = match at.read {
        Read::Forward => fresh.lead_frames().min(index),
        Read::Backward(_) | Read::Silent => 0,
    };
    let heard = u32::try_from(lead)
        .ok()
        .filter(|lead| *lead > 0)
        .and_then(|lead| {
            let back = i64::from(lead) * 1_000_000 / i64::from(rate.max(1));
            media
                .audio_from(Micros(at.source.0.saturating_sub(back)), lead)
                .ok()
        });
    if let Some(heard) = heard.as_ref().and_then(stereo_at_most)
        && let Some(mut warm) = Voice::new(&change.id, change.amount, rate, heard.layout.len())
    {
        warm.start(index.saturating_sub(u64::from(heard.samples)));
        if warm.run(&heard).is_ok() {
            return Some(warm);
        }
    }
    fresh.start(index);
    Some(fresh)
}

/// `pcm` changed by `voice`, which then runs on past it. A sound wider
/// than the voice was made for starts the voice again at `index` for its
/// width; a sound no voice takes plays as it is.
fn run_voice(change: &VoiceChange, voice: &mut Voice, pcm: Pcm, index: u64, rate: u32) -> Pcm {
    let Some(narrow) = stereo_at_most(&pcm) else {
        return pcm;
    };
    let channels = narrow.layout.len();
    if !voice.is(&change.id, change.amount, rate, channels) {
        let Some(mut fresh) = Voice::new(&change.id, change.amount, rate, channels) else {
            return pcm;
        };
        fresh.start(index);
        *voice = fresh;
    }
    voice.run(&narrow).unwrap_or(pcm)
}

/// `pcm` folded to stereo when it is wider, as the mix would fold it.
fn stereo_at_most(pcm: &Pcm) -> Option<Pcm> {
    if pcm.layout.len() <= 2 {
        return Some(pcm.clone());
    }
    downmix(pcm, &ChannelLayout::stereo()).ok()
}

/// `count` frames of mono silence, so an export still has every clip ready.
fn silence(rate: u32, count: u32) -> Option<Pcm> {
    let frames = usize::try_from(count).ok()?;
    Pcm::from_f32(rate, ChannelLayout::mono(), vec![0.0; frames]).ok()
}

/// The `count` frames that end at `end`, last frame first. Near the start of
/// the source range the window is shorter, and the mix reads it as ending
/// early.
fn backward(media: &mut Media, end: Micros, first: Micros, count: u32, rate: u32) -> Option<Pcm> {
    let span = i64::from(count)
        .checked_mul(1_000_000)?
        .checked_div(i64::from(rate))?;
    let (start, frames) = if end.0.saturating_sub(span) >= first.0 {
        (Micros(end.0.saturating_sub(span)), count)
    } else {
        let available = i128::from(end.0.saturating_sub(first.0).max(0));
        let frames = available
            .checked_mul(i128::from(rate))?
            .checked_div(1_000_000)?;
        (first, u32::try_from(frames).ok()?.min(count))
    };
    if frames == 0 {
        return silence(rate, 1);
    }
    let pcm = media.audio_from(start, frames).ok()?;
    reversed(&pcm)
}

/// `pcm` with its frames in the opposite order; each frame keeps its
/// channels in place.
fn reversed(pcm: &Pcm) -> Option<Pcm> {
    let channels = pcm.layout.len();
    if channels == 0 {
        return None;
    }
    if let Some(samples) = pcm.as_f32() {
        let flipped = samples
            .chunks_exact(channels)
            .rev()
            .flatten()
            .copied()
            .collect();
        return Pcm::from_f32(pcm.rate, pcm.layout.clone(), flipped).ok();
    }
    let samples = pcm.as_i16()?;
    let flipped = samples
        .chunks_exact(channels)
        .rev()
        .flatten()
        .copied()
        .collect();
    Pcm::from_i16(pcm.rate, pcm.layout.clone(), flipped).ok()
}

fn source_frames(timeline: u32, mix_rate: u32, file_rate: u32, speed: f64) -> u32 {
    if timeline == 0 || mix_rate == 0 || file_rate == 0 || !speed.is_finite() || speed <= 0.0 {
        return 0;
    }
    let count = (f64::from(timeline) * speed * f64::from(file_rate) / f64::from(mix_rate)).round();
    if !count.is_finite() || count < 1.0 {
        return 0;
    }
    if count >= f64::from(MAX_SOURCE_FRAMES) {
        return MAX_SOURCE_FRAMES;
    }
    // `count` is finite and inside `1..MAX_SOURCE_FRAMES`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        count as u32
    }
}

pub(crate) fn media_file(root: Option<&Path>, stored: &str) -> Option<PathBuf> {
    if stored.is_empty() {
        return None;
    }
    let path = Path::new(stored);
    if path.is_absolute() {
        return Some(path.to_path_buf());
    }
    let root = root?;
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return None;
    }
    let joined = root.join(path);
    let root = root.canonicalize().ok()?;
    let canonical = joined.canonicalize().ok()?;
    canonical.starts_with(&root).then_some(canonical)
}

#[cfg(test)]
#[path = "heard_cuts.rs"]
mod cut_tests;

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::path::{Path, PathBuf};

    use cutlass_codec::access::ChannelLayout;
    use cutlass_container::{Demux, OpenError};
    use cutlass_engine::{ClipPcm, ClockKind};
    use cutlass_model::{
        Draft, FreezeInfo, MaterialAudio, MaterialDraft, MaterialId, MaterialVideo, Micros,
        Segment, TimeRange, Track, TrackAttribute, TrackType,
    };

    use super::{ClipAsk, Heard};
    use crate::{MixWindow, Snapshot, audio_slice};

    fn open_wav(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
        let file = File::open(path).map_err(|error| OpenError::Source {
            message: error.to_string(),
        })?;
        let length = file
            .metadata()
            .map_err(|error| OpenError::Source {
                message: error.to_string(),
            })?
            .len();
        Ok(Box::new(cutlass_riff::WavDemux::open(file, length)?))
    }

    fn readers() -> cutlass_engine::ReaderFactory {
        let mut readers = cutlass_engine::ReaderFactory::new();
        readers.register_container(cutlass_riff::probe, open_wav);
        cutlass_pcm::register_decoders(readers.decoders_mut());
        readers
    }

    fn write_tone(path: &Path, samples: &[i16]) {
        write_tone_at(path, samples, 48_000);
    }

    pub(super) fn write_tone_at(path: &Path, samples: &[i16], rate: u32) {
        let mut payload = Vec::new();
        for sample in samples {
            payload.extend_from_slice(&sample.to_le_bytes());
        }
        let data_bytes = u32::try_from(payload.len()).expect("size");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&rate.to_le_bytes());
        bytes.extend_from_slice(&(rate * 2).to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_bytes.to_le_bytes());
        bytes.extend_from_slice(&payload);
        std::fs::write(path, bytes).expect("wav");
    }

    pub(super) fn temp(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("cutlass-heard-{name}-{}", std::process::id()))
    }

    pub(super) fn audio_draft(path: &str, volume: f64, mute: bool) -> Draft {
        let mut draft = Draft::empty("draft");
        draft.duration = Micros(1_000_000);
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            path: path.to_owned(),
            duration: Micros(1_000_000),
            ..MaterialAudio::default()
        });
        let mut track = Track::main("audio");
        track.kind = TrackType::Audio;
        if mute {
            track.attribute = TrackAttribute(TrackAttribute::MUTE);
        }
        let mut segment = Segment::new("clip", "tone", TimeRange::new(0, 1_000_000));
        segment.volume = volume;
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        track.segments.push(segment);
        draft.tracks = vec![track];
        draft
    }

    fn mix_at(draft: &Draft, root: Option<&Path>) -> cutlass_engine::MixResult {
        let readers = readers();
        let mut heard = Heard::new();
        let before = draft.clone();
        let mixed = audio_slice(
            &Snapshot::new(draft),
            Micros(0),
            MixWindow {
                rate: 48_000,
                limiter: 0,
                frames: 4,
            },
            ClockKind::Playback,
            |segment, time, frames, rate| {
                heard.clip(ClipAsk {
                    readers: &readers,
                    draft,
                    revision: 1,
                    segment,
                    time,
                    frames,
                    rate,
                    root,
                })
            },
        )
        .expect("mix");
        assert_eq!(draft, &before);
        mixed
    }

    #[test]
    fn volume_scales_the_file_and_a_mute_does_not_read_it() {
        let path = temp("tone");
        write_tone(&path, &[32_767; 4]);
        let draft = audio_draft(&path.display().to_string(), 0.5, false);
        let mixed = mix_at(&draft, None);
        assert_eq!(mixed.contributed, 1);
        assert_eq!(mixed.pcm.as_f32(), Some(&[0.5; 4][..]));

        let muted = audio_draft(&path.display().to_string(), 1.0, true);
        let mixed = mix_at(&muted, None);
        assert_eq!(mixed.contributed, 0);
        assert_eq!(mixed.pcm.samples, 0);

        let missing = audio_draft("/no/such/cutlass-heard-tone.wav", 1.0, false);
        let mixed = mix_at(&missing, None);
        assert_eq!(mixed.contributed, 0);
        assert!(matches!(heard_pcm(&missing), ClipPcm::Missing));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_long_run_of_sound_files_keeps_few_open_and_every_file_is_heard() {
        use super::MAX_OPEN;

        let count = MAX_OPEN * 2 + 3;
        let folder = temp("many");
        std::fs::create_dir_all(&folder).expect("folder");
        let mut draft = Draft::empty("draft");
        let mut track = Track::main("audio");
        track.kind = TrackType::Audio;
        for place in 0..count {
            let path = folder.join(format!("{place}.wav"));
            // Each file holds its own number, so one read for another shows.
            write_tone(&path, &[i16::try_from(place).expect("place") * 100; 48]);
            draft.materials.audios.push(MaterialAudio {
                id: MaterialId::new(format!("tone{place}")),
                path: path.display().to_string(),
                duration: Micros(1_000),
                ..MaterialAudio::default()
            });
            let start = i64::try_from(place).expect("place") * 1_000;
            let mut segment = Segment::new(
                format!("clip{place}"),
                format!("tone{place}"),
                TimeRange::new(start, 1_000),
            );
            segment.source_range = Some(TimeRange::new(0, 1_000));
            track.segments.push(segment);
        }
        draft.tracks = vec![track];
        let readers = readers();
        let mut heard = Heard::new();
        let hear = |heard: &mut Heard, place: usize| {
            let pcm = heard
                .clip(ClipAsk {
                    readers: &readers,
                    draft: &draft,
                    // One revision from end to end, as an export is.
                    revision: 0,
                    segment: &draft.tracks[0].segments[place].id,
                    time: Micros(i64::try_from(place).expect("place") * 1_000),
                    frames: 4,
                    rate: 48_000,
                    root: None,
                })
                .expect("clip");
            values(&pcm)
        };
        let mut most = 0;
        for place in 0..count {
            let wanted = i32::try_from(place).expect("place") * 100;
            assert_eq!(hear(&mut heard, place), [wanted; 4], "file {place}");
            most = most.max(heard.open_count());
        }
        assert_eq!(most, MAX_OPEN, "files read long ago are closed");
        // A file closed long ago is read again as it was.
        assert_eq!(hear(&mut heard, 0), [0; 4]);
        assert_eq!(hear(&mut heard, 1), [100; 4]);
        assert_eq!(heard.open_count(), MAX_OPEN);
        let _ = std::fs::remove_dir_all(&folder);
    }

    fn ramp(name: &str) -> PathBuf {
        let path = temp(name);
        let samples: Vec<i16> = (0..48).map(|index| index * 100).collect();
        write_tone(&path, &samples);
        path
    }

    pub(super) fn ask_at(draft: &Draft, time: i64, frames: u32) -> ClipPcm {
        let readers = readers();
        Heard::new()
            .clip(ClipAsk {
                readers: &readers,
                draft,
                revision: 1,
                segment: &draft.tracks[0].segments[0].id,
                time: Micros(time),
                frames,
                rate: 48_000,
                root: None,
            })
            .expect("clip")
    }

    fn values(pcm: &ClipPcm) -> Vec<i32> {
        let ClipPcm::Ready(pcm) = pcm else {
            panic!("not ready: {pcm:?}");
        };
        if let Some(samples) = pcm.as_i16() {
            return samples.iter().map(|sample| i32::from(*sample)).collect();
        }
        let samples = pcm.as_f32().expect("f32");
        #[allow(clippy::cast_possible_truncation)]
        samples
            .iter()
            .map(|sample| (sample * 32_768.0).round() as i32)
            .collect()
    }

    /// Two seconds of a buzz that swells and falls, as a voice does.
    fn voice_file(name: &str) -> PathBuf {
        let path = temp(name);
        let samples: Vec<i16> = (0..96_000_i32)
            .map(|n| {
                let t = f64::from(n) / 48_000.0;
                let swell = (std::f64::consts::PI * t * 3.0).sin().abs();
                let buzz = (std::f64::consts::TAU * 150.0 * t).sin()
                    + 0.5 * (std::f64::consts::TAU * 450.0 * t).sin();
                (buzz * swell * 9_000.0) as i16
            })
            .collect();
        write_tone(&path, &samples);
        path
    }

    fn voiced_draft(path: &Path, id: &str) -> Draft {
        let mut draft = audio_draft(&path.display().to_string(), 1.0, false);
        draft.duration = Micros(2_000_000);
        let segment = &mut draft.tracks[0].segments[0];
        segment.target = TimeRange::new(0, 2_000_000);
        segment.source_range = Some(TimeRange::new(0, 2_000_000));
        segment.voice = Some(cutlass_model::VoiceChange::new(id, 1.0));
        draft
    }

    /// The mix from `start` to `end`, asked in windows whose edges are
    /// `edges` apart in microseconds, through one `Heard`, as a player or
    /// an export asks it.
    pub(super) fn mixed_in_windows(draft: &Draft, start: i64, end: i64, edges: i64) -> Vec<f32> {
        let readers = readers();
        let mut heard = Heard::new();
        let mut out = Vec::new();
        let mut time = start;
        let frame = |micros: i64| micros * 48 / 1_000;
        while time < end {
            let next = (time + edges).min(end);
            let frames = u32::try_from(frame(next) - frame(time)).expect("frames");
            let mixed = audio_slice(
                &Snapshot::new(draft),
                Micros(time),
                MixWindow {
                    rate: 48_000,
                    limiter: 0,
                    frames,
                },
                ClockKind::Export,
                |segment, time, frames, rate| {
                    heard.clip(ClipAsk {
                        readers: &readers,
                        draft,
                        revision: 1,
                        segment,
                        time,
                        frames,
                        rate,
                        root: None,
                    })
                },
            )
            .expect("mix");
            let samples = mixed.pcm.as_f32().expect("f32");
            assert_eq!(samples.len(), frames as usize * mixed.pcm.layout.len());
            out.extend_from_slice(samples);
            time = next;
        }
        out
    }

    /// A file of `seconds` of a 1 kHz tone at `rate`, and a draft that
    /// plays `source` microseconds of it over `target` at `speed`.
    fn sped_tone(
        name: &str,
        rate: u32,
        (target, source): (i64, i64),
        speed: f64,
    ) -> (PathBuf, Draft) {
        let path = temp(name);
        let samples: Vec<i16> = (0..rate * 4)
            .map(|n| {
                let turn = std::f64::consts::TAU * 1_000.0 * f64::from(n) / f64::from(rate);
                (turn.sin() * 16_000.0) as i16
            })
            .collect();
        write_tone_at(&path, &samples, rate);
        let mut draft = audio_draft(&path.display().to_string(), 1.0, false);
        draft.duration = Micros(target);
        draft.materials.audios[0].duration = Micros(4_000_000);
        let segment = &mut draft.tracks[0].segments[0];
        segment.target = TimeRange::new(0, target);
        segment.source_range = Some(TimeRange::new(0, source));
        segment.speed = speed;
        (path, draft)
    }

    /// How far `samples` are from the best sine of `hz` laid over them, in
    /// dB under that sine.
    fn off_a_sine(samples: &[f32], hz: f64) -> f64 {
        let (mut ss, mut sc, mut cc, mut ys, mut yc) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let turn = |n: usize| std::f64::consts::TAU * hz * n as f64 / 48_000.0;
        for (n, y) in samples.iter().enumerate() {
            let (s, c) = turn(n).sin_cos();
            ss += s * s;
            sc += s * c;
            cc += c * c;
            ys += f64::from(*y) * s;
            yc += f64::from(*y) * c;
        }
        let det = ss * cc - sc * sc;
        let a = (ys * cc - yc * sc) / det;
        let b = (yc * ss - ys * sc) / det;
        let (mut signal, mut error) = (0.0, 0.0);
        for (n, y) in samples.iter().enumerate() {
            let (s, c) = turn(n).sin_cos();
            let fit = a * s + b * c;
            signal += fit * fit;
            error += (f64::from(*y) - fit).powi(2);
        }
        10.0 * (error.max(1.0e-30) / signal).log10()
    }

    /// An export mixes a video frame of sound at a time. A clip at another
    /// speed with its pitch kept was stretched anew in each frame, and its
    /// tone came out some 8 dB under its own damage.
    #[test]
    fn a_kept_pitch_at_another_speed_has_no_seam_at_each_export_frame() {
        for (speed, target, source) in [
            (1.5, 2_000_000, 3_000_000),
            (0.8, 2_000_000, 1_600_000),
            (2.0, 1_500_000, 3_000_000),
            (0.5, 2_000_000, 1_000_000),
        ] {
            let (path, draft) = sped_tone("speed-seam", 48_000, (target, source), speed);
            assert!(!draft.tracks[0].segments[0].is_tone_modify);
            // A 30 fps export's frames, a 29.97 fps one's, and playback's
            // 20 ms windows.
            let exported = mixed_in_windows(&draft, 0, target, 33_333);
            let ntsc = mixed_in_windows(&draft, 0, target, 33_367);
            let played = mixed_in_windows(&draft, 0, target, 20_000);
            for (name, mixed) in [
                ("30 fps", &exported),
                ("29.97 fps", &ntsc),
                ("played", &played),
            ] {
                let off = off_a_sine(&mixed[4_800..mixed.len() - 4_800], 1_000.0);
                assert!(off < -70.0, "{speed}x {name}: {off:.1} dB off the tone");
            }
            assert!(exported == played, "{speed}x: playback and export differ");
            let _ = std::fs::remove_file(&path);
        }
    }

    /// [`mixed_in_windows`] as an export and the preview mix them: one
    /// window after another, with the compound clips followed between.
    fn followed_in_windows(draft: &Draft, start: i64, end: i64, edges: i64) -> Vec<f32> {
        let readers = readers();
        let mut heard = Heard::new();
        let mut out = Vec::new();
        let mut time = start;
        let frame = |micros: i64| micros * 48 / 1_000;
        while time < end {
            let next = (time + edges).min(end);
            let frames = u32::try_from(frame(next) - frame(time)).expect("frames");
            let mut nests = heard.take_nests(1);
            let mixed = crate::audio_slice_kept(
                &Snapshot::new(draft),
                Micros(time),
                MixWindow {
                    rate: 48_000,
                    limiter: 0,
                    frames,
                },
                ClockKind::Export,
                &mut nests,
                |segment, time, frames, rate| {
                    heard.clip(ClipAsk {
                        readers: &readers,
                        draft,
                        revision: 1,
                        segment,
                        time,
                        frames,
                        rate,
                        root: None,
                    })
                },
            )
            .expect("mix");
            heard.keep_nests(nests);
            let samples = mixed.pcm.as_f32().expect("f32");
            assert_eq!(samples.len(), frames as usize * mixed.pcm.layout.len());
            out.extend_from_slice(samples);
            time = next;
        }
        out
    }

    /// `inner` as a compound clip `group` that plays `source` microseconds
    /// of it over `target` at `speed`.
    fn grouped_at(inner: Draft, (target, source): (i64, i64), speed: f64) -> Draft {
        let mut outer = Draft::empty("outer");
        outer.duration = Micros(target);
        outer.materials.drafts.push(MaterialDraft {
            id: MaterialId::new("inside"),
            draft: Some(Box::new(inner)),
            ..MaterialDraft::default()
        });
        let mut track = Track::main("groups");
        track.kind = TrackType::Audio;
        let mut group = Segment::new("group", "inside", TimeRange::new(0, target));
        group.source_range = Some(TimeRange::new(0, source));
        group.speed = speed;
        track.segments.push(group);
        outer.tracks = vec![track];
        outer
    }

    /// A compound clip has no file reader to follow it, so its own speed
    /// was still stretched anew in every video frame of an export after a
    /// file clip's no longer was: the same jump thirty times a second.
    #[test]
    fn a_compound_clip_at_another_speed_has_no_seam_at_each_export_frame() {
        for (speed, target, source) in [
            (1.5, 2_000_000, 3_000_000),
            (0.8, 2_000_000, 1_600_000),
            (2.0, 1_500_000, 3_000_000),
            (0.5, 2_000_000, 1_000_000),
        ] {
            let (path, inner) = sped_tone("group-seam", 48_000, (4_000_000, 4_000_000), 1.0);
            let draft = grouped_at(inner, (target, source), speed);
            assert!(!draft.tracks[0].segments[0].is_tone_modify);
            let exported = followed_in_windows(&draft, 0, target, 33_333);
            let ntsc = followed_in_windows(&draft, 0, target, 33_367);
            let played = followed_in_windows(&draft, 0, target, 20_000);
            for (name, mixed) in [
                ("30 fps", &exported),
                ("29.97 fps", &ntsc),
                ("played", &played),
            ] {
                assert_eq!(mixed.len(), usize::try_from(target * 48 / 1_000).unwrap());
                let off = off_a_sine(&mixed[4_800..mixed.len() - 4_800], 1_000.0);
                assert!(off < -70.0, "{speed}x {name}: {off:.1} dB off the tone");
            }
            assert!(exported == played, "{speed}x: playback and export differ");
            // Each window alone, as a mix that keeps nothing still makes
            // it, has the jump this is about.
            let alone = mixed_in_windows(&draft, 0, target, 33_333);
            let off = off_a_sine(&alone[4_800..alone.len() - 4_800], 1_000.0);
            assert!(off > -30.0, "{speed}x each window alone: {off:.1} dB");
            let _ = std::fs::remove_file(&path);
        }
    }

    /// A sound with no period a grain could fall back into step with: the
    /// windows of a compound clip join only if its stream runs on.
    #[test]
    fn a_compound_clips_windows_are_the_same_sound_whatever_their_lengths() {
        let path = temp("group-lengths");
        let samples: Vec<i16> = (0..48_000_u32 * 4)
            .map(|n| {
                let at = f64::from(n) / 48_000.0;
                let turn = std::f64::consts::TAU * at;
                let sweep = (turn * (200.0 + 90.0 * at) * at).sin();
                ((turn * 330.0).sin() * 6_000.0 + (turn * 777.7).sin() * 5_000.0 + sweep * 4_000.0)
                    as i16
            })
            .collect();
        write_tone_at(&path, &samples, 48_000);
        let mut inner = audio_draft(&path.display().to_string(), 1.0, false);
        inner.duration = Micros(4_000_000);
        inner.materials.audios[0].duration = Micros(4_000_000);
        inner.tracks[0].segments[0].target = TimeRange::new(0, 4_000_000);
        inner.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 4_000_000));
        for (speed, target, source) in [(1.5, 2_000_000, 3_000_000), (0.8, 2_000_000, 1_600_000)] {
            let draft = grouped_at(inner.clone(), (target, source), speed);
            let exported = followed_in_windows(&draft, 0, target, 33_333);
            let ntsc = followed_in_windows(&draft, 0, target, 33_367);
            let played = followed_in_windows(&draft, 0, target, 20_000);
            assert!(exported == played, "{speed}x: playback and export differ");
            assert!(exported == ntsc, "{speed}x: 30 and 29.97 fps differ");
            // Each window alone is another sound: the jumps.
            let alone = mixed_in_windows(&draft, 0, target, 33_333);
            let apart = exported
                .iter()
                .zip(&alone)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(apart > 0.05, "{speed}x: {apart}");
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_sped_clip_inside_a_sped_compound_clip_keeps_the_tone() {
        // 1.5x inside and 1.5x outside: 2.25 s of the file in a second.
        let (path, inner) = sped_tone("group-both", 48_000, (1_500_000, 2_250_000), 1.5);
        let draft = grouped_at(inner, (1_000_000, 1_500_000), 1.5);
        for edges in [33_333, 33_367, 20_000] {
            let mixed = followed_in_windows(&draft, 0, 1_000_000, edges);
            let off = off_a_sine(&mixed[4_800..mixed.len() - 4_800], 1_000.0);
            assert!(off < -50.0, "{edges}: {off:.1} dB off the tone");
        }
        // A compound clip inside a compound clip, each at its own speed.
        let (path_deep, inner) = sped_tone("group-deep", 48_000, (4_000_000, 4_000_000), 1.0);
        let middle = grouped_at(inner, (2_000_000, 3_000_000), 1.5);
        let mut draft = grouped_at(middle, (1_600_000, 2_000_000), 1.25);
        draft.id = "outermost".into();
        let mixed = followed_in_windows(&draft, 0, 1_600_000, 33_333);
        let off = off_a_sine(&mixed[4_800..mixed.len() - 4_800], 1_000.0);
        assert!(off < -50.0, "two deep: {off:.1} dB off the tone");
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&path_deep);
    }

    #[test]
    fn a_seek_a_reverse_and_a_followed_pitch_keep_a_compound_clips_tone() {
        let (path, inner) = sped_tone("group-seek", 48_000, (4_000_000, 4_000_000), 1.0);
        let mut draft = grouped_at(inner, (2_000_000, 3_000_000), 1.5);
        // From the middle on, as a player started there asks.
        let seek = followed_in_windows(&draft, 1_000_000, 2_000_000, 20_000);
        let off = off_a_sine(&seek[4_800..seek.len() - 4_800], 1_000.0);
        assert!(off < -70.0, "after a seek: {off:.1} dB off the tone");
        draft.tracks[0].segments[0].reverse = true;
        let backward = followed_in_windows(&draft, 0, 2_000_000, 33_333);
        let off = off_a_sine(&backward[4_800..backward.len() - 4_800], 1_000.0);
        assert!(off < -70.0, "backward: {off:.1} dB off the tone");
        // The pitch following the speed is one resample, joined the same.
        draft.tracks[0].segments[0].reverse = false;
        draft.tracks[0].segments[0].is_tone_modify = true;
        let raised = followed_in_windows(&draft, 0, 2_000_000, 33_333);
        let off = off_a_sine(&raised[4_800..raised.len() - 4_800], 1_500.0);
        assert!(off < -70.0, "pitch with speed: {off:.1} dB off the tone");
        let _ = std::fs::remove_file(&path);
    }

    /// The worst 20 ms of `samples` against the best sine of `hz` laid
    /// over each, in dB under that sine: one jump shows here, where the
    /// whole run would average it away.
    fn worst_off_a_sine(samples: &[f32], hz: f64) -> f64 {
        samples
            .as_chunks::<960>()
            .0
            .iter()
            .map(|window| off_a_sine(window, hz))
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// `draft` with its one compound clip a second time on a row of its
    /// own, `later` microseconds on: what a copy and a paste make, both
    /// clips playing the one material.
    fn used_twice(mut draft: Draft, later: i64) -> Draft {
        let mut copy = draft.tracks[0].segments[0].clone();
        copy.id = "copy".into();
        copy.target.start = Micros(copy.target.start.0 + later);
        let mut track = Track::main("copies");
        track.kind = TrackType::Audio;
        track.segments.push(copy);
        draft.duration = Micros(draft.duration.0 + later);
        draft.tracks.push(track);
        draft
    }

    /// A reader followed a clip by its id alone. A compound clip put on
    /// the timeline twice plays the clip inside it twice, so the two uses
    /// took the one run of windows from each other and the clip's stretch
    /// started again at every video frame, as before any of it was kept.
    #[test]
    fn a_sped_clip_in_a_compound_clip_used_twice_has_no_seam_at_each_frame() {
        let (path, inner) = sped_tone("twice-seam", 48_000, (2_000_000, 3_000_000), 1.5);
        // Both at once, one half a second after the other, and both at
        // another speed themselves.
        for (later, speed, target, source) in [
            (0, 1.0, 2_000_000, 2_000_000),
            (500_000, 1.0, 2_000_000, 2_000_000),
            (0, 1.25, 1_600_000, 2_000_000),
            (300_000, 0.8, 2_000_000, 1_600_000),
        ] {
            let once = grouped_at(inner.clone(), (target, source), speed);
            let draft = used_twice(once, later);
            for edges in [33_333, 33_367, 20_000] {
                let mixed = followed_in_windows(&draft, 0, target, edges);
                // Where both sound, clear of where each starts and ends.
                let from = usize::try_from(later * 48 / 1_000).unwrap() + 4_800;
                let off = worst_off_a_sine(&mixed[from..mixed.len() - 4_800], 1_000.0);
                assert!(
                    off < -70.0,
                    "{later} later at {speed}x, {edges}: {off:.1} dB off the tone"
                );
            }
        }
        let _ = std::fs::remove_file(&path);
    }

    /// A reversed compound clip asks for its child last window first. A
    /// stretch ran on only to the window after, so every clip at another
    /// speed inside one started again at every video frame.
    #[test]
    fn a_sped_clip_in_a_reversed_compound_clip_has_no_seam_at_each_frame() {
        let (path, inner) = sped_tone("back-seam", 48_000, (2_000_000, 3_000_000), 1.5);
        let (path_slow, slow) = sped_tone("back-slow", 48_000, (2_000_000, 1_600_000), 0.8);
        let (path_rate, other_rate) = sped_tone("back-rate", 44_100, (2_000_000, 2_000_000), 1.0);
        let mut backward_inside = inner.clone();
        backward_inside.tracks[0].segments[0].reverse = true;
        let mut raised = inner.clone();
        raised.tracks[0].segments[0].is_tone_modify = true;
        let cases = [
            (
                "1.5x inside",
                inner.clone(),
                1.0,
                2_000_000,
                2_000_000,
                1_000.0,
            ),
            ("0.8x inside", slow, 1.0, 2_000_000, 2_000_000, 1_000.0),
            (
                "another rate inside",
                other_rate,
                1.0,
                2_000_000,
                2_000_000,
                1_000.0,
            ),
            (
                "backward inside",
                backward_inside,
                1.0,
                2_000_000,
                2_000_000,
                1_000.0,
            ),
            (
                "pitch with speed inside",
                raised,
                1.0,
                2_000_000,
                2_000_000,
                1_500.0,
            ),
            (
                "both at 1.5x",
                inner.clone(),
                1.5,
                1_200_000,
                1_800_000,
                1_000.0,
            ),
        ];
        for (name, inside, speed, target, source, hz) in cases {
            let mut draft = grouped_at(inside, (target, source), speed);
            draft.tracks[0].segments[0].reverse = true;
            for edges in [33_333, 33_367, 20_000] {
                let mixed = followed_in_windows(&draft, 0, target, edges);
                assert_eq!(mixed.len(), usize::try_from(target * 48 / 1_000).unwrap());
                let off = worst_off_a_sine(&mixed[4_800..mixed.len() - 4_800], hz);
                assert!(off < -70.0, "{name}, {edges}: {off:.1} dB off the tone");
            }
        }
        // A compound clip at another speed inside a reversed one, over a
        // clip at another speed: all three are asked last window first.
        let middle = grouped_at(inner.clone(), (1_600_000, 2_000_000), 1.25);
        let mut draft = grouped_at(middle, (1_600_000, 1_600_000), 1.0);
        draft.id = "outermost".into();
        draft.tracks[0].segments[0].reverse = true;
        // And a reversed one inside a reversed one: first to last again.
        let mut turned = grouped_at(inner, (2_000_000, 2_000_000), 1.0);
        turned.tracks[0].segments[0].reverse = true;
        let mut twice = grouped_at(turned, (2_000_000, 2_000_000), 1.0);
        twice.id = "outermost".into();
        twice.tracks[0].segments[0].reverse = true;
        for (name, draft, target) in [
            ("a sped compound inside", draft, 1_600_000),
            ("reversed in reversed", twice, 2_000_000),
        ] {
            for edges in [33_333, 20_000] {
                let mixed = followed_in_windows(&draft, 0, target, edges);
                let off = worst_off_a_sine(&mixed[4_800..mixed.len() - 4_800], 1_000.0);
                assert!(off < -70.0, "{name}, {edges}: {off:.1} dB off the tone");
            }
        }
        for path in [path, path_slow, path_rate] {
            let _ = std::fs::remove_file(&path);
        }
    }

    /// A tone that grows louder through its file tells where in the file
    /// each moment of the mix was read: a reversed compound clip plays
    /// the same sound as the clip the right way round, last moment first.
    #[test]
    fn a_reversed_compound_clip_plays_what_it_plays_forward_from_the_end() {
        let path = temp("back-same");
        let samples: Vec<i16> = (0..48_000_u32 * 4)
            .map(|n| {
                let at = f64::from(n) / 48_000.0;
                let loud = 2_000.0 + 6_000.0 * at;
                ((std::f64::consts::TAU * 1_000.0 * at).sin() * loud) as i16
            })
            .collect();
        write_tone_at(&path, &samples, 48_000);
        let mut inner = audio_draft(&path.display().to_string(), 1.0, false);
        inner.duration = Micros(2_000_000);
        inner.materials.audios[0].duration = Micros(4_000_000);
        inner.tracks[0].segments[0].target = TimeRange::new(0, 2_000_000);
        inner.tracks[0].segments[0].source_range = Some(TimeRange::new(500_000, 3_000_000));
        inner.tracks[0].segments[0].speed = 1.5;
        let loud = |samples: &[f32]| -> Vec<f64> {
            samples
                .as_chunks::<960>()
                .0
                .iter()
                .map(|window| {
                    let sum: f64 = window.iter().map(|y| f64::from(*y).powi(2)).sum();
                    (sum / 960.0).sqrt()
                })
                .collect()
        };
        for (speed, target, source) in [(1.0, 2_000_000, 2_000_000), (1.25, 1_600_000, 2_000_000)] {
            let mut draft = grouped_at(inner.clone(), (target, source), speed);
            let forward = loud(&followed_in_windows(&draft, 0, target, 33_333));
            draft.tracks[0].segments[0].reverse = true;
            let mut backward = loud(&followed_in_windows(&draft, 0, target, 33_333));
            backward.reverse();
            assert_eq!(forward.len(), backward.len());
            // It grows by a tenth and more from end to end, so a window
            // read from another place in the file would show.
            assert!(forward[forward.len() - 6] > forward[5] * 1.5);
            for (at, (a, b)) in forward.iter().zip(&backward).enumerate() {
                if at >= 5 && at + 5 < forward.len() {
                    assert!(
                        (a - b).abs() < a * 0.02,
                        "{speed}x window {at}: {a} and {b}"
                    );
                }
            }
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_compound_clip_at_its_childs_speed_is_mixed_sample_for_sample_as_before() {
        let (path, inner) = sped_tone("group-plain", 48_000, (4_000_000, 4_000_000), 1.0);
        let mut draft = grouped_at(inner, (2_000_000, 2_000_000), 1.0);
        for reverse in [false, true] {
            draft.tracks[0].segments[0].reverse = reverse;
            let followed = followed_in_windows(&draft, 0, 2_000_000, 33_333);
            let alone = mixed_in_windows(&draft, 0, 2_000_000, 33_333);
            assert!(followed == alone, "reverse {reverse}");
        }
        // And a file clip in no compound clip is untouched by the keeping.
        let (path_file, plain) = sped_tone("group-none", 48_000, (2_000_000, 3_000_000), 1.5);
        let followed = followed_in_windows(&plain, 0, 2_000_000, 33_333);
        assert!(followed == mixed_in_windows(&plain, 0, 2_000_000, 33_333));
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&path_file);
    }

    #[test]
    fn a_seek_into_a_sped_clip_and_a_reversed_one_keep_the_tone() {
        let (path, mut draft) = sped_tone("speed-seek", 48_000, (2_000_000, 3_000_000), 1.5);
        // From the middle on, as a player started there asks.
        let seek = mixed_in_windows(&draft, 1_000_000, 2_000_000, 20_000);
        let off = off_a_sine(&seek[4_800..seek.len() - 4_800], 1_000.0);
        assert!(off < -70.0, "after a seek: {off:.1} dB off the tone");
        draft.tracks[0].segments[0].reverse = true;
        let backward = mixed_in_windows(&draft, 0, 2_000_000, 33_333);
        let off = off_a_sine(&backward[4_800..backward.len() - 4_800], 1_000.0);
        assert!(off < -70.0, "backward: {off:.1} dB off the tone");
        // The pitch following the speed is one resample, joined the same.
        draft.tracks[0].segments[0].reverse = false;
        draft.tracks[0].segments[0].is_tone_modify = true;
        let raised = mixed_in_windows(&draft, 0, 2_000_000, 33_333);
        let off = off_a_sine(&raised[4_800..raised.len() - 4_800], 1_500.0);
        assert!(off < -70.0, "pitch with speed: {off:.1} dB off the tone");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_file_at_another_rate_joins_its_windows_at_speed_one_and_at_others() {
        let (path, draft) = sped_tone("rate-seam", 44_100, (2_000_000, 2_000_000), 1.0);
        for edges in [33_333, 33_367, 20_000] {
            let mixed = mixed_in_windows(&draft, 0, 2_000_000, edges);
            let off = off_a_sine(&mixed[4_800..mixed.len() - 4_800], 1_000.0);
            assert!(off < -70.0, "{edges}: {off:.1} dB off the tone");
        }
        let (path_fast, fast) = sped_tone("rate-speed", 44_100, (2_000_000, 3_000_000), 1.5);
        let mixed = mixed_in_windows(&fast, 0, 2_000_000, 33_367);
        let off = off_a_sine(&mixed[4_800..mixed.len() - 4_800], 1_000.0);
        assert!(off < -60.0, "44.1 kHz at 1.5x: {off:.1} dB off the tone");
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&path_fast);
    }

    /// The plain clip is still the file's own frames, read once each.
    #[test]
    fn a_clip_at_the_mix_rate_and_speed_one_is_still_the_file_as_it_is() {
        let (path, draft) = sped_tone("plain", 48_000, (2_000_000, 2_000_000), 1.0);
        assert!(matches!(ask_at(&draft, 0, 480), ClipPcm::Ready(pcm) if pcm.samples == 480));
        let mixed = mixed_in_windows(&draft, 0, 2_000_000, 33_367);
        for (n, sample) in mixed.iter().enumerate() {
            let turn = std::f64::consts::TAU * 1_000.0 * n as f64 / 48_000.0;
            let file = f32::from((turn.sin() * 16_000.0) as i16) / 32_767.0;
            assert!((sample - file).abs() < 1.0e-6, "sample {n}");
        }
        let (fast_path, fast) = sped_tone("timed", 48_000, (2_000_000, 3_000_000), 1.5);
        assert!(matches!(ask_at(&fast, 0, 480), ClipPcm::Timed(pcm) if pcm.samples == 480));
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&fast_path);
    }

    #[test]
    fn a_voice_sounds_the_same_in_playback_windows_and_export_frames() {
        let path = voice_file("voice-windows");
        for id in ["echo", "church", "deep", "robot_character"] {
            let draft = voiced_draft(&path, id);
            // Playback's 20 ms windows and a 30 fps export's frames.
            let played = mixed_in_windows(&draft, 0, 2_000_000, 20_000);
            let exported = mixed_in_windows(&draft, 0, 2_000_000, 33_333);
            assert_eq!(played.len(), 96_000);
            assert!(played == exported, "{id} differs between the two");
            let mut plain = draft.clone();
            plain.tracks[0].segments[0].voice = None;
            let dry = mixed_in_windows(&plain, 0, 2_000_000, 20_000);
            assert!(played != dry, "{id} changed nothing");
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_voice_started_mid_clip_hears_the_sound_before_it() {
        let path = voice_file("voice-seek");
        for id in ["echo", "hall", "deep"] {
            let draft = voiced_draft(&path, id);
            let whole = mixed_in_windows(&draft, 0, 2_000_000, 20_000);
            let seek = mixed_in_windows(&draft, 1_500_000, 1_600_000, 20_000);
            let from = 72_000;
            let off = seek
                .iter()
                .zip(&whole[from..])
                .fold(0.0_f32, |off, (a, b)| off.max((a - b).abs()));
            assert!(off < 2.0e-3, "{id} is {off} off after a seek");
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn an_ear_voice_makes_a_mono_file_stereo_and_an_unknown_voice_plays_it_as_it_is() {
        let path = voice_file("voice-ear");
        let draft = voiced_draft(&path, "left_ear");
        let ClipPcm::Ready(pcm) = ask_at(&draft, 0, 480) else {
            panic!("not ready");
        };
        assert_eq!(pcm.layout, ChannelLayout::stereo());
        let samples = pcm.as_f32().expect("f32");
        assert!(samples.chunks(2).all(|pair| pair[1] == 0.0));
        assert!(samples.chunks(2).any(|pair| pair[0] != 0.0));

        let unknown = voiced_draft(&path, "speech_to_song");
        let mut plain = unknown.clone();
        plain.tracks[0].segments[0].voice = None;
        assert_eq!(
            values(&ask_at(&unknown, 0, 480)),
            values(&ask_at(&plain, 0, 480))
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_reversed_clip_plays_its_file_backward_from_the_end() {
        let path = ramp("reverse");
        let mut draft = audio_draft(&path.display().to_string(), 1.0, false);
        draft.tracks[0].segments[0].target = TimeRange::new(0, 1_000);
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 1_000));
        assert_eq!(values(&ask_at(&draft, 0, 4)), vec![0, 100, 200, 300]);

        draft.tracks[0].segments[0].reverse = true;
        assert_eq!(
            values(&ask_at(&draft, 0, 4)),
            vec![4_700, 4_600, 4_500, 4_400]
        );
        // The last window stops at the first sample instead of reading past it.
        let last = values(&ask_at(&draft, 980, 4));
        assert_eq!(last.last(), Some(&0), "{last:?}");
        assert!(last.windows(2).all(|pair| pair[0] > pair[1]), "{last:?}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_frozen_clip_is_ready_silence() {
        let path = ramp("freeze");
        let mut draft = audio_draft(&path.display().to_string(), 1.0, false);
        let mut video = MaterialVideo::new("tone");
        video.path = path.display().to_string();
        video.freeze = Some(FreezeInfo {
            timestamp: Micros(500),
            ..FreezeInfo::default()
        });
        draft.materials.audios.clear();
        draft.materials.videos.push(video);
        let heard = values(&ask_at(&draft, 0, 4));
        assert_eq!(heard, vec![0; 4]);
        let _ = std::fs::remove_file(&path);
    }

    fn heard_pcm(draft: &Draft) -> ClipPcm {
        let readers = readers();
        let mut heard = Heard::new();
        let mut pcm = ClipPcm::Missing;
        let _ = audio_slice(
            &Snapshot::new(draft),
            Micros(0),
            MixWindow {
                rate: 48_000,
                limiter: 0,
                frames: 4,
            },
            ClockKind::Playback,
            |segment, time, frames, rate| {
                pcm = heard.clip(ClipAsk {
                    readers: &readers,
                    draft,
                    revision: 1,
                    segment,
                    time,
                    frames,
                    rate,
                    root: None,
                })?;
                Ok(ClipPcm::Missing)
            },
        );
        pcm
    }

    #[test]
    fn a_relative_path_stays_in_the_project_and_a_parent_is_silent() {
        let root = temp("project");
        std::fs::create_dir_all(&root).expect("root");
        let tone = root.join("tone.wav");
        write_tone(&tone, &[32_767; 4]);
        let draft = audio_draft("tone.wav", 0.5, false);
        let mixed = mix_at(&draft, Some(&root));
        assert_eq!(mixed.pcm.as_f32(), Some(&[0.5; 4][..]));

        let name = format!("cutlass-heard-escape-{}.wav", std::process::id());
        let outside = root.join("..").join(&name);
        write_tone(&outside, &[32_767; 4]);
        let escaped = audio_draft(&format!("../{name}"), 1.0, false);
        let mixed = mix_at(&escaped, Some(&root));
        assert_eq!(mixed.contributed, 0);
        assert_eq!(mixed.pcm.samples, 0);

        let _ = std::fs::remove_file(&tone);
        let _ = std::fs::remove_file(&outside);
        let _ = std::fs::remove_dir(&root);
    }

    #[test]
    fn a_nested_file_keeps_the_child_samples_and_the_parent_gain() {
        let path = temp("nested");
        write_tone(&path, &[32_767; 4]);
        let child = audio_draft(&path.display().to_string(), 1.0, false);
        let mut draft = Draft::empty("parent");
        draft.duration = Micros(1_000_000);
        draft.materials.drafts.push(MaterialDraft {
            id: MaterialId::new("nest"),
            draft: Some(Box::new(child)),
            ..MaterialDraft::default()
        });
        let mut track = Track::main("parent");
        track.kind = TrackType::Audio;
        let mut segment = Segment::new("compound", "nest", TimeRange::new(0, 1_000_000));
        segment.volume = 0.5;
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        track.segments.push(segment);
        draft.tracks = vec![track];
        let mixed = mix_at(&draft, None);
        assert_eq!(mixed.contributed, 1);
        assert_eq!(mixed.pcm.as_f32(), Some(&[0.5; 4][..]));
        let _ = std::fs::remove_file(&path);
    }

    // --- Surround files against `ffmpeg -ac 2` ------------------------------

    fn has_ffmpeg() -> bool {
        std::process::Command::new("ffmpeg")
            .arg("-version")
            .stdout(std::process::Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    }

    fn ffmpeg(args: &[&str]) -> bool {
        std::process::Command::new("ffmpeg")
            .args(["-y", "-hide_banner", "-loglevel", "error"])
            .args(args)
            .status()
            .is_ok_and(|status| status.success())
    }

    fn f32le(path: &Path) -> Vec<f32> {
        std::fs::read(path)
            .expect("raw")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect()
    }

    /// `frames` of the playback mix at `time`, read through [`Heard`].
    fn heard_window(draft: &Draft, time: i64, frames: u32) -> cutlass_engine::MixResult {
        let readers = readers();
        let mut heard = Heard::new();
        audio_slice(
            &Snapshot::new(draft),
            Micros(time),
            MixWindow {
                rate: 48_000,
                limiter: 0,
                frames,
            },
            ClockKind::Playback,
            |segment, time, frames, rate| {
                heard.clip(ClipAsk {
                    readers: &readers,
                    draft,
                    revision: 1,
                    segment,
                    time,
                    frames,
                    rate,
                    root: None,
                })
            },
        )
        .expect("mix")
    }

    /// A clip that starts and ends inside mix windows plays its own part of
    /// the file: nothing before the clip's first source sample, and nothing
    /// after its last, though the file has sound on both sides.
    #[test]
    fn a_file_clip_with_edges_inside_mix_windows_plays_its_source_range_and_no_more() {
        // 48 samples, a millisecond: sample `k` is `k * 100`.
        let path = ramp("edges");
        let mut draft = audio_draft(&path.display().to_string(), 1.0, false);
        // Half a millisecond of the file from its sample 12, placed 125 us
        // (six samples) into the timeline.
        draft.tracks[0].segments[0].target = TimeRange::new(125, 500);
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(250, 500));
        // Four windows of 12 samples, 250 us each: the clip starts halfway
        // through the first and ends halfway through the third.
        let mut heard = Vec::new();
        for window in 0..4 {
            let mixed = heard_window(&draft, window * 250, 12);
            let got = mixed.pcm.samples;
            assert!(got == 0 || got == 12, "window {window} is {got} frames");
            let pcm = ClipPcm::Ready(mixed.pcm);
            heard.extend(values(&pcm));
            heard.resize(usize::try_from(window + 1).expect("index") * 12, 0);
        }
        let mut want = vec![0; 6];
        want.extend((12..36).map(|k| k * 100));
        want.resize(48, 0);
        assert_eq!(heard, want);
        let _ = std::fs::remove_file(&path);
    }

    /// The playback mix of `wav` beside ffmpeg's default stereo downmix of
    /// the same file. `scale` is what one of our samples is in ffmpeg's
    /// units: an s16 file is full scale at 32767 here and 32768 there.
    fn worst_against_ffmpeg(name: &str, wav: &Path, scale: f32) -> f32 {
        let reference = temp(&format!("{name}-reference"));
        assert!(ffmpeg(&[
            "-i",
            wav.to_str().unwrap(),
            "-ac",
            "2",
            "-f",
            "f32le",
            reference.to_str().unwrap(),
        ]));
        let theirs = f32le(&reference);
        let _ = std::fs::remove_file(&reference);
        let draft = audio_draft(&wav.display().to_string(), 1.0, false);
        // A tenth of a second in, so the window is not the file's start.
        let mixed = heard_window(&draft, 100_000, 4_800);
        assert_eq!(mixed.contributed, 1, "{name}");
        assert_eq!(mixed.pcm.layout, ChannelLayout::stereo(), "{name}");
        let ours = mixed.pcm.as_f32().expect("f32");
        assert_eq!(ours.len(), 9_600, "{name}");
        let theirs = &theirs[9_600..19_200];
        let worst = ours
            .iter()
            .zip(theirs)
            .map(|(ours, theirs)| (ours * scale - theirs).abs())
            .fold(0.0_f32, f32::max);
        let peak = theirs.iter().fold(0.0_f32, |peak, s| peak.max(s.abs()));
        eprintln!("{name}: peak {peak:.4}, worst difference from ffmpeg {worst:e}");
        worst
    }

    /// 5.1 and 7.1 wave files from ffmpeg play through the mix as the same
    /// stereo `ffmpeg -ac 2` makes of them. The 5.1 file is 16-bit with
    /// side surrounds (mask 0x60F); the 7.1 file is float (mask 0x63F).
    #[test]
    fn a_surround_wave_plays_as_ffmpeg_folds_it() {
        let six = temp("five-one.wav");
        let eight = temp("seven-one.wav");
        let tones = |channels: usize| {
            (0..channels)
                .map(|index| format!("0.{}*sin(2*PI*{}*t)", 9 - index, 110 * (index + 2)))
                .collect::<Vec<_>>()
                .join("|")
        };
        let five_one = format!("aevalsrc=exprs={}:c=5.1(side):s=48000:d=1", tones(6));
        let seven_one = format!("aevalsrc=exprs={}:c=7.1:s=48000:d=1", tones(8));
        if !has_ffmpeg() {
            eprintln!("not available: ffmpeg");
            return;
        }
        assert!(ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            &five_one,
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            six.to_str().unwrap(),
        ]));
        assert!(ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            &seven_one,
            "-c:a",
            "pcm_f32le",
            "-f",
            "wav",
            eight.to_str().unwrap(),
        ]));
        let tolerance = 1e-6;
        assert!(worst_against_ffmpeg("5.1 s16", &six, 32_767.0 / 32_768.0) <= tolerance);
        assert!(worst_against_ffmpeg("7.1 f32", &eight, 1.0) <= tolerance);
        let _ = std::fs::remove_file(&six);
        let _ = std::fs::remove_file(&eight);
    }

    /// Real sound from `../local-files`, spread by ffmpeg over 5.1, folds
    /// back the way ffmpeg folds it.
    #[test]
    fn real_sound_spread_over_five_one_folds_as_ffmpeg_does() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/Expo - You Don't Need a Mac to Build iOS Apps Anymore.m4a");
        if !source.is_file() {
            eprintln!("skipped: {} is missing", source.display());
            return;
        }
        if !has_ffmpeg() {
            eprintln!("not available: ffmpeg");
            return;
        }
        let wav = temp("real-five-one.wav");
        let spread = "pan=5.1|FL=c0|FR=c1|FC=0.5*c0+0.5*c1|LFE=c0|BL=0.8*c0|BR=0.8*c1";
        assert!(ffmpeg(&[
            "-ss",
            "30",
            "-t",
            "1",
            "-i",
            source.to_str().unwrap(),
            "-af",
            spread,
            "-ar",
            "48000",
            "-c:a",
            "pcm_f32le",
            "-f",
            "wav",
            wav.to_str().unwrap(),
        ]));
        assert!(worst_against_ffmpeg("real 5.1", &wav, 1.0) <= 1e-6);
        let _ = std::fs::remove_file(&wav);
    }
}
