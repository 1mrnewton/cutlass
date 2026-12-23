//! Clips of one moment put on one clock.
//!
//! Every clip's sound is heard, and the longest clip with sound is the
//! reference. The others are matched to it, and one that misses is matched
//! to those already placed, so a camera that only shares its end with the
//! next one is still found. What no sound places goes by the files' own
//! clocks: a timecode first, then the time a file says it was made, and
//! last the reference's start. After each clip placed that way the sound is
//! tried again, as a clip that knows nothing else may match it.

use std::collections::HashSet;
use std::path::PathBuf;

use cutlass_audio::{NoMatch, Sketch, SoundScreen, match_sound};
use cutlass_engine::ReaderFactory;
use cutlass_model::TimeRange;
use cutlass_pool::Pool;

use super::{Heard, SoundMiss, hear};
use crate::MediaSource;

/// The most clips lined up at once.
const MOST: usize = 64;
/// With more clips than this, a pair is only compared in full when a quick
/// look does not rule it out, but for those with the reference: a day's worth
/// of clips that do not match is two thousand pairs.
const FEW: usize = 8;
/// Pairs looked at between two reports of how far it is.
const AT_ONCE: usize = 16;
/// How sure a place by timecode is at most: two clocks may be set wrong, or
/// run only while recording.
const TIMECODE: f32 = 0.8;
/// How sure a place by the time a file was made is at most.
const CREATED: f32 = 0.2;
/// How long after the others a timecode may put a clip, or before them:
/// an hour, for a camera started again after a break. Further off, it is
/// taken to be of something else.
const BREAK: i64 = 3_600_000_000;
/// Two clocks that part by more than this over what two clips share are
/// worth saying.
const DRIFT_SAID: i64 = 10_000;

/// A clip to line up: a file, and the part of it the clip plays.
#[derive(Clone, Debug, PartialEq)]
pub struct Take {
    pub path: PathBuf,
    pub range: TimeRange,
}

/// What a clip was placed by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// It is the clip the first of the others were matched to.
    Reference,
    Sound,
    /// The timecodes in two files.
    Timecode,
    /// The times two files say they were made. Always a guess.
    Created,
    /// Nothing: it starts with the reference.
    Start,
}

/// Two recorders' clocks running at different speeds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drift {
    /// How much faster this clip's clock ran, in parts per million.
    pub ppm: f32,
    /// How far apart the two clips are at each end of what they share, in
    /// microseconds. They are together at its middle.
    pub apart: i64,
}

impl Drift {
    /// Whether it moves the picture more than 10 ms over what the clips
    /// share.
    #[must_use]
    pub fn worth_saying(&self) -> bool {
        self.apart.saturating_mul(2) > DRIFT_SAID
    }
}

/// Where a clip belongs, and how that was found.
#[derive(Clone, Debug, PartialEq)]
pub struct LinedUp {
    /// When the clip starts, in microseconds from the reference's start.
    pub start: i64,
    pub method: Method,
    /// The clip it was placed by. `None` for the reference, and for one
    /// placed by nothing.
    pub against: Option<usize>,
    /// Clips with the same number are tied together by sound and timecode
    /// alone. How two clips with different ones sit is a guess.
    pub group: usize,
    /// From 0 to 1, and no more than that of the clip it was placed by.
    pub confidence: f32,
    /// Against the clip it was placed by. Only sound tells.
    pub drift: Option<Drift>,
    /// Why sound did not place it.
    pub missed: Option<SoundMiss>,
    /// How loud it is, in decibels under full scale. `None` for silence.
    pub loudness: Option<f32>,
    /// Whether it was recorded too loud, with the tops of its waves cut.
    pub clips: bool,
}

impl LinedUp {
    /// Why the clip is not placed by its sound, and what it went by.
    #[must_use]
    pub fn reason(&self) -> Option<String> {
        let why = self.missed?;
        Some(match self.method {
            Method::Reference | Method::Sound => why.to_string(),
            Method::Timecode => format!("{why}; placed by the files' timecode"),
            Method::Created => {
                format!("{why}; placed by when the files say they were made, which is a guess")
            }
            Method::Start => format!("{why}; placed at the start, to be moved by hand"),
        })
    }
}

/// Clips on one clock, in the order they were given.
#[derive(Clone, Debug, PartialEq)]
pub struct LineUp {
    pub reference: usize,
    pub clips: Vec<LinedUp>,
}

impl LineUp {
    /// How long after `first` the clip `other` starts, in microseconds.
    /// `None` when that is a guess: they are not tied together by sound and
    /// timecode alone.
    #[must_use]
    pub fn surely_after(&self, first: usize, other: usize) -> Option<i64> {
        let (first, other) = (self.clips.get(first)?, self.clips.get(other)?);
        (first.group == other.group).then(|| other.start.saturating_sub(first.start))
    }

    /// The clips whose places say how `first` and `other` sit: those on the
    /// way from each of them, by what it was placed against, to the first
    /// clip the two ways share.
    #[must_use]
    pub fn between(&self, first: usize, other: usize) -> Vec<&LinedUp> {
        let way = |from: usize| {
            let mut way = vec![from];
            let mut at = from;
            while let Some(next) = self.clips.get(at).and_then(|clip| clip.against)
                && way.len() <= self.clips.len()
            {
                way.push(next);
                at = next;
            }
            way
        };
        let (one, two) = (way(first), way(other));
        one.iter()
            .filter(|clip| !two.contains(clip))
            .chain(two.iter().filter(|clip| !one.contains(clip)))
            .filter_map(|clip| self.clips.get(*clip))
            .collect()
    }
}

/// Why nothing was lined up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineUpMiss {
    TooFew,
    TooMany,
    Cancelled,
}

impl std::fmt::Display for LineUpMiss {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooFew => formatter.write_str("it takes two clips or more to line them up"),
            Self::TooMany => write!(formatter, "at most {MOST} clips can be lined up at once"),
            Self::Cancelled => formatter.write_str("cancelled"),
        }
    }
}

impl std::error::Error for LineUpMiss {}

/// What [`line_up`] is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineUpStage {
    /// Reading the clips' sound. For clips that match, this is nearly all of
    /// the time.
    Listening,
    /// Comparing them two by two. Clips that match nothing are each tried
    /// against every other, which can take longer than reading them.
    Matching,
}

/// Put `takes` on one clock. `progress` is given the stage and how much of
/// it is done, from 0 to 1. `cancelled` is asked often, from several
/// threads.
///
/// A file that cannot be read is not an error: its clip is placed by what
/// else there is, and says so. All sound is held at 4 kHz until the end,
/// about 58 MB an hour.
pub fn line_up(
    readers: &ReaderFactory,
    takes: &[Take],
    progress: &mut dyn FnMut(LineUpStage, f32),
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<LineUp, LineUpMiss> {
    let mut files = Files { readers, takes };
    let lengths: Vec<i64> = takes.iter().map(|take| take.range.duration.0).collect();
    place(&lengths, &mut files, progress, cancelled)
}

/// Where a clip's sound and clocks come from.
trait Clips {
    fn hear(
        &mut self,
        clip: usize,
        cancelled: &dyn Fn() -> bool,
        done: &mut dyn FnMut(i64),
    ) -> Result<Heard, SoundMiss>;

    fn clocks(&mut self, clip: usize) -> Clocks;
}

/// What a file's clocks say at a clip's first moment, in microseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Clocks {
    /// The time of day, and how long its day is.
    timecode: Option<(i64, i64)>,
    /// Since the start of 1970.
    created: Option<i64>,
}

struct Files<'a> {
    readers: &'a ReaderFactory,
    takes: &'a [Take],
}

impl Clips for Files<'_> {
    fn hear(
        &mut self,
        clip: usize,
        cancelled: &dyn Fn() -> bool,
        done: &mut dyn FnMut(i64),
    ) -> Result<Heard, SoundMiss> {
        let take = self.takes.get(clip).ok_or(SoundMiss::Unreadable)?;
        let mut source = MediaSource::new(self.readers, &take.path);
        hear(&mut source, &take.range, cancelled, done)
    }

    fn clocks(&mut self, clip: usize) -> Clocks {
        let Some(take) = self.takes.get(clip) else {
            return Clocks::default();
        };
        let Ok(file) = self.readers.recorded(&take.path) else {
            return Clocks::default();
        };
        let into = take.range.start.0;
        Clocks {
            timecode: file
                .timecode
                // A counter that starts at midnight was never set.
                .filter(|code| code.start.0 != 0)
                .and_then(|code| Some((code.start.0.checked_add(into)?, code.day.0))),
            created: file
                .created
                .and_then(|seconds| seconds.checked_mul(1_000_000)?.checked_add(into)),
        }
    }
}

/// One clip while the others are placed.
struct Clip {
    length: i64,
    heard: Option<Heard>,
    missed: Option<SoundMiss>,
    clocks: Option<Clocks>,
    placed: Option<Place>,
}

#[derive(Clone, Copy)]
struct Place {
    start: i64,
    method: Method,
    against: Option<usize>,
    group: usize,
    confidence: f32,
    drift: Option<Drift>,
}

impl Clip {
    /// The recording, when there is sound in it.
    fn sound(&self) -> Option<&Heard> {
        self.heard
            .as_ref()
            .filter(|heard| heard.recording.has_sound())
    }
}

fn place(
    lengths: &[i64],
    source: &mut dyn Clips,
    progress: &mut dyn FnMut(LineUpStage, f32),
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<LineUp, LineUpMiss> {
    if lengths.len() < 2 {
        return Err(LineUpMiss::TooFew);
    }
    if lengths.len() > MOST {
        return Err(LineUpMiss::TooMany);
    }
    let total: f64 = lengths.iter().map(|length| length.max(&0)).sum::<i64>() as f64;
    let mut before = 0_i64;
    let mut clips = Vec::with_capacity(lengths.len());
    progress(LineUpStage::Listening, 0.0);
    for (index, length) in lengths.iter().enumerate() {
        let heard = source.hear(index, cancelled, &mut |done| {
            let done = before.saturating_add(done) as f64 / total.max(1.0);
            progress(LineUpStage::Listening, done as f32);
        });
        if cancelled() {
            return Err(LineUpMiss::Cancelled);
        }
        before = before.saturating_add((*length).max(0));
        let mut clip = Clip {
            length: (*length).max(0),
            missed: heard.as_ref().err().copied(),
            heard: heard.ok(),
            clocks: None,
            placed: None,
        };
        if clip.heard.is_some() && clip.sound().is_none() {
            clip.missed = Some(SoundMiss::Match(NoMatch::NoSound));
        }
        clips.push(clip);
    }

    // The longest first, and those with sound before the others.
    let mut order: Vec<usize> = (0..clips.len()).collect();
    order.sort_by_key(|index| {
        let clip = &clips[*index];
        (clip.sound().is_none(), std::cmp::Reverse(clip.length))
    });
    let reference = order.first().copied().ok_or(LineUpMiss::TooFew)?;
    let mut table = Table {
        clips,
        placed: Vec::new(),
        waiting: order,
        tried: HashSet::new(),
        looked: HashSet::new(),
        reference,
        sketches: None,
    };
    let pairs = table.pairs_left().max(1) as f32;
    let mut done = 0.0_f32;
    // Of all the pairs there are, how many need no more comparing. One
    // whose clips are both placed is done with too.
    let mut progress = |left: usize| {
        done = done.max(1.0 - left as f32 / pairs);
        progress(LineUpStage::Matching, done);
    };
    table.put(
        reference,
        Place {
            start: 0,
            method: Method::Reference,
            against: None,
            group: reference,
            confidence: 1.0,
            drift: None,
        },
    );
    while !table.waiting.is_empty() {
        if table.by_sound(&mut progress, cancelled)? {
            continue;
        }
        table.read_clocks(source);
        if table.by_timecode() || table.by_creation() {
            continue;
        }
        table.at_the_start();
    }
    progress(0);
    Ok(LineUp {
        reference,
        clips: table.lined_up(),
    })
}

struct Table {
    clips: Vec<Clip>,
    /// In the order they were placed.
    placed: Vec<usize>,
    /// In the order they are to be placed.
    waiting: Vec<usize>,
    /// Pairs whose sound was compared and did not match.
    tried: HashSet<(usize, usize)>,
    /// Pairs a quick look did not rule out.
    looked: HashSet<(usize, usize)>,
    reference: usize,
    /// What the quick look needs of each clip, once it is used.
    sketches: Option<(SoundScreen, Vec<Sketch>)>,
}

impl Table {
    fn put(&mut self, clip: usize, place: Place) {
        self.waiting.retain(|waiting| *waiting != clip);
        self.placed.push(clip);
        self.clips[clip].placed = Some(place);
    }

    /// The pairs that may still have to be compared: those of a waiting clip
    /// and any other, both with sound.
    fn pairs_left(&self) -> usize {
        let sounds = |clip: &&usize| self.clips[**clip].sound().is_some();
        let waiting = self.waiting.iter().filter(sounds).count();
        let untried = self.waiting.iter().filter(sounds).map(|clip| {
            let placed = self.placed.iter().filter(sounds);
            placed
                .filter(|other| !self.tried.contains(&(*clip, **other)))
                .count()
        });
        waiting * waiting.saturating_sub(1) / 2 + untried.sum::<usize>()
    }

    /// Note why `clip` was not placed by the sound of `other`.
    fn did_not_match(&mut self, clip: usize, other: usize, why: NoMatch) {
        self.tried.insert((clip, other));
        // Sound that fits twice says more than sound that fits nowhere,
        // whichever clip it was tried on.
        let missed = &mut self.clips[clip].missed;
        if missed.is_none() || why == NoMatch::NotSure {
            *missed = Some(SoundMiss::Match(why));
        }
    }

    /// Rule out the pairs that share no sound with a quick look at each.
    fn rule_out(
        &mut self,
        progress: &mut dyn FnMut(usize),
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<(), LineUpMiss> {
        let mut pairs = Vec::new();
        for &clip in &self.waiting {
            for &other in &self.placed {
                let pair = (clip, other);
                if other != self.reference
                    && !self.tried.contains(&pair)
                    && !self.looked.contains(&pair)
                    && self.clips[clip].sound().is_some()
                    && self.clips[other].sound().is_some()
                {
                    pairs.push(pair);
                }
            }
        }
        if pairs.is_empty() {
            return Ok(());
        }
        let pool = Pool::shared();
        if self.sketches.is_none() {
            let screen = SoundScreen::default();
            let sketches = pool.slices(self.clips.len(), |clip| {
                let heard = self.clips.get(clip).and_then(Clip::sound);
                heard
                    .filter(|_| !cancelled())
                    .map(|heard| screen.sketch(&heard.recording))
                    .unwrap_or_default()
            });
            self.sketches = Some((screen, sketches));
        }
        let mut left = self.pairs_left();
        for some in pairs.chunks(AT_ONCE) {
            let Some((screen, sketches)) = &self.sketches else {
                break;
            };
            let of = |clip: usize| {
                let heard = self.clips.get(clip)?.sound()?;
                Some((&heard.recording, sketches.get(clip)?))
            };
            let may = pool.slices(some.len(), |index| {
                let (clip, other) = some.get(index)?;
                Some(screen.may_match(of(*other)?, of(*clip)?, cancelled))
            });
            for (&(clip, other), may) in some.iter().zip(may) {
                match may {
                    Some(Err(_)) => return Err(LineUpMiss::Cancelled),
                    Some(Ok(false)) => {
                        self.did_not_match(clip, other, NoMatch::Unmatched);
                        left = left.saturating_sub(1);
                    }
                    Some(Ok(true)) | None => {
                        self.looked.insert((clip, other));
                    }
                }
            }
            progress(left);
        }
        // Sketches of nothing, made after a cancel, rule nothing out.
        if cancelled() {
            return Err(LineUpMiss::Cancelled);
        }
        Ok(())
    }

    /// Place one clip by its sound. False when none can be. `progress` is
    /// given the pairs left to compare.
    fn by_sound(
        &mut self,
        progress: &mut dyn FnMut(usize),
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<bool, LineUpMiss> {
        if self.clips.len() > FEW {
            self.rule_out(progress, cancelled)?;
        }
        let mut left = self.pairs_left();
        progress(left);
        for clip in self.waiting.clone() {
            for other in self.placed.clone() {
                if self.tried.contains(&(clip, other)) {
                    continue;
                }
                let (Some(heard), Some(lead), Some(at)) = (
                    self.clips[clip].sound(),
                    self.clips[other].sound(),
                    self.clips[other].placed,
                ) else {
                    continue;
                };
                match match_sound(&lead.recording, &heard.recording, cancelled) {
                    Ok(found) => {
                        self.clips[clip].missed = None;
                        self.put(
                            clip,
                            Place {
                                start: at.start.saturating_add(found.lag),
                                method: Method::Sound,
                                against: Some(other),
                                group: at.group,
                                confidence: found.confidence.min(at.confidence),
                                drift: Some(Drift {
                                    ppm: found.drift_ppm,
                                    apart: found.apart_at_ends(),
                                }),
                            },
                        );
                        return Ok(true);
                    }
                    Err(NoMatch::Cancelled) => return Err(LineUpMiss::Cancelled),
                    Err(why) => {
                        self.did_not_match(clip, other, why);
                        left = left.saturating_sub(1);
                        progress(left);
                    }
                }
            }
        }
        Ok(false)
    }

    fn read_clocks(&mut self, source: &mut dyn Clips) {
        for (index, clip) in self.clips.iter_mut().enumerate() {
            if clip.clocks.is_none() {
                clip.clocks = Some(source.clocks(index));
            }
        }
    }

    /// Place one clip by its file's timecode and that of one already placed.
    fn by_timecode(&mut self) -> bool {
        self.by_clock(Method::Timecode, &[0, BREAK], |clip, other| {
            let ((clip, _), (other, day)) = (clip.timecode?, other.timecode?);
            // The later one may have been started after midnight.
            let day = day.max(1);
            let apart = clip.checked_sub(other)?.rem_euclid(day);
            Some(if apart > day / 2 { apart - day } else { apart })
        })
    }

    /// Place one clip by when its file and that of one already placed say
    /// they were made.
    fn by_creation(&mut self) -> bool {
        self.by_clock(Method::Created, &[0], |clip, other| {
            clip.created?.checked_sub(other.created?)
        })
    }

    /// Place one clip `apart` after another, whose files' clocks are given
    /// to it, and no further from the clips it joins than each of `reach` in
    /// turn. 0 is sharing time with them, and a clock that says a clip does
    /// not is more likely set wrong than right: a place off by itself is a
    /// guess whatever put it there.
    fn by_clock(
        &mut self,
        method: Method,
        reach: &[i64],
        apart: impl Fn(&Clocks, &Clocks) -> Option<i64>,
    ) -> bool {
        for near in reach {
            for &clip in &self.waiting {
                for &other in &self.placed {
                    let (Some(clock), Some(lead), Some(at)) = (
                        &self.clips[clip].clocks,
                        &self.clips[other].clocks,
                        self.clips[other].placed,
                    ) else {
                        continue;
                    };
                    let Some(start) = apart(clock, lead).and_then(|by| at.start.checked_add(by))
                    else {
                        continue;
                    };
                    let gap = self.gap(at.group, start, self.clips[clip].length);
                    if gap > *near {
                        continue;
                    }
                    let sure = method == Method::Timecode && gap == 0;
                    let most = if sure { TIMECODE } else { CREATED };
                    self.put(
                        clip,
                        Place {
                            start,
                            method,
                            against: Some(other),
                            group: if sure { at.group } else { clip },
                            confidence: at.confidence.min(most),
                            drift: None,
                        },
                    );
                    return true;
                }
            }
        }
        false
    }

    /// The time between a clip of `length` at `start` and the nearest clip
    /// of `group`: 0 when they share some.
    fn gap(&self, group: usize, start: i64, length: i64) -> i64 {
        let end = start.saturating_add(length);
        self.clips
            .iter()
            .filter_map(|clip| Some((clip.placed?, clip.length)))
            .filter(|(place, _)| place.group == group)
            .map(|(place, length)| {
                let after = start.saturating_sub(place.start.saturating_add(length));
                let before = place.start.saturating_sub(end);
                // Clips that only touch share nothing.
                match after.max(before) {
                    0 => 1,
                    gap => gap.max(0),
                }
            })
            .min()
            .unwrap_or(i64::MAX)
    }

    fn at_the_start(&mut self) {
        if let Some(clip) = self.waiting.first().copied() {
            self.put(
                clip,
                Place {
                    start: 0,
                    method: Method::Start,
                    against: None,
                    group: clip,
                    confidence: 0.0,
                    drift: None,
                },
            );
        }
    }

    fn lined_up(self) -> Vec<LinedUp> {
        self.clips
            .into_iter()
            .filter_map(|clip| {
                let place = clip.placed?;
                let level = clip.heard.as_ref().map(|heard| &heard.level);
                Some(LinedUp {
                    start: place.start,
                    method: place.method,
                    against: place.against,
                    group: place.group,
                    confidence: place.confidence,
                    drift: place.drift,
                    missed: clip.missed,
                    loudness: level.and_then(super::Level::loudness),
                    clips: level.is_some_and(super::Level::clips),
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
