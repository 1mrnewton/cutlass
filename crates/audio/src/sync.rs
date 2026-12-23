//! Lining two recordings of the same moment up by their sound.
//!
//! A camera and a separate recorder hear the same room through different
//! microphones, at different levels, with noise of their own. What they
//! share is timing: the phase of each frequency. [`match_sound`] cuts up to
//! sixteen short probes from the shorter recording, at its loudest places,
//! and looks for each one all through the other with a correlation that
//! weighs every frequency the same. A probe on its own can be wrong, so
//! they vote: the answer is the one line, place against time, that most of
//! them lie on. The slope of that line is how much faster one recorder's
//! clock ran.
//!
//! Sound that repeats exactly fits in more than one place. That is reported
//! as [`NoMatch::NotSure`], not guessed.

mod listen;
mod screen;

use std::fmt;
use std::sync::Arc;

use cutlass_pool::Pool;
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

use listen::RATE;
pub use listen::{Listener, Recording};
pub use screen::{Sketch, SoundScreen};

/// The most probes cut from a recording.
const PROBES: usize = 16;
/// The probes looked for first, everywhere. When they agree, the others are
/// only looked for where these say they are.
const FIRST: usize = 4;
/// A probe's length: eight seconds, or a quarter of a short recording.
/// Half and then a quarter of that when a short recording does not match.
const PROBE: usize = 8 * RATE as usize;
/// The shortest recording that is matched: two seconds.
const SHORTEST: usize = 2 * RATE as usize;
const SHORTEST_PROBE: usize = RATE as usize;
/// The shortest a second look cuts its probes: two seconds.
const LEAST_AGAIN: usize = 2 * RATE as usize;
/// The steps a stretch's loudest place is looked for in: a quarter second.
const STEP: usize = RATE as usize / 4;
/// A probe quieter than this has no sound in it. It is under the noise of a
/// 16-bit recording's quietest speech and over its last bit.
const SILENT: f32 = 3.0e-5;

/// The samples searched at once, and around one place.
const BLOCK: usize = 1 << 17;
const NEAR_BLOCK: usize = 1 << 16;
/// Below this there is more rumble than sound, in hertz.
const LOWEST: f32 = 150.0;
/// The places kept for each probe.
const PEAKS: usize = 3;
/// Two places closer than this, a quarter second, are one place and its
/// echo.
const APART: f64 = RATE as f64 / 4.0;
/// How far a probe may lie from the line it votes for: 10 ms. In a room
/// that rings, one probe is clearest on the straight sound and the next on
/// a wall's.
const TOLERANCE: f64 = 0.010 * RATE as f64;
/// How far around its place a probe is looked for again: 50 ms.
const AROUND: usize = RATE as usize / 20;
/// How far each probe may then lie from the place they share: 2 ms, and
/// 1 ms once they have been lined up on it.
const SHARED: [usize; 2] = [RATE as usize / 500, RATE as usize / 1_000];
/// How wrong a place is likely to be, in samples: 0.5 ms at first, and
/// 0.1 ms once all probes are lined up together.
const ROUGH: f64 = 0.000_5 * RATE as f64;
const CLOSE: f64 = 0.000_1 * RATE as f64;
/// The most two clocks may differ. Recorders differ by less than 100.
const MOST_DRIFT: f64 = 500.0e-6;

/// Heights are in units of the noise a correlation of unrelated sounds has.
/// A second look finds a probe where one stands out this much.
const LEAST_HEIGHT: f32 = 6.0;
/// The heights of the probes that agree must add up to this. Unrelated
/// recordings reached 24.
const LEAST_SUM: f32 = 60.0;
/// The first probes that are enough to look no further.
const STRONG_SUM: f32 = 120.0;
/// How many times better than any other place the answer must be.
const LEAST_MARGIN: f32 = 2.0;

/// Where one recording sits against another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoundMatch {
    /// Microseconds the other recording starts after the reference, right
    /// at the middle of what they share. Negative when it starts first.
    pub lag: i64,
    /// How much faster the other recorder's clock ran than the reference's,
    /// in parts per million.
    pub drift_ppm: f32,
    /// How much of the two recordings is of the same time, in microseconds.
    pub overlap: i64,
    /// How sure the match is, from 0 to 1.
    pub confidence: f32,
}

impl SoundMatch {
    /// How far apart the two are at each end of what they share when they
    /// are lined up at its middle, in microseconds.
    #[must_use]
    pub fn apart_at_ends(&self) -> i64 {
        (f64::from(self.drift_ppm.abs()) * 1.0e-6 * self.overlap as f64 / 2.0).round() as i64
    }
}

/// Why two recordings were not lined up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoMatch {
    /// One of them is silent.
    NoSound,
    /// One of them has too little sound to tell by.
    TooShort,
    /// They do not share a sound.
    Unmatched,
    /// They share a sound that fits in more than one place.
    NotSure,
    /// One of them is longer than twelve hours.
    TooLong,
    /// The caller asked to stop.
    Cancelled,
}

impl fmt::Display for NoMatch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::NoSound => "there is no sound to match",
            Self::TooShort => "there is too little sound to match",
            Self::Unmatched => "the sound does not match",
            Self::NotSure => "the sound repeats, so it fits in more than one place",
            Self::TooLong => "the recording is longer than 12 hours",
            Self::Cancelled => "cancelled",
        })
    }
}

impl std::error::Error for NoMatch {}

impl Recording {
    /// The recording's length in microseconds.
    #[must_use]
    pub fn micros(&self) -> i64 {
        micros(self.length as f64)
    }

    /// Whether there is any sound in it.
    #[must_use]
    pub fn has_sound(&self) -> bool {
        self.samples
            .chunks(SHORTEST_PROBE)
            .any(|piece| level(piece) >= SILENT)
    }
}

/// A piece of the shorter recording, looked for in the longer.
struct Probe {
    at: usize,
    length: usize,
}

impl Probe {
    fn middle(&self) -> f64 {
        self.at as f64 + self.length as f64 / 2.0
    }
}

/// A place a probe may be: its middle at `at` in the shorter recording is
/// `at + lag` in the longer.
#[derive(Clone, Copy)]
struct Place {
    probe: usize,
    at: f64,
    lag: f64,
    height: f32,
}

/// Lag against time in the shorter recording.
#[derive(Clone, Copy)]
struct Line {
    lag: f64,
    /// The time `lag` is at.
    at: f64,
    slope: f64,
}

impl Line {
    fn lag_at(&self, at: f64) -> f64 {
        self.lag + self.slope * (at - self.at)
    }
}

/// Find where `other` sits against `reference`. `cancelled` is asked before
/// each block of the search, from several threads.
pub fn match_sound(
    reference: &Recording,
    other: &Recording,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<SoundMatch, NoMatch> {
    if reference.too_long || other.too_long {
        return Err(NoMatch::TooLong);
    }
    if reference.length.min(other.length) < SHORTEST {
        return Err(NoMatch::TooShort);
    }
    let swapped = reference.length < other.length;
    let (long, short) = if swapped {
        (other, reference)
    } else {
        (reference, other)
    };
    let mut found = Err(NoMatch::Unmatched);
    for (look, length) in looks(short.length).enumerate() {
        let again = match_probes(long, short, swapped, probes(short, length), cancelled);
        if look == 0 || !matches!(again, Err(NoMatch::NoSound | NoMatch::TooShort)) {
            found = again;
        }
        if found != Err(NoMatch::Unmatched) {
            break;
        }
    }
    found
}

/// The lengths probes are cut to from a recording this long, each tried when
/// the one before it finds nothing.
///
/// Under two minutes there are fewer than sixteen probes, as they do not
/// share sound, and when only an end of the recording is shared too few of
/// them lie in it. More, shorter ones have to agree just as well.
fn looks(short: usize) -> impl Iterator<Item = usize> {
    let first = (short / 4).clamp(SHORTEST_PROBE, PROBE);
    std::iter::successors(Some(first), move |length| {
        (short / length < PROBES && length / 2 >= LEAST_AGAIN).then_some(length / 2)
    })
}

/// [`match_sound`] with the probes cut from the shorter recording. `swapped`
/// is whether that is the reference.
fn match_probes(
    long: &Recording,
    short: &Recording,
    swapped: bool,
    probes: Vec<Probe>,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<SoundMatch, NoMatch> {
    if probes.is_empty() || !long.has_sound() {
        return Err(NoMatch::NoSound);
    }
    if probes.len() < 2 {
        return Err(NoMatch::TooShort);
    }
    let need = probes.len().min(3);
    let search = Search {
        long,
        short,
        top: long.top.min(short.top),
        cancelled,
    };

    // Every `spread`-th probe first, so they cover the whole recording.
    let spread = probes.len().div_ceil(FIRST);
    let (first, rest): (Vec<usize>, Vec<usize>) =
        (0..probes.len()).partition(|index| index % spread == spread / 2);
    let mut places = search.everywhere(&probes, &first)?;
    let (mut line, mut margin) = (None, 0.0);
    if rest.len() > FIRST
        && let Some(vote) = Vote::of(&places)
        && vote.probes >= need
        && vote.sum >= STRONG_SUM
        && vote.margin >= LEAST_MARGIN
    {
        (line, margin) = (Some(vote.line), vote.margin);
    }
    if line.is_none() {
        places.extend(search.everywhere(&probes, &rest)?);
        let vote = Vote::of(&places).ok_or(NoMatch::Unmatched)?;
        if vote.probes < need || vote.sum < LEAST_SUM {
            return Err(NoMatch::Unmatched);
        }
        if vote.margin < LEAST_MARGIN {
            return Err(NoMatch::NotSure);
        }
        (line, margin) = (Some(vote.line), vote.margin);
    }
    let line = line.ok_or(NoMatch::Unmatched)?;

    // Look again right at the line, all probes together. In a room that
    // rings the first places scatter, and the slope through them can be
    // wrong; no drift at all is tried beside it.
    let flat = Line { slope: 0.0, ..line };
    let sloped = search.near(&probes, line, SHARED[0])?;
    let level = search.near(&probes, flat, SHARED[0])?;
    let line = if height_of(&level.0) > height_of(&sloped.0) {
        fit(&level.0, flat, CLOSE)
    } else {
        fit(&sloped.0, line, CLOSE)
    };
    let (found, expected) = search.near(&probes, line, SHARED[1])?;
    let line = fit(&found, line, CLOSE);
    let sum = height_of(&found);
    if found.len() < need || sum < LEAST_SUM {
        return Err(NoMatch::Unmatched);
    }

    // The part of the shorter recording's clock the longer one covers.
    let begins = line.lag_at(0.0);
    let pace = 1.0 + line.slope;
    let from = (-begins / pace).max(0.0);
    let to = ((long.length as f64 - begins) / pace).min(short.length as f64);
    let lag = line.lag_at((from + to) / 2.0);
    // The line runs along the shorter recording's clock. A clock that ran
    // fast counts more time for the same moment, so its lag falls.
    let drift = if swapped {
        line.slope
    } else {
        1.0 / pace - 1.0
    };
    let share = found.len() as f32 / expected.max(1) as f32;
    let strength = (sum / STRONG_SUM).min(1.0);
    let margin = (margin / (2.0 * LEAST_MARGIN)).min(1.0);
    Ok(SoundMatch {
        lag: micros(if swapped { -lag } else { lag }),
        drift_ppm: (drift * 1.0e6) as f32,
        overlap: micros((to - from).max(0.0)),
        confidence: (share.min(1.0) * strength * margin).sqrt(),
    })
}

fn micros(samples: f64) -> i64 {
    (samples * 1.0e6 / f64::from(RATE)).round() as i64
}

fn level(samples: &[f32]) -> f32 {
    let sum: f32 = samples.iter().map(|sample| sample * sample).sum();
    (sum / samples.len().max(1) as f32).sqrt()
}

/// The loudest place, `length` long, of each equal stretch of a recording. A
/// stretch with no sound gives none.
fn probes(recording: &Recording, length: usize) -> Vec<Probe> {
    let count = (recording.length / length).min(PROBES);
    // Steps, not samples, are added up, so a long sound wins over a click.
    let levels: Vec<f32> = recording.samples.chunks(STEP).map(level).collect();
    let steps = length / STEP;
    let mut probes = Vec::with_capacity(count);
    for index in 0..count {
        let from = (index * recording.length / count).div_ceil(STEP);
        let to = ((index + 1) * recording.length / count).saturating_sub(length) / STEP;
        let loudest = (from..=to.max(from))
            .filter_map(|step| {
                let end = (step + steps).min(levels.len());
                let sum: f32 = levels.get(step..end)?.iter().sum();
                Some((step, sum))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
        if let Some((step, sum)) = loudest
            && sum / steps.max(1) as f32 >= SILENT
        {
            probes.push(Probe {
                at: step * STEP,
                length,
            });
        }
    }
    probes
}

/// A transform there and back, and the part of it that is compared.
struct Band {
    size: usize,
    ahead: Arc<dyn Fft<f32>>,
    back: Arc<dyn Fft<f32>>,
    low: usize,
    high: usize,
}

impl Band {
    fn new(size: usize, top: f32) -> Self {
        let mut planner = FftPlanner::new();
        let bin = |hz: f32| (hz * size as f32 / RATE as f32) as usize;
        let low = bin(LOWEST);
        Self {
            size,
            ahead: planner.plan_fft_forward(size),
            back: planner.plan_fft_inverse(size),
            low,
            high: bin(top).clamp(low + 1, size / 2),
        }
    }

    /// The phase of each compared frequency of `samples` from `at`, where
    /// what is outside of them is silence. `None` when all of it is silent.
    fn phases(&self, samples: &[f32], at: i64, length: usize) -> Option<Vec<Complex32>> {
        let mut buffer = vec![Complex32::default(); self.size];
        let from = at.clamp(0, samples.len() as i64) as usize;
        let to = (at + length as i64).clamp(0, samples.len() as i64) as usize;
        let lead = (from as i64 - at).max(0) as usize;
        let mut heard = false;
        for (slot, sample) in buffer.iter_mut().skip(lead).zip(samples.get(from..to)?) {
            slot.re = *sample;
            heard |= *sample != 0.0;
        }
        if !heard {
            return None;
        }
        self.ahead.process(&mut buffer);
        buffer.truncate(self.high);
        buffer.drain(..self.low);
        for value in &mut buffer {
            let size = value.norm();
            *value = if size > 1.0e-9 {
                *value / size
            } else {
                Complex32::default()
            };
        }
        Some(buffer)
    }

    /// Slide two probes along a block at once: one answer is the real part,
    /// the other the imaginary. Unrelated sounds give a spread of 1.
    fn slide(
        &self,
        block: &[Complex32],
        one: &[Complex32],
        two: Option<&[Complex32]>,
    ) -> Vec<Complex32> {
        let mut out = vec![Complex32::default(); self.size];
        let scale = 1.0 / (2.0 * block.len().max(1) as f32).sqrt();
        for (index, (block, one)) in block.iter().zip(one).enumerate() {
            let a = block * one.conj() * scale;
            let b = two
                .and_then(|two| two.get(index))
                .map_or(Complex32::default(), |two| block * two.conj() * scale);
            let bin = self.low + index;
            out[bin] = a + b * Complex32::i();
            out[self.size - bin] = a.conj() + b.conj() * Complex32::i();
        }
        self.back.process(&mut out);
        out
    }
}

/// The place and height of the highest of `heights`.
fn highest(heights: impl Iterator<Item = f32>) -> Option<(usize, f32)> {
    heights.enumerate().max_by(|a, b| a.1.total_cmp(&b.1))
}

/// The place between samples where the peak at `index` is, from the height
/// on each side of it.
fn between(before: f32, at: f32, after: f32) -> f64 {
    let bend = before - 2.0 * at + after;
    if bend < 0.0 {
        f64::from(((before - after) / (2.0 * bend)).clamp(-0.5, 0.5))
    } else {
        0.0
    }
}

struct Search<'a> {
    long: &'a Recording,
    short: &'a Recording,
    top: f32,
    cancelled: &'a (dyn Fn() -> bool + Sync),
}

impl Search<'_> {
    /// The best places of the `picked` probes, all through the longer
    /// recording.
    fn everywhere(&self, probes: &[Probe], picked: &[usize]) -> Result<Vec<Place>, NoMatch> {
        let band = Band::new(BLOCK, self.top);
        let pool = Pool::shared();
        let length = probes.first().map_or(PROBE, |probe| probe.length);
        let known = pool.slices(picked.len(), |index| {
            let probe = probes.get(*picked.get(index)?)?;
            let phases = band.phases(&self.short.samples, probe.at as i64, probe.length)?;
            Some((*picked.get(index)?, phases))
        });
        let known: Vec<(usize, Vec<Complex32>)> = known.into_iter().flatten().collect();
        // Blocks overlap by a probe, so each place is whole in one. The
        // first starts before the recording, for a probe that hangs over.
        let hop = BLOCK - length;
        let blocks = (self.long.samples.len() + length).div_ceil(hop);
        let found = pool.slices(blocks, |block| {
            if (self.cancelled)() {
                return None;
            }
            let start = (block * hop) as i64 - length as i64;
            let mut places = Vec::new();
            let Some(heard) = band.phases(&self.long.samples, start, BLOCK) else {
                return Some(places);
            };
            for pair in known.chunks(2) {
                let Some((one, first)) = pair.first() else {
                    continue;
                };
                let two = pair.get(1);
                let slid = band.slide(&heard, first, two.map(|(_, phases)| phases.as_slice()));
                self.peaks(
                    &slid,
                    hop,
                    start,
                    &probes[*one],
                    *one,
                    |c| c.re,
                    &mut places,
                );
                if let Some((two, _)) = two {
                    self.peaks(
                        &slid,
                        hop,
                        start,
                        &probes[*two],
                        *two,
                        |c| c.im,
                        &mut places,
                    );
                }
            }
            Some(places)
        });
        let mut all: Vec<Place> = Vec::new();
        for places in found {
            all.extend(places.ok_or(NoMatch::Cancelled)?);
        }
        Ok(picked
            .iter()
            .flat_map(|probe| best(all.iter().filter(|place| place.probe == *probe).copied()))
            .collect())
    }

    /// The best places of one probe in a block it was slid along. A
    /// microphone wired the other way round gives a peak below zero.
    #[allow(clippy::too_many_arguments)]
    fn peaks(
        &self,
        slid: &[Complex32],
        hop: usize,
        start: i64,
        probe: &Probe,
        index: usize,
        part: fn(&Complex32) -> f32,
        places: &mut Vec<Place>,
    ) {
        let cell = APART as usize;
        let tops = slid[..hop]
            .chunks(cell)
            .enumerate()
            .filter_map(|(at, chunk)| {
                let (offset, height) = highest(chunk.iter().map(|value| part(value).abs()))?;
                let peak = at * cell + offset;
                let beside = |index: usize| slid.get(index).map_or(0.0, |value| part(value).abs());
                let before = beside((peak + slid.len() - 1) % slid.len());
                let exact = peak as f64 + between(before, height, beside(peak + 1));
                Some(Place {
                    probe: index,
                    at: probe.middle(),
                    lag: start as f64 + exact - probe.at as f64,
                    height,
                })
            });
        places.extend(best(tops));
    }

    /// `length` samples of the longer recording around `middle`, at the pace
    /// the shorter one's clock ran. Without this a probe is smeared: at
    /// 200 ppm its ends are 1.6 ms apart, several samples.
    fn at_pace(&self, middle: f64, length: usize, slope: f64) -> Vec<f32> {
        let samples = &self.long.samples;
        (0..length)
            .map(|index| {
                let at = middle + (index as f64 - (length / 2) as f64) * (1.0 + slope);
                let whole = at.floor();
                let ahead = at - whole;
                let whole = whole as i64;
                let sample = |index: i64| {
                    usize::try_from(index)
                        .ok()
                        .and_then(|index| samples.get(index))
                        .map_or(0.0, |sample| f64::from(*sample))
                };
                if ahead < 1.0e-6 {
                    return sample(whole) as f32;
                }
                // A sinc sixteen samples wide under a cosine window. Its
                // sine is the same at every tap but for its sign.
                let sine = (std::f64::consts::PI * ahead).sin() / std::f64::consts::PI;
                (-7..=8_i64)
                    .map(|tap| {
                        let x = ahead - tap as f64;
                        let sign = if tap % 2 == 0 { 1.0 } else { -1.0 };
                        let window = (std::f64::consts::PI * x / 17.0).cos();
                        sample(whole + tap) * sign * sine / x * window
                    })
                    .sum::<f64>() as f32
            })
            .collect()
    }

    /// Every probe looked for again close to where `line` puts it, at the
    /// one place that suits all of them, give or take `within` samples. Also
    /// says how many of them the longer recording should hold.
    fn near(
        &self,
        probes: &[Probe],
        line: Line,
        within: usize,
    ) -> Result<(Vec<Place>, usize), NoMatch> {
        let band = Band::new(NEAR_BLOCK, self.top);
        let slid = Pool::shared().slices(probes.len(), |index| {
            if (self.cancelled)() {
                return Err(NoMatch::Cancelled);
            }
            let Some(probe) = probes.get(index) else {
                return Ok(None);
            };
            let middle = probe.middle() + line.lag_at(probe.middle());
            if middle < 0.0 || middle > self.long.length as f64 {
                return Ok(None);
            }
            let around = self.at_pace(middle, probe.length + 2 * AROUND, line.slope);
            let heights = band
                .phases(&self.short.samples, probe.at as i64, probe.length)
                .zip(band.phases(&around, 0, around.len()))
                .map_or_else(Vec::new, |(phases, around)| {
                    band.slide(&around, &phases, None)[..=2 * AROUND]
                        .iter()
                        .map(|value| value.re.abs())
                        .collect()
                });
            Ok(Some((index, heights)))
        });
        let mut heard: Vec<(usize, Vec<f32>)> = Vec::new();
        for slid in slid {
            heard.extend(slid?);
        }
        let expected = heard.len();
        let Some(shared) = shared_place(&heard) else {
            return Ok((Vec::new(), expected));
        };
        let from = shared.saturating_sub(within);
        let places = heard
            .iter()
            .filter_map(|(index, heights)| {
                let probe = probes.get(*index)?;
                let close = heights.get(from..(shared + within + 1).min(heights.len()))?;
                let (peak, height) = highest(close.iter().copied())?;
                let peak = from + peak;
                let beside = |at: usize| heights.get(at).copied().unwrap_or(0.0);
                let before = peak.checked_sub(1).map_or(0.0, beside);
                let exact = peak as f64 + between(before, height, beside(peak + 1));
                (height >= LEAST_HEIGHT).then(|| Place {
                    probe: *index,
                    at: probe.middle(),
                    lag: line.lag_at(probe.middle()) + (exact - AROUND as f64) * (1.0 + line.slope),
                    height,
                })
            })
            .collect();
        Ok((places, expected))
    }
}

/// The place that suits all the probes best, of those around the line.
/// Added up, what one probe hears of the walls gives way to what they all
/// hear.
fn shared_place(heard: &[(usize, Vec<f32>)]) -> Option<usize> {
    let mut sums = vec![0.0_f32; 2 * AROUND + 1];
    for (_, heights) in heard {
        for (sum, height) in sums.iter_mut().zip(heights) {
            *sum += height;
        }
    }
    highest(sums.into_iter()).map(|(at, _)| at)
}

fn height_of(places: &[Place]) -> f32 {
    places.iter().map(|place| place.height).sum()
}

/// The highest [`PEAKS`] places, none close to a higher one.
fn best(places: impl Iterator<Item = Place>) -> Vec<Place> {
    let mut places: Vec<Place> = places.collect();
    places.sort_by(|a, b| b.height.total_cmp(&a.height));
    let mut kept: Vec<Place> = Vec::with_capacity(PEAKS);
    for place in places {
        if kept.len() == PEAKS {
            break;
        }
        if kept
            .iter()
            .all(|kept| (kept.lag - place.lag).abs() >= APART)
        {
            kept.push(place);
        }
    }
    kept
}

/// The line most of the places lie on, counted by height.
struct Vote {
    line: Line,
    probes: usize,
    sum: f32,
    /// How many times higher the sum is than that of the best line
    /// elsewhere.
    margin: f32,
}

impl Vote {
    fn of(places: &[Place]) -> Option<Self> {
        let (line, on) = Self::best_line(places)?;
        let sum = height_of(&on);
        let elsewhere: Vec<Place> = places
            .iter()
            .filter(|place| (place.lag - line.lag_at(place.at)).abs() >= APART / 2.0)
            .copied()
            .collect();
        let next: f32 = Self::best_line(&elsewhere).map_or(0.0, |(_, on)| height_of(&on));
        Some(Self {
            line: fit(&on, line, ROUGH),
            probes: on.len(),
            sum,
            margin: if next > 0.0 { sum / next } else { f32::MAX },
        })
    }

    fn best_line(places: &[Place]) -> Option<(Line, Vec<Place>)> {
        let mut found: Option<(f32, Line, Vec<Place>)> = None;
        for (index, one) in places.iter().enumerate() {
            let flat = Line {
                lag: one.lag,
                at: one.at,
                slope: 0.0,
            };
            let through = places[index + 1..].iter().filter_map(|two| {
                let slope = (two.lag - one.lag) / (two.at - one.at);
                (two.probe != one.probe && slope.abs() <= MOST_DRIFT)
                    .then_some(Line { slope, ..flat })
            });
            for line in std::iter::once(flat).chain(through) {
                let on = Self::on(places, line);
                let sum = height_of(&on);
                if found.as_ref().is_none_or(|(most, ..)| sum > *most) {
                    found = Some((sum, line, on));
                }
            }
        }
        found.map(|(_, line, on)| (line, on))
    }

    /// Each probe's place on `line`. Places come grouped by probe, and two
    /// of one probe are too far apart to both lie on it.
    fn on(places: &[Place], line: Line) -> Vec<Place> {
        places
            .iter()
            .filter(|place| (place.lag - line.lag_at(place.at)).abs() <= TOLERANCE)
            .copied()
            .collect()
    }
}

/// The straight line closest to `places`, higher ones counting more. Places
/// close together in time say little about a slope, so it is held near zero
/// as much as `error` in a place allows against the 100 ppm two clocks may
/// well differ by.
fn fit(places: &[Place], before: Line, error: f64) -> Line {
    let total: f64 = places.iter().map(|place| f64::from(place.height)).sum();
    if total <= 0.0 {
        return before;
    }
    let mean = |value: fn(&Place) -> f64| {
        places
            .iter()
            .map(|place| f64::from(place.height) * value(place))
            .sum::<f64>()
            / total
    };
    let (at, lag) = (mean(|place| place.at), mean(|place| place.lag));
    let share = places.len() as f64 / total;
    let (mut spread, mut tilt) = (0.0, 0.0);
    for place in places {
        let weight = f64::from(place.height) * share;
        spread += weight * (place.at - at).powi(2);
        tilt += weight * (place.at - at) * (place.lag - lag);
    }
    let hold = (error / 100.0e-6).powi(2);
    Line {
        lag,
        at,
        slope: (tilt / (spread + hold)).clamp(-MOST_DRIFT, MOST_DRIFT),
    }
}

#[cfg(test)]
mod tests;
