//! A quick look that rules out most recordings that share no sound.
//!
//! Many clips of which none match have to be tried two by two, and
//! [`match_sound`](super::match_sound) spends the most on a pair that does
//! not match: every probe is looked for everywhere, three times over. Here
//! eight probes at a time are laid over one another, each where it is in its
//! recording, and looked for at once. Where the two recordings share a sound
//! the probes that hear it add up at one place; the others are noise, which
//! grows by less. What stands out nowhere is ruled out, and only the rest is
//! worth the whole search.

use rustfft::num_complex::Complex32;

use super::{BLOCK, Band, NoMatch, PROBE, Probe, RATE, Recording, SHORTEST, looks, probes};

/// The probes looked for at once.
const TOGETHER: usize = 8;
/// What does not stand out this much from the noise is ruled out. Of 42
/// pairs of real recordings that the search matches, by microphones good and
/// bad, the least stood out by 12.8. Most that do not match stay under 6.
pub(super) const STANDS_OUT: f32 = 6.5;
/// The places a peak is measured against, about two seconds of them.
const AROUND: usize = 1 << 13;
/// A frequency's sum is kept in one byte each way, this many steps to the
/// size one probe has.
const STEPS: f32 = 127.0 / TOGETHER as f32;

/// Rules pairs of recordings out before they are compared.
pub struct SoundScreen {
    band: Band,
}

/// What a [`SoundScreen`] looks for of a recording: a megabyte at most.
#[derive(Default)]
pub struct Sketch {
    /// For each length probes are cut to, the probes laid together.
    looks: Vec<Vec<Laid>>,
}

/// Up to [`TOGETHER`] probes laid over one another: the sum of their phases
/// at each frequency.
struct Laid {
    sums: Vec<[i8; 2]>,
    probes: usize,
}

impl Default for SoundScreen {
    fn default() -> Self {
        Self {
            band: Band::new(BLOCK, RATE as f32 / 2.0),
        }
    }
}

impl SoundScreen {
    /// `recording`, ready to be looked for in others.
    #[must_use]
    pub fn sketch(&self, recording: &Recording) -> Sketch {
        if recording.too_long || recording.length < SHORTEST {
            return Sketch::default();
        }
        let lay = |probes: Vec<Probe>| {
            probes
                .chunks(TOGETHER)
                .filter_map(|probes| self.lay(recording, probes))
                .collect()
        };
        Sketch {
            looks: looks(recording.length)
                .map(|length| lay(probes(recording, length)))
                .collect(),
        }
    }

    fn lay(&self, recording: &Recording, probes: &[Probe]) -> Option<Laid> {
        let high = self.common(recording.top);
        let mut sums = vec![Complex32::default(); high];
        let mut laid = 0;
        for probe in probes {
            let Some(phases) = self
                .band
                .phases(&recording.samples, probe.at as i64, probe.length)
            else {
                continue;
            };
            laid += 1;
            // Cut out, it starts at 0. Turned on by its place in the
            // recording, it is found where the recording starts, as every
            // other probe is.
            let turn = -std::f64::consts::TAU * (probe.at % BLOCK) as f64 / BLOCK as f64;
            for (index, (sum, phase)) in sums.iter_mut().zip(phases).enumerate() {
                let angle = turn * (self.band.low + index) as f64;
                let (sin, cos) = angle.sin_cos();
                *sum += phase * Complex32::new(cos as f32, sin as f32);
            }
        }
        let byte = |value: f32| (value * STEPS).round() as i8;
        (laid > 0).then(|| Laid {
            sums: sums
                .iter()
                .map(|sum| [byte(sum.re), byte(sum.im)])
                .collect(),
            probes: laid,
        })
    }

    /// The frequencies compared with a recording that has none over `top`.
    fn common(&self, top: f32) -> usize {
        let top = (top * BLOCK as f32 / RATE as f32) as usize;
        top.clamp(self.band.low + 1, self.band.high) - self.band.low
    }

    /// Whether `reference` and `other` may share a sound. No is as good as
    /// [`NoMatch::Unmatched`]; yes says nothing, and is the answer for what
    /// this cannot tell, such as recordings that are too short.
    ///
    /// It works on the caller's thread alone, so a caller with many pairs
    /// runs them side by side.
    pub fn may_match(
        &self,
        (reference, its): (&Recording, &Sketch),
        (other, others): (&Recording, &Sketch),
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<bool, NoMatch> {
        let (long, short, sketch) = if reference.length < other.length {
            (other, reference, its)
        } else {
            (reference, other, others)
        };
        if long.too_long || sketch.looks.iter().all(Vec::is_empty) {
            return Ok(true);
        }
        let most = self.stands_out(long, short, sketch, STANDS_OUT, cancelled)?;
        // Nothing at all is silence, which the search says so of.
        Ok(most >= STANDS_OUT || most == 0.0)
    }

    /// How much the most of `short` stands out anywhere in `long`. Stops
    /// once that is `enough`.
    pub(super) fn stands_out(
        &self,
        long: &Recording,
        short: &Recording,
        sketch: &Sketch,
        enough: f32,
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<f32, NoMatch> {
        let common = self.common(long.top.min(short.top));
        let laid: Vec<Vec<Complex32>> = sketch
            .looks
            .iter()
            .flatten()
            .map(|laid| {
                let size = 1.0 / (STEPS * (laid.probes as f32).sqrt());
                laid.sums
                    .iter()
                    .take(common)
                    .map(|[re, im]| Complex32::new(f32::from(*re), f32::from(*im)) * size)
                    .collect()
            })
            .collect();
        // As in the whole search: every probe is whole in one block.
        let hop = BLOCK - PROBE;
        let blocks = (long.samples.len() + PROBE).div_ceil(hop);
        let mut most = 0.0_f32;
        for block in 0..blocks {
            if cancelled() {
                return Err(NoMatch::Cancelled);
            }
            let start = (block * hop) as i64 - PROBE as i64;
            let Some(mut heard) = self.band.phases(&long.samples, start, BLOCK) else {
                continue;
            };
            heard.truncate(common);
            for pair in laid.chunks(2) {
                let Some(one) = pair.first() else {
                    continue;
                };
                let slid = self.band.slide(&heard, one, pair.get(1).map(Vec::as_slice));
                for part in [|c: &Complex32| c.re, |c: &Complex32| c.im] {
                    most = most.max(clear_of_noise(&slid, part));
                }
                if most >= enough {
                    return Ok(most);
                }
            }
        }
        Ok(most)
    }
}

/// How many times over the noise around it the highest of `slid` is.
///
/// The noise is 1 on the whole, but short recordings and steady tones have
/// more of it at some places than at others.
fn clear_of_noise(slid: &[Complex32], part: impl Fn(&Complex32) -> f32) -> f32 {
    slid.chunks(AROUND)
        .map(|chunk| {
            let (mut high, mut power) = (0.0_f32, 0.0_f32);
            for value in chunk {
                let value = part(value);
                high = high.max(value.abs());
                power += value * value;
            }
            high / (power / chunk.len() as f32).sqrt().max(1.0)
        })
        .fold(0.0, f32::max)
}
