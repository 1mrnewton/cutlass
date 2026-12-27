//! A clip's sound brought to the mix's rate and the clip's speed, one
//! window after another.
//!
//! [`resample`](crate::resample) and [`stretch`](crate::stretch) take a
//! whole buffer: cut into windows they start again at every cut, with no
//! sound to either side, and a kept pitch jumps there. A [`Stream`] is
//! given the sound around each window as well, and carries what one window
//! leaves for the next: where its read head stopped, and the grains still
//! sounding. Windows that follow each other then join as one pass would
//! have made them, whatever their lengths. A window that does not follow
//! the last one starts the stream again.
//!
//! Speed 1 is a resample on a grid that does not move from window to
//! window. A speed that takes the pitch with it is a resample at that
//! step. A kept pitch overlap-adds the same Hann grains as
//! [`stretch`](crate::stretch), each placed against the one before it.
//!
//! The grid is counted from the clip's first frame unless a window says
//! where it lies ([`StreamWindow::grid`]). Two pieces of one file that
//! meet at a cut are given the same grid and the file's sound past their
//! ends, and then make the samples the uncut file makes.

use cutlass_codec::access::Pcm;

use crate::Error;
use crate::buffer::{Input, as_i64};
use crate::resample::{RADIUS, accumulate, i0_beta};

/// One window of a clip, and the clip's own sound around it.
pub struct StreamWindow<'a> {
    /// The clip's sound at its own rate, before its speed. It reaches past
    /// the window on both sides by what [`reach`] asks, less only where the
    /// clip's sound starts or ends.
    pub source: &'a Pcm,
    /// The frame `source` starts at, counted from the clip's first.
    pub first: i64,
    /// Where the window's first sample reads, in frames of `source`'s rate
    /// counted from the clip's first.
    pub start: f64,
    /// The window's first sample, counted on the timeline from the clip's
    /// first. A window runs on from the last when this is where that one
    /// ended, give or take a sample.
    pub index: u64,
    /// Samples in the window, at `rate`.
    pub frames: u32,
    /// The mix's rate.
    pub rate: u32,
    /// Source time per timeline time across the window.
    pub speed: f64,
    pub keep_pitch: bool,
    /// Where one sample of the mix reads, counted as `start` is: the read
    /// head is put a whole number of the mix's samples from there. At speed
    /// 1 without grains every sample is then read at its own count from
    /// there, so a sample is the same whichever windows came before it and
    /// wherever `source` starts. `None` counts from the clip's first frame.
    pub grid: Option<f64>,
}

/// The frames of a clip's sound one window reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reach {
    /// Counted from the clip's first frame. Negative before it.
    pub first: i64,
    pub frames: u32,
}

/// What must stay the same for one window to run on from the last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    source_rate: u32,
    rate: u32,
    channels: usize,
    grains: bool,
}

/// The grains still sounding past a window's end.
#[derive(Clone, Debug)]
struct Overlap {
    /// Samples from the next window's start to its first grain.
    phase: usize,
    /// The sums and their weights for the next window's first samples.
    mixed: Vec<f64>,
    weight: Vec<f64>,
    /// The sound that followed the last grain where it was read: what the
    /// next grain is lined up with.
    follows: Vec<f32>,
}

/// One clip's run of windows. See the module docs.
#[derive(Clone, Debug, Default)]
pub struct Stream {
    shape: Option<Shape>,
    /// The timeline sample the next window starts at when it runs on.
    next: Option<u64>,
    /// Where the next sample reads, in source frames from the clip's first.
    read: f64,
    overlap: Option<Overlap>,
    /// The last window's sound at the mix's rate: the next window reads
    /// much of it again, and a resampled sample is not made twice.
    sound: Option<Sound>,
}

/// Grain length for a kept pitch: about 20 ms, even.
fn grain_len(rate: u32) -> usize {
    let twenty_ms = usize::try_from(rate / 50).unwrap_or(0);
    let window = twenty_ms.clamp(32, 2_048);
    window - window % 2
}

fn hann(index: usize, len: usize) -> f64 {
    let n = f64::from(u32::try_from(index).unwrap_or(0));
    let width = f64::from(u32::try_from(len).unwrap_or(1)).max(1.0);
    0.5 * (1.0 - (std::f64::consts::TAU * n / width).cos())
}

fn checked(speed: f64, source_rate: u32, rate: u32) -> Result<f64, Error> {
    if source_rate == 0 || rate == 0 {
        return Err(Error::Rate);
    }
    if !speed.is_finite() || speed <= 0.0 {
        return Err(Error::Speed);
    }
    Ok(f64::from(source_rate) / f64::from(rate))
}

/// The frames of the clip's sound a window needs around it: the window's
/// own, the grains and filter taps that reach past it, and the sample or
/// two a window's time may be off by.
pub fn reach(
    start: f64,
    frames: u32,
    source_rate: u32,
    rate: u32,
    speed: f64,
    keep_pitch: bool,
) -> Result<Reach, Error> {
    let ratio = checked(speed, source_rate, rate)?;
    if !start.is_finite() {
        return Err(Error::TooLong);
    }
    let step = speed * ratio;
    let taps = (RADIUS + 2) as f64;
    let span = f64::from(frames) * step;
    // The read head is carried from window to window, and may sit this far
    // from where a window's own time puts it.
    let slack = 2.0 * step + 2.0;
    let (low, high) = if keep_pitch && speed != 1.0 {
        let grain = grain_len(rate) as f64;
        // A grain is read up to a quarter of its length either side of
        // its place, and one that would run past the clip's last frame
        // is moved back to end there: a whole grain before the window.
        let before = (grain + 2.0) * ratio;
        let after = (grain * 1.25 + 2.0) * ratio;
        (
            start - before - slack - taps,
            start + span + after + slack + taps,
        )
    } else {
        (start - slack - taps, start + span + slack + taps)
    };
    let first = as_i64(low.floor()).ok_or(Error::TooLong)?;
    let past = as_i64(high.ceil()).ok_or(Error::TooLong)?;
    let frames = u32::try_from(past.saturating_sub(first)).map_err(|_| Error::TooLong)?;
    Ok(Reach { first, frames })
}

impl Stream {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The timeline sample the next window starts at to run on from the
    /// last, or `None` before the first window.
    #[must_use]
    pub fn next(&self) -> Option<u64> {
        self.next
    }

    /// Where that next window's first sample reads, counted as
    /// [`StreamWindow::start`] is.
    #[must_use]
    pub fn reads(&self) -> f64 {
        self.read
    }

    /// The window's `frames` samples at the mix's rate, in `source`'s
    /// layout. Where the clip has no sound the window is silent.
    pub fn window(&mut self, take: &StreamWindow<'_>) -> Result<Pcm, Error> {
        let input = Input::open(take.source)?;
        let ratio = checked(take.speed, input.rate, take.rate)?;
        if !take.start.is_finite() {
            return Err(Error::TooLong);
        }
        let shape = Shape {
            source_rate: input.rate,
            rate: take.rate,
            channels: input.channels,
            grains: take.keep_pitch && take.speed != 1.0,
        };
        let carried = self
            .next
            .filter(|next| self.shape == Some(shape) && next.abs_diff(take.index) <= 1);
        if carried.is_none() {
            self.overlap = None;
            self.read = on_grid(take.start, ratio, take.grid);
        }
        if self.shape != Some(shape) {
            self.sound = None;
        }
        self.shape = Some(shape);
        let frames = usize::try_from(take.frames).map_err(|_| Error::TooLong)?;
        let len = frames.checked_mul(input.channels).ok_or(Error::TooLong)?;
        let mut out = Vec::with_capacity(len);
        if frames > 0 {
            if shape.grains {
                self.grains(&input, take, ratio, frames, &mut out)?;
            } else {
                self.glide(&input, take, ratio, frames, &mut out);
            }
        }
        self.next = Some(
            carried
                .unwrap_or(take.index)
                .saturating_add(u64::from(take.frames)),
        );
        Pcm::from_f32(take.rate, input.layout.clone(), out).map_err(|_| Error::Layout)
    }

    /// Source frames per sample of this window, with the read head put
    /// back on the window's own time when it has come away from it. That
    /// time is good to a sample or so; a read head further off belongs to
    /// another stretch of the clip.
    fn step(&mut self, take: &StreamWindow<'_>, ratio: f64) -> f64 {
        let step = take.speed * ratio;
        if (self.read - take.start).abs() > 2.0 * step + 1.0 {
            self.read = on_grid(take.start, ratio, take.grid);
        }
        step
    }

    /// A resample whose read head carries on from the last window.
    fn glide(
        &mut self,
        input: &Input<'_>,
        take: &StreamWindow<'_>,
        ratio: f64,
        frames: usize,
        out: &mut Vec<f32>,
    ) {
        let step = self.step(take, ratio);
        let cutoff = if step > 1.0 { 1.0 / step } else { 1.0 };
        let norm = i0_beta();
        let first = take.first as f64;
        if let Some(grid) = take.grid.filter(|_| take.speed == 1.0) {
            // Each sample by its own count from the grid's place, not by
            // adding steps to where the last window stopped: those sums
            // round differently for each way the windows are cut.
            let count = ((self.read - grid) / ratio).round();
            for index in 0..frames {
                let center = grid + (count + index as f64) * ratio - first;
                read_frame(input, center, cutoff, norm, out);
            }
            self.read = grid + (count + frames as f64) * ratio;
            return;
        }
        for index in 0..frames {
            let center = self.read + index as f64 * step - first;
            read_frame(input, center, cutoff, norm, out);
        }
        self.read += frames as f64 * step;
    }

    /// Overlap-added grains, each lined up with the one before it, the
    /// last window's grains still sounding into this one.
    fn grains(
        &mut self,
        input: &Input<'_>,
        take: &StreamWindow<'_>,
        ratio: f64,
        frames: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), Error> {
        let channels = input.channels;
        let grain = grain_len(take.rate);
        let hop = grain / 2;
        // Grains are placed from the carried read head, not from each
        // window's own time, so where the windows are cut does not move
        // them.
        let step = self.step(take, ratio);
        let origin = self.read / ratio;
        let sound = Sound::around(
            input,
            take,
            ratio,
            origin,
            (frames, grain),
            self.sound.take(),
        )?;
        self.read += frames as f64 * step;
        if sound.frames() < grain || hop == 0 {
            // Less than one grain of sound: the nearest frame, as a
            // stretch of a buffer that short gives.
            self.overlap = None;
            for index in 0..frames {
                let at = nearest(origin + index as f64 * take.speed);
                for channel in 0..channels {
                    out.push(sound.held(at, channel));
                }
            }
            self.sound = Some(sound);
            return Ok(());
        }
        let total = frames.checked_add(grain).ok_or(Error::TooLong)?;
        let mut mixed = vec![0.0_f64; total.checked_mul(channels).ok_or(Error::TooLong)?];
        let mut weight = vec![0.0_f64; total];
        let mut start = 0_usize;
        let mut follows = Vec::new();
        let mut fresh = true;
        if let Some(held) = self.overlap.take() {
            for (slot, value) in mixed.iter_mut().zip(&held.mixed) {
                *slot = *value;
            }
            for (slot, value) in weight.iter_mut().zip(&held.weight) {
                *slot = *value;
            }
            start = held.phase;
            follows = held.follows;
            fresh = false;
        }
        let window: Vec<f64> = (0..grain).map(|tap| hann(tap, grain)).collect();
        while start < frames {
            let nominal = nearest(origin + start as f64 * take.speed);
            let delta = if fresh {
                0
            } else {
                sound.best(&follows, nominal, hop)
            };
            let analysis = sound.placed(nominal.saturating_add(delta), grain);
            for (tap, coeff) in window.iter().copied().enumerate() {
                let dst = start + tap;
                weight[dst] += coeff;
                let Some(frame) = sound.frame(analysis + tap as i64) else {
                    continue;
                };
                for (channel, sample) in frame.iter().enumerate() {
                    mixed[dst * channels + channel] += f64::from(*sample) * coeff;
                }
            }
            follows = sound.run(analysis + hop as i64, hop);
            fresh = false;
            start += hop;
        }
        for index in 0..frames {
            let scale = weight[index];
            for channel in 0..channels {
                let value = if scale > 1.0e-18 {
                    (mixed[index * channels + channel] / scale) as f32
                } else {
                    sound.held(nearest(origin + index as f64 * take.speed), channel)
                };
                out.push(value);
            }
        }
        self.overlap = Some(Overlap {
            phase: start - frames,
            mixed: mixed.split_off(frames * channels),
            weight: weight.split_off(frames),
            follows,
        });
        self.sound = Some(sound);
        Ok(())
    }
}

/// `start` moved to the nearest sample of the mix's rate, counted from the
/// clip's first frame: a clip at the mix's own rate then reads whole
/// frames, which are copied as they are. With `grid`, counted from there.
fn on_grid(start: f64, ratio: f64, grid: Option<f64>) -> f64 {
    match grid {
        Some(grid) => grid + ((start - grid) / ratio).round() * ratio,
        None => (start / ratio).round() * ratio,
    }
}

/// The nearest whole sample, a half going up. A position a rounding error
/// under a half goes up with it, so two runs that add the same steps in
/// another order land on the same sample.
fn nearest(position: f64) -> i64 {
    as_i64((position + 0.5 + 1.0e-6).floor()).unwrap_or(0)
}

/// One frame read at `center`, a position in `input`'s frames. A center on
/// a frame copies it when nothing has to be filtered out; no sound within
/// the kernel's reach is silence.
fn read_frame(input: &Input<'_>, center: f64, cutoff: f64, norm: f64, out: &mut Vec<f32>) {
    let whole = center.round();
    if cutoff >= 1.0
        && (center - whole).abs() < 1.0e-9
        && let Some(frame) = as_i64(whole)
            .and_then(|frame| usize::try_from(frame).ok())
            .filter(|frame| *frame < input.frames)
    {
        for channel in 0..input.channels {
            out.push(input.sample(frame, channel));
        }
        return;
    }
    let mut acc = [0.0_f64; 8];
    let weight = accumulate(&mut acc, input, center, cutoff, norm);
    for slot in acc.iter().take(input.channels) {
        out.push(if weight.abs() < 1.0e-20 {
            0.0
        } else {
            (slot / weight) as f32
        });
    }
}

/// The clip's sound at the mix's rate around one window, each sample at a
/// whole count of the mix's samples from the clip's first frame, so two
/// windows hold the same samples where they overlap.
#[derive(Clone, Debug)]
struct Sound {
    /// The sample `samples` starts at.
    first: i64,
    channels: usize,
    samples: Vec<f32>,
    /// The samples from here up to `whole_past` had every filter tap
    /// inside the sound they were made from, so more sound around them
    /// would not change them.
    whole_first: i64,
    whole_past: i64,
}

impl Sound {
    fn around(
        input: &Input<'_>,
        take: &StreamWindow<'_>,
        ratio: f64,
        origin: f64,
        (frames, grain): (usize, usize),
        last: Option<Self>,
    ) -> Result<Self, Error> {
        let channels = input.channels;
        let held = i64::try_from(input.frames).map_err(|_| Error::TooLong)?;
        let empty = Self {
            first: 0,
            channels,
            samples: Vec::new(),
            whole_first: 0,
            whole_past: 0,
        };
        if held == 0 {
            return Ok(empty);
        }
        // The samples whose place in the source is inside what was given.
        let have_low = as_i64((take.first as f64 / ratio).ceil()).ok_or(Error::TooLong)?;
        let have_high = as_i64(((take.first + held - 1) as f64 / ratio).floor())
            .ok_or(Error::TooLong)?
            .saturating_add(1);
        let reach = grain as f64;
        let want_low = as_i64((origin - reach - 2.0).floor()).ok_or(Error::TooLong)?;
        let want_high = as_i64((origin + frames as f64 * take.speed + reach * 1.25 + 2.0).ceil())
            .ok_or(Error::TooLong)?;
        let low = have_low.max(want_low);
        let high = have_high.min(want_high);
        if high <= low {
            return Ok(empty);
        }
        let count = usize::try_from(high - low).map_err(|_| Error::TooLong)?;
        let mut samples = Vec::with_capacity(count.checked_mul(channels).ok_or(Error::TooLong)?);
        let same_rate = input.rate == take.rate;
        let cutoff = if ratio > 1.0 { 1.0 / ratio } else { 1.0 };
        let norm = i0_beta();
        let last = last.filter(|last| !same_rate && last.channels == channels);
        let taps = RADIUS as f64 + 1.0;
        let (mut whole_first, mut whole_past) = (low, low);
        for sample in low..high {
            if same_rate {
                let frame = usize::try_from(sample - take.first).unwrap_or(usize::MAX);
                for channel in 0..channels {
                    samples.push(input.sample(frame, channel));
                }
                continue;
            }
            if let Some(made) = last
                .as_ref()
                .filter(|last| last.whole_first <= sample && sample < last.whole_past)
                .and_then(|last| last.frame(sample))
            {
                samples.extend_from_slice(made);
                if whole_past == sample {
                    whole_past = sample + 1;
                } else if whole_past <= whole_first {
                    (whole_first, whole_past) = (sample, sample + 1);
                }
                continue;
            }
            // `sample * source rate / mix rate`, the whole part and the
            // rest apart, so a long clip keeps its fractions.
            let product = i128::from(sample) * i128::from(input.rate);
            let den = i128::from(take.rate);
            let whole = product.div_euclid(den) - i128::from(take.first);
            let rest = product.rem_euclid(den) as f64 / f64::from(take.rate);
            let center = whole as f64 + rest;
            read_frame(input, center, cutoff, norm, &mut samples);
            if center - taps >= 0.0 && center + taps <= (held - 1) as f64 {
                if whole_past == sample {
                    whole_past = sample + 1;
                } else if whole_past <= whole_first {
                    (whole_first, whole_past) = (sample, sample + 1);
                }
            }
        }
        Ok(Self {
            first: low,
            channels,
            samples,
            whole_first,
            whole_past,
        })
    }

    fn frames(&self) -> usize {
        self.samples.len() / self.channels.max(1)
    }

    fn past(&self) -> i64 {
        self.first
            .saturating_add(i64::try_from(self.frames()).unwrap_or(i64::MAX))
    }

    fn frame(&self, at: i64) -> Option<&[f32]> {
        let index = usize::try_from(at.checked_sub(self.first)?).ok()?;
        let from = index.checked_mul(self.channels)?;
        self.samples.get(from..from.checked_add(self.channels)?)
    }

    /// The nearest sample held to `at`: silence when none is.
    fn held(&self, at: i64, channel: usize) -> f32 {
        let last = self.past().saturating_sub(1);
        if last < self.first {
            return 0.0;
        }
        self.frame(at.clamp(self.first, last))
            .and_then(|frame| frame.get(channel))
            .copied()
            .unwrap_or(0.0)
    }

    /// Up to `count` frames from `at`, fewer where the sound ends.
    fn run(&self, at: i64, count: usize) -> Vec<f32> {
        let from = at.clamp(self.first, self.past());
        let to = from
            .saturating_add(i64::try_from(count).unwrap_or(i64::MAX))
            .min(self.past());
        let index = |sample: i64| {
            usize::try_from(sample - self.first)
                .unwrap_or(0)
                .saturating_mul(self.channels)
        };
        self.samples
            .get(index(from)..index(to))
            .map_or_else(Vec::new, <[f32]>::to_vec)
    }

    /// A grain's first sample, kept where a whole grain is held.
    fn placed(&self, at: i64, grain: usize) -> i64 {
        let last = self
            .past()
            .saturating_sub(i64::try_from(grain).unwrap_or(i64::MAX));
        at.clamp(self.first, last.max(self.first))
    }

    /// How far from `nominal` the sound best matches `follows`, the sound
    /// that came after the last grain.
    fn best(&self, follows: &[f32], nominal: i64, hop: usize) -> i64 {
        let radius = i64::try_from(hop / 2).unwrap_or(1).max(1);
        let mut best = 0_i64;
        let mut best_score = self.score(follows, nominal);
        for delta in -radius..=radius {
            if delta == 0 {
                continue;
            }
            let next = self.score(follows, nominal.saturating_add(delta));
            if next > best_score {
                best_score = next;
                best = delta;
            }
        }
        best
    }

    fn score(&self, follows: &[f32], candidate: i64) -> f64 {
        if candidate < self.first || candidate >= self.past() {
            return f64::NEG_INFINITY;
        }
        let from = usize::try_from(candidate - self.first)
            .unwrap_or(0)
            .saturating_mul(self.channels);
        let Some(here) = self.samples.get(from..) else {
            return f64::NEG_INFINITY;
        };
        follows
            .iter()
            .zip(here)
            .map(|(left, right)| f64::from(*left) * f64::from(*right))
            .sum()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use cutlass_codec::access::{ChannelLayout, Pcm};

    use super::{Stream, StreamWindow, reach};
    use crate::{Error, resample, stretch};

    fn tone(hz: f64, rate: u32, frames: usize) -> Vec<f32> {
        (0..frames)
            .map(|n| (std::f64::consts::TAU * hz * n as f64 / f64::from(rate)).sin() as f32 * 0.5)
            .collect()
    }

    fn mono(samples: Vec<f32>, rate: u32) -> Pcm {
        Pcm::from_f32(rate, ChannelLayout::mono(), samples).unwrap()
    }

    /// How far `samples` are from the best sine of `hz` laid over them, in
    /// dB under that sine.
    fn off_a_sine(samples: &[f32], hz: f64, rate: u32) -> f64 {
        let (mut ss, mut sc, mut cc, mut ys, mut yc) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let turn = |n: usize| std::f64::consts::TAU * hz * n as f64 / f64::from(rate);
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

    /// The clip's whole sound played through a stream in windows of the
    /// given lengths, in turn, each handed only what [`reach`] asks for.
    fn played(source: &Pcm, rate: u32, speed: f64, keep_pitch: bool, windows: &[u32]) -> Vec<f32> {
        let all = source.as_f32().unwrap();
        let total = (f64::from(source.samples) / speed * f64::from(rate) / f64::from(source.rate))
            .floor() as u64;
        let mut stream = Stream::new();
        let mut out = Vec::new();
        let mut index = 0_u64;
        let mut turn = 0;
        while index < total {
            let frames = u64::from(windows[turn % windows.len()]).min(total - index) as u32;
            turn += 1;
            let start = index as f64 * speed * f64::from(source.rate) / f64::from(rate);
            let want = reach(start, frames, source.rate, rate, speed, keep_pitch).unwrap();
            let low = want.first.clamp(0, i64::from(source.samples));
            let high = (want.first + i64::from(want.frames)).clamp(low, i64::from(source.samples));
            let part = mono(all[low as usize..high as usize].to_vec(), source.rate);
            let window = stream
                .window(&StreamWindow {
                    source: &part,
                    first: low,
                    start,
                    index,
                    frames,
                    rate,
                    speed,
                    keep_pitch,
                    grid: None,
                })
                .unwrap();
            assert_eq!(window.samples, frames);
            assert_eq!(window.rate, rate);
            out.extend_from_slice(window.as_f32().unwrap());
            index += u64::from(frames);
        }
        out
    }

    /// The first sample two runs differ at, and by how much at most.
    fn same(left: &[f32], right: &[f32]) -> Option<(usize, f32)> {
        assert_eq!(left.len(), right.len());
        let first = left.iter().zip(right).position(|(a, b)| a != b)?;
        Some((first, worst(left, right)))
    }

    fn worst(left: &[f32], right: &[f32]) -> f32 {
        assert_eq!(left.len(), right.len());
        left.iter()
            .zip(right)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max)
    }

    /// The fault this module is for: a kept pitch cut into video frames
    /// was a new stretch thirty times a second, some 8 dB under the tone.
    #[test]
    fn a_kept_pitch_in_frame_windows_is_the_tone_one_pass_makes() {
        let source = mono(tone(1_000.0, 48_000, 96_000), 48_000);
        for speed in [1.5, 0.8, 2.0, 0.5, 1.3] {
            let whole = played(&source, 48_000, speed, true, &[u32::MAX]);
            let frames = played(&source, 48_000, speed, true, &[1_600]);
            let uneven = played(&source, 48_000, speed, true, &[1_601, 1_602, 7, 480, 3_000]);
            assert_eq!(same(&whole, &frames), None, "speed {speed}");
            assert_eq!(same(&whole, &uneven), None, "speed {speed}");
            let middle = &frames[4_800..frames.len() - 4_800];
            let off = off_a_sine(middle, 1_000.0, 48_000);
            assert!(off < -90.0, "speed {speed}: {off:.1} dB off the tone");
            // What it replaces: the same windows, each stretched alone.
            let mut alone = Vec::new();
            let all = source.as_f32().unwrap();
            let mut at = 0_usize;
            while alone.len() + 1_600 <= frames.len() {
                let count = (1_600.0 * speed) as usize;
                let part = mono(all[at..at + count].to_vec(), 48_000);
                alone.extend_from_slice(stretch(&part, speed, true).unwrap().as_f32().unwrap());
                at += count;
            }
            let before = off_a_sine(&alone[4_800..alone.len() - 4_800], 1_000.0, 48_000);
            assert!(before > -20.0, "speed {speed}: alone was {before:.1} dB");
        }
    }

    /// One window over the whole clip is the stretch this crate already
    /// made of a whole buffer.
    #[test]
    fn one_window_of_a_kept_pitch_is_the_whole_buffer_stretch() {
        let mut samples = tone(440.0, 48_000, 24_000);
        for (n, sample) in samples.iter_mut().enumerate() {
            *sample += (n as f32 * 0.37).sin() * 0.2;
        }
        let source = mono(samples, 48_000);
        for speed in [1.5, 0.75] {
            let old = stretch(&source, speed, true).unwrap();
            let new = played(&source, 48_000, speed, true, &[u32::MAX]);
            let old = old.as_f32().unwrap();
            let count = new.len().min(old.len()) - 2_000;
            assert!(
                worst(&old[..count], &new[..count]) < 1.0e-6,
                "speed {speed}"
            );
        }
    }

    #[test]
    fn a_resample_in_windows_is_one_pass_and_has_no_seam() {
        let source = mono(tone(1_000.0, 44_100, 88_200), 44_100);
        let whole = played(&source, 48_000, 1.0, true, &[u32::MAX]);
        for windows in [&[1_600][..], &[1_601, 1_602], &[1, 2, 3, 5_000]] {
            let cut = played(&source, 48_000, 1.0, true, windows);
            assert!(worst(&whole, &cut) < 1.0e-6, "{windows:?}");
            let off = off_a_sine(&cut[4_800..cut.len() - 4_800], 1_000.0, 48_000);
            assert!(off < -90.0, "{windows:?}: {off:.1} dB off the tone");
        }
        // The same grid a whole-buffer resample reads.
        let old = resample(&source, 48_000).unwrap();
        let old = old.as_f32().unwrap();
        assert!(worst(&old[..whole.len() - 64], &whole[..whole.len() - 64]) < 1.0e-6);
    }

    /// A file at another rate is resampled around each window for the
    /// grains to read; what two windows share is made once and is the
    /// same sound either way.
    #[test]
    fn a_kept_pitch_from_another_rate_joins_its_windows() {
        let source = mono(tone(1_000.0, 44_100, 88_200), 44_100);
        for speed in [1.5, 0.8] {
            let whole = played(&source, 48_000, speed, true, &[u32::MAX]);
            let cut = played(&source, 48_000, speed, true, &[1_601, 1_602]);
            assert!(worst(&whole, &cut) < 1.0e-5, "speed {speed}");
            let off = off_a_sine(&cut[4_800..cut.len() - 4_800], 1_000.0, 48_000);
            assert!(off < -70.0, "speed {speed}: {off:.1} dB off the tone");
        }
    }

    #[test]
    fn a_pitch_that_follows_the_speed_joins_its_windows() {
        for (rate, speed, heard) in [(48_000, 1.5, 1_500.0), (44_100, 0.8, 800.0)] {
            let source = mono(tone(1_000.0, rate, rate as usize * 2), rate);
            let whole = played(&source, 48_000, speed, false, &[u32::MAX]);
            let cut = played(&source, 48_000, speed, false, &[1_600, 1_601, 9]);
            assert!(worst(&whole, &cut) < 1.0e-5, "{rate} at {speed}");
            let off = off_a_sine(&cut[4_800..cut.len() - 4_800], heard, 48_000);
            assert!(off < -80.0, "{rate} at {speed}: {off:.1} dB off the tone");
        }
    }

    #[test]
    fn a_clip_at_the_mix_rate_and_speed_one_is_copied() {
        let samples: Vec<f32> = (0..5_000).map(|n| (n as f32 * 0.01).sin()).collect();
        let source = mono(samples.clone(), 48_000);
        let out = played(&source, 48_000, 1.0, true, &[1_600, 33]);
        assert_eq!(out, samples);
    }

    #[test]
    fn a_window_that_does_not_follow_starts_again_and_past_the_sound_is_silence() {
        let source = mono(tone(1_000.0, 48_000, 48_000), 48_000);
        let all = source.as_f32().unwrap();
        let ask = |stream: &mut Stream, index: u64| {
            let start = index as f64 * 1.5;
            let want = reach(start, 1_600, 48_000, 48_000, 1.5, true).unwrap();
            let low = want.first.clamp(0, 48_000);
            let high = (want.first + i64::from(want.frames)).clamp(low, 48_000);
            let part = mono(all[low as usize..high as usize].to_vec(), 48_000);
            let window = stream
                .window(&StreamWindow {
                    source: &part,
                    first: low,
                    start,
                    index,
                    frames: 1_600,
                    rate: 48_000,
                    speed: 1.5,
                    keep_pitch: true,
                    grid: None,
                })
                .unwrap();
            window.as_f32().unwrap().to_vec()
        };
        let mut stream = Stream::new();
        ask(&mut stream, 0);
        // A seek: the window is the one a new stream makes there.
        let jumped = ask(&mut stream, 16_000);
        assert_eq!(jumped, ask(&mut Stream::new(), 16_000));
        assert_eq!(stream.next(), Some(17_600));
        // Past the clip's last frame there is nothing to read.
        let past = ask(&mut stream, 64_000);
        assert_eq!(past.len(), 1_600);
        assert!(past.iter().all(|sample| *sample == 0.0));
    }

    #[test]
    fn stereo_keeps_its_sides_and_bad_asks_are_refused() {
        let left = tone(1_000.0, 48_000, 48_000);
        let both: Vec<f32> = left.iter().flat_map(|sample| [*sample, -*sample]).collect();
        let source = Pcm::from_f32(48_000, ChannelLayout::stereo(), both).unwrap();
        let take = |speed: f64, rate: u32| StreamWindow {
            source: &source,
            first: 0,
            start: 0.0,
            index: 0,
            frames: 4_800,
            rate,
            speed,
            keep_pitch: true,
            grid: None,
        };
        let window = Stream::new().window(&take(1.25, 48_000)).unwrap();
        assert_eq!(window.layout, ChannelLayout::stereo());
        let samples = window.as_f32().unwrap();
        assert_eq!(samples.len(), 9_600);
        assert!(
            samples
                .chunks(2)
                .all(|pair| (pair[0] + pair[1]).abs() < 1.0e-6)
        );
        assert!(samples.iter().any(|sample| sample.abs() > 0.2));
        for speed in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                Stream::new().window(&take(speed, 48_000)).unwrap_err(),
                Error::Speed
            );
            assert_eq!(
                reach(0.0, 1, 48_000, 48_000, speed, true).unwrap_err(),
                Error::Speed
            );
        }
        assert_eq!(
            Stream::new().window(&take(1.0, 0)).unwrap_err(),
            Error::Rate
        );
        assert_eq!(
            reach(f64::NAN, 1, 48_000, 48_000, 1.0, true).unwrap_err(),
            Error::TooLong
        );
        let mut start_nan = take(1.0, 48_000);
        start_nan.start = f64::INFINITY;
        assert_eq!(
            Stream::new().window(&start_nan).unwrap_err(),
            Error::TooLong
        );
        // No sound at all is a silent window, not an error.
        let none = Pcm::from_f32(48_000, ChannelLayout::mono(), Vec::new()).unwrap();
        let silent = Stream::new()
            .window(&StreamWindow {
                source: &none,
                ..take(1.5, 48_000)
            })
            .unwrap();
        assert_eq!(silent.as_f32().unwrap(), vec![0.0; 4_800]);
    }

    /// A resample on a grid, from sample `from` on, in windows of the
    /// given lengths, each window's own time `late` of a sample off.
    fn played_on_grid(source: &Pcm, grid: f64, from: u64, windows: &[u32], late: f64) -> Vec<f32> {
        let all = source.as_f32().unwrap();
        let ratio = f64::from(source.rate) / 48_000.0;
        let total = ((f64::from(source.samples) - grid) / ratio).floor() as u64;
        let mut stream = Stream::new();
        let mut out = Vec::new();
        let mut index = from;
        let mut turn = 0;
        while index < total {
            let frames = u64::from(windows[turn % windows.len()]).min(total - index) as u32;
            turn += 1;
            let start = grid + (index as f64 + late) * ratio;
            let want = reach(start, frames, source.rate, 48_000, 1.0, false).unwrap();
            let low = want.first.clamp(0, i64::from(source.samples));
            let high = (want.first + i64::from(want.frames)).clamp(low, i64::from(source.samples));
            let part = mono(all[low as usize..high as usize].to_vec(), source.rate);
            let window = stream
                .window(&StreamWindow {
                    source: &part,
                    first: low,
                    start,
                    index,
                    frames,
                    rate: 48_000,
                    speed: 1.0,
                    keep_pitch: false,
                    grid: Some(grid),
                })
                .unwrap();
            out.extend_from_slice(window.as_f32().unwrap());
            index += u64::from(frames);
            // The next sample's place, by its count from the grid.
            assert_eq!(stream.reads(), grid + index as f64 * ratio);
        }
        out
    }

    /// On a grid each sample is one place in the source, counted from the
    /// grid: the same bits however the windows are cut, wherever the
    /// stream starts, and with each window's time part of a sample off.
    #[test]
    fn a_resample_on_a_grid_is_the_same_bits_however_it_is_cut() {
        for source_rate in [44_100, 32_000, 96_000] {
            let source = mono(tone(1_000.0, source_rate, 30_000), source_rate);
            // Sample zero reads between two frames.
            let grid = 100.37;
            let whole = played_on_grid(&source, grid, 0, &[u32::MAX], 0.0);
            assert!(whole.len() > 9_000);
            let frames = played_on_grid(&source, grid, 0, &[1_600], 0.0);
            let uneven = played_on_grid(&source, grid, 0, &[1_601, 1_602, 1, 7, 480, 3_000], 0.0);
            let late = played_on_grid(&source, grid, 0, &[1_601, 1_602, 1, 7, 480], 0.4);
            let early = played_on_grid(&source, grid, 0, &[960, 1, 1_602], -0.4);
            assert_eq!(same(&whole, &frames), None, "{source_rate} Hz");
            assert_eq!(same(&whole, &uneven), None, "{source_rate} Hz");
            assert_eq!(same(&whole, &late), None, "{source_rate} Hz");
            assert_eq!(same(&whole, &early), None, "{source_rate} Hz");
            // A stream started part way in makes the samples from there.
            let rest = played_on_grid(&source, grid, 4_321, &[1_600, 3], 0.3);
            assert_eq!(same(&whole[4_321..], &rest), None, "{source_rate} Hz");
            // And they are the sound: a sine, not one with steps in it.
            let off = off_a_sine(&whole[480..whole.len() - 480], 1_000.0, 48_000);
            assert!(off < -90.0, "{source_rate} Hz: {off:.1} dB off the tone");
        }
    }
}
