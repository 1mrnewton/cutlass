//! Lookahead peak limiter for the mixed buffer.
//!
//! Kind 0 skips the limiter. Any other kind limits. Samples are full-scale
//! `f32`, so an `i16` buffer is judged after dividing by 32767 and the
//! ceiling is 1.0 either way. Lookahead is 5 ms and release is 50 ms.
//! Those times are the usual limiter defaults; the trace did not record an
//! attack or a release. Kind 2 was traced with makeup gain 1.0, and no
//! other kind-specific law was traced, so every enabled kind uses unity
//! makeup.
//!
//! Channels share one gain, taken from the loudest channel. A buffer that
//! already sits inside the ceiling is copied.
//!
//! [`Limiter`] is the one an export masters its sound with: it takes the
//! mix as a stream, a window at a time, so its lookahead and release run
//! across the windows, and it holds a true-peak ceiling under full scale.

use std::collections::VecDeque;

use cutlass_codec::access::Pcm;

use crate::Error;
use crate::buffer::{Built, Input};

/// Taps on each side of a point the limiter reads between two samples.
/// Far more than the loudness meter's six: a short sinc smooths away the
/// highest frequencies, so behind a fast gain change it read a mix's
/// peaks over a decibel low, and the file then played above the ceiling.
const HALF_TAPS: usize = 32;
/// The Kaiser window's shape: its side lobes sit near -80 dB.
const KAISER_BETA: f64 = 8.0;

/// Full-scale ceiling for `f32` samples.
const CEILING: f32 = 1.0;

/// Limit `input` when `kind` is not 0.
///
/// Kind 0 copies the buffer, including peaks above full scale. An empty
/// buffer stays empty. A zero sample rate is refused.
pub fn limit(input: &Pcm, kind: i32) -> Result<Pcm, Error> {
    let source = Input::open(input)?;
    if kind == 0 || source.frames == 0 {
        return Ok(input.clone());
    }
    if peak_of(&source) <= CEILING {
        return Ok(input.clone());
    }
    let attack = lookahead_frames(source.rate);
    let release = release_frames(source.rate).max(1.0);
    let peaks = frame_peaks(&source);
    let envelope = lookahead_max(&peaks, attack);
    let mut out = Built::new(source.format, input.samples, source.channels)?;
    let mut gain = needed(envelope.first().copied().unwrap_or(0.0));
    let mut origin = gain;
    let mut origin_at = 0_usize;
    for (frame, env) in envelope.iter().copied().enumerate() {
        let target = needed(env);
        if target < gain {
            gain = target;
            origin = target;
            origin_at = frame;
        } else if gain < 1.0 {
            let elapsed = frame - origin_at;
            let risen = f64::from(origin) + (1.0 - f64::from(origin)) * (elapsed as f64 / release);
            gain = (risen as f32).min(target).min(1.0);
        }
        let cap = CEILING;
        for channel in 0..source.channels {
            let value = (source.sample(frame, channel) * gain).clamp(-cap, cap);
            out.push_unit(value);
        }
    }
    out.pack(source.rate, source.layout.clone())
}

fn lookahead_frames(rate: u32) -> usize {
    usize::try_from(rate / 200).unwrap_or(1).max(1)
}

fn release_frames(rate: u32) -> f64 {
    f64::from(rate / 20).max(1.0)
}

fn peak_of(input: &Input<'_>) -> f32 {
    let mut peak = 0.0_f32;
    for frame in 0..input.frames {
        for channel in 0..input.channels {
            let sample = input.sample(frame, channel).abs();
            if sample > peak {
                peak = sample;
            }
        }
    }
    peak
}

fn frame_peaks(input: &Input<'_>) -> Vec<f32> {
    let mut peaks = Vec::with_capacity(input.frames);
    for frame in 0..input.frames {
        let mut peak = 0.0_f32;
        for channel in 0..input.channels {
            let sample = input.sample(frame, channel).abs();
            if sample > peak {
                peak = sample;
            }
        }
        peaks.push(peak);
    }
    peaks
}

fn needed(peak: f32) -> f32 {
    if peak <= CEILING || peak == 0.0 {
        1.0
    } else {
        CEILING / peak
    }
}

fn lookahead_max(peaks: &[f32], attack: usize) -> Vec<f32> {
    let mut envelope = vec![0.0_f32; peaks.len()];
    let mut window: VecDeque<usize> = VecDeque::new();
    let mut right = 0_usize;
    for (frame, slot) in envelope.iter_mut().enumerate() {
        let end = (frame + attack).min(peaks.len());
        while right < end {
            while window
                .back()
                .is_some_and(|index| peaks[*index] <= peaks[right])
            {
                window.pop_back();
            }
            window.push_back(right);
            right += 1;
        }
        while window.front().is_some_and(|index| *index < frame) {
            window.pop_front();
        }
        if let Some(index) = window.front().copied() {
            *slot = peaks[index];
        }
    }
    envelope
}

/// The highest ceiling a [`Limiter`] takes: full scale.
pub const MAX_CEILING_DB: f32 = 0.0;
/// The lowest ceiling a [`Limiter`] takes, in dB under full scale.
pub const MIN_CEILING_DB: f32 = -24.0;

/// How much lower than the ceiling a mix a lossy encoder codes is limited,
/// in dB. Coding adds error that rides on the peaks: a hot, dense mix
/// limited to -1 dBTP came out of AAC at 128 to 320 kb/s, MP3 and Opus 0.3
/// to 1.2 dB over it (true peak read by FFmpeg's `ebur128`), and limited
/// 1.5 dB lower it stayed under.
pub const LOSSY_HEADROOM_DB: f32 = 1.5;

/// The ceiling, in dBTP, a [`Limiter`] runs at so a lossy file's true peak
/// stays under `ceiling_db`: [`LOSSY_HEADROOM_DB`] lower, but never under
/// [`MIN_CEILING_DB`].
#[must_use]
pub fn lossy_ceiling(ceiling_db: f32) -> f32 {
    (ceiling_db - LOSSY_HEADROOM_DB).max(MIN_CEILING_DB)
}

/// A true-peak lookahead limiter over interleaved `f32` frames, pushed in
/// pieces of any size.
///
/// Each frame's peak is its loudest sample, or the signal between it and
/// its neighbours when that is higher: read four times between samples
/// (twice from 96 kHz) through a 64-tap Kaiser-windowed sinc, long enough
/// to keep the highest frequencies a fast gain change leaves. Every channel takes one gain, the one that
/// keeps that peak at the ceiling. The gain falls over a 5 ms attack that
/// ends on the peak, as 5 ms of lookahead lets it, and recovers over a
/// 50 ms release; a stretch under the ceiling passes untouched.
///
/// The gain is the mean, over the attack, of the lowest gain any frame
/// in the next attack needs, so it is at or under every frame's own need
/// on that frame: no sample leaves above the ceiling, and the gain moves
/// without a step. The answer lags the input by [`Self::latency`] frames;
/// [`Self::finish`] lets out the rest. The frames out are the frames in,
/// one for one, at the same times.
/// The taps a [`Limiter`] reads its signal between samples with: one row
/// per point between two samples (three below 96 kHz, one below 192 kHz,
/// none above), each a Kaiser-windowed sinc over the last `2 * HALF_TAPS`
/// samples, oldest first, whose taps sum to 1. A row read after sample `n`
/// lands between samples `n - HALF_TAPS` and `n - HALF_TAPS + 1`.
fn interpolation_taps(rate: u32) -> Vec<[f64; 2 * HALF_TAPS]> {
    let points: u32 = match rate {
        0..96_000 => 4,
        96_000..192_000 => 2,
        _ => 1,
    };
    let pi = std::f64::consts::PI;
    let half = f64::from(u32::try_from(HALF_TAPS).unwrap_or(32));
    let edge = bessel_i0(KAISER_BETA);
    (1..points)
        .map(|point| {
            let fraction = f64::from(point) / f64::from(points);
            let mut row = [0.0; 2 * HALF_TAPS];
            let mut index = 0.0;
            for tap in &mut row {
                let offset = fraction + half - 1.0 - index;
                let sinc = (pi * offset).sin() / (pi * offset);
                let reach = offset / half;
                let window = if reach.abs() < 1.0 {
                    bessel_i0(KAISER_BETA * (1.0 - reach * reach).sqrt()) / edge
                } else {
                    0.0
                };
                *tap = sinc * window;
                index += 1.0;
            }
            let sum: f64 = row.iter().sum();
            row.map(|tap| tap / sum)
        })
        .collect()
}

/// The modified Bessel function of the first kind, order 0, by its series.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let mut k = 1.0;
    while term > sum * 1e-12 {
        term *= (x / (2.0 * k)) * (x / (2.0 * k));
        sum += term;
        k += 1.0;
    }
    sum
}

#[derive(Clone, Debug)]
pub struct Limiter {
    channels: usize,
    /// The ceiling, linear.
    ceiling: f32,
    /// Attack and lookahead, in frames.
    window: usize,
    /// How much of the way back to unity the gain is left each frame while
    /// it recovers.
    hold: f64,
    taps: Vec<[f64; 2 * HALF_TAPS]>,
    /// Per channel, its last `2 * HALF_TAPS` samples, oldest first.
    history: Vec<[f64; 2 * HALF_TAPS]>,
    /// Sample peaks of the frames not yet given a gain, oldest first.
    peaks: VecDeque<f32>,
    /// The peak between the last frame given a gain and the one before.
    between: f32,
    /// The gains the frames in the lookahead need, as (frame, gain), the
    /// gains rising from the front: the front is the window's least.
    needs: VecDeque<(u64, f32)>,
    /// The gain after the release, frame by frame, over the last attack.
    released: VecDeque<f64>,
    released_sum: f64,
    /// The input not yet let out, interleaved.
    delay: VecDeque<f32>,
    /// Frames pushed, and frames given a gain so far.
    pushed: u64,
    weighed: u64,
    /// Frames let out, the silence before the first pushed one included.
    out: u64,
    /// Silent frames taken before the first pushed one, so the first
    /// frames see their lookahead as every later one does. They are not
    /// let out.
    lead: u64,
    /// Frames the caller pushed; the rest are the silence `finish` adds.
    real: u64,
}

impl Limiter {
    /// A limiter for `channels` channels at `rate` holding the true peak
    /// at `ceiling_db` dB under full scale (dBTP).
    ///
    /// # Errors
    ///
    /// [`Error::Rate`] for a rate under 400 Hz, [`Error::Layout`] for no
    /// channels, and [`Error::Level`] for a ceiling that is not from
    /// [`MIN_CEILING_DB`] to [`MAX_CEILING_DB`].
    pub fn new(rate: u32, channels: u16, ceiling_db: f32) -> Result<Self, Error> {
        if rate < 400 {
            return Err(Error::Rate);
        }
        if channels == 0 {
            return Err(Error::Layout);
        }
        if !(MIN_CEILING_DB..=MAX_CEILING_DB).contains(&ceiling_db) {
            return Err(Error::Level);
        }
        let channels = usize::from(channels);
        let window = lookahead_frames(rate);
        let release = release_frames(rate);
        let mut limiter = Self {
            channels,
            ceiling: 10f32.powf(ceiling_db / 20.0),
            window,
            hold: (-1.0 / release).exp(),
            taps: interpolation_taps(rate),
            history: vec![[0.0; 2 * HALF_TAPS]; channels],
            peaks: VecDeque::with_capacity(HALF_TAPS + 1),
            between: 0.0,
            needs: VecDeque::with_capacity(window),
            released: std::iter::repeat_n(1.0, window).collect(),
            #[expect(clippy::cast_precision_loss, reason = "a few hundred frames")]
            released_sum: window as f64,
            delay: VecDeque::with_capacity((window + HALF_TAPS) * channels),
            pushed: 0,
            weighed: 0,
            out: 0,
            lead: window as u64 - 1,
            real: 0,
        };
        let silence = vec![0.0; channels];
        let mut none = Vec::new();
        for _ in 0..limiter.lead {
            limiter.step(&silence, &mut none);
        }
        Ok(limiter)
    }

    /// How many frames the answer lags the input: the lookahead, and the
    /// samples the reading between samples waits for.
    #[must_use]
    pub fn latency(&self) -> usize {
        self.window - 1 + HALF_TAPS
    }

    /// Limit the next frames of `samples`, interleaved, and append to `out`
    /// the frames that are ready, [`Self::latency`] behind.
    ///
    /// # Errors
    ///
    /// [`Error::Layout`] when the length is not a whole number of frames,
    /// and [`Error::NonFinite`] for a sample that is not a finite number;
    /// nothing of that piece is taken.
    pub fn push(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<(), Error> {
        if !samples.len().is_multiple_of(self.channels) {
            return Err(Error::Layout);
        }
        if samples.iter().any(|sample| !sample.is_finite()) {
            return Err(Error::NonFinite);
        }
        out.reserve(samples.len());
        for frame in samples.chunks_exact(self.channels) {
            self.real += 1;
            self.step(frame, out);
        }
        Ok(())
    }

    /// Let out the frames still held, so every frame pushed has come out.
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        let silence = vec![0.0; self.channels];
        while self.out < self.lead + self.real {
            self.step(&silence, out);
        }
    }

    /// Take one frame, and let out the one that is now ready, if any.
    fn step(&mut self, frame: &[f32], out: &mut Vec<f32>) {
        let mut peak = 0.0_f32;
        let mut between = 0.0_f64;
        for (channel, &sample) in frame.iter().enumerate() {
            peak = peak.max(sample.abs());
            let history = &mut self.history[channel];
            history.copy_within(1.., 0);
            history[2 * HALF_TAPS - 1] = f64::from(sample);
            for row in &self.taps {
                let point: f64 = row.iter().zip(history.iter()).map(|(t, s)| t * s).sum();
                between = between.max(point.abs());
            }
        }
        self.peaks.push_back(peak);
        self.delay.extend(frame.iter().copied());
        self.pushed += 1;
        // `between` lies between frames `pushed - 1 - HALF_TAPS` and the
        // one after, so the frame HALF_TAPS back now has both its sides.
        if self.pushed <= HALF_TAPS as u64 {
            return;
        }
        #[expect(clippy::cast_possible_truncation, reason = "a peak of f32 samples")]
        let after = between as f32;
        let own = self.peaks.pop_front().unwrap_or(0.0);
        let top = own.max(self.between).max(after);
        self.between = after;
        let need = if top > self.ceiling {
            self.ceiling / top
        } else {
            1.0
        };
        let frame_index = self.weighed;
        self.weighed += 1;
        while self.needs.back().is_some_and(|(_, gain)| *gain >= need) {
            self.needs.pop_back();
        }
        self.needs.push_back((frame_index, need));
        // The frame `window - 1` before this one now sees its whole
        // lookahead.
        let Some(ready) = (frame_index + 1).checked_sub(self.window as u64) else {
            return;
        };
        while self.needs.front().is_some_and(|(index, _)| *index < ready) {
            self.needs.pop_front();
        }
        let least = self.needs.front().map_or(1.0, |(_, gain)| f64::from(*gain));
        let previous = self.released.back().copied().unwrap_or(1.0);
        let recovered = 1.0 - (1.0 - previous) * self.hold;
        let released = least.min(recovered);
        self.released_sum += released - self.released.pop_front().unwrap_or(1.0);
        self.released.push_back(released);
        #[expect(clippy::cast_precision_loss, reason = "a few hundred frames")]
        let gain = (self.released_sum / self.window as f64).min(1.0);
        let keep = (self.lead..self.lead + self.real).contains(&self.out);
        self.out += 1;
        for _ in 0..self.channels {
            let sample = self.delay.pop_front().unwrap_or(0.0);
            if keep {
                #[expect(clippy::cast_possible_truncation, reason = "a gain of f32 samples")]
                let limited = (f64::from(sample) * gain) as f32;
                out.push(limited.clamp(-self.ceiling, self.ceiling));
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use cutlass_codec::access::{ChannelLayout, Pcm, SampleFormat};

    use super::{Limiter, limit};
    use crate::{Error, Meter};

    fn mono(samples: Vec<f32>) -> Pcm {
        match Pcm::from_f32(48_000, ChannelLayout::mono(), samples) {
            Ok(pcm) => pcm,
            Err(err) => panic!("pcm: {err:?}"),
        }
    }

    fn data(pcm: &Pcm) -> &[f32] {
        match pcm.as_f32() {
            Some(samples) => samples,
            None => panic!("expected f32"),
        }
    }

    #[test]
    fn a_buffer_inside_full_scale_is_copied() {
        let input = mono(vec![0.25, -0.5, 0.0, 1.0]);
        let output = limit(&input, 1).expect("limit");
        assert_eq!(data(&output), data(&input));
    }

    #[test]
    fn kind_zero_leaves_a_peak_above_full_scale() {
        let input = mono(vec![2.0, -1.5]);
        let output = limit(&input, 0).expect("limit");
        assert_eq!(data(&output), data(&input));
    }

    #[test]
    fn a_constant_over_full_scale_lands_on_the_ceiling() {
        let input = mono(vec![2.0; 64]);
        for kind in [1_i32, 2, -3] {
            let output = limit(&input, kind).expect("limit");
            assert_eq!(data(&output), &[1.0; 64], "kind {kind}");
        }
    }

    #[test]
    fn a_spike_never_exceeds_the_ceiling_and_stays_local() {
        let mut samples = vec![0.1_f32; 2_000];
        samples[1_000] = 4.0;
        let output = limit(&mono(samples), 1).expect("limit");
        let data = data(&output);
        for sample in data {
            assert!(sample.abs() <= 1.0 + 1.0e-5, "{sample}");
        }
        assert!((data[1_000] - 1.0).abs() < 1.0e-5, "{}", data[1_000]);
        assert_eq!(data[700], 0.1);
    }

    #[test]
    fn channels_share_the_gain_of_the_louder_one() {
        let input = match Pcm::from_f32(48_000, ChannelLayout::stereo(), vec![2.0, 0.5]) {
            Ok(pcm) => pcm,
            Err(err) => panic!("{err:?}"),
        };
        let output = limit(&input, 1).expect("limit");
        let samples = data(&output);
        assert!((samples[0] - 1.0).abs() < 1.0e-5, "{}", samples[0]);
        assert!((samples[1] - 0.25).abs() < 1.0e-5, "{}", samples[1]);
    }

    #[test]
    fn i16_full_scale_is_unchanged() {
        let input = match Pcm::from_i16(48_000, ChannelLayout::mono(), vec![0, 32_767, -32_767]) {
            Ok(pcm) => pcm,
            Err(err) => panic!("{err:?}"),
        };
        let output = limit(&input, 1).expect("limit");
        assert_eq!(output.format, SampleFormat::I16);
        assert_eq!(output.as_i16(), input.as_i16());
    }

    #[test]
    fn empty_input_stays_empty() {
        let input = mono(Vec::new());
        let output = limit(&input, 1).expect("limit");
        assert_eq!(output.samples, 0);
    }

    #[test]
    fn a_zero_rate_or_a_non_finite_sample_is_refused() {
        let broken = match Pcm::from_f32(0, ChannelLayout::mono(), vec![0.2]) {
            Ok(pcm) => pcm,
            Err(err) => panic!("{err:?}"),
        };
        assert_eq!(limit(&broken, 1), Err(Error::Rate));
        let input = mono(vec![f32::NAN]);
        assert_eq!(limit(&input, 1), Err(Error::NonFinite));
    }

    /// `samples` through a limiter in pieces of `piece` frames, then the
    /// rest it held.
    fn limited(samples: &[f32], channels: u16, ceiling: f32, piece: usize) -> Vec<f32> {
        let mut limiter = Limiter::new(48_000, channels, ceiling).expect("limiter");
        let mut out = Vec::new();
        for part in samples.chunks(piece * usize::from(channels)) {
            limiter.push(part, &mut out).expect("push");
        }
        limiter.finish(&mut out);
        out
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "test signals"
    )]
    fn tone(hz: f64, amplitude: f64, frames: usize, phase: f64) -> Vec<f32> {
        (0..frames)
            .map(|index| {
                let time = index as f64 / 48_000.0;
                (amplitude * (2.0 * std::f64::consts::PI * hz * time + phase).sin()) as f32
            })
            .collect()
    }

    fn true_peak_db(samples: &[f32], channels: usize) -> f64 {
        let mut meter = Meter::new(48_000, &vec![1.0; channels]).expect("meter");
        meter.push(samples).expect("measure");
        20.0 * meter.levels().true_peak.log10()
    }

    #[test]
    fn a_hot_mix_leaves_at_or_under_the_true_peak_ceiling() {
        // A 6 dB-over tone sampled off its tops, so its true peak is above
        // its samples, then a few spikes far past full scale.
        let mut left = tone(11_000.0, 2.0, 48_000, 0.7);
        left.extend(tone(440.0, 0.3, 24_000, 0.0));
        for at in [50_000, 60_000, 60_007] {
            left[at] = 6.0;
        }
        let stereo: Vec<f32> = left
            .iter()
            .flat_map(|&sample| [sample, sample * 0.5])
            .collect();
        assert!(true_peak_db(&stereo, 2) > 15.0);
        for ceiling in [-1.0_f32, -3.0, 0.0] {
            let out = limited(&stereo, 2, ceiling, 1_600);
            assert_eq!(out.len(), stereo.len(), "every frame comes out once");
            let peak = true_peak_db(&out, 2);
            assert!(
                peak <= f64::from(ceiling) + 0.01,
                "ceiling {ceiling}: true peak {peak:.3} dBTP"
            );
            let ceiling = 10f32.powf(ceiling / 20.0);
            assert!(out.iter().all(|sample| sample.abs() <= ceiling));
        }
    }

    #[test]
    fn a_mix_under_the_ceiling_passes_untouched() {
        let quiet = tone(997.0, 0.5, 9_600, 0.0);
        assert_eq!(limited(&quiet, 1, -1.0, 700), quiet);
        let empty: Vec<f32> = limited(&[], 2, -1.0, 100);
        assert!(empty.is_empty());
    }

    #[test]
    fn the_pieces_the_mix_comes_in_do_not_change_it() {
        let mut samples = tone(220.0, 1.6, 30_000, 0.3);
        samples[12_345] = -5.0;
        let whole = limited(&samples, 1, -1.0, samples.len());
        for piece in [1, 7, 801, 1_600, 4_096] {
            assert_eq!(
                limited(&samples, 1, -1.0, piece),
                whole,
                "pieces of {piece}"
            );
        }
    }

    #[test]
    fn a_spike_is_met_by_a_short_ramp_and_released() {
        // A quiet bed with one spike: the gain falls over the 5 ms before
        // it, lands the spike on the ceiling and climbs back over about
        // 50 ms; the bed further off is untouched.
        let mut samples = vec![0.1_f32; 48_000];
        samples[12_000] = 4.0;
        let out = limited(&samples, 1, -1.0, 1_600);
        let ceiling = 10f32.powf(-1.0 / 20.0);
        assert!((out[12_000] - ceiling).abs() < 1.0e-3, "{}", out[12_000]);
        assert_eq!(out[11_000], 0.1, "before the lookahead");
        assert!(out[11_900] < 0.1, "within the attack");
        // Each step of the gain is small: no click.
        for pair in out[11_700..12_000].windows(2) {
            assert!((pair[1] - pair[0]).abs() < 0.002, "{pair:?}");
        }
        assert!(out[12_100] < 0.1, "still releasing");
        assert!(
            (out[40_000] - 0.1).abs() < 1.0e-4,
            "released: {}",
            out[40_000]
        );
    }

    #[test]
    fn bad_settings_and_bad_pieces_are_refused() {
        assert_eq!(Limiter::new(0, 2, -1.0).err(), Some(Error::Rate));
        assert_eq!(Limiter::new(48_000, 0, -1.0).err(), Some(Error::Layout));
        for ceiling in [0.5, -24.5, f32::NAN, f32::INFINITY] {
            assert_eq!(
                Limiter::new(48_000, 2, ceiling).err(),
                Some(Error::Level),
                "{ceiling}"
            );
        }
        let mut limiter = Limiter::new(48_000, 2, -1.0).expect("limiter");
        let mut out = Vec::new();
        assert_eq!(limiter.push(&[0.1, 0.2, 0.3], &mut out), Err(Error::Layout));
        assert_eq!(
            limiter.push(&[0.1, f32::NAN], &mut out),
            Err(Error::NonFinite)
        );
        // Nothing of a refused piece was taken.
        limiter.finish(&mut out);
        assert!(out.is_empty());
        assert_eq!(limiter.latency(), 240 - 1 + 32);
    }

    /// Between two samples the taps pass the whole band nearly flat: up
    /// to 20 kHz at 48 kHz each row's gain is within 0.05 dB of one, so a
    /// peak of high frequencies is read at its height.
    #[test]
    fn the_reading_between_samples_is_flat_to_20_khz() {
        let rate = 48_000.0;
        for row in super::interpolation_taps(48_000) {
            for hertz in [1_000.0, 10_000.0, 16_000.0, 20_000.0] {
                let omega = 2.0 * std::f64::consts::PI * hertz / rate;
                let (mut re, mut im) = (0.0, 0.0);
                for (index, tap) in row.iter().enumerate() {
                    #[expect(clippy::cast_precision_loss, reason = "a tap's index")]
                    let angle = omega * index as f64;
                    re += tap * angle.cos();
                    im -= tap * angle.sin();
                }
                let gain_db = 10.0 * (re * re + im * im).log10();
                assert!(gain_db.abs() < 0.05, "{hertz} Hz: {gain_db:.3} dB");
            }
        }
    }

    /// A hot 20 kHz tone whose samples fall beside its crests: it is held
    /// by its true height, not by its samples, so it leaves at the ceiling.
    #[test]
    fn a_tone_near_the_top_of_the_band_is_held_by_its_true_peak() {
        let rate = 48_000_u32;
        let samples: Vec<f32> = (0..rate)
            .map(|index| {
                let time = f64::from(index) / f64::from(rate);
                #[expect(clippy::cast_possible_truncation, reason = "a test tone")]
                let sample =
                    (2.0 * (2.0 * std::f64::consts::PI * 20_000.0 * time + 0.3).sin()) as f32;
                sample
            })
            .collect();
        let mut limiter = Limiter::new(rate, 1, -1.0).expect("limiter");
        let mut out = Vec::new();
        limiter.push(&samples, &mut out).expect("push");
        limiter.finish(&mut out);
        // The steady middle: a sine's height is its RMS times root two.
        let middle = &out[10_000..40_000];
        let power: f64 = middle.iter().map(|s| f64::from(*s).powi(2)).sum::<f64>()
            / f64::from(u32::try_from(middle.len()).expect("len"));
        let height_db = 20.0 * (2.0 * power).sqrt().log10();
        assert!(height_db <= -0.99 && height_db > -1.3, "{height_db:.3} dB");
    }
}
