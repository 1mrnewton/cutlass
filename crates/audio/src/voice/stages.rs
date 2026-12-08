//! The steps a voice is built from. Each runs one frame at a time, one or
//! two channels, in `f64`, and keeps whatever it needs of the past in its
//! own state, so a sound cut into any windows comes out the same as when
//! it runs whole. Anything that moves with time (a wobble, a carrier, the
//! pitch shifter's grains, noise) reads the frame's own index, never a
//! count of frames seen, so where a run starts changes nothing but what it
//! remembers.

use std::f64::consts::{PI, TAU};

/// The most channels a voice runs on: a wider sound is folded to stereo
/// first.
pub(crate) const MAX_CHANNELS: usize = 2;

/// One frame of up to two channels.
pub(crate) type Frame = [f64; MAX_CHANNELS];

/// The fraction of `index * per`, read without losing the fraction for
/// indexes far into a long clip.
fn cycle(index: u64, per: f64) -> f64 {
    // Splitting the index keeps the product's whole part small, so its
    // fraction keeps its precision hours into a clip.
    let high = (index >> 20) as f64 * (1_u64 << 20) as f64 * per;
    let low = (index & ((1 << 20) - 1)) as f64 * per;
    (high.fract() + low.fract()).rem_euclid(1.0)
}

/// Noise in -1..1 that depends only on the frame index and the channel.
fn noise(index: u64, channel: usize) -> f64 {
    let mut z = index
        .wrapping_mul(2)
        .wrapping_add(channel as u64)
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
}

/// A delay line: the last `len` samples, read whole or between two.
#[derive(Clone, Debug)]
pub(crate) struct Line {
    samples: Vec<f64>,
    mask: usize,
    at: usize,
}

impl Line {
    /// Room for at least `len` samples back.
    pub(crate) fn new(len: usize) -> Self {
        let size = len.saturating_add(2).next_power_of_two().max(4);
        Self {
            samples: vec![0.0; size],
            mask: size - 1,
            at: 0,
        }
    }

    pub(crate) fn push(&mut self, value: f64) {
        self.at = (self.at + 1) & self.mask;
        if let Some(slot) = self.samples.get_mut(self.at) {
            *slot = value;
        }
    }

    /// The sample `back` pushes ago; 0 is the last one pushed.
    pub(crate) fn tap(&self, back: usize) -> f64 {
        let index = self.at.wrapping_sub(back) & self.mask;
        self.samples.get(index).copied().unwrap_or(0.0)
    }

    /// The sound `back` samples ago, between two samples when it is not
    /// whole.
    pub(crate) fn read(&self, back: f64) -> f64 {
        let back = back.clamp(0.0, (self.mask - 1) as f64);
        let whole = back.floor();
        let part = back - whole;
        let near = self.tap(whole as usize);
        let far = self.tap(whole as usize + 1);
        near + (far - near) * part
    }
}

/// The shape of a [`Biquad`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Shape {
    Lowpass,
    Highpass,
    Bandpass,
    /// A bell of this many dB.
    Peak(f64),
    /// A shelf of this many dB below the corner.
    LowShelf(f64),
    /// A shelf of this many dB above the corner.
    HighShelf(f64),
}

/// A second-order filter, by the well-known audio EQ cookbook formulas,
/// in transposed direct form II.
#[derive(Clone, Debug)]
pub(crate) struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
    z: [[f64; 2]; MAX_CHANNELS],
}

impl Biquad {
    pub(crate) fn new(shape: Shape, hz: f64, q: f64, rate: f64) -> Self {
        let hz = hz.clamp(10.0, rate * 0.45);
        let q = q.max(0.05);
        let w = TAU * hz / rate;
        let (sin, cos) = w.sin_cos();
        let alpha = sin / (2.0 * q);
        let (b, a) = match shape {
            Shape::Lowpass => (
                [(1.0 - cos) / 2.0, 1.0 - cos, (1.0 - cos) / 2.0],
                [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
            ),
            Shape::Highpass => (
                [(1.0 + cos) / 2.0, -(1.0 + cos), (1.0 + cos) / 2.0],
                [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
            ),
            Shape::Bandpass => ([alpha, 0.0, -alpha], [1.0 + alpha, -2.0 * cos, 1.0 - alpha]),
            Shape::Peak(db) => {
                let g = 10_f64.powf(db / 40.0);
                (
                    [1.0 + alpha * g, -2.0 * cos, 1.0 - alpha * g],
                    [1.0 + alpha / g, -2.0 * cos, 1.0 - alpha / g],
                )
            }
            Shape::LowShelf(db) | Shape::HighShelf(db) => {
                let g = 10_f64.powf(db / 40.0);
                let root = 2.0 * g.sqrt() * alpha;
                let sign = if matches!(shape, Shape::LowShelf(_)) {
                    1.0
                } else {
                    -1.0
                };
                (
                    [
                        g * ((g + 1.0) - sign * (g - 1.0) * cos + root),
                        sign * 2.0 * g * ((g - 1.0) - sign * (g + 1.0) * cos),
                        g * ((g + 1.0) - sign * (g - 1.0) * cos - root),
                    ],
                    [
                        (g + 1.0) + sign * (g - 1.0) * cos + root,
                        -sign * 2.0 * ((g - 1.0) + sign * (g + 1.0) * cos),
                        (g + 1.0) + sign * (g - 1.0) * cos - root,
                    ],
                )
            }
        };
        let a0 = a[0];
        Self {
            b: [b[0] / a0, b[1] / a0, b[2] / a0],
            a: [a[1] / a0, a[2] / a0],
            z: [[0.0; 2]; MAX_CHANNELS],
        }
    }

    pub(crate) fn run(&mut self, channel: usize, x: f64) -> f64 {
        let Some(z) = self.z.get_mut(channel) else {
            return x;
        };
        let y = self.b[0] * x + z[0];
        z[0] = self.b[1] * x - self.a[0] * y + z[1];
        z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

/// Pitch moved without changing the speed: two taps slide through a short
/// delay line at the new rate, each faded out where it jumps back, so one
/// always covers the other.
#[derive(Clone, Debug)]
pub(crate) struct Pitch {
    /// Change of delay per frame, in windows.
    per: f64,
    window: f64,
    lines: [Line; MAX_CHANNELS],
}

impl Pitch {
    pub(crate) fn new(semitones: f64, rate: f64) -> Self {
        let ratio = 2_f64.powf(semitones / 12.0);
        // About 40 ms: long enough to hold a low voice's period, short
        // enough not to be heard as an echo.
        let window = (rate * 0.04).max(8.0);
        let len = window as usize + 4;
        Self {
            per: (1.0 - ratio) / window,
            window,
            lines: [Line::new(len), Line::new(len)],
        }
    }

    fn run(&mut self, index: u64, frame: &mut Frame, channels: usize) {
        let phase = cycle(index, self.per);
        let other = (phase + 0.5).fract();
        let near = (PI * phase).sin().powi(2);
        let far = 1.0 - near;
        for (line, value) in self.lines.iter_mut().zip(frame.iter_mut()).take(channels) {
            line.push(*value);
            *value = near * line.read(phase * self.window) + far * line.read(other * self.window);
        }
    }
}

/// A pitch that wobbles: a delay swung by a slow sine.
#[derive(Clone, Debug)]
pub(crate) struct Vibrato {
    per: f64,
    middle: f64,
    depth: f64,
    lines: [Line; MAX_CHANNELS],
}

impl Vibrato {
    pub(crate) fn new(hz: f64, depth_ms: f64, rate: f64) -> Self {
        let depth = (depth_ms / 1000.0 * rate).max(0.0);
        let middle = depth + 2.0;
        let len = (middle + depth) as usize + 4;
        Self {
            per: hz / rate,
            middle,
            depth,
            lines: [Line::new(len), Line::new(len)],
        }
    }

    fn run(&mut self, index: u64, frame: &mut Frame, channels: usize) {
        let back = self.middle + self.depth * (TAU * cycle(index, self.per)).sin();
        for (line, value) in self.lines.iter_mut().zip(frame.iter_mut()).take(channels) {
            line.push(*value);
            *value = line.read(back);
        }
    }
}

/// Follows a level up in `attack` and down in `release` seconds.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Follower {
    up: f64,
    down: f64,
    level: f64,
}

impl Follower {
    pub(crate) fn new(attack: f64, release: f64, rate: f64) -> Self {
        let coeff = |seconds: f64| (-1.0 / (seconds.max(1.0e-4) * rate)).exp();
        Self {
            up: coeff(attack),
            down: coeff(release),
            level: 0.0,
        }
    }

    pub(crate) fn run(&mut self, input: f64) -> f64 {
        let coeff = if input > self.level {
            self.up
        } else {
            self.down
        };
        self.level = coeff * self.level + (1.0 - coeff) * input;
        self.level
    }
}

/// A compressor: above the threshold, the level rises by one dB in
/// `ratio`; both channels take the same gain, so the sound stays put.
#[derive(Clone, Debug)]
pub(crate) struct Compressor {
    threshold_db: f64,
    slope: f64,
    makeup: f64,
    follower: Follower,
}

impl Compressor {
    pub(crate) fn new(threshold_db: f64, ratio: f64, makeup_db: f64, rate: f64) -> Self {
        Self {
            threshold_db,
            slope: 1.0 - 1.0 / ratio.max(1.0),
            makeup: 10_f64.powf(makeup_db / 20.0),
            follower: Follower::new(0.005, 0.12, rate),
        }
    }

    fn run(&mut self, frame: &mut Frame, channels: usize) {
        let peak = frame
            .iter()
            .take(channels)
            .fold(0.0_f64, |peak, value| peak.max(value.abs()));
        let level = self.follower.run(peak);
        let level_db = 20.0 * level.max(1.0e-9).log10();
        let cut = if level_db > self.threshold_db {
            (self.threshold_db - level_db) * self.slope
        } else {
            0.0
        };
        let gain = 10_f64.powf(cut / 20.0) * self.makeup;
        for value in frame.iter_mut().take(channels) {
            *value *= gain;
        }
    }
}

/// A delay heard after the sound, fed back on itself and darkened each time.
#[derive(Clone, Debug)]
pub(crate) struct Echo {
    back: usize,
    feedback: f64,
    mix: f64,
    lines: [Line; MAX_CHANNELS],
    tone: [f64; MAX_CHANNELS],
}

impl Echo {
    pub(crate) fn new(seconds: f64, feedback: f64, mix: f64, rate: f64) -> Self {
        let back = (seconds * rate).round().max(1.0) as usize;
        Self {
            back,
            feedback: feedback.clamp(0.0, 0.95),
            mix,
            lines: [Line::new(back + 1), Line::new(back + 1)],
            tone: [0.0; MAX_CHANNELS],
        }
    }

    fn run(&mut self, frame: &mut Frame, channels: usize) {
        for ((line, tone), value) in self
            .lines
            .iter_mut()
            .zip(self.tone.iter_mut())
            .zip(frame.iter_mut())
            .take(channels)
        {
            let heard = line.tap(self.back - 1);
            *tone = 0.6 * heard + 0.4 * *tone;
            line.push(*value + self.feedback * *tone);
            *value += self.mix * heard;
        }
    }
}

/// Delay lengths of the parallel combs, in milliseconds: spread so their
/// echoes do not line up.
const COMBS_MS: [f64; 8] = [25.3, 26.9, 28.9, 30.7, 32.3, 33.9, 35.3, 36.7];
/// Delay lengths of the series all-passes, in milliseconds.
const PASSES_MS: [f64; 4] = [12.6, 10.0, 7.7, 5.1];
/// How much later the right channel's delays are, in milliseconds, so the
/// room is wide.
const SPREAD_MS: f64 = 0.52;

#[derive(Clone, Debug)]
struct Comb {
    line: Line,
    back: usize,
    gain: f64,
    tone: f64,
}

#[derive(Clone, Debug)]
struct Pass {
    line: Line,
    back: usize,
}

/// A room: parallel damped combs then series all-passes, after a short
/// pre-delay, mixed under the dry sound.
#[derive(Clone, Debug)]
pub(crate) struct Reverb {
    combs: [Vec<Comb>; MAX_CHANNELS],
    passes: [Vec<Pass>; MAX_CHANNELS],
    pre: [Line; MAX_CHANNELS],
    pre_back: usize,
    damp: f64,
    scale: f64,
    mix: f64,
    /// Seconds for the tail to fall 60 dB, after the pre-delay.
    tail: f64,
}

impl Reverb {
    /// A room whose tail falls 60 dB in `seconds`, its highs `damp` (0
    /// to 1) darker on each pass, heard `mix` loud.
    pub(crate) fn new(seconds: f64, damp: f64, pre_ms: f64, mix: f64, rate: f64) -> Self {
        let seconds = seconds.max(0.05);
        let samples = |ms: f64| ((ms / 1000.0) * rate).round().max(1.0) as usize;
        let side = |spread: f64| {
            let combs: Vec<Comb> = COMBS_MS
                .iter()
                .map(|ms| {
                    let back = samples(ms + spread);
                    let delay = back as f64 / rate;
                    Comb {
                        line: Line::new(back + 1),
                        back,
                        gain: 10_f64.powf(-3.0 * delay / seconds),
                        tone: 0.0,
                    }
                })
                .collect();
            let passes: Vec<Pass> = PASSES_MS
                .iter()
                .map(|ms| {
                    let back = samples(ms + spread);
                    Pass {
                        line: Line::new(back + 1),
                        back,
                    }
                })
                .collect();
            (combs, passes)
        };
        let (left_combs, left_passes) = side(0.0);
        let (right_combs, right_passes) = side(SPREAD_MS);
        let mean_gain =
            left_combs.iter().map(|comb| comb.gain).sum::<f64>() / left_combs.len().max(1) as f64;
        let pre_back = samples(pre_ms.max(0.0));
        Self {
            combs: [left_combs, right_combs],
            passes: [left_passes, right_passes],
            pre: [Line::new(pre_back + 1), Line::new(pre_back + 1)],
            pre_back,
            damp: damp.clamp(0.0, 0.95),
            // Eight combs of noise sum to about this much louder than one
            // input, and the all-passes and the damping add about four
            // times more: the room comes out near the level that went in.
            scale: (1.0 - mean_gain * mean_gain).max(0.01).sqrt()
                / (COMBS_MS.len() as f64).sqrt()
                / 4.0,
            mix,
            tail: seconds + pre_ms.max(0.0) / 1000.0,
        }
    }

    fn run(&mut self, frame: &mut Frame, channels: usize) {
        for channel in 0..channels.min(MAX_CHANNELS) {
            let Some(value) = frame.get_mut(channel) else {
                continue;
            };
            let input = {
                let pre = &mut self.pre[channel];
                pre.push(*value);
                pre.tap(self.pre_back.saturating_sub(1))
            };
            let mut wet = 0.0;
            for comb in &mut self.combs[channel] {
                let out = comb.line.tap(comb.back - 1);
                comb.tone = out * (1.0 - self.damp) + comb.tone * self.damp;
                comb.line.push(input + comb.tone * comb.gain);
                wet += out;
            }
            for pass in &mut self.passes[channel] {
                let held = pass.line.tap(pass.back - 1);
                pass.line.push(wet + held * 0.5);
                wet = held - wet;
            }
            *value += self.mix * wet * self.scale;
        }
    }
}

/// Soft clipping: `tanh` driven harder as `drive` rises, at the same peak.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Drive {
    drive: f64,
    mix: f64,
}

impl Drive {
    pub(crate) fn new(drive: f64, mix: f64) -> Self {
        Self {
            drive: drive.max(0.1),
            mix,
        }
    }

    fn run(self, frame: &mut Frame, channels: usize) {
        let norm = self.drive.tanh();
        for value in frame.iter_mut().take(channels) {
            let driven = (*value * self.drive).tanh() / norm;
            *value += (driven - *value) * self.mix;
        }
    }
}

/// Fewer levels and fewer samples: each sample held for `hold` frames and
/// rounded to `bits`.
#[derive(Clone, Debug)]
pub(crate) struct Crush {
    steps: f64,
    hold: u64,
    held: Frame,
}

impl Crush {
    pub(crate) fn new(bits: u32, hold: u64) -> Self {
        Self {
            steps: f64::from(1_u32 << bits.clamp(2, 16).saturating_sub(1)),
            hold: hold.max(1),
            held: [0.0; MAX_CHANNELS],
        }
    }

    fn run(&mut self, index: u64, frame: &mut Frame, channels: usize) {
        let take = index.is_multiple_of(self.hold);
        for (held, value) in self.held.iter_mut().zip(frame.iter_mut()).take(channels) {
            if take {
                *held = (*value * self.steps).round() / self.steps;
            }
            *value = *held;
        }
    }
}

/// The sound times a sine: metal and bells.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ring {
    per: f64,
    mix: f64,
}

impl Ring {
    pub(crate) fn new(hz: f64, mix: f64, rate: f64) -> Self {
        Self {
            per: hz / rate,
            mix,
        }
    }

    fn run(self, index: u64, frame: &mut Frame, channels: usize) {
        let carrier = (TAU * cycle(index, self.per)).sin();
        for value in frame.iter_mut().take(channels) {
            *value += (*value * carrier - *value) * self.mix;
        }
    }
}

/// The level swung by a slow sine.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tremolo {
    per: f64,
    depth: f64,
}

impl Tremolo {
    pub(crate) fn new(hz: f64, depth: f64, rate: f64) -> Self {
        Self {
            per: hz / rate,
            depth: depth.clamp(0.0, 1.0),
        }
    }

    fn run(self, index: u64, frame: &mut Frame, channels: usize) {
        let swing = 0.5 - 0.5 * (TAU * cycle(index, self.per)).cos();
        let gain = 1.0 - self.depth * swing;
        for value in frame.iter_mut().take(channels) {
            *value *= gain;
        }
    }
}

/// Bands the whisper splits a voice into, in Hz.
const WHISPER_BANDS: [f64; 12] = [
    180.0, 280.0, 420.0, 620.0, 900.0, 1_300.0, 1_850.0, 2_600.0, 3_600.0, 4_900.0, 6_400.0,
    8_200.0,
];

/// The voice's shape breathed through noise: each band's level, followed,
/// opens the same band of noise, so the words stay and the tone goes.
#[derive(Clone, Debug)]
pub(crate) struct Whisper {
    listen: Vec<Biquad>,
    shape: Vec<Biquad>,
    followers: Vec<[Follower; MAX_CHANNELS]>,
    mix: f64,
}

impl Whisper {
    pub(crate) fn new(mix: f64, rate: f64) -> Self {
        let bands: Vec<f64> = WHISPER_BANDS
            .iter()
            .copied()
            .filter(|hz| *hz < rate * 0.45)
            .collect();
        let filter = |hz: f64| Biquad::new(Shape::Bandpass, hz, 3.0, rate);
        let follower = Follower::new(0.004, 0.03, rate);
        Self {
            listen: bands.iter().map(|hz| filter(*hz)).collect(),
            shape: bands.iter().map(|hz| filter(*hz)).collect(),
            followers: bands.iter().map(|_| [follower; MAX_CHANNELS]).collect(),
            mix,
        }
    }

    fn run(&mut self, index: u64, frame: &mut Frame, channels: usize) {
        for (channel, value) in frame.iter_mut().enumerate().take(channels) {
            let hiss = noise(index, channel);
            let mut out = 0.0;
            for ((listen, shape), followers) in self
                .listen
                .iter_mut()
                .zip(self.shape.iter_mut())
                .zip(self.followers.iter_mut())
            {
                let level = followers[channel].run(listen.run(channel, *value).abs());
                out += shape.run(channel, hiss) * level;
            }
            // A band of noise comes out much quieter than the band of voice
            // it follows; this brings the whisper up to the voice.
            *value += (out * 12.0 - *value) * self.mix;
        }
    }
}

/// The voice replaced by a steady tone wherever it sounds.
#[derive(Clone, Debug)]
pub(crate) struct Bleep {
    per: f64,
    follower: Follower,
    mix: f64,
}

impl Bleep {
    pub(crate) fn new(mix: f64, rate: f64) -> Self {
        Self {
            per: 1_000.0 / rate,
            follower: Follower::new(0.002, 0.06, rate),
            mix,
        }
    }

    fn run(&mut self, index: u64, frame: &mut Frame, channels: usize) {
        let peak = frame
            .iter()
            .take(channels)
            .fold(0.0_f64, |peak, value| peak.max(value.abs()));
        let level = (self.follower.run(peak) * 2.0).min(0.35);
        let tone = (TAU * cycle(index, self.per)).sin() * level;
        for value in frame.iter_mut().take(channels) {
            *value += (tone - *value) * self.mix;
        }
    }
}

/// Stutters: some stretches of `cycle` frames end by repeating a short
/// slice of what came just before, each repeat faded in and out.
#[derive(Clone, Debug)]
pub(crate) struct Glitch {
    cycle: u64,
    slice: u64,
    edge: f64,
    held: [Vec<f64>; MAX_CHANNELS],
    mix: f64,
}

impl Glitch {
    pub(crate) fn new(mix: f64, rate: f64) -> Self {
        let cycle = (rate * 0.32).round().max(16.0) as u64;
        let len = usize::try_from(cycle).unwrap_or(0);
        Self {
            cycle,
            slice: (cycle / 8).max(2),
            edge: (rate * 0.002).max(1.0),
            held: [vec![0.0; len], vec![0.0; len]],
            mix,
        }
    }

    fn run(&mut self, index: u64, frame: &mut Frame, channels: usize) {
        let round = index / self.cycle;
        let at = index % self.cycle;
        let half = self.cycle / 2;
        // Two stretches in three stutter, chosen by the stretch's index.
        let stutters = noise(round, 7) > -0.33;
        let source = (at >= half && stutters).then(|| {
            let step = (at - half) % self.slice;
            (half - self.slice + step, step)
        });
        for (held, value) in self.held.iter_mut().zip(frame.iter_mut()).take(channels) {
            if let Some(slot) = held.get_mut(at as usize) {
                *slot = *value;
            }
            let Some((from, step)) = source else {
                continue;
            };
            let edge = (step as f64 / self.edge)
                .min((self.slice - step) as f64 / self.edge)
                .min(1.0);
            let repeat = held.get(from as usize).copied().unwrap_or(0.0) * edge;
            *value += (repeat - *value) * self.mix;
        }
    }
}

/// The sound sent to one side: both channels' middle, `left` loud on the
/// left and `right` on the right. The frame comes out stereo.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pan {
    left: f64,
    right: f64,
}

impl Pan {
    pub(crate) fn new(left: f64, right: f64) -> Self {
        Self { left, right }
    }

    fn run(self, frame: &mut Frame, channels: usize) {
        let middle = if channels >= 2 {
            (frame[0] + frame[1]) / 2.0
        } else {
            frame[0]
        };
        *frame = [middle * self.left, middle * self.right];
    }
}

/// One step of a voice.
#[derive(Clone, Debug)]
pub(crate) enum Stage {
    Gain(f64),
    Filter(Biquad),
    Pitch(Pitch),
    Vibrato(Vibrato),
    Compressor(Compressor),
    Echo(Echo),
    Reverb(Reverb),
    Drive(Drive),
    Crush(Crush),
    Ring(Ring),
    Tremolo(Tremolo),
    Whisper(Whisper),
    Bleep(Bleep),
    Glitch(Glitch),
    Pan(Pan),
}

impl Stage {
    /// Run frame `index` through this step. `channels` is how many of the
    /// frame's channels sound; a [`Stage::Pan`] makes it two.
    pub(crate) fn run(&mut self, index: u64, frame: &mut Frame, channels: usize) {
        match self {
            Self::Gain(gain) => {
                for value in frame.iter_mut().take(channels) {
                    *value *= *gain;
                }
            }
            Self::Filter(filter) => {
                for (channel, value) in frame.iter_mut().enumerate().take(channels) {
                    *value = filter.run(channel, *value);
                }
            }
            Self::Pitch(pitch) => pitch.run(index, frame, channels),
            Self::Vibrato(vibrato) => vibrato.run(index, frame, channels),
            Self::Compressor(compressor) => compressor.run(frame, channels),
            Self::Echo(echo) => echo.run(frame, channels),
            Self::Reverb(reverb) => reverb.run(frame, channels),
            Self::Drive(drive) => drive.run(frame, channels),
            Self::Crush(crush) => crush.run(index, frame, channels),
            Self::Ring(ring) => ring.run(index, frame, channels),
            Self::Tremolo(tremolo) => tremolo.run(index, frame, channels),
            Self::Whisper(whisper) => whisper.run(index, frame, channels),
            Self::Bleep(bleep) => bleep.run(index, frame, channels),
            Self::Glitch(glitch) => glitch.run(index, frame, channels),
            Self::Pan(pan) => pan.run(frame, channels),
        }
    }

    /// Seconds of the past this step still sounds or acts on: how long
    /// before a window a run must start for this step to be as full as
    /// when it ran from the start. An echo counts until it falls 60 dB.
    pub(crate) fn memory(&self, rate: f64) -> f64 {
        match self {
            Self::Reverb(reverb) => reverb.tail,
            Self::Echo(echo) => {
                let delay = echo.back as f64 / rate;
                if echo.feedback > 0.0 {
                    delay * (1.0 + (1.0e-3_f64).ln() / echo.feedback.ln())
                } else {
                    delay
                }
            }
            Self::Glitch(glitch) => glitch.cycle as f64 / rate,
            Self::Compressor(_) | Self::Whisper(_) | Self::Bleep(_) => 0.3,
            Self::Pitch(_) | Self::Vibrato(_) | Self::Filter(_) => 0.06,
            Self::Gain(_)
            | Self::Drive(_)
            | Self::Crush(_)
            | Self::Ring(_)
            | Self::Tremolo(_)
            | Self::Pan(_) => 0.0,
        }
    }

    /// Whether this step makes the sound stereo.
    pub(crate) fn pans(&self) -> bool {
        matches!(self, Self::Pan(_))
    }
}

#[cfg(test)]
mod tests {
    use super::{Biquad, Shape, cycle, noise};

    #[test]
    fn a_cycle_keeps_its_fraction_far_into_a_clip() {
        let per = 440.0 / 48_000.0;
        let index = 48_000 * 3_600 * 5;
        let exact = (index as f64 * per).fract();
        let off = (cycle(index, per) - exact).rem_euclid(1.0);
        assert!(off.min(1.0 - off) < 1.0e-6, "{off}");
        assert!((0.0..1.0).contains(&cycle(7, -0.3)));
    }

    #[test]
    fn noise_stays_inside_one_and_is_the_same_each_time() {
        for index in 0..10_000 {
            let value = noise(index, 1);
            assert!((-1.0..1.0).contains(&value));
            assert_eq!(value, noise(index, 1));
        }
        assert_ne!(noise(5, 0), noise(5, 1));
    }

    fn gain_at(shape: Shape, corner: f64, hz: f64) -> f64 {
        let rate = 48_000.0;
        let mut filter = Biquad::new(shape, corner, 0.707, rate);
        // The level of the settled half, as a sine's peak: a sampled sine
        // can miss its own peak.
        let mut energy = 0.0_f64;
        for n in 0..48_000 {
            let x = (std::f64::consts::TAU * hz * f64::from(n) / rate).sin();
            let y = filter.run(0, x);
            if n >= 24_000 {
                energy += y * y;
            }
        }
        (energy / 24_000.0 * 2.0).sqrt()
    }

    #[test]
    fn the_filters_pass_and_stop_where_their_shapes_say() {
        assert!(gain_at(Shape::Lowpass, 1_000.0, 100.0) > 0.95);
        assert!(gain_at(Shape::Lowpass, 1_000.0, 8_000.0) < 0.05);
        assert!(gain_at(Shape::Highpass, 1_000.0, 100.0) < 0.05);
        assert!(gain_at(Shape::Highpass, 1_000.0, 8_000.0) > 0.95);
        let shelf = gain_at(Shape::LowShelf(12.0), 200.0, 50.0);
        assert!((shelf - 10_f64.powf(0.6)).abs() < 0.3, "{shelf}");
        let high = gain_at(Shape::HighShelf(-12.0), 2_000.0, 12_000.0);
        assert!((high - 10_f64.powf(-0.6)).abs() < 0.05, "{high}");
    }
}
