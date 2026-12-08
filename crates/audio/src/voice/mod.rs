//! Voice changers: a clip's sound made into another voice by plain signal
//! steps (pitch, filters, a compressor, echo, a room, a ring carrier,
//! noise), with no model.
//!
//! A [`Voice`] runs over a clip's sound in order, a window at a time, and
//! remembers what its echoes and rooms still hold, so a clip cut into any
//! windows sounds as it does in one piece. Where a run starts is a frame
//! index into the clip's sound: [`Voice::start`] sets it and clears what is
//! held, and everything that moves with time reads that index, so two runs
//! from the same frame give the same samples.
//!
//! Pitch moves without the speed changing, through a short delay line, so
//! the voice is about 20 ms late, and the formants move with the pitch:
//! nothing here moves one without the other.

mod recipes;
mod stages;

use cutlass_codec::access::{ChannelLayout, Pcm};

use crate::Error;
use crate::buffer::Input;
use stages::{Frame, MAX_CHANNELS, Stage};

/// One voice to offer: the id a clip stores and the name shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoicePreset {
    pub id: &'static str,
    pub name: &'static str,
}

const fn preset(id: &'static str, name: &'static str) -> VoicePreset {
    VoicePreset { id, name }
}

/// Voice filters: a sound put over the voice.
pub const VOICE_FILTERS: [VoicePreset; 21] = [
    preset("deep", "Deep"),
    preset("high", "High"),
    preset("echo", "Echo"),
    preset("bass_boost", "Bass boost"),
    preset("full_voice", "Full voice"),
    preset("studio", "Studio"),
    preset("radio", "Radio"),
    preset("phone", "Phone"),
    preset("megaphone", "Megaphone"),
    preset("hall", "Hall"),
    preset("church", "Church"),
    preset("underwater", "Underwater"),
    preset("whisper", "Whisper"),
    preset("robot", "Robot"),
    preset("glitch", "Glitch"),
    preset("low_battery", "Low battery"),
    preset("left_ear", "Left ear"),
    preset("right_ear", "Right ear"),
    preset("no_bass", "No bass"),
    preset("crisp", "Crisp"),
    preset("bleep", "Bleep"),
];

/// Voice characters: the voice made into someone else's.
pub const VOICE_CHARACTERS: [VoicePreset; 14] = [
    preset("chipmunk", "Chipmunk"),
    preset("giant", "Giant"),
    preset("elf", "Elf"),
    preset("robot_character", "Robot"),
    preset("alien", "Alien"),
    preset("monster", "Monster"),
    preset("announcer", "Announcer"),
    preset("narrator", "Narrator"),
    preset("child", "Child"),
    preset("elder", "Elder"),
    preset("villain", "Villain"),
    preset("ghost", "Ghost"),
    preset("doll", "Doll"),
    preset("kitten", "Kitten"),
];

/// The preset stored as `id`, among the filters and the characters.
#[must_use]
pub fn voice_preset(id: &str) -> Option<VoicePreset> {
    VOICE_FILTERS
        .iter()
        .chain(VOICE_CHARACTERS.iter())
        .find(|preset| preset.id == id)
        .copied()
}

/// How long before a window a voice that starts mid-clip should hear, in
/// seconds, so its echoes and rooms are full when the window begins: the
/// longest tail, the church, has fallen past 60 dB by then.
pub const VOICE_LEAD_SECONDS: f64 = 4.0;

/// A voice running over one clip's sound.
#[derive(Clone, Debug)]
pub struct Voice {
    id: String,
    amount: f64,
    rate: u32,
    channels: usize,
    stages: Vec<Stage>,
    pans: bool,
    next: u64,
}

impl Voice {
    /// The voice `id` at `amount` (0 to 1, clamped) for sound of `rate`
    /// with `channels` channels (one or two; a wider sound is folded to
    /// stereo before it reaches a voice). `None` for an id this build does
    /// not know, an amount of 0 or one that is not finite, a zero rate, or
    /// another channel count: the sound then plays as it is.
    #[must_use]
    pub fn new(id: &str, amount: f64, rate: u32, channels: usize) -> Option<Self> {
        if !amount.is_finite() || amount <= 0.0 || rate == 0 {
            return None;
        }
        if channels == 0 || channels > MAX_CHANNELS {
            return None;
        }
        let amount = amount.min(1.0);
        let stages = recipes::recipe(id, amount, f64::from(rate))?;
        let pans = stages.iter().any(Stage::pans);
        Some(Self {
            id: id.to_owned(),
            amount,
            rate,
            channels,
            stages,
            pans,
            next: 0,
        })
    }

    /// Whether this voice is `id` at `amount` for this rate and width, so a
    /// run can go on with it.
    #[must_use]
    pub fn is(&self, id: &str, amount: f64, rate: u32, channels: usize) -> bool {
        self.id == id
            && self.amount == amount.clamp(0.0, 1.0)
            && self.rate == rate
            && self.channels == channels
    }

    /// Frames a run that starts mid-clip should hear before its first
    /// window, so its echoes and rooms are full: the longest memory of its
    /// steps, never more than [`VOICE_LEAD_SECONDS`].
    #[must_use]
    pub fn lead_frames(&self) -> u64 {
        let rate = f64::from(self.rate);
        let seconds = self
            .stages
            .iter()
            .map(|stage| stage.memory(rate))
            .fold(0.0_f64, f64::max)
            .min(VOICE_LEAD_SECONDS);
        (seconds * rate).ceil() as u64
    }

    /// The channels this voice takes.
    #[must_use]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// The frame index the next [`Voice::run`] starts at.
    #[must_use]
    pub fn next(&self) -> u64 {
        self.next
    }

    /// Start over at frame `index` of the clip's sound, with nothing held.
    pub fn start(&mut self, index: u64) {
        if let Some(fresh) = Self::new(&self.id, self.amount, self.rate, self.channels) {
            self.stages = fresh.stages;
        }
        self.next = index;
    }

    /// Change `pcm`, the frames from [`Voice::next`] on, and move on past
    /// them. The result has the same rate and frames; it is stereo when the
    /// voice sends the sound to one side, and otherwise keeps the input's
    /// channels. The samples are `f32`.
    ///
    /// # Errors
    ///
    /// [`Error::Rate`] or [`Error::Layout`] when `pcm` is not the rate and
    /// width this voice was made for, and the buffer errors of a bad `pcm`.
    pub fn run(&mut self, pcm: &Pcm) -> Result<Pcm, Error> {
        let input = Input::open(pcm)?;
        if input.rate != self.rate {
            return Err(Error::Rate);
        }
        if input.channels != self.channels {
            return Err(Error::Layout);
        }
        let out_channels = if self.pans { 2 } else { self.channels };
        let mut out = Vec::with_capacity(input.frames.saturating_mul(out_channels));
        for at in 0..input.frames {
            let mut frame: Frame = [0.0; MAX_CHANNELS];
            for (channel, slot) in frame.iter_mut().enumerate().take(self.channels) {
                *slot = f64::from(input.sample(at, channel));
            }
            let index = self.next;
            let mut channels = self.channels;
            for stage in &mut self.stages {
                stage.run(index, &mut frame, channels);
                if stage.pans() {
                    channels = 2;
                }
            }
            for value in frame.iter().take(out_channels) {
                // A step that ran away is silence, not a broken mix.
                let value = if value.is_finite() {
                    *value as f32
                } else {
                    0.0
                };
                out.push(value);
            }
            self.next = self.next.wrapping_add(1);
        }
        let layout = if out_channels == self.channels {
            pcm.layout.clone()
        } else {
            ChannelLayout::stereo()
        };
        Pcm::from_f32(pcm.rate, layout, out).map_err(|_| Error::Layout)
    }
}

#[cfg(test)]
mod tests;
