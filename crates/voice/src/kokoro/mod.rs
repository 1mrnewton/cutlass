//! Kokoro-82M (hexgrad, Apache-2.0): phoneme letters and a voice into a
//! waveform at 24 kHz, on Cutlass's engine.
//!
//! The model is StyleTTS 2's inference path without its diffusion: an
//! ALBERT over the phonemes feeds a style-conditioned predictor of each
//! phoneme's length and of the pitch and loudness curves; a phoneme
//! encoder's rows, repeated for each phoneme's frames, go with those
//! curves into the decoder, whose iSTFTNet generator writes the sound. A
//! voice is a table of styles, one for each input length.
//!
//! The weights are read from `kokoro-v1_0.pth` and a voice from its
//! `.pt`, as the authors publish them. Every layer is in 32-bit floats.

mod albert;
pub mod decoder;
pub mod ops;
mod predictor;

use std::path::Path;

use cutlass_ml::weights::Weights;
use cutlass_ml::{Linear, MlError};

use crate::VoiceError;
use albert::Albert;
use decoder::Decoder;
pub use decoder::{Noise, RATE};
use ops::Seq;
use predictor::{Predictor, TextEncoder};

/// The tokens Kokoro knows: its phoneme letters and punctuation, and
/// their ids (0 is the start and end mark).
const VOCAB: [(char, u8); 114] = [
    (';', 1),
    (':', 2),
    (',', 3),
    ('.', 4),
    ('!', 5),
    ('?', 6),
    ('—', 9),
    ('…', 10),
    ('"', 11),
    ('(', 12),
    (')', 13),
    ('“', 14),
    ('”', 15),
    (' ', 16),
    ('\u{303}', 17),
    ('ʣ', 18),
    ('ʥ', 19),
    ('ʦ', 20),
    ('ʨ', 21),
    ('ᵝ', 22),
    ('ꭧ', 23),
    ('A', 24),
    ('I', 25),
    ('O', 31),
    ('Q', 33),
    ('S', 35),
    ('T', 36),
    ('W', 39),
    ('Y', 41),
    ('ᵊ', 42),
    ('a', 43),
    ('b', 44),
    ('c', 45),
    ('d', 46),
    ('e', 47),
    ('f', 48),
    ('h', 50),
    ('i', 51),
    ('j', 52),
    ('k', 53),
    ('l', 54),
    ('m', 55),
    ('n', 56),
    ('o', 57),
    ('p', 58),
    ('q', 59),
    ('r', 60),
    ('s', 61),
    ('t', 62),
    ('u', 63),
    ('v', 64),
    ('w', 65),
    ('x', 66),
    ('y', 67),
    ('z', 68),
    ('ɑ', 69),
    ('ɐ', 70),
    ('ɒ', 71),
    ('æ', 72),
    ('β', 75),
    ('ɔ', 76),
    ('ɕ', 77),
    ('ç', 78),
    ('ɖ', 80),
    ('ð', 81),
    ('ʤ', 82),
    ('ə', 83),
    ('ɚ', 85),
    ('ɛ', 86),
    ('ɜ', 87),
    ('ɟ', 90),
    ('ɡ', 92),
    ('ɥ', 99),
    ('ɨ', 101),
    ('ɪ', 102),
    ('ʝ', 103),
    ('ɯ', 110),
    ('ɰ', 111),
    ('ŋ', 112),
    ('ɳ', 113),
    ('ɲ', 114),
    ('ɴ', 115),
    ('ø', 116),
    ('ɸ', 118),
    ('θ', 119),
    ('œ', 120),
    ('ɹ', 123),
    ('ɾ', 125),
    ('ɻ', 126),
    ('ʁ', 128),
    ('ɽ', 129),
    ('ʂ', 130),
    ('ʃ', 131),
    ('ʈ', 132),
    ('ʧ', 133),
    ('ʊ', 135),
    ('ʋ', 136),
    ('ʌ', 138),
    ('ɣ', 139),
    ('ɤ', 140),
    ('χ', 142),
    ('ʎ', 143),
    ('ʒ', 147),
    ('ʔ', 148),
    ('ˈ', 156),
    ('ˌ', 157),
    ('ː', 158),
    ('ʰ', 162),
    ('ʲ', 164),
    ('↓', 169),
    ('→', 171),
    ('↗', 172),
    ('↘', 173),
    ('ᵻ', 177),
];

const TOKENS: usize = 178;
const HIDDEN: usize = 512;
const STYLE: usize = 128;
const BERT: usize = 768;
/// The longest input, ends included.
pub const CONTEXT: usize = 512;
/// Rows in a voice: one style for each input length from 1 to 510.
const VOICE_ROWS: usize = 510;

/// The id of a phoneme letter, if Kokoro knows it.
#[must_use]
pub fn token(c: char) -> Option<usize> {
    VOCAB
        .iter()
        .find(|(known, _)| *known == c)
        .map(|(_, id)| usize::from(*id))
}

/// A voice: a style of 256 values for each input length.
#[derive(Clone, Debug, PartialEq)]
pub struct Voice {
    styles: Vec<f32>,
}

impl Voice {
    /// From a voice file as published (`af_heart.pt`, a 510 by 1 by 256
    /// tensor).
    ///
    /// # Errors
    ///
    /// [`VoiceError::Model`] when it is not that.
    pub fn read(path: &Path) -> Result<Self, VoiceError> {
        let weights = Weights::read(path)?;
        let name = weights.names().next().ok_or(MlError::File)?.to_owned();
        let styles = weights.get(&name, &[VOICE_ROWS, 1, 2 * STYLE])?.to_vec();
        Ok(Self { styles })
    }

    /// The style for an input of `length` letters, as Kokoro's pipeline
    /// picks it (`pack[len(ps) - 1]`).
    fn style(&self, length: usize) -> &[f32] {
        let row = length.clamp(1, VOICE_ROWS) - 1;
        &self.styles[row * 2 * STYLE..(row + 1) * 2 * STYLE]
    }
}

/// What one pass gave: the samples, each token's length in frames, and
/// the pitch and loudness curves (two values a frame).
#[derive(Clone, Debug, PartialEq)]
pub struct Spoken {
    pub samples: Vec<f32>,
    pub durations: Vec<usize>,
    pub f0: Vec<f32>,
    pub n: Vec<f32>,
}

/// The model, loaded.
pub struct Kokoro {
    bert: Albert,
    bert_encoder: Linear,
    predictor: Predictor,
    text_encoder: TextEncoder,
    decoder: Decoder,
}

impl Kokoro {
    /// Reads `kokoro-v1_0.pth`.
    ///
    /// # Errors
    ///
    /// [`VoiceError::Model`] when the file is not Kokoro's.
    pub fn load(path: &Path) -> Result<Self, VoiceError> {
        Ok(Self::new(Weights::read(path)?)?)
    }

    /// From weights read from Kokoro's checkpoint: a dictionary of `bert`,
    /// `bert_encoder`, `predictor`, `text_encoder` and `decoder`, each
    /// under `module.`.
    ///
    /// # Errors
    ///
    /// [`MlError::File`] when a weight is missing or the wrong shape.
    pub fn new(mut weights: Weights) -> Result<Self, MlError> {
        // Each part's weights leave the file's as it is built and are let
        // go after it, so the file's values are never in memory twice
        // over: copying them for every part took 1.5 GB to load 327 MB.
        let mut part = |name: &str| weights.split_under(&format!("{name}.module"));
        Ok(Self {
            bert: Albert::load(&part("bert"), TOKENS)?,
            bert_encoder: plain_linear(&part("bert_encoder"), HIDDEN, BERT)?,
            predictor: Predictor::load(&part("predictor"), HIDDEN, STYLE)?,
            text_encoder: TextEncoder::load(&part("text_encoder"), TOKENS, HIDDEN)?,
            decoder: Decoder::load(&part("decoder"), HIDDEN, STYLE)?,
        })
    }

    /// `phonemes` (Kokoro's letters, at most 510) said by `voice` at
    /// `speed` (1 is normal, 2 twice as fast).
    ///
    /// # Errors
    ///
    /// [`VoiceError::TooLong`] past 510 letters, [`VoiceError::Empty`]
    /// when none is a letter Kokoro knows, [`VoiceError::Cancelled`]
    /// when `cancelled` says so.
    pub fn speak(
        &self,
        phonemes: &str,
        voice: &Voice,
        speed: f32,
        noise: Noise,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Spoken, VoiceError> {
        let length = phonemes.chars().count();
        let ids: Vec<usize> = phonemes.chars().filter_map(token).collect();
        if ids.is_empty() {
            return Err(VoiceError::Empty);
        }
        if ids.len() + 2 > CONTEXT {
            return Err(VoiceError::TooLong);
        }
        let speed = if speed.is_finite() && speed > 0.0 {
            speed
        } else {
            1.0
        };
        let tokens: Vec<usize> = [0].into_iter().chain(ids).chain([0]).collect();
        let style = voice.style(length);
        let (decoder_style, predictor_style) = style.split_at(STYLE);
        let bert = self.bert.forward(&tokens)?;
        let d_en = Seq::new(
            tokens.len(),
            HIDDEN,
            self.bert_encoder.forward(&bert.data, bert.t)?,
        )?;
        let d = self.predictor.encode(&d_en, predictor_style)?;
        let durations = self.predictor.durations(&d, speed)?;
        if cancelled() {
            return Err(VoiceError::Cancelled);
        }
        let en = repeat(&d, &durations)?;
        let (f0, n) = self.predictor.curves(&en, predictor_style)?;
        let t_en = self.text_encoder.forward(&tokens)?;
        let asr = repeat(&t_en, &durations)?;
        if cancelled() {
            return Err(VoiceError::Cancelled);
        }
        let samples = self
            .decoder
            .forward(&asr, &f0, &n, decoder_style, noise, cancelled)?;
        Ok(Spoken {
            samples,
            durations,
            f0,
            n,
        })
    }
}

/// A linear layer stored as `weight` and `bias` with no name before them.
fn plain_linear(weights: &Weights, outputs: usize, inputs: usize) -> Result<Linear, MlError> {
    Linear::new(
        weights.get("weight", &[outputs, inputs])?,
        Some(weights.get("bias", &[outputs])?.to_vec()),
        outputs,
        inputs,
        cutlass_ml::Precision::Float,
    )
}

/// Each row of `x` repeated `durations` times.
fn repeat(x: &Seq, durations: &[usize]) -> Result<Seq, MlError> {
    if durations.len() != x.t {
        return Err(MlError::Shape);
    }
    let frames: usize = durations.iter().sum();
    let mut data = Vec::with_capacity(frames * x.c);
    for (i, &count) in durations.iter().enumerate() {
        for _ in 0..count {
            data.extend_from_slice(x.row(i));
        }
    }
    Seq::new(frames, x.c, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_letter_the_front_end_writes_has_a_token() {
        for c in "AIOQWYabdfhijklmnpstuvwzæðŋɑɒɔəɛɜɡɪɹɾʃʊʌʒʤʧˈˌːθᵊᵻɐ;:,.!?—…\"()“” ".chars()
        {
            assert!(token(c).is_some(), "{c}");
        }
        assert_eq!(token('h'), Some(50));
        assert_eq!(token('ˈ'), Some(156));
        assert_eq!(token('x'), Some(66));
        assert_eq!(token('#'), None);
    }

    #[test]
    fn rows_repeat_for_their_frames() {
        let x = Seq::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let out = repeat(&x, &[1, 2]).unwrap();
        assert_eq!(out.data, [1.0, 2.0, 3.0, 4.0, 3.0, 4.0]);
        assert!(repeat(&x, &[1]).is_err());
    }
}
