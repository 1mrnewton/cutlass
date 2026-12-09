//! Text into samples: the front end and the model together, with the
//! voices read once.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use cutlass_download::Checksum;
use cutlass_ml::weights::Weights;

use crate::catalog::{self, DICTIONARY, MODEL, SPELLING, VoiceEntry};
use crate::text::g2p::G2p;
use crate::text::lexicon::Lexicon;
use crate::{Kokoro, Noise, Phonemizer, Pieces, Voice, VoiceError};

/// The voice model, loaded from its folder.
pub struct Speaker {
    dir: PathBuf,
    phonemizer: Phonemizer,
    model: Kokoro,
    voices: HashMap<&'static str, Voice>,
    pieces: Pieces,
}

impl Speaker {
    /// Load everything in `dir` (the model's folder, [`catalog::folder`]).
    ///
    /// # Errors
    ///
    /// Why a file did not read.
    pub fn load(dir: &Path) -> Result<Self, VoiceError> {
        let text = std::fs::read_to_string(dir.join(DICTIONARY.file))
            .map_err(|error| VoiceError::Io(error.to_string()))?;
        let lexicon = Lexicon::parse(&text);
        let g2p = G2p::new(&Weights::read(&dir.join(SPELLING.file))?)?;
        let model = Kokoro::load(&dir.join(MODEL.file))?;
        Ok(Self {
            dir: dir.to_owned(),
            phonemizer: Phonemizer::new(lexicon, Some(g2p), crate::Accent::American),
            model,
            voices: HashMap::new(),
            pieces: Pieces::for_this_device(),
        })
    }

    /// How much one pass says: a sentence on a phone, as much as fits
    /// elsewhere ([`Pieces::for_this_device`]) until set here.
    pub fn set_pieces(&mut self, pieces: Pieces) {
        self.pieces = pieces;
    }

    /// `text` said by the voice `voice` (an id; an unknown one is the
    /// default) at `speed`, as samples at [`crate::RATE`]. Long text is
    /// said a piece at a time, a few sentences or on a phone one
    /// ([`Pieces`]); `fraction` hears how many are done,
    /// 0 to 1. The same text, voice and speed always give the same
    /// samples.
    ///
    /// # Errors
    ///
    /// [`VoiceError::Empty`] when there is nothing to say,
    /// [`VoiceError::Cancelled`] when `cancelled` says so, and why the
    /// model failed otherwise.
    pub fn say(
        &mut self,
        text: &str,
        voice: &str,
        speed: f32,
        cancelled: &dyn Fn() -> bool,
        fraction: &dyn Fn(f32),
    ) -> Result<Vec<f32>, VoiceError> {
        let entry = catalog::voice(voice);
        self.phonemizer.set_accent(entry.accent);
        let pieces = self.phonemizer.pieces(text, self.pieces);
        let seed = seed(&key(text, entry.id, speed));
        let style = self.voice(entry)?.clone();
        let mut samples = Vec::new();
        let mut said = 0;
        for (index, piece) in pieces.iter().enumerate() {
            if cancelled() {
                return Err(VoiceError::Cancelled);
            }
            match self.model.speak(
                piece,
                &style,
                speed,
                Noise::Seeded(seed.wrapping_add(index as u64)),
                cancelled,
            ) {
                Ok(spoken) => {
                    samples.extend_from_slice(&spoken.samples);
                    said += 1;
                }
                // Punctuation alone, between sentences.
                Err(VoiceError::Empty) => {}
                Err(error) => return Err(error),
            }
            fraction((index + 1) as f32 / pieces.len() as f32);
        }
        if said == 0 {
            return Err(VoiceError::Empty);
        }
        Ok(samples)
    }

    fn voice(&mut self, entry: &'static VoiceEntry) -> Result<&Voice, VoiceError> {
        if !self.voices.contains_key(entry.id) {
            let voice = Voice::read(&self.dir.join(entry.file.file))?;
            self.voices.insert(entry.id, voice);
        }
        self.voices.get(entry.id).ok_or(VoiceError::Empty)
    }
}

/// A name for what `text` said by `voice` at `speed` gives: the same for
/// the same three, so a file made once is used again.
#[must_use]
pub fn key(text: &str, voice: &str, speed: f32) -> String {
    let voice = catalog::voice(voice).id;
    let speed = (speed * 100.0).round() as i32;
    let hex = Checksum::of(format!("kokoro-v1_0\n{voice}\n{speed}\n{text}").as_bytes()).to_hex();
    format!("{voice}-{}", &hex[..24])
}

fn seed(key: &str) -> u64 {
    key.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[cfg(test)]
mod tests {
    use super::key;

    #[test]
    fn the_key_follows_text_voice_and_speed() {
        let a = key("Hello.", "af_heart", 1.0);
        assert_eq!(a, key("Hello.", "af_heart", 1.0));
        assert!(a.starts_with("af_heart-"));
        assert_ne!(a, key("Hello!", "af_heart", 1.0));
        assert_ne!(a, key("Hello.", "bf_emma", 1.0));
        assert_ne!(a, key("Hello.", "af_heart", 1.2));
        assert_eq!(key("Hi", "nobody", 1.0), key("Hi", "af_heart", 1.0));
    }
}
