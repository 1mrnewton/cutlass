//! Whisper large-v3-turbo on `cutlass-ml`, with word times.
//!
//! The audio goes through in 30 s windows, as OpenAI's `transcribe` takes
//! it with `word_timestamps=True` and `condition_on_previous_text=False`:
//! each window is encoded, decoded greedily with timestamps, cut into
//! segments where two timestamps meet, and its words timed from the
//! decoder's attention ([`timing`]). The next window starts where the
//! last finished segment's last word ends.
//!
//! The model folder holds OpenAI's files as Hugging Face publishes them:
//! `model.safetensors`, `tokenizer.json` and `generation_config.json`.

mod audio;
mod decoder;
mod encoder;
mod encoder_gpu;
mod layers;
mod timing;
mod tokens;
mod weights;

use std::path::Path;
use std::time::{Duration, Instant};

use cutlass_ml::Precision;
use serde_json::Value;

use self::audio::{HOP, RATE, WINDOW};
use self::decoder::{Cache, Decoder, Heard};
pub use self::encoder::{ENCODED_WINDOW, FastEncoder, MEL_WINDOW};
use self::encoder::{Encoder, FRAMES, Ours};
use self::timing::Timed;
use self::tokens::{
    END, FIRST_LANGUAGE, FIRST_TIME, NO_SPEECH, NO_TIMES, START, START_LM, START_PREVIOUS,
    TRANSCRIBE, TRANSLATE, Tokens, VOCABULARY,
};
use crate::prepare::Pcm;
use crate::words::{RecognizedWord, Utterance};
use crate::{ModelError, RecognizeError, Recognizer};

/// Seconds a timestamp token steps.
const TIME_STEP: f32 = 0.02;
/// Mel frames a second.
const FRAMES_A_SECOND: f32 = RATE as f32 / HOP as f32;
/// Mel frames to an encoder frame.
const STRIDE: usize = 2;
/// The most tokens sampled in a window: half the decoder's context.
const SAMPLED: usize = decoder::CONTEXT / 2;
/// The latest the first timestamp may be: 1 s.
const FIRST_TIME_AT_MOST: u32 = 50;
/// The space token, which may not open a window's text.
const SPACE: u32 = 220;
/// Above this chance of no speech a window is skipped, unless its text is
/// likely enough ([`LIKELY`]).
const NO_SPEECH_CHANCE: f32 = 0.6;
/// The average log chance a window's tokens need to be kept despite
/// [`NO_SPEECH_CHANCE`].
const LIKELY: f32 = -1.0;

/// How far one encoder's rows land from another's.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EncoderDifference {
    /// The length of the difference over the length of the expected rows.
    pub relative: f32,
    /// One less the lowest cosine between a row and its expected row: 0
    /// when every row points the same way.
    pub worst_row: f32,
    /// The largest difference in one value.
    pub largest: f32,
}

impl EncoderDifference {
    /// `got` against `expected`, both rows of the model's width. Rows of
    /// unequal count, or a value that is not finite, count as wholly
    /// different.
    #[must_use]
    pub fn between(expected: &[f32], got: &[f32]) -> Self {
        let apart = Self {
            relative: f32::INFINITY,
            worst_row: 2.0,
            largest: f32::INFINITY,
        };
        if expected.len() != got.len() || expected.is_empty() || !got.iter().all(|v| v.is_finite())
        {
            return apart;
        }
        let (mut difference, mut length, mut largest) = (0.0f64, 0.0f64, 0.0f32);
        let mut worst_row = 0.0f32;
        for (want, have) in expected
            .chunks(layers::WIDTH)
            .zip(got.chunks(layers::WIDTH))
        {
            let (mut dot, mut a, mut b) = (0.0f64, 0.0f64, 0.0f64);
            for (x, y) in want.iter().zip(have) {
                let (x, y) = (f64::from(*x), f64::from(*y));
                difference += (x - y) * (x - y);
                length += x * x;
                largest = largest.max((x - y).abs() as f32);
                dot += x * y;
                a += x * x;
                b += y * y;
            }
            let cosine = if a > 0.0 && b > 0.0 {
                dot / (a.sqrt() * b.sqrt())
            } else {
                0.0
            };
            worst_row = worst_row.max((1.0 - cosine) as f32);
        }
        Self {
            relative: (difference.sqrt() / length.sqrt().max(f64::MIN_POSITIVE)) as f32,
            worst_row,
            largest,
        }
    }

    /// The worse of the two on each measure.
    #[must_use]
    pub fn max(self, other: Self) -> Self {
        Self {
            relative: self.relative.max(other.relative),
            worst_row: self.worst_row.max(other.worst_row),
            largest: self.largest.max(other.largest),
        }
    }
}

/// Where a recognition's time went, for the benches:
/// [`Whisper::recognize_timed`].
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct WhisperStages {
    /// The log-mel front.
    pub mel: Duration,
    /// The encoder, every window.
    pub encoder: Duration,
    /// The encoding's keys and values, and the greedy search.
    pub decoder: Duration,
    /// The pass that times the words, and the warp.
    pub words: Duration,
    /// Windows encoded.
    pub windows: usize,
}

pub struct Whisper {
    encoder: Encoder,
    decoder: Decoder,
    tokens: Tokens,
    /// Tokens never sampled.
    suppress: Vec<u32>,
    /// The `(block, head)` pairs that follow the speech.
    heads: Vec<(usize, usize)>,
    /// The spoken language's token; `None` to detect it.
    language: Option<u32>,
    /// The language token the last clip was heard in, told or detected.
    heard: std::sync::Mutex<Option<u32>>,
}

/// One window's greedy decode.
struct Decoded {
    /// The tokens sampled, without the end.
    tokens: Vec<u32>,
    /// The log chance of the tokens and the end.
    log_chance: f64,
    /// The chance that no one speaks.
    no_speech: f32,
}

/// A stretch between two timestamps, in seconds from the clip's start.
struct Segment {
    start: f32,
    end: f32,
    tokens: Vec<u32>,
    words: Vec<Timed>,
}

/// A clip's segments and whether its language puts spaces between words.
struct Transcript {
    segments: Vec<Segment>,
    spaced: bool,
}

/// What `generation_config.json` gives: the tokens never sampled and the
/// `(block, head)` pairs that follow the speech.
struct Config {
    suppress: Vec<u32>,
    heads: Vec<(usize, usize)>,
}

fn config(folder: &Path) -> Result<Config, ModelError> {
    let text =
        std::fs::read(folder.join("generation_config.json")).map_err(|_| ModelError::Weights)?;
    let json: Value = serde_json::from_slice(&text).map_err(|_| ModelError::Weights)?;
    let suppress = json
        .get("suppress_tokens")
        .and_then(Value::as_array)
        .ok_or(ModelError::Weights)?
        .iter()
        .map(|id| {
            id.as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or(ModelError::Weights)
        })
        .collect::<Result<Vec<u32>, _>>()?;
    let heads = json
        .get("alignment_heads")
        .and_then(Value::as_array)
        .ok_or(ModelError::Weights)?
        .iter()
        .map(|pair| {
            let at = |index: usize| {
                pair.get(index)
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
            };
            match (at(0), at(1)) {
                (Some(block), Some(head)) if block < decoder::BLOCKS && head < layers::HEADS => {
                    Ok((block, head))
                }
                _ => Err(ModelError::Weights),
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Config { suppress, heads })
}

impl Whisper {
    /// The model in `folder`, its layers held at `precision`.
    ///
    /// # Errors
    ///
    /// [`ModelError::Weights`] when a file is missing or unreadable,
    /// [`ModelError::Shape`] when a tensor is not the turbo model's shape.
    pub fn load(folder: &Path, precision: Precision) -> Result<Self, ModelError> {
        let weights = weights::SafeFile::open(&folder.join("model.safetensors"))?;
        let encoder = Encoder::Ours(Box::new(Ours::load(&weights, precision)?));
        Self::with_encoder(folder, &weights, encoder, precision)
    }

    /// The model in `folder` with its encoder's blocks on this machine's
    /// GPU, once the GPU passes its check, and the rest in bytes on the
    /// CPU.
    ///
    /// # Errors
    ///
    /// [`ModelError::Gpu`] when there is no GPU or it fails its check, for
    /// the caller to fall back to [`Self::load`]; else as [`Self::load`].
    pub fn on_gpu(folder: &Path) -> Result<Self, ModelError> {
        let weights = weights::SafeFile::open(&folder.join("model.safetensors"))?;
        let encoder = Encoder::Ours(Box::new(Ours::on_gpu(
            &weights,
            crate::unified::checked_gpu()?,
        )?));
        Self::with_encoder(folder, &weights, encoder, Precision::Bytes)
    }

    /// The model in `folder` with `fast` as its whole encoder, and the
    /// decoder in bytes on the CPU. Our encoder's weights are not read.
    /// Trust `fast` first: [`Self::check_fast_encoder`].
    ///
    /// # Errors
    ///
    /// As [`Self::load`].
    pub fn with_fast_encoder(
        folder: &Path,
        fast: Box<dyn FastEncoder>,
    ) -> Result<Self, ModelError> {
        let weights = weights::SafeFile::open(&folder.join("model.safetensors"))?;
        Self::with_encoder(folder, &weights, Encoder::Fast(fast), Precision::Bytes)
    }

    /// How far `fast` lands from our encoder on `windows`, each
    /// [`MEL_WINDOW`] mels as [`Self::mel_windows`] makes them. Ours runs
    /// on this machine's GPU when it passes its check, else in bytes on the
    /// CPU; it is loaded for the check and dropped after it.
    ///
    /// # Errors
    ///
    /// As [`Self::load`] for ours, and either encoder's error.
    pub fn check_fast_encoder(
        folder: &Path,
        fast: &dyn FastEncoder,
        windows: &[Vec<f32>],
    ) -> Result<EncoderDifference, ModelError> {
        let weights = weights::SafeFile::open(&folder.join("model.safetensors"))?;
        let ours = match crate::unified::checked_gpu() {
            Ok(gpu) => Ours::on_gpu(&weights, gpu)?,
            Err(_) => Ours::load(&weights, Precision::Bytes)?,
        };
        drop(weights);
        let ours = Encoder::Ours(Box::new(ours));
        let mut worst = EncoderDifference::default();
        for window in windows {
            let expected = ours.encode(window)?;
            let got = fast.encode(window)?;
            if got.len() != ENCODED_WINDOW {
                return Err(ModelError::Shape);
            }
            worst = worst.max(EncoderDifference::between(&expected, &got));
        }
        Ok(worst)
    }

    /// Our encoder's rows for each of `windows`: on the GPU after its
    /// check when `precision` is `None`, else on the CPU at `precision`.
    /// For the benches.
    ///
    /// # Errors
    ///
    /// As [`Self::load`] and [`Self::on_gpu`].
    #[doc(hidden)]
    pub fn our_encodings(
        folder: &Path,
        precision: Option<Precision>,
        windows: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>, ModelError> {
        let weights = weights::SafeFile::open(&folder.join("model.safetensors"))?;
        let ours = match precision {
            None => Ours::on_gpu(&weights, crate::unified::checked_gpu()?)?,
            Some(precision) => Ours::load(&weights, precision)?,
        };
        let ours = Encoder::Ours(Box::new(ours));
        windows.iter().map(|window| ours.encode(window)).collect()
    }

    /// 30 s of a made-up voice at 16 kHz, the same on every device: what
    /// a fast encoder's check hears when no clip is at hand. Syllables of
    /// a buzz whose pitch glides between 100 and 220 Hz, shaped by three
    /// moving resonances, with pauses and a little noise.
    #[must_use]
    pub fn probe_samples() -> Vec<f32> {
        let rate = RATE as f32;
        let mut noise = 0x2545_f491u32;
        (0..30 * RATE)
            .map(|at| {
                let t = at as f32 / rate;
                // Five syllables a second, one in four left silent.
                let syllable = (t * 5.0) as u32;
                let within = t * 5.0 - syllable as f32;
                let voiced = syllable % 4 != 3;
                let envelope = if voiced {
                    (within * std::f32::consts::PI).sin().powi(2)
                } else {
                    0.0
                };
                let pitch = 160.0 + 60.0 * (t * 0.7).sin();
                let vowel = (syllable % 5) as f32;
                let formants = [
                    300.0 + 120.0 * vowel,
                    900.0 + 300.0 * ((vowel * 1.3).sin() + 1.0),
                    2_400.0 + 100.0 * vowel,
                ];
                let mut voice = 0.0;
                let mut harmonic = 1.0;
                while harmonic * pitch < 4_000.0 {
                    let frequency = harmonic * pitch;
                    let gain: f32 = formants
                        .iter()
                        .map(|formant| 1.0 / (1.0 + ((frequency - formant) / 120.0).powi(2)))
                        .sum();
                    voice += gain * (std::f32::consts::TAU * frequency * t).sin() / harmonic.sqrt();
                    harmonic += 1.0;
                }
                noise ^= noise << 13;
                noise ^= noise >> 17;
                noise ^= noise << 5;
                let hiss = (noise as f32 / u32::MAX as f32 - 0.5) * 0.01;
                0.08 * envelope * voice + hiss
            })
            .collect()
    }

    /// The mel windows of the first `windows` 30 s of 16 kHz `samples`,
    /// as the encoder takes them.
    #[must_use]
    pub fn mel_windows(samples: &[f32], windows: usize) -> Vec<Vec<f32>> {
        let mel = audio::log_mel(samples);
        (0..windows)
            .map(|at| at * WINDOW)
            .take_while(|start| *start < mel.content.max(1))
            .map(|start| mel.window(start, WINDOW.min(mel.content.saturating_sub(start))))
            .collect()
    }

    fn with_encoder(
        folder: &Path,
        weights: &weights::SafeFile,
        encoder: Encoder,
        precision: Precision,
    ) -> Result<Self, ModelError> {
        let tokens = Tokens::load(&folder.join("tokenizer.json"))?;
        let Config {
            mut suppress,
            heads,
        } = config(folder)?;
        suppress.extend([
            TRANSCRIBE,
            TRANSLATE,
            START,
            START_PREVIOUS,
            START_LM,
            NO_SPEECH,
        ]);
        suppress.sort_unstable();
        suppress.dedup();
        Ok(Self {
            encoder,
            decoder: Decoder::load(weights, precision)?,
            tokens,
            suppress,
            heads,
            language: None,
            heard: std::sync::Mutex::new(None),
        })
    }

    /// Where the encoder's blocks run: `cpu`, or the GPU's name.
    #[must_use]
    pub fn engine(&self) -> &str {
        self.encoder.engine()
    }

    /// The model told the spoken language, by its code such as `en`;
    /// `None` when the code is not one it knows.
    #[must_use]
    pub fn with_language(mut self, code: &str) -> Option<Self> {
        self.set_language(Some(code)).then_some(self)
    }

    /// The code of the language the last clip was heard in, such as `fr`:
    /// the one the model was told, or the one it detected. `None` before
    /// any clip with speech in it was heard.
    #[must_use]
    pub fn heard_language(&self) -> Option<String> {
        let token = self.heard.lock().ok().and_then(|heard| *heard)?;
        self.tokens.code(token).map(str::to_owned)
    }

    /// Tells the model the spoken language by its code, or with `None` to
    /// detect it in the first window. A code it does not know changes
    /// nothing and answers `false`.
    pub fn set_language(&mut self, code: Option<&str>) -> bool {
        match code {
            None => self.language = None,
            Some(code) => match self.tokens.language(code) {
                Some(token) => self.language = Some(token),
                None => return false,
            },
        }
        true
    }

    /// The language token most likely spoken in a window.
    fn detect(&self, heard: &Heard) -> Result<u32, ModelError> {
        let pass = self
            .decoder
            .pass(&[START], &mut Cache::default(), heard, &[])?;
        let logits = self.decoder.logits(&pass.hidden)?;
        let mut best = (FIRST_LANGUAGE, f32::NEG_INFINITY);
        for id in FIRST_LANGUAGE..TRANSLATE {
            let value = logits
                .get(id as usize)
                .copied()
                .unwrap_or(f32::NEG_INFINITY);
            if value > best.1 {
                best = (id, value);
            }
        }
        Ok(best.0)
    }

    /// The logits of the next token after `sampled`, with the tokens it
    /// may not be set to minus infinity, as OpenAI's logit filters do.
    fn filter(&self, logits: &mut [f32], sampled: &[u32]) {
        let mut block = |range: std::ops::Range<usize>| {
            for value in logits.get_mut(range).unwrap_or_default() {
                *value = f32::NEG_INFINITY;
            }
        };
        let time = FIRST_TIME as usize;
        if sampled.is_empty() {
            block(SPACE as usize..SPACE as usize + 1);
            block(END as usize..END as usize + 1);
        }
        for id in &self.suppress {
            block(*id as usize..*id as usize + 1);
        }
        block(NO_TIMES as usize..NO_TIMES as usize + 1);
        let is_time = |token: &u32| *token >= FIRST_TIME;
        let last = sampled.last().is_some_and(is_time);
        let penultimate = sampled.len() < 2 || sampled.get(sampled.len() - 2).is_some_and(is_time);
        if last {
            if penultimate {
                block(time..VOCABULARY);
            } else {
                block(0..END as usize);
            }
        }
        if let Some(latest) = sampled.iter().rev().find(|token| is_time(token)) {
            let mut least = *latest as usize;
            if !(last && !penultimate) {
                least += 1;
            }
            block(time..least);
        }
        if sampled.is_empty() {
            block(0..time);
            block(time + FIRST_TIME_AT_MOST as usize + 1..VOCABULARY);
        }
        // When the timestamps together are likelier than any text token, a
        // timestamp comes next.
        let (text, times) = logits.split_at_mut(time.min(logits.len()));
        let top = logits_top(times).max(logits_top(text));
        if top.is_finite() {
            let times_chance = times.iter().map(|v| f64::from(v - top).exp()).sum::<f64>();
            let best_text = text
                .iter()
                .map(|v| f64::from(v - top).exp())
                .fold(0.0, f64::max);
            if times_chance > best_text {
                for value in text.iter_mut() {
                    *value = f32::NEG_INFINITY;
                }
            }
        }
    }

    /// One window's greedy decode in `language`.
    fn decode(&self, heard: &Heard, language: u32) -> Result<Decoded, ModelError> {
        let mut cache = Cache::default();
        let prompt = [START, language, TRANSCRIBE];
        let pass = self.decoder.pass(&prompt, &mut cache, heard, &[])?;
        let first = pass.hidden.get(..layers::WIDTH).unwrap_or_default();
        let no_speech = chance(&self.decoder.logits(first)?, NO_SPEECH);
        let last = pass
            .hidden
            .get((prompt.len() - 1) * layers::WIDTH..)
            .unwrap_or_default();
        let mut logits = self.decoder.logits(last)?;
        let mut tokens = Vec::new();
        let mut log_chance = 0.0f64;
        for _ in 0..SAMPLED {
            self.filter(&mut logits, &tokens);
            let top = logits_top(&logits);
            let total = logits
                .iter()
                .map(|v| f64::from(v - top).exp())
                .sum::<f64>()
                .ln();
            let (choice, best) =
                logits
                    .iter()
                    .enumerate()
                    .fold((0, f32::NEG_INFINITY), |best, (at, v)| {
                        if *v > best.1 { (at, *v) } else { best }
                    });
            log_chance += f64::from(best - top) - total;
            let choice = u32::try_from(choice).map_err(|_| ModelError::Shape)?;
            if choice == END || cache.len() >= decoder::CONTEXT {
                break;
            }
            tokens.push(choice);
            let pass = self.decoder.pass(&[choice], &mut cache, heard, &[])?;
            logits = self.decoder.logits(&pass.hidden)?;
        }
        Ok(Decoded {
            tokens,
            log_chance,
            no_speech,
        })
    }

    /// The words of `text` in a window, timed from the window's start.
    fn align(
        &self,
        heard: &Heard,
        language: u32,
        text: &[u32],
        frames: usize,
    ) -> Result<Vec<Timed>, ModelError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut tokens = vec![START, language, TRANSCRIBE, NO_TIMES];
        tokens.extend_from_slice(text);
        tokens.push(END);
        let pass = self
            .decoder
            .pass(&tokens, &mut Cache::default(), heard, &self.heads)?;
        Ok(timing::align(
            &self.tokens,
            !self.tokens.unspaced(language),
            text,
            &pass.scores,
            FRAMES,
            frames / STRIDE,
        ))
    }

    /// The words of 16 kHz `samples`, timed in seconds from their start,
    /// or `None` once `stop`, asked before each window, answers true.
    fn transcribe(
        &self,
        samples: &[f32],
        stages: &mut WhisperStages,
        stop: &dyn Fn() -> bool,
    ) -> Result<Option<Transcript>, ModelError> {
        if stop() {
            return Ok(None);
        }
        let started = Instant::now();
        let mel = audio::log_mel(samples);
        stages.mel += started.elapsed();
        let mut seek = 0;
        let mut language = self.language;
        let mut last_speech = 0.0f32;
        let mut all = Vec::new();
        while seek < mel.content {
            if stop() {
                return Ok(None);
            }
            let offset = seek as f32 / FRAMES_A_SECOND;
            let size = WINDOW.min(mel.content - seek);
            let started = Instant::now();
            let encoded = self.encoder.encode(&mel.window(seek, size))?;
            stages.encoder += started.elapsed();
            stages.windows += 1;
            let started = Instant::now();
            let heard = self.decoder.hear(&encoded)?;
            let spoken = match language {
                Some(spoken) => spoken,
                None => {
                    let spoken = self.detect(&heard)?;
                    language = Some(spoken);
                    spoken
                }
            };
            let decoded = self.decode(&heard, spoken)?;
            stages.decoder += started.elapsed();
            let average = decoded.log_chance / (decoded.tokens.len() + 1) as f64;
            if decoded.no_speech > NO_SPEECH_CHANCE && average <= f64::from(LIKELY) {
                seek += size;
                continue;
            }
            let (mut segments, ends_alone) = cut(&decoded.tokens, offset);
            seek += match ends_alone {
                true => size,
                false => segments
                    .last()
                    .and_then(|segment| segment.tokens.last())
                    .filter(|token| **token >= FIRST_TIME)
                    .map_or(size, |token| (*token - FIRST_TIME) as usize * STRIDE),
            };
            if segments.is_empty() && !decoded.tokens.is_empty() {
                // No two timestamps met: one segment of it all.
                let duration = decoded
                    .tokens
                    .iter()
                    .rev()
                    .find(|token| **token > FIRST_TIME)
                    .map_or(size as f32 / FRAMES_A_SECOND, |token| {
                        (*token - FIRST_TIME) as f32 * TIME_STEP
                    });
                segments.push(Segment {
                    start: offset,
                    end: offset + duration,
                    tokens: decoded.tokens.clone(),
                    words: Vec::new(),
                });
            }
            let started = Instant::now();
            self.time_words(
                &heard,
                spoken,
                &mut segments,
                offset,
                size,
                &mut last_speech,
            )?;
            stages.words += started.elapsed();
            if !ends_alone {
                let end = segments
                    .iter()
                    .rev()
                    .find_map(|segment| segment.words.last().map(|word| word.end))
                    .or_else(|| segments.last().map(|segment| segment.end));
                if let Some(end) = end.filter(|end| *end > offset) {
                    seek = (end * FRAMES_A_SECOND).round() as usize;
                }
            }
            if let Some(end) = segments
                .iter()
                .rev()
                .find_map(|segment| segment.words.last().map(|word| word.end))
            {
                last_speech = end;
            }
            for mut segment in segments {
                let empty = self.tokens.text(&segment.tokens).trim().is_empty();
                if segment.start == segment.end || empty {
                    segment.words.clear();
                }
                all.push(segment);
            }
        }
        if let Ok(mut heard) = self.heard.lock() {
            *heard = language;
        }
        Ok(Some(Transcript {
            segments: all,
            spaced: !language.is_some_and(|language| self.tokens.unspaced(language)),
        }))
    }

    /// Times the words of a window's segments, then trims words that run
    /// long at a pause or past their segment, as OpenAI's
    /// `add_word_timestamps` does.
    fn time_words(
        &self,
        heard: &Heard,
        language: u32,
        segments: &mut [Segment],
        offset: f32,
        frames: usize,
        last_speech: &mut f32,
    ) -> Result<(), ModelError> {
        let per_segment: Vec<Vec<u32>> = segments
            .iter()
            .map(|segment| {
                segment
                    .tokens
                    .iter()
                    .copied()
                    .filter(|t| *t < END)
                    .collect()
            })
            .collect();
        let text: Vec<u32> = per_segment.iter().flatten().copied().collect();
        let mut alignment = self.align(heard, language, &text, frames)?;
        let mut durations: Vec<f32> = alignment
            .iter()
            .map(|word| word.end - word.start)
            .filter(|duration| *duration != 0.0)
            .collect();
        durations.sort_by(f32::total_cmp);
        let median = match durations.len() {
            0 => 0.0,
            count if count % 2 == 1 => durations[count / 2],
            count => (durations[count / 2 - 1] + durations[count / 2]) / 2.0,
        }
        .min(0.7);
        let longest = median * 2.0;
        if !durations.is_empty() {
            const SENTENCE_ENDS: &str = ".\u{3002}!\u{ff01}?\u{ff1f}";
            for at in 1..alignment.len() {
                let (before, word) = alignment.split_at_mut(at);
                let (Some(previous), Some(word)) = (before.last(), word.first_mut()) else {
                    continue;
                };
                if word.end - word.start > longest {
                    if !word.text.is_empty() && SENTENCE_ENDS.contains(word.text.as_str()) {
                        word.end = word.start + longest;
                    } else if !previous.text.is_empty()
                        && SENTENCE_ENDS.contains(previous.text.as_str())
                    {
                        word.start = word.end - longest;
                    }
                }
            }
        }
        timing::merge_punctuation(&mut alignment);
        let mut next = alignment.into_iter();
        for (segment, text) in segments.iter_mut().zip(&per_segment) {
            let mut saved = 0;
            let mut words: Vec<Timed> = Vec::new();
            while saved < text.len() {
                let Some(timing) = next.next() else {
                    break;
                };
                saved += timing.tokens.len();
                if !timing.text.is_empty() {
                    words.push(Timed {
                        start: offset + timing.start,
                        end: offset + timing.end,
                        ..timing
                    });
                }
            }
            if !words.is_empty() {
                let gap = words[0].end - *last_speech > median * 4.0;
                let long_first = words[0].end - words[0].start > longest;
                let long_pair = words.len() > 1 && words[1].end - words[0].start > longest * 2.0;
                if gap && (long_first || long_pair) {
                    if words.len() > 1 && words[1].end - words[1].start > longest {
                        let boundary = (words[1].end / 2.0).max(words[1].end - longest);
                        words[0].end = boundary;
                        words[1].start = boundary;
                    }
                    words[0].start = (words[0].end - longest).max(0.0);
                }
                let first = &mut words[0];
                if segment.start < first.end && segment.start - 0.5 > first.start {
                    first.start = (first.end - median).min(segment.start).max(0.0);
                } else {
                    segment.start = first.start;
                }
                let last = words.len() - 1;
                let last = &mut words[last];
                if segment.end > last.start && segment.end + 0.5 < last.end {
                    last.end = (last.start + median).max(segment.end);
                } else {
                    segment.end = last.end;
                }
                *last_speech = segment.end;
            }
            segment.words = words;
        }
        Ok(())
    }
}

/// The largest finite value of `values`, or minus infinity.
fn logits_top(values: &[f32]) -> f32 {
    values.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

/// The softmax chance of token `id` in `logits`.
fn chance(logits: &[f32], id: u32) -> f32 {
    let top = logits_top(logits);
    let total: f64 = logits.iter().map(|v| f64::from(v - top).exp()).sum();
    let value = logits
        .get(id as usize)
        .copied()
        .unwrap_or(f32::NEG_INFINITY);
    (f64::from(value - top).exp() / total) as f32
}

/// A window's tokens cut into segments where two timestamps meet, with
/// whether they end in a lone timestamp (nothing said after it).
fn cut(tokens: &[u32], offset: f32) -> (Vec<Segment>, bool) {
    let is_time = |token: &u32| *token >= FIRST_TIME;
    let count = tokens.len();
    let ends_alone = count >= 2 && !is_time(&tokens[count - 2]) && is_time(&tokens[count - 1]);
    let mut cuts: Vec<usize> = (1..count)
        .filter(|at| is_time(&tokens[at - 1]) && is_time(&tokens[*at]))
        .collect();
    if cuts.is_empty() {
        return (Vec::new(), ends_alone);
    }
    if ends_alone {
        cuts.push(count);
    }
    let mut segments = Vec::new();
    let mut from = 0;
    for to in cuts {
        let part = tokens.get(from..to).unwrap_or_default();
        let at = |token: Option<&u32>| {
            token.map_or(0.0, |token| {
                token.saturating_sub(FIRST_TIME) as f32 * TIME_STEP
            })
        };
        segments.push(Segment {
            start: offset + at(part.first()),
            end: offset + at(part.last()),
            tokens: part.to_vec(),
            words: Vec::new(),
        });
        from = to;
    }
    (segments, ends_alone)
}

impl Recognizer for Whisper {
    fn sample_rate(&self) -> u32 {
        RATE as u32
    }

    fn recognize(&self, pcm: &Pcm) -> Result<Vec<Utterance>, RecognizeError> {
        self.recognize_until(pcm, &|| false)
    }

    fn recognize_until(
        &self,
        pcm: &Pcm,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<Utterance>, RecognizeError> {
        self.recognize_timed(pcm, &mut WhisperStages::default(), stop)
    }
}

impl Whisper {
    /// [`Recognizer::recognize_until`], adding each stage's time to
    /// `stages`.
    ///
    /// # Errors
    ///
    /// As [`Recognizer::recognize_until`].
    #[doc(hidden)]
    pub fn recognize_timed(
        &self,
        pcm: &Pcm,
        stages: &mut WhisperStages,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<Utterance>, RecognizeError> {
        if pcm.sample_rate != self.sample_rate() {
            return Err(RecognizeError::SampleRate {
                expected: self.sample_rate(),
                actual: pcm.sample_rate,
            });
        }
        let transcript = self
            .transcribe(&pcm.samples, stages, stop)
            .map_err(|_| RecognizeError::Model)?
            .ok_or(RecognizeError::Stopped)?;
        let mut words: Vec<RecognizedWord> = Vec::new();
        let mut last_start = 0;
        for word in transcript
            .segments
            .iter()
            .flat_map(|segment| &segment.words)
        {
            let text = word.text.trim();
            if text.is_empty() {
                continue;
            }
            let start_ms = ((word.start * 1_000.0).round() as i64).max(last_start);
            let end_ms = ((word.end * 1_000.0).round() as i64).max(start_ms);
            // OpenAI's words keep the space before them; one without it
            // (".8" after " 3", "-up" after " wake") goes on the word
            // before, as the text reads.
            if let Some(before) = words
                .last_mut()
                .filter(|_| transcript.spaced && !word.text.starts_with(' '))
            {
                before.text.push_str(text);
                before.end_ms = before.end_ms.max(end_ms);
                continue;
            }
            last_start = start_ms;
            words.push(RecognizedWord {
                text: text.to_owned(),
                start_ms,
                end_ms,
            });
        }
        if words.is_empty() {
            Ok(Vec::new())
        } else {
            Ok(vec![Utterance { words }])
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use cutlass_model::TimeRange;

    use super::*;
    use crate::{FileSource, PcmSource};

    fn real() -> Option<(PathBuf, Pcm)> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        let model = root.join("whisper-large-v3-turbo");
        let wav = root.join("GOOGLE IS BACK! (Gemini 3.8 Flash).wav");
        if !model.join("model.safetensors").is_file() || !wav.is_file() {
            crate::weights_missing("the Whisper weights or the Gemini sound");
            return None;
        }
        let pcm = FileSource::new(&wav)
            .read(&TimeRange::new(0, 12_000_000))
            .unwrap();
        Some((model, crate::prepare::fit(pcm, RATE as u32).unwrap()))
    }

    fn texts(heard: &[Utterance]) -> Vec<String> {
        heard
            .iter()
            .flat_map(|utterance| utterance.words.iter().map(|word| word.text.clone()))
            .collect()
    }

    /// The first words, as whisper-cli greedy (`-bs 1 -mc 0 -nf`) hears
    /// them on the first 30 s, the detected language, and the GPU's
    /// encoder hearing what the CPU's does.
    #[test]
    fn a_language_token_gives_its_code_back() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/whisper-large-v3-turbo/tokenizer.json");
        if !path.is_file() {
            crate::weights_missing("the Whisper tokenizer");
            return;
        }
        let vocabulary = Tokens::load(&path).unwrap();
        for code in ["en", "fr", "zh", "yue", "haw"] {
            let token = vocabulary.language(code).unwrap();
            assert_eq!(vocabulary.code(token), Some(code));
        }
        assert_eq!(vocabulary.code(END), None);
        assert_eq!(vocabulary.code(TRANSCRIBE), None);
    }

    #[test]
    fn the_difference_of_two_encodings() {
        let width = layers::WIDTH;
        let rows: Vec<f32> = (0..2 * width).map(|at| (at % 7) as f32 - 3.0).collect();
        let same = EncoderDifference::between(&rows, &rows);
        assert!(same.relative == 0.0 && same.largest == 0.0 && same.worst_row < 1e-6);
        let doubled: Vec<f32> = rows.iter().map(|v| v * 2.0).collect();
        let found = EncoderDifference::between(&rows, &doubled);
        assert!((found.relative - 1.0).abs() < 1e-6);
        assert!(found.worst_row < 1e-6, "same direction: {found:?}");
        let mut turned = rows.clone();
        for value in &mut turned[width..] {
            *value = -*value;
        }
        let found = EncoderDifference::between(&rows, &turned);
        assert!((found.worst_row - 2.0).abs() < 1e-6);
        assert_eq!(found.largest, 6.0);
        // Not comparable: wholly different.
        for got in [&rows[..width], &[f32::NAN; 2 * 1_280][..]] {
            let found = EncoderDifference::between(&rows, got);
            assert!(found.relative.is_infinite() && found.worst_row == 2.0);
        }
        assert_eq!(found.max(EncoderDifference::default()), found);
    }

    #[test]
    fn the_probe_is_30_seconds_the_same_every_time() {
        let probe = Whisper::probe_samples();
        assert_eq!(probe.len(), 30 * RATE);
        assert_eq!(probe, Whisper::probe_samples());
        assert!(probe.iter().all(|v| v.is_finite() && v.abs() < 1.0));
        let windows = Whisper::mel_windows(&probe, 3);
        // 30 s of sound is one window, however many are asked for.
        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0].len(), MEL_WINDOW);
        assert_eq!(Whisper::mel_windows(&[0.0; 16_000 * 61], 5).len(), 3);
    }

    /// A fast encoder that gives too few rows, or values that are not
    /// finite, is refused, and so is a window of the wrong size.
    #[test]
    fn a_fast_encoders_rows_are_checked() {
        struct Short(Vec<f32>);
        impl FastEncoder for Short {
            fn name(&self) -> &str {
                "short"
            }
            fn encode(&self, _: &[f32]) -> Result<Vec<f32>, ModelError> {
                Ok(self.0.clone())
            }
        }
        let window = vec![0.0; MEL_WINDOW];
        for rows in [
            vec![0.0; ENCODED_WINDOW - 1],
            vec![f32::NAN; ENCODED_WINDOW],
        ] {
            let encoder = Encoder::Fast(Box::new(Short(rows)));
            assert_eq!(encoder.engine(), "short");
            assert_eq!(encoder.encode(&window).err(), Some(ModelError::Shape));
        }
        let encoder = Encoder::Fast(Box::new(Short(vec![0.5; ENCODED_WINDOW])));
        assert_eq!(encoder.encode(&window).unwrap().len(), ENCODED_WINDOW);
        assert_eq!(encoder.encode(&window[1..]).err(), Some(ModelError::Shape));
    }

    #[test]
    fn whisper_hears_the_words_on_the_cpu_and_on_the_gpu() {
        let Some((dir, pcm)) = real() else {
            return;
        };
        let cpu = Whisper::load(&dir, Precision::Bytes).unwrap();
        assert_eq!(cpu.heard_language(), None);
        let heard = cpu.recognize(&pcm).unwrap();
        // Detected, as nothing told it.
        assert_eq!(cpu.heard_language().as_deref(), Some("en"));
        let words = texts(&heard);
        assert_eq!(
            words[..8],
            [
                "Google", "is", "back.", "They", "just", "dropped", "Gemini", "3.8"
            ]
        );
        let times: Vec<(i64, i64)> = heard[0]
            .words
            .iter()
            .map(|word| (word.start_ms, word.end_ms))
            .collect();
        assert!(times.windows(2).all(|pair| pair[0].0 <= pair[1].0));
        assert!(
            times
                .iter()
                .all(|(start, end)| start <= end && *end <= 12_500)
        );
        match Whisper::on_gpu(&dir) {
            Ok(gpu) => assert_eq!(texts(&gpu.recognize(&pcm).unwrap()), words),
            Err(ModelError::Gpu) if std::env::var_os("CUTLASS_REQUIRE_GPU").is_none() => {}
            Err(error) => panic!("{error:?}"),
        }
    }
}
