//! Parakeet unified English. FastConformer encoder, RNN-T greedy search.
//!
//! `open` reads `parakeet-unified-en-0.6b.nemo` from `dir`. The archive holds
//! the NeMo checkpoint and the sentence-piece vocabulary. The model runs on
//! `cutlass-ml`, on the CPU. [`ParakeetUnified::cpu`] holds the encoder's
//! weights as bytes, which is about three times faster than floats and
//! changes about one word in two hundred on clear speech;
//! [`ParakeetUnified::open`] takes the [`Precision`]. The prediction
//! network and the joint are small and stay in floats. Audio longer than 30
//! seconds is recognized in chunks so the attention grid stays bounded.
//!
//! [`ParakeetUnified::pack`] writes the weights as this crate wants them,
//! the encoder's already in bytes, into a file a quarter of the archive's
//! size; `cpu` loads from it when it is there.
//!
//! The weights are read in place: the checkpoint is a zip stored whole
//! inside the archive, and [`crate::checkpoint`] reads one tensor at a time
//! from it, so nothing is copied out to disk first.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use cutlass_ml::{Linear, Precision, relu, sigmoid};

use crate::checkpoint::Checkpoint;
use crate::conformer::{Conformer, HIDDEN, NEMO, Tensors};
use crate::conformer_gpu::GpuConformer;
use crate::features::{self, ENCODER_HOP_MS, N_FFT, WINDOW};
use crate::packed::{Packed, Packer};
use crate::parakeet;
use crate::prepare::Pcm;
use crate::search::Span;
use crate::words::{RecognizedWord, Utterance};
use crate::{ModelError, RecognizeError, Recognizer};

const PRED: usize = 640;
const VOCAB: usize = 1024;
const CLASSES: usize = 1025;
const BLANK: usize = 1024;
const MELS: usize = NEMO.mels;
const BINS: usize = N_FFT / 2 + 1;
const MAX_SYMBOLS: usize = 10;
/// Pieces whose words are still being found while the next is encoded.
const PENDING: usize = 2;
/// Frames the joint looks at in one product during the search.
const RUN: usize = 8;
const CHUNK_SAMPLES: usize = 16_000 * 30;
const ARCHIVE: &str = "parakeet-unified-en-0.6b.nemo";

/// An encoder standing in for this model's own: log-mel rows of 128 and their
/// count in, output rows of 1024 out.
type EncoderFn<'a> = dyn FnMut(&[f32], usize) -> Option<Vec<f32>> + 'a;

/// Where a recognition spent its time, from
/// [`ParakeetUnified::recognize_timed`].
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Stages {
    /// The log-mel front end.
    pub mel: Duration,
    pub encoder: Duration,
    /// The joint's view of the frames, the prediction network and the
    /// greedy search.
    pub decoder: Duration,
    /// Moving each word's start back to where its sound begins.
    pub onsets: Duration,
}

/// A piece's words, and the time its search and its onsets took.
type Decoded = Result<(Vec<RecognizedWord>, Duration, Duration), RecognizeError>;
/// A piece being decoded on its own thread.
type Decoding<'a> = std::thread::ScopedJoinHandle<'a, Decoded>;

/// Where the encoder runs.
enum Encoder {
    Cpu(Box<Conformer>),
    Gpu(Box<GpuConformer>),
}

impl Encoder {
    fn encode(&self, mel: &[f32], frames: usize) -> Result<(Vec<f32>, usize), ModelError> {
        match self {
            Self::Cpu(encoder) => encoder.encode(mel, frames),
            Self::Gpu(encoder) => encoder.encode(mel, frames),
        }
    }
}

/// What a model is built to run on.
enum Engine {
    Cpu(Precision),
    Gpu(Box<cutlass_ml_gpu::Gpu>),
}

/// This machine's GPU, once its shaders give the CPU's answers.
pub(crate) fn checked_gpu() -> Result<cutlass_ml_gpu::Gpu, ModelError> {
    let gpu = cutlass_ml_gpu::Gpu::open().map_err(|_| ModelError::Gpu)?;
    gpu.check().map_err(|_| ModelError::Gpu)?;
    Ok(gpu)
}

/// FastConformer RNN-T.
pub struct ParakeetUnified {
    window: Vec<f32>,
    filterbank: Vec<f32>,
    encoder: Encoder,
    /// One row of [`PRED`] per class.
    embed: Vec<f32>,
    layer0: Gate,
    /// Each class's embedding through layer 0's input weights, made the
    /// first time the class is heard: speech says the same pieces again
    /// and again, and this is a quarter of a step's work.
    entered: Vec<OnceLock<Vec<f32>>>,
    layer1: Gate,
    predict: Linear,
    encode: Linear,
    joint: Linear,
    vocab: Vec<String>,
}

/// One LSTM layer: the four gates' weights over the input and over the
/// layer's own last output.
struct Gate {
    input: Linear,
    hidden: Linear,
}

/// The prediction network's memory: each layer's output and cell.
struct LstmState {
    h0: Vec<f32>,
    c0: Vec<f32>,
    h1: Vec<f32>,
    c1: Vec<f32>,
}

fn ml<T>(result: Result<T, cutlass_ml::MlError>) -> Result<T, ModelError> {
    result.map_err(|_| ModelError::Shape)
}

impl ParakeetUnified {
    /// The model with its encoder's weights as bytes.
    pub fn cpu(dir: &Path) -> Result<Self, ModelError> {
        Self::open(dir, Precision::Bytes)
    }

    /// The file [`Self::pack`] writes into the model's folder.
    pub const PACKED: &str = "parakeet-unified-en-0.6b.cutlass.safetensors";
    /// The model's own file, as NVIDIA publishes it.
    pub const ARCHIVE: &str = ARCHIVE;

    /// The model with its encoder's weights held at `precision`.
    ///
    /// Bytes come from the packed file when `dir` has a good one, and from
    /// the model's own archive otherwise. Floats are only in the archive.
    pub fn open(dir: &Path, precision: Precision) -> Result<Self, ModelError> {
        let nemo = dir.join(ARCHIVE);
        if precision == Precision::Bytes {
            match Self::open_packed(&dir.join(Self::PACKED)) {
                Ok(model) => return Ok(model),
                // With no archive to fall back on, say why this failed.
                Err(error) if !nemo.is_file() => return Err(error),
                Err(_) => {}
            }
        }
        let (weights, vocab) = archive(&nemo)?;
        Self::build(&weights, precision, vocab)
    }

    /// Whether `dir` has the packed file. It may still be one this build
    /// does not read; [`Self::open`] finds that out.
    #[must_use]
    pub fn packed(dir: &Path) -> bool {
        dir.join(Self::PACKED).is_file()
    }

    /// Writes the packed file into `dir` from the model's archive there:
    /// the encoder's weights already in bytes, a quarter of the archive's
    /// size, and quicker to load. The model then loads from it with the
    /// same result, and the archive is no longer needed for
    /// [`Self::cpu`].
    pub fn pack(dir: &Path) -> Result<(), ModelError> {
        Self::pack_to(&dir.join(ARCHIVE), &dir.join(Self::PACKED))
    }

    fn pack_to(nemo: &Path, dest: &Path) -> Result<(), ModelError> {
        let (weights, vocab) = archive(nemo)?;
        let mut scratch = dest.as_os_str().to_owned();
        scratch.push(".data");
        let packer = Packer::new(&weights, Path::new(&scratch))?;
        // Loading through the packer is what fills the file.
        let loaded = Self::build(&packer, Precision::Bytes, vocab);
        match loaded {
            Ok(model) => packer.finish(&model.vocab, dest),
            Err(error) => {
                drop(packer);
                let _ = std::fs::remove_file(&scratch);
                Err(error)
            }
        }
    }

    /// The model from the packed file in `dir` and nothing else: an error
    /// when that file is missing or is not one this build reads.
    pub fn from_packed(dir: &Path) -> Result<Self, ModelError> {
        Self::open_packed(&dir.join(Self::PACKED))
    }

    fn open_packed(path: &Path) -> Result<Self, ModelError> {
        Self::open_packed_on(path, Engine::Cpu(Precision::Bytes))
    }

    fn open_packed_on(path: &Path, engine: Engine) -> Result<Self, ModelError> {
        let weights = Packed::open(path)?;
        let vocab = weights.vocabulary().to_vec();
        if vocab.len() != VOCAB {
            return Err(ModelError::Shape);
        }
        Self::build_on(&weights, engine, vocab)
    }

    /// The model with its encoder's blocks on this machine's GPU, their
    /// weights in bytes and their inputs in floats; the rest stays on the
    /// CPU. It reads the packed file when `dir` has a good one, and the
    /// model's own archive otherwise.
    ///
    /// The GPU is used only once [`cutlass_ml_gpu::Gpu::check`] has held
    /// its shaders to the CPU's answers. A driver that aborts takes the
    /// process with it: where that can happen, open this in a process
    /// that may end.
    ///
    /// # Errors
    ///
    /// [`ModelError::Gpu`] when there is no GPU that runs the shaders or
    /// it fails the check, and the errors of [`Self::open`].
    pub fn on_gpu(dir: &Path) -> Result<Self, ModelError> {
        let nemo = dir.join(ARCHIVE);
        match Self::from_packed_on_gpu(dir) {
            Ok(model) => return Ok(model),
            Err(error) if !nemo.is_file() || error == ModelError::Gpu => {
                return Err(error);
            }
            Err(_) => {}
        }
        let (weights, vocab) = archive(&nemo)?;
        Self::build_on(&weights, Engine::Gpu(Box::new(checked_gpu()?)), vocab)
    }

    /// [`Self::on_gpu`] from the packed file alone, as
    /// [`Self::from_packed`] is for the CPU.
    ///
    /// # Errors
    ///
    /// [`ModelError::Gpu`] as for [`Self::on_gpu`], and the errors of
    /// [`Self::from_packed`].
    pub fn from_packed_on_gpu(dir: &Path) -> Result<Self, ModelError> {
        Self::open_packed_on(
            &dir.join(Self::PACKED),
            Engine::Gpu(Box::new(checked_gpu()?)),
        )
    }

    /// Where the encoder runs: "CPU", or the GPU's name and the graphics
    /// interface wgpu reaches it through.
    #[must_use]
    pub fn engine(&self) -> &str {
        match &self.encoder {
            Encoder::Cpu(_) => "CPU",
            Encoder::Gpu(encoder) => encoder.device_name(),
        }
    }

    fn build(
        weights: &dyn Tensors,
        precision: Precision,
        vocab: Vec<String>,
    ) -> Result<Self, ModelError> {
        Self::build_on(weights, Engine::Cpu(precision), vocab)
    }

    fn build_on(
        weights: &dyn Tensors,
        engine: Engine,
        vocab: Vec<String>,
    ) -> Result<Self, ModelError> {
        let encoder = match engine {
            Engine::Cpu(precision) => {
                Encoder::Cpu(Box::new(Conformer::load(weights, &NEMO, precision)?))
            }
            Engine::Gpu(device) => Encoder::Gpu(Box::new(GpuConformer::load(
                *device,
                weights,
                &NEMO,
                Precision::Bytes,
            )?)),
        };
        Ok(Self {
            window: weights.get("preprocessor.featurizer.window", &[WINDOW])?,
            filterbank: weights.get("preprocessor.featurizer.fb", &[1, MELS, BINS])?,
            encoder,
            embed: weights.get("decoder.prediction.embed.weight", &[CLASSES, PRED])?,
            layer0: load_gate(weights, 0)?,
            entered: (0..CLASSES).map(|_| OnceLock::new()).collect(),
            layer1: load_gate(weights, 1)?,
            predict: linear(weights, "joint.pred", PRED, PRED)?,
            encode: linear(weights, "joint.enc", PRED, HIDDEN)?,
            joint: linear(weights, "joint.joint_net.2", CLASSES, PRED)?,
            vocab,
        })
    }

    /// Recognizes `pcm` with the encoder replaced by `encoder`, which takes
    /// the log-mel frames (`frames` rows of 128) and returns the encoder's
    /// output (rows of 1024). `tools/ml-bench` uses it to hear what another
    /// engine's encoder does to the words.
    #[doc(hidden)]
    pub fn recognize_with_encoder(
        &self,
        pcm: &Pcm,
        encoder: &mut EncoderFn<'_>,
    ) -> Result<Vec<Utterance>, RecognizeError> {
        self.recognize_all(pcm, Some(encoder), &mut Stages::default(), &|| false)
    }

    /// Recognizes `pcm` and says where the time went. `tools/ml-bench` and
    /// the `stages` example use it to time a phone.
    #[doc(hidden)]
    pub fn recognize_timed(&self, pcm: &Pcm) -> Result<(Vec<Utterance>, Stages), RecognizeError> {
        let mut stages = Stages::default();
        let heard = self.recognize_all(pcm, None, &mut stages, &|| false)?;
        Ok((heard, stages))
    }

    fn recognize_all(
        &self,
        pcm: &Pcm,
        mut encoder: Option<&mut EncoderFn<'_>>,
        stages: &mut Stages,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<Utterance>, RecognizeError> {
        if pcm.sample_rate != features::SAMPLE_RATE {
            return Err(RecognizeError::SampleRate {
                expected: features::SAMPLE_RATE,
                actual: pcm.sample_rate,
            });
        }
        // Each 30 s piece is decoded on a thread of its own while the
        // next one is encoded: with the encoder on the GPU the CPU would
        // otherwise wait, and a long clip then costs about the encoder's
        // time alone. At most PENDING pieces wait to be decoded.
        let mut words = Vec::new();
        std::thread::scope(|scope| -> Result<(), RecognizeError> {
            let mut pending = std::collections::VecDeque::new();
            let mut offset = 0;
            while offset < pcm.samples.len() {
                if stop() {
                    return Err(RecognizeError::Stopped);
                }
                let end = (offset + CHUNK_SAMPLES).min(pcm.samples.len());
                let encoder: Option<&mut EncoderFn<'_>> = match &mut encoder {
                    Some(encoder) => Some(&mut **encoder),
                    None => None,
                };
                let samples = &pcm.samples[offset..end];
                if let Some(encoded) = self.encode_span(samples, encoder, stages)? {
                    if pending.len() == PENDING {
                        self.take_decoded(&mut pending, &mut words, stages)?;
                    }
                    let decoding = scope.spawn(move || self.decode_span(samples, &encoded));
                    pending.push_back((offset, decoding));
                }
                offset = end;
            }
            while !pending.is_empty() {
                self.take_decoded(&mut pending, &mut words, stages)?;
            }
            Ok(())
        })?;
        if words.is_empty() {
            Ok(Vec::new())
        } else {
            Ok(vec![Utterance { words }])
        }
    }

    /// Waits for the oldest piece's words and adds them, moved to where
    /// the piece starts in the clip.
    fn take_decoded(
        &self,
        pending: &mut std::collections::VecDeque<(usize, Decoding<'_>)>,
        words: &mut Vec<RecognizedWord>,
        stages: &mut Stages,
    ) -> Result<(), RecognizeError> {
        let Some((offset, decoding)) = pending.pop_front() else {
            return Ok(());
        };
        let (mut part, decoder, onsets) = decoding.join().map_err(|_| RecognizeError::Model)??;
        stages.decoder += decoder;
        stages.onsets += onsets;
        let shift = i64::try_from(offset / (features::SAMPLE_RATE as usize / 1_000))
            .map_err(|_| RecognizeError::WordTime)?;
        for word in &mut part {
            word.start_ms = word
                .start_ms
                .checked_add(shift)
                .ok_or(RecognizeError::WordTime)?;
            word.end_ms = word
                .end_ms
                .checked_add(shift)
                .ok_or(RecognizeError::WordTime)?;
        }
        words.append(&mut part);
        Ok(())
    }

    /// One piece's encoder output, or `None` when it is too short for a
    /// frame.
    fn encode_span(
        &self,
        samples: &[f32],
        encoder: Option<&mut EncoderFn<'_>>,
        stages: &mut Stages,
    ) -> Result<Option<Vec<f32>>, RecognizeError> {
        let started = Instant::now();
        let mel = features::nemo_mel(samples, &self.window, &self.filterbank, MELS)
            .map_err(|_| RecognizeError::Model)?;
        let frames = mel.len() / MELS;
        stages.mel += started.elapsed();
        if frames == 0 {
            return Ok(None);
        }
        let started = Instant::now();
        let encoded = match encoder {
            Some(encoder) => encoder(&mel, frames).ok_or(RecognizeError::Model)?,
            None => {
                self.encoder
                    .encode(&mel, frames)
                    .map_err(|_| RecognizeError::Model)?
                    .0
            }
        };
        stages.encoder += started.elapsed();
        Ok(Some(encoded))
    }

    /// One piece's words from its encoder output, and the time its search
    /// and its onsets took.
    fn decode_span(&self, samples: &[f32], encoded: &[f32]) -> Decoded {
        let started = Instant::now();
        let time = encoded.len() / HIDDEN;
        // The joint's view of every frame, in one product.
        let acoustic = self
            .encode
            .forward(encoded, time)
            .map_err(|_| RecognizeError::Model)?;
        let (mut predicted, mut state) = self.prime(BLANK).map_err(|_| RecognizeError::Model)?;
        let mut spans = Vec::new();
        // Greedy search: at each frame, classes until a blank (at most
        // MAX_SYMBOLS), the prediction moving on with each one heard. Most
        // frames are blank, and a blank leaves the prediction as it was,
        // so the joint looks at the next RUN frames in one product and the
        // search takes them up to the first class heard; past that the
        // prediction changes and those frames are looked at again.
        let mut frame = 0;
        let mut symbols = 0;
        while frame < time {
            let run = (time - frame).min(RUN);
            let rows = acoustic
                .get(frame * PRED..(frame + run) * PRED)
                .ok_or(RecognizeError::Model)?;
            let best = self.choose(rows, &predicted, run)?;
            let Some((ahead, token)) = best
                .iter()
                .enumerate()
                .find(|(_, token)| **token != BLANK)
                .map(|(ahead, token)| (ahead, *token))
            else {
                frame += run;
                symbols = 0;
                continue;
            };
            if ahead > 0 {
                frame += ahead;
                symbols = 0;
            }
            spans.push(Span {
                token,
                start: frame,
                end: frame,
            });
            (predicted, state) = self.step(token, state).map_err(|_| RecognizeError::Model)?;
            symbols += 1;
            if symbols == MAX_SYMBOLS {
                frame += 1;
                symbols = 0;
            }
        }
        let mut words = parakeet::pieces_to_words(&spans, &self.vocab, ENCODER_HOP_MS, true)
            .map_err(|_| RecognizeError::Search)?;
        let decoder = started.elapsed();
        let started = Instant::now();
        // RNN-T gives a word near its end; its start is where the sound is.
        crate::onset::pull_starts(&mut words, samples, features::SAMPLE_RATE);
        Ok((words, decoder, started.elapsed()))
    }

    fn prime(&self, token: usize) -> Result<(Vec<f32>, LstmState), ModelError> {
        let state = LstmState {
            h0: vec![0.0; PRED],
            c0: vec![0.0; PRED],
            h1: vec![0.0; PRED],
            c1: vec![0.0; PRED],
        };
        self.step(token, state)
    }

    /// The prediction network after `token`: the joint's view of its
    /// output, and its new memory. The view changes only when a token is
    /// heard, so it is made here once rather than at every frame.
    fn step(&self, token: usize, state: LstmState) -> Result<(Vec<f32>, LstmState), ModelError> {
        let entered = match self.entered.get(token) {
            Some(cell) => match cell.get() {
                Some(sums) => sums,
                None => {
                    let embedded = self
                        .embed
                        .get(token * PRED..(token + 1) * PRED)
                        .ok_or(ModelError::Shape)?;
                    let sums = ml(self.layer0.input.forward(embedded, 1))?;
                    // Another thread may have made the same row first.
                    let _ = cell.set(sums);
                    cell.get().ok_or(ModelError::Shape)?
                }
            },
            None => return Err(ModelError::Shape),
        };
        let (h0, c0) = gate_sums(&self.layer0.hidden, entered.clone(), &state.h0, &state.c0)?;
        let (h1, c1) = gate_step(&self.layer1, &h0, &state.h1, &state.c1)?;
        let predicted = ml(self.predict.forward(&h1, 1))?;
        Ok((predicted, LstmState { h0, c0, h1, c1 }))
    }

    /// The most likely class for each of `rows` frames' `acoustic` rows
    /// after the tokens whose prediction is `predicted`.
    fn choose(
        &self,
        acoustic: &[f32],
        predicted: &[f32],
        rows: usize,
    ) -> Result<Vec<usize>, RecognizeError> {
        if acoustic.len() != rows * PRED || predicted.len() != PRED {
            return Err(RecognizeError::Model);
        }
        let mut mixed = acoustic.to_vec();
        for row in mixed.chunks_mut(PRED) {
            for (mixed, predicted) in row.iter_mut().zip(predicted) {
                *mixed += predicted;
            }
        }
        relu(&mut mixed);
        let logits = self
            .joint
            .forward(&mixed, rows)
            .map_err(|_| RecognizeError::Model)?;
        if logits.len() != rows * CLASSES {
            return Err(RecognizeError::Model);
        }
        logits
            .chunks(CLASSES)
            .map(|row| {
                let mut best = 0;
                let mut score = f32::NEG_INFINITY;
                for (index, value) in row.iter().enumerate() {
                    if !value.is_finite() {
                        return Err(RecognizeError::Search);
                    }
                    if *value > score {
                        score = *value;
                        best = index;
                    }
                }
                Ok(best)
            })
            .collect()
    }
}

impl Recognizer for ParakeetUnified {
    fn sample_rate(&self) -> u32 {
        features::SAMPLE_RATE
    }

    fn recognize(&self, pcm: &Pcm) -> Result<Vec<Utterance>, RecognizeError> {
        self.recognize_until(pcm, &|| false)
    }

    fn recognize_until(
        &self,
        pcm: &Pcm,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<Utterance>, RecognizeError> {
        self.recognize_all(pcm, None, &mut Stages::default(), stop)
    }
}

/// One LSTM step: the new output and the new cell. The gates are stored
/// in the order enter, forget, update, leave.
fn gate_step(
    layer: &Gate,
    input: &[f32],
    hidden: &[f32],
    cell: &[f32],
) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
    gate_sums(
        &layer.hidden,
        ml(layer.input.forward(input, 1))?,
        hidden,
        cell,
    )
}

/// [`gate_step`] with the input's part of the gates' sums already made.
fn gate_sums(
    from_hidden: &Linear,
    mut sums: Vec<f32>,
    hidden: &[f32],
    cell: &[f32],
) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
    let from_hidden = ml(from_hidden.forward(hidden, 1))?;
    if sums.len() != from_hidden.len() {
        return Err(ModelError::Shape);
    }
    for (sum, value) in sums.iter_mut().zip(&from_hidden) {
        *sum += value;
    }
    let ([enter, forget, update, leave], []) = sums.as_chunks::<PRED>() else {
        return Err(ModelError::Shape);
    };
    if cell.len() != PRED {
        return Err(ModelError::Shape);
    }
    let mut next_cell = vec![0.0; PRED];
    let mut next_hidden = vec![0.0; PRED];
    for index in 0..PRED {
        let kept = sigmoid(forget[index]) * cell[index];
        let added = sigmoid(enter[index]) * update[index].tanh();
        next_cell[index] = kept + added;
        next_hidden[index] = sigmoid(leave[index]) * next_cell[index].tanh();
    }
    Ok((next_hidden, next_cell))
}

fn load_gate(weights: &dyn Tensors, layer: usize) -> Result<Gate, ModelError> {
    let prefix = "decoder.prediction.dec_rnn.lstm";
    let gates = 4 * PRED;
    let part = |side: &str| -> Result<Linear, ModelError> {
        let weight = weights.get(&format!("{prefix}.weight_{side}_l{layer}"), &[gates, PRED])?;
        let bias = weights.get(&format!("{prefix}.bias_{side}_l{layer}"), &[gates])?;
        ml(Linear::new(
            &weight,
            Some(bias),
            gates,
            PRED,
            Precision::Float,
        ))
    };
    Ok(Gate {
        input: part("ih")?,
        hidden: part("hh")?,
    })
}

/// A float layer with a bias, for the prediction network and the joint.
fn linear(
    weights: &dyn Tensors,
    name: &str,
    outputs: usize,
    inputs: usize,
) -> Result<Linear, ModelError> {
    let weight = weights.get(&format!("{name}.weight"), &[outputs, inputs])?;
    let bias = weights.get(&format!("{name}.bias"), &[outputs])?;
    ml(Linear::new(
        &weight,
        Some(bias),
        outputs,
        inputs,
        Precision::Float,
    ))
}

/// The archive's checkpoint, read in place, and its vocabulary.
fn archive(nemo: &Path) -> Result<(Checkpoint, Vec<String>), ModelError> {
    let yaml = read_text(nemo, &["./model_config.yaml", "model_config.yaml"])?;
    let vocab = vocabulary(&yaml)?;
    let (mut file, size) = find_member(nemo, &["./model_weights.ckpt", "model_weights.ckpt"])?;
    let base = file.stream_position().map_err(|_| ModelError::Weights)?;
    Ok((Checkpoint::open(file, base, size)?, vocab))
}

fn vocabulary(yaml: &str) -> Result<Vec<String>, ModelError> {
    let mut lines = yaml.lines();
    if lines.find(|line| *line == "  vocabulary:").is_none() {
        return Err(ModelError::Weights);
    }
    let mut vocab = Vec::with_capacity(VOCAB);
    for line in lines {
        let Some(item) = line.strip_prefix("  - ") else {
            break;
        };
        vocab.push(unquote(item));
    }
    if vocab.len() != VOCAB {
        return Err(ModelError::Shape);
    }
    Ok(vocab)
}

fn unquote(item: &str) -> String {
    item.strip_prefix('\'')
        .and_then(|rest| rest.strip_suffix('\''))
        .map(|inner| inner.replace("''", "'"))
        .unwrap_or_else(|| item.to_owned())
}

fn read_text(nemo: &Path, names: &[&str]) -> Result<String, ModelError> {
    let (mut source, size) = find_member(nemo, names)?;
    if size > 2 * 1024 * 1024 {
        return Err(ModelError::Weights);
    }
    let mut bytes = vec![0; usize::try_from(size).map_err(|_| ModelError::Weights)?];
    source
        .read_exact(&mut bytes)
        .map_err(|_| ModelError::Weights)?;
    String::from_utf8(bytes).map_err(|_| ModelError::Weights)
}

fn find_member(archive: &Path, names: &[&str]) -> Result<(File, u64), ModelError> {
    let mut file = File::open(archive).map_err(|_| ModelError::Weights)?;
    let mut header = [0; 512];
    loop {
        file.read_exact(&mut header)
            .map_err(|_| ModelError::Weights)?;
        if header.iter().all(|byte| *byte == 0) {
            return Err(ModelError::Weights);
        }
        let name = header_name(&header);
        let size = header_size(&header).ok_or(ModelError::Weights)?;
        if names.iter().any(|wanted| name == *wanted) {
            return Ok((file, size));
        }
        let padded = size.div_ceil(512) * 512;
        file.seek(SeekFrom::Current(
            i64::try_from(padded).map_err(|_| ModelError::Weights)?,
        ))
        .map_err(|_| ModelError::Weights)?;
    }
}

fn header_name(header: &[u8]) -> String {
    let bytes = &header[..100];
    let end = bytes.iter().position(|byte| *byte == 0).unwrap_or(100);
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn header_size(header: &[u8]) -> Option<u64> {
    let field = &header[124..136];
    let end = field
        .iter()
        .position(|byte| *byte == 0 || *byte == b' ')
        .unwrap_or(field.len());
    let text = std::str::from_utf8(&field[..end]).ok()?.trim();
    if text.is_empty() {
        Some(0)
    } else {
        u64::from_str_radix(text, 8).ok()
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use cutlass_model::{Draft, MaterialText, TimeRange};
    use cutlass_session::Session;

    use super::*;
    use crate::file::FileSource;
    use crate::job::Job;
    use crate::prepare::PcmSource;
    use crate::search::Span;

    #[test]
    fn a_missing_checkpoint_is_refused() {
        let error = ParakeetUnified::cpu(Path::new("no-such-unified"));
        assert!(matches!(error, Err(ModelError::Weights)));
    }

    /// Tensors that are all `value`, for any name and shape.
    struct Flat(f32);

    impl Tensors for Flat {
        fn get(&self, _: &str, shape: &[usize]) -> Result<Vec<f32>, ModelError> {
            Ok(vec![self.0; shape.iter().product()])
        }
    }

    /// The real model, or `None` (after the tagged-run check) when the
    /// weights are not on this machine.
    fn real(precision: Precision) -> Option<(ParakeetUnified, Pcm)> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        let model = root.join("parakeet-unified-en-0.6b");
        let wav = root.join("GOOGLE IS BACK! (Gemini 3.8 Flash).wav");
        if !model.join(ARCHIVE).is_file() || !wav.is_file() {
            crate::weights_missing("the unified weights or the Gemini sound");
            eprintln!("skipped: the weights or the sound are missing");
            return None;
        }
        let pcm = FileSource::new(&wav)
            .read(&TimeRange::new(0, 12_000_000))
            .unwrap();
        let pcm = crate::prepare::fit(pcm, features::SAMPLE_RATE).unwrap();
        Some((ParakeetUnified::open(&model, precision).unwrap(), pcm))
    }

    fn texts(heard: &[Utterance]) -> Vec<String> {
        heard
            .iter()
            .flat_map(|utterance| utterance.words.iter().map(|word| word.text.clone()))
            .collect()
    }

    #[test]
    fn an_lstm_step_follows_the_gate_equations() {
        // Zero weights and biases leave every gate's sum at zero: each
        // sigmoid is a half and the update is nothing.
        let layer = load_gate(&Flat(0.0), 0).unwrap();
        let (hidden, cell) = gate_step(
            &layer,
            &vec![3.0; PRED],
            &vec![-2.0; PRED],
            &vec![2.0; PRED],
        )
        .unwrap();
        let want_cell: f32 = 0.5 * 2.0;
        let want_hidden = 0.5 * want_cell.tanh();
        assert_eq!((hidden.len(), cell.len()), (PRED, PRED));
        assert!((cell[0] - want_cell).abs() < 1e-5);
        assert!((cell[PRED - 1] - want_cell).abs() < 1e-5);
        assert!((hidden[17] - want_hidden).abs() < 1e-5);
    }

    #[test]
    fn an_lstm_step_refuses_a_state_of_the_wrong_size() {
        let layer = load_gate(&Flat(0.0), 1).unwrap();
        let full = vec![0.0; PRED];
        assert!(matches!(
            gate_step(&layer, &full[1..], &full, &full),
            Err(ModelError::Shape)
        ));
        assert!(matches!(
            gate_step(&layer, &full, &full, &full[1..]),
            Err(ModelError::Shape)
        ));
    }

    #[test]
    fn the_packed_file_hears_exactly_what_the_archive_in_bytes_does() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        let nemo = root.join("parakeet-unified-en-0.6b").join(ARCHIVE);
        let Some((_, pcm)) = real(Precision::Bytes) else {
            return;
        };
        let dest = std::env::temp_dir().join(format!(
            "cutlass-unified-{}.safetensors",
            std::process::id()
        ));
        ParakeetUnified::pack_to(&nemo, &dest).unwrap();
        let size = std::fs::metadata(&dest).unwrap().len();
        let whole = std::fs::metadata(&nemo).unwrap().len();
        assert!(size * 10 < whole * 3, "{size} of {whole}");
        let packed = ParakeetUnified::open_packed(&dest).unwrap();
        std::fs::remove_file(&dest).unwrap();
        let (weights, vocab) = archive(&nemo).unwrap();
        let direct = ParakeetUnified::build(&weights, Precision::Bytes, vocab).unwrap();
        let spans = |model: &ParakeetUnified| -> Vec<(String, i64, i64)> {
            model
                .recognize(&pcm)
                .unwrap()
                .iter()
                .flat_map(|utterance| utterance.words.iter())
                .map(|word| (word.text.clone(), word.start_ms, word.end_ms))
                .collect()
        };
        let heard = spans(&packed);
        assert!(heard.len() > 20);
        assert_eq!(heard, spans(&direct));
    }

    #[test]
    fn a_folder_with_neither_file_or_a_bad_packed_file_is_refused() {
        let dir = std::env::temp_dir().join(format!("cutlass-unified-dir-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!ParakeetUnified::packed(&dir));
        assert!(ParakeetUnified::pack(&dir).is_err());
        assert!(!ParakeetUnified::packed(&dir));
        std::fs::write(dir.join(ParakeetUnified::PACKED), b"not weights").unwrap();
        assert!(ParakeetUnified::packed(&dir));
        assert!(ParakeetUnified::cpu(&dir).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn floats_and_bytes_hear_the_same_opening() {
        let Some((bytes, pcm)) = real(Precision::Bytes) else {
            return;
        };
        let want = ["Google", "is", "back.", "They", "just", "dropped", "Gemini"];
        let heard = texts(&bytes.recognize(&pcm).unwrap());
        drop(bytes);
        let (floats, pcm) = real(Precision::Float).unwrap();
        // Twelve seconds, about thirty words. Bytes may move a capital or
        // a full stop ("flash ... good. And" for "Flash ... good and"
        // here); the words themselves are the same.
        let plain = |words: &[String]| -> Vec<String> {
            words
                .iter()
                .map(|word| {
                    word.chars()
                        .filter(|letter| letter.is_alphanumeric())
                        .flat_map(char::to_lowercase)
                        .collect()
                })
                .collect()
        };
        let exact = texts(&floats.recognize(&pcm).unwrap());
        assert_eq!(plain(&exact), plain(&heard));
        assert!(heard.len() > 20);
        assert_eq!(exact[..want.len()], want);
        assert_eq!(heard[..want.len()], want);
    }

    #[test]
    fn the_gpu_encoder_hears_what_the_cpu_one_hears() {
        let Some((floats, pcm)) = real(Precision::Float) else {
            return;
        };
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/parakeet-unified-en-0.6b");
        let model = match ParakeetUnified::on_gpu(&dir) {
            Ok(model) => model,
            Err(ModelError::Gpu) if std::env::var_os("CUTLASS_REQUIRE_GPU").is_none() => {
                eprintln!("skipped: no GPU");
                return;
            }
            Err(error) => panic!("{error:?}"),
        };
        eprintln!("encoder on {}", model.engine());
        let mel = features::nemo_mel(&pcm.samples, &model.window, &model.filterbank, MELS).unwrap();
        let frames = mel.len() / MELS;
        let (want, time) = floats.encoder.encode(&mel, frames).unwrap();
        let started = Instant::now();
        let (got, got_time) = model.encoder.encode(&mel, frames).unwrap();
        eprintln!("gpu encode {:?} for {time} rows", started.elapsed());
        assert_eq!(got_time, time);
        // Against the float encoder: only the weights are rounded.
        let top = want.iter().fold(0.0f32, |top, value| top.max(value.abs()));
        let worst = got
            .iter()
            .zip(&want)
            .fold(0.0f32, |worst, (got, want)| worst.max((got - want).abs()));
        let mean = got
            .iter()
            .zip(&want)
            .map(|(got, want)| (got - want).abs())
            .sum::<f32>()
            / want.len() as f32;
        eprintln!("largest difference {worst} of {top}, mean {mean}");
        assert!(got.iter().all(|value| value.is_finite()));
        assert_eq!(
            texts(&model.recognize(&pcm).unwrap()),
            texts(&floats.recognize(&pcm).unwrap())
        );
    }

    #[test]
    fn a_replaced_encoder_is_asked_once_per_chunk_and_a_refusal_is_an_error() {
        let Some((model, pcm)) = real(Precision::Bytes) else {
            return;
        };
        let mut asked = 0;
        let heard = model.recognize_with_encoder(&pcm, &mut |mel, frames| {
            asked += 1;
            model.encoder.encode(mel, frames).ok().map(|out| out.0)
        });
        assert_eq!(asked, 1);
        assert_eq!(
            texts(&heard.unwrap()),
            texts(&model.recognize(&pcm).unwrap())
        );
        let refused = model.recognize_with_encoder(&pcm, &mut |_, _| None);
        assert_eq!(refused, Err(RecognizeError::Model));
        // Mel rows that are not whole are refused by the encoder itself.
        assert!(matches!(
            model.encoder.encode(&[0.0; MELS + 1], 1),
            Err(ModelError::Shape)
        ));
        assert!(matches!(
            model.encoder.encode(&[], 0),
            Err(ModelError::Shape)
        ));
    }

    #[test]
    fn hearing_stops_at_the_window_it_is_asked_to() {
        let Some((model, mut pcm)) = real(Precision::Bytes) else {
            return;
        };
        pcm.samples = pcm.samples.repeat(10);
        let windows = pcm.samples.len().div_ceil(CHUNK_SAMPLES);
        assert!(windows > 2, "{windows}");
        let asked = std::cell::Cell::new(0);
        let encoded = std::cell::Cell::new(0);
        let heard = model.recognize_all(
            &pcm,
            Some(&mut |_, frames| {
                encoded.set(encoded.get() + 1);
                Some(vec![0.0; frames.div_ceil(8) * HIDDEN])
            }),
            &mut Stages::default(),
            &|| {
                asked.set(asked.get() + 1);
                asked.get() > 1
            },
        );
        assert_eq!(heard, Err(RecognizeError::Stopped));
        assert_eq!(encoded.get(), 1, "of {windows} windows");
        assert_eq!(
            model.recognize_until(&pcm, &|| true),
            Err(RecognizeError::Stopped)
        );
    }

    #[test]
    fn the_wrong_sample_rate_is_refused_before_the_model_runs() {
        let Some((model, mut pcm)) = real(Precision::Bytes) else {
            return;
        };
        pcm.sample_rate = 44_100;
        assert_eq!(
            model.recognize(&pcm),
            Err(RecognizeError::SampleRate {
                expected: 16_000,
                actual: 44_100
            })
        );
    }

    #[test]
    fn quoted_pieces_keep_their_mark() {
        assert_eq!(unquote("','"), ",");
        assert_eq!(unquote("''''"), "'");
        assert_eq!(unquote("."), ".");
        assert_eq!(unquote("▁go"), "▁go");
    }

    #[test]
    fn a_lone_boundary_starts_the_next_word() {
        let vocab = vec!["▁go".to_owned(), "▁".to_owned(), "3".to_owned()];
        let spans = [
            Span {
                token: 0,
                start: 0,
                end: 0,
            },
            Span {
                token: 1,
                start: 1,
                end: 1,
            },
            Span {
                token: 2,
                start: 1,
                end: 1,
            },
        ];
        let split = parakeet::pieces_to_words(&spans, &vocab, 80, true).unwrap();
        assert_eq!(
            split
                .iter()
                .map(|word| word.text.as_str())
                .collect::<Vec<_>>(),
            ["go", "3"]
        );
        let glued = parakeet::pieces_to_words(&spans, &vocab, 80, false).unwrap();
        assert_eq!(glued.len(), 1);
        assert_eq!(glued[0].text, "go3");
    }

    #[test]
    fn the_gemini_opening_keeps_punctuation() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        let model = root.join("parakeet-unified-en-0.6b");
        let wav = root.join("GOOGLE IS BACK! (Gemini 3.8 Flash).wav");
        if !model.join(ARCHIVE).is_file() || !wav.is_file() {
            crate::weights_missing("the unified weights or the Gemini sound");
            eprintln!("skipped: the weights or the sound are missing");
            return;
        }
        let recognizer = ParakeetUnified::cpu(&model).unwrap();
        let mut draft = Draft::empty("D");
        let material_id = cutlass_model::MaterialId::new("caption");
        draft
            .materials
            .texts
            .push(MaterialText::new(material_id.clone()));
        let mut session = Session::open(draft);
        let job = Job::start(&session);
        let mut source = FileSource::new(&wav);
        job.recognize(
            &mut session,
            &material_id,
            &mut source,
            &TimeRange::new(0, 4_000_000),
            &recognizer,
        )
        .unwrap();
        let text = &session.draft().materials.texts[0];
        assert_eq!(
            text.words.text,
            [
                "Google", "is", "back.", "They", "just", "dropped", "Gemini."
            ]
        );
        // Starts are where each word is heard (from the loudness of the
        // file), not the later frame RNN-T gave it in:
        // [640, 1360, 1920, 2720, 2880, 3200, 3680]. "just" runs on from
        // "They" with no quiet between, so it keeps its given frame.
        assert_eq!(
            text.words.start_time,
            [120, 820, 1640, 2310, 2880, 3000, 3470]
        );
        // A full stop given in the pause after its word ends nothing:
        // "back." ends where "back" does, not 560 ms later in the pause.
        assert_eq!(
            text.words.end_time,
            [800, 1440, 2000, 2880, 2960, 3280, 4000]
        );
        assert_eq!(text.current_words.text, text.words.text);
        assert_eq!(text.current_words.start_time, text.words.start_time);
        assert_eq!(text.current_words.end_time, text.words.end_time);
        assert_eq!(text.content, "Google is back. They just dropped Gemini.");
        assert_eq!(text.base_content, text.content);
    }
}
