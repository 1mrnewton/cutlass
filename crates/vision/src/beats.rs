//! Auto beats: Beat This!'s small model on cutlass-ml, which hears where the
//! beats of a piece of music fall.
//!
//! The sound is read as a spectrogram: [`FRAMES_A_SECOND`] frames a
//! second, each 128 bands from 30 Hz to 11 kHz on the mel scale. A front
//! end of three blocks halves the bands each time, attending across the
//! bands and then across time. Six transformer layers follow, and a head
//! answers, for every frame, how sure it is that a beat falls there and
//! that the first beat of a bar does. About 2 million weights, in full
//! precision. Code and weights are MIT.
//!
//! The model reads 30 seconds at once. A longer sound is read in stretches
//! that overlap by a few frames, whose edges are dropped, because the
//! model was not taught at the edges of what it reads.
//!
//! A beat is a frame that is the surest within 70 ms each way and more
//! likely than not. A downbeat is found the same way, then moved onto the
//! beat nearest it.
//!
//! The model opens no file: it takes mono samples at [`BEATS_RATE`].

use std::path::Path;

use std::sync::Arc;

use cutlass_ml::MlError;
use cutlass_ml::graph::{Act, Backend, Binary, ConvSpec, Cpu, Post, Shape};
use cutlass_ml_gpu::{Gpu, GpuGraph};
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

use crate::VisionError;
use crate::device::Compute;
use crate::engine::{Half, Place, Source, model_error};

/// The weights, in the folder passed to [`BeatModel::load`]: the small
/// model's Lightning checkpoint as Beat This! publishes it.
pub const BEATS_WEIGHTS: &str = "small0.ckpt";

/// The sample rate the model hears at, in Hz. The sound is mono.
pub const BEATS_RATE: u32 = 22_050;

/// The answers the model gives for a second of sound.
pub const FRAMES_A_SECOND: usize = 50;

/// The shortest sound the model reads, in samples: one window.
pub const BEATS_MIN_SAMPLES: usize = WINDOW;

/// The longest sound the model reads, in samples: two hours.
pub const BEATS_MAX_SAMPLES: usize = BEATS_RATE as usize * 60 * 60 * 2;

/// The samples one spectrogram frame is worked out from.
const WINDOW: usize = 1024;
/// The samples from one frame to the next.
const HOP: usize = 441;
/// The bands of a frame, and the frequencies they span.
const BANDS: usize = 128;
const LOWEST_HZ: f64 = 30.0;
const HIGHEST_HZ: f64 = 11_000.0;
/// What a band's level is scaled by before its logarithm is taken.
const LOUDNESS: f32 = 1000.0;

/// The frames the model reads at once: 30 seconds.
const STRETCH: usize = 1500;
/// The frames dropped at each edge of what it read.
const BORDER: usize = 6;
/// What a frame no stretch answered for holds: surely no beat.
const SILENT: f32 = -1000.0;

/// The channels the stem makes, doubled by each front end block.
const STEM: usize = 32;
/// The front end's blocks.
const BLOCKS: usize = 3;
/// The transformer's width and layers.
const WIDTH: usize = 128;
const LAYERS: usize = 6;
/// The width of one attention head, everywhere in the model.
const HEAD: usize = 32;
/// The most attention scores worked out at once: 64 MB of them.
const MAX_SCORES: usize = 1 << 24;
/// The frames each way a beat must be the surest of.
const REACH: usize = 3;

/// A sequence map: `rows` rows of `places` places, `dim` values each, as
/// a `(1, rows, places, dim)` map.
fn seq(rows: usize, places: usize, dim: usize) -> Shape {
    Shape::new(1, rows, places, dim)
}

/// A batch norm's `(scale, shift)` per channel, PyTorch's epsilon.
fn norm(weights: &dyn Source, name: &str, count: usize) -> Result<(Vec<f32>, Vec<f32>), MlError> {
    let part = |what: &str| weights.get(&format!("{name}.{what}"), &[count]);
    let (gamma, beta) = (part("weight")?, part("bias")?);
    let (mean, var) = (part("running_mean")?, part("running_var")?);
    let mut scale = Vec::with_capacity(count);
    let mut shift = Vec::with_capacity(count);
    for i in 0..count {
        let at = |values: &[f32], or: f32| values.get(i).copied().unwrap_or(or);
        let s = at(gamma, 1.0) / (at(var, 1.0) + 1e-5).sqrt();
        scale.push(s);
        shift.push(at(beta, 0.0) - at(mean, 0.0) * s);
    }
    Ok((scale, shift))
}

/// A linear layer as a 1x1 convolution over a sequence map, `from` to
/// `to` wide, with a bias or not. `gain`, an
/// RMS norm's learned gain, multiplies each input as it is read, and
/// `rows` the first outputs: both are folded into the weights.
fn linear<B: Backend>(
    b: &mut B,
    weights: &dyn Source,
    name: &str,
    (from, to, bias): (usize, usize, bool),
    gain: Option<&[f32]>,
    rows: Option<(usize, f32)>,
    act: Act,
) -> Result<B::Conv, MlError> {
    let mut weight = weights
        .get(&format!("{name}.weight"), &[to, from])?
        .to_vec();
    let mut bias = if bias {
        Some(weights.get(&format!("{name}.bias"), &[to])?.to_vec())
    } else {
        None
    };
    if let Some(gain) = gain {
        // The RMS norm scales by the root of its width, then the gain.
        let root = (from as f32).sqrt();
        for row in weight.chunks_mut(from) {
            for (w, g) in row.iter_mut().zip(gain) {
                *w *= g * root;
            }
        }
    }
    if let Some((count, by)) = rows {
        weight.iter_mut().take(count * from).for_each(|w| *w *= by);
        if let Some(bias) = &mut bias {
            bias.iter_mut().take(count).for_each(|v| *v *= by);
        }
    }
    let spec = ConvSpec::square(from, to, 1, 1, 0);
    b.conv_weights(spec, &weight, bias.as_deref(), Post::act(act))
}

/// The rotary turn of every place in a row: how attention knows where a
/// place is. Each pair of a head's values is turned by an angle that grows
/// with the place, a different rate for each pair.
struct Turns<B: Backend> {
    cos: B::Tensor,
    sin: B::Tensor,
}

/// The rate each pair turns at, in single precision as the model was
/// taught.
fn rates() -> Vec<f32> {
    (0..HEAD / 2)
        .map(|pair| 1.0 / 10_000_f32.powf((2 * pair) as f32 / HEAD as f32))
        .collect()
}

impl<B: Backend> Turns<B> {
    fn new(b: &mut B, places: usize) -> Result<Self, MlError> {
        let rates = rates();
        let mut cos = Vec::with_capacity(places * HEAD / 2);
        let mut sin = Vec::with_capacity(places * HEAD / 2);
        for place in 0..places {
            for rate in &rates {
                let angle = place as f32 * rate;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        let shape = Shape::new(1, 1, places, HEAD / 2);
        Ok(Self {
            cos: b.tensor(&cos, shape)?,
            sin: b.tensor(&sin, shape)?,
        })
    }
}

/// Self-attention along a row, each head's answer scaled by a gate, added
/// to what it read.
struct Attention<B: Backend> {
    to_qkv: B::Conv,
    to_gates: B::Conv,
    to_out: B::Conv,
    dim: usize,
}

impl<B: Backend> Attention<B> {
    fn new(b: &mut B, weights: &dyn Source, name: &str, dim: usize) -> Result<Self, MlError> {
        let heads = dim / HEAD;
        let freqs = weights.get(&format!("{name}.rotary_embed.freqs"), &[HEAD / 2])?;
        // The model works its rates out itself; a checkpoint that turns
        // at others is not this model.
        if freqs
            .iter()
            .zip(rates())
            .any(|(have, want)| (have - want).abs() > 1e-6 * want)
        {
            return Err(MlError::File);
        }
        let gain = weights.get(&format!("{name}.norm.gamma"), &[dim])?.to_vec();
        // The scores' division by the root of a head's width moves into
        // the queries.
        let q = Some((dim, 1.0 / (HEAD as f32).sqrt()));
        let to_qkv = linear(
            b,
            weights,
            &format!("{name}.to_qkv"),
            (dim, 3 * dim, false),
            Some(&gain),
            q,
            Act::None,
        )?;
        let to_gates = linear(
            b,
            weights,
            &format!("{name}.to_gates"),
            (dim, heads, true),
            Some(&gain),
            None,
            Act::Sigmoid,
        )?;
        let to_out = linear(
            b,
            weights,
            &format!("{name}.to_out.0"),
            (dim, dim, false),
            None,
            None,
            Act::None,
        )?;
        Ok(Self {
            to_qkv,
            to_gates,
            to_out,
            dim,
        })
    }

    /// `x` (a sequence map) and what each place takes from the others in
    /// its row.
    fn forward(&self, b: &mut B, x: &B::Tensor, turns: &Turns<B>) -> Result<B::Tensor, MlError> {
        let s = b.shape(x);
        let (rows, places, dim) = (s.h, s.w, self.dim);
        let heads = dim / HEAD;
        let normed = b.l2_normalize(x, 1e-12)?;
        let qkv = b.conv(&self.to_qkv, &normed, None)?;
        let gates = b.conv(&self.to_gates, &normed, None)?;
        let by_head = Shape::new(rows, heads, places, HEAD);
        let part = |b: &mut B, index: usize| -> Result<B::Tensor, MlError> {
            let one = b.channels(&qkv, index * dim, dim)?;
            b.permute(
                &one,
                [rows, places, heads, HEAD, 1, 1],
                [0, 2, 1, 3, 4, 5],
                by_head,
            )
        };
        let q = part(b, 0)?;
        let k = part(b, 1)?;
        let v = part(b, 2)?;
        let q = b.rotary(&q, &turns.cos, &turns.sin)?;
        let k = b.rotary(&k, &turns.cos, &turns.sin)?;
        let scores = b.matmul(&q, &k, true)?;
        let scores = b.softmax(&scores)?;
        let mixed = b.matmul(&scores, &v, false)?;
        let gates = b.permute(
            &gates,
            [rows, places, heads, 1, 1, 1],
            [0, 2, 1, 3, 4, 5],
            Shape::new(rows, heads, places, 1),
        )?;
        let mixed = b.binary(Binary::Mul, &mixed, &gates)?;
        let out = b.permute(
            &mixed,
            [rows, heads, places, HEAD, 1, 1],
            [0, 2, 1, 3, 4, 5],
            seq(rows, places, dim),
        )?;
        b.conv(&self.to_out, &out, Some(x))
    }

    /// [`Self::forward`], a few rows at a time when all of them at once
    /// would hold more than [`MAX_SCORES`] scores: half a minute of frames
    /// attending to each other, for every band, is hundreds of megabytes.
    fn attend(&self, b: &mut B, x: &B::Tensor, turns: &Turns<B>) -> Result<B::Tensor, MlError> {
        let s = b.shape(x);
        let (rows, places) = (s.h, s.w);
        let a_row = (self.dim / HEAD) * places * places;
        let group = (MAX_SCORES / a_row.max(1)).max(1);
        if rows <= group {
            return self.forward(b, x, turns);
        }
        let mut parts = Vec::with_capacity(rows.div_ceil(group));
        let mut from = 0;
        while from < rows {
            let to = (from + group).min(rows);
            let rows = b.crop(x, from, 0, to - from, places)?;
            let done = self.forward(b, &rows, turns)?;
            // Rows follow each other in memory: joined end to end, they
            // are the map again.
            let len = b.shape(&done).len()?;
            parts.push(b.reshape(&done, Shape::new(1, 1, 1, len))?);
            from = to;
        }
        let parts: Vec<&B::Tensor> = parts.iter().collect();
        let joined = b.concat(&parts)?;
        b.reshape(&joined, s)
    }
}

/// An RMS norm, a GELU layer four times as wide and back, added to what
/// it read.
struct FeedForward<B: Backend> {
    inner: B::Conv,
    out: B::Conv,
}

impl<B: Backend> FeedForward<B> {
    fn new(b: &mut B, weights: &dyn Source, name: &str, dim: usize) -> Result<Self, MlError> {
        let gain = weights
            .get(&format!("{name}.net.0.gamma"), &[dim])?
            .to_vec();
        Ok(Self {
            inner: linear(
                b,
                weights,
                &format!("{name}.net.1"),
                (dim, 4 * dim, true),
                Some(&gain),
                None,
                Act::Gelu,
            )?,
            out: linear(
                b,
                weights,
                &format!("{name}.net.4"),
                (4 * dim, dim, true),
                None,
                None,
                Act::None,
            )?,
        })
    }

    fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        let normed = b.l2_normalize(x, 1e-12)?;
        let inner = b.conv(&self.inner, &normed, None)?;
        b.conv(&self.out, &inner, Some(x))
    }
}

/// A beat logit and a downbeat logit for every frame.
type Logits = (Vec<f32>, Vec<f32>);

/// A convolution over bands and frames that keeps the frames, its batch
/// norm folded in, then GELU.
fn band_conv<B: Backend>(
    b: &mut B,
    weights: &dyn Source,
    name: &str,
    norm_name: &str,
    (from, to): (usize, usize),
    bands: usize,
) -> Result<B::Conv, MlError> {
    let mut weight = weights
        .get(&format!("{name}.weight"), &[to, from, bands, 3])?
        .to_vec();
    let (scale, shift) = norm(weights, norm_name, to)?;
    let each = from * bands * 3;
    for (row, s) in weight.chunks_mut(each).zip(&scale) {
        row.iter_mut().for_each(|w| *w *= s);
    }
    let spec = ConvSpec {
        kernel: (bands, 3),
        stride: (bands, 1),
        pads: [0, 1, 0, 1],
        ..ConvSpec::square(from, to, 1, 1, 0)
    };
    b.conv_weights(spec, &weight, Some(&shift), Post::act(Act::Gelu))
}

/// Attention across the bands of each frame, then across the frames of
/// each band.
struct Partial<B: Backend> {
    attn_f: Attention<B>,
    ff_f: FeedForward<B>,
    attn_t: Attention<B>,
    ff_t: FeedForward<B>,
}

/// One front end block: attention, then half the bands at twice the
/// channels.
struct Block<B: Backend> {
    partial: Partial<B>,
    conv: B::Conv,
}

impl<B: Backend> Block<B> {
    fn new(b: &mut B, weights: &dyn Source, index: usize) -> Result<Self, MlError> {
        let dim = STEM << index;
        let name = format!("frontend.blocks.{index}");
        let p = format!("{name}.partial");
        Ok(Self {
            partial: Partial {
                attn_f: Attention::new(b, weights, &format!("{p}.attnF"), dim)?,
                ff_f: FeedForward::new(b, weights, &format!("{p}.ffF"), dim)?,
                attn_t: Attention::new(b, weights, &format!("{p}.attnT"), dim)?,
                ff_t: FeedForward::new(b, weights, &format!("{p}.ffT"), dim)?,
            },
            conv: band_conv(
                b,
                weights,
                &format!("{name}.conv2d"),
                &format!("{name}.norm"),
                (dim, 2 * dim),
                2,
            )?,
        })
    }

    /// `x` is `(1, bands, frames, channels)`.
    fn forward(&self, b: &mut B, x: &B::Tensor, frames: &Turns<B>) -> Result<B::Tensor, MlError> {
        let s = b.shape(x);
        let (f, t, c) = (s.h, s.w, s.c);
        let bands = Turns::new(b, f)?;
        let p = &self.partial;
        let x = b.permute(x, [f, t, c, 1, 1, 1], [1, 0, 2, 3, 4, 5], seq(t, f, c))?;
        let x = p.attn_f.attend(b, &x, &bands)?;
        let x = p.ff_f.forward(b, &x)?;
        let x = b.permute(&x, [t, f, c, 1, 1, 1], [1, 0, 2, 3, 4, 5], seq(f, t, c))?;
        let x = p.attn_t.attend(b, &x, frames)?;
        let x = p.ff_t.forward(b, &x)?;
        b.conv(&self.conv, &x, None)
    }
}

/// Beat This!'s small model, the stem's first batch norm aside: that one
/// is applied to the spectrogram before it is sent.
struct BeatThis<B: Backend> {
    stem: B::Conv,
    blocks: Vec<Block<B>>,
    linear: B::Conv,
    layers: Vec<(Attention<B>, FeedForward<B>)>,
    head: B::Conv,
}

impl<B: Backend> BeatThis<B> {
    fn new(b: &mut B, weights: &dyn Source) -> Result<Self, MlError> {
        // The bands left after the stem and the blocks: 128 / 4 / 2 / 2 / 2.
        let bands = (BANDS / 4) >> BLOCKS;
        let channels = STEM << BLOCKS;
        let stem = band_conv(
            b,
            weights,
            "frontend.stem.conv2d",
            "frontend.stem.bn2d",
            (1, STEM),
            4,
        )?;
        let blocks = (0..BLOCKS)
            .map(|index| Block::new(b, weights, index))
            .collect::<Result<_, _>>()?;
        let front = linear(
            b,
            weights,
            "frontend.linear",
            (channels * bands, WIDTH, true),
            None,
            None,
            Act::None,
        )?;
        let mut layers = Vec::with_capacity(LAYERS);
        for index in 0..LAYERS {
            let at = format!("transformer_blocks.layers.{index}");
            layers.push((
                Attention::new(b, weights, &format!("{at}.0"), WIDTH)?,
                FeedForward::new(b, weights, &format!("{at}.1"), WIDTH)?,
            ));
        }
        let gain = weights
            .get("transformer_blocks.norm.gamma", &[WIDTH])?
            .to_vec();
        let head = linear(
            b,
            weights,
            "task_heads.beat_downbeat_lin",
            (WIDTH, 2, true),
            Some(&gain),
            None,
            Act::None,
        )?;
        Ok(Self {
            stem,
            blocks,
            linear: front,
            layers,
            head,
        })
    }

    /// `bands` is the spectrogram after the first batch norm, band by band,
    /// `frames` to a band. The answer is a pair a frame: how sure of a
    /// beat that is not a downbeat, and of a downbeat.
    fn forward(&self, b: &mut B, bands: &[f32], frames: usize) -> Result<Vec<f32>, MlError> {
        let over_frames = Turns::new(b, frames)?;
        let x = b.tensor(bands, Shape::new(1, BANDS, frames, 1))?;
        let mut x = b.conv(&self.stem, &x, None)?;
        for block in &self.blocks {
            x = block.forward(b, &x, &over_frames)?;
        }
        let s = b.shape(&x);
        // Each frame's channels, each with its bands: PyTorch's order.
        let x = b.permute(
            &x,
            [s.h, s.w, s.c, 1, 1, 1],
            [1, 2, 0, 3, 4, 5],
            seq(1, frames, s.c * s.h),
        )?;
        let mut x = b.conv(&self.linear, &x, None)?;
        for (attn, ff) in &self.layers {
            x = attn.attend(b, &x, &over_frames)?;
            x = ff.forward(b, &x)?;
        }
        let x = b.l2_normalize(&x, 1e-12)?;
        let out = b.conv(&self.head, &x, None)?;
        b.read(&out)
    }
}

/// Where the beats of a sound fall, in microseconds from its start, in
/// order. Every downbeat, the first beat of a bar, is one of the beats.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Beats {
    pub beats: Vec<i64>,
    pub downbeats: Vec<i64>,
}

/// The model built for one processor.
enum Net {
    Cpu(BeatThis<Cpu>),
    Gpu {
        gpu: Arc<Gpu>,
        net: BeatThis<GpuGraph>,
    },
}

/// The beat model, loaded on one processor.
pub struct BeatModel {
    net: Net,
    /// The stem's first batch norm: a scale and a shift for each band.
    bands: (Vec<f32>, Vec<f32>),
}

impl BeatModel {
    /// Loads [`BEATS_WEIGHTS`] from the folder `weights`.
    pub fn load(weights: &Path, compute: Compute) -> Result<Self, VisionError> {
        let path = weights.join(BEATS_WEIGHTS);
        let refused = |message: String| VisionError::Weights {
            path: path.clone(),
            message,
        };
        if !path.is_file() {
            return Err(refused("missing".into()));
        }
        let file = crate::engine::read_weights(&path, "state_dict.model")
            .map_err(|error| refused(error.to_string()))?;
        Self::from(&file, compute).map_err(|error| match error {
            VisionError::Model { message } => refused(message),
            other => other,
        })
    }

    /// The model from weights by name, built for `compute`, in full
    /// precision.
    pub(crate) fn from(weights: &dyn Source, compute: Compute) -> Result<Self, VisionError> {
        let bands = norm(weights, "frontend.stem.bn1d", BANDS).map_err(model_error)?;
        let net = match Place::of(compute, Half::NONE)? {
            Place::Cpu => Net::Cpu(BeatThis::new(&mut Cpu, weights).map_err(model_error)?),
            Place::Gpu { gpu, .. } => {
                let mut b = GpuGraph::new(Arc::clone(&gpu));
                let net = BeatThis::new(&mut b, weights).map_err(model_error)?;
                Net::Gpu { gpu, net }
            }
        };
        Ok(Self { net, bands })
    }

    /// The beats of `samples`: mono, at [`BEATS_RATE`], from
    /// [`BEATS_MIN_SAMPLES`] to [`BEATS_MAX_SAMPLES`] of them.
    ///
    /// `keep_going` hears how far along the model is, from 0 to 1, before
    /// each stretch it reads. When it answers `false` the model stops, and
    /// the answer is `None`.
    pub fn find(
        &self,
        samples: &[f32],
        keep_going: &mut dyn FnMut(f32) -> bool,
    ) -> Result<Option<Beats>, VisionError> {
        let spect = spectrogram(samples)?;
        let Some((beat, downbeat)) = self.answers(&spect, keep_going)? else {
            return Ok(None);
        };
        Ok(Some(beats_of(&beat, &downbeat)))
    }

    /// The model's answers for a stretch of `length` frames of `padded`
    /// (frame after frame).
    fn read(&self, padded: &[f32], length: usize) -> Result<Vec<f32>, MlError> {
        // Band by band, through the first batch norm, silence included.
        let (scale, shift) = &self.bands;
        let mut bands = vec![0.0_f32; length * BANDS];
        for (frame, values) in padded.chunks(BANDS).enumerate() {
            for (band, value) in values.iter().enumerate() {
                if let (Some(to), Some(s), Some(t)) = (
                    bands.get_mut(band * length + frame),
                    scale.get(band),
                    shift.get(band),
                ) {
                    *to = value * s + t;
                }
            }
        }
        match &self.net {
            Net::Cpu(net) => net.forward(&mut Cpu, &bands, length),
            Net::Gpu { gpu, net } => {
                net.forward(&mut GpuGraph::new(Arc::clone(gpu)), &bands, length)
            }
        }
    }

    /// For every frame of `spect`, how sure the model is of a beat and of
    /// a downbeat, as logits: above zero is more likely than not.
    fn answers(
        &self,
        spect: &[f32],
        keep_going: &mut dyn FnMut(f32) -> bool,
    ) -> Result<Option<Logits>, VisionError> {
        let frames = spect.len() / BANDS;
        let stretches = stretches(frames);
        let mut read = Vec::with_capacity(stretches.len());
        for (index, stretch) in stretches.iter().enumerate() {
            if !keep_going(index as f32 / stretches.len() as f32) {
                return Ok(None);
            }
            let length = stretch.frames();
            let mut padded = vec![0.0_f32; length * BANDS];
            padded[stretch.left * BANDS..(stretch.left + stretch.to - stretch.from) * BANDS]
                .copy_from_slice(&spect[stretch.from * BANDS..stretch.to * BANDS]);
            let answer = self.read(&padded, length).map_err(model_error)?;
            if answer.len() != length * 2 {
                return Err(VisionError::Model {
                    message: format!("{} answers for a stretch of {length} frames", answer.len()),
                });
            }
            read.push(answer);
        }

        let mut beat = vec![SILENT; frames];
        let mut downbeat = vec![SILENT; frames];
        // Last first, so where two stretches overlap the earlier one's
        // answers stay.
        for (stretch, answer) in stretches.iter().zip(&read).rev() {
            let pairs = answer.as_chunks::<2>().0;
            let kept = &pairs[BORDER..pairs.len() - BORDER];
            for (offset, [other, down]) in kept.iter().enumerate() {
                let Some(frame) = stretch.first_answer().checked_add(offset) else {
                    break;
                };
                if frame >= frames {
                    break;
                }
                // The head's first answer is every beat that is not a
                // downbeat, so a beat is either.
                beat[frame] = other + down;
                downbeat[frame] = *down;
            }
        }
        Ok(Some((beat, downbeat)))
    }
}

/// One stretch of a spectrogram the model reads at once: frames `from` to
/// `to`, with `left` and `right` frames of silence added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stretch {
    from: usize,
    to: usize,
    left: usize,
    right: usize,
}

impl Stretch {
    fn frames(&self) -> usize {
        self.left + (self.to - self.from) + self.right
    }

    /// The frame of the sound the first kept answer is for.
    fn first_answer(&self) -> usize {
        self.from + BORDER - self.left
    }
}

/// How a spectrogram of `frames` frames is read: in stretches of
/// [`STRETCH`] frames, each [`BORDER`] frames into the one before, so
/// every frame has an answer away from an edge. The first and the last
/// have silence where the sound has no frames. The last stretch is moved
/// back to end with the sound instead of being short.
fn stretches(frames: usize) -> Vec<Stretch> {
    let step = STRETCH - 2 * BORDER;
    // Where each stretch starts, counted from `BORDER` frames before the
    // sound.
    let mut starts: Vec<usize> = (0..frames).step_by(step).collect();
    if frames > step
        && let Some(last) = starts.last_mut()
    {
        *last = frames + 2 * BORDER - STRETCH;
    }
    starts
        .into_iter()
        .map(|start| {
            let end = start + STRETCH;
            let from = start.saturating_sub(BORDER);
            let to = (end - BORDER).min(frames);
            Stretch {
                from,
                to,
                left: BORDER.saturating_sub(start),
                right: (end - BORDER).saturating_sub(frames).min(BORDER),
            }
        })
        .collect()
}

/// The frames where `logits` peak: the highest within [`REACH`] frames
/// each way and above zero. Peaks on neighbouring frames are one peak,
/// between them.
fn peaks(logits: &[f32]) -> Vec<f64> {
    let mut found = Vec::new();
    // The peak being gathered, and how many frames are in it.
    let mut gathered: Option<(f64, f64)> = None;
    for (frame, logit) in logits.iter().enumerate() {
        let from = frame.saturating_sub(REACH);
        let to = (frame + REACH + 1).min(logits.len());
        let highest = logits[from..to].iter().copied().fold(f32::MIN, f32::max);
        if *logit <= 0.0 || *logit != highest {
            continue;
        }
        let frame = frame as f64;
        gathered = Some(match gathered {
            Some((at, count)) if frame - at <= 1.0 => {
                let count = count + 1.0;
                (at + (frame - at) / count, count)
            }
            Some((at, _)) => {
                found.push(at);
                (frame, 1.0)
            }
            None => (frame, 1.0),
        });
    }
    if let Some((at, _)) = gathered {
        found.push(at);
    }
    found
}

/// The beats and downbeats in the model's answers, each downbeat moved
/// onto the beat nearest it.
fn beats_of(beat: &[f32], downbeat: &[f32]) -> Beats {
    let micros = |frame: f64| (frame * (1_000_000.0 / FRAMES_A_SECOND as f64)).round() as i64;
    let beats: Vec<i64> = peaks(beat).into_iter().map(micros).collect();
    let mut downbeats: Vec<i64> = peaks(downbeat)
        .into_iter()
        .map(micros)
        .map(|down| {
            beats
                .iter()
                .copied()
                .min_by_key(|beat| (beat - down).abs())
                .unwrap_or(down)
        })
        .collect();
    downbeats.sort_unstable();
    downbeats.dedup();
    Beats { beats, downbeats }
}

/// Slaney's mel scale: even steps up to 1 kHz, then steps that grow with
/// the frequency.
fn mel_of(hz: f64) -> f64 {
    const STEP: f64 = 200.0 / 3.0;
    if hz < 1000.0 {
        hz / STEP
    } else {
        1000.0 / STEP + (hz / 1000.0).ln() / (6.4_f64.ln() / 27.0)
    }
}

fn hz_of(mel: f64) -> f64 {
    const STEP: f64 = 200.0 / 3.0;
    let knee = 1000.0 / STEP;
    if mel < knee {
        mel * STEP
    } else {
        1000.0 * ((mel - knee) * (6.4_f64.ln() / 27.0)).exp()
    }
}

/// One band of the spectrogram: the first frequency bin it hears, and how
/// much of that bin and each one after it.
struct Band {
    first: usize,
    weights: Vec<f32>,
}

/// The [`BANDS`] bands: triangles evenly spaced on the mel scale from
/// [`LOWEST_HZ`] to [`HIGHEST_HZ`], each rising from the band before's
/// centre and falling to the next one's.
fn bands() -> Vec<Band> {
    let bins = WINDOW / 2 + 1;
    let bin_hz = |bin: usize| f64::from(BEATS_RATE / 2) * bin as f64 / (bins - 1) as f64;
    let (low, high) = (mel_of(LOWEST_HZ), mel_of(HIGHEST_HZ));
    let edge = |index: usize| hz_of(low + (high - low) * index as f64 / (BANDS + 1) as f64);
    (0..BANDS)
        .map(|band| {
            let (left, centre, right) = (edge(band), edge(band + 1), edge(band + 2));
            let weight = |bin: usize| {
                let hz = bin_hz(bin);
                ((hz - left) / (centre - left))
                    .min((right - hz) / (right - centre))
                    .max(0.0)
            };
            let first = (0..bins).find(|bin| weight(*bin) > 0.0).unwrap_or(bins);
            let weights = (first..bins)
                .map(weight)
                .take_while(|weight| *weight > 0.0)
                .map(|weight| weight as f32)
                .collect();
            Band { first, weights }
        })
        .collect()
}

/// The spectrogram of `samples` as the model reads it: a frame every
/// [`HOP`] samples, the first centred on the first sample, each
/// [`BANDS`] values, frame after frame. A frame is the level of each band
/// in a [`WINDOW`] of samples around its centre, `ln(1 + 1000 * level)`.
/// Past either end the sound is taken to run back the way it came.
pub(crate) fn spectrogram(samples: &[f32]) -> Result<Vec<f32>, VisionError> {
    let count = samples.len();
    if !(BEATS_MIN_SAMPLES..=BEATS_MAX_SAMPLES).contains(&count)
        || samples.iter().any(|sample| !sample.is_finite())
    {
        return Err(VisionError::Sound { samples: count });
    }
    let fft = FftPlanner::<f32>::new().plan_fft_forward(WINDOW);
    let window: Vec<f32> = (0..WINDOW)
        .map(|index| {
            let turn = std::f64::consts::TAU * index as f64 / WINDOW as f64;
            (0.5 - 0.5 * turn.cos()) as f32
        })
        .collect();
    let bands = bands();
    let scale = 1.0 / (WINDOW as f32).sqrt();
    let frames = count / HOP + 1;
    let mut spect = Vec::with_capacity(frames * BANDS);
    let mut buffer = vec![Complex::new(0.0_f32, 0.0); WINDOW];
    let mut scratch = vec![Complex::new(0.0_f32, 0.0); fft.get_inplace_scratch_len()];
    let mut levels = vec![0.0_f32; WINDOW / 2 + 1];
    for frame in 0..frames {
        let centre = frame * HOP;
        for (index, (slot, weight)) in buffer.iter_mut().zip(&window).enumerate() {
            // The sample `index - WINDOW / 2` from the centre, mirrored at
            // the ends of the sound.
            let at = centre + index;
            let at = if at < WINDOW / 2 {
                WINDOW / 2 - at
            } else if at - WINDOW / 2 >= count {
                2 * (count - 1) - (at - WINDOW / 2)
            } else {
                at - WINDOW / 2
            };
            *slot = Complex::new(samples[at] * weight, 0.0);
        }
        fft.process_with_scratch(&mut buffer, &mut scratch);
        for (level, bin) in levels.iter_mut().zip(&buffer) {
            *level = bin.norm() * scale;
        }
        for band in &bands {
            let level: f32 = band
                .weights
                .iter()
                .zip(&levels[band.first..])
                .map(|(weight, level)| weight * level)
                .sum();
            spect.push((LOUDNESS * level).ln_1p());
        }
    }
    Ok(spect)
}

#[cfg(test)]
mod tests;
