//! Whisper's text decoder on `cutlass-ml`: token embeddings plus learned
//! positions, four blocks of causal self-attention, attention over the
//! encoding and feed-forward, a last norm, and logits against the token
//! embeddings themselves.
//!
//! The self-attention keeps its keys and values as it goes ([`Cache`]);
//! the keys and values of the encoding are made once a window
//! ([`Heard`]).

use cutlass_ml::{Linear, Precision};

use super::encoder::FRAMES;
use super::layers::{
    FEW_ROWS, FeedForward, HEADS, HeadMemory, Norm, WIDTH, add, attend_all, attend_few, linear,
    shape,
};
use super::tokens::VOCABULARY;
use super::weights::{SafeFile, half};
use crate::ModelError;
use crate::conformer::Tensors;

/// Blocks in the turbo decoder.
pub(crate) const BLOCKS: usize = 4;
/// The most tokens the decoder takes in a window.
pub(crate) const CONTEXT: usize = 448;

struct Projections {
    norm: Norm,
    query: Linear,
    key: Linear,
    value: Linear,
    out: Linear,
}

impl Projections {
    fn load(weights: &SafeFile, name: &str, precision: Precision) -> Result<Self, ModelError> {
        Ok(Self {
            norm: Norm::load(weights, &format!("{name}_layer_norm"))?,
            query: linear(
                weights,
                &format!("{name}.q_proj"),
                WIDTH,
                WIDTH,
                true,
                precision,
            )?,
            key: linear(
                weights,
                &format!("{name}.k_proj"),
                WIDTH,
                WIDTH,
                false,
                precision,
            )?,
            value: linear(
                weights,
                &format!("{name}.v_proj"),
                WIDTH,
                WIDTH,
                true,
                precision,
            )?,
            out: linear(
                weights,
                &format!("{name}.out_proj"),
                WIDTH,
                WIDTH,
                true,
                precision,
            )?,
        })
    }
}

struct Block {
    own: Projections,
    heard: Projections,
    feed_forward: FeedForward,
}

pub(crate) struct Decoder {
    /// `VOCABULARY` rows of [`WIDTH`], in 16 bits as the file keeps them:
    /// half the memory of floats, and the same values.
    embeddings: Vec<u16>,
    positions: Vec<f32>,
    blocks: Vec<Block>,
    norm: Norm,
    /// The embeddings again, as a layer: a row's logit for each token.
    logits: Linear,
}

/// Each block's keys and values of one window's encoding, by head.
pub(crate) struct Heard {
    blocks: Vec<Vec<HeadMemory>>,
}

/// Each block's keys and values of the tokens so far.
#[derive(Default)]
pub(crate) struct Cache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    /// Tokens taken in.
    length: usize,
}

impl Cache {
    pub(crate) fn len(&self) -> usize {
        self.length
    }
}

/// What a pass over some tokens gives.
pub(crate) struct Pass {
    /// The last norm's output for each token: rows of [`WIDTH`].
    pub(crate) hidden: Vec<f32>,
    /// For each `(block, head)` asked for, the scores against the encoding
    /// before the softmax: a row of [`FRAMES`] per token.
    pub(crate) scores: Vec<Vec<f32>>,
}

impl Decoder {
    pub(crate) fn load(weights: &SafeFile, precision: Precision) -> Result<Self, ModelError> {
        let name = "model.decoder.embed_tokens.weight";
        let embeddings = weights.halves(name, &[VOCABULARY, WIDTH])?;
        let logits = match precision {
            Precision::Bytes => shape(Linear::from_quantized(
                &weights.bytes(name, VOCABULARY, WIDTH)?,
                None,
            ))?,
            Precision::Float => {
                let floats: Vec<f32> = embeddings.iter().map(|bits| half(*bits)).collect();
                shape(Linear::new(&floats, None, VOCABULARY, WIDTH, precision))?
            }
        };
        let blocks = (0..BLOCKS)
            .map(|at| {
                let name = format!("model.decoder.layers.{at}");
                Ok(Block {
                    own: Projections::load(weights, &format!("{name}.self_attn"), precision)?,
                    heard: Projections::load(weights, &format!("{name}.encoder_attn"), precision)?,
                    feed_forward: FeedForward::load(weights, &name, precision)?,
                })
            })
            .collect::<Result<_, ModelError>>()?;
        Ok(Self {
            embeddings,
            positions: weights.get("model.decoder.embed_positions.weight", &[CONTEXT, WIDTH])?,
            blocks,
            norm: Norm::load(weights, "model.decoder.layer_norm")?,
            logits,
        })
    }

    /// The keys and values of `encoded`, [`FRAMES`] rows of [`WIDTH`].
    pub(crate) fn hear(&self, encoded: &[f32]) -> Result<Heard, ModelError> {
        let blocks = self
            .blocks
            .iter()
            .map(|block| {
                let keys = shape(block.heard.key.forward(encoded, FRAMES))?;
                let values = shape(block.heard.value.forward(encoded, FRAMES))?;
                Ok((0..HEADS)
                    .map(|head| HeadMemory::pack(&keys, &values, FRAMES, head))
                    .collect())
            })
            .collect::<Result<_, ModelError>>()?;
        Ok(Heard { blocks })
    }

    /// Takes `tokens` in after those in `cache`, keeping `scores` of the
    /// `(block, head)` pairs asked for.
    pub(crate) fn pass(
        &self,
        tokens: &[u32],
        cache: &mut Cache,
        heard: &Heard,
        scores: &[(usize, usize)],
    ) -> Result<Pass, ModelError> {
        let rows = tokens.len();
        let first = cache.length;
        if first + rows > CONTEXT {
            return Err(ModelError::Shape);
        }
        let mut hidden = Vec::with_capacity(rows * WIDTH);
        for (at, token) in tokens.iter().enumerate() {
            let embedding = self
                .embeddings
                .get(*token as usize * WIDTH..(*token as usize + 1) * WIDTH)
                .ok_or(ModelError::Shape)?;
            let position = self
                .positions
                .get((first + at) * WIDTH..(first + at + 1) * WIDTH)
                .ok_or(ModelError::Shape)?;
            hidden.extend(embedding.iter().zip(position).map(|(e, p)| half(*e) + p));
        }
        cache.keys.resize_with(BLOCKS, Vec::new);
        cache.values.resize_with(BLOCKS, Vec::new);
        let mut kept = vec![Vec::new(); scores.len()];
        for (index, block) in self.blocks.iter().enumerate() {
            // Its own tokens, up to each one.
            let own = &block.own;
            let normed = own.norm.forward(&hidden)?;
            let query = shape(own.query.forward(&normed, rows))?;
            let (keys, values) = cache
                .keys
                .get_mut(index)
                .zip(cache.values.get_mut(index))
                .ok_or(ModelError::Shape)?;
            keys.extend(shape(own.key.forward(&normed, rows))?);
            values.extend(shape(own.value.forward(&normed, rows))?);
            let seen = first + rows;
            let merged = if rows <= FEW_ROWS {
                attend_few(&query, rows, keys, values, seen, Some(first), false).1
            } else {
                let memory: Vec<HeadMemory> = (0..HEADS)
                    .map(|head| HeadMemory::pack(keys, values, seen, head))
                    .collect();
                attend_all(&query, rows, &memory, Some(first), false)?.1
            };
            add(&mut hidden, &shape(own.out.forward(&merged, rows))?);

            // The encoding.
            let heard_here = &block.heard;
            let normed = heard_here.norm.forward(&hidden)?;
            let query = shape(heard_here.query.forward(&normed, rows))?;
            let keep = scores.iter().any(|(at, _)| *at == index);
            let memory = heard.blocks.get(index).ok_or(ModelError::Shape)?;
            let (raw, merged) = attend_all(&query, rows, memory, None, keep)?;
            for (out, (at, head)) in kept.iter_mut().zip(scores) {
                if *at == index {
                    *out = raw.get(*head).cloned().ok_or(ModelError::Shape)?;
                }
            }
            add(&mut hidden, &shape(heard_here.out.forward(&merged, rows))?);

            block.feed_forward.add(&mut hidden, rows)?;
        }
        cache.length += rows;
        Ok(Pass {
            hidden: self.norm.forward(&hidden)?,
            scores: kept,
        })
    }

    /// The logits of one row of a pass's `hidden`.
    pub(crate) fn logits(&self, row: &[f32]) -> Result<Vec<f32>, ModelError> {
        shape(self.logits.forward(row, 1))
    }
}
