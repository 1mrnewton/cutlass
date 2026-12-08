//! The phoneme-level language model in front of Kokoro's duration and
//! pitch predictor: ALBERT (one layer of weights used twelve times), with
//! Hugging Face's `AlbertModel` defaults for what Kokoro's config leaves
//! out (embeddings of 128, `gelu_new`, layer norm epsilon 1e-12).

use cutlass_ml::weights::Weights;
use cutlass_ml::{Linear, Matrix, MlError, product};
use rayon::prelude::*;

use super::ops::{Seq, linear};

const EMBED: usize = 128;
const HIDDEN: usize = 768;
const HEADS: usize = 12;
const HEAD: usize = HIDDEN / HEADS;
const INNER: usize = 2048;
const LAYERS: usize = 12;
const POSITIONS: usize = 512;
const EPS: f32 = 1e-12;

struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    fn load(weights: &Weights, name: &str, width: usize) -> Result<Self, MlError> {
        Ok(Self {
            weight: weights.get(&format!("{name}.weight"), &[width])?.to_vec(),
            bias: weights.get(&format!("{name}.bias"), &[width])?.to_vec(),
        })
    }

    fn forward(&self, x: &[f32]) -> Result<Vec<f32>, MlError> {
        cutlass_ml::layer_norm(x, &self.weight, &self.bias, EPS)
    }
}

/// ALBERT's encoder, for one sequence without padding.
pub struct Albert {
    words: Vec<f32>,
    positions: Vec<f32>,
    /// Token type 0's embedding, added to every step.
    kind: Vec<f32>,
    embed_norm: Norm,
    mapping: Linear,
    query: Linear,
    key: Linear,
    value: Linear,
    dense: Linear,
    attention_norm: Norm,
    ffn: Linear,
    ffn_out: Linear,
    out_norm: Norm,
}

impl Albert {
    /// From Kokoro's `bert` weights (without their `module.` prefix), for
    /// a vocabulary of `tokens`.
    ///
    /// # Errors
    ///
    /// [`MlError::File`] when a weight is missing or the wrong shape.
    pub fn load(weights: &Weights, tokens: usize) -> Result<Self, MlError> {
        let layer = "encoder.albert_layer_groups.0.albert_layers.0";
        let at = |name: &str| format!("{layer}.{name}");
        Ok(Self {
            words: weights
                .get("embeddings.word_embeddings.weight", &[tokens, EMBED])?
                .to_vec(),
            positions: weights
                .get("embeddings.position_embeddings.weight", &[POSITIONS, EMBED])?
                .to_vec(),
            kind: weights.get("embeddings.token_type_embeddings.weight", &[2, EMBED])?[..EMBED]
                .to_vec(),
            embed_norm: Norm::load(weights, "embeddings.LayerNorm", EMBED)?,
            mapping: linear(
                weights,
                "encoder.embedding_hidden_mapping_in",
                HIDDEN,
                EMBED,
            )?,
            query: linear(weights, &at("attention.query"), HIDDEN, HIDDEN)?,
            key: linear(weights, &at("attention.key"), HIDDEN, HIDDEN)?,
            value: linear(weights, &at("attention.value"), HIDDEN, HIDDEN)?,
            dense: linear(weights, &at("attention.dense"), HIDDEN, HIDDEN)?,
            attention_norm: Norm::load(weights, &at("attention.LayerNorm"), HIDDEN)?,
            ffn: linear(weights, &at("ffn"), INNER, HIDDEN)?,
            ffn_out: linear(weights, &at("ffn_output"), HIDDEN, INNER)?,
            out_norm: Norm::load(weights, &at("full_layer_layer_norm"), HIDDEN)?,
        })
    }

    /// The last hidden state for `ids`: one row of 768 per token.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] for more than 512 tokens or an id past the
    /// vocabulary.
    pub fn forward(&self, ids: &[usize]) -> Result<Seq, MlError> {
        let t = ids.len();
        if t == 0 || t > POSITIONS {
            return Err(MlError::Shape);
        }
        let mut embedded = Vec::with_capacity(t * EMBED);
        for (position, &id) in ids.iter().enumerate() {
            let word = self
                .words
                .get(id * EMBED..(id + 1) * EMBED)
                .ok_or(MlError::Shape)?;
            let place = &self.positions[position * EMBED..(position + 1) * EMBED];
            embedded.extend(
                word.iter()
                    .zip(place)
                    .zip(&self.kind)
                    .map(|((w, p), k)| w + p + k),
            );
        }
        let embedded = self.embed_norm.forward(&embedded)?;
        let mut x = self.mapping.forward(&embedded, t)?;
        for _ in 0..LAYERS {
            x = self.layer(&x, t)?;
        }
        Seq::new(t, HIDDEN, x)
    }

    fn layer(&self, x: &[f32], t: usize) -> Result<Vec<f32>, MlError> {
        let mut q = self.query.forward(x, t)?;
        let scale = 1.0 / (HEAD as f32).sqrt();
        q.iter_mut().for_each(|v| *v *= scale);
        let k = self.key.forward(x, t)?;
        let v = self.value.forward(x, t)?;
        let heads: Vec<Vec<f32>> = (0..HEADS)
            .into_par_iter()
            .map(|h| attend(&q, &k, &v, t, h))
            .collect::<Result<_, _>>()?;
        let mut context = vec![0.0; t * HIDDEN];
        for (h, head) in heads.iter().enumerate() {
            for i in 0..t {
                context[i * HIDDEN + h * HEAD..i * HIDDEN + (h + 1) * HEAD]
                    .copy_from_slice(&head[i * HEAD..(i + 1) * HEAD]);
            }
        }
        let mut attended = self.dense.forward(&context, t)?;
        attended.iter_mut().zip(x).for_each(|(a, x)| *a += x);
        let attended = self.attention_norm.forward(&attended)?;
        let mut inner = self.ffn.forward(&attended, t)?;
        inner.par_iter_mut().for_each(|v| *v = gelu_new(*v));
        let mut out = self.ffn_out.forward(&inner, t)?;
        out.iter_mut().zip(&attended).for_each(|(o, a)| *o += a);
        self.out_norm.forward(&out)
    }
}

/// One head's attention: `softmax(q kᵀ) v` over every token.
fn attend(q: &[f32], k: &[f32], v: &[f32], t: usize, h: usize) -> Result<Vec<f32>, MlError> {
    let column = |m: &[f32], i: usize, d: usize| m[i * HIDDEN + h * HEAD + d];
    let qh: Vec<f32> = (0..t)
        .flat_map(|i| (0..HEAD).map(move |d| column(q, i, d)))
        .collect();
    let keys = Matrix::from_fn(HEAD, t, |d, j| column(k, j, d));
    let mut scores = vec![0.0; t * t];
    product(&qh, t, &keys, &mut scores)?;
    cutlass_ml::softmax_rows(&mut scores, t)?;
    let values = Matrix::from_fn(t, HEAD, |j, d| column(v, j, d));
    let mut out = vec![0.0; t * HEAD];
    product(&scores, t, &values, &mut out)?;
    Ok(out)
}

/// GELU with tanh, as Hugging Face's `gelu_new`.
fn gelu_new(x: f32) -> f32 {
    const C: f32 = 0.797_884_6; // sqrt(2 / pi)
    0.5 * x * (1.0 + (C * 0.044_715f32.mul_add(x * x * x, x)).tanh())
}
