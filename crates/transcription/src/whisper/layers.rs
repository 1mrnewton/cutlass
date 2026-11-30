//! The pieces both halves of Whisper share: layer norms, linear layers,
//! the feed-forward and multi-head attention over whole rows.

use cutlass_ml::{Linear, Matrix, Precision, layer_norm, product, softmax_rows};
use rayon::prelude::*;

use crate::ModelError;
use crate::conformer::Tensors;

/// The model's width.
pub(crate) const WIDTH: usize = 1_280;
/// Attention heads, in both halves.
pub(crate) const HEADS: usize = 20;
/// A head's width.
pub(crate) const HEAD: usize = WIDTH / HEADS;
/// The feed-forward's width.
pub(crate) const WIDE: usize = 5_120;

pub(crate) fn shape<T>(result: Result<T, cutlass_ml::MlError>) -> Result<T, ModelError> {
    result.map_err(|_| ModelError::Shape)
}

pub(crate) struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    pub(crate) fn load(weights: &dyn Tensors, name: &str) -> Result<Self, ModelError> {
        Ok(Self {
            weight: weights.get(&format!("{name}.weight"), &[WIDTH])?,
            bias: weights.get(&format!("{name}.bias"), &[WIDTH])?,
        })
    }

    pub(crate) fn forward(&self, input: &[f32]) -> Result<Vec<f32>, ModelError> {
        shape(layer_norm(input, &self.weight, &self.bias, 1e-5))
    }
}

/// The layer `name` with a weight of `outputs` rows of `inputs`.
pub(crate) fn linear(
    weights: &dyn Tensors,
    name: &str,
    outputs: usize,
    inputs: usize,
    bias: bool,
    precision: Precision,
) -> Result<Linear, ModelError> {
    let weight = weights.get(&format!("{name}.weight"), &[outputs, inputs])?;
    let bias = if bias {
        Some(weights.get(&format!("{name}.bias"), &[outputs])?)
    } else {
        None
    };
    shape(Linear::new(&weight, bias, outputs, inputs, precision))
}

/// The feed-forward after its norm: up, GELU, down.
pub(crate) struct FeedForward {
    norm: Norm,
    up: Linear,
    down: Linear,
}

impl FeedForward {
    pub(crate) fn load(
        weights: &dyn Tensors,
        name: &str,
        precision: Precision,
    ) -> Result<Self, ModelError> {
        Ok(Self {
            norm: Norm::load(weights, &format!("{name}.final_layer_norm"))?,
            up: linear(weights, &format!("{name}.fc1"), WIDE, WIDTH, true, precision)?,
            down: linear(weights, &format!("{name}.fc2"), WIDTH, WIDE, true, precision)?,
        })
    }

    /// Adds the feed-forward of `hidden`'s `rows` rows to it.
    pub(crate) fn add(&self, hidden: &mut [f32], rows: usize) -> Result<(), ModelError> {
        let normed = self.norm.forward(hidden)?;
        let mut wide = shape(self.up.forward(&normed, rows))?;
        cutlass_ml::gelu(&mut wide);
        let delta = shape(self.down.forward(&wide, rows))?;
        add(hidden, &delta);
        Ok(())
    }
}

pub(crate) fn add(hidden: &mut [f32], delta: &[f32]) {
    for (value, delta) in hidden.iter_mut().zip(delta) {
        *value += delta;
    }
}

/// A head's keys and values, packed for the products.
pub(crate) struct HeadMemory {
    /// [`HEAD`] rows by the rows remembered.
    keys: Matrix,
    /// The rows remembered by [`HEAD`].
    values: Matrix,
}

impl HeadMemory {
    /// Head `head`'s part of `rows` rows of keys and values, each
    /// [`WIDTH`] wide.
    pub(crate) fn pack(keys: &[f32], values: &[f32], rows: usize, head: usize) -> Self {
        let column = head * HEAD;
        let at = |source: &[f32], row: usize, step: usize| {
            source
                .get(row * WIDTH + column + step)
                .copied()
                .unwrap_or_default()
        };
        Self {
            keys: Matrix::from_fn(HEAD, rows, |step, row| at(keys, row, step)),
            values: Matrix::from_fn(rows, HEAD, |row, step| at(values, row, step)),
        }
    }

    pub(crate) fn rows(&self) -> usize {
        self.keys.columns()
    }
}

/// Head `head`'s part of `rows` rows of `query`.
pub(crate) fn head_part(query: &[f32], rows: usize, head: usize) -> Vec<f32> {
    let column = head * HEAD;
    query
        .chunks(WIDTH)
        .take(rows)
        .flat_map(|row| row.get(column..column + HEAD).unwrap_or_default())
        .copied()
        .collect()
}

/// Head attention of `rows` query rows against `memory`: with `keep`,
/// the scores before the softmax (scaled), then the mixed values. With
/// `causal` set to the position of the first query row, a row sees only
/// the memory rows up to its own position.
pub(crate) fn attend(
    query: &[f32],
    rows: usize,
    memory: &HeadMemory,
    causal: Option<usize>,
    keep: bool,
) -> Result<(Vec<f32>, Vec<f32>), cutlass_ml::MlError> {
    let seen = memory.rows();
    let mut scores = vec![0.0; rows * seen];
    product(query, rows, &memory.keys, &mut scores)?;
    let scale = (HEAD as f32).sqrt().recip();
    for (row, scores) in scores.chunks_mut(seen.max(1)).enumerate() {
        let visible = causal.map_or(seen, |first| (first + row + 1).min(seen));
        for (at, score) in scores.iter_mut().enumerate() {
            *score = if at < visible {
                *score * scale
            } else {
                f32::NEG_INFINITY
            };
        }
    }
    let raw = if keep { scores.clone() } else { Vec::new() };
    softmax_rows(&mut scores, seen)?;
    let mut mixed = vec![0.0; rows * HEAD];
    product(&scores, rows, &memory.values, &mut mixed)?;
    Ok((raw, mixed))
}

/// The heads' mixed values side by side: `rows` rows of [`WIDTH`].
pub(crate) fn merge(heads: &[Vec<f32>], rows: usize) -> Vec<f32> {
    let mut merged = vec![0.0; rows * WIDTH];
    for (head, mixed) in heads.iter().enumerate() {
        for (row, part) in merged.chunks_mut(WIDTH).zip(mixed.chunks(HEAD)) {
            if let Some(out) = row.get_mut(head * HEAD..(head + 1) * HEAD) {
                out.copy_from_slice(part);
            }
        }
    }
    merged
}

/// Every head of `rows` query rows against its own memory, in parallel:
/// with `keep`, each head's raw scores (else empty), and the merged
/// values.
pub(crate) fn attend_all(
    query: &[f32],
    rows: usize,
    memory: &[HeadMemory],
    causal: Option<usize>,
    keep: bool,
) -> Result<(Vec<Vec<f32>>, Vec<f32>), ModelError> {
    let heads: Vec<(Vec<f32>, Vec<f32>)> = memory
        .par_iter()
        .enumerate()
        .map(|(head, memory)| attend(&head_part(query, rows, head), rows, memory, causal, keep))
        .collect::<Result<_, _>>()
        .map_err(|_| ModelError::Shape)?;
    let (raw, mixed): (Vec<Vec<f32>>, Vec<Vec<f32>>) = heads.into_iter().unzip();
    Ok((raw, merge(&mixed, rows)))
}
