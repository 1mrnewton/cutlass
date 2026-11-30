//! The inference engine for the models Cutlass ships: what a hand-written
//! model needs to run on a CPU, and nothing for training.
//!
//! A model is a struct of weights and a `forward` made of these calls, the
//! way `cutlass-transcription` writes its recognizer. Values are plain
//! `f32` slices in row-major order; a call is told the shape and answers
//! [`MlError::Shape`] when the slice does not have it. Nothing here
//! panics on a wrong size.
//!
//! The matrix multiply is where a model spends its time. [`Linear`] holds
//! a layer's weight packed for it, in one of two forms ([`Precision`]):
//!
//! - **Float**: 32-bit floats, the weights as trained.
//! - **Bytes**: each output column divided by its own largest value into
//!   -127..=127, and each input row turned to bytes the same way on every
//!   call. The products are exact integers; the answer differs from the
//!   float one by the rounding of the two sides, about one part in 250 of
//!   each. It does a quarter of the memory traffic and, on a CPU with the
//!   dot product instructions, about a third of the work.
//!
//! A byte weight can be kept in a file as it is: [`Quantized`] is the bytes
//! and their scales in plain rows, and [`Linear::from_quantized`] loads
//! one, so a model's file is a quarter the size and loading it never holds
//! the float weights.
//!
//! [`Matrix`] and [`product`] are the float multiply for a right-hand side
//! that is not a stored weight, such as attention's keys.
//!
//! The inner kernels are in `cutlass-simd`, with their scalar twins. This
//! crate packs, blocks and splits the work across rayon's threads: a few
//! rows against a large weight are split by columns, so the weight is read
//! from memory once in all and not once per thread, and each thread's
//! share is cut in [`SPLIT`] so a fast core can take a slow core's part.
//!
//! [`weights::Weights`] reads a model's weights from the file its authors
//! published, a PyTorch checkpoint or a safetensors file, with no Python
//! and nothing in the file run.

#![forbid(unsafe_code)]

mod bytes;
mod conv;
mod float;
pub mod graph;
mod linear;
mod onnx;
mod ops;
pub mod weights;

pub use bytes::Quantized;
pub use conv::{
    Conv2d, Size, Window, depth_to_space, max_pool, pad, prelu, resize_bilinear, upsample,
};
pub use float::{Matrix, product};
pub use linear::{Linear, Precision};
pub use onnx::{Node, Onnx};
pub use ops::{clip, erf, exp, gelu, layer_norm, relu, sigmoid, silu, softmax_rows};

/// Inner steps taken per block, so a strip of `A` and a panel of `B` for
/// one block both sit in the first-level cache.
const STEPS: usize = 256;
/// Panels of `B` worked on together, so the block stays in the
/// second-level cache while every strip of `A` passes over it.
const PANELS: usize = 20;
/// Pieces of work made per thread. A phone has cores of two or three
/// speeds; with one piece per thread the slow cores finish last and the
/// fast ones wait.
pub const SPLIT: usize = 4;
/// Below this many multiply-adds a product runs on the calling thread:
/// handing it to the pool costs more than the work.
const SMALL: usize = 1 << 22;

/// Why a call did not run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlError {
    /// A slice does not have the size its shape says.
    Shape,
    /// A model file is not what it should be: cut short, or not the
    /// format, or without a weight the model needs.
    File,
    /// The device running the model stopped, or refused the work.
    Device,
}

impl std::fmt::Display for MlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shape => f.write_str("a slice does not have the size its shape says"),
            Self::File => f.write_str("a model file is not what it should be"),
            Self::Device => f.write_str("the device running the model stopped"),
        }
    }
}

impl std::error::Error for MlError {}

/// `rows * width`, or [`MlError::Shape`] when `values` is not that long.
fn check(values: &[f32], rows: usize, width: usize) -> Result<(), MlError> {
    match rows.checked_mul(width) {
        Some(size) if size == values.len() => Ok(()),
        _ => Err(MlError::Shape),
    }
}
