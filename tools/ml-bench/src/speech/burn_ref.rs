//! The Parakeet encoder on burn's CPU backend. Not written yet.

use super::{Encoder, Weights};
use crate::BenchError;

pub struct BurnEncoder;

impl BurnEncoder {
    pub fn load(_weights: &Weights, _layers: usize) -> Result<Self, BenchError> {
        Err(BenchError::Usage(
            "the burn encoder is not written yet".into(),
        ))
    }
}

impl Encoder for BurnEncoder {
    fn name(&self) -> &'static str {
        "burn"
    }

    fn encode(&mut self, _mel: &[f32], _frames: usize) -> Result<Vec<f32>, BenchError> {
        Err(BenchError::Usage(
            "the burn encoder is not written yet".into(),
        ))
    }
}
