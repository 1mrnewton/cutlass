//! Where a model on cutlass-ml runs: the CPU, or the shared GPU in 32-bit
//! floats or partly in half precision. A model is written once against
//! [`Backend`] and built for whichever this picks.

use std::collections::HashMap;
use std::sync::Arc;

use cutlass_ml::MlError;
use cutlass_ml::weights::Weights;
use cutlass_ml_gpu::{Gpu, GpuGraph};

use crate::VisionError;
use crate::device::{self, Compute};

/// The processor a model was built for.
#[derive(Clone)]
pub(crate) enum Place {
    Cpu,
    Gpu { gpu: Arc<Gpu>, half: Half },
}

/// What a model on the GPU does in 16-bit floats: its convolutions'
/// multiplies ([`GpuGraph::half`]), and the maps it keeps between
/// operations ([`GpuGraph::storing_half`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Half {
    pub(crate) multiply: bool,
    pub(crate) store: bool,
}

impl Half {
    /// Everything in 32-bit floats.
    pub(crate) const NONE: Self = Self {
        multiply: false,
        store: false,
    };
    /// The convolutions multiplied in half precision.
    pub(crate) const MULTIPLY: Self = Self {
        multiply: true,
        store: false,
    };
    /// The maps kept in half precision, worked on in 32-bit floats.
    pub(crate) const STORE: Self = Self {
        multiply: false,
        store: true,
    };
    /// Both.
    pub(crate) const ALL: Self = Self {
        multiply: true,
        store: true,
    };
}

impl Place {
    /// `compute`'s processor. `quick_half` asks for what may run in half
    /// precision, which a model gets on a GPU trusted with it.
    pub(crate) fn of(compute: Compute, quick_half: Half) -> Result<Self, VisionError> {
        match compute {
            Compute::Cpu => Ok(Self::Cpu),
            Compute::Gpu => {
                let gpu = Gpu::shared().map_err(|_| VisionError::NoGpu)?;
                Ok(Self::Gpu {
                    gpu,
                    half: if device::half_trusted() {
                        quick_half
                    } else {
                        Half::NONE
                    },
                })
            }
        }
    }

    /// A graph to record one run on.
    pub(crate) fn graph(gpu: &Arc<Gpu>, half: Half) -> GpuGraph {
        let graph = if half.multiply {
            GpuGraph::half(Arc::clone(gpu))
        } else {
            GpuGraph::new(Arc::clone(gpu))
        };
        if half.store {
            graph.storing_half()
        } else {
            graph
        }
    }
}

/// A model's weights by name, each with the shape PyTorch gives it.
pub(crate) trait Source {
    /// The values of `name`, which must have `shape`.
    fn get(&self, name: &str, shape: &[usize]) -> Result<&[f32], MlError>;
}

/// Weights held in memory: what a test makes up.
impl Source for HashMap<String, (Vec<usize>, Vec<f32>)> {
    fn get(&self, name: &str, shape: &[usize]) -> Result<&[f32], MlError> {
        match self.get(name) {
            Some((have, values)) if have == shape => Ok(values),
            _ => Err(MlError::File),
        }
    }
}

/// A model's failure as the vision crate reports it.
pub(crate) fn model_error(error: MlError) -> VisionError {
    VisionError::Model {
        message: error.to_string(),
    }
}

/// The weights in a published checkpoint.
impl Source for Weights {
    fn get(&self, name: &str, shape: &[usize]) -> Result<&[f32], MlError> {
        Weights::get(self, name, shape)
    }
}

/// The weights in a published checkpoint, the names under `prefix` (all
/// of them for an empty one).
pub(crate) fn read_weights(path: &std::path::Path, prefix: &str) -> Result<Weights, MlError> {
    Ok(Weights::read(path)?.under(prefix))
}
