//! Where a model on cutlass-ml runs: the CPU, or the shared GPU in 32-bit
//! floats or in half precision. A model is written once against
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
    Gpu { gpu: Arc<Gpu>, half: bool },
}

impl Place {
    /// `compute`'s processor. `quick_half` asks for half precision, which
    /// a model gets on a GPU trusted with it.
    pub(crate) fn of(compute: Compute, quick_half: bool) -> Result<Self, VisionError> {
        match compute {
            Compute::Cpu => Ok(Self::Cpu),
            Compute::Gpu => {
                let gpu = Gpu::shared().map_err(|_| VisionError::NoGpu)?;
                Ok(Self::Gpu {
                    gpu,
                    half: quick_half && device::half_trusted(),
                })
            }
        }
    }

    /// A graph to record one run on.
    pub(crate) fn graph(gpu: &Arc<Gpu>, half: bool) -> GpuGraph {
        if half {
            GpuGraph::half(Arc::clone(gpu))
        } else {
            GpuGraph::new(Arc::clone(gpu))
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
