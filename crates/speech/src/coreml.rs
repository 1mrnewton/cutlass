//! Whisper's encoder as a Core ML model, through `cutlass-platform-apple`.

use std::path::Path;

use cutlass_platform_apple::{ComputeUnits, CoreMlModel};
use cutlass_transcription::{ENCODED_WINDOW, FastEncoder, MEL_WINDOW, ModelError};

/// Mel frames in a window, and mels in a frame: the model's input shape.
const WINDOW: usize = 3_000;
const MELS: usize = 128;

/// The compiled encoder on one choice of compute units.
pub struct CoreMlEncoder {
    model: CoreMlModel,
    name: String,
}

impl CoreMlEncoder {
    /// The compiled model at `path` (a `.mlmodelc` folder) on `units`. The
    /// first load on a device can take many seconds while Core ML compiles
    /// it for those units.
    ///
    /// # Errors
    ///
    /// [`ModelError::Fast`] when Core ML does not load it.
    pub fn load(path: &Path, units: ComputeUnits) -> Result<Self, ModelError> {
        let model = CoreMlModel::load(path, units, "mel", "encoded").map_err(|error| {
            cutlass_logger::warn!("Core ML did not load {}: {error:?}", path.display());
            ModelError::Fast
        })?;
        Ok(Self {
            model,
            name: format!("coreml-{}", units.name()),
        })
    }
}

impl FastEncoder for CoreMlEncoder {
    fn name(&self) -> &str {
        &self.name
    }

    fn encode(&self, mel: &[f32]) -> Result<Vec<f32>, ModelError> {
        if mel.len() != MEL_WINDOW {
            return Err(ModelError::Shape);
        }
        let encoded = self
            .model
            .predict(mel, &[1, WINDOW, MELS])
            .map_err(|error| {
                cutlass_logger::warn!("Core ML did not encode a window: {error:?}");
                ModelError::Fast
            })?;
        if encoded.len() == ENCODED_WINDOW {
            Ok(encoded)
        } else {
            Err(ModelError::Shape)
        }
    }
}
