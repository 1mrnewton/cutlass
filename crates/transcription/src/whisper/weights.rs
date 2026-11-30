//! Whisper's weights as OpenAI publishes them: a plain safetensors file of
//! 16-bit floats (some tools write 32-bit ones), read a tensor at a time
//! and widened to 32-bit floats.
//!
//! The file comes from the internet, so every offset in its header is
//! checked against the file's size before it is used.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use serde_json::Value;

use crate::ModelError;
use crate::conformer::Tensors;

/// The longest header read: OpenAI's is about 90 KB.
const MAX_HEADER: u64 = 64 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Half,
    Float,
}

impl Kind {
    const fn size(self) -> u64 {
        match self {
            Self::Half => 2,
            Self::Float => 4,
        }
    }
}

struct Entry {
    kind: Kind,
    shape: Vec<usize>,
    start: u64,
    end: u64,
}

/// An open safetensors file of floats.
pub(crate) struct SafeFile {
    file: File,
    data: u64,
    entries: HashMap<String, Entry>,
}

fn io<T>(result: std::io::Result<T>) -> Result<T, ModelError> {
    result.map_err(|_| ModelError::Weights)
}

impl SafeFile {
    pub(crate) fn open(path: &Path) -> Result<Self, ModelError> {
        let mut file = io(File::open(path))?;
        let size = io(file.metadata())?.len();
        let mut length = [0u8; 8];
        io(file.read_exact(&mut length))?;
        let length = u64::from_le_bytes(length);
        if length > MAX_HEADER || 8 + length > size {
            return Err(ModelError::Weights);
        }
        let data = 8 + length;
        let mut header = vec![0; usize::try_from(length).map_err(|_| ModelError::Weights)?];
        io(file.read_exact(&mut header))?;
        let Ok(Value::Object(header)) = serde_json::from_slice(&header) else {
            return Err(ModelError::Weights);
        };
        let mut entries = HashMap::new();
        for (name, value) in &header {
            if name == "__metadata__" {
                continue;
            }
            entries.insert(name.clone(), entry(value, size - data)?);
        }
        Ok(Self {
            file,
            data,
            entries,
        })
    }
}

fn entry(value: &Value, data: u64) -> Result<Entry, ModelError> {
    let kind = match value.get("dtype").and_then(Value::as_str) {
        Some("F16") => Kind::Half,
        Some("F32") => Kind::Float,
        _ => return Err(ModelError::Weights),
    };
    let shape = value
        .get("shape")
        .and_then(Value::as_array)
        .ok_or(ModelError::Weights)?
        .iter()
        .map(|side| {
            side.as_u64()
                .and_then(|side| usize::try_from(side).ok())
                .ok_or(ModelError::Weights)
        })
        .collect::<Result<Vec<usize>, ModelError>>()?;
    let offsets = value
        .get("data_offsets")
        .and_then(Value::as_array)
        .ok_or(ModelError::Weights)?;
    let (Some(start), Some(end), 2) = (
        offsets.first().and_then(Value::as_u64),
        offsets.get(1).and_then(Value::as_u64),
        offsets.len(),
    ) else {
        return Err(ModelError::Weights);
    };
    let count = shape
        .iter()
        .try_fold(1u64, |count, side| count.checked_mul(*side as u64));
    let wanted = count.and_then(|count| count.checked_mul(kind.size()));
    if start > end || end > data || wanted != Some(end - start) {
        return Err(ModelError::Weights);
    }
    Ok(Entry {
        kind,
        shape,
        start,
        end,
    })
}

/// A 16-bit float's value, exactly.
pub(crate) fn half(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let fraction = u32::from(bits & 0x3ff);
    let magnitude = match (exponent, fraction) {
        (0, 0) => 0,
        // Subnormal: fraction × 2⁻²⁴, which a 32-bit float holds exactly.
        (0, _) => {
            let value = fraction as f32 * f32::powi(2.0, -24);
            return if sign == 0 { value } else { -value };
        }
        (0x1f, 0) => 0xff << 23,
        (0x1f, _) => (0xff << 23) | (fraction << 13),
        _ => ((exponent + 127 - 15) << 23) | (fraction << 13),
    };
    f32::from_bits(sign | magnitude)
}

impl Tensors for SafeFile {
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, ModelError> {
        let entry = self.entries.get(name).ok_or(ModelError::Weights)?;
        if entry.shape != shape {
            return Err(ModelError::Shape);
        }
        let length = usize::try_from(entry.end - entry.start).map_err(|_| ModelError::Weights)?;
        let mut bytes = vec![0; length];
        let mut file = &self.file;
        io(file.seek(SeekFrom::Start(self.data + entry.start)))?;
        io(file.read_exact(&mut bytes))?;
        Ok(match entry.kind {
            Kind::Half => {
                let (values, _) = bytes.as_chunks::<2>();
                values
                    .iter()
                    .map(|bytes| half(u16::from_le_bytes(*bytes)))
                    .collect()
            }
            Kind::Float => {
                let (values, _) = bytes.as_chunks::<4>();
                values
                    .iter()
                    .map(|bytes| f32::from_le_bytes(*bytes))
                    .collect()
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_half_float_widens_exactly() {
        assert_eq!(half(0x3c00), 1.0);
        assert_eq!(half(0xc000), -2.0);
        assert_eq!(half(0x3555), 0.333_251_95);
        assert_eq!(half(0x7bff), 65504.0);
        assert_eq!(half(0x0001), f32::powi(2.0, -24));
        assert_eq!(half(0x8001), -f32::powi(2.0, -24));
        assert_eq!(half(0x03ff), 1023.0 * f32::powi(2.0, -24));
        assert_eq!(half(0x0000), 0.0);
        assert!(half(0x8000).is_sign_negative());
        assert_eq!(half(0x7c00), f32::INFINITY);
        assert!(half(0x7e00).is_nan());
    }
}
