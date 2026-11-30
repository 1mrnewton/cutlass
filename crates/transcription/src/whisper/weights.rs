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

use cutlass_ml::Quantized;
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

/// About how many floats a block of rows read into bytes holds: small,
/// so no float copy of a whole weight is ever made. Copies the size of a
/// weight, freed after each one, stayed with the allocator: about 450 MB
/// of a load in bytes on the Mac.
const BLOCK: usize = 1 << 20;

impl SafeFile {
    fn entry(&self, name: &str, shape: &[usize]) -> Result<&Entry, ModelError> {
        let entry = self.entries.get(name).ok_or(ModelError::Weights)?;
        if entry.shape != shape {
            return Err(ModelError::Shape);
        }
        Ok(entry)
    }

    /// The weight `name`, `outputs` rows of `inputs`, in bytes with a
    /// scale per row, as [`Quantized::of`] makes them from the floats,
    /// read a block of rows at a time.
    pub(crate) fn bytes(
        &self,
        name: &str,
        outputs: usize,
        inputs: usize,
    ) -> Result<Quantized, ModelError> {
        let entry = self.entry(name, &[outputs, inputs])?;
        let size = entry.kind.size() as usize;
        let block = (BLOCK / inputs.max(1)).clamp(1, outputs.max(1));
        let mut raw = vec![0u8; block * inputs * size];
        let mut floats = Vec::with_capacity(block * inputs);
        let mut bytes = Vec::with_capacity(outputs * inputs);
        let mut scales = Vec::with_capacity(outputs);
        let mut file = &self.file;
        io(file.seek(SeekFrom::Start(self.data + entry.start)))?;
        let mut done = 0;
        while done < outputs {
            let rows = block.min(outputs - done);
            let raw = raw
                .get_mut(..rows * inputs * size)
                .ok_or(ModelError::Shape)?;
            io(file.read_exact(raw))?;
            floats.clear();
            decode(entry.kind, raw, &mut floats);
            let quantized = Quantized::of(&floats, rows, inputs).map_err(|_| ModelError::Shape)?;
            bytes.extend_from_slice(quantized.bytes());
            scales.extend_from_slice(quantized.scales());
            done += rows;
        }
        Quantized::new(bytes, scales, outputs, inputs).map_err(|_| ModelError::Shape)
    }

    /// The 16-bit floats of `name` as stored, for [`half`] to read one at
    /// a time.
    pub(crate) fn halves(&self, name: &str, shape: &[usize]) -> Result<Vec<u16>, ModelError> {
        let entry = self.entry(name, shape)?;
        if entry.kind != Kind::Half {
            return Err(ModelError::Weights);
        }
        let mut bytes =
            vec![0; usize::try_from(entry.end - entry.start).map_err(|_| ModelError::Weights)?];
        let mut file = &self.file;
        io(file.seek(SeekFrom::Start(self.data + entry.start)))?;
        io(file.read_exact(&mut bytes))?;
        let (values, _) = bytes.as_chunks::<2>();
        Ok(values
            .iter()
            .map(|bytes| u16::from_le_bytes(*bytes))
            .collect())
    }
}

/// `raw`, values of `kind`, as floats onto `out`.
fn decode(kind: Kind, raw: &[u8], out: &mut Vec<f32>) {
    match kind {
        Kind::Half => {
            let (values, _) = raw.as_chunks::<2>();
            out.extend(values.iter().map(|bytes| half(u16::from_le_bytes(*bytes))));
        }
        Kind::Float => {
            let (values, _) = raw.as_chunks::<4>();
            out.extend(values.iter().map(|bytes| f32::from_le_bytes(*bytes)));
        }
    }
}

impl Tensors for SafeFile {
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, ModelError> {
        let entry = self.entry(name, shape)?;
        let length = usize::try_from(entry.end - entry.start).map_err(|_| ModelError::Weights)?;
        let mut bytes = vec![0; length];
        let mut file = &self.file;
        io(file.seek(SeekFrom::Start(self.data + entry.start)))?;
        io(file.read_exact(&mut bytes))?;
        let mut out = Vec::with_capacity(length / entry.kind.size() as usize);
        decode(entry.kind, &bytes, &mut out);
        Ok(out)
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

    /// A weight read into bytes a block at a time is the same to the bit
    /// as the whole of it in floats made into bytes, and the 16-bit values
    /// widen to the floats `get` reads. Skipped without the model.
    #[test]
    fn bytes_read_in_blocks_are_the_bytes_of_the_whole() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/whisper-large-v3-turbo/model.safetensors");
        if !path.is_file() {
            crate::weights_missing("whisper-large-v3-turbo");
            return;
        }
        let file = SafeFile::open(&path).unwrap();
        // Rows wider than a block, and a block that ends part way.
        for (name, outputs, inputs) in [
            ("model.decoder.layers.0.fc2.weight", 1280, 5120),
            ("model.decoder.embed_tokens.weight", 51_866, 1280),
        ] {
            let floats = file.get(name, &[outputs, inputs]).unwrap();
            let whole = Quantized::of(&floats, outputs, inputs).unwrap();
            let blocks = file.bytes(name, outputs, inputs).unwrap();
            assert_eq!(blocks.bytes(), whole.bytes(), "{name}");
            assert_eq!(blocks.scales(), whole.scales(), "{name}");
            let halves = file.halves(name, &[outputs, inputs]).unwrap();
            assert!(
                halves
                    .iter()
                    .zip(&floats)
                    .all(|(bits, value)| half(*bits) == *value)
            );
        }
    }
}
