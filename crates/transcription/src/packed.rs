//! A model's weights as Cutlass keeps them once it has read the model's
//! own file: the matrix-multiply weights already in bytes, the rest in
//! floats, and the vocabulary.
//!
//! The file is a safetensors file, so other tools can open it. A weight
//! held in bytes is an `I8` tensor under the weight's own name, with an
//! `F32` tensor `<name>.scale` of one value per output beside it; see
//! [`Quantized`]. The header's metadata carries `format` and the
//! vocabulary as a JSON list.
//!
//! [`Packer`] writes one by standing between a model's loader and the
//! model's own file: it hands every tensor on and keeps what it handed, so
//! the file holds exactly what loading asked for, in bytes where loading
//! wanted bytes. [`Packed`] reads one, a tensor at a time.
//!
//! The file is made on this machine, but it is still a file: every offset
//! is checked against the file's size before it is used, and bytes or
//! scales a kernel could not take are refused.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use cutlass_ml::Quantized;
use serde_json::{Map, Value, json};

use crate::ModelError;
use crate::conformer::Tensors;

/// What `format` says in a file this code wrote. A change to what the
/// file means takes a new name, and an old file is then not read.
const FORMAT: &str = "cutlass-weights-1";
/// The largest header this reads. Parakeet's is under 100 KB.
const MAX_HEADER: u64 = 16 * 1024 * 1024;

fn bad<T>() -> Result<T, ModelError> {
    Err(ModelError::Weights)
}

fn io<T>(result: std::io::Result<T>) -> Result<T, ModelError> {
    result.map_err(|_| ModelError::Weights)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Floats,
    Bytes,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Self::Floats => "F32",
            Self::Bytes => "I8",
        }
    }

    fn size(self) -> u64 {
        match self {
            Self::Floats => 4,
            Self::Bytes => 1,
        }
    }
}

struct Entry {
    kind: Kind,
    shape: Vec<usize>,
    /// From the start of the data, which follows the header.
    start: u64,
    end: u64,
}

/// The values a shape holds, when that fits.
fn count(shape: &[usize]) -> Option<u64> {
    shape.iter().try_fold(1u64, |count, side| {
        count.checked_mul(u64::try_from(*side).ok()?)
    })
}

/// The name of a byte weight's scales.
fn scale_name(name: &str) -> String {
    format!("{name}.scale")
}

/// An open file of packed weights.
pub(crate) struct Packed {
    file: File,
    /// Where the data starts in the file.
    data: u64,
    entries: HashMap<String, Entry>,
    vocabulary: Vec<String>,
}

impl Packed {
    pub(crate) fn open(path: &Path) -> Result<Self, ModelError> {
        let mut file = io(File::open(path))?;
        let size = io(file.metadata())?.len();
        let mut length = [0u8; 8];
        io(file.read_exact(&mut length))?;
        let length = u64::from_le_bytes(length);
        if length > MAX_HEADER || 8 + length > size {
            return bad();
        }
        let data = 8 + length;
        let mut header = vec![0; usize::try_from(length).map_err(|_| ModelError::Weights)?];
        io(file.read_exact(&mut header))?;
        let header: Value = serde_json::from_slice(&header).map_err(|_| ModelError::Weights)?;
        let Value::Object(header) = header else {
            return bad();
        };
        let about = header.get("__metadata__").ok_or(ModelError::Weights)?;
        if about.get("format").and_then(Value::as_str) != Some(FORMAT) {
            return bad();
        }
        let vocabulary = about
            .get("vocabulary")
            .and_then(Value::as_str)
            .ok_or(ModelError::Weights)?;
        let vocabulary: Vec<String> =
            serde_json::from_str(vocabulary).map_err(|_| ModelError::Weights)?;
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
            vocabulary,
        })
    }

    pub(crate) fn vocabulary(&self) -> &[String] {
        &self.vocabulary
    }

    /// The bytes of the entry `name`, which must be of this kind and
    /// shape.
    fn read(&self, name: &str, kind: Kind, shape: &[usize]) -> Result<Vec<u8>, ModelError> {
        let entry = self.entries.get(name).ok_or(ModelError::Weights)?;
        if entry.kind != kind || entry.shape != shape {
            return Err(ModelError::Shape);
        }
        let length = usize::try_from(entry.end - entry.start).map_err(|_| ModelError::Weights)?;
        let mut out = vec![0; length];
        let mut file = &self.file;
        io(file.seek(SeekFrom::Start(self.data + entry.start)))?;
        io(file.read_exact(&mut out))?;
        Ok(out)
    }
}

/// Reads one entry of the header and checks it against the data's size.
fn entry(value: &Value, data: u64) -> Result<Entry, ModelError> {
    let kind = match value.get("dtype").and_then(Value::as_str) {
        Some("F32") => Kind::Floats,
        Some("I8") => Kind::Bytes,
        _ => return bad(),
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
        return bad();
    };
    let wanted = count(&shape).and_then(|count| count.checked_mul(kind.size()));
    if start > end || end > data || wanted != Some(end - start) {
        return bad();
    }
    Ok(Entry {
        kind,
        shape,
        start,
        end,
    })
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    let (values, _) = bytes.as_chunks::<4>();
    values
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect()
}

impl Tensors for Packed {
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, ModelError> {
        Ok(floats(&self.read(name, Kind::Floats, shape)?))
    }

    fn quantized(&self, name: &str, shape: &[usize]) -> Result<Option<Quantized>, ModelError> {
        let (Some(outputs), Some(all)) = (shape.first().copied(), count(shape)) else {
            return Err(ModelError::Shape);
        };
        let inputs = match u64::try_from(outputs) {
            Ok(rows) if rows > 0 => usize::try_from(all / rows).map_err(|_| ModelError::Shape)?,
            _ => 0,
        };
        let bytes = self.read(name, Kind::Bytes, shape)?;
        let bytes = bytes.into_iter().map(u8::cast_signed).collect();
        let scales = floats(&self.read(&scale_name(name), Kind::Floats, &[outputs])?);
        Quantized::new(bytes, scales, outputs, inputs)
            .map(Some)
            .map_err(|_| ModelError::Weights)
    }
}

/// What a [`Packer`] has written so far.
struct Written {
    /// The tensors' data, in the order they were asked for.
    data: BufWriter<File>,
    at: u64,
    header: Map<String, Value>,
}

impl Written {
    fn add(
        &mut self,
        name: &str,
        kind: Kind,
        shape: &[usize],
        bytes: &[u8],
    ) -> Result<(), ModelError> {
        if self.header.contains_key(name) {
            return Ok(());
        }
        let length = u64::try_from(bytes.len()).map_err(|_| ModelError::Weights)?;
        if count(shape).and_then(|count| count.checked_mul(kind.size())) != Some(length) {
            return Err(ModelError::Shape);
        }
        io(self.data.write_all(bytes))?;
        let end = self.at + length;
        self.header.insert(
            name.to_owned(),
            json!({ "dtype": kind.name(), "shape": shape, "data_offsets": [self.at, end] }),
        );
        self.at = end;
        Ok(())
    }
}

/// Stands between a loader and a model's own file and writes what passes.
pub(crate) struct Packer<'a> {
    source: &'a dyn Tensors,
    /// The data while it is being gathered; the finished file is the
    /// header and then this.
    scratch: PathBuf,
    written: RefCell<Written>,
}

fn float_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

impl<'a> Packer<'a> {
    /// A packer over `source` that gathers its data in `scratch`.
    pub(crate) fn new(source: &'a dyn Tensors, scratch: &Path) -> Result<Self, ModelError> {
        let data = BufWriter::with_capacity(1 << 20, io(File::create(scratch))?);
        Ok(Self {
            source,
            scratch: scratch.to_owned(),
            written: RefCell::new(Written {
                data,
                at: 0,
                header: Map::new(),
            }),
        })
    }

    /// Writes the file to `dest`: complete under that name, or not there.
    pub(crate) fn finish(self, vocabulary: &[String], dest: &Path) -> Result<(), ModelError> {
        let result = self.assemble(vocabulary, dest);
        let _ = std::fs::remove_file(&self.scratch);
        result
    }

    fn assemble(&self, vocabulary: &[String], dest: &Path) -> Result<(), ModelError> {
        let mut written = self.written.borrow_mut();
        io(written.data.flush())?;
        let mut header = std::mem::take(&mut written.header);
        let vocabulary = serde_json::to_string(vocabulary).map_err(|_| ModelError::Weights)?;
        header.insert(
            "__metadata__".to_owned(),
            json!({ "format": FORMAT, "vocabulary": vocabulary }),
        );
        let mut header = serde_json::to_vec(&header).map_err(|_| ModelError::Weights)?;
        // The format asks for a header that ends on a multiple of eight.
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut partial = dest.as_os_str().to_owned();
        partial.push(".partial");
        let partial = PathBuf::from(partial);
        let copied = (|| {
            let mut out = BufWriter::with_capacity(1 << 20, File::create(&partial)?);
            out.write_all(&(header.len() as u64).to_le_bytes())?;
            out.write_all(&header)?;
            std::io::copy(&mut File::open(&self.scratch)?, &mut out)?;
            out.into_inner()?.sync_all()?;
            std::fs::rename(&partial, dest)
        })();
        if copied.is_err() {
            let _ = std::fs::remove_file(&partial);
        }
        io(copied)
    }
}

impl Tensors for Packer<'_> {
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, ModelError> {
        let values = self.source.get(name, shape)?;
        self.written
            .borrow_mut()
            .add(name, Kind::Floats, shape, &float_bytes(&values))?;
        Ok(values)
    }

    fn quantized(&self, name: &str, shape: &[usize]) -> Result<Option<Quantized>, ModelError> {
        let (Some(outputs), Some(all)) = (
            shape.first().copied(),
            shape
                .iter()
                .try_fold(1usize, |all, side| all.checked_mul(*side)),
        ) else {
            return Err(ModelError::Shape);
        };
        let weight = self.source.get(name, shape)?;
        let inputs = all.checked_div(outputs).unwrap_or(0);
        let quantized = Quantized::of(&weight, outputs, inputs).map_err(|_| ModelError::Shape)?;
        let bytes: Vec<u8> = quantized
            .bytes()
            .iter()
            .map(|byte| byte.cast_unsigned())
            .collect();
        let mut written = self.written.borrow_mut();
        written.add(name, Kind::Bytes, shape, &bytes)?;
        written.add(
            &scale_name(name),
            Kind::Floats,
            &[outputs],
            &float_bytes(quantized.scales()),
        )?;
        Ok(Some(quantized))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A source whose tensors are a ramp from `start`.
    struct Ramp(f32);

    impl Tensors for Ramp {
        fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, ModelError> {
            if name == "absent" {
                return Err(ModelError::Weights);
            }
            let count = shape.iter().product::<usize>();
            Ok((0..count)
                .map(|index| self.0 + index as f32 * 0.25)
                .collect())
        }
    }

    fn path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "cutlass-packed-{}-{name}.safetensors",
            std::process::id()
        ))
    }

    fn words() -> Vec<String> {
        vec!["▁the".to_owned(), "'s".to_owned(), "\"q\"".to_owned()]
    }

    /// Packs a float tensor and two byte weights and answers the file.
    fn pack(name: &str) -> PathBuf {
        let dest = path(name);
        let source = Ramp(-3.0);
        let packer = Packer::new(&source, &dest.with_extension("data")).unwrap();
        packer.get("norm.bias", &[5]).unwrap();
        packer.quantized("layer.weight", &[3, 4]).unwrap().unwrap();
        packer
            .quantized("point.weight", &[2, 3, 1, 1])
            .unwrap()
            .unwrap();
        // Asked for twice, kept once.
        packer.get("norm.bias", &[5]).unwrap();
        packer.finish(&words(), &dest).unwrap();
        assert!(!dest.with_extension("data").exists());
        dest
    }

    #[test]
    fn what_was_packed_comes_back() {
        let dest = pack("round");
        let packed = Packed::open(&dest).unwrap();
        let source = Ramp(-3.0);
        assert_eq!(packed.vocabulary(), words());
        assert_eq!(
            packed.get("norm.bias", &[5]).unwrap(),
            source.get("norm.bias", &[5]).unwrap()
        );
        let want = Quantized::of(&source.get("layer.weight", &[3, 4]).unwrap(), 3, 4).unwrap();
        assert_eq!(
            packed.quantized("layer.weight", &[3, 4]).unwrap(),
            Some(want)
        );
        let point = packed
            .quantized("point.weight", &[2, 3, 1, 1])
            .unwrap()
            .unwrap();
        assert_eq!((point.outputs(), point.inputs()), (2, 3));
        // The wrong shape, the wrong kind, and a name that is not there.
        assert_eq!(packed.get("norm.bias", &[4]).err(), Some(ModelError::Shape));
        assert_eq!(
            packed.get("layer.weight", &[3, 4]).err(),
            Some(ModelError::Shape)
        );
        assert_eq!(
            packed.quantized("layer.weight", &[4, 3]).err(),
            Some(ModelError::Shape)
        );
        assert_eq!(
            packed.quantized("norm.bias", &[5]).err(),
            Some(ModelError::Shape)
        );
        assert_eq!(packed.get("other", &[1]).err(), Some(ModelError::Weights));
        std::fs::remove_file(dest).unwrap();
    }

    #[test]
    fn the_file_is_one_other_safetensors_readers_open() {
        let dest = pack("standard");
        let bytes = std::fs::read(&dest).unwrap();
        let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let weight = file.tensor("layer.weight").unwrap();
        assert_eq!(weight.dtype(), safetensors::Dtype::I8);
        assert_eq!(weight.shape(), [3, 4]);
        assert_eq!(file.tensor("layer.weight.scale").unwrap().shape(), [3]);
        assert_eq!(file.tensor("norm.bias").unwrap().data().len(), 20);
        assert_eq!(file.len(), 5);
        std::fs::remove_file(dest).unwrap();
    }

    #[test]
    fn a_source_that_fails_leaves_no_entry_and_the_error_passes_on() {
        let dest = path("failed");
        let source = Ramp(0.0);
        let packer = Packer::new(&source, &dest.with_extension("data")).unwrap();
        assert_eq!(packer.get("absent", &[2]).err(), Some(ModelError::Weights));
        assert_eq!(
            packer.quantized("absent", &[2, 2]).err(),
            Some(ModelError::Weights)
        );
        assert_eq!(
            packer.quantized("empty", &[]).err(),
            Some(ModelError::Shape)
        );
        packer.finish(&words(), &dest).unwrap();
        let packed = Packed::open(&dest).unwrap();
        assert_eq!(packed.get("absent", &[2]).err(), Some(ModelError::Weights));
        std::fs::remove_file(dest).unwrap();
    }

    /// Writes `header` and `data` as a file and opens it.
    fn open(name: &str, header: &Value, data: &[u8]) -> Result<Packed, ModelError> {
        let dest = path(name);
        let header = serde_json::to_vec(header).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(data);
        std::fs::write(&dest, bytes).unwrap();
        let opened = Packed::open(&dest);
        std::fs::remove_file(dest).unwrap();
        opened
    }

    fn about() -> Value {
        json!({ "format": FORMAT, "vocabulary": "[\"a\"]" })
    }

    #[test]
    fn a_header_that_points_outside_the_file_is_refused() {
        let good = json!({
            "__metadata__": about(),
            "w": { "dtype": "I8", "shape": [2, 2], "data_offsets": [0, 4] },
            "w.scale": { "dtype": "F32", "shape": [2], "data_offsets": [4, 12] },
        });
        let mut data = vec![1u8, 2, 3, 4];
        data.extend(float_bytes(&[1.0, 2.0]));
        assert!(open("good", &good, &data).is_ok());
        // One byte short.
        assert!(open("short", &good, &data[..11]).is_err());
        for offsets in [
            json!([0, 5]),
            json!([4, 0]),
            json!([0]),
            json!([0, 4, 8]),
            json!([-1, 3]),
        ] {
            let mut header = good.clone();
            header["w"]["data_offsets"] = offsets.clone();
            assert!(open("offsets", &header, &data).is_err(), "{offsets}");
        }
        // A shape too large to count, and a kind this does not read.
        let mut header = good.clone();
        header["w"]["shape"] = json!([u64::MAX, u64::MAX]);
        assert!(open("huge", &header, &data).is_err());
        let mut header = good.clone();
        header["w"]["dtype"] = json!("F64");
        assert!(open("kind", &header, &data).is_err());
    }

    #[test]
    fn bytes_or_scales_a_kernel_cannot_take_are_refused() {
        let header = json!({
            "__metadata__": about(),
            "w": { "dtype": "I8", "shape": [2, 2], "data_offsets": [0, 4] },
            "w.scale": { "dtype": "F32", "shape": [2], "data_offsets": [4, 12] },
        });
        let file = |bytes: [u8; 4], scales: [f32; 2]| {
            let mut data = bytes.to_vec();
            data.extend(float_bytes(&scales));
            open("values", &header, &data)
                .unwrap()
                .quantized("w", &[2, 2])
        };
        assert!(file([1, 2, 3, 4], [1.0, 2.0]).is_ok());
        assert_eq!(
            file([1, 0x80, 3, 4], [1.0, 2.0]).err(),
            Some(ModelError::Weights)
        );
        assert_eq!(
            file([1, 2, 3, 4], [1.0, f32::NAN]).err(),
            Some(ModelError::Weights)
        );
        assert_eq!(
            file([1, 2, 3, 4], [0.0, 1.0]).err(),
            Some(ModelError::Weights)
        );
    }

    #[test]
    fn a_file_of_another_format_or_no_file_at_all_is_refused() {
        assert!(Packed::open(&path("missing")).is_err());
        let entry = json!({ "dtype": "F32", "shape": [1], "data_offsets": [0, 4] });
        let data = [0u8; 4];
        // A plain safetensors file, an older format, and no vocabulary.
        assert!(open("plain", &json!({ "x": entry }), &data).is_err());
        let old = json!({ "__metadata__": { "format": "cutlass-weights-0", "vocabulary": "[]" } });
        assert!(open("old", &old, &[]).is_err());
        let bare = json!({ "__metadata__": { "format": FORMAT } });
        assert!(open("bare", &bare, &[]).is_err());
        assert!(open("list", &json!([1, 2]), &[]).is_err());
        // Not a header at all: too short, and a length past the file.
        let dest = path("garbage");
        for bytes in [&b"abc"[..], &[0xFF; 8], &[9, 0, 0, 0, 0, 0, 0, 0, b'{']] {
            std::fs::write(&dest, bytes).unwrap();
            assert!(Packed::open(&dest).is_err());
        }
        std::fs::remove_file(dest).unwrap();
    }
}
