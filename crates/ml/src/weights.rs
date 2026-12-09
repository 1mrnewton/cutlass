//! Weight files read as their authors publish them: PyTorch checkpoints
//! (`torch.save`'s `.pth`, `.pt`, `.ckpt` and `.pkl`) and safetensors.
//!
//! [`Weights`] is every float tensor in the file by name, widened to
//! `f32` and laid out in row-major order. Nested dictionaries are joined
//! with dots, so a checkpoint `{"params": {"body.0.weight": T}}` holds
//! `params.body.0.weight`; [`Weights::under`] drops such a prefix.
//! Integer and bool tensors (a batch norm's `num_batches_tracked`) are
//! left out.
//!
//! A PyTorch checkpoint is a pickle, a small program that rebuilds Python
//! objects. Nothing in it runs here: the `pickle` module steps through its
//! instructions and keeps only plain values, dictionaries, lists and the
//! tensors, and any other object becomes an opaque value. Two layouts
//! are read:
//!
//! - **Zip** (torch 1.6 and later): `<archive>/data.pkl` and each storage
//!   as `<archive>/data/<key>`, entries stored without compression.
//! - **Legacy** (older files, or `_use_new_zipfile_serialization=False`):
//!   a magic number, the protocol, a system description, the object, the
//!   list of storage keys, then each storage as a count and its bytes.
//!
//! Every read checks its bounds; a file cut short or not the format is
//! [`MlError::File`], never a panic.

mod npy;
mod pickle;
mod safetensors;
mod zip;

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use crate::MlError;

/// What a legacy checkpoint starts with: pickle protocol 2, the magic
/// number `0x1950a86a20f9469cfc6c` as a ten-byte long, and its stop.
const LEGACY: [u8; 15] = [
    0x80, 0x02, 0x8a, 0x0a, 0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19, 0x2e,
];

/// A tensor's dimensions and its values in row-major order.
#[derive(Clone, Debug, Default, PartialEq)]
struct Stored {
    shape: Vec<usize>,
    values: Vec<f32>,
}

/// Every float tensor of a weight file, by name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Weights {
    tensors: BTreeMap<String, Stored>,
}

impl Weights {
    /// Reads `torch.save`'s output, in the zip layout or the legacy one.
    ///
    /// # Errors
    ///
    /// [`MlError::File`] when the bytes are neither, are cut short, hold
    /// a compressed zip entry, or name a storage that is not there.
    pub fn pytorch(bytes: &[u8]) -> Result<Self, MlError> {
        if bytes.starts_with(&LEGACY) {
            legacy(bytes)
        } else if bytes.starts_with(b"PK") {
            archive(bytes)
        } else {
            Err(MlError::File)
        }
    }

    /// Reads a safetensors file.
    ///
    /// # Errors
    ///
    /// [`MlError::File`] when the header or a tensor's bytes are not what
    /// the format says.
    pub fn safetensors(bytes: &[u8]) -> Result<Self, MlError> {
        safetensors::read(bytes)
    }

    /// Reads NumPy's `.npz` (`numpy.savez`, entries stored): each float
    /// array by its name without `.npy`. Integer arrays are left out.
    ///
    /// # Errors
    ///
    /// [`MlError::File`] when it is not a stored zip of `.npy` arrays, an
    /// array is big-endian or in Fortran order, or none holds floats.
    pub fn npz(bytes: &[u8]) -> Result<Self, MlError> {
        Ok(Self {
            tensors: npy::archive(bytes)?,
        })
    }

    /// Every tensor as a safetensors file of 32-bit floats, which
    /// [`Weights::safetensors`] reads back as they are.
    #[must_use]
    pub fn to_safetensors(&self) -> Vec<u8> {
        safetensors::write(self)
    }

    /// Reads any of the formats, told apart by the bytes and not the
    /// name: a zip without a pickle is read as `.npz`.
    ///
    /// # Errors
    ///
    /// As [`Weights::pytorch`], [`Weights::npz`] and
    /// [`Weights::safetensors`].
    pub fn parse(bytes: &[u8]) -> Result<Self, MlError> {
        if bytes.starts_with(b"PK") {
            Self::pytorch(bytes).or_else(|_| Self::npz(bytes))
        } else if bytes.starts_with(&LEGACY) {
            Self::pytorch(bytes)
        } else {
            Self::safetensors(bytes)
        }
    }

    /// Reads the file at `path`, as [`Weights::parse`].
    ///
    /// # Errors
    ///
    /// [`MlError::File`] when the file cannot be read or is not either
    /// format.
    pub fn read(path: &Path) -> Result<Self, MlError> {
        let bytes = std::fs::read(path).map_err(|_| MlError::File)?;
        Self::parse(&bytes)
    }

    /// The values of `name`, which must have exactly `shape`.
    ///
    /// # Errors
    ///
    /// [`MlError::File`] when there is no such tensor or its shape
    /// differs.
    pub fn get(&self, name: &str, shape: &[usize]) -> Result<&[f32], MlError> {
        match self.tensors.get(name) {
            Some(stored) if stored.shape == shape => Ok(&stored.values),
            _ => Err(MlError::File),
        }
    }

    /// As [`Weights::get`], moving the values out instead of lending them.
    ///
    /// # Errors
    ///
    /// As [`Weights::get`]; the tensor stays when it fails.
    pub fn take(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>, MlError> {
        self.get(name, shape)?;
        self.tensors
            .remove(name)
            .map(|stored| stored.values)
            .ok_or(MlError::File)
    }

    /// The shape of `name`, if there is such a tensor.
    #[must_use]
    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|stored| stored.shape.as_slice())
    }

    /// Every name, in sorted order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// How many tensors there are.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Only the tensors named `prefix.<rest>`, renamed `<rest>`: such as
    /// Real-ESRGAN's `params`, Lightning's `state_dict`, or the `module`
    /// that `DataParallel` leaves. An empty prefix keeps everything.
    #[must_use]
    pub fn under(self, prefix: &str) -> Self {
        if prefix.is_empty() {
            return self;
        }
        let tensors = self
            .tensors
            .into_iter()
            .filter_map(|(name, stored)| {
                let rest = name.strip_prefix(prefix)?.strip_prefix('.')?;
                Some((rest.to_owned(), stored))
            })
            .collect();
        Self { tensors }
    }

    /// As [`Weights::under`], but moving those tensors out and keeping
    /// the others here: a large model is built a part at a time and each
    /// part's weights are let go as it is, without a second copy of the
    /// file's values in memory. An empty prefix takes everything.
    #[must_use]
    pub fn split_under(&mut self, prefix: &str) -> Self {
        if prefix.is_empty() {
            return std::mem::take(self);
        }
        let names: Vec<String> = self
            .tensors
            .keys()
            .filter(|name| {
                name.strip_prefix(prefix)
                    .is_some_and(|rest| rest.starts_with('.'))
            })
            .cloned()
            .collect();
        let mut tensors = BTreeMap::new();
        for name in names {
            if let Some(stored) = self.tensors.remove(&name) {
                tensors.insert(name[prefix.len() + 1..].to_owned(), stored);
            }
        }
        Self { tensors }
    }
}

/// How a tensor's elements are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dtype {
    F32,
    F16,
    Bf16,
    F64,
    /// Not a float, so not read; its element size, to step over it.
    Other(usize),
}

impl Dtype {
    /// From a PyTorch storage class or dtype, such as `torch.FloatStorage`
    /// or `torch.float32`.
    fn torch(name: &str) -> Option<Self> {
        let last = name.rsplit('.').next().unwrap_or(name);
        Some(match last {
            "FloatStorage" | "float32" | "float" => Self::F32,
            "HalfStorage" | "float16" | "half" => Self::F16,
            "BFloat16Storage" | "bfloat16" => Self::Bf16,
            "DoubleStorage" | "float64" | "double" => Self::F64,
            "LongStorage" | "int64" | "long" | "ComplexFloatStorage" | "complex64" => {
                Self::Other(8)
            }
            "IntStorage" | "int32" | "int" => Self::Other(4),
            "ShortStorage" | "int16" | "short" => Self::Other(2),
            "CharStorage" | "ByteStorage" | "BoolStorage" | "int8" | "uint8" | "bool" => {
                Self::Other(1)
            }
            "ComplexDoubleStorage" | "complex128" => Self::Other(16),
            _ => return None,
        })
    }

    /// Bytes per element.
    fn size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::F64 => 8,
            Self::Other(size) => size,
        }
    }

    fn is_float(self) -> bool {
        !matches!(self, Self::Other(_))
    }

    /// One element, from exactly [`Dtype::size`] little-endian bytes.
    fn widen(self, bytes: &[u8]) -> Option<f32> {
        Some(match self {
            Self::F32 => f32::from_le_bytes(bytes.try_into().ok()?),
            Self::F16 => half(u16::from_le_bytes(bytes.try_into().ok()?)),
            Self::Bf16 => {
                f32::from_bits(u32::from(u16::from_le_bytes(bytes.try_into().ok()?)) << 16)
            }
            Self::F64 => f64::from_le_bytes(bytes.try_into().ok()?) as f32,
            Self::Other(_) => return None,
        })
    }
}

/// An IEEE half-precision value, exactly.
fn half(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    match exponent {
        0 => {
            // Zero or subnormal: the mantissa times 2^-24.
            let magnitude = mantissa as f32 * f32::from_bits(0x3380_0000);
            if sign == 0 { magnitude } else { -magnitude }
        }
        0x1f => f32::from_bits(sign | 0x7f80_0000 | (mantissa << 13)),
        _ => f32::from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13)),
    }
}

/// The row-major values of a view into `data`: the element at index
/// `i` is at `offset + Σ i[k] * stride[k]`. The view must lie inside
/// `data` and have no more elements than it, so a hostile shape cannot
/// ask for more memory than the file holds.
fn values(
    dtype: Dtype,
    data: &[u8],
    offset: usize,
    shape: &[usize],
    stride: &[usize],
) -> Result<Vec<f32>, MlError> {
    let size = dtype.size();
    let held = data.len() / size;
    if shape.len() != stride.len() || !dtype.is_float() {
        return Err(MlError::File);
    }
    let count = shape
        .iter()
        .try_fold(1_usize, |count, &dim| count.checked_mul(dim))
        .ok_or(MlError::File)?;
    if count == 0 {
        return Ok(Vec::new());
    }
    let last = shape
        .iter()
        .zip(stride)
        .try_fold(offset, |at, (&dim, &step)| {
            at.checked_add((dim - 1).checked_mul(step)?)
        })
        .ok_or(MlError::File)?;
    if last >= held || count > held {
        return Err(MlError::File);
    }
    let at = |index: usize| {
        data.get(index * size..(index + 1) * size)
            .and_then(|bytes| dtype.widen(bytes))
            .ok_or(MlError::File)
    };
    if stride == contiguous(shape) {
        return (offset..offset + count).map(at).collect();
    }
    let mut out = Vec::with_capacity(count);
    let mut index = vec![0_usize; shape.len()];
    for _ in 0..count {
        let position = index.iter().zip(stride).map(|(i, s)| i * s).sum::<usize>();
        out.push(at(offset + position)?);
        // Count up the index, the last dimension fastest.
        for (i, &dim) in index.iter_mut().zip(shape).rev() {
            *i += 1;
            if *i < dim {
                break;
            }
            *i = 0;
        }
    }
    Ok(out)
}

/// The strides of a row-major tensor of `shape`.
fn contiguous(shape: &[usize]) -> Vec<usize> {
    let mut stride = Vec::with_capacity(shape.len());
    let mut step = 1_usize;
    for &dim in shape.iter().rev() {
        stride.push(step);
        step = step.saturating_mul(dim);
    }
    stride.reverse();
    stride
}

/// Reads bytes front to back, every read checked.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], MlError> {
        let end = self.at.checked_add(count).ok_or(MlError::File)?;
        let taken = self.bytes.get(self.at..end).ok_or(MlError::File)?;
        self.at = end;
        Ok(taken)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], MlError> {
        self.take(N)?.try_into().map_err(|_| MlError::File)
    }

    fn u8(&mut self) -> Result<u8, MlError> {
        let [byte] = self.array()?;
        Ok(byte)
    }

    fn u16(&mut self) -> Result<u16, MlError> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    fn u32(&mut self) -> Result<u32, MlError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64, MlError> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    /// A length read as `u32` or `u64`, as a `usize`.
    fn length(value: u64) -> Result<usize, MlError> {
        usize::try_from(value).map_err(|_| MlError::File)
    }
}

/// Copies out each float tensor the pickle names, finding a storage's
/// bytes through `storage`.
fn collect<'a>(
    object: &pickle::Pickle,
    storage: impl Fn(&str) -> Option<&'a [u8]>,
) -> Result<Weights, MlError> {
    let mut tensors = BTreeMap::new();
    for (name, tensor) in object.tensors()? {
        if !tensor.storage.dtype.is_float() {
            continue;
        }
        let data = storage(&tensor.storage.key).ok_or(MlError::File)?;
        let offset = tensor
            .offset
            .checked_add(tensor.storage.base)
            .ok_or(MlError::File)?;
        let values = values(
            tensor.storage.dtype,
            data,
            offset,
            &tensor.shape,
            &tensor.stride,
        )?;
        let shape = tensor.shape.clone();
        tensors.insert(name, Stored { shape, values });
    }
    Ok(Weights { tensors })
}

/// The zip layout.
fn archive(bytes: &[u8]) -> Result<Weights, MlError> {
    let entries = zip::entries(bytes)?;
    let (pickle_name, pickle_bytes) = entries
        .iter()
        .find(|(name, _)| name.as_str() == "data.pkl" || name.ends_with("/data.pkl"))
        .ok_or(MlError::File)?;
    let prefix = pickle_name.strip_suffix("data.pkl").unwrap_or_default();
    if let Some(order) = entries.get(&format!("{prefix}byteorder"))
        && order.trim_ascii() != b"little"
    {
        return Err(MlError::File);
    }
    let object = pickle::load(&mut Reader::new(pickle_bytes))?;
    collect(&object, |key| {
        entries.get(&format!("{prefix}data/{key}")).copied()
    })
}

/// The legacy layout.
fn legacy(bytes: &[u8]) -> Result<Weights, MlError> {
    let mut reader = Reader::new(bytes);
    reader.take(LEGACY.len())?;
    pickle::load(&mut reader)?;
    let system = pickle::load(&mut reader)?;
    if system.lookup("little_endian") == Some(pickle::Value::Bool(false)) {
        return Err(MlError::File);
    }
    let object = pickle::load(&mut reader)?;
    let keys = pickle::load(&mut reader)?.strings()?;
    let mut dtypes = HashMap::new();
    for storage in object.storages() {
        dtypes.insert(storage.key.as_str(), storage.dtype);
    }
    let mut storages = HashMap::new();
    for key in &keys {
        let dtype = dtypes.get(key.as_str()).ok_or(MlError::File)?;
        let count = Reader::length(reader.u64()?)?;
        let length = count.checked_mul(dtype.size()).ok_or(MlError::File)?;
        storages.insert(key.as_str(), reader.take(length)?);
    }
    collect(&object, |key| storages.get(key).copied())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_values_widen_exactly() {
        assert_eq!(half(0x3c00), 1.0);
        assert_eq!(half(0xc000), -2.0);
        assert_eq!(half(0x0001), 2.0_f32.powi(-24));
        assert_eq!(half(0x8000).to_bits(), (-0.0_f32).to_bits());
        assert_eq!(half(0x7bff), 65504.0);
        assert!(half(0x7c00).is_infinite());
        assert!(half(0x7e00).is_nan());
    }

    #[test]
    fn a_view_copies_out_row_major() {
        let data: Vec<u8> = (0..6_u8).flat_map(|v| f32::from(v).to_le_bytes()).collect();
        // The transpose of a 2 by 3 matrix.
        let out = values(Dtype::F32, &data, 0, &[3, 2], &[1, 3]).unwrap();
        assert_eq!(out, [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
        let out = values(Dtype::F32, &data, 1, &[2], &[2]).unwrap();
        assert_eq!(out, [1.0, 3.0]);
        assert_eq!(values(Dtype::F32, &data, 0, &[], &[]).unwrap(), [0.0]);
        assert!(
            values(Dtype::F32, &data, 0, &[0, 4], &[4, 1])
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn a_view_outside_its_storage_is_refused() {
        let data = [0_u8; 24];
        assert_eq!(values(Dtype::F32, &data, 0, &[7], &[1]), Err(MlError::File));
        assert_eq!(
            values(Dtype::F32, &data, 3, &[2, 2], &[2, 1]),
            Err(MlError::File)
        );
        // A broadcast view asking for far more values than the file holds.
        assert_eq!(
            values(Dtype::F32, &data, 0, &[1 << 40], &[0]),
            Err(MlError::File)
        );
        assert_eq!(
            values(Dtype::F32, &data, 0, &[usize::MAX, 2], &[1, 1]),
            Err(MlError::File)
        );
        assert_eq!(
            values(Dtype::F32, &data, 0, &[2], &[1, 1]),
            Err(MlError::File)
        );
        assert_eq!(
            values(Dtype::Other(8), &data, 0, &[1], &[1]),
            Err(MlError::File)
        );
    }

    #[test]
    fn under_keeps_only_the_prefix() {
        let mut weights = Weights::default();
        for name in ["params.a", "params.b.c", "paramsx.d", "params", "e"] {
            weights.tensors.insert(name.to_owned(), Stored::default());
        }
        let under = weights.clone().under("params");
        assert_eq!(under.names().collect::<Vec<_>>(), ["a", "b.c"]);
        assert_eq!(weights.clone().under(""), weights);
        // Split out, the same tensors move and the others stay.
        let mut rest = weights.clone();
        assert_eq!(rest.split_under("params"), under);
        assert!(rest.names().all(|name| !name.starts_with("params.")));
        assert_eq!(
            rest.names().count() + under.names().count(),
            weights.names().count()
        );
        assert_eq!(rest.split_under("params").names().count(), 0);
        let mut all = weights.clone();
        assert_eq!(all.split_under(""), weights);
        assert_eq!(all.names().count(), 0);
    }
}
