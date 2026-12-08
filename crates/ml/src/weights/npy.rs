//! NumPy's `.npz`: a zip of `.npy` arrays, as `numpy.savez` writes it
//! (stored, not compressed). Each array is a magic string, a header that
//! is a Python dictionary literal naming its dtype, order and shape, then
//! its values.

use std::collections::BTreeMap;

use super::{Dtype, Reader, Stored, contiguous, values, zip};
use crate::MlError;

const MAGIC: &[u8] = b"\x93NUMPY";

/// Every float array in `bytes`, named by its entry without `.npy`.
pub(super) fn archive(bytes: &[u8]) -> Result<BTreeMap<String, Stored>, MlError> {
    let mut tensors = BTreeMap::new();
    for (name, entry) in zip::entries(bytes)? {
        let Some(name) = name.strip_suffix(".npy") else {
            continue;
        };
        if let Some(stored) = array(entry)? {
            tensors.insert(name.to_owned(), stored);
        }
    }
    if tensors.is_empty() {
        return Err(MlError::File);
    }
    Ok(tensors)
}

/// One `.npy` array, or `None` when it does not hold floats.
fn array(bytes: &[u8]) -> Result<Option<Stored>, MlError> {
    let mut r = Reader::new(bytes);
    if r.take(MAGIC.len())? != MAGIC {
        return Err(MlError::File);
    }
    let major = r.u8()?;
    r.u8()?;
    let length = match major {
        1 => usize::from(r.u16()?),
        2 | 3 => Reader::length(u64::from(r.u32()?))?,
        _ => return Err(MlError::File),
    };
    let header = std::str::from_utf8(r.take(length)?).map_err(|_| MlError::File)?;
    let descr = field(header, "descr")?;
    let descr = descr.trim_matches(|c| c == '\'' || c == '"');
    let dtype = match descr {
        "<f4" => Dtype::F32,
        "<f2" => Dtype::F16,
        "<f8" => Dtype::F64,
        _ if descr.starts_with('>') => return Err(MlError::File),
        _ => return Ok(None),
    };
    if field(header, "fortran_order")? != "False" {
        return Err(MlError::File);
    }
    let shape = shape(&field(header, "shape")?)?;
    let data = &bytes[r.at..];
    let values = values(dtype, data, 0, &shape, &contiguous(&shape))?;
    Ok(Some(Stored { shape, values }))
}

/// The text of `key`'s value in the header's dictionary: up to the next
/// comma outside brackets.
fn field(header: &str, key: &str) -> Result<String, MlError> {
    let start = header.find(&format!("'{key}'")).ok_or(MlError::File)? + key.len() + 2;
    let rest = header[start..]
        .trim_start()
        .strip_prefix(':')
        .ok_or(MlError::File)?
        .trim_start();
    let mut depth = 0_u32;
    let end = rest
        .char_indices()
        .find(|&(_, c)| match c {
            '(' => {
                depth += 1;
                false
            }
            ')' => {
                depth = depth.saturating_sub(1);
                false
            }
            ',' | '}' => depth == 0,
            _ => false,
        })
        .map_or(rest.len(), |(at, _)| at);
    Ok(rest[..end].trim().to_owned())
}

/// A shape such as `(768, 256)`, `(74,)` or `()`.
fn shape(text: &str) -> Result<Vec<usize>, MlError> {
    let inner = text
        .strip_prefix('(')
        .and_then(|text| text.strip_suffix(')'))
        .ok_or(MlError::File)?;
    inner
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| part.parse().map_err(|_| MlError::File))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One `.npy` array of little-endian floats.
    fn npy(descr: &str, shape: &str, values: &[f32]) -> Vec<u8> {
        let mut header =
            format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
        while !(MAGIC.len() + 4 + header.len() + 1).is_multiple_of(64) {
            header.push(' ');
        }
        header.push('\n');
        let mut out = MAGIC.to_vec();
        out.extend([1, 0]);
        out.extend(u16::try_from(header.len()).unwrap().to_le_bytes());
        out.extend(header.bytes());
        for value in values {
            out.extend(value.to_le_bytes());
        }
        out
    }

    #[test]
    fn an_array_reads_its_shape_and_values() {
        let bytes = npy("<f4", "(2, 3)", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let stored = array(&bytes).unwrap().unwrap();
        assert_eq!(stored.shape, [2, 3]);
        assert_eq!(stored.values, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let one = array(&npy("<f4", "(1,)", &[7.0])).unwrap().unwrap();
        assert_eq!(one.shape, [1]);
    }

    #[test]
    fn integers_are_left_out_and_bad_headers_refused() {
        assert_eq!(array(&npy("<i8", "(1,)", &[0.0, 0.0])).unwrap(), None);
        assert_eq!(array(&npy(">f4", "(1,)", &[0.0])), Err(MlError::File));
        // Cut short: the shape asks for more values than are there.
        assert_eq!(array(&npy("<f4", "(4,)", &[0.0])), Err(MlError::File));
        assert_eq!(array(b"\x93NUMPX\x01\x00"), Err(MlError::File));
        let fortran = npy("<f4", "(1,)", &[0.0]);
        let fortran = String::from_utf8_lossy(&fortran).replace("False", "True ");
        assert_eq!(array(fortran.as_bytes()), Err(MlError::File));
    }

    /// A zip with `entries` stored, as `numpy.savez` writes it.
    fn stored_zip(entries: &[(&str, Vec<u8>)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();
        for (name, data) in entries {
            let offset = u32::try_from(out.len()).unwrap();
            let size = u32::try_from(data.len()).unwrap();
            let name_length = u16::try_from(name.len()).unwrap();
            out.extend(0x0403_4b50_u32.to_le_bytes());
            out.extend([20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            out.extend(size.to_le_bytes());
            out.extend(size.to_le_bytes());
            out.extend(name_length.to_le_bytes());
            out.extend([0, 0]);
            out.extend(name.bytes());
            out.extend(data);
            central.extend(0x0201_4b50_u32.to_le_bytes());
            central.extend([20, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            central.extend(size.to_le_bytes());
            central.extend(size.to_le_bytes());
            central.extend(name_length.to_le_bytes());
            central.extend([0; 12]);
            central.extend(offset.to_le_bytes());
            central.extend(name.bytes());
        }
        let directory = u32::try_from(out.len()).unwrap();
        let count = u16::try_from(entries.len()).unwrap();
        let central_size = u32::try_from(central.len()).unwrap();
        out.extend(central);
        out.extend(0x0605_4b50_u32.to_le_bytes());
        out.extend([0, 0, 0, 0]);
        out.extend(count.to_le_bytes());
        out.extend(count.to_le_bytes());
        out.extend(central_size.to_le_bytes());
        out.extend(directory.to_le_bytes());
        out.extend([0, 0]);
        out
    }

    #[test]
    fn an_npz_reads_through_parse_by_its_names() {
        let bytes = stored_zip(&[
            ("fc_b.npy", npy("<f4", "(2,)", &[0.5, -1.0])),
            ("steps.npy", npy("<i4", "(1,)", &[0.0])),
            ("enc_w.npy", npy("<f4", "(1, 2)", &[3.0, 4.0])),
        ]);
        let weights = crate::weights::Weights::parse(&bytes).unwrap();
        assert_eq!(weights.names().collect::<Vec<_>>(), ["enc_w", "fc_b"]);
        assert_eq!(weights.get("fc_b", &[2]).unwrap(), [0.5, -1.0]);
        assert_eq!(weights.get("enc_w", &[1, 2]).unwrap(), [3.0, 4.0]);
        // A zip with no arrays in it is no weight file.
        let empty = stored_zip(&[("notes.txt", b"hello".to_vec())]);
        assert_eq!(crate::weights::Weights::parse(&empty), Err(MlError::File));
    }
}
