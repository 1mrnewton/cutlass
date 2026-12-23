//! The file taken apart: its container, its JSON and its buffers, with the
//! refusals that need no look at the scene.

use std::borrow::Cow;

use serde_json::Value;

use crate::limits::{Cap, Limits};
use crate::{Compression, GlbError, json};

const MAGIC: &[u8; 4] = b"glTF";
const JSON_CHUNK: &[u8; 4] = b"JSON";
const BIN_CHUNK: &[u8; 4] = b"BIN\0";

pub(crate) const DRACO: &str = "KHR_draco_mesh_compression";
pub(crate) const MESHOPT: [&str; 2] = ["EXT_meshopt_compression", "KHR_meshopt_compression"];
pub(crate) const BASIS: &str = "KHR_texture_basisu";
pub(crate) const WEBP: &str = "EXT_texture_webp";
pub(crate) const TRANSFORM: &str = "KHR_texture_transform";
pub(crate) const UNLIT: &str = "KHR_materials_unlit";
pub(crate) const EMISSIVE: &str = "KHR_materials_emissive_strength";
const QUANTIZED: &str = "KHR_mesh_quantization";

/// The extensions a file may require.
const READ: [&str; 5] = [WEBP, TRANSFORM, UNLIT, EMISSIVE, QUANTIZED];

/// Where a buffer's bytes are.
enum Buffer<'a> {
    Here(Cow<'a, [u8]>),
    /// In another file.
    Outside,
    /// Nowhere: what a compressor leaves in place of the plain bytes.
    Missing,
}

/// One file, its buffers found.
pub(crate) struct Document<'a> {
    pub(crate) root: Value,
    buffers: Vec<Buffer<'a>>,
}

impl<'a> Document<'a> {
    pub(crate) fn open(bytes: &'a [u8], limits: &Limits) -> Result<Self, GlbError> {
        Cap::FileBytes.hold(bytes.len(), limits.file_bytes)?;
        let (text, bin) = chunks(bytes)?;
        let root = json::parse(text, limits)?;
        check_version(&root)?;
        check_required(&root)?;
        let buffers = json::list(&root, "buffers")?
            .iter()
            .enumerate()
            .map(|(at, buffer)| find_buffer(buffer, if at == 0 { bin } else { None }))
            .collect::<Result<_, _>>()?;
        Ok(Self { root, buffers })
    }

    /// The item numbered `index` of the list under `key`.
    pub(crate) fn item(&self, key: &'static str, index: usize) -> Result<&Value, GlbError> {
        json::list(&self.root, key)?
            .get(index)
            .ok_or(GlbError::Field(key))
    }

    /// The bytes of a buffer view, and the step between its elements when
    /// it names one.
    pub(crate) fn view(&self, index: usize) -> Result<(&[u8], Option<usize>), GlbError> {
        let view = self.item("bufferViews", index)?;
        let buffer = json::whole(view, "buffer")?.ok_or(GlbError::Field("buffer"))?;
        let bytes = match self.buffers.get(buffer).ok_or(GlbError::Field("buffer"))? {
            Buffer::Here(bytes) => bytes,
            // A compressed view may name a buffer that was left out: then
            // the compressed bytes are all there is.
            _ if MESHOPT
                .iter()
                .any(|name| json::extension(view, name).is_some()) =>
            {
                return Err(GlbError::Compressed(Compression::Meshopt));
            }
            Buffer::Outside => return Err(GlbError::SideFile),
            Buffer::Missing => return Err(GlbError::Damaged("a buffer has no bytes")),
        };
        let start = json::whole(view, "byteOffset")?.unwrap_or(0);
        let length = json::whole(view, "byteLength")?.ok_or(GlbError::Field("byteLength"))?;
        let found = start
            .checked_add(length)
            .and_then(|end| bytes.get(start..end))
            .ok_or(GlbError::Damaged("a buffer view is outside its buffer"))?;
        let stride = json::whole(view, "byteStride")?;
        if stride.is_some_and(|stride| !(4..=252).contains(&stride)) {
            return Err(GlbError::Field("byteStride"));
        }
        Ok((found, stride))
    }
}

/// The JSON chunk, and the binary chunk when there is one.
fn chunks(bytes: &[u8]) -> Result<(&[u8], Option<&[u8]>), GlbError> {
    if bytes.get(..4) != Some(MAGIC.as_slice()) {
        return Err(GlbError::NotGlb);
    }
    match word(bytes, 4).ok_or(CUT_SHORT)? {
        1 => return Err(GlbError::OldVersion),
        2 => {}
        _ => return Err(GlbError::NewVersion),
    }
    let length = word(bytes, 8).ok_or(CUT_SHORT)?;
    let bytes = bytes.get(..length).ok_or(CUT_SHORT)?;
    let (kind, text, next) = chunk(bytes, 12)?;
    if kind != JSON_CHUNK {
        return Err(GlbError::Damaged("it does not start with its scene"));
    }
    // Spaces fill the chunk; some writers fill it with zeros.
    let end = text
        .iter()
        .rposition(|byte| *byte != 0)
        .map_or(0, |at| at + 1);
    let text = &text[..end];
    if next >= bytes.len() {
        return Ok((text, None));
    }
    let (kind, bin, _) = chunk(bytes, next)?;
    Ok((text, (kind == BIN_CHUNK).then_some(bin)))
}

const CUT_SHORT: GlbError = GlbError::Damaged("the file is cut short");

/// The kind and bytes of the chunk at `at`, and where the next one starts.
fn chunk(bytes: &[u8], at: usize) -> Result<(&[u8], &[u8], usize), GlbError> {
    let length = word(bytes, at).ok_or(CUT_SHORT)?;
    let kind = bytes.get(at + 4..at + 8).ok_or(CUT_SHORT)?;
    let start = at + 8;
    let end = start.checked_add(length).ok_or(CUT_SHORT)?;
    let body = bytes.get(start..end).ok_or(CUT_SHORT)?;
    Ok((kind, body, end))
}

fn word(bytes: &[u8], at: usize) -> Option<usize> {
    let word = bytes.get(at..)?.first_chunk::<4>()?;
    usize::try_from(u32::from_le_bytes(*word)).ok()
}

pub(crate) fn check_version(root: &Value) -> Result<(), GlbError> {
    let asset = root.get("asset").ok_or(GlbError::Field("asset"))?;
    let major = |key| -> Result<Option<u32>, GlbError> {
        json::text(asset, key)?
            .map(|version| {
                version
                    .split('.')
                    .next()
                    .and_then(|major| major.parse().ok())
                    .ok_or(GlbError::Field(key))
            })
            .transpose()
    };
    let needs_new = json::text(asset, "minVersion")?
        .is_some_and(|version| version != "2.0" && !version.starts_with("1."));
    match major("version")?.ok_or(GlbError::Field("version"))? {
        0 | 1 => Err(GlbError::OldVersion),
        2 if !needs_new => Ok(()),
        _ => Err(GlbError::NewVersion),
    }
}

pub(crate) fn check_required(root: &Value) -> Result<(), GlbError> {
    let mut unread = None;
    for item in json::list(root, "extensionsRequired")? {
        let name = item.as_str().ok_or(GlbError::Field("extensionsRequired"))?;
        if name == DRACO {
            return Err(GlbError::Compressed(Compression::Draco));
        }
        if MESHOPT.contains(&name) {
            return Err(GlbError::Compressed(Compression::Meshopt));
        }
        if name == BASIS {
            return Err(GlbError::BasisTextures);
        }
        if !READ.contains(&name) && unread.is_none() {
            unread = Some(GlbError::Extension(json::shown(name, 64)));
        }
    }
    unread.map_or(Ok(()), Err)
}

fn find_buffer<'a>(buffer: &Value, bin: Option<&'a [u8]>) -> Result<Buffer<'a>, GlbError> {
    let length = json::whole(buffer, "byteLength")?.ok_or(GlbError::Field("byteLength"))?;
    let bytes = match json::text(buffer, "uri")? {
        Some(uri) => match data_uri(uri)? {
            Some(bytes) => Cow::Owned(bytes),
            None => return Ok(Buffer::Outside),
        },
        None => match bin {
            Some(bytes) => Cow::Borrowed(bytes),
            None => return Ok(Buffer::Missing),
        },
    };
    if bytes.len() < length {
        return Err(GlbError::Damaged("a buffer is cut short"));
    }
    Ok(Buffer::Here(bytes))
}

/// The bytes a `data:` address holds, or `None` for any other address.
pub(crate) fn data_uri(uri: &str) -> Result<Option<Vec<u8>>, GlbError> {
    let Some((scheme, rest)) = uri.split_at_checked(5) else {
        return Ok(None);
    };
    if !scheme.eq_ignore_ascii_case("data:") {
        return Ok(None);
    }
    let bad = GlbError::Damaged("data written into its scene cannot be read");
    let Some((kind, body)) = rest.split_once(',') else {
        return Err(bad);
    };
    if !kind.ends_with(";base64") {
        return Err(bad);
    }
    base64(body.as_bytes()).map(Some).ok_or(bad)
}

/// Base64 (RFC 4648, section 4), its end marks optional.
fn base64(text: &[u8]) -> Option<Vec<u8>> {
    let end = text
        .iter()
        .rposition(|byte| *byte != b'=')
        .map_or(0, |at| at + 1);
    if text.len() - end > 2 {
        return None;
    }
    let text = &text[..end];
    if text.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::with_capacity(text.len() / 4 * 3 + 2);
    for group in text.chunks(4) {
        let mut bits = 0_u32;
        for letter in group {
            let value = match letter {
                b'A'..=b'Z' => letter - b'A',
                b'a'..=b'z' => letter - b'a' + 26,
                b'0'..=b'9' => letter - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                _ => return None,
            };
            bits = bits << 6 | u32::from(value);
        }
        bits <<= 6 * (4 - group.len());
        let [_, bytes @ ..] = bits.to_be_bytes();
        out.extend_from_slice(&bytes[..group.len() - 1]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_reads_every_ending_and_refuses_the_rest() {
        assert_eq!(base64(b""), Some(vec![]));
        assert_eq!(base64(b"Zg=="), Some(b"f".to_vec()));
        assert_eq!(base64(b"Zm8="), Some(b"fo".to_vec()));
        assert_eq!(base64(b"Zm9v"), Some(b"foo".to_vec()));
        assert_eq!(base64(b"Zm9vYg"), Some(b"foob".to_vec()));
        assert_eq!(base64(b"+/+/"), Some(vec![0xfb, 0xff, 0xbf]));
        for bad in [&b"Z"[..], b"Zm9v!", b"Zg===", b"Z g=", b"Zm9vY"] {
            assert_eq!(base64(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn only_a_data_address_holds_its_bytes() {
        assert_eq!(data_uri("side.bin"), Ok(None));
        assert_eq!(data_uri("né"), Ok(None));
        assert_eq!(
            data_uri("data:application/octet-stream;base64,AQI="),
            Ok(Some(vec![1, 2]))
        );
        assert!(data_uri("data:text/plain,hello").is_err());
        assert!(data_uri("data:;base64").is_err());
    }
}
